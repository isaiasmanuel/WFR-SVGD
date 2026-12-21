import numpy as np
import time
import matplotlib.pyplot as plt
import scipy as sp
import torch
from scipy.stats import norm
from scipy.stats import gaussian_kde
import math
import numba as nb

torch.set_default_dtype(torch.float64)


############################
def plot_side_by_side(X, alpha, Xg, Yg, pdf, tiempo_total_inicio, bw_method=0.1):
    kde = gaussian_kde(X.T, weights=alpha, bw_method=bw_method)
    posiciones_grid = np.vstack([Xg.ravel(), Yg.ravel()])
    densidad_estimada = kde(posiciones_grid).reshape(Xg.shape)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- First Plot (Left: axes[0]) ---
    axes[0].contourf(Xg, Yg, np.exp(pdf), cmap='viridis', levels=100)
    scatter = axes[0].scatter(X[:,0], X[:,1], c=alpha, cmap='coolwarm', edgecolor='white', alpha=0.8, s=40)
    fig.colorbar(scatter, ax=axes[0], label="Masa de la partícula (Alpha)")
    axes[0].set_title("Tiempo transcurrido = " + str(np.round(time.time() - tiempo_total_inicio, 2)) + "s")
    
    # --- Second Plot (Right: axes[1]) ---
    contour2 = axes[1].contourf(Xg, Yg, densidad_estimada, cmap="viridis", levels=100)
    fig.colorbar(contour2, ax=axes[1], label="Densidad KDE Ponderada")
    axes[1].set_title("KDE Ponderada con SciPy")
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.show()
############################


######################################################################
def calcular_pdf_grid(x_grid, y_grid, Mezcla_plot):
    Xg, Yg = np.meshgrid(x_grid, y_grid)

    pdf = np.zeros(Xg.shape)
    for i in range(Xg.shape[0]):
        for j in range(Xg.shape[1]):
            Obs = torch.tensor([[Xg[i,j], Yg[i,j]]], dtype=torch.float64)
            val = Mezcla_plot(Obs).detach().numpy()
            pdf[i,j] = val.item() if val.ndim == 0 else val[0]
    return Xg, Yg, pdf
######################################################################


# PARALLELIZED FUNCTION (With all numerical stability and floating-point fixes)
@nb.njit(parallel=True, fastmath=True)
def _calcular_suma2z_paralelo(Diff, KJI, GradLogP, alpha, r, sigma, sqrt_pi_r, epsilon_safe):
    N, _, d_dim = Diff.shape
    suma2z = np.zeros((N, N), dtype=np.float64)
    _SQRT2 = 1.4142135623730951
    
    for i in nb.prange(N):
        for j in range(N):
            if i == j:
                continue
            
            dist_sq = 0.0
            for k in range(d_dim):
                dist_sq += Diff[i, j, k]**2
            
            # Avoid indeterminacies when distinct particles coincide at the exact same position
            if dist_sq == 0.0:
                continue
            
            norm_safe = np.sqrt(dist_sq)
            c1 = sqrt_pi_r / norm_safe
            c2 = sigma * norm_safe
            
            acc_j = 0.0
            for k in range(N):
                diff_int = 0.0
                dot_grad = 0.0
                dist_jk_sq = 0.0

                for dim_idx in range(d_dim):
                    diff_int += Diff[j, k, dim_idx] * Diff[i, j, dim_idx]
                    dot_grad += Diff[i, j, dim_idx] * GradLogP[k, dim_idx]
                    dist_jk_sq += Diff[j, k, dim_idx]**2
                
                # 1. Combined exponent to avoid overflow/underflow
                exponent = (-dist_jk_sq + (diff_int**2 / dist_sq)) / r
                p1 = np.exp(exponent) * dot_grad
                
                # 2. Corrected sign (+ dist_sq)
                arg1 = (diff_int + dist_sq) / c2
                arg2 = diff_int / c2
                
                # 3. Piecewise stable evaluation with erfc/erf to avoid catastrophic cancellation
                if arg2 >= 0.0:
                    cdf_diff = 0.5 * (math.erfc(arg2 / _SQRT2) - math.erfc(arg1 / _SQRT2))
                elif arg1 <= 0.0:
                    cdf_diff = 0.5 * (math.erfc(-arg1 / _SQRT2) - math.erfc(-arg2 / _SQRT2))
                else:
                    cdf_diff = 0.5 * (math.erf(arg1 / _SQRT2) - math.erf(arg2 / _SQRT2))
                
                p2 = c1 * cdf_diff
                acc_j += alpha[k] * p1 * p2
            
            suma2z[i, j] = acc_j

    return suma2z


def SVGD_Optimizado(
    iteraciones,
    X,
    alpha,
    batched_gradfun,
    r,
    epsi,
    Xg,
    Yg,
    pdf,
    tiempo_total_inicio,
    wfr=True,
    usar_adam=False,
    usar_heuristica=False,
    bw_method=0.1,
):
    historia = np.zeros(0)
    N = X.shape[0]
    
    if usar_heuristica:
        triu_idx = np.triu_indices(N, k=1)
        log_N = np.log(N)
    else:
        r_actual = r
    
    if wfr:
        epsilon_safe = 1e-10
        if not usar_heuristica:
            sigma = np.sqrt(r_actual / 2.0)
            sqrt_pi_r = np.sqrt(np.pi * r_actual)
            _r_warmup = r_actual
            _sigma_warmup = sigma
            _sqrt_pi_r_warmup = sqrt_pi_r
        else:
            _r_warmup = 1.0
            _sigma_warmup = np.sqrt(_r_warmup / 2.0)
            _sqrt_pi_r_warmup = np.sqrt(np.pi * _r_warmup)
        
        # Numba warm-up before starting the loop
        _dummy_diff = X[:, None, :] - X[None, :, :]
        _dummy_kji = np.exp(-np.sum(_dummy_diff**2, axis=-1) / _r_warmup)
        _ = _calcular_suma2z_paralelo(_dummy_diff, _dummy_kji, np.zeros_like(X), alpha, _r_warmup, _sigma_warmup, _sqrt_pi_r_warmup, epsilon_safe)

    if usar_adam:
        # Adam optimizer parameters
        beta1 = 0.9
        beta2 = 0.999
        adam_eps = 1e-8
        
        # Adam state variables
        m_X = np.zeros_like(X)
        v_X = np.zeros_like(X)
        if wfr:
            m_alpha = np.zeros_like(alpha)
            v_alpha = np.zeros_like(alpha)
    
    for m in range(iteraciones):
        if usar_adam:
            t = m + 1
        inicio = time.time()
        Xaux = np.copy(X)
        
        Diff = X[:, None, :] - X[None, :, :]
        DistSq = np.sum(Diff**2, axis=-1)
        
        if usar_heuristica:
            # Liu's median heuristic for adaptive kernel bandwidth: h = med^2 / log(n)
            med_sq = np.median(DistSq[triu_idx])
            r_actual = med_sq / log_N
            if r_actual == 0.0:
                r_actual = 1e-10
            if wfr:
                sigma = np.sqrt(r_actual / 2.0)
                sqrt_pi_r = np.sqrt(np.pi * r_actual)
        
        KJI = np.exp(-DistSq / r_actual)
        GradKJI = -2 * Diff * KJI[..., None] / r_actual
        
        GradLogP = batched_gradfun(X)
        
        if wfr:
            # FISHER-RAO FLOW (Mass)
            FRalphaaux = KJI @ alpha
            E_y_z_K = alpha.T @ KJI @ alpha
            suma1 = E_y_z_K - FRalphaaux

            suma2z = _calcular_suma2z_paralelo(Diff, KJI, GradLogP, alpha, r_actual, sigma, sqrt_pi_r, epsilon_safe)
            suma2 = np.sum(alpha[None, :] * suma2z, axis=1)
            
            pFR = suma1 + suma2
        
        # STEIN FLOW (Velocity in positions at state m)
        SumaFinal = np.einsum('j,jid->id', alpha, GradKJI)
        velocidad = KJI @ (alpha[:, None] * GradLogP) + SumaFinal
        
        if not usar_adam:
            # SYNCHRONOUS UPDATE (Simultaneous Euler)
            if wfr:
                # Safety mask for log(alpha)
                log_alpha = np.full_like(alpha, -np.inf)
                positivos = alpha > 0.0
                log_alpha[positivos] = np.log(alpha[positivos]) + (epsi * pFR[positivos])
                log_alpha -= np.max(log_alpha)
                
                alpha_new = np.exp(log_alpha)
                alpha_new /= np.sum(alpha_new)
                alpha = alpha_new
                
            X_new = X + epsi * velocidad
            X = X_new
        else:
            # ==========================================================
            # SYNCHRONOUS UPDATE WITH ADAM OPTIMIZER
            # ==========================================================
            if wfr:
                m_alpha = beta1 * m_alpha + (1 - beta1) * pFR
                v_alpha = beta2 * v_alpha + (1 - beta2) * (pFR**2)
                m_hat_alpha = m_alpha / (1 - beta1**t)
                v_hat_alpha = v_alpha / (1 - beta2**t)
                
                log_alpha = np.full_like(alpha, -np.inf)
                positivos = alpha > 0.0
                log_alpha[positivos] = np.log(alpha[positivos]) + (epsi * m_hat_alpha[positivos] / (np.sqrt(v_hat_alpha[positivos]) + adam_eps))
                log_alpha -= np.max(log_alpha)
                alpha_new = np.exp(log_alpha)
                alpha_new /= np.sum(alpha_new)
                alpha = alpha_new
            
            m_X = beta1 * m_X + (1 - beta1) * velocidad
            v_X = beta2 * v_X + (1 - beta2) * (velocidad**2)
            m_hat_X = m_X / (1 - beta1**t)
            v_hat_X = v_X / (1 - beta2**t)
            
            X_new = X + epsi * m_hat_X / (np.sqrt(v_hat_X) + adam_eps)
            X = X_new
            # ==========================================================
        
        # Logging
        cambio = np.linalg.norm(Xaux - X)
        historia = np.hstack((historia, cambio)) 
        final = time.time()
        
        if (m+1) % 50 == 0:  
            print(f"Iteración {m+1}/{iteraciones} | Cambio: {cambio:.5f} | Tiempo iteración: {final-inicio:.4f}s")
            plot_side_by_side(X, alpha, Xg, Yg, pdf, tiempo_total_inicio, bw_method=bw_method)

    return X, alpha
