

import numpy as np
import time
import matplotlib.pyplot as plt
import scipy as sp
import seaborn as sns
import time
import pickle
import torch
from scipy.stats import norm
from multiprocessing import Pool, cpu_count, get_context, Process

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.set_default_dtype(torch.float32)
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

############################
np.random.seed(1)
torch.manual_seed(1)

# r=1  #Constante del reproducing kernel
rw=1  #W
rf=1  #FR
epsi=10**(-2) #Actualizacion del paso
################################
d=2 #Dimension del problema
############################



# i=3
ElementosMezcla = 4

MU = torch.tensor([[0., 8.], [0., 2.], [-3., 5.], [3., 5.]], device=device)

W = torch.tensor([1/4] * 4, device=device)

S1 = torch.tensor([
    [[1.2, 0.0], [0.0, 0.01]],
    [[1.2, 0.0], [0.0, 0.01]],
    [[0.01, 0.0], [0.0, 2.0]],
    [[0.01, 0.0], [0.0, 2.0]]
], device=device)

S1I = torch.inverse(S1)

# det1=1/100




a = torch.tensor([[1., 1.]], requires_grad=True)


def batch_mezcla_grad(X):
    """Computes the gradient of the log-density for all particles at once."""
    X.requires_grad_(True)
    # X shape: (N, D), MU shape: (M, D), S1I shape: (M, D, D)
    # Compute log-density using broadcasting
    diff = X.unsqueeze(1) - MU.unsqueeze(0)  # (N, M, D)
    
    # Quadratic form: (diff^T @ S1I @ diff)
    # We use batch matrix multiplication (bilinear form)
    # result shape: (N, M)
    quad = torch.einsum('nmd,mde,nme->nm', diff, S1I, diff)
    densities = torch.exp(-0.5 * quad)
    
    log_prob = torch.log(torch.sum(W * densities, dim=1))
    log_prob.sum().backward()
    
    grad = X.grad.clone()
    X.requires_grad_(False)
    return grad, log_prob.detach()

def svgd_kernel(X,r):
    """Vectorized RBF Kernel and its gradient."""
    # Pairwise squared distances: ||x_i - x_j||^2
    sq_dist = torch.cdist(X, X, p=2)**2
    KJI = torch.exp(-sq_dist / r)
    
    # Gradient of K w.r.t X: -2/r * (X_i - X_j) * KJI
    # Shape: (N, N, D)
    diff = X.unsqueeze(1) - X.unsqueeze(0)
    GradKJI = (-2.0 / r) * KJI.unsqueeze(-1) * diff
    return KJI, GradKJI

def compute_pFR_vectorized(X, alpha, grad_log_p, KJI, r, device):
    """
    Computes the Fisher-Rao potential (pFR) using vectorized tensor operations.
    
    Args:
        X (Tensor): Particles of shape (N, D)
        alpha (Tensor): Weights of shape (N,)
        grad_log_p (Tensor): Gradients of log-probability (N, D)
        KJI (Tensor): Kernel matrix (N, N)
        r (float): Kernel bandwidth constant
        device (torch.device): The device (cpu, cuda, or mps)
        
    Returns:
        pFR (Tensor): The calculated potential for each particle (N,)
    """
    N = X.shape[0]
    
    # 1. Compute suma1 (Matrix-based Fisher-Rao term)
    # Equivalent to (alpha^T @ KJI @ alpha) - diag_elements
    alpha_row = alpha.unsqueeze(0)  # (1, N)
    alpha_col = alpha.unsqueeze(1)  # (N, 1)
    
    term_total = (alpha_row @ KJI @ alpha_col).squeeze()
    term_diag = torch.sum((alpha**2) * torch.diag(KJI))
    suma1 = term_total - term_diag

    # 2. Setup for suma2 (Interaction term)
    # diff[i, j] = Xi - Xj -> Shape (N, N, D)
    diff = X.unsqueeze(1) - X.unsqueeze(0)
    norm_ij = torch.norm(diff, dim=-1)
    norm_ij_sq = norm_ij**2
    norm_ij_safe = norm_ij + 1e-9  # Avoid division by zero

    # dot_ijk = (Xj - Xk) @ (Xi - Xj)
    # We use -diff for (Xj - Xk) by re-indexing
    # Result shape: (N, N, N) -> indices (i, j, k)
    dot_ijk = torch.einsum('ijd,jkd->ijk', diff, -diff)

    # 3. Compute prod2 (Normal CDF terms)
    sq_r = torch.sqrt(torch.tensor(r, device=device))
    sqrt_2pir = torch.sqrt(2 * torch.pi * torch.tensor(r, device=device))
    
    const2 = sq_r * norm_ij_safe
    upper = (dot_ijk + norm_ij_sq.unsqueeze(-1)) / const2.unsqueeze(-1)
    lower = dot_ijk / const2.unsqueeze(-1)

    # Standard Normal CDF calculation
    dist = torch.distributions.Normal(0, 1)
    cdf_term = dist.cdf(upper) - dist.cdf(lower)
    prod2 = (sqrt_2pir / norm_ij_safe.unsqueeze(-1)) * cdf_term

    # 4. Compute prod1 (Kernel and Gradient Interaction)
    # dot_grad = (Xi - Xj) @ GradLogP[k] -> Shape (N, N, N)
    dot_grad = torch.einsum('ijd,kd->ijk', diff, grad_log_p)
    
    # exp_term = exp( ((Xj-Xk)@(Xi-Xj))^2 / (2*r*||Xi-Xj||^2) )
    exp_term = torch.exp(dot_ijk**2 / (2 * r * norm_ij_sq.unsqueeze(-1) + 1e-9))
    
    # prod1 combines K(Xj, Xk) with the exponential and the gradient dot product
    prod1 = KJI.unsqueeze(0) * exp_term * dot_grad

    # 5. Final contraction for suma2
    # suma2_i = sum_j alpha_j * [ sum_k alpha_k * prod1_ijk * prod2_ijk ]
    # We apply a mask to ensure i != j
    mask = 1.0 - torch.eye(N, device=device)
    
    # sum over k
    inner_k = torch.einsum('k,ijk->ij', alpha, prod1 * prod2)
    # sum over j with mask
    suma2 = torch.einsum('j,ij->i', alpha, inner_k * mask)

    return suma1 + suma2


######################################################################


def FRWSVGD_Optimized(X, alpha, iters):
    history = []
    start = time.time()
    for m in range(iters):
        X_old = X.clone()
        
        # 1. Get Log-Probability Gradients (Batch)
        grad_log_p, _ = batch_mezcla_grad(X)
        
        # 2. Get Kernel and its Gradient
        KJI, GradKJI = svgd_kernel(X,rw)
        
        # 3. Compute pFR (Fisher-Rao term) - Vectorized
        # This replaces your 'sumay' parallel loops
        # suma1 calculation
        
        pFR = compute_pFR_vectorized(X, alpha, grad_log_p, KJI, rf, device)
        alpha = alpha * torch.exp(epsi * pFR)
        alpha = alpha / torch.sum(alpha)
        
        # 5. Compute the SVGD direction phi
        # Term 1: K * grad_log_p
        term1 = (KJI @ (grad_log_p * alpha.unsqueeze(1))) 
        # Term 2: Sum of GradKJI * alpha
        term2 = torch.einsum('ijd,i->jd', GradKJI, alpha)
        
        # Update particles
        X = X + epsi * (term1 + term2)
        
        # Logging
        diff_norm = torch.norm(X - X_old).item()
        history.append(diff_norm)
        
        # if m % (iteraciones//10) == 0:
        if m % (10) == 0:
            end = time.time()
            plt.contourf(Xg_np, Yg_np, np.exp(pdf_plot), cmap='viridis', levels=100)
            plt.scatter(X[:,0],X[:,1], c=alpha,cmap="autumn")
            plt.colorbar()
            plt.title("Elapsed time in seconds: "+str(np.round(end-start,2))+" \n Sample size="+str(sampleinicial)+"\n Update="+str(m+1))
            plt.show()
            print(f"Iteration {m} | Movement: {diff_norm:.6f}")

    return X, alpha












x = torch.linspace(-4, 4, 100, device=device) 
y = torch.linspace(1, 9, 100, device=device)
Xg, Yg = torch.meshgrid(x, y, indexing='ij')

grid_obs = torch.stack([Xg, Yg], dim=-1).reshape(-1, 2)

grad_grid, log_pdf_grid = batch_mezcla_grad(grid_obs)

pdf_plot = log_pdf_grid.reshape(Xg.shape).cpu().numpy()
grad_plot = grad_grid.reshape(Xg.shape[0], Xg.shape[1], 2).cpu().numpy()

Xg_np = Xg.cpu().numpy()
Yg_np = Yg.cpu().numpy()

plt.figure(figsize=(10, 8))


plt.contourf(Xg_np, Yg_np, np.exp(pdf_plot), cmap='viridis', levels=100)

skip = 5
plt.quiver(Xg_np[::skip, ::skip], Yg_np[::skip, ::skip], 
           grad_plot[::skip, ::skip, 0], grad_plot[::skip, ::skip, 1], 
           color="cyan", alpha=0.8)

plt.title("Vectorized Density and Gradients")
plt.show()


##############

iteraciones=1000
sampleinicial=500


X_init= torch.randn(sampleinicial, d, device=device) + torch.tensor([0.0, 5.0], device=device)
alpha_init = torch.ones(sampleinicial, device=device) / sampleinicial

start = time.time()
X_final, alpha_final = FRWSVGD_Optimized(X_init, alpha_init, iteraciones)
end = time.time()



plt.contourf(Xg_np, Yg_np, np.exp(pdf_plot), cmap='viridis', levels=100)
plt.scatter(X_final[:,0],X_final[:,1], c=alpha_final,cmap="autumn")
plt.colorbar()
plt.show()












