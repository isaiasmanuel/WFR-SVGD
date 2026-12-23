import os
import sys
import io
import csv
import time
import contextlib

# Backend no interactivo seguro para Spyder (F5 / F9) y terminal
import matplotlib
try:
    matplotlib.use("Agg")
except Exception:
    pass

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.special import erf
from scipy.stats import wasserstein_distance

plt.ioff()

base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

import wfr_svgd

torch.set_default_dtype(torch.float64)


def _trapz(y, x):
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(0.5 * (y_arr[:-1] + y_arr[1:]) * np.diff(x_arr)))


# ======================================================================
# CONFIGURACIÓN DEL BENCHMARK (PARO POR KDE < EPSILON + MAX ITERACIONES)
# ======================================================================
OUTPUT_DIR = os.path.join(base_dir, "benchmark_SameN_results")
SEEDS = [1, 2, 3]

# Mallas asimétricas para recuperar la frontera de Pareto y compensación de tiempo:
# - SVGD Classic es O(N^2): escala hasta N=500 en ~5-8s.
# - W-FR SVGD es O(N^3): acotado hasta N=160 para evitar el régimen >1 min.
# - La intersección SHARED_N_GRID = [25, 50, 80, 120, 160] permite comparar a igual N.
N_GRID_SVGD = [25, 50, 80, 120, 160, 250, 350, 500]
N_GRID_WFR = [25, 40, 50, 60, 80, 120, 160]
SHARED_N_GRID = sorted(set(N_GRID_SVGD) & set(N_GRID_WFR))

N_REF_SAMPLES = 3000
N_SLICED_PROJECTIONS = 64
MMD_BANDWIDTHS = (0.5, 2.0, 8.0, 32.0)
QUANTILE_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
SILENCE_INNER_PRINTS = True

# Criterio de paro basado en cambio L1 de la KDE evaluada cada 50 iteraciones:
#   ||kde_t - kde_{t-50}||_L1 < KDE_STOP_EPSILON durante KDE_PATIENCE_CHECKS ventanas seguidas
KDE_STOP_EPSILON = 1e-3       # Umbral estricto (evita paro prematuro de pesos alpha_i)
KDE_PATIENCE_CHECKS = 2       # Exige 2 chequeos consecutivos (100 iteraciones estables)
MIN_STOP_STEP = 150           # Paso mínimo antes de habilitar el paro temprano

BENCHMARK_CONFIGS = {
    "Banana": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.20,
        "epsi": 1e-2,
        "iteraciones": 2500,  # Límite máximo de iteraciones
        "bw_method": 0.12,
        "kde_h0": 0.90,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "Donut": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.05,
        "epsi": 1e-2,
        "iteraciones": 2500,
        "bw_method": 0.12,
        "kde_h0": 0.85,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "GaussianMixture": {
        "optimizer_label": "No-Adam",
        "usar_adam": False,
        "r": 0.20,
        "epsi": 1e-2,
        "iteraciones": 2500,
        "bw_method": 0.12,
        "kde_h0": 0.85,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "UnbalancedBimodal": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.50,
        "epsi": 5e-2,
        "iteraciones": 2500,
        "bw_method": 0.15,
        "kde_h0": 1.00,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "ConcentricRings": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.75,
        "epsi": 2.5e-2,
        "iteraciones": 2500,
        "bw_method": 0.15,
        "kde_h0": 0.85,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "StudentT2D": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.50,
        "epsi": 2.5e-2,
        "iteraciones": 2500,
        "bw_method": 0.15,
        "kde_h0": 0.90,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
    "HeavyTailCoreHalo": {
        "optimizer_label": "Adam",
        "usar_adam": True,
        "r": 0.65,
        "epsi": 3e-2,
        "iteraciones": 2500,
        "bw_method": 0.15,
        "kde_h0": 1.00,
        "ksd_bandwidth": 1.0,
        "min_isotime_n_wfr": 60,
    },
}


# ======================================================================
# DEFINICIÓN DE LAS 7 DISTRIBUCIONES OBJETIVO
# ======================================================================

# --- 1. Banana ---
B_BANANA = 0.5
SIGMA_X = 2.0

_BANANA_X2_GRID = np.linspace(-6.0, 22.0, 4000)
_BANANA_X1_QUAD = np.linspace(-6.0 * SIGMA_X, 6.0 * SIGMA_X, 2000)
_BANANA_W1 = (
    np.exp(-0.5 * (_BANANA_X1_QUAD / SIGMA_X) ** 2) / (np.sqrt(2.0 * np.pi) * SIGMA_X)
) * (_BANANA_X1_QUAD[1] - _BANANA_X1_QUAD[0])
_BANANA_PDF_X2 = (
    np.exp(-0.5 * (_BANANA_X2_GRID[:, None] - B_BANANA * (_BANANA_X1_QUAD[None, :] ** 2)) ** 2)
    / np.sqrt(2.0 * np.pi)
) @ _BANANA_W1
_BANANA_CDF_X2 = np.zeros_like(_BANANA_X2_GRID)
_BANANA_CDF_X2[1:] = np.cumsum(0.5 * (_BANANA_PDF_X2[:-1] + _BANANA_PDF_X2[1:]) * np.diff(_BANANA_X2_GRID))
_BANANA_CDF_X2 /= _BANANA_CDF_X2[-1]


def banana_gradfun(X_np):
    a = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
    log_densidad = -0.5 * ((a[:, 0] / SIGMA_X) ** 2 + (a[:, 1] - B_BANANA * a[:, 0] ** 2) ** 2)
    grad = torch.autograd.grad(log_densidad.sum(), a)[0]
    return grad.detach().cpu().numpy()


def banana_plot_fn(a):
    return -0.5 * ((a[:, 0] / SIGMA_X) ** 2 + (a[:, 1] - B_BANANA * a[:, 0] ** 2) ** 2)


def banana_sample_ref(n_samples, rng):
    x1 = rng.normal(0.0, SIGMA_X, size=n_samples)
    x2 = rng.normal(B_BANANA * x1 ** 2, 1.0, size=n_samples)
    return np.column_stack((x1, x2))


def banana_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 5.0), size=(n_particles, 2))


def banana_test_functions(X):
    return np.column_stack([
        X[:, 0],
        X[:, 1],
        X[:, 0] ** 2,
        X[:, 1] - B_BANANA * (X[:, 0] ** 2),
        (np.abs(X[:, 0]) > 2.0).astype(np.float64),
        (X[:, 1] > 4.0).astype(np.float64),
    ])


def banana_marginal_1d_cdf(u_grid):
    return np.interp(u_grid, _BANANA_X2_GRID, _BANANA_CDF_X2, left=0.0, right=1.0)


# --- 2. Donut ---
R_DONUT = 3.0
SIGMA_DONUT = 0.5

_DONUT_R_GRID = np.linspace(0.0, R_DONUT + 10.0 * SIGMA_DONUT, 25000)
_DONUT_PDF_R = _DONUT_R_GRID * np.exp(-0.5 * ((_DONUT_R_GRID - R_DONUT) / SIGMA_DONUT) ** 2)
_DONUT_CDF_R = np.zeros_like(_DONUT_R_GRID)
_DONUT_CDF_R[1:] = np.cumsum(0.5 * (_DONUT_PDF_R[:-1] + _DONUT_PDF_R[1:]) * np.diff(_DONUT_R_GRID))
_DONUT_PDF_R /= _DONUT_CDF_R[-1]
_DONUT_CDF_R /= _DONUT_CDF_R[-1]


def donut_gradfun(X_np):
    norm_X = np.linalg.norm(X_np, axis=1, keepdims=True)
    norm_safe = np.maximum(norm_X, 1e-10)
    coef = -(norm_safe - R_DONUT) / ((SIGMA_DONUT ** 2) * norm_safe)
    return coef * X_np


def donut_plot_fn(a):
    norm_a = torch.norm(a, dim=1)
    return -0.5 * ((norm_a - R_DONUT) / SIGMA_DONUT) ** 2


def donut_sample_ref(n_samples, rng):
    radii = np.interp(rng.uniform(0.0, 1.0, size=n_samples), _DONUT_CDF_R, _DONUT_R_GRID)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def donut_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 0.0), size=(n_particles, 2))


def donut_test_functions(X):
    radii = np.linalg.norm(X, axis=1)
    angles = np.arctan2(X[:, 1], X[:, 0])
    return np.column_stack([
        radii,
        (radii - R_DONUT) ** 2,
        np.cos(angles),
        np.sin(angles),
        (radii > R_DONUT + SIGMA_DONUT).astype(np.float64),
        (radii < R_DONUT - SIGMA_DONUT).astype(np.float64),
    ])


def donut_marginal_1d_cdf(r_grid):
    return np.interp(r_grid, _DONUT_R_GRID, _DONUT_CDF_R, left=0.0, right=1.0)


# --- 3. Gaussian Mixture (4 componentes anisotrópicas) ---
GMM_MU = torch.tensor([
    [0.0, 8.0],
    [0.0, 2.0],
    [-3.0, 5.0],
    [3.0, 5.0],
], dtype=torch.float64)

GMM_W = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)

GMM_COV = torch.tensor([
    [[1.2, 0.0], [0.0, 0.01]],
    [[1.2, 0.0], [0.0, 0.01]],
    [[0.01, 0.0], [0.0, 2.0]],
    [[0.01, 0.0], [0.0, 2.0]],
], dtype=torch.float64)

GMM_PREC = torch.linalg.inv(GMM_COV)

_gmm_dets = np.array([np.linalg.det(GMM_COV[i].numpy()) for i in range(len(GMM_MU))])
GMM_TRUE_WEIGHTS = GMM_W.numpy() * np.sqrt(_gmm_dets)
GMM_TRUE_WEIGHTS /= np.sum(GMM_TRUE_WEIGHTS)


def gmm_gradfun(X_np):
    a = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
    log_componentes = []
    for i in range(len(GMM_MU)):
        diff = a - GMM_MU[i, :]
        exponent = -0.5 * torch.sum((diff @ GMM_PREC[i, :, :]) * diff, dim=1)
        log_componentes.append(torch.log(GMM_W[i]) + exponent)
    log_densidad = torch.logsumexp(torch.stack(log_componentes, dim=1), dim=1)
    grad = torch.autograd.grad(log_densidad.sum(), a)[0]
    return grad.detach().cpu().numpy()


def gmm_plot_fn(a):
    log_componentes = []
    for i in range(len(GMM_MU)):
        diff = a - GMM_MU[i, :]
        exponent = -0.5 * torch.sum((diff @ GMM_PREC[i, :, :]) * diff, dim=1)
        log_componentes.append(torch.log(GMM_W[i]) + exponent)
    return torch.logsumexp(torch.stack(log_componentes, dim=1), dim=1)


def gmm_sample_ref(n_samples, rng):
    comp_ids = rng.choice(len(GMM_MU), size=n_samples, p=GMM_TRUE_WEIGHTS)
    samples = np.zeros((n_samples, 2), dtype=np.float64)
    mu_np = GMM_MU.numpy()
    cov_np = GMM_COV.numpy()
    for k in range(len(GMM_MU)):
        mask = comp_ids == k
        count = int(np.sum(mask))
        if count > 0:
            samples[mask] = rng.multivariate_normal(mu_np[k], cov_np[k], size=count)
    return samples


def gmm_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 5.0), size=(n_particles, 2))


def gmm_mode_responsibilities(X):
    mu_np = GMM_MU.numpy()
    prec_np = GMM_PREC.numpy()
    w_np = GMM_W.numpy()
    log_resp = np.zeros((len(X), len(mu_np)), dtype=np.float64)
    for k in range(len(mu_np)):
        diff = X - mu_np[k]
        quad = np.sum((diff @ prec_np[k]) * diff, axis=1)
        log_resp[:, k] = np.log(w_np[k]) - 0.5 * quad
    log_resp -= np.max(log_resp, axis=1, keepdims=True)
    resp = np.exp(log_resp)
    resp /= np.sum(resp, axis=1, keepdims=True)
    return resp


def gmm_mode_weights(X, alpha=None):
    resp = gmm_mode_responsibilities(X)
    if alpha is None:
        return np.mean(resp, axis=0)
    w = np.asarray(alpha, dtype=np.float64)
    w = w / np.sum(w)
    return w @ resp


def gmm_test_functions(X):
    resp = gmm_mode_responsibilities(X)
    return np.column_stack([X[:, 0], X[:, 1], X[:, 0] ** 2, (X[:, 1] - 5.0) ** 2, resp])


def gmm_marginal_1d_cdf(x_grid):
    mu_x = GMM_MU.numpy()[:, 0]
    std_x = np.sqrt(GMM_COV.numpy()[:, 0, 0])
    cdf = np.zeros_like(x_grid, dtype=np.float64)
    for k in range(len(mu_x)):
        cdf += GMM_TRUE_WEIGHTS[k] * 0.5 * (1.0 + erf((x_grid - mu_x[k]) / (std_x[k] * np.sqrt(2.0))))
    return cdf


# --- 4. Unbalanced Bimodal (85% / 15%) ---
BIMOD_MU = np.array([
    [-3.5, 0.0],
    [3.5, 0.0],
], dtype=np.float64)
BIMOD_W = np.array([0.85, 0.15], dtype=np.float64)
BIMOD_VAR = 0.7
BIMOD_STD = np.sqrt(BIMOD_VAR)


def bimod_gradfun(X_np):
    d1 = X_np - BIMOD_MU[0]
    d2 = X_np - BIMOD_MU[1]
    lp1 = np.log(BIMOD_W[0]) - 0.5 * np.sum(d1 ** 2, axis=1) / BIMOD_VAR
    lp2 = np.log(BIMOD_W[1]) - 0.5 * np.sum(d2 ** 2, axis=1) / BIMOD_VAR
    m = np.maximum(lp1, lp2)
    e1 = np.exp(lp1 - m)
    e2 = np.exp(lp2 - m)
    z = e1 + e2
    resp1 = (e1 / z)[:, None]
    resp2 = (e2 / z)[:, None]
    return resp1 * (-d1 / BIMOD_VAR) + resp2 * (-d2 / BIMOD_VAR)


def bimod_plot_fn(a):
    mu1 = torch.tensor(BIMOD_MU[0], dtype=torch.float64)
    mu2 = torch.tensor(BIMOD_MU[1], dtype=torch.float64)
    lp1 = np.log(BIMOD_W[0]) - 0.5 * torch.sum((a - mu1) ** 2, dim=1) / BIMOD_VAR
    lp2 = np.log(BIMOD_W[1]) - 0.5 * torch.sum((a - mu2) ** 2, dim=1) / BIMOD_VAR
    return torch.logaddexp(lp1, lp2)


def bimod_sample_ref(n_samples, rng):
    n1 = int(rng.binomial(n_samples, BIMOD_W[0]))
    n2 = n_samples - n1
    s1 = rng.normal(loc=BIMOD_MU[0], scale=BIMOD_STD, size=(n1, 2))
    s2 = rng.normal(loc=BIMOD_MU[1], scale=BIMOD_STD, size=(n2, 2))
    samples = np.vstack([s1, s2])
    rng.shuffle(samples)
    return samples


def bimod_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 0.0), scale=2.5, size=(n_particles, 2))


def bimod_mode_responsibilities(X):
    d1 = X - BIMOD_MU[0]
    d2 = X - BIMOD_MU[1]
    lp1 = np.log(BIMOD_W[0]) - 0.5 * np.sum(d1 ** 2, axis=1) / BIMOD_VAR
    lp2 = np.log(BIMOD_W[1]) - 0.5 * np.sum(d2 ** 2, axis=1) / BIMOD_VAR
    m = np.maximum(lp1, lp2)
    e1 = np.exp(lp1 - m)
    e2 = np.exp(lp2 - m)
    z = e1 + e2
    return np.column_stack([e1 / z, e2 / z])


def bimod_mode_weights(X, alpha=None):
    resp = bimod_mode_responsibilities(X)
    if alpha is None:
        return np.mean(resp, axis=0)
    w = np.asarray(alpha, dtype=np.float64)
    w = w / np.sum(w)
    return w @ resp


def bimod_test_functions(X):
    resp = bimod_mode_responsibilities(X)
    return np.column_stack([
        X[:, 0],
        X[:, 1],
        X[:, 0] ** 2,
        X[:, 1] ** 2,
        resp[:, 0],
        (X[:, 0] > 0.0).astype(np.float64),
    ])


def bimod_marginal_1d_cdf(x_grid):
    c1 = 0.5 * (1.0 + erf((x_grid - BIMOD_MU[0, 0]) / (BIMOD_STD * np.sqrt(2.0))))
    c2 = 0.5 * (1.0 + erf((x_grid - BIMOD_MU[1, 0]) / (BIMOD_STD * np.sqrt(2.0))))
    return BIMOD_W[0] * c1 + BIMOD_W[1] * c2


# --- 5. Concentric Rings (75% interno R=1.5 / 25% externo R=4.5) ---
RING_R1, RING_S1, RING_P1 = 1.5, 0.35, 0.75
RING_R2, RING_S2, RING_P2 = 4.5, 0.45, 0.25
RING_TRUE_WEIGHTS = np.array([RING_P1, RING_P2], dtype=np.float64)

_RING_R_GRID = np.linspace(0.0, 20.0, 50000)
_RING_Z1 = 2.0 * np.pi * _trapz(_RING_R_GRID * np.exp(-0.5 * ((_RING_R_GRID - RING_R1) / RING_S1) ** 2), _RING_R_GRID)
_RING_Z2 = 2.0 * np.pi * _trapz(_RING_R_GRID * np.exp(-0.5 * ((_RING_R_GRID - RING_R2) / RING_S2) ** 2), _RING_R_GRID)
_RING_C1 = RING_P1 / _RING_Z1
_RING_C2 = RING_P2 / _RING_Z2

_RING_PDF_R = 2.0 * np.pi * _RING_R_GRID * (
    _RING_C1 * np.exp(-0.5 * ((_RING_R_GRID - RING_R1) / RING_S1) ** 2)
    + _RING_C2 * np.exp(-0.5 * ((_RING_R_GRID - RING_R2) / RING_S2) ** 2)
)
_RING_CDF_R = np.zeros_like(_RING_R_GRID)
_RING_CDF_R[1:] = np.cumsum(0.5 * (_RING_PDF_R[:-1] + _RING_PDF_R[1:]) * np.diff(_RING_R_GRID))
_RING_PDF_R /= _RING_CDF_R[-1]
_RING_CDF_R /= _RING_CDF_R[-1]


def rings_gradfun(X_np):
    norm_X = np.linalg.norm(X_np, axis=1, keepdims=True)
    norm_safe = np.maximum(norm_X, 1e-10)
    lp1 = np.log(_RING_C1) - 0.5 * ((norm_safe - RING_R1) / RING_S1) ** 2
    lp2 = np.log(_RING_C2) - 0.5 * ((norm_safe - RING_R2) / RING_S2) ** 2
    m = np.maximum(lp1, lp2)
    e1 = np.exp(lp1 - m)
    e2 = np.exp(lp2 - m)
    z = e1 + e2
    resp1 = e1 / z
    resp2 = e2 / z
    g1 = -(norm_safe - RING_R1) / ((RING_S1 ** 2) * norm_safe)
    g2 = -(norm_safe - RING_R2) / ((RING_S2 ** 2) * norm_safe)
    return (resp1 * g1 + resp2 * g2) * X_np


def rings_plot_fn(a):
    norm_a = torch.norm(a, dim=1)
    lp1 = np.log(_RING_C1) - 0.5 * ((norm_a - RING_R1) / RING_S1) ** 2
    lp2 = np.log(_RING_C2) - 0.5 * ((norm_a - RING_R2) / RING_S2) ** 2
    return torch.logaddexp(lp1, lp2)


def rings_sample_ref(n_samples, rng):
    radii = np.interp(rng.uniform(0.0, 1.0, size=n_samples), _RING_CDF_R, _RING_R_GRID)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def rings_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 0.0), scale=3.0, size=(n_particles, 2))


def rings_mode_responsibilities(X):
    r_val = np.linalg.norm(X, axis=1)
    lp1 = np.log(_RING_C1) - 0.5 * ((r_val - RING_R1) / RING_S1) ** 2
    lp2 = np.log(_RING_C2) - 0.5 * ((r_val - RING_R2) / RING_S2) ** 2
    m = np.maximum(lp1, lp2)
    e1 = np.exp(lp1 - m)
    e2 = np.exp(lp2 - m)
    z = e1 + e2
    return np.column_stack([e1 / z, e2 / z])


def rings_mode_weights(X, alpha=None):
    resp = rings_mode_responsibilities(X)
    if alpha is None:
        return np.mean(resp, axis=0)
    w = np.asarray(alpha, dtype=np.float64)
    w = w / np.sum(w)
    return w @ resp


def rings_test_functions(X):
    radii = np.linalg.norm(X, axis=1)
    angles = np.arctan2(X[:, 1], X[:, 0])
    resp = rings_mode_responsibilities(X)
    return np.column_stack([
        radii,
        radii ** 2,
        np.cos(angles),
        np.sin(angles),
        resp[:, 0],
        (radii > 3.0).astype(np.float64),
    ])


def rings_marginal_1d_cdf(r_grid):
    return np.interp(r_grid, _RING_R_GRID, _RING_CDF_R, left=0.0, right=1.0)


# --- 6. Heavy-Tailed 2D Student-t (nu=2.5, sigma=1.0) ---
T2D_NU = 2.5
T2D_SIGMA = 1.0


def t2d_gradfun(X_np):
    r2 = np.sum(X_np ** 2, axis=1, keepdims=True)
    coef = -(T2D_NU + 2.0) / (T2D_NU * (T2D_SIGMA ** 2) + r2)
    return coef * X_np


def t2d_plot_fn(a):
    r2 = torch.sum(a ** 2, dim=1)
    log_c = -np.log(2.0 * np.pi * (T2D_SIGMA ** 2))
    return log_c - 0.5 * (T2D_NU + 2.0) * torch.log1p(r2 / (T2D_NU * (T2D_SIGMA ** 2)))


def t2d_sample_ref(n_samples, rng):
    g = rng.chisquare(df=T2D_NU, size=n_samples) / T2D_NU
    z = rng.normal(size=(n_samples, 2))
    return T2D_SIGMA * z / np.sqrt(g[:, None])


def t2d_init_particles(n_particles, rng):
    # Inicialización amplia para poblar tanto el núcleo como la cola lejana
    return rng.normal(loc=(0.0, 0.0), scale=3.5, size=(n_particles, 2))


def t2d_test_fns(X):
    radii = np.linalg.norm(X, axis=1)
    return np.column_stack([
        X[:, 0],
        X[:, 1],
        radii,
        np.log1p(radii ** 2),
        (radii > 4.0).astype(np.float64),
        (radii > 6.0).astype(np.float64),
        (radii > 8.0).astype(np.float64),
    ])


def t2d_marginal_1d_cdf(r_grid):
    return 1.0 - (1.0 + (r_grid ** 2) / (T2D_NU * (T2D_SIGMA ** 2))) ** (-0.5 * T2D_NU)


# --- 7. HeavyTailCoreHalo (80% núcleo t_3 + 20% halo t_2.5) ---
HT_W = np.array([0.80, 0.20], dtype=np.float64)
HT_NU = np.array([3.0, 2.5], dtype=np.float64)
HT_SIGMA = np.array([0.6, 3.0], dtype=np.float64)
HT_LOG_C = np.log(HT_W) - np.log(2.0 * np.pi * (HT_SIGMA ** 2))


def ht_mix_gradfun(X_np):
    r2 = np.sum(X_np ** 2, axis=1, keepdims=True)
    lp1 = HT_LOG_C[0] - 0.5 * (HT_NU[0] + 2.0) * np.log1p(r2 / (HT_NU[0] * HT_SIGMA[0] ** 2))
    lp2 = HT_LOG_C[1] - 0.5 * (HT_NU[1] + 2.0) * np.log1p(r2 / (HT_NU[1] * HT_SIGMA[1] ** 2))
    m = np.maximum(lp1, lp2)
    e1 = np.exp(lp1 - m)
    e2 = np.exp(lp2 - m)
    z = e1 + e2
    g1 = -(HT_NU[0] + 2.0) / (HT_NU[0] * HT_SIGMA[0] ** 2 + r2)
    g2 = -(HT_NU[1] + 2.0) / (HT_NU[1] * HT_SIGMA[1] ** 2 + r2)
    return ((e1 / z) * g1 + (e2 / z) * g2) * X_np


def ht_mix_plot_fn(a):
    r2 = torch.sum(a ** 2, dim=1)
    lp1 = float(HT_LOG_C[0]) - 0.5 * float(HT_NU[0] + 2.0) * torch.log1p(
        r2 / float(HT_NU[0] * HT_SIGMA[0] ** 2)
    )
    lp2 = float(HT_LOG_C[1]) - 0.5 * float(HT_NU[1] + 2.0) * torch.log1p(
        r2 / float(HT_NU[1] * HT_SIGMA[1] ** 2)
    )
    return torch.logaddexp(lp1, lp2)


def ht_mix_sample_ref(n_samples, rng):
    n1 = int(rng.binomial(n_samples, HT_W[0]))
    n2 = n_samples - n1
    parts = []
    for n_k, nu_k, sig_k in [(n1, HT_NU[0], HT_SIGMA[0]), (n2, HT_NU[1], HT_SIGMA[1])]:
        if n_k > 0:
            g = rng.chisquare(df=nu_k, size=n_k) / nu_k
            z = rng.normal(size=(n_k, 2))
            parts.append(sig_k * z / np.sqrt(g[:, None]))
    samples = np.vstack(parts)
    rng.shuffle(samples)
    return samples


def ht_mix_init_particles(n_particles, rng):
    return rng.normal(loc=(0.0, 0.0), scale=4.0, size=(n_particles, 2))


def ht_mix_test_fns(X):
    radii = np.linalg.norm(X, axis=1)
    return np.column_stack([
        X[:, 0],
        X[:, 1],
        radii,
        np.log1p(radii ** 2),
        (radii > 4.0).astype(np.float64),
        (radii > 8.0).astype(np.float64),
        (radii > 12.0).astype(np.float64),
    ])


def ht_mix_marginal_1d_cdf(r_grid):
    c1 = 1.0 - (1.0 + (r_grid ** 2) / (HT_NU[0] * HT_SIGMA[0] ** 2)) ** (-0.5 * HT_NU[0])
    c2 = 1.0 - (1.0 + (r_grid ** 2) / (HT_NU[1] * HT_SIGMA[1] ** 2)) ** (-0.5 * HT_NU[1])
    return HT_W[0] * c1 + HT_W[1] * c2


DISTRIBUTIONS = {
    "Banana": {
        "gradfun": banana_gradfun,
        "plot_fn": banana_plot_fn,
        "sample_ref": banana_sample_ref,
        "init_particles": banana_init_particles,
        "test_fns": banana_test_functions,
        "x_grid": np.linspace(-6.5, 6.5, 80),
        "y_grid": np.linspace(-4.0, 14.0, 80),
        "include_radial_quantiles": False,
        "mode_weights_fn": None,
        "true_mode_weights": None,
        "marginal_1d": {
            "extract": lambda X: X[:, 1],
            "grid": np.linspace(-4.0, 14.0, 400),
            "true_cdf": banana_marginal_1d_cdf,
        },
    },
    "Donut": {
        "gradfun": donut_gradfun,
        "plot_fn": donut_plot_fn,
        "sample_ref": donut_sample_ref,
        "init_particles": donut_init_particles,
        "test_fns": donut_test_functions,
        "x_grid": np.linspace(-6.0, 6.0, 80),
        "y_grid": np.linspace(-6.0, 6.0, 80),
        "include_radial_quantiles": True,
        "mode_weights_fn": None,
        "true_mode_weights": None,
        "marginal_1d": {
            "extract": lambda X: np.linalg.norm(X, axis=1),
            "grid": np.linspace(0.0, 6.0, 400),
            "true_cdf": donut_marginal_1d_cdf,
        },
    },
    "GaussianMixture": {
        "gradfun": gmm_gradfun,
        "plot_fn": gmm_plot_fn,
        "sample_ref": gmm_sample_ref,
        "init_particles": gmm_init_particles,
        "test_fns": gmm_test_functions,
        "x_grid": np.linspace(-4.5, 4.5, 80),
        "y_grid": np.linspace(0.5, 9.5, 80),
        "include_radial_quantiles": False,
        "mode_weights_fn": gmm_mode_weights,
        "true_mode_weights": GMM_TRUE_WEIGHTS,
        "marginal_1d": {
            "extract": lambda X: X[:, 0],
            "grid": np.linspace(-4.5, 4.5, 400),
            "true_cdf": gmm_marginal_1d_cdf,
        },
    },
    "UnbalancedBimodal": {
        "gradfun": bimod_gradfun,
        "plot_fn": bimod_plot_fn,
        "sample_ref": bimod_sample_ref,
        "init_particles": bimod_init_particles,
        "test_fns": bimod_test_functions,
        "x_grid": np.linspace(-7.5, 7.5, 80),
        "y_grid": np.linspace(-4.5, 4.5, 80),
        "include_radial_quantiles": False,
        "mode_weights_fn": bimod_mode_weights,
        "true_mode_weights": BIMOD_W,
        "marginal_1d": {
            "extract": lambda X: X[:, 0],
            "grid": np.linspace(-7.5, 7.5, 400),
            "true_cdf": bimod_marginal_1d_cdf,
        },
    },
    "ConcentricRings": {
        "gradfun": rings_gradfun,
        "plot_fn": rings_plot_fn,
        "sample_ref": rings_sample_ref,
        "init_particles": rings_init_particles,
        "test_fns": rings_test_functions,
        "x_grid": np.linspace(-7.5, 7.5, 80),
        "y_grid": np.linspace(-7.5, 7.5, 80),
        "include_radial_quantiles": True,
        "mode_weights_fn": rings_mode_weights,
        "true_mode_weights": RING_TRUE_WEIGHTS,
        "marginal_1d": {
            "extract": lambda X: np.linalg.norm(X, axis=1),
            "grid": np.linspace(0.0, 7.2, 400),
            "true_cdf": rings_marginal_1d_cdf,
        },
    },
    "StudentT2D": {
        "gradfun": t2d_gradfun,
        "plot_fn": t2d_plot_fn,
        "sample_ref": t2d_sample_ref,
        "init_particles": t2d_init_particles,
        "test_fns": t2d_test_fns,
        "x_grid": np.linspace(-12.0, 12.0, 80),
        "y_grid": np.linspace(-12.0, 12.0, 80),
        "include_radial_quantiles": True,
        "mode_weights_fn": None,
        "true_mode_weights": None,
        "marginal_1d": {
            "extract": lambda X: np.linalg.norm(X, axis=1),
            "grid": np.linspace(0.0, 12.0, 400),
            "true_cdf": t2d_marginal_1d_cdf,
        },
    },
    "HeavyTailCoreHalo": {
        "gradfun": ht_mix_gradfun,
        "plot_fn": ht_mix_plot_fn,
        "sample_ref": ht_mix_sample_ref,
        "init_particles": ht_mix_init_particles,
        "test_fns": ht_mix_test_fns,
        "x_grid": np.linspace(-18.0, 18.0, 80),
        "y_grid": np.linspace(-18.0, 18.0, 80),
        "include_radial_quantiles": True,
        "mode_weights_fn": None,
        "true_mode_weights": None,
        "marginal_1d": {
            "extract": lambda X: np.linalg.norm(X, axis=1),
            "grid": np.linspace(0.0, 18.0, 400),
            "true_cdf": ht_mix_marginal_1d_cdf,
        },
    },
}


# ======================================================================
# MÉTRICAS Y ESTIMADOR KDE 2D RÁPIDO (EVALUADO CADA 50 ITERACIONES)
# ======================================================================

def _measure_weights(n, alpha, is_weighted):
    if is_weighted and alpha is not None:
        w = np.asarray(alpha, dtype=np.float64)
        return w / np.sum(w)
    return np.full(n, 1.0 / n, dtype=np.float64)


def evaluate_kde_2d_grid(X, alpha, grid_pts, grid_shape, dx, dy, kde_h0, is_weighted=True):
    """
    Calcula la KDE isotrópica 2D normalizada sobre una malla precalculada.
    Se invoca únicamente cada 50 iteraciones para minimizar el costo computacional.
    """
    w = _measure_weights(len(X), alpha, is_weighted)
    neff = float(1.0 / max(float(np.sum(w ** 2)), 1e-12))
    h = float(kde_h0 * (neff ** (-1.0 / 6.0)))

    dist_sq = cdist(grid_pts, X, "sqeuclidean")
    dens = (np.exp(-0.5 * dist_sq / (h ** 2)) @ w) / (2.0 * np.pi * (h ** 2))
    kde_vals = dens.reshape(grid_shape)
    kde_norm = kde_vals / max(float(np.sum(kde_vals)) * dx * dy, 1e-12)
    return kde_norm, h, neff


def make_sliced_projections(dim, n_proj, seed=999):
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_proj, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def evaluate_empirical_cdf_1d(u_vals, alpha, u_grid, is_weighted=True):
    w = _measure_weights(len(u_vals), alpha, is_weighted)
    order = np.argsort(u_vals)
    u_sorted = u_vals[order]
    cdf_sorted = np.cumsum(w[order])
    idx = np.searchsorted(u_sorted, u_grid, side="right") - 1
    out = np.zeros_like(u_grid, dtype=np.float64)
    valid = idx >= 0
    out[valid] = cdf_sorted[idx[valid]]
    return out


def compute_ks_1d(X, alpha, marginal_spec, is_weighted=True):
    u_vals = marginal_spec["extract"](X)
    u_grid = marginal_spec["grid"]
    emp_cdf = evaluate_empirical_cdf_1d(u_vals, alpha, u_grid, is_weighted=is_weighted)
    true_cdf = marginal_spec["true_cdf"](u_grid)
    return float(np.max(np.abs(emp_cdf - true_cdf)))


def compute_ksd(X, alpha, gradfun, h=1.0, is_weighted=True):
    w = _measure_weights(len(X), alpha, is_weighted)
    scores = gradfun(X)
    d = X.shape[1]
    dist_sq = cdist(X, X, "sqeuclidean")
    K = np.exp(-dist_sq / h)

    s_dot_x = np.sum(scores * X, axis=1)
    s_i_dot_diff = s_dot_x[:, None] - (scores @ X.T)
    s_j_dot_diff = (X @ scores.T) - s_dot_x[None, :]

    t1 = (scores @ scores.T) * K
    t2 = (2.0 / h) * s_i_dot_diff * K
    t3 = -(2.0 / h) * s_j_dot_diff * K
    t4 = ((2.0 * d / h) - (4.0 * dist_sq / (h ** 2))) * K

    U = t1 + t2 + t3 + t4
    ksd_sq = float(w @ U @ w)
    return float(np.sqrt(max(0.0, ksd_sq)))


def precompute_mmd_ref(Y_ref, bandwidths=MMD_BANDWIDTHS):
    dist_sq_yy = cdist(Y_ref, Y_ref, "sqeuclidean")
    ref_term = 0.0
    for h in bandwidths:
        ref_term += np.mean(np.exp(-dist_sq_yy / h))
    return float(ref_term / len(bandwidths))


def compute_mmd(X, alpha, Y_ref, mmd_ref_term, bandwidths=MMD_BANDWIDTHS, is_weighted=True):
    w = _measure_weights(len(X), alpha, is_weighted)
    dist_sq_xx = cdist(X, X, "sqeuclidean")
    dist_sq_xy = cdist(X, Y_ref, "sqeuclidean")

    mmd_sq = 0.0
    for h in bandwidths:
        k_xx = np.exp(-dist_sq_xx / h)
        k_xy = np.exp(-dist_sq_xy / h)
        term_xx = float(w @ k_xx @ w)
        term_xy = float(np.mean(w @ k_xy))
        mmd_sq += term_xx - 2.0 * term_xy

    mmd_sq = (mmd_sq / len(bandwidths)) + mmd_ref_term
    return float(np.sqrt(max(0.0, mmd_sq)))


def compute_sliced_wasserstein(X, alpha, Y_ref, projections, is_weighted=True):
    u_weights = _measure_weights(len(X), alpha, True) if is_weighted else None
    proj_x = X @ projections.T
    proj_y = Y_ref @ projections.T
    dists = [
        wasserstein_distance(proj_x[:, j], proj_y[:, j], u_weights=u_weights)
        for j in range(projections.shape[0])
    ]
    return float(np.mean(dists))


def weighted_quantiles_1d(values, quantiles, weights=None):
    if weights is None:
        return np.quantile(values, quantiles)
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
    cdf /= np.sum(w_sorted)
    return np.interp(quantiles, cdf, v_sorted)


def compute_quantile_error(X, alpha, ref_quantiles, include_radial=False, is_weighted=True):
    w = _measure_weights(len(X), alpha, True) if is_weighted else None
    est_q = [
        weighted_quantiles_1d(X[:, 0], QUANTILE_LEVELS, w),
        weighted_quantiles_1d(X[:, 1], QUANTILE_LEVELS, w),
    ]
    if include_radial:
        est_q.append(weighted_quantiles_1d(np.linalg.norm(X, axis=1), QUANTILE_LEVELS, w))
    est_q = np.concatenate(est_q)
    return float(np.mean(np.abs(est_q - ref_quantiles)))


def compute_expectation_error(X, alpha, test_fns, ref_exp_mean, ref_exp_std, is_weighted=True):
    vals = test_fns(X)
    if is_weighted:
        w = _measure_weights(len(X), alpha, True)
        est = w @ vals
    else:
        est = np.mean(vals, axis=0)
    z_err = (est - ref_exp_mean) / np.maximum(ref_exp_std, 1e-8)
    return float(np.sqrt(np.mean(z_err ** 2)))


# ======================================================================
# EMPAREJAMIENTO ISO-TIME E INTERPOLACIÓN ISO-ACCURACY
# ======================================================================

def select_isotime_pairs(rows_svgd, rows_wfr, min_n_wfr=60):
    """
    Empareja ejecuciones de W-FR SVGD (pocas partículas ponderadas, N >= min_n_wfr)
    con ejecuciones de SVGD Classic (más partículas uniformes) de tiempo de reloj similar.
    """
    def _build_candidates(min_n, require_fewer=True):
        cands = []
        for rw in rows_wfr:
            if rw["N"] < min_n:
                continue
            for rs in rows_svgd:
                if require_fewer and not (rw["N"] < rs["N"]):
                    continue
                log_ratio = abs(
                    np.log(max(rw["stopped_time_s"], 1e-9) / max(rs["stopped_time_s"], 1e-9))
                )
                cands.append((log_ratio, rw, rs))
        cands.sort(key=lambda item: item[0])
        return cands

    primary = (
        _build_candidates(min_n=min_n_wfr, require_fewer=True)
        or _build_candidates(min_n=0, require_fewer=True)
        or _build_candidates(min_n=0, require_fewer=False)
    )
    return primary[0][1], primary[0][2]


def interpolate_budget_for_target(x_vals, y_vals, target_y):
    x_arr = np.asarray(x_vals, dtype=np.float64)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    if y_arr[0] <= target_y:
        return float(x_arr[0])
    for idx in range(1, len(x_arr)):
        if y_arr[idx] <= target_y:
            y0, y1 = y_arr[idx - 1], y_arr[idx]
            lx0, lx1 = np.log10(max(x_arr[idx - 1], 1e-12)), np.log10(max(x_arr[idx], 1e-12))
            if y0 == y1:
                return float(x_arr[idx])
            frac = (y0 - target_y) / (y0 - y1)
            return float(10.0 ** (lx0 + frac * (lx1 - lx0)))
    return np.nan


# ======================================================================
# EJECUCIÓN CON CRITERIO DE PARO POR KDE CADA 50 ITERACIONES + MAX_ITERS
# ======================================================================

class _EarlyStopKDE(Exception):
    def __init__(self, X, alpha):
        self.X = X
        self.alpha = alpha


def warmup_numba():
    dummy_X = np.random.normal(size=(8, 2))
    dummy_alpha = np.ones(8) / 8.0
    dummy_diff = dummy_X[:, None, :] - dummy_X[None, :, :]
    dummy_kji = np.exp(-np.sum(dummy_diff ** 2, axis=-1) / 0.2)
    _ = wfr_svgd._calcular_suma2z_paralelo(
        dummy_diff, dummy_kji, np.zeros_like(dummy_X), dummy_alpha,
        0.2, np.sqrt(0.1), np.sqrt(np.pi * 0.2), 1e-10
    )


def run_until_kde_convergence(
    max_iteraciones,
    X0,
    alpha0,
    gradfun,
    r,
    epsi,
    wfr,
    usar_adam,
    grid_pts,
    grid_shape,
    dx,
    dy,
    kde_h0,
    kde_eps=KDE_STOP_EPSILON,
    patience_checks=KDE_PATIENCE_CHECKS,
    min_stop_step=MIN_STOP_STEP,
    bw_method=0.15,
    silence_stdout=SILENCE_INNER_PRINTS,
):
    """
    Ejecuta SVGD_Optimizado hasta que:
      1) ||KDE_t - KDE_{t-50}||_L1 < kde_eps durante patience_checks ventanas seguidas
         (evaluado SOLO cada 50 iteraciones para minimizar el costo computacional), o
      2) Se alcance el límite max_iteraciones.
    """
    kde_prev, h_init, neff_init = evaluate_kde_2d_grid(
        X0, alpha0, grid_pts, grid_shape, dx, dy, kde_h0, is_weighted=wfr
    )
    snapshots = [(0, 0.0, X0.copy(), alpha0.copy())]
    kde_deltas = [np.nan]

    step_counter = [0]
    callback_overhead = [0.0]
    streak = [0]
    stop_reason = ["max_iters"]
    last_kde_state = [kde_prev, h_init, neff_init]
    dummy_grid = np.zeros((2, 2))

    original_plot_fn = wfr_svgd.plot_side_by_side
    t_start = [0.0]

    def _capture_snapshot_and_check_kde(X, alpha, Xg, Yg, pdf, tiempo_total_inicio, bw_method=0.1):
        # SVGD_Optimizado invoca este callback exactamente cada 50 iteraciones
        cb_t0 = time.perf_counter()
        step_counter[0] += 50
        elapsed_pure = (cb_t0 - t_start[0]) - callback_overhead[0]

        kde_curr, h_curr, neff_curr = evaluate_kde_2d_grid(
            X, alpha, grid_pts, grid_shape, dx, dy, kde_h0, is_weighted=wfr
        )
        delta_l1 = float(np.sum(np.abs(kde_curr - last_kde_state[0])) * dx * dy)

        last_kde_state[0] = kde_curr
        last_kde_state[1] = h_curr
        last_kde_state[2] = neff_curr
        snapshots.append((step_counter[0], elapsed_pure, X.copy(), alpha.copy()))
        kde_deltas.append(delta_l1)

        if step_counter[0] >= min_stop_step and delta_l1 < kde_eps:
            streak[0] += 1
        else:
            streak[0] = 0

        callback_overhead[0] += time.perf_counter() - cb_t0

        if streak[0] >= patience_checks:
            stop_reason[0] = "kde_epsilon"
            raise _EarlyStopKDE(X.copy(), alpha.copy())

    wfr_svgd.plot_side_by_side = _capture_snapshot_and_check_kde
    try:
        ctx = contextlib.redirect_stdout(io.StringIO()) if silence_stdout else contextlib.nullcontext()
        with ctx:
            t_start[0] = time.perf_counter()
            try:
                X_final, alpha_final = wfr_svgd.SVGD_Optimizado(
                    iteraciones=max_iteraciones,
                    X=X0.copy(),
                    alpha=alpha0.copy(),
                    batched_gradfun=gradfun,
                    r=r,
                    epsi=epsi,
                    Xg=dummy_grid,
                    Yg=dummy_grid,
                    pdf=dummy_grid,
                    tiempo_total_inicio=time.time(),
                    wfr=wfr,
                    usar_adam=usar_adam,
                    usar_heuristica=False,
                    bw_method=bw_method,
                )
            except _EarlyStopKDE as esc:
                X_final, alpha_final = esc.X, esc.alpha
            t_total = (time.perf_counter() - t_start[0]) - callback_overhead[0]
    finally:
        wfr_svgd.plot_side_by_side = original_plot_fn

    if snapshots[-1][0] != max_iteraciones and stop_reason[0] == "max_iters":
        kde_curr, h_curr, neff_curr = evaluate_kde_2d_grid(
            X_final, alpha_final, grid_pts, grid_shape, dx, dy, kde_h0, is_weighted=wfr
        )
        delta_l1 = float(np.sum(np.abs(kde_curr - last_kde_state[0])) * dx * dy)
        last_kde_state[0] = kde_curr
        last_kde_state[1] = h_curr
        last_kde_state[2] = neff_curr
        snapshots.append((max_iteraciones, t_total, X_final.copy(), alpha_final.copy()))
        kde_deltas.append(delta_l1)

    return {
        "snapshots": snapshots,
        "kde_deltas": np.array(kde_deltas, dtype=np.float64),
        "stopped_step": int(snapshots[-1][0]),
        "stopped_time_s": float(snapshots[-1][1]),
        "stop_reason": stop_reason[0],
        "final_kde_delta": float(kde_deltas[-1]),
        "final_kde_norm": last_kde_state[0],
        "final_kde_h": float(last_kde_state[1]),
        "final_neff": float(last_kde_state[2]),
    }


def evaluate_snapshots(
    snapshots,
    kde_deltas,
    dist_info,
    Y_ref,
    mmd_ref_term,
    ref_quantiles,
    ref_exp_mean,
    ref_exp_std,
    projections,
    ksd_h,
    is_weighted,
):
    has_modes = dist_info["mode_weights_fn"] is not None
    include_radial = dist_info["include_radial_quantiles"]
    marginal_spec = dist_info["marginal_1d"]

    records = {
        "steps": [],
        "times": [],
        "kde_delta": list(kde_deltas),
        "ksd": [],
        "mmd": [],
        "sw": [],
        "quantile_err": [],
        "expectation_err": [],
        "ks_1d": [],
    }
    if has_modes:
        records["mode_tv"] = []

    gradfun = dist_info["gradfun"]
    test_fns = dist_info["test_fns"]
    mode_fn = dist_info["mode_weights_fn"]
    true_mw = dist_info["true_mode_weights"]

    for step, elapsed, X, alpha in snapshots:
        records["steps"].append(step)
        records["times"].append(elapsed)
        records["ksd"].append(compute_ksd(X, alpha, gradfun, h=ksd_h, is_weighted=is_weighted))
        records["mmd"].append(compute_mmd(X, alpha, Y_ref, mmd_ref_term, is_weighted=is_weighted))
        records["sw"].append(compute_sliced_wasserstein(X, alpha, Y_ref, projections, is_weighted=is_weighted))
        records["quantile_err"].append(
            compute_quantile_error(X, alpha, ref_quantiles, include_radial=include_radial, is_weighted=is_weighted)
        )
        records["expectation_err"].append(
            compute_expectation_error(X, alpha, test_fns, ref_exp_mean, ref_exp_std, is_weighted=is_weighted)
        )
        records["ks_1d"].append(compute_ks_1d(X, alpha, marginal_spec, is_weighted=is_weighted))
        if has_modes:
            mw = mode_fn(X, alpha if is_weighted else None)
            records["mode_tv"].append(float(0.5 * np.sum(np.abs(mw - true_mw))))

    for k in records:
        records[k] = np.array(records[k])
    return records


# ======================================================================
# VISUALIZACIÓN
# ======================================================================

def plot_same_n_curves(dist_name, opt_label, shared_ns, method_results, out_dir):
    ns = np.array(sorted(shared_ns))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(
        f"{dist_name} ({opt_label}) — Calidad en Paro por KDE (eps={KDE_STOP_EPSILON:g}) a Igual N",
        fontweight="bold",
    )

    panels = [
        ("mmd", "mmd_std", "Multi-scale MMD Convergido (menor = mejor)"),
        ("sw", "sw_std", "Sliced Wasserstein W1 Convergido (menor = mejor)"),
        ("ks_1d", "ks_1d_std", "KS Marginal 1D Convergido (menor = mejor)"),
    ]

    for ax, (key, std_key, title) in zip(axes, panels):
        s_mean = np.array([method_results["svgd"][n][key] for n in ns])
        s_std = np.array([method_results["svgd"][n][std_key] for n in ns])
        w_mean = np.array([method_results["wfr"][n][key] for n in ns])
        w_std = np.array([method_results["wfr"][n][std_key] for n in ns])

        ax.plot(ns, s_mean, "o--", color="#1f77b4", linewidth=2, label="SVGD Classic (Uniforme 1/N)")
        ax.fill_between(ns, np.maximum(0.0, s_mean - s_std), s_mean + s_std, color="#1f77b4", alpha=0.15)

        ax.plot(ns, w_mean, "s-", color="#d62728", linewidth=2.2, label="W-FR SVGD (Ponderado)")
        ax.fill_between(ns, np.maximum(0.0, w_mean - w_std), w_mean + w_std, color="#d62728", alpha=0.15)

        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Número de Partículas N (Igual para ambos)")
        ax.set_xticks(ns)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"same_n_converged_{dist_name}.png"), dpi=200)
    plt.close(fig)


def plot_same_n_trajectories(dist_name, opt_label, shared_ns, traj_lookup, out_dir):
    ns_to_show = [shared_ns[0], shared_ns[len(shared_ns) // 2], shared_ns[-1]]
    fig, axes = plt.subplots(2, len(ns_to_show), figsize=(5.2 * len(ns_to_show), 8.0), sharex=True)
    fig.suptitle(f"{dist_name} ({opt_label}) — Trayectorias hasta Paro KDE a Igual N", fontweight="bold")

    for col, n_val in enumerate(ns_to_show):
        max_step_n = max(
            int(r["steps"][-1])
            for m_key in ("svgd", "wfr")
            for r in traj_lookup[(n_val, m_key)]
        )
        common_steps = np.arange(0, max_step_n + 1, 50)

        for row_idx, (metric_key, ylabel) in enumerate([("mmd", "Multi-scale MMD (log)"), ("sw", "Sliced Wasserstein W1 (log)")]):
            ax = axes[row_idx, col]
            for method_key, label, color, ls in [
                ("svgd", "SVGD Classic", "#1f77b4", "--"),
                ("wfr", "W-FR SVGD", "#d62728", "-"),
            ]:
                runs = traj_lookup[(n_val, method_key)]
                padded_vals = []
                for r in runs:
                    arr = np.full(len(common_steps), r[metric_key][-1], dtype=np.float64)
                    arr[:len(r[metric_key])] = r[metric_key]
                    padded_vals.append(arr)
                vals = np.array(padded_vals)
                m = np.mean(vals, axis=0)
                s = np.std(vals, axis=0)
                ax.plot(common_steps, m, linestyle=ls, color=color, linewidth=2.0, label=label)
                ax.fill_between(common_steps, np.maximum(1e-5, m - s), m + s, color=color, alpha=0.15)

            ax.set_yscale("log")
            ax.grid(True, which="both", alpha=0.25)
            if row_idx == 0:
                ax.set_title(f"N = {n_val} partículas")
                ax.legend(fontsize=8.5)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row_idx == 1:
                ax.set_xlabel("Iteración (evaluación cada 50)")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"same_n_trajectories_{dist_name}.png"), dpi=200)
    plt.close(fig)


def plot_particle_pair_2x2(
    dist_name,
    opt_label,
    n_svgd,
    n_wfr,
    Xg,
    Yg,
    grid_pts,
    dx,
    dy,
    true_density_norm,
    kde_h0,
    s_agg,
    w_agg,
    final_states_seed0,
    subtitle_mode,
    filename,
    out_dir,
):
    """
    Gráfica 2x2 de ubicación de partículas y densidad KDE con escala de densidad
    unificada (0 a vmax) entre la densidad real y ambas estimaciones KDE.
    """
    X_s, a_s, kde_l1_s, h_s, neff_s = final_states_seed0[("svgd", n_svgd)]
    X_w, a_w, kde_l1_w, h_w, neff_w = final_states_seed0[("wfr", n_wfr)]

    kde_s, _, _ = evaluate_kde_2d_grid(X_s, a_s, grid_pts, Xg.shape, dx, dy, kde_h0, is_weighted=False)
    kde_w, _, _ = evaluate_kde_2d_grid(X_w, a_w, grid_pts, Xg.shape, dx, dy, kde_h0, is_weighted=True)

    vmax = float(max(np.max(true_density_norm), np.max(kde_s), np.max(kde_w)))
    levels = np.linspace(0.0, vmax, 80)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.6))

    for col_idx, (is_wfr, agg_info, X, alpha, kde_grid, kde_l1, h_val, neff_val) in enumerate([
        (False, s_agg, X_s, a_s, kde_s, kde_l1_s, h_s, neff_s),
        (True,  w_agg, X_w, a_w, kde_w, kde_l1_w, h_w, neff_w),
    ]):
        # --- Fila 0: Densidad verdadera normalizada + partículas ---
        ax0 = axes[0, col_idx]
        c_true = ax0.contourf(Xg, Yg, true_density_norm, cmap="viridis", levels=levels, vmin=0.0, vmax=vmax)
        if is_wfr:
            rel_mass = len(X) * alpha
            sizes = np.clip(40.0 * rel_mass, 12.0, 200.0)
            sc = ax0.scatter(
                X[:, 0], X[:, 1], c=rel_mass, s=sizes,
                cmap="coolwarm", edgecolor="white", linewidth=0.55, alpha=0.92
            )
            fig.colorbar(sc, ax=ax0, label="Relative Particle Mass (N * alpha)")
            ax0.set_title(
                f"W-FR SVGD ({opt_label}) | N={len(X)} (Neff={neff_val:.1f}) | "
                f"{agg_info['stopped_time_s']:.2f}s (step {agg_info['stopped_step']:.0f})\n"
                f"MMD={agg_info['mmd']:.4f}, SW={agg_info['sw']:.4f}, KS={agg_info['ks_1d']:.4f}"
            )
        else:
            fig.colorbar(c_true, ax=ax0, label="True Density (Shared Scale)")
            ax0.scatter(
                X[:, 0], X[:, 1], color="#f0f4ff", s=40,
                edgecolor="#1f77b4", linewidth=0.7, alpha=0.82,
                label=f"Uniform weight (1/{len(X)})"
            )
            ax0.legend(loc="upper right", fontsize=8.5, framealpha=0.88)
            ax0.set_title(
                f"SVGD Classic ({opt_label}) | N={len(X)} Uniform | "
                f"{agg_info['stopped_time_s']:.2f}s (step {agg_info['stopped_step']:.0f})\n"
                f"MMD={agg_info['mmd']:.4f}, SW={agg_info['sw']:.4f}, KS={agg_info['ks_1d']:.4f}"
            )

        # --- Fila 1: KDE isotrópica adaptativa en la misma escala de color ---
        ax1 = axes[1, col_idx]
        c_kde = ax1.contourf(Xg, Yg, kde_grid, cmap="viridis", levels=levels, vmin=0.0, vmax=vmax)
        fig.colorbar(c_kde, ax=ax1, label="Estimated Density (Shared Scale)")
        kde_kind = "Weighted Iso-KDE" if is_wfr else "Unweighted Iso-KDE"
        ax1.set_title(
            f"{kde_kind} (N={len(X)}, Neff={neff_val:.1f}, h={h_val:.2f})\n"
            f"L1 Error = {kde_l1:.3f} (Mean across seeds = {agg_info['kde_l1']:.3f})"
        )

    fig.suptitle(
        f"{dist_name} ({opt_label}) — {subtitle_mode} (Unified Density Scale 0 to {vmax:.3f})\n"
        f"SVGD Classic (N={n_svgd}, Uniform) vs. W-FR SVGD (N={n_wfr}, Weighted)",
        fontsize=12.2, fontweight="bold", y=0.992
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(os.path.join(out_dir, filename), dpi=160)
    plt.close(fig)


def plot_pareto_frontiers(dist_name, opt_label, rows_svgd, rows_wfr, out_dir):
    """
    Gráfica 3x2 en escala log-log:
      - Columna izquierda: Precisión (MMD, SW, Quantile/Tail Error) vs. N (malla asimétrica completa).
      - Columna derecha: Frontera de Pareto (Precisión vs. Wall-Clock Time en log-log),
        con etiquetas N=... en cada punto.
    """
    metrics = [
        ("mmd", "mmd_std", "Multi-scale MMD (log)"),
        ("sw", "sw_std", "Sliced Wasserstein W1 (log)"),
        ("quantile_err", "quantile_err_std", "Quantile / Tail Error (log)"),
    ]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(15, 13))

    series_specs = [
        ("SVGD Classic (Uniform 1/N)", rows_svgd, "#1f77b4", "o", "--"),
        ("W-FR SVGD (Weighted alpha)", rows_wfr,  "#d62728", "s", "-"),
    ]

    for row_idx, (m_key, s_key, m_label) in enumerate(metrics):
        ax_n = axes[row_idx, 0]
        ax_t = axes[row_idx, 1]

        for label, rows, color, marker, ls in series_specs:
            ns = np.array([r["N"] for r in rows], dtype=np.float64)
            ts = np.array([r["stopped_time_s"] for r in rows], dtype=np.float64)
            ys = np.array([r[m_key] for r in rows], dtype=np.float64)
            es = np.array([r[s_key] for r in rows], dtype=np.float64)

            ax_n.plot(ns, ys, marker=marker, color=color, linestyle=ls, linewidth=2.3, markersize=7, label=label)
            ax_n.fill_between(ns, np.maximum(ys - es, 1e-12), ys + es, color=color, alpha=0.15)

            ax_t.plot(ts, ys, marker=marker, color=color, linestyle=ls, linewidth=2.3, markersize=7, label=label)
            ax_t.fill_between(ts, np.maximum(ys - es, 1e-12), ys + es, color=color, alpha=0.15)

            y_offset = 6 if color == "#d62728" else -13
            for t_val, y_val, n_val in zip(ts, ys, ns):
                ax_t.annotate(
                    f"N={int(n_val)}",
                    xy=(t_val, y_val),
                    xytext=(0, y_offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    color=color,
                    fontweight="bold" if color == "#d62728" else "normal",
                )

        ax_n.set_xscale("log")
        ax_n.set_yscale("log")
        ax_t.set_xscale("log")
        ax_t.set_yscale("log")
        ax_n.set_ylabel(m_label)
        ax_n.grid(True, which="both", alpha=0.28)
        ax_t.grid(True, which="both", alpha=0.28)

        if row_idx == 0:
            ax_n.set_title(f"{dist_name} ({opt_label}): Accuracy vs. Particle Count N")
            ax_t.set_title(f"{dist_name} ({opt_label}): Pareto Frontier (Accuracy vs. Log Wall-Clock Time)")
            ax_n.legend(fontsize=9)
            ax_t.legend(fontsize=9)
        if row_idx == len(metrics) - 1:
            ax_n.set_xlabel("Number of Particles N (log scale)")
            ax_t.set_xlabel("Total Wall-Clock Time (s, log scale) — Lower & Left is Better")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"pareto_{dist_name}.png"), dpi=160)
    plt.close(fig)


# ======================================================================
# BUCLE PRINCIPAL
# ======================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Warming up Numba JIT...")
    warmup_numba()

    summary_rows = []
    same_n_rows = []
    isotime_rows = []
    isoacc_rows = []
    trajectory_rows = []

    projections = make_sliced_projections(2, N_SLICED_PROJECTIONS, seed=999)
    n_shared_max = SHARED_N_GRID[-1]

    for dist_name, cfg in BENCHMARK_CONFIGS.items():
        dist_info = DISTRIBUTIONS[dist_name]
        opt_label = cfg["optimizer_label"]
        usar_adam = cfg["usar_adam"]
        max_iters = cfg["iteraciones"]
        r = cfg["r"]
        epsi = cfg["epsi"]
        bw_method = cfg["bw_method"]
        kde_h0 = cfg["kde_h0"]
        ksd_h = cfg["ksd_bandwidth"]
        min_n_wfr = cfg.get("min_isotime_n_wfr", 60)

        print("\n======================================================================")
        print(
            f"BENCHMARK PARETO + SAME-N (KDE-STOP eps={KDE_STOP_EPSILON:g}, "
            f"patience={KDE_PATIENCE_CHECKS}, max_iters={max_iters}): {dist_name} ({opt_label})"
        )
        print("======================================================================")

        ref_rng = np.random.default_rng(12345)
        Y_ref = dist_info["sample_ref"](N_REF_SAMPLES, ref_rng)
        mmd_ref_term = precompute_mmd_ref(Y_ref)

        q_list = [
            np.quantile(Y_ref[:, 0], QUANTILE_LEVELS),
            np.quantile(Y_ref[:, 1], QUANTILE_LEVELS),
        ]
        if dist_info["include_radial_quantiles"]:
            q_list.append(np.quantile(np.linalg.norm(Y_ref, axis=1), QUANTILE_LEVELS))
        ref_quantiles = np.concatenate(q_list)

        ref_tf = dist_info["test_fns"](Y_ref)
        ref_exp_mean = np.mean(ref_tf, axis=0)
        ref_exp_std = np.std(ref_tf, axis=0)

        Xg, Yg, pdf = wfr_svgd.calcular_pdf_grid(dist_info["x_grid"], dist_info["y_grid"], dist_info["plot_fn"])
        dx = float(Xg[0, 1] - Xg[0, 0])
        dy = float(Yg[1, 0] - Yg[0, 0])
        grid_pts = np.column_stack([Xg.ravel(), Yg.ravel()])
        grid_shape = Xg.shape
        raw_dens = np.exp(pdf)
        true_density_norm = raw_dens / (np.sum(raw_dens) * dx * dy)

        method_results = {"svgd": {}, "wfr": {}}
        rows_svgd = []
        rows_wfr = []
        traj_lookup = {}
        final_states_seed0 = {}

        for wfr_flag, method_key, method_label, n_grid in [
            (False, "svgd", "SVGD Classic", N_GRID_SVGD),
            (True,  "wfr",  "W-FR SVGD",    N_GRID_WFR),
        ]:
            for n_particles in n_grid:
                seed_runs = []
                seed_finals = []

                for seed_idx, seed in enumerate(SEEDS):
                    init_rng = np.random.default_rng(seed)
                    # Misma inicialización X0 para ambos métodos cuando N coincide
                    X0 = dist_info["init_particles"](n_particles, init_rng)
                    alpha0 = np.ones(n_particles, dtype=np.float64) / n_particles

                    run_info = run_until_kde_convergence(
                        max_iteraciones=max_iters,
                        X0=X0,
                        alpha0=alpha0,
                        gradfun=dist_info["gradfun"],
                        r=r,
                        epsi=epsi,
                        wfr=wfr_flag,
                        usar_adam=usar_adam,
                        grid_pts=grid_pts,
                        grid_shape=grid_shape,
                        dx=dx,
                        dy=dy,
                        kde_h0=kde_h0,
                        kde_eps=KDE_STOP_EPSILON,
                        patience_checks=KDE_PATIENCE_CHECKS,
                        min_stop_step=MIN_STOP_STEP,
                        bw_method=bw_method,
                    )
                    metrics = evaluate_snapshots(
                        snapshots=run_info["snapshots"],
                        kde_deltas=run_info["kde_deltas"],
                        dist_info=dist_info,
                        Y_ref=Y_ref,
                        mmd_ref_term=mmd_ref_term,
                        ref_quantiles=ref_quantiles,
                        ref_exp_mean=ref_exp_mean,
                        ref_exp_std=ref_exp_std,
                        projections=projections,
                        ksd_h=ksd_h,
                        is_weighted=wfr_flag,
                    )
                    seed_runs.append(metrics)

                    _, _, X_last, alpha_last = run_info["snapshots"][-1]
                    kde_l1_final = float(
                        np.sum(np.abs(run_info["final_kde_norm"] - true_density_norm)) * dx * dy
                    )
                    if seed_idx == 0:
                        final_states_seed0[(method_key, n_particles)] = (
                            X_last.copy(),
                            alpha_last.copy(),
                            kde_l1_final,
                            run_info["final_kde_h"],
                            run_info["final_neff"],
                        )

                    seed_finals.append({
                        "stopped_step": run_info["stopped_step"],
                        "stopped_time_s": run_info["stopped_time_s"],
                        "hit_kde_eps": 1.0 if run_info["stop_reason"] == "kde_epsilon" else 0.0,
                        "final_kde_delta": run_info["final_kde_delta"],
                        "neff": run_info["final_neff"],
                        "kde_l1": kde_l1_final,
                        "mmd": float(metrics["mmd"][-1]),
                        "sw": float(metrics["sw"][-1]),
                        "ks_1d": float(metrics["ks_1d"][-1]),
                        "quantile_err": float(metrics["quantile_err"][-1]),
                        "expectation_err": float(metrics["expectation_err"][-1]),
                        "ksd": float(metrics["ksd"][-1]),
                        "mode_tv": float(metrics["mode_tv"][-1]) if "mode_tv" in metrics else np.nan,
                    })

                    if n_particles in SHARED_N_GRID:
                        for idx_s, step_val in enumerate(metrics["steps"]):
                            trajectory_rows.append({
                                "distribution": dist_name,
                                "optimizer": opt_label,
                                "method": method_label,
                                "N": n_particles,
                                "seed": seed,
                                "step": int(step_val),
                                "time_s": float(metrics["times"][idx_s]),
                                "kde_delta_l1": float(metrics["kde_delta"][idx_s]),
                                "mmd": float(metrics["mmd"][idx_s]),
                                "sw": float(metrics["sw"][idx_s]),
                                "ks_1d": float(metrics["ks_1d"][idx_s]),
                                "quantile_err": float(metrics["quantile_err"][idx_s]),
                                "ksd": float(metrics["ksd"][idx_s]),
                            })

                if n_particles in SHARED_N_GRID:
                    traj_lookup[(n_particles, method_key)] = seed_runs

                agg = {
                    k: float(np.nanmean([sf[k] for sf in seed_finals]))
                    for k in seed_finals[0].keys()
                }
                agg["N"] = int(n_particles)
                agg["distribution"] = dist_name
                agg["optimizer"] = opt_label
                agg["method"] = method_label
                agg["time_std"] = float(np.std([sf["stopped_time_s"] for sf in seed_finals]))
                agg["mmd_std"] = float(np.std([sf["mmd"] for sf in seed_finals]))
                agg["sw_std"] = float(np.std([sf["sw"] for sf in seed_finals]))
                agg["ks_1d_std"] = float(np.std([sf["ks_1d"] for sf in seed_finals]))
                agg["quantile_err_std"] = float(np.std([sf["quantile_err"] for sf in seed_finals]))

                method_results[method_key][n_particles] = agg
                summary_rows.append(agg)
                if wfr_flag:
                    rows_wfr.append(agg)
                else:
                    rows_svgd.append(agg)

                print(
                    f"  {method_label:12s} | N={n_particles:3d} (Neff={agg['neff']:5.1f}) | "
                    f"Stop={agg['stopped_step']:4.0f} iters ({agg['stopped_time_s']:6.2f}s, "
                    f"eps_rate={agg['hit_kde_eps']*100:3.0f}%) | "
                    f"MMD={agg['mmd']:.4f} | SW={agg['sw']:.4f} | KS1D={agg['ks_1d']:.4f}"
                )

        # --- Resumen comparativo a Igual N (SHARED_N_GRID) ---
        for n_particles in SHARED_N_GRID:
            s_res = method_results["svgd"][n_particles]
            w_res = method_results["wfr"][n_particles]
            mmd_gain = (s_res["mmd"] - w_res["mmd"]) / max(s_res["mmd"], 1e-12) * 100.0
            sw_gain = (s_res["sw"] - w_res["sw"]) / max(s_res["sw"], 1e-12) * 100.0
            ks_gain = (s_res["ks_1d"] - w_res["ks_1d"]) / max(s_res["ks_1d"], 1e-12) * 100.0
            same_n_rows.append({
                "distribution": dist_name,
                "optimizer": opt_label,
                "N": n_particles,
                "Neff_wfr": w_res["neff"],
                "svgd_stop_step": s_res["stopped_step"],
                "wfr_stop_step": w_res["stopped_step"],
                "svgd_stop_time_s": s_res["stopped_time_s"],
                "wfr_stop_time_s": w_res["stopped_time_s"],
                "svgd_mmd": s_res["mmd"],
                "wfr_mmd": w_res["mmd"],
                "mmd_gain_pct": mmd_gain,
                "svgd_sw": s_res["sw"],
                "wfr_sw": w_res["sw"],
                "sw_gain_pct": sw_gain,
                "svgd_ks_1d": s_res["ks_1d"],
                "wfr_ks_1d": w_res["ks_1d"],
                "ks_1d_gain_pct": ks_gain,
                "winner_by_mmd": "W-FR SVGD" if w_res["mmd"] < s_res["mmd"] else "SVGD Classic",
            })

        # --- Emparejamiento Iso-Time y Eficiencia Iso-Accuracy ---
        rw_best, rs_best = select_isotime_pairs(rows_svgd, rows_wfr, min_n_wfr=min_n_wfr)
        mmd_gain_iso = (rs_best["mmd"] - rw_best["mmd"]) / max(rs_best["mmd"], 1e-12) * 100.0
        sw_gain_iso = (rs_best["sw"] - rw_best["sw"]) / max(rs_best["sw"], 1e-12) * 100.0
        ks_gain_iso = (rs_best["ks_1d"] - rw_best["ks_1d"]) / max(rs_best["ks_1d"], 1e-12) * 100.0

        isotime_rows.append({
            "distribution": dist_name,
            "optimizer": opt_label,
            "N_wfr": rw_best["N"],
            "Neff_wfr": rw_best["neff"],
            "N_svgd": rs_best["N"],
            "particle_ratio_svgd_over_wfr": float(rs_best["N"] / rw_best["N"]),
            "time_wfr_s": rw_best["stopped_time_s"],
            "time_svgd_s": rs_best["stopped_time_s"],
            "svgd_mmd": rs_best["mmd"],
            "wfr_mmd": rw_best["mmd"],
            "mmd_gain_pct": mmd_gain_iso,
            "sw_gain_pct": sw_gain_iso,
            "ks_1d_gain_pct": ks_gain_iso,
        })

        svgd_ns = [r["N"] for r in rows_svgd]
        wfr_ns = [r["N"] for r in rows_wfr]
        svgd_ts = [r["stopped_time_s"] for r in rows_svgd]
        wfr_ts = [r["stopped_time_s"] for r in rows_wfr]
        svgd_mmds = [r["mmd"] for r in rows_svgd]
        wfr_mmds = [r["mmd"] for r in rows_wfr]

        target_mmd = float(max(min(svgd_mmds), min(wfr_mmds)) * 1.02)
        n_svgd_req = interpolate_budget_for_target(svgd_ns, svgd_mmds, target_mmd)
        n_wfr_req = interpolate_budget_for_target(wfr_ns, wfr_mmds, target_mmd)
        t_svgd_req = interpolate_budget_for_target(svgd_ts, svgd_mmds, target_mmd)
        t_wfr_req = interpolate_budget_for_target(wfr_ts, wfr_mmds, target_mmd)
        comp_ratio = float(n_svgd_req / n_wfr_req) if (np.isfinite(n_svgd_req) and np.isfinite(n_wfr_req) and n_wfr_req > 0) else np.nan
        speedup_ratio = float(t_svgd_req / t_wfr_req) if (np.isfinite(t_svgd_req) and np.isfinite(t_wfr_req) and t_wfr_req > 0) else np.nan

        isoacc_rows.append({
            "distribution": dist_name,
            "optimizer": opt_label,
            "target_mmd": target_mmd,
            "N_wfr_needed": n_wfr_req,
            "N_svgd_needed": n_svgd_req,
            "particle_compression_ratio": comp_ratio,
            "time_wfr_needed_s": t_wfr_req,
            "time_svgd_needed_s": t_svgd_req,
            "time_speedup_ratio": speedup_ratio,
        })

        print(
            f"  >> Iso-Time Match: W-FR N={rw_best['N']} ({rw_best['stopped_time_s']:.2f}s) vs "
            f"SVGD N={rs_best['N']} ({rs_best['stopped_time_s']:.2f}s) | "
            f"MMD gain={mmd_gain_iso:+.1f}%, SW gain={sw_gain_iso:+.1f}% | "
            f"Iso-Acc Speedup={speedup_ratio:.2f}x"
        )

        # --- Generación de gráficas ---
        plot_pareto_frontiers(dist_name, opt_label, rows_svgd, rows_wfr, OUTPUT_DIR)
        plot_same_n_curves(dist_name, opt_label, SHARED_N_GRID, method_results, OUTPUT_DIR)
        plot_same_n_trajectories(dist_name, opt_label, SHARED_N_GRID, traj_lookup, OUTPUT_DIR)

        # 1) Ubicación de partículas y KDE en el mayor N compartido (N=160)
        plot_particle_pair_2x2(
            dist_name=dist_name,
            opt_label=opt_label,
            n_svgd=n_shared_max,
            n_wfr=n_shared_max,
            Xg=Xg,
            Yg=Yg,
            grid_pts=grid_pts,
            dx=dx,
            dy=dy,
            true_density_norm=true_density_norm,
            kde_h0=kde_h0,
            s_agg=method_results["svgd"][n_shared_max],
            w_agg=method_results["wfr"][n_shared_max],
            final_states_seed0=final_states_seed0,
            subtitle_mode=f"Same-N Particle Placement (N={n_shared_max})",
            filename=f"same_n_particles_N{n_shared_max}_{dist_name}.png",
            out_dir=OUTPUT_DIR,
        )

        # 2) Ubicación de partículas y KDE en el par Iso-Time (W-FR pequeño vs SVGD grande)
        plot_particle_pair_2x2(
            dist_name=dist_name,
            opt_label=opt_label,
            n_svgd=rs_best["N"],
            n_wfr=rw_best["N"],
            Xg=Xg,
            Yg=Yg,
            grid_pts=grid_pts,
            dx=dx,
            dy=dy,
            true_density_norm=true_density_norm,
            kde_h0=kde_h0,
            s_agg=rs_best,
            w_agg=rw_best,
            final_states_seed0=final_states_seed0,
            subtitle_mode="Iso-Time Comparison",
            filename=f"isotime_particles_{dist_name}.png",
            out_dir=OUTPUT_DIR,
        )

    for filename, data_rows in [
        ("summary_metrics_by_N.csv", summary_rows),
        ("same_n_kde_stopping_comparison.csv", same_n_rows),
        ("isotime_comparison.csv", isotime_rows),
        ("isoaccuracy_comparison.csv", isoacc_rows),
        ("same_n_kde_trajectories.csv", trajectory_rows),
    ]:
        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
            writer.writeheader()
            writer.writerows(data_rows)
        print(f"Saved {out_path}")

    print(f"\nBenchmark completado. Resultados guardados en: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()