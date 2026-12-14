"""Nonlinear Schrodinger equation i h_t + 0.5 h_xx + |h|^2 h = 0, h = u + i v, x in [-5, 5], t in [0, pi/2],
h(x, 0) = 2 sech(x), periodic in x. The network has two outputs, u and v."""
import math

import numpy as np
import torch

from .. import references
from ..sampling import grad, lhs

CONFIG = {
    "x": (-5.0, 5.0), "t": (0.0, math.pi / 2),
    "width": 128, "hidden_layers": 3, "out": 2, "omega_0": 2.0,
    "n_ic": 50, "n_bc": 50, "n_f": 20000, "w_ic": 1.0, "w_bc": 1.0, "w_f": 1.0,
    "epochs": 5000, "lr": 1e-4,
    "lbfgs_max_iter": 10000, "lbfgs_max_eval": 15000, "lbfgs_history": 200,
    "lbfgs_tol_grad": 1e-14, "lbfgs_tol_change": 1e-16,
    "snapshots_adabelief": [1000, 3000, 5000], "snapshots_lbfgs": [200, 1000, 2000],
    "metric_keys": ["rel_l2_complex", "mse_u", "mse_v", "peak_pos_err_mean", "peak_amp_rel_err_mean",
                    "peak_amp_rel_err_max", "mass_drift_pinn", "mass_rel_err_max", "energy_drift_pinn",
                    "energy_rel_err_max", "momentum_abs_max_pinn"],
}


def reference(cfg, data_dir):
    return references.load("nls", data_dir)


def training_data(cfg, device):
    (x0, x1), (t0, t1) = cfg["x"], cfg["t"]
    x_ic = lhs(cfg["n_ic"], [x0], [x1])
    t_bc = lhs(cfg["n_bc"], [t0], [t1])
    d = {
        "X_ic": torch.cat([x_ic, torch.zeros_like(x_ic)], 1),
        "h_ic": torch.cat([2.0 / torch.cosh(x_ic), torch.zeros_like(x_ic)], 1),
        "X_bl": torch.cat([torch.full_like(t_bc, x0), t_bc], 1),
        "X_br": torch.cat([torch.full_like(t_bc, x1), t_bc], 1),
        "X_f": lhs(cfg["n_f"], [x0, t0], [x1, t1]),
    }
    return {k: v.to(device) for k, v in d.items()}


def _h_and_hx(model, X):
    X = X.clone().requires_grad_(True)
    out = model(X)
    u, v = out[:, 0:1], out[:, 1:2]
    return out, torch.cat([grad(u, X)[:, 0:1], grad(v, X)[:, 0:1]], 1)


def residual(model, X, cfg):
    X = X.clone().requires_grad_(True)
    out = model(X)
    u, v = out[:, 0:1], out[:, 1:2]
    gu, gv = grad(u, X), grad(v, X)
    u_x, u_t = gu[:, 0:1], gu[:, 1:2]
    v_x, v_t = gv[:, 0:1], gv[:, 1:2]
    u_xx = grad(u_x, X)[:, 0:1]
    v_xx = grad(v_x, X)[:, 0:1]
    mod2 = u ** 2 + v ** 2
    return -v_t + 0.5 * u_xx + mod2 * u, u_t + 0.5 * v_xx + mod2 * v


def loss(model, d, cfg):
    f_r, f_i = residual(model, d["X_f"], cfg)
    L_f = torch.mean(f_r ** 2 + f_i ** 2)
    L_ic = torch.mean(torch.sum((model(d["X_ic"]) - d["h_ic"]) ** 2, 1))
    hL, hL_x = _h_and_hx(model, d["X_bl"])
    hR, hR_x = _h_and_hx(model, d["X_br"])
    L_bc = torch.mean(torch.sum((hL - hR) ** 2, 1)) + torch.mean(torch.sum((hL_x - hR_x) ** 2, 1))
    L = cfg["w_ic"] * L_ic + cfg["w_bc"] * L_bc + cfg["w_f"] * L_f
    return L, {"L": L.item(), "Lic": L_ic.item(), "Lbc": L_bc.item(), "Lf": L_f.item()}


def _invariants(H, x):
    """Mass, momentum and energy with a spectral derivative (the reference grid is periodic and uniform)."""
    dx = x[1] - x[0]
    k = 2 * np.pi * np.fft.fftfreq(x.size, d=dx)
    H_x = np.fft.ifft(1j * k[:, None] * np.fft.fft(H, axis=0), axis=0)
    N = np.sum(np.abs(H) ** 2, axis=0) * dx
    P = np.sum(np.imag(np.conj(H) * H_x), axis=0) * dx
    E = np.sum(0.5 * np.abs(H_x) ** 2 - 0.5 * np.abs(H) ** 4, axis=0) * dx
    return N, P, E


def problem_metrics(h_pred, h_ref, x, t, cfg):
    A_p, A_r = np.abs(h_pred), np.abs(h_ref)
    pos_err = np.abs(x[np.argmax(A_p, axis=0)] - x[np.argmax(A_r, axis=0)])
    amp_err = np.abs(A_p.max(axis=0) - A_r.max(axis=0)) / A_r.max(axis=0)
    N_p, P_p, E_p = _invariants(h_pred, x)
    N_r, _, E_r = _invariants(h_ref, x)
    return {
        "rel_l2_complex": float(np.linalg.norm(h_pred - h_ref) / np.linalg.norm(h_ref)),
        "mse_u": float(np.mean((h_pred.real - h_ref.real) ** 2)),
        "mse_v": float(np.mean((h_pred.imag - h_ref.imag) ** 2)),
        "peak_pos_err_mean": float(pos_err.mean()),
        "peak_pos_err_max": float(pos_err.max()),
        "peak_amp_rel_err_mean": float(amp_err.mean()),
        "peak_amp_rel_err_max": float(amp_err.max()),
        "mass_drift_pinn": float(np.max(np.abs(N_p - N_p[0])) / abs(N_p[0])),
        "mass_rel_err_max": float(np.max(np.abs(N_p - N_r) / np.abs(N_r))),
        "energy_drift_pinn": float(np.max(np.abs(E_p - E_p[0])) / abs(E_p[0])),
        "energy_rel_err_max": float(np.max(np.abs(E_p - E_r) / np.abs(E_r))),
        "momentum_abs_max_pinn": float(np.max(np.abs(P_p))),
    }
