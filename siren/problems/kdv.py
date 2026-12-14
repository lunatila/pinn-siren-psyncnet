"""Korteweg-de Vries equation u_t + u u_x + alpha u_xxx = 0, x in [-1, 1], t in [0, 1], periodic in x."""
import numpy as np
import torch

from .. import references
from ..sampling import grad, lhs

CONFIG = {
    "alpha": 0.0025, "x": (-1.0, 1.0), "t": (0.0, 1.0),
    "width": 128, "hidden_layers": 5, "out": 1, "omega_0": 6.0,
    "n_ic": 200, "n_bc": 200, "n_f": 20000, "w_ic": 100.0, "w_bc": 1.0, "w_f": 1.0,
    "epochs": 3000, "lr": 1e-4,
    "lbfgs_max_iter": 5000, "lbfgs_max_eval": 10000, "lbfgs_history": 150,
    "lbfgs_tol_grad": 1e-12, "lbfgs_tol_change": 1e-14,
    "snapshots_adabelief": [1000, 2000, 3000], "snapshots_lbfgs": [500, 2000, 4000],
    "peak_min": 0.5,
    "metric_keys": ["peak_pos_err_mean", "peak_pos_err_max", "peak_amp_rel_err_mean", "peak_count_match",
                    "I1_drift_abs_pinn", "I2_drift_rel_pinn", "I3_drift_rel_pinn"],
}


def reference(cfg, data_dir):
    return references.load("kdv", data_dir)


def training_data(cfg, device):
    (x0, x1), (t0, t1) = cfg["x"], cfg["t"]
    x_ic = torch.rand(cfg["n_ic"], 1) * (x1 - x0) + x0
    t_bc = torch.rand(cfg["n_bc"], 1) * (t1 - t0) + t0
    d = {
        "X_ic": torch.cat([x_ic, torch.zeros_like(x_ic)], 1),
        "u_ic": torch.cos(np.pi * x_ic),
        "X_bl": torch.cat([torch.full_like(t_bc, x0), t_bc], 1),
        "X_br": torch.cat([torch.full_like(t_bc, x1), t_bc], 1),
        "X_f": lhs(cfg["n_f"], [x0, t0], [x1, t1]),
    }
    return {k: v.to(device) for k, v in d.items()}


def _u_and_ux(model, X):
    X = X.clone().requires_grad_(True)
    u = model(X)
    return u, grad(u, X)[:, 0:1]


def residual(model, X, cfg):
    X = X.clone().requires_grad_(True)
    u = model(X)
    g = grad(u, X)
    u_x, u_t = g[:, 0:1], g[:, 1:2]
    u_xx = grad(u_x, X)[:, 0:1]
    u_xxx = grad(u_xx, X)[:, 0:1]
    return u_t + u * u_x + cfg["alpha"] * u_xxx


def loss(model, d, cfg):
    L_f = torch.mean(residual(model, d["X_f"], cfg) ** 2)
    L_ic = torch.mean((model(d["X_ic"]) - d["u_ic"]) ** 2)
    uL, uL_x = _u_and_ux(model, d["X_bl"])
    uR, uR_x = _u_and_ux(model, d["X_br"])
    L_bc = torch.mean((uL - uR) ** 2) + torch.mean((uL_x - uR_x) ** 2)
    L = cfg["w_ic"] * L_ic + cfg["w_bc"] * L_bc + cfg["w_f"] * L_f
    return L, {"L": L.item(), "Lic": L_ic.item(), "Lbc": L_bc.item(), "Lf": L_f.item()}


def _spectral_dx(U, x):
    k = 2 * np.pi * np.fft.fftfreq(x.size, d=x[1] - x[0])
    return np.real(np.fft.ifft(1j * k[:, None] * np.fft.fft(U, axis=0), axis=0))


def _invariants(U, x, alpha):
    dx = x[1] - x[0]
    ux = _spectral_dx(U, x)
    return U.sum(0) * dx, (U ** 2).sum(0) * dx, (U ** 3 / 6 - 0.5 * alpha * ux ** 2).sum(0) * dx


def _peaks(u, thr):
    return np.where((u > np.roll(u, 1)) & (u >= np.roll(u, -1)) & (u > thr))[0]


def problem_metrics(u_pred, u_ref, x, t, cfg):
    period = (x[1] - x[0]) * x.size
    d = np.abs(x[np.argmax(u_pred, axis=0)] - x[np.argmax(u_ref, axis=0)])
    pos_err = np.minimum(d, period - d)
    amp_p, amp_r = u_pred.max(0), u_ref.max(0)
    same = [_peaks(u_pred[:, j], cfg["peak_min"]).size == _peaks(u_ref[:, j], cfg["peak_min"]).size
            for j in range(t.size)]
    out = {
        "peak_pos_err_mean": float(pos_err.mean()),
        "peak_pos_err_max": float(pos_err.max()),
        "peak_amp_rel_err_mean": float(np.mean(np.abs(amp_p - amp_r) / np.abs(amp_r))),
        "peak_count_match": float(np.mean(same)),
    }
    I_p = _invariants(u_pred, x, cfg["alpha"])
    out["I1_drift_abs_pinn"] = float(np.max(np.abs(I_p[0] - I_p[0][0])))
    for k in (1, 2):
        out[f"I{k + 1}_drift_rel_pinn"] = float(np.max(np.abs(I_p[k] - I_p[k][0])) / abs(I_p[k][0]))
    return out
