"""Burgers' equation u_t + u u_x = nu u_xx, x in [-1, 1], t in [0, 1], u(x, 0) = -sin(pi x), u(+-1, t) = 0."""
import numpy as np
import torch

from .. import references
from ..metrics import trapz
from ..sampling import grad

CONFIG = {
    "nu": 0.01 / np.pi, "x": (-1.0, 1.0), "t": (0.0, 1.0),
    "width": 20, "hidden_layers": 4, "out": 1, "omega_0": 6.0,
    "n_ic": 200, "n_bc": 200, "n_f": 10000, "w_ic": 1.0, "w_bc": 1.0, "w_f": 1.0,
    "epochs": 3000, "lr": 1e-4,
    "lbfgs_max_iter": 10000, "lbfgs_max_eval": 12500, "lbfgs_history": 200,
    "lbfgs_tol_grad": 1e-14, "lbfgs_tol_change": 1e-16,
    "snapshots_adabelief": [1000, 2000, 3000], "snapshots_lbfgs": [100, 500, 1000],
    "metric_keys": ["shock_pos_err_mean", "shock_pos_err_max", "shock_slope_ratio_final",
                    "mass_err_max", "energy_rel_err_max"],
}


def reference(cfg, data_dir):
    return references.load("burgers", data_dir)


def training_data(cfg, device):
    (x0, x1), (t0, t1) = cfg["x"], cfg["t"]
    x_ic = torch.linspace(x0, x1, cfg["n_ic"]).view(-1, 1)
    t_bc = torch.linspace(t0, t1, cfg["n_bc"]).view(-1, 1)
    x_f = torch.rand(cfg["n_f"], 1) * (x1 - x0) + x0
    t_f = torch.rand(cfg["n_f"], 1) * (t1 - t0) + t0
    d = {
        "X_ic": torch.cat([x_ic, torch.zeros_like(x_ic)], 1),
        "u_ic": -torch.sin(np.pi * x_ic),
        "X_bl": torch.cat([torch.full_like(t_bc, x0), t_bc], 1),
        "X_br": torch.cat([torch.full_like(t_bc, x1), t_bc], 1),
        "u_bc": torch.zeros_like(t_bc),
        "X_f": torch.cat([x_f, t_f], 1),
    }
    return {k: v.to(device) for k, v in d.items()}


def residual(model, X, cfg):
    X = X.clone().requires_grad_(True)
    u = model(X)
    g = grad(u, X)
    u_x, u_t = g[:, 0:1], g[:, 1:2]
    u_xx = grad(u_x, X)[:, 0:1]
    return u_t + u * u_x - cfg["nu"] * u_xx


def loss(model, d, cfg):
    L_f = torch.mean(residual(model, d["X_f"], cfg) ** 2)
    L_ic = torch.mean((model(d["X_ic"]) - d["u_ic"]) ** 2)
    L_bc = 0.5 * (torch.mean((model(d["X_bl"]) - d["u_bc"]) ** 2)
                  + torch.mean((model(d["X_br"]) - d["u_bc"]) ** 2))
    L = cfg["w_ic"] * L_ic + cfg["w_bc"] * L_bc + cfg["w_f"] * L_f
    return L, {"L": L.item(), "Lic": L_ic.item(), "Lbc": L_bc.item(), "Lf": L_f.item()}


def problem_metrics(u_pred, u_ref, x, t, cfg, t_shock=1 / np.pi):
    ux_p = np.gradient(u_pred, x, axis=0)
    ux_r = np.gradient(u_ref, x, axis=0)
    mask = t >= t_shock
    xs_p = x[np.argmax(np.abs(ux_p), axis=0)]
    xs_r = x[np.argmax(np.abs(ux_r), axis=0)]
    slope_p = np.max(np.abs(ux_p), axis=0)
    slope_r = np.max(np.abs(ux_r), axis=0)
    M_p, M_r = trapz(u_pred, x), trapz(u_ref, x)
    E_p, E_r = 0.5 * trapz(u_pred ** 2, x), 0.5 * trapz(u_ref ** 2, x)
    return {
        "shock_pos_err_mean": float(np.mean(np.abs(xs_p[mask] - xs_r[mask]))),
        "shock_pos_err_max": float(np.max(np.abs(xs_p[mask] - xs_r[mask]))),
        "shock_slope_ratio_final": float(slope_p[-1] / slope_r[-1]),
        "mass_err_max": float(np.max(np.abs(M_p - M_r))),
        "energy_rel_err_max": float(np.max(np.abs(E_p - E_r) / E_r)),
    }
