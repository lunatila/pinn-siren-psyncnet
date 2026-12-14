"""Allen-Cahn equation u_t - g1 u_xx + g2 (u^3 - u) = 0, x in [-1, 1], t in [0, 1], periodic in x."""
import numpy as np
import torch

from .. import references
from ..metrics import trapz
from ..sampling import grad, lhs

CONFIG = {
    "gamma_1": 1e-4, "gamma_2": 5.0, "x": (-1.0, 1.0), "t": (0.0, 1.0),
    "width": 128, "hidden_layers": 5, "out": 1, "omega_0": 9.0,
    "n_ic": 512, "n_bc": 200, "n_f": 20000, "w_ic": 100.0, "w_bc": 1.0, "w_f": 1.0,
    "epochs": 5000, "lr": 5e-4,
    "lbfgs_max_iter": 10000, "lbfgs_max_eval": 15000, "lbfgs_history": 200,
    "lbfgs_tol_grad": 1e-14, "lbfgs_tol_change": 1e-16,
    "snapshots_adabelief": [1000, 3000, 5000], "snapshots_lbfgs": [200, 1000, 2000],
    "metric_keys": ["interface_count_match", "interface_pos_err_mean", "interface_pos_err_max",
                    "energy_rel_err_max", "energy_increases_pinn"],
}


def reference(cfg, data_dir):
    return references.load("allen_cahn", data_dir)


def training_data(cfg, device):
    (x0, x1), (t0, t1) = cfg["x"], cfg["t"]
    x_ic = torch.rand(cfg["n_ic"], 1) * (x1 - x0) + x0
    t_bc = torch.rand(cfg["n_bc"], 1) * (t1 - t0) + t0
    d = {
        "X_ic": torch.cat([x_ic, torch.zeros_like(x_ic)], 1),
        "u_ic": x_ic ** 2 * torch.cos(np.pi * x_ic),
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
    return u_t - cfg["gamma_1"] * u_xx + cfg["gamma_2"] * (u ** 3 - u)


def loss(model, d, cfg):
    L_f = torch.mean(residual(model, d["X_f"], cfg) ** 2)
    L_ic = torch.mean((model(d["X_ic"]) - d["u_ic"]) ** 2)
    uL, uL_x = _u_and_ux(model, d["X_bl"])
    uR, uR_x = _u_and_ux(model, d["X_br"])
    L_bc = torch.mean((uL - uR) ** 2) + torch.mean((uL_x - uR_x) ** 2)
    L = cfg["w_ic"] * L_ic + cfg["w_bc"] * L_bc + cfg["w_f"] * L_f
    return L, {"L": L.item(), "Lic": L_ic.item(), "Lbc": L_bc.item(), "Lf": L_f.item()}


def _zero_crossings(u, x):
    """Sign changes of u(x), located by linear interpolation; exact zeros on grid nodes are skipped."""
    nz = np.where(u != 0)[0]
    a, b = nz[:-1], nz[1:]
    k = np.where(np.sign(u[a]) != np.sign(u[b]))[0]
    a, b = a[k], b[k]
    return x[a] - u[a] * (x[b] - x[a]) / (u[b] - u[a])


def _energy(U, x, g1, g2):
    ux = np.gradient(U, x, axis=0)
    return trapz(0.5 * g1 * ux ** 2 + 0.25 * g2 * (U ** 2 - 1) ** 2, x)


def problem_metrics(u_pred, u_ref, x, t, cfg):
    same, errs = [], []
    for j in range(t.size):
        zp, zr = _zero_crossings(u_pred[:, j], x), _zero_crossings(u_ref[:, j], x)
        ok = zp.size == zr.size
        same.append(ok)
        if ok and zr.size > 0:
            errs.append(np.abs(np.sort(zp) - np.sort(zr)))
    errs = np.concatenate(errs) if errs else np.array([np.nan])
    E_p = _energy(u_pred, x, cfg["gamma_1"], cfg["gamma_2"])
    E_r = _energy(u_ref, x, cfg["gamma_1"], cfg["gamma_2"])
    tol = 1e-6 * np.abs(E_r).max()
    finite = np.isfinite(errs).any()
    return {
        "interface_count_match": float(np.mean(same)),
        "interface_pos_err_mean": float(np.nanmean(errs)) if finite else float("nan"),
        "interface_pos_err_max": float(np.nanmax(errs)) if finite else float("nan"),
        "energy_rel_err_max": float(np.max(np.abs(E_p - E_r) / np.abs(E_r))),
        "energy_increases_pinn": int(np.sum(np.diff(E_p) > tol)),
    }
