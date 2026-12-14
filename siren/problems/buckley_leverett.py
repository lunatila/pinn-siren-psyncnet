import numpy as np
import torch

from ..metrics import trapz
from ..sampling import grad

COMMON = {
    "krw0": 0.7, "kro0": 1.0, "swr": 0.0,
    "width": 20, "hidden_layers": 6, "out": 1, "omega_0": 12.0,
    "n_ic": 300, "n_bc": 300, "n_f": 25000, "lhs_min": 1e-4, "lhs_seed": 42, "w_f": 1.0,
    "lr": 1e-3, "weight_decay": 1e-4, "grad_clip": 1.0, "plateau": True,
    "lbfgs_max_iter": 5000, "lbfgs_max_eval": 6250, "lbfgs_history": 100,
    "lbfgs_tol_grad": 1e-9, "lbfgs_tol_change": 1e-12, "snapshots_lbfgs": [200, 500, 1000],
    "inlet_tol": 0.1,
}

CASES = {
    "convex": {
        "mu_w": 1.0, "mu_o": 0.5, "sor": 0.0, "nw": 1.0, "no": 1.0, "D": 0.005, "s_inj": 1.0,
        "epochs": 6000, "snapshots_adabelief": [1000, 3000, 6000],
        "weights": [("wic10", 10.0, 1.0), ("wbc10", 1.0, 10.0)],
        "n_welge": 2001, "edge_order": 2,
    },
    "non_convex": {
        "mu_w": 0.2, "mu_o": 1.0, "sor": 0.2, "nw": 2.0, "no": 2.0, "D": 0.0025, "s_inj": 0.8,
        "epochs": 10000, "snapshots_adabelief": [1000, 5000, 10000],
        "weights": [("", 1.0, 1.0)],
        "n_welge": 2000, "edge_order": 1,
    },
    "concave": {
        "mu_w": 0.2, "mu_o": 1.0, "sor": 0.0, "nw": 1.0, "no": 3.0, "D": 0.001, "s_inj": 1.0,
        "epochs": 10000, "snapshots_adabelief": [1000, 5000, 10000],
        "weights": [("", 1.0, 1.0)],
        "n_welge": 2001, "edge_order": 2, "extra_isolines": [0.25],
    },
}

GRID_X = np.linspace(0.0, 1.0, 1000)
GRID_T = np.linspace(0.0, 1.0, 501)
FRONT_TIMES = (0.12, 0.23, 0.35, 0.47)


def config(case):
    return {**COMMON, **CASES[case], "case": case}


def _fw_torch(S, c):
    den = 1.0 - c["swr"] - c["sor"]
    Se = torch.clamp((S - c["swr"]) / den, 0.0, 1.0)
    lw = c["krw0"] * Se ** c["nw"] / c["mu_w"]
    lo = c["kro0"] * (1.0 - Se) ** c["no"] / c["mu_o"]
    return lw / (lw + lo + 1e-9)


def training_data(cfg, device):
    from scipy.stats import qmc
    n_f, lo = cfg["n_f"], cfg["lhs_min"]
    x_ic = torch.linspace(1e-6, 1.0, cfg["n_ic"]).view(-1, 1)
    t_bc = torch.linspace(0.01, 1.0, cfg["n_bc"]).view(-1, 1)
    torch.rand(n_f, 1)
    torch.rand(n_f, 1)
    try:
        sampler = qmc.LatinHypercube(d=2, rng=cfg["lhs_seed"])
    except TypeError:
        sampler = qmc.LatinHypercube(d=2, seed=cfg["lhs_seed"])
    P = torch.tensor(sampler.random(n_f), dtype=torch.float32)
    x_f = lo + (1.0 - lo) * P[:, 0:1]
    t_f = lo + (1.0 - lo) * P[:, 1:2]
    d = {
        "X_ic": torch.cat([x_ic, torch.zeros_like(x_ic)], 1),
        "S_ic": torch.full_like(x_ic, cfg["swr"]),
        "X_in": torch.cat([torch.zeros_like(t_bc), t_bc], 1),
        "S_in": torch.full_like(t_bc, cfg["s_inj"]),
        "X_f": torch.cat([x_f, t_f], 1),
    }
    return {k: v.to(device) for k, v in d.items()}


def residual(model, X, cfg):
    X = X.clone().requires_grad_(True)
    S = model(X)
    g = grad(S, X)
    S_x, S_t = g[:, 0:1], g[:, 1:2]
    f_x = grad(_fw_torch(S, cfg), X)[:, 0:1]
    S_xx = grad(S_x, X)[:, 0:1]
    return S_t + f_x - cfg["D"] * S_xx


def loss(model, d, cfg):
    L_f = torch.mean(residual(model, d["X_f"], cfg) ** 2)
    L_ic = torch.mean((model(d["X_ic"]) - d["S_ic"]) ** 2)
    L_bc = torch.mean((model(d["X_in"]) - d["S_in"]) ** 2)
    L = cfg["w_ic"] * L_ic + cfg["w_bc"] * L_bc + cfg["w_f"] * L_f
    return L, {"L": L.item(), "Lic": L_ic.item(), "Lbc": L_bc.item(), "Lf": L_f.item()}


def inlet_error(u_pred, cfg):
    return float(np.mean(np.abs(u_pred[0, GRID_T > 0.05] - cfg["s_inj"])))



def _fw(c, sw):
    sw = np.asarray(sw, float)
    den = 1 - c["sor"] - c["swr"]
    lw = c["krw0"] * ((sw - c["swr"]) / den) ** c["nw"] / c["mu_w"]
    lo = c["kro0"] * ((1 - sw - c["sor"]) / den) ** c["no"] / c["mu_o"]
    return lw / (lw + lo)


def welge(c):
    sw = np.linspace(c["swr"], 1 - c["sor"], c["n_welge"])
    fw = _fw(c, sw)
    dfw = np.gradient(fw, sw, edge_order=c["edge_order"])
    m = (fw[1:] - fw[0]) / (sw[1:] - sw[0])
    i = int(np.argmax(m)) + 1
    v_shock = float(m[i - 1])
    v_branch = np.minimum(dfw[i:], v_shock)[::-1]
    s_branch = sw[i:][::-1]

    def s_xt(x, t):
        x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
        xi = np.full(x.shape, np.inf)
        np.divide(x, t, out=xi, where=t > 0)
        xi[(t <= 0) & (x <= 0)] = 0.0
        return np.where(xi > v_shock, c["swr"], np.interp(xi, v_branch, s_branch))

    return {"v_shock": v_shock, "s_front": float(sw[i]), "s_xt": s_xt,
            "dfw": lambda s: float(np.interp(s, sw, dfw))}


def _crossing(z, s, thr, falling):
    side = s < thr if falling else s > thr
    idx = np.where(side[1:] & ~side[:-1])[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    return float(z[i] + (thr - s[i]) * (z[i + 1] - z[i]) / (s[i + 1] - s[i]))


def _mean_std(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan")


def evaluate(predict, cfg):
    W = welge(cfg)
    sw_ini = cfg["swr"]
    shock = W["s_front"] > sw_ini + 1e-2
    thr = (sw_ini + W["s_front"]) / 2 if shock else 0.5

    X, T = np.meshgrid(np.linspace(0, 1, 200), np.linspace(1e-4, 1, 200))
    mse = float(np.mean((predict(X.ravel(), T.ravel()) - W["s_xt"](X.ravel(), T.ravel())) ** 2))

    tt = np.linspace(0, 1, 100001)
    t_bt_w = _crossing(tt, W["s_xt"](np.ones_like(tt), tt), thr, falling=False)
    t_bt_p = _crossing(tt, predict(np.ones_like(tt), tt), thr, falling=False)
    t_front_max = t_bt_w if np.isfinite(t_bt_w) else np.inf
    t_mass_max = 1 / max(W["v_shock"], W["dfw"](sw_ini))

    xf = np.linspace(0, 1, 10001)
    out = {"mse": mse, "threshold": thr, "breakthrough_welge": t_bt_w, "breakthrough_pinn": t_bt_p}
    for k, level in enumerate([thr] + cfg.get("extra_isolines", [])):
        err = [abs(_crossing(xf, predict(xf, np.full_like(xf, t)), level, True)
                   - _crossing(xf, W["s_xt"](xf, t), level, True))
               for t in FRONT_TIMES if t < t_front_max]
        key = "front_err" if k == 0 else f"front_err_{level:g}"
        out[key], out[key + "_std_t"] = _mean_std(err)

    xm = np.linspace(0, 1, 20001)
    rel = []
    for k in range(1, 11):
        t = round(0.05 * k, 2)
        if t < t_mass_max:
            va = float(trapz(W["s_xt"](xm, t), xm))
            vp = float(trapz(predict(xm, np.full_like(xm, t)), xm))
            rel.append(abs(vp - va) / va)
    out["mass_err"], out["mass_err_std_t"] = _mean_std(rel)
    return out
