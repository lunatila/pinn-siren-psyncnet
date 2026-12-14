import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from pde_benchmarks.psyncnet import datasets as ds

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

GATE_THRESHOLD = 0.05
PDES = {
    "allen_cahn": dict(make=ds.make_allen_cahn_dataset, solve=ds.solve_allen_cahn_family,
                       ranges=[ds.AC_EPS_RANGE, ds.AC_LAM_RANGE], refs=(ds.AC_EPS_REF, ds.AC_LAM_REF)),
    "nls": dict(make=ds.make_nls_dataset, solve=ds.solve_nls_family,
                ranges=[ds.NLS_G_RANGE, ds.NLS_A_RANGE], refs=(ds.NLS_G_REF, ds.NLS_A_REF)),
}



def log_normalize(theta, ranges):
    lo = np.log([r[0] for r in ranges])
    hi = np.log([r[1] for r in ranges])
    return (np.log(theta) - lo) / (hi - lo)


def log_denormalize(z, ranges):
    lo = np.log([r[0] for r in ranges])
    hi = np.log([r[1] for r in ranges])
    return np.exp(lo + np.asarray(z) * (hi - lo))


def relative_error(theta_hat, theta):
    return np.abs(np.asarray(theta_hat) - np.asarray(theta)) / np.abs(np.asarray(theta))


def pair_features(u, idx, dt):
    u_n, u_np1, case = ds.make_pairs(u, idx)
    X = np.concatenate([u_n, (u_np1 - u_n) / dt], axis=-1)
    n_steps = u.shape[1] - 1
    step = np.tile(np.arange(n_steps), len(np.asarray(idx)))
    return np.ascontiguousarray(X.transpose(0, 2, 1)).astype(np.float32), case, step


def trajectory_features(u, idx):
    sel = u[np.asarray(idx)]
    n, n_t, n_x, C = sel.shape
    return np.ascontiguousarray(sel.transpose(0, 1, 3, 2).reshape(n, n_t * C, n_x)).astype(np.float32)


def _spectral_dxx(f, x):
    k = 2.0 * np.pi * np.fft.fftfreq(f.shape[-1], d=x[1] - x[0])
    return np.fft.ifft(-(k**2) * np.fft.fft(f, axis=-1), axis=-1)


def allen_cahn_residual_fit(u_n, u_np1, dt, x):
    u_n, u_np1 = np.asarray(u_n, float).ravel(), np.asarray(u_np1, float).ravel()
    ub = 0.5 * (u_n + u_np1)
    A = np.stack([np.real(_spectral_dxx(ub, x)), ub - ub**3], axis=1)
    c, *_ = np.linalg.lstsq(A, (u_np1 - u_n) / dt, rcond=None)
    return np.array([np.sqrt(max(c[0], 0.0)), c[1]])


def nls_residual_fit(h_n, h_np1, dt, x):
    h_n, h_np1 = np.asarray(h_n, complex).ravel(), np.asarray(h_np1, complex).ravel()
    hb = 0.5 * (h_n + h_np1)
    q = np.abs(hb) ** 2 * hb
    r = 1j * (h_np1 - h_n) / dt + 0.5 * _spectral_dxx(hb, x)
    g = -np.real(np.vdot(q, r)) / np.real(np.vdot(q, q))
    a = np.sqrt(np.sum(np.abs(h_n) ** 2) * (x[1] - x[0]) / 2.0)
    return np.array([g, a])



class ParamEncoder(nn.Module):

    def __init__(self, in_channels, n_x, width=32, n_out=2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, in_channels, 1))
        self.register_buffer("std", torch.ones(1, in_channels, 1))
        w = [width, 2 * width, 4 * width, 4 * width]

        def conv(ci, co, k, s=1):
            return nn.Conv1d(ci, co, k, stride=s, padding=k // 2, padding_mode="circular")

        layers = [conv(in_channels, w[0], 5), nn.GELU()]
        for ci, co in zip(w[:-1], w[1:]):
            layers += [conv(ci, co, 5, 2), nn.GELU(), conv(co, co, 3), nn.GELU()]
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(w[-1] * 8, 128), nn.GELU(), nn.Linear(128, n_out))

    def fit_normalization(self, X):
        X = torch.as_tensor(X)
        self.mean.copy_(X.mean(dim=(0, 2), keepdim=True))
        self.std.copy_(X.std(dim=(0, 2), keepdim=True).clamp_min(1e-8))

    def forward(self, x):
        return self.head(self.features((x - self.mean) / self.std))


def _predict(model, X, device, batch_size=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.as_tensor(X[i:i + batch_size]).to(device)).cpu().numpy())
    return np.concatenate(out)


def _mse(model, X, y, device):
    return float(np.mean((_predict(model, X, device) - y) ** 2))


def train_regressor(model, X_train, y_train, X_val, y_val, epochs, lr, batch_size, device, seed,
                    weight_decay=1e-4, log_every=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.fit_normalization(X_train)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.as_tensor(X_train).to(device)
    yt = torch.as_tensor(y_train, dtype=torch.float32).to(device)
    hist = {"initial_val_loss": _mse(model, X_val, y_val, device), "train_loss": [], "val_loss": []}
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        order = torch.as_tensor(rng.permutation(len(Xt)), device=device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            loss = torch.mean((model(Xt[b]) - yt[b]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        val = _mse(model, X_val, y_val, device)
        hist["train_loss"].append(total / len(order))
        hist["val_loss"].append(val)
        if val < best:
            best, best_state, hist["best_epoch"] = val, copy.deepcopy(model.state_dict()), epoch
        if log_every and (epoch + 1) % log_every == 0:
            print(f"  epoch {epoch + 1}/{epochs} train={hist['train_loss'][-1]:.3e} val={val:.3e}", flush=True)
    model.load_state_dict(best_state)
    hist["best_val_loss"] = best
    return hist



def _flatten(d):
    us, thetas, splits, offset = [d["u"]], [d["theta"]], {}, len(d["theta"])
    for key in ("train", "val", "test"):
        splits[f"grid_{key}"] = d[f"{key}_idx"]
    for name, s in d["sweeps"].items():
        us.append(s["u"])
        thetas.append(s["theta"])
        for key in ("train", "val", "test"):
            splits[f"sweep_{name}_{key}"] = s[f"{key}_idx"] + offset
        offset += len(s["theta"])
    u, theta = np.concatenate(us), np.concatenate(thetas)
    tr = np.concatenate([splits["grid_train"]] + [v for k, v in splits.items() if k.startswith("sweep") and k.endswith("_train")])
    va = np.concatenate([splits["grid_val"]] + [v for k, v in splits.items() if k.startswith("sweep") and k.endswith("_val")])
    return u, theta, tr, va, splits


def load_or_make_dataset(pde, cache=True):
    path = os.path.join(DATA_DIR, f"psyncnet_{pde}.npz")
    if cache and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    t0 = time.perf_counter()
    d = PDES[pde]["make"]()
    u, theta, tr, va, splits = _flatten(d)
    out = dict(u=u, theta=theta, train_idx=tr, val_idx=va, x=d["x"], t=d["t"], dt=np.float64(d["dt"]),
               param_names=np.array(d["param_names"]), gen_time_s=np.float64(time.perf_counter() - t0),
               **{f"split_{k}": v for k, v in splits.items()})
    if cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        np.savez(path, **out)
    return out


def _summary(rel, names):
    return {n: {"median": float(np.median(rel[:, j])), "p90": float(np.quantile(rel[:, j], 0.9)),
                "max": float(np.max(rel[:, j]))} for j, n in enumerate(names)}


def _pair_breakdown(rel, step, n_steps, names, n_windows=5):
    edges = np.linspace(0, n_steps, n_windows + 1).astype(int)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (step >= lo) & (step < hi)
        out.append({"steps": [int(lo), int(hi - 1)],
                    **{n: float(np.median(rel[m, j])) for j, n in enumerate(names)}})
    return out


def sensitivity(pde, rel_change=0.05):
    cfg = PDES[pde]
    (l0, h0), (l1, h1) = cfg["ranges"]
    points = {"ref": cfg["refs"], "lo_lo": (l0, l1), "lo_hi": (l0, h1), "hi_lo": (h0 / (1 + rel_change), l1),
              "hi_hi": (h0 / (1 + rel_change), h1 / (1 + rel_change))}
    base = np.array(list(points.values()), dtype=float)
    thetas = [base] + [base * np.where(np.arange(2) == j, 1 + rel_change, 1.0) for j in range(2)]
    u = cfg["solve"](np.concatenate(thetas))[0].astype(np.float64)
    n = len(base)
    u0, up = u[:n], [u[n:2 * n], u[2 * n:]]
    out = {}
    for i, name in enumerate(points):
        entry = {"theta": base[i].tolist()}
        for j in range(2):
            d_traj = np.linalg.norm(up[j][i] - u0[i]) / np.linalg.norm(u0[i])
            inc0 = u0[i][1:] - u0[i][:-1]
            incp = up[j][i][1:] - up[j][i][:-1]
            per_step = np.linalg.norm((incp - inc0).reshape(len(inc0), -1), axis=1) / \
                np.maximum(np.linalg.norm(inc0.reshape(len(inc0), -1), axis=1), 1e-300)
            state = np.linalg.norm((up[j][i] - u0[i]).reshape(u0.shape[1], -1), axis=1) / \
                np.linalg.norm(u0[i].reshape(u0.shape[1], -1), axis=1)
            entry[f"param{j}"] = {"trajectory_rel_change": float(d_traj),
                                  "increment_rel_change_first_step": float(per_step[0]),
                                  "increment_rel_change_last_step": float(per_step[-1]),
                                  "state_rel_change_last_time": float(state[-1])}
        out[name] = entry
    return out


def run_gate(pde, seeds=(0, 1, 2), traj_epochs=400, pair_epochs=60, device=None, cache=True):
    cfg = PDES[pde]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_or_make_dataset(pde, cache=cache)
    names = [str(n) for n in d["param_names"]]
    u, theta, tr, va, dt = d["u"], d["theta"], d["train_idx"], d["val_idx"], float(d["dt"])
    te = d["split_grid_test"]
    sweep_te = np.concatenate([d[k] for k in d if k.startswith("split_sweep") and k.endswith("_test")])
    z = log_normalize(theta, cfg["ranges"]).astype(np.float32)
    n_x, n_t, C = u.shape[2], u.shape[1], u.shape[3]
    res = {"pde": pde, "param_names": names, "ranges": cfg["ranges"], "threshold": GATE_THRESHOLD,
           "device": str(torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
           "data": {"n_cases_total": int(len(theta)), "n_train_cases": int(len(tr)), "n_val_cases": int(len(va)),
                    "n_test_cases_grid": int(len(te)), "n_test_cases_sweeps": int(len(sweep_te)),
                    "n_x": int(n_x), "n_t": int(n_t), "channels": int(C), "dt": dt,
                    "generation_time_s": float(d.get("gen_time_s", np.nan))},
           "theta_test_grid": theta[te].tolist(), "theta_train": theta[tr].tolist(),
           "trajectory": {"per_seed": []}, "pair": {"per_seed": []}}

    Xtr, Xva, Xte, Xsw = (trajectory_features(u, i) for i in (tr, va, te, sweep_te))
    for seed in seeds:
        t0 = time.perf_counter()
        model = ParamEncoder(Xtr.shape[1], n_x)
        hist = train_regressor(model, Xtr, z[tr], Xva, z[va], epochs=traj_epochs, lr=1e-3, batch_size=16,
                               device=device, seed=seed)
        rel = relative_error(log_denormalize(_predict(model, Xte, device), cfg["ranges"]), theta[te])
        rel_sw = relative_error(log_denormalize(_predict(model, Xsw, device), cfg["ranges"]), theta[sweep_te])
        res["trajectory"]["per_seed"].append({
            "seed": seed, "train_time_s": time.perf_counter() - t0, "best_epoch": hist["best_epoch"],
            "best_val_loss": hist["best_val_loss"], "test_grid": _summary(rel, names),
            "test_sweeps": _summary(rel_sw, names), "test_rel_err_per_case": rel.tolist()})
        print(f"[{pde}] trajectory seed {seed}: " + ", ".join(
            f"{n} median {np.median(rel[:, j]):.4f}" for j, n in enumerate(names)), flush=True)
    res["trajectory"]["params"] = int(sum(p.numel() for p in model.parameters()))

    Ptr, _, _ = pair_features(u, tr, dt)
    Pva, _, _ = pair_features(u, va, dt)
    Pte, case_te, step_te = pair_features(u, te, dt)
    ytr, yva = np.repeat(z[tr], n_t - 1, axis=0), np.repeat(z[va], n_t - 1, axis=0)
    th_te = np.repeat(theta[te], n_t - 1, axis=0)
    for seed in seeds:
        t0 = time.perf_counter()
        model = ParamEncoder(Ptr.shape[1], n_x)
        hist = train_regressor(model, Ptr, ytr, Pva, yva, epochs=pair_epochs, lr=1e-3, batch_size=64,
                               device=device, seed=seed)
        zp = _predict(model, Pte, device)
        rel = relative_error(log_denormalize(zp, cfg["ranges"]), th_te)
        zc = np.stack([np.median(zp[case_te == c], axis=0) for c in te])
        rel_case = relative_error(log_denormalize(zc, cfg["ranges"]), theta[te])
        res["pair"]["per_seed"].append({
            "seed": seed, "train_time_s": time.perf_counter() - t0, "best_epoch": hist["best_epoch"],
            "best_val_loss": hist["best_val_loss"], "test_grid_all_pairs": _summary(rel, names),
            "test_grid_case_median_of_pairs": _summary(rel_case, names),
            "by_time_window": _pair_breakdown(rel, step_te, n_t - 1, names),
            "test_rel_err_per_pair": rel.astype(np.float32).tolist()})
        print(f"[{pde}] pair seed {seed}: " + ", ".join(
            f"{n} median {np.median(rel[:, j]):.4f}" for j, n in enumerate(names)), flush=True)
    res["pair"]["params"] = int(sum(p.numel() for p in model.parameters()))
    res["pair"]["test_step_index"] = step_te.tolist()

    x = d["x"]
    fit = allen_cahn_residual_fit if pde == "allen_cahn" else nls_residual_fit
    u_n, u_np1, _ = ds.make_pairs(u.astype(np.float64), te)
    if C == 2:
        u_n, u_np1 = u_n[..., 0] + 1j * u_n[..., 1], u_np1[..., 0] + 1j * u_np1[..., 1]
    else:
        u_n, u_np1 = u_n[..., 0], u_np1[..., 0]
    est = np.stack([fit(a, b, dt, x) for a, b in zip(u_n, u_np1)])
    rel = relative_error(np.maximum(est, 1e-12), th_te)
    res["residual_fit"] = {"test_grid_all_pairs": _summary(rel, names),
                           "by_time_window": _pair_breakdown(rel, step_te, n_t - 1, names)}

    res["sensitivity_5pct"] = sensitivity(pde)

    for kind in ("trajectory", "pair"):
        key = "test_grid" if kind == "trajectory" else "test_grid_all_pairs"
        med = {n: float(np.median([s[key][n]["median"] for s in res[kind]["per_seed"]])) for n in names}
        res[kind]["median_over_seeds"] = med
        res[kind]["passes"] = {n: med[n] <= GATE_THRESHOLD for n in names}
    res["gate"] = {"criterion": "median relative error of each parameter on the grid test cases <= 0.05, "
                                "median over seeds; primary input = whole trajectory",
                   "passes": all(res["trajectory"]["passes"].values()),
                   "passes_from_pairs": all(res["pair"]["passes"].values())}
    res["total_train_time_s"] = float(sum(s["train_time_s"] for k in ("trajectory", "pair")
                                          for s in res[k]["per_seed"]))
    return res


def plot_error_maps(out_path, pdes=("allen_cahn", "nls")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    labels = {"eps": r"$\varepsilon$", "lam": r"$\lambda$", "g": r"$g$", "a": r"$a$"}
    titles = {"allen_cahn": "Allen--Cahn", "nls": "NLS"}
    fig, axes = plt.subplots(len(pdes), 2, figsize=(9, 3.6 * len(pdes)), squeeze=False)
    norm = LogNorm(1e-3, 0.3)
    for row, pde in enumerate(pdes):
        with open(os.path.join(RESULTS_DIR, f"psyncnet_{pde}_identifiability.json"), encoding="utf8") as f:
            r = json.load(f)
        th, tr = np.array(r["theta_test_grid"]), np.array(r["theta_train"])
        err = np.median(np.array([s["test_rel_err_per_case"] for s in r["trajectory"]["per_seed"]]), axis=0)
        n0, n1 = r["param_names"]
        for j, ax in enumerate(axes[row]):
            ax.scatter(tr[:, 0], tr[:, 1], s=6, c="0.75", label="training cases")
            sc = ax.scatter(th[:, 0], th[:, 1], c=err[:, j], s=40, cmap="viridis", norm=norm,
                            edgecolors="k", linewidths=0.4, label="test cases")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.tick_params(which="minor", labelsize=6)
            ax.set_xlabel(labels[n0])
            ax.set_ylabel(labels[n1])
            ax.set_title(f"{titles[pde]}: relative error of {labels[r['param_names'][j]]} "
                         f"(median {np.median(err[:, j]) * 100:.1f}%)", fontsize=9)
            fig.colorbar(sc, ax=ax, label="relative error")
        axes[row, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main(argv):
    if len(argv) > 1 and argv[1] == "plot":
        plot_error_maps(os.path.join(ROOT, "Paper", "pictures", "PSyncNet_other", "identifiability_error_maps.pdf"))
        return
    pde = argv[1] if len(argv) > 1 else "allen_cahn"
    res = run_gate(pde)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"psyncnet_{pde}_identifiability.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"gate": res["gate"], "trajectory": res["trajectory"]["median_over_seeds"],
                      "pair": res["pair"]["median_over_seeds"],
                      "residual_fit": {n: v["median"] for n, v in res["residual_fit"]["test_grid_all_pairs"].items()},
                      "total_train_time_s": res["total_train_time_s"]}, indent=1), flush=True)


if __name__ == "__main__":
    main(sys.argv)
