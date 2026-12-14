import json
import os

import numpy as np
import torch

from pde_benchmarks.allen_cahn.solver import ginzburg_landau_energy
from pde_benchmarks.psyncnet import models as m



def r2(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    return float(1.0 - np.sum((pred - ref) ** 2) / np.sum((ref - ref.mean()) ** 2))


def relative_l2(pred, ref):
    pred, ref = np.asarray(pred), np.asarray(ref)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def interface_positions(u, x):
    u, x = np.asarray(u, float), np.asarray(x, float)
    L = (x[1] - x[0]) * len(x)
    pos = u > 0
    nxt = np.roll(np.arange(len(u)), -1)
    i = np.nonzero(pos != pos[nxt])[0]
    u0, u1 = u[i], u[nxt[i]]
    frac = np.where(u1 != u0, u0 / (u0 - u1), 0.5)
    z = x[i] + frac * (x[1] - x[0])
    return x[0] + np.mod(z - x[0], L)


def interface_error(pred, ref, x):
    zp, zr = interface_positions(pred, x), interface_positions(ref, x)
    match = bool(len(zp) == len(zr))
    if len(zr) == 0 or len(zp) == 0:
        return float("nan"), match
    L = (x[1] - x[0]) * len(x)
    d = np.abs(zr[:, None] - zp[None, :])
    d = np.minimum(d, L - d)
    return float(np.mean(d.min(axis=1))), match


def phase_error(pred, ref):
    w = np.abs(ref) ** 2
    ph = np.angle(pred * np.conj(ref))
    return float(np.sqrt(np.sum(w * ph ** 2) / np.sum(w)))


def _summ(v):
    v = np.asarray(v, float)
    f = v[np.isfinite(v)]
    if f.size == 0:
        return {"median": float("nan"), "p90": float("nan"), "max": float("nan"), "n_nonfinite": int(v.size)}
    return {"median": float(np.median(f)), "p90": float(np.quantile(f, 0.9)), "max": float(np.max(f)),
            "mean": float(np.mean(f)), "n_nonfinite": int(v.size - f.size)}




@torch.no_grad()
def predict_one_step(model, U, TH, cases, batch=512):
    idx = m.one_step_pairs(cases, U.shape[1])
    out = []
    for i in range(0, len(idx), batch):
        c = torch.as_tensor(idx[i:i + batch, 0], device=U.device)
        s = torch.as_tensor(idx[i:i + batch, 1], device=U.device)
        out.append(model(U[c, s], TH[c])[0].cpu())
    return torch.cat(out).reshape(len(cases), U.shape[1] - 1, *U.shape[2:]).numpy()


@torch.no_grad()
def predict_rollout(model, U, TH, cases, batch=64):
    out = []
    for i in range(0, len(cases), batch):
        c = torch.as_tensor(np.asarray(cases[i:i + batch]), device=U.device)
        out.append(m.rollout(model, U[c, 0], TH[c], U.shape[1] - 1).cpu())
    return torch.cat(out).numpy()


def evaluate_model(model, data, cases, device):
    model.eval()
    pde = data["pde"]
    U = torch.as_tensor(data["U"], device=device)
    TH = torch.as_tensor(data["theta_norm"], dtype=torch.float32, device=device)
    ref = data["U"][cases].astype(np.float64)
    one = predict_one_step(model, U, TH, cases).astype(np.float64)
    roll = predict_rollout(model, U, TH, cases).astype(np.float64)
    x, theta = data["x"], data["theta"][cases]
    n, n_t = len(cases), ref.shape[1]
    diff = roll[:, 1:] - ref[:, 1:]
    with np.errstate(over="ignore", invalid="ignore"):
        err_t = np.linalg.norm(diff.reshape(n, n_t - 1, -1), axis=-1) / \
            np.linalg.norm(ref[:, 1:].reshape(n, n_t - 1, -1), axis=-1)
        roll_mse_case = np.mean(diff.reshape(n, -1) ** 2, axis=-1)
        roll_r2_case = np.array([r2(roll[i, 1:], ref[i, 1:]) if np.all(np.isfinite(roll[i])) else np.nan
                                 for i in range(n)])
    finite = np.all(np.isfinite(roll.reshape(n, -1)), axis=1)
    diverged = (~finite) | (err_t[:, -1] > 1.0)
    one_err = one - ref[:, 1:]
    res = {
        "one_step": {"mse": float(np.mean(one_err ** 2)), "r2": r2(one, ref[:, 1:]),
                     "rel_l2_per_case": _summ([relative_l2(one[i], ref[i, 1:]) for i in range(n)])},
        "rollout": {"mse_pooled": float(np.mean(diff ** 2)) if finite.all() else float("nan"),
                    "mse_per_case": _summ(roll_mse_case),
                    "r2_pooled": r2(roll[finite, 1:], ref[finite, 1:]) if finite.any() else float("nan"),
                    "r2_per_case": _summ(roll_r2_case),
                    "rel_l2_final": _summ(err_t[:, -1]),
                    "rel_l2_max_over_time": _summ(np.nanmax(err_t, axis=1)),
                    "n_diverged": int(diverged.sum()), "n_nonfinite": int((~finite).sum())},
    }
    per_case = {"rel_l2_vs_time": err_t.tolist(), "rollout_mse": roll_mse_case.tolist(),
                "theta": theta.tolist(), "case_index": np.asarray(cases).tolist()}
    if pde == "allen_cahn":
        eps, lam = theta[:, 0], theta[:, 1]
        with np.errstate(over="ignore", invalid="ignore"):
            E_ref = ginzburg_landau_energy(ref[:, :, 0], x, eps, lam)
            E_pred = ginzburg_landau_energy(np.where(np.isfinite(roll), roll, 0.0)[:, :, 0], x, eps, lam)
            e_rel = np.abs(E_pred - E_ref) / E_ref
            e_rel[~finite] = np.nan
            incr = np.diff(E_pred, axis=1) > 1e-9 * np.abs(E_pred[:, :-1])
        ifc = [[interface_error(roll[i, k, 0], ref[i, k, 0], x) for k in range(1, n_t)] for i in range(n)]
        ifc_err = np.array([[e for e, _ in row] for row in ifc])
        ifc_match = np.array([[mt for _, mt in row] for row in ifc])
        ifc_err[~finite] = np.nan
        res["allen_cahn"] = {
            "interface_error_final": _summ(ifc_err[:, -1]),
            "interface_error_max_over_time": _summ(np.nanmax(ifc_err, axis=1)),
            "interface_count_mismatch_frac_final": float(np.mean(~ifc_match[:, -1])),
            "interface_count_mismatch_frac_all_times": float(np.mean(~ifc_match)),
            "energy_rel_error_final": _summ(e_rel[:, -1]),
            "energy_rel_error_max_over_time": _summ(np.nanmax(e_rel[:, 1:], axis=1)),
            "energy_increase_step_frac": float(np.mean(incr[finite])) if finite.any() else float("nan"),
        }
        per_case.update(interface_error_final=ifc_err[:, -1].tolist(), energy_rel_error_final=e_rel[:, -1].tolist())
    else:
        h_ref = ref[:, :, 0] + 1j * ref[:, :, 1]
        h_pred = roll[:, :, 0] + 1j * roll[:, :, 1]
        dx = x[1] - x[0]
        with np.errstate(over="ignore", invalid="ignore"):
            N_ref = np.sum(np.abs(h_ref) ** 2, axis=-1) * dx
            N_pred = np.sum(np.abs(h_pred) ** 2, axis=-1) * dx
            norm_dev = np.abs(N_pred - N_ref[:, :1]) / N_ref[:, :1]
            ph = np.array([[phase_error(h_pred[i, k], h_ref[i, k]) if finite[i] else np.nan
                            for k in range(1, n_t)] for i in range(n)])
        norm_dev[~finite] = np.nan
        res["nls"] = {"norm_rel_dev_max_over_time": _summ(np.nanmax(norm_dev, axis=1)),
                      "norm_rel_dev_final": _summ(norm_dev[:, -1]),
                      "phase_error_final_rad": _summ(ph[:, -1]),
                      "phase_error_max_over_time_rad": _summ(np.nanmax(ph, axis=1))}
        per_case.update(norm_rel_dev_max=np.nanmax(norm_dev, axis=1).tolist(), phase_error_final=ph[:, -1].tolist())
    return res, per_case, roll.astype(np.float32)


def persistence_one_step(data, cases):
    ref = data["U"][cases].astype(np.float64)
    return {"mse": float(np.mean((ref[:, :-1] - ref[:, 1:]) ** 2)), "r2": r2(ref[:, :-1], ref[:, 1:])}



LABELS = {"fusion": "PSyncNet (fusion)", "baseline": "Baseline FNO($\\theta$)",
          "expert_0": "Expert 1 alone", "expert_1": "Expert 2 alone"}
COLORS = {"fusion": "C3", "baseline": "C0", "expert_0": "C2", "expert_1": "C1"}


def _expert_labels(names):
    sym = {"eps": r"$\varepsilon$", "lam": r"$\lambda$", "g": r"$g$", "a": r"$a$"}
    return {f"expert_{j}": f"Expert {sym[n]} alone" for j, n in enumerate(names)}


def plot_error_vs_time(results_by_pde, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"allen_cahn": "Allen--Cahn", "nls": "NLS"}
    fig, axes = plt.subplots(1, len(results_by_pde), figsize=(5.2 * len(results_by_pde), 3.6), squeeze=False)
    for ax, (pde, r) in zip(axes[0], results_by_pde.items()):
        t = np.asarray(r["t"])[1:]
        labels = {**LABELS, **_expert_labels(r["param_names"])}
        for key in ("expert_0", "expert_1", "baseline", "fusion"):
            e = np.asarray(r["per_case"][key]["rel_l2_vs_time"], float)
            med = np.nanmedian(e, axis=0)
            lo, hi = np.nanquantile(e, 0.25, axis=0), np.nanquantile(e, 0.9, axis=0)
            ax.plot(t, med, color=COLORS[key], label=labels[key], lw=1.6)
            ax.fill_between(t, lo, hi, color=COLORS[key], alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("$t$")
        ax.set_ylabel("relative $L^2$ error of the rollout")
        ax.set_title(f"{titles[pde]}: {len(r['per_case']['fusion']['rel_l2_vs_time'])} test cases", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_regimes(regimes_by_pde, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"allen_cahn": "Allen--Cahn", "nls": "NLS"}
    style = {"joint": ("-", "joint 2D data"), "sweep_only": ("--", "sweeps only")}
    labels = {**LABELS, "baseline_bl": "BL-style baseline FNO($\\theta$)"}
    colors = {**COLORS, "baseline_bl": "C4"}
    fig, axes = plt.subplots(1, len(regimes_by_pde), figsize=(5.2 * len(regimes_by_pde), 3.6), squeeze=False)
    for ax, (pde, regs) in zip(axes[0], regimes_by_pde.items()):
        for regime, r in regs.items():
            t = np.asarray(r["t"])[1:]
            for key in ("fusion", "baseline", "baseline_bl"):
                if key not in r["per_case"]:
                    continue
                e = np.asarray(r["per_case"][key]["rel_l2_vs_time"], float)
                ls, lab = style[regime]
                ax.plot(t, np.nanmedian(e, axis=0), ls, color=colors[key], lw=1.6, label=f"{labels[key]}, {lab}")
        ax.set_yscale("log")
        ax.set_xlabel("$t$")
        ax.set_ylabel("median relative $L^2$ error of the rollout")
        ax.set_title(titles[pde], fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cases(pde, data, r, rolls, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    err = np.asarray(r["per_case"]["fusion"]["rel_l2_vs_time"], float)[:, -1]
    order = np.argsort(np.where(np.isfinite(err), err, np.inf))
    picks = {"typical": order[len(order) // 2], "worst": order[-1]}
    x, t = data["x"], data["t"]
    times = [len(t) // 5, len(t) // 2, len(t) - 1]
    names = r["param_names"]
    sym = {"eps": r"\varepsilon", "lam": r"\lambda", "g": "g", "a": "a"}
    fig, axes = plt.subplots(2, len(times), figsize=(4.0 * len(times), 6.0), squeeze=False)
    cases = np.asarray(r["test_cases"])
    for row, (kind, i) in enumerate(picks.items()):
        th = data["theta"][cases[i]]
        ref = data["U"][cases[i]]
        for col, k in enumerate(times):
            ax = axes[row, col]
            if pde == "allen_cahn":
                f = lambda a: a[..., 0, :]
                ylab = "$u$"
            else:
                f = lambda a: np.hypot(a[..., 0, :], a[..., 1, :])
                ylab = "$|h|$"
            ax.plot(x, f(ref[k]), "k-", lw=2.0, label="reference")
            ax.plot(x, f(rolls["fusion"][i, k]), "--", color=COLORS["fusion"], lw=1.4, label=LABELS["fusion"])
            ax.plot(x, f(rolls["baseline"][i, k]), ":", color=COLORS["baseline"], lw=1.6, label=LABELS["baseline"])
            ax.set_title(f"{kind} case, ${sym[names[0]]}={th[0]:.3g}$, ${sym[names[1]]}={th[1]:.3g}$, "
                         f"$t={t[k]:.2f}$", fontsize=8)
            ax.set_xlabel("$x$")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            if pde == "nls":
                ax.set_xlim(-6, 6)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return {k: {"case_index": int(cases[i]), "theta": data["theta"][cases[i]].tolist(),
                "fusion_rel_l2_final": float(err[i])} for k, i in picks.items()}


def plot_error_maps(results_by_pde, data_by_pde, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
    sym = {"eps": r"$\varepsilon$", "lam": r"$\lambda$", "g": r"$g$", "a": r"$a$"}
    titles = {"allen_cahn": "Allen--Cahn", "nls": "NLS"}
    TICKS = {"allen_cahn": ([0.005, 0.01, 0.02, 0.03], [1, 2, 5, 10]), "nls": ([0.5, 1, 2], [0.5, 1, 2])}
    fig, axes = plt.subplots(len(results_by_pde), 2, figsize=(9, 3.6 * len(results_by_pde)), squeeze=False)
    for row, (pde, r) in enumerate(results_by_pde.items()):
        d = data_by_pde[pde]
        n0, n1 = r["param_names"]
        tr = d["theta"][d["grid_train"]]
        errs = {k: np.asarray(r["per_case"][k]["rel_l2_vs_time"], float)[:, -1] for k in ("fusion", "baseline")}
        allv = np.concatenate([v[np.isfinite(v)] for v in errs.values()])
        norm = LogNorm(max(allv.min(), 1e-4), max(allv.max(), 1e-3))
        th = np.asarray(r["per_case"]["fusion"]["theta"])
        for col, (k, e) in enumerate(errs.items()):
            ax = axes[row, col]
            ax.scatter(tr[:, 0], tr[:, 1], s=6, c="0.75", label="fusion training cases")
            sc = ax.scatter(th[:, 0], th[:, 1], c=np.where(np.isfinite(e), e, norm.vmax), s=40, cmap="viridis",
                            norm=norm, edgecolors="k", linewidths=0.4, label="test cases")
            if "corner" in r and r["corner"]:
                thc = np.asarray(r["corner"]["per_case"][k]["theta"])
                ec = np.asarray(r["corner"]["per_case"][k]["rel_l2_vs_time"], float)[:, -1]
                ax.scatter(thc[:, 0], thc[:, 1], c=np.where(np.isfinite(ec), ec, norm.vmax), s=40, marker="s",
                           cmap="viridis", norm=norm, edgecolors="r", linewidths=0.8,
                           label="excluded corner ($ga^2>4$)")
                gg = np.geomspace(1.0, 2.0, 50)
                ax.plot(gg, np.sqrt(4.0 / gg), "r-", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            for axis, ticks in zip((ax.xaxis, ax.yaxis), TICKS[pde]):
                axis.set_major_locator(FixedLocator(ticks))
                axis.set_major_formatter(FixedFormatter([f"{v:g}" for v in ticks]))
                axis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(sym[n0])
            ax.set_ylabel(sym[n1])
            ax.set_title(f"{titles[pde]}, {LABELS[k]}: final rollout error "
                         f"(median {np.nanmedian(e):.2g})", fontsize=8)
            fig.colorbar(sc, ax=ax, label="relative $L^2$ error at final time")
        axes[row, 0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1)
