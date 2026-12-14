import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import bl_solver as bl
import evaluate_bl
import generate_bl_datasets as gen
from fusion_model_utils import FNO1d, ExpertAttentionFusion, get_expert_outputs
from pde_benchmarks.psyncnet import models as m
from pde_benchmarks.psyncnet import train as tr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

ROOT = tr.ROOT
DATA_DIR, RESULTS_DIR = tr.DATA_DIR, tr.RESULTS_DIR
CKPT_DIR = os.path.join(tr.CKPT_DIR, "bl")
FIG_DIR = tr.FIG_DIR
JOINT_FILE, SWEEP_FILE = "fusion_multiparam.npz", "fusion_sweep_combined.npz"
METRICS_PATH = os.path.join(RESULTS_DIR, "bl_matched_baseline_metrics.json")
REGIMES = ("joint", "sweep_only")

ROWS_PER_CASE = gen.N_TAU_STEPS - 1
MODES = 10

EXPERT_FILES = {"Mobility": "P-Melody_Mobility_BL.pth", "Corey": "P-Melody_Corey_BL.pth", "Perm": "P-Melody_Perm_BL.pth"}
FUSION_FILES = {"joint": "expert_attention_bl_best.pth", "sweep_only": os.path.join("results", "fusion_sweep_trained.pth")}
PAPER_BASELINE_FILES = {"joint": os.path.join("results", "baseline_fno_best.pth"),
                        "sweep_only": os.path.join("results", "baseline_fno_sweep.pth")}

EXPERT_TRAINING = dict(epochs=50, batch_size=32, train_frac=0.8,
                       sweep_cases={"Mobility": 50, "Corey": 40, "Perm": 50})
FUSION_TRAINING = dict(epochs=30, batch_size=16, train_pairs={"joint": 140 * ROWS_PER_CASE, "sweep_only": 118 * ROWS_PER_CASE})

MATCHED = dict(lr=1e-3, batch_size=16, roll_batch=16, w2=0.15, K=6, patience=5)



def trajectories_from_pairs(inputs, targets, rows_per_case=ROWS_PER_CASE):
    n_rows, _, nx = inputs.shape
    if n_rows % rows_per_case:
        raise ValueError(f"{n_rows} rows is not a multiple of rows_per_case={rows_per_case}")
    n = n_rows // rows_per_case
    s_in = inputs[:, 0].reshape(n, rows_per_case, nx)
    tg = targets.reshape(n, rows_per_case, nx)
    if not np.array_equal(s_in[:, 1:], tg[:, :-1]):
        raise ValueError("pairs are not consecutive states of one trajectory per case")
    ch = inputs[:, 1:].reshape(n, rows_per_case, -1, nx)
    if not np.array_equal(ch, np.broadcast_to(ch[:, :1, :, :1], ch.shape)):
        raise ValueError("parameter channels are not constant within a case")
    U = np.concatenate([s_in, tg[:, -1:]], axis=1)[:, :, None, :]
    return np.ascontiguousarray(U, dtype=np.float32), np.ascontiguousarray(ch[:, 0, :, 0], dtype=np.float32)


def _per_case(a, rows_per_case=ROWS_PER_CASE):
    a = np.asarray(a)
    r = a.reshape(len(a) // rows_per_case, rows_per_case, *a.shape[1:])
    if not np.array_equal(r, np.broadcast_to(r[:, :1], r.shape)):
        raise ValueError("per-row labels are not constant within a case")
    return r[:, 0]


def load_regime(regime, data_dir=DATA_DIR):
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    parts = []
    for f in (JOINT_FILE, SWEEP_FILE):
        z = np.load(os.path.join(data_dir, f))
        U, th = trajectories_from_pairs(z["inputs"], z["targets"])
        parts.append((U, th, _per_case(z["params"]), _per_case(z["split"]), np.asarray(z["grid"])))
    (U_j, th_j, p_j, s_j, x), (U_s, th_s, p_s, s_s, x_s) = parts
    if not np.array_equal(x, x_s):
        raise ValueError("joint and sweep datasets have different grids")
    off = len(U_j)
    test = np.nonzero(s_j == 1)[0]
    test = test[np.lexsort(p_j[test].T[::-1])]
    if regime == "joint":
        train = np.concatenate([np.nonzero(s_j == 0)[0], np.nonzero(s_s == 0)[0] + off])
        val = np.nonzero(s_j == 2)[0]
    else:
        train, val = np.nonzero(s_s == 0)[0] + off, np.nonzero(s_s == 2)[0] + off
    return dict(regime=regime, U=np.concatenate([U_j, U_s]), theta_norm=np.concatenate([th_j, th_s]),
                theta=np.concatenate([p_j, p_s]).astype(np.float32), x=x, train=train, val=val, test=test,
                n_joint_cases=off)



class BLMassBalance:
    name = "BL mass balance |V(pred) - V(true)|"

    def __init__(self, x_grid):
        self.x = torch.as_tensor(x_grid, dtype=torch.float32)

    def __call__(self, pred, prev, target, theta_phys):
        x = self.x.to(pred.device)
        return torch.mean(torch.abs(torch.trapezoid(pred[:, 0], x, dim=-1) - torch.trapezoid(target[:, 0], x, dim=-1)))


def _n_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def psyncnet_param_count():
    return 3 * _n_params(FNO1d(modes=MODES, width=64, in_channels=2)) + _n_params(ExpertAttentionFusion())


MATCHED_WIDTH = m.matched_width(psyncnet_param_count(), in_channels=4, out_channels=1, modes=MODES)


def build_matched_baseline(width=MATCHED_WIDTH, modes=MODES, residual=True):
    return m.ConditionedFNO(m.MultiChannelFNO1d(modes, width, in_channels=4, out_channels=1, residual=residual))


def psyncnet_step_budget():
    e = EXPERT_TRAINING
    experts = {k: e["epochs"] * int(np.ceil(int(e["train_frac"] * n * ROWS_PER_CASE) / e["batch_size"]))
               for k, n in e["sweep_cases"].items()}
    f = FUSION_TRAINING
    fusion = {r: f["epochs"] * int(np.ceil(n / f["batch_size"])) for r, n in f["train_pairs"].items()}
    return {"experts": experts, "fusion": fusion, "total": {r: sum(experts.values()) + fusion[r] for r in fusion}}


def matched_epochs(regime, n_train_pairs, batch_size=MATCHED["batch_size"]):
    return max(1, int(round(psyncnet_step_budget()["total"][regime] / np.ceil(n_train_pairs / batch_size))))



def _tensors(d, device):
    return (torch.as_tensor(d["U"], device=device), torch.as_tensor(d["theta_norm"], device=device),
            torch.as_tensor(d["theta"], device=device))


def ckpt_path(regime, seed, residual=True):
    return os.path.join(CKPT_DIR, f"seed{seed}_{regime}_matched_baseline{'' if residual else '_direct'}.pth")


def train_matched(regime, seed, device, log=print, residual=True):
    d = load_regime(regime)
    n_pairs = len(d["train"]) * ROWS_PER_CASE
    epochs = matched_epochs(regime, n_pairs)
    torch.manual_seed(seed + 1000)
    net = build_matched_baseline(residual=residual).to(device)
    b = MATCHED
    log(f"[bl {regime} s{seed}] matched baseline ({'residual' if residual else 'direct'} output): "
        f"width {MATCHED_WIDTH}, {_n_params(net)} params "
        f"(PSyncNet v2 {psyncnet_param_count()}); train/val/test cases {len(d['train'])}/{len(d['val'])}/"
        f"{len(d['test'])}; {n_pairs} train pairs; {epochs} epochs; PSyncNet v2 budget "
        f"{psyncnet_step_budget()['total'][regime]} steps; config {json.dumps(b)}")
    info = tr.train_stage(net, list(net.parameters()), _tensors(d, device), d["train"], d["val"],
                          BLMassBalance(d["x"]), epochs=epochs, lr=b["lr"], batch_size=b["batch_size"],
                          w2=b["w2"], K=b["K"], roll_batch=b["roll_batch"], ramp_inv=True, patience=b["patience"],
                          seed=seed + 1000, log=log,
                          tag=f"bl {regime} s{seed} matched baseline{'' if residual else ' direct'}")
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(net.fno.state_dict(), ckpt_path(regime, seed, residual))
    summary = {k: v for k, v in info.items() if k != "history"}
    summary.update(regime=regime, seed=seed, epochs=epochs, n_params=_n_params(net), width=MATCHED_WIDTH,
                   residual=residual, psyncnet_params=psyncnet_param_count(),
                   psyncnet_steps=psyncnet_step_budget()["total"][regime],
                   device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    with open(ckpt_path(regime, seed, residual).replace(".pth", ".json"), "w", encoding="utf8") as f:
        json.dump(summary, f, indent=1)
    log(f"[bl {regime} s{seed}{'' if residual else ' direct'}] done: best epoch {info['best_epoch'] + 1}/{epochs}, "
        f"val_sel {info['best_val_sel']:.4e}, "
        f"{info['optimizer_steps']} steps, {info['train_time_s']:.0f}s")
    return net, summary



def module_step(model):
    return lambda x4: model(x4, None)[0]


class StepModel(nn.Module):

    def __init__(self, step, modules):
        super().__init__()
        self.mods = nn.ModuleList(modules)
        self.step = step

    def forward(self, S_n_batch, expert_outputs=None):
        return self.step(S_n_batch), None


def load_experts(device):
    experts = []
    for name in ("Mobility", "Corey", "Perm"):
        e = FNO1d(modes=MODES, width=64, in_channels=2).to(device)
        e.load_state_dict(torch.load(os.path.join(ROOT, EXPERT_FILES[name]), map_location=device))
        e.eval()
        for p in e.parameters():
            p.requires_grad_(False)
        experts.append(e)
    return experts


def load_models(regime, device, seeds):
    out = {}
    experts = load_experts(device)
    fusion = ExpertAttentionFusion(embed_dim=64, num_heads=4, num_experts=3).to(device)
    fusion.load_state_dict(torch.load(os.path.join(ROOT, FUSION_FILES[regime]), map_location=device))
    fusion.eval()
    out["psyncnet_v2"] = (fusion, experts, get_expert_outputs, lambda x4: fusion(x4, get_expert_outputs(x4, experts))[0])
    base = FNO1d(modes=MODES, width=64, in_channels=4).to(device)
    base.load_state_dict(torch.load(os.path.join(ROOT, PAPER_BASELINE_FILES[regime]), map_location=device))
    base.eval()
    step_b = lambda x4: base(x4)
    out["paper_baseline"] = (StepModel(step_b, [base]), None, lambda s, e: None, step_b)
    for residual in (True, False):
        for seed in seeds:
            path = ckpt_path(regime, seed, residual)
            if not os.path.exists(path):
                continue
            net = build_matched_baseline(residual=residual).to(device)
            net.fno.load_state_dict(torch.load(path, map_location=device))
            net.eval()
            step_m = (lambda f: (lambda x4: f(x4)[:, 0]))(net.fno)
            label = f"matched_baseline{'' if residual else '_direct'}_seed{seed}"
            out[label] = (StepModel(step_m, [net]), None, lambda s, e: None, step_m)
    return out



def _x4(states, theta_norm):
    return torch.cat([states[:, None], theta_norm[:, :, None].expand(-1, -1, states.shape[-1])], dim=1)


@torch.no_grad()
def one_step_per_case(step, d, cases, device):
    x = gen.X_GRID
    res = {"mse": [], "front_error": [], "mass_balance_abs": [], "mass_balance_rel": []}
    for c in cases:
        U = torch.as_tensor(d["U"][c, :, 0], device=device)
        th = torch.as_tensor(d["theta_norm"][c], device=device)[None].expand(U.shape[0] - 1, -1)
        pred = step(_x4(U[:-1], th)).cpu().numpy()
        true = d["U"][c, 1:, 0]
        M = evaluate_bl._invert_log_norm(d["theta_norm"][c, 0], *gen.M_RANGE)
        n_w = evaluate_bl._invert_lin_norm(d["theta_norm"][c, 1], *gen.NW_RANGE)
        thr = bl.default_front_threshold(bl.welge_shock(M, n_w)[0])
        fe = [abs(bl.front_position(p, x, thr) - bl.front_position(t, x, thr)) for p, t in zip(pred, true)]
        vp = np.array([bl.cumulative_volume(p, x) for p in pred])
        vt = np.array([bl.cumulative_volume(t, x) for t in true])
        res["mse"].append(float(np.mean((pred.astype(np.float64) - true) ** 2)))
        res["front_error"].append(float(np.mean(fe)))
        res["mass_balance_abs"].append(float(np.mean(np.abs(vp - vt))))
        res["mass_balance_rel"].append(float(np.mean(np.abs(vp - vt) / np.maximum(vt, 1e-8))))
    return res


@torch.no_grad()
def rollout_rel_l2(step, d, cases, device):
    U = torch.as_tensor(d["U"][cases, :, 0], device=device)
    th = torch.as_tensor(d["theta_norm"][cases], device=device)
    s, err = U[:, 0], [torch.zeros(len(cases), device=device)]
    for n in range(1, U.shape[1]):
        s = step(_x4(s, th))
        err.append(torch.linalg.norm(s - U[:, n], dim=-1) / torch.linalg.norm(U[:, n], dim=-1))
    return torch.stack(err, dim=1).cpu().numpy()


def rollout_per_case(model, experts, get_eo, d, cases):
    params = d["theta"][cases]
    summary, rows = evaluate_bl.compute_breakthrough_metrics(model, experts, get_eo, params)
    if len(rows) != len(cases):
        raise RuntimeError(f"compute_breakthrough_metrics skipped {len(cases) - len(rows)} case(s)")
    for r, p in zip(rows, params):
        if not np.allclose([r["M"], r["n_w"], r["kappa"]], p):
            raise RuntimeError("rollout rows are not in the order of the test cases")
    return summary, {
        "breakthrough_detected": [bool(r["breakthrough_detected"]) for r in rows],
        "breakthrough_rel_error": [float(r["breakthrough_rel_error"]) if r["breakthrough_detected"] else float("inf")
                                   for r in rows],
        "rollout_front_error": [float(r["front_error_trained_segment_mean"]) for r in rows],
        "rollout_mass_balance": [float(r["mass_balance_error_trained_segment_mean"]) for r in rows],
        "tau_bt_pred": [float(r["tau_bt_pred"]) for r in rows],
        "tau_bt_true": [float(r["tau_bt_true"]) for r in rows],
    }


def _quantile(v, q):
    with np.errstate(invalid="ignore"):
        r = float(np.quantile(v, q))
    return float("inf") if np.isnan(r) and np.isinf(v).any() else r


def summarize_values(v):
    v = np.asarray(v, float)
    return {"median": _quantile(v, 0.5), "p90": _quantile(v, 0.9), "max": float(np.max(v)),
            "mean": float(np.mean(v)), "n": int(len(v))}


def win_fraction(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    wins, ties = int(np.sum(a < b)), int(np.sum(a == b))
    return {"wins": wins, "ties": ties, "losses": int(len(a) - wins - ties), "frac_wins": wins / len(a), "n": int(len(a))}


CASE_METRICS = ("mse", "front_error", "mass_balance_abs", "mass_balance_rel", "rollout_front_error",
                "rollout_mass_balance", "breakthrough_rel_error", "rollout_rel_l2_final", "rollout_rel_l2_mean")


def evaluate_regime(regime, device, seeds=(0, 1), log=print):
    d = load_regime(regime)
    test = d["test"]
    out = {"regime": regime, "n_test_cases": int(len(test)), "test_params": d["theta"][test].tolist(),
           "models": {}}
    for label, (model, experts, get_eo, step) in load_models(regime, device, seeds).items():
        t0 = time.perf_counter()
        per_case = one_step_per_case(step, d, test, device)
        bt_summary, roll = rollout_per_case(model, experts, get_eo, d, test)
        per_case.update(roll)
        rel = rollout_rel_l2(step, d, test, device)
        per_case["rollout_rel_l2_final"] = rel[:, -1].tolist()
        per_case["rollout_rel_l2_mean"] = rel[:, 1:].mean(axis=1).tolist()
        det = np.asarray(per_case["breakthrough_detected"])
        bt = np.asarray(per_case["breakthrough_rel_error"])
        rec = {
            "per_case": per_case, "rel_l2_vs_step": rel.tolist(),
            "summary": {k: summarize_values(per_case[k]) for k in CASE_METRICS},
            "breakthrough": {"n_detected": int(det.sum()), "n_cases": int(len(det)),
                             "rel_error_detected": summarize_values(bt[det]) if det.any() else None},
            "paper_style": {"one_step_mse": float(np.mean(per_case["mse"])),
                            "front_error_mean": float(np.mean(per_case["front_error"])),
                            "mass_balance_abs_mean": float(np.mean(per_case["mass_balance_abs"])),
                            "mass_balance_rel_mean": float(np.mean(per_case["mass_balance_rel"])),
                            "rollout_mass_balance_mean": bt_summary["mass_balance_error_in_dist_segment"][0],
                            "breakthrough_detected": f"{int(det.sum())}/{len(det)}",
                            "breakthrough_rel_error_mean_detected": bt_summary["breakthrough_rel_error_in_distribution"][0]},
            "eval_time_s": time.perf_counter() - t0,
        }
        out["models"][label] = rec
        log(f"[bl eval {regime}] {label}: " + json.dumps(rec["paper_style"]))
    psn = out["models"]["psyncnet_v2"]["per_case"]
    out["psyncnet_wins"] = {
        other: {k: win_fraction(psn[k], rec["per_case"][k]) for k in CASE_METRICS}
        for other, rec in out["models"].items() if other != "psyncnet_v2"}
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def run_evaluation(seeds=(0, 1), device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_info = {}
    for regime in REGIMES:
        for residual in (True, False):
            for s in seeds:
                p = ckpt_path(regime, s, residual).replace(".pth", ".json")
                if os.path.exists(p):
                    with open(p, encoding="utf8") as f:
                        train_info[f"{regime}{'' if residual else '_direct'}_seed{s}"] = json.load(f)
    res = {"description": "Matched PSyncNet versus FNO comparison on Buckley-Leverett", "config": {"matched": MATCHED, "width": MATCHED_WIDTH,
                                                                 "psyncnet_params": psyncnet_param_count(),
                                                                 "step_budget": psyncnet_step_budget()},
           "train": train_info, "regimes": {r: evaluate_regime(r, device, seeds) for r in REGIMES}}
    res["gpu_train_time_s"] = float(sum(v["train_time_s"] for v in train_info.values()))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf8") as f:
        json.dump(_jsonable(res), f, indent=1)
    print(f"wrote {METRICS_PATH}")
    return res



LABELS = {"psyncnet_v2": "PSyncNet v2", "paper_baseline": "baseline of the paper (one expert's size, one-step MSE)",
          "matched_baseline": "matched baseline FNO($\\theta$)",
          "matched_baseline_direct": "matched baseline FNO($\\theta$), direct output"}
COLORS = {"psyncnet_v2": "C3", "paper_baseline": "C4", "matched_baseline": "C0", "matched_baseline_direct": "C2"}


def _model_key(label):
    return label.rsplit("_seed", 1)[0] if label.startswith("matched") else label


def make_figure(path=METRICS_PATH):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(path, encoding="utf8") as f:
        res = json.load(f)
    titles = {"joint": "Joint (Latin-hypercube) data", "sweep_only": "Sweeps only"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, regime in zip(axes, REGIMES):
        models = res["regimes"][regime]["models"]
        for label, rec in models.items():
            key = _model_key(label)
            e = np.asarray(rec["rel_l2_vs_step"], float)[:, 1:]
            n = np.arange(1, e.shape[1] + 1)
            seed = label.rsplit("_seed", 1)[1] if label.startswith("matched") else None
            ls = "--" if seed == "1" else "-"
            ax.plot(n, np.median(e, axis=0), ls, color=COLORS[key], lw=1.6,
                    label=LABELS[key] + ("" if seed is None else f", seed {seed}"))
            if seed in (None, "0"):
                ax.fill_between(n, np.quantile(e, 0.25, axis=0), np.quantile(e, 0.9, axis=0), color=COLORS[key],
                                alpha=0.13, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("rollout step $n$ (log-spaced $\\tau$ grid of each case)")
        ax.set_title(f"{titles[regime]}: {res['regimes'][regime]['n_test_cases']} test cases", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("relative $L^2$ error of the rollout")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "bl_matched_rollout_error_vs_time.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    return out


TABLE_NAMES = {"psyncnet_v2": "PSyncNet v2", "paper_baseline": "Baseline do artigo",
               "matched_baseline": "Baseline casado", "matched_baseline_direct": "Baseline casado, saída direta"}


def _fmt(v):
    if v is None:
        return "–"
    if np.isinf(v):
        return "∞"
    return f"{v:.3g}" if abs(v) >= 1e-2 else f"{v:.2e}"


def _mpm(s):
    return f"{_fmt(s['median'])} / {_fmt(s['p90'])} / {_fmt(s['max'])}"


def markdown_tables(res):
    lines = []
    for regime in REGIMES:
        r = res["regimes"][regime]
        lines += [f"### {regime} ({r['n_test_cases']} casos de teste)", "",
                  "| Modelo | MSE 1 passo | Erro de frente 1 passo | MB 1 passo (abs.) | MB rollout | Erro de frente rollout "
                  "| Breakthrough detectado | Erro rel. de breakthrough (detectados) | Erro L2 rel. final do rollout |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for label, rec in r["models"].items():
            s, b = rec["summary"], rec["breakthrough"]
            name = TABLE_NAMES[_model_key(label)] + (f", semente {label.rsplit('_seed', 1)[1]}" if label.startswith("matched") else "")
            bt = _mpm(b["rel_error_detected"]) if b["rel_error_detected"] else "–"
            lines.append(f"| {name} | {_mpm(s['mse'])} | {_mpm(s['front_error'])} | {_mpm(s['mass_balance_abs'])} | "
                         f"{_mpm(s['rollout_mass_balance'])} | {_mpm(s['rollout_front_error'])} | {b['n_detected']}/{b['n_cases']} | "
                         f"{bt} | {_mpm(s['rollout_rel_l2_final'])} |")
        lines += ["", "Agregados no formato da tab:sweep_ablation (médias sobre pares ou passos; breakthrough: contagem e "
                  "média do erro relativo nos casos detectados):", "",
                  "| Modelo | MSE 1 passo | Erro de frente | MB (1 passo) | MB (rollout) | Breakthrough | Erro de breakthrough |",
                  "|---|---|---|---|---|---|---|"]
        for label, rec in r["models"].items():
            p = rec["paper_style"]
            name = TABLE_NAMES[_model_key(label)] + (f", semente {label.rsplit('_seed', 1)[1]}" if label.startswith("matched") else "")
            lines.append(f"| {name} | {_fmt(p['one_step_mse'])} | {_fmt(p['front_error_mean'])} | "
                         f"{_fmt(p['mass_balance_abs_mean'])} | {_fmt(p['rollout_mass_balance_mean'])} | "
                         f"{p['breakthrough_detected']} | {_fmt(p['breakthrough_rel_error_mean_detected'])} |")
        lines += ["", "Vitórias da PSyncNet v2 por caso (vitórias / empates / derrotas):", "",
                  "| Contra | " + " | ".join(CASE_METRICS) + " |", "|---|" + "---|" * len(CASE_METRICS)]
        for other, w in r["psyncnet_wins"].items():
            name = TABLE_NAMES[_model_key(other)] + (f", semente {other.rsplit('_seed', 1)[1]}" if other.startswith("matched") else "")
            lines.append(f"| {name} | " + " | ".join(f"{w[k]['wins']}/{w[k]['ties']}/{w[k]['losses']}" for k in CASE_METRICS) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Matched PSyncNet versus FNO comparison on Buckley-Leverett.")
    p.add_argument("command", choices=["train", "evaluate", "plot", "table"])
    p.add_argument("--regime", choices=list(REGIMES) + ["both"], default="both")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--direct", action="store_true", help="diagnóstico: baseline casado com saída direta")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.command == "train":
        regimes = REGIMES if a.regime == "both" else (a.regime,)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        for regime in regimes:
            name = f"bl_matched_baseline{'_direct' if a.direct else ''}_{regime}_train.log"
            with open(os.path.join(RESULTS_DIR, name), "a", encoding="utf8") as logf:
                def log(msg):
                    print(msg, flush=True)
                    logf.write(msg + "\n")
                    logf.flush()
                for seed in a.seeds:
                    train_matched(regime, seed, device, log=log, residual=not a.direct)
    elif a.command == "evaluate":
        run_evaluation(seeds=tuple(a.seeds), device=device)
    elif a.command == "plot":
        make_figure()
    else:
        with open(METRICS_PATH, encoding="utf8") as f:
            print(markdown_tables(json.load(f)))


if __name__ == "__main__":
    main()
