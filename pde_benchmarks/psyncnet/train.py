import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from pde_benchmarks.psyncnet import datasets as ds
from pde_benchmarks.psyncnet import evaluate as ev
from pde_benchmarks.psyncnet import identifiability as ident
from pde_benchmarks.psyncnet import models as m

try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

ROOT = ident.ROOT
DATA_DIR, RESULTS_DIR = ident.DATA_DIR, ident.RESULTS_DIR
CKPT_DIR = os.path.join(RESULTS_DIR, "psyncnet_checkpoints")
FIG_DIR = os.path.join(ROOT, "Paper", "pictures", "PSyncNet_other")

NLS_MAX_GA2 = 4.0
N_SWEEP = 40
SWEEP_SEED = 2026

CFG = dict(
    modes=10, width=64, residual=True,
    expert=dict(epochs=300, lr=3e-4, batch_size=32, grad_clip=1.0, patience=10),
    fusion=dict(epochs=30, lr=1e-3, batch_size=16, roll_batch=16, w2=0.15, K=3, patience=5,
                embed_dim=64, num_heads=4, residual=True),
    baseline=dict(lr=1e-3, batch_size=16, roll_batch=16, w2=0.15, K=3, patience=5),
    bl_baseline=dict(width=64, epochs=30, lr=1e-3, batch_size=64, patience=5),
)

SWEEP_ONLY_VAL_FRAC, SWEEP_ONLY_SEED = 0.15, 42



def nls_box_mask(theta, max_ga2=NLS_MAX_GA2):
    theta = np.atleast_2d(theta)
    return theta[:, 0] * theta[:, 1] ** 2 <= max_ga2 * (1 + 1e-12)


def assemble(pde, u_grid, theta_grid, grid_split, sweeps, x, t, names, ranges):
    us, ths, idx, off = [u_grid], [theta_grid], {}, len(theta_grid)
    tr, va, te = (np.asarray(i) for i in grid_split)
    corner = np.array([], dtype=int)
    if pde == "nls":
        keep = nls_box_mask(theta_grid)
        corner = np.sort(np.nonzero(~keep)[0])
        tr, va, te = (i[keep[i]] for i in (tr, va, te))
    idx.update(grid_train=tr, grid_val=va, grid_test=te, corner=corner)
    for j, name in enumerate(names):
        u, th, (s_tr, s_va, s_te) = sweeps[name]
        us.append(u)
        ths.append(th)
        idx.update({f"sweep{j}_train": s_tr + off, f"sweep{j}_val": s_va + off, f"sweep{j}_test": s_te + off})
        off += len(th)
    theta = np.concatenate(ths)
    U = np.ascontiguousarray(np.concatenate(us).transpose(0, 1, 3, 2)).astype(np.float32)
    return dict(pde=pde, U=U, theta=theta, theta_norm=ident.log_normalize(theta, ranges).astype(np.float32),
                x=np.asarray(x), t=np.asarray(t), dx=float(x[1] - x[0]), param_names=list(names),
                ranges=[list(r) for r in ranges], **{k: np.asarray(v, dtype=int) for k, v in idx.items()})


def _sweeps(pde):
    path = os.path.join(DATA_DIR, f"psyncnet_{pde}_sweeps{N_SWEEP}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {str(n): (z[f"u_{n}"], z[f"theta_{n}"], (z[f"tr_{n}"], z[f"va_{n}"], z[f"te_{n}"]))
                for n in z["names"]}, float(z["gen_time_s"])
    cfg = ident.PDES[pde]
    names = ("eps", "lam") if pde == "allen_cahn" else ("g", "a")
    t0 = time.perf_counter()
    rng = np.random.default_rng(SWEEP_SEED)
    out = {}
    for j, th in ds._sweep_thetas(N_SWEEP, cfg["ranges"], cfg["refs"]).items():
        out[names[j]] = (cfg["solve"](th)[0], th, ds.split_by_case(N_SWEEP, rng))
    gen = time.perf_counter() - t0
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(path, names=np.array(names), gen_time_s=gen,
             **{f"{k}_{n}": v for n, (u, th, sp) in out.items()
                for k, v in (("u", u), ("theta", th), ("tr", sp[0]), ("va", sp[1]), ("te", sp[2]))})
    return out, gen


def prepare_data(pde):
    d = ident.load_or_make_dataset(pde)
    n_grid = len(d["split_grid_train"]) + len(d["split_grid_val"]) + len(d["split_grid_test"])
    sweeps, gen_sweeps = _sweeps(pde)
    names = [str(n) for n in d["param_names"]]
    out = assemble(pde, d["u"][:n_grid], d["theta"][:n_grid],
                   (d["split_grid_train"], d["split_grid_val"], d["split_grid_test"]),
                   sweeps, d["x"], d["t"], names, ident.PDES[pde]["ranges"])
    out["generation_time_s"] = {"grid_and_gate_sweeps": float(d["gen_time_s"]), f"sweeps{N_SWEEP}": gen_sweeps}
    return out


def invariant_for(pde, dx):
    return m.AllenCahnDissipation(dx) if pde == "allen_cahn" else m.NLSNormViolation(dx)



def _to_device(data, device):
    return (torch.as_tensor(data["U"], device=device),
            torch.as_tensor(data["theta_norm"], dtype=torch.float32, device=device),
            torch.as_tensor(data["theta"], dtype=torch.float32, device=device))


def _idx(a, device):
    return (torch.as_tensor(a[:, 0], device=device), torch.as_tensor(a[:, 1], device=device))


@torch.no_grad()
def validation_loss(model, tensors, cases, invariant, *, w_inv, w2, K, chunk=256):
    model.eval()
    U, TH, PH = tensors
    dev = U.device
    one = m.one_step_pairs(cases, U.shape[1])
    acc = {"mse": 0.0, "inv": 0.0, "roll_mse": 0.0, "roll_inv": 0.0}
    for i in range(0, len(one), chunk):
        c = m.psyncnet_loss(model, U, TH, PH, _idx(one[i:i + chunk], dev), None, invariant, w_inv=1.0, w2=0.0, K=K)
        n = len(one[i:i + chunk]) / len(one)
        acc["mse"] += float(c["mse"]) * n
        acc["inv"] += float(c["inv"]) * n
    if w2 != 0.0:
        roll = m.rollout_starts(cases, U.shape[1], K)
        for i in range(0, len(roll), chunk):
            r = roll[i:i + chunk]
            c = m.psyncnet_loss(model, U, TH, PH, _idx(r[:1], dev), _idx(r, dev), invariant, w_inv=1.0, w2=1.0, K=K)
            n = len(r) / len(roll)
            acc["roll_mse"] += float(c["roll_mse"]) * n
            acc["roll_inv"] += float(c["roll_inv"]) * n
    acc["sel"] = acc["mse"] + w_inv * acc["inv"] + w2 * (acc["roll_mse"] + w_inv * acc["roll_inv"])
    return acc


def train_stage(model, trainable, tensors, train_cases, val_cases, invariant, *, epochs, lr, batch_size,
                w2=0.0, K=1, roll_batch=16, ramp_inv=False, grad_clip=None, patience=5, seed=0, log=print, tag=""):
    U, TH, PH = tensors
    dev = U.device
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(trainable, lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=patience, factor=0.5)
    pairs = m.one_step_pairs(train_cases, U.shape[1])
    starts = m.rollout_starts(train_cases, U.shape[1], K)
    inv = invariant if ramp_inv else None
    w_sel = 1.0 if ramp_inv else 0.0
    best, best_state, hist = float("inf"), None, []
    t0 = time.perf_counter()
    n_steps = 0
    for epoch in range(epochs):
        w_inv = m.w_mb_schedule(epoch, epochs) if ramp_inv else 0.0
        model.train()
        order = rng.permutation(len(pairs))
        tot, n_b, skipped = {"total": 0.0, "mse": 0.0, "inv": 0.0, "roll_mse": 0.0, "roll_inv": 0.0}, 0, 0
        for i in range(0, len(order), batch_size):
            one = _idx(pairs[order[i:i + batch_size]], dev)
            roll = _idx(starts[rng.integers(0, len(starts), roll_batch)], dev) if w2 != 0.0 else None
            c = m.psyncnet_loss(model, U, TH, PH, one, roll, inv, w_inv=w_inv, w2=w2, K=K)
            if not torch.isfinite(c["total"]):
                skipped += 1
                continue
            opt.zero_grad()
            c["total"].backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            opt.step()
            n_steps += 1
            for k in tot:
                tot[k] += float(c[k].detach())
            n_b += 1
        if n_b == 0:
            raise RuntimeError(f"{tag}: every batch of epoch {epoch} had a non-finite loss")
        val = validation_loss(model, tensors, val_cases, inv, w_inv=w_sel, w2=w2, K=K)
        sched.step(val["sel"])
        rec = {"epoch": epoch, "w_inv": w_inv, "lr": opt.param_groups[0]["lr"], "skipped": skipped,
               **{f"train_{k}": v / n_b for k, v in tot.items()}, **{f"val_{k}": v for k, v in val.items()}}
        hist.append(rec)
        mark = ""
        if val["sel"] < best:
            best, best_state, mark = val["sel"], copy.deepcopy(model.state_dict()), " *"
            best_epoch = epoch
        log(f"[{tag}] epoch {epoch + 1}/{epochs} w_inv={w_inv:.3f} train={rec['train_total']:.4e} "
            f"(mse {rec['train_mse']:.3e} inv {rec['train_inv']:.3e} rmse {rec['train_roll_mse']:.3e} "
            f"rinv {rec['train_roll_inv']:.3e}) val_sel={val['sel']:.4e} (mse {val['mse']:.3e} inv {val['inv']:.3e} "
            f"rmse {val['roll_mse']:.3e} rinv {val['roll_inv']:.3e}) lr={rec['lr']:.1e} "
            f"t={time.perf_counter() - t0:.0f}s{mark}")
    model.load_state_dict(best_state)
    return {"history": hist, "best_epoch": best_epoch, "best_val_sel": best, "train_time_s": time.perf_counter() - t0,
            "optimizer_steps": n_steps, "n_train_pairs": int(len(pairs)), "n_train_cases": int(len(train_cases)),
            "n_val_cases": int(len(val_cases))}


def n_params(module, trainable_only=False):
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only))


def run_seed(data, seed, device, cfg=None, log=print, ckpt_dir=None):
    cfg = cfg or CFG
    pde, C = data["pde"], data["U"].shape[2]
    P = len(data["param_names"])
    tensors = _to_device(data, device)
    invariant = invariant_for(pde, data["dx"])
    info = {"seed": seed}
    experts = []
    for p in range(P):
        torch.manual_seed(seed * 100 + p)
        fno = m.MultiChannelFNO1d(cfg["modes"], cfg["width"], C + 1, C, residual=cfg["residual"]).to(device)
        e = cfg["expert"]
        info[f"expert_{p}"] = train_stage(
            m.ExpertStep(fno, p), list(fno.parameters()), tensors, data[f"sweep{p}_train"], data[f"sweep{p}_val"],
            invariant, epochs=e["epochs"], lr=e["lr"], batch_size=e["batch_size"], grad_clip=e["grad_clip"],
            patience=e["patience"], seed=seed * 100 + p, log=log, tag=f"{pde} s{seed} expert {data['param_names'][p]}")
        experts.append(fno)
    f = cfg["fusion"]
    torch.manual_seed(seed)
    fusion = m.MultiChannelAttentionFusion(C, P, embed_dim=f["embed_dim"], num_heads=f["num_heads"]).to(device)
    net = m.PSyncNet(experts, fusion, residual=f.get("residual", False)).freeze_experts()
    info["fusion"] = train_stage(
        net, list(fusion.parameters()), tensors, data["grid_train"], data["grid_val"], invariant,
        epochs=f["epochs"], lr=f["lr"], batch_size=f["batch_size"], w2=f["w2"], K=f["K"], roll_batch=f["roll_batch"],
        ramp_inv=True, patience=f["patience"], seed=seed, log=log, tag=f"{pde} s{seed} fusion")
    target = n_params(net)
    width = m.matched_width(target, C + P, C, cfg["modes"])
    b = cfg["baseline"]
    union = np.concatenate([data["grid_train"]] + [data[f"sweep{p}_train"] for p in range(P)])
    steps_psn = sum(info[k]["optimizer_steps"] for k in info if k.startswith(("expert_", "fusion")))
    pairs_per_epoch = len(union) * (data["U"].shape[1] - 1)
    b_epochs = int(round(steps_psn / np.ceil(pairs_per_epoch / b["batch_size"])))
    torch.manual_seed(seed + 1000)
    bfno = m.MultiChannelFNO1d(cfg["modes"], width, C + P, C, residual=cfg["residual"]).to(device)
    base = m.ConditionedFNO(bfno)
    info["baseline"] = train_stage(
        base, list(bfno.parameters()), tensors, union, data["grid_val"], invariant, epochs=b_epochs, lr=b["lr"],
        batch_size=b["batch_size"], w2=b["w2"], K=b["K"], roll_batch=b["roll_batch"], ramp_inv=True,
        patience=b["patience"], seed=seed + 1000, log=log, tag=f"{pde} s{seed} baseline")
    info["params"] = {"expert_each": n_params(experts[0]), "fusion": n_params(fusion), "psyncnet_total": target,
                      "baseline": n_params(bfno), "baseline_width": width, "baseline_epochs": b_epochs}
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        for p, e in enumerate(experts):
            torch.save(e.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_expert_{data['param_names'][p]}.pth"))
        torch.save(fusion.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_fusion.pth"))
        torch.save(bfno.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_baseline.pth"))
    models = {"fusion": net, "baseline": base, **{f"expert_{p}": m.ExpertStep(e, p) for p, e in enumerate(experts)}}
    return models, info


def sweep_only_split(data, val_frac=SWEEP_ONLY_VAL_FRAC, seed=SWEEP_ONLY_SEED):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for j in range(len(data["param_names"])):
        cases = np.sort(np.concatenate([data[f"sweep{j}_{s}"] for s in ("train", "val", "test")]))
        order = rng.permutation(len(cases))
        n_val = max(1, int(round(val_frac * len(cases))))
        val.append(cases[order[:n_val]])
        train.append(cases[order[n_val:]])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


def load_experts(data, seed, device, cfg=None, ckpt_dir=None):
    cfg = cfg or CFG
    C = data["U"].shape[2]
    ckpt_dir = ckpt_dir or os.path.join(CKPT_DIR, data["pde"])
    experts = []
    for name in data["param_names"]:
        fno = m.MultiChannelFNO1d(cfg["modes"], cfg["width"], C + 1, C, residual=cfg["residual"]).to(device)
        fno.load_state_dict(torch.load(os.path.join(ckpt_dir, f"seed{seed}_expert_{name}.pth"), map_location=device))
        experts.append(fno)
    return experts


def run_seed_sweep_only(data, seed, device, experts, cfg=None, log=print, ckpt_dir=None, expert_steps=None):
    cfg = cfg or CFG
    pde, C = data["pde"], data["U"].shape[2]
    P = len(data["param_names"])
    tensors = _to_device(data, device)
    invariant = invariant_for(pde, data["dx"])
    train, val = sweep_only_split(data)
    n_t = data["U"].shape[1]
    if expert_steps is None:
        e = cfg["expert"]
        expert_steps = sum(e["epochs"] * int(np.ceil(len(data[f"sweep{p}_train"]) * (n_t - 1) / e["batch_size"]))
                           for p in range(P))
    info = {"seed": seed, "sweep_only_cases": {"train": int(len(train)), "val": int(len(val))},
            "expert_steps": int(expert_steps)}
    f = cfg["fusion"]
    torch.manual_seed(seed)
    fusion = m.MultiChannelAttentionFusion(C, P, embed_dim=f["embed_dim"], num_heads=f["num_heads"]).to(device)
    net = m.PSyncNet(experts, fusion, residual=f.get("residual", False)).freeze_experts()
    info["fusion"] = train_stage(
        net, list(fusion.parameters()), tensors, train, val, invariant, epochs=f["epochs"], lr=f["lr"],
        batch_size=f["batch_size"], w2=f["w2"], K=f["K"], roll_batch=f["roll_batch"], ramp_inv=True,
        patience=f["patience"], seed=seed, log=log, tag=f"{pde} s{seed} sweep-only fusion")
    target = n_params(net)
    width = m.matched_width(target, C + P, C, cfg["modes"])
    b = cfg["baseline"]
    steps_psn = expert_steps + info["fusion"]["optimizer_steps"]
    b_epochs = max(1, int(round(steps_psn / np.ceil(len(train) * (n_t - 1) / b["batch_size"]))))
    torch.manual_seed(seed + 1000)
    bfno = m.MultiChannelFNO1d(cfg["modes"], width, C + P, C, residual=cfg["residual"]).to(device)
    base = m.ConditionedFNO(bfno)
    info["baseline"] = train_stage(
        base, list(bfno.parameters()), tensors, train, val, invariant, epochs=b_epochs, lr=b["lr"],
        batch_size=b["batch_size"], w2=b["w2"], K=b["K"], roll_batch=b["roll_batch"], ramp_inv=True,
        patience=b["patience"], seed=seed + 1000, log=log, tag=f"{pde} s{seed} sweep-only baseline")
    bb = cfg["bl_baseline"]
    torch.manual_seed(seed + 2000)
    blfno = m.MultiChannelFNO1d(cfg["modes"], bb["width"], C + P, C, residual=cfg["residual"]).to(device)
    base_bl = m.ConditionedFNO(blfno)
    info["baseline_bl"] = train_stage(
        base_bl, list(blfno.parameters()), tensors, train, val, invariant, epochs=bb["epochs"], lr=bb["lr"],
        batch_size=bb["batch_size"], patience=bb["patience"], seed=seed + 2000, log=log,
        tag=f"{pde} s{seed} sweep-only BL-style baseline")
    info["params"] = {"fusion": n_params(fusion), "psyncnet_total": target, "baseline": n_params(bfno),
                      "baseline_width": width, "baseline_epochs": b_epochs, "baseline_bl": n_params(blfno)}
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(fusion.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_sweeponly_fusion.pth"))
        torch.save(bfno.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_sweeponly_baseline.pth"))
        torch.save(blfno.state_dict(), os.path.join(ckpt_dir, f"seed{seed}_sweeponly_baseline_bl.pth"))
    models = {"fusion": net, "baseline": base, "baseline_bl": base_bl,
              **{f"expert_{p}": m.ExpertStep(e, p) for p, e in enumerate(experts)}}
    return models, info



MODEL_KEYS = ("fusion", "baseline", "expert_0", "expert_1")
SWEEP_ONLY_KEYS = ("fusion", "baseline", "baseline_bl", "expert_0", "expert_1")


def _strip(info):
    return {k: ({kk: vv for kk, vv in v.items() if kk != "history"} if isinstance(v, dict) else v)
            for k, v in info.items()}


def _region_breakdown(pde, theta, per_case):
    err = {k: np.asarray(per_case[k]["rel_l2_vs_time"], float)[:, -1] for k in per_case}
    if pde == "allen_cahn":
        regions = {"lam<2.4": theta[:, 1] < 2.4, "lam>=2.4": theta[:, 1] >= 2.4}
    else:
        ga2 = theta[:, 0] * theta[:, 1] ** 2
        regions = {"ga2<1": ga2 < 1, "1<=ga2<2.5": (ga2 >= 1) & (ga2 < 2.5), "ga2>=2.5": ga2 >= 2.5}
    return {r: {"n_cases": int(mask.sum()), **{k: float(np.nanmedian(e[mask])) if mask.any() else None
                                                for k, e in err.items()}} for r, mask in regions.items()}


def run_experiment(pde, seeds=(0, 1, 2), device=None, regime="joint"):
    if regime not in ("joint", "sweep_only"):
        raise ValueError(f"unknown regime {regime!r}")
    suffix = "" if regime == "joint" else "_sweep_only"
    keys = MODEL_KEYS if regime == "joint" else SWEEP_ONLY_KEYS
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, f"psyncnet_{pde}{suffix}_train.log")
    logf = open(log_path, "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_all = time.perf_counter()
    data = prepare_data(pde)
    log(f"[{pde}] data: U {data['U'].shape}, grid train/val/test = {len(data['grid_train'])}/"
        f"{len(data['grid_val'])}/{len(data['grid_test'])}, corner = {len(data['corner'])}, sweeps = "
        + ", ".join(f"{n}: {len(data[f'sweep{j}_train'])}/{len(data[f'sweep{j}_val'])}/{len(data[f'sweep{j}_test'])}"
                    for j, n in enumerate(data["param_names"])))
    log(f"[{pde}] config: {json.dumps(CFG)}")
    test = data["grid_test"]
    out = {"pde": pde, "regime": regime, "param_names": data["param_names"], "ranges": data["ranges"], "config": CFG,
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "t": data["t"].tolist(), "test_cases": test.tolist(),
           "data": {"n_x": int(data["U"].shape[3]), "n_t": int(data["U"].shape[1]), "channels": int(data["U"].shape[2]),
                    "dt": float(data["t"][1] - data["t"][0]),
                    **{k: int(len(data[k])) for k in ("grid_train", "grid_val", "grid_test", "corner")},
                    **{f"sweep_{n}_train/val/test": [int(len(data[f'sweep{j}_{s}'])) for s in ("train", "val", "test")]
                       for j, n in enumerate(data["param_names"])},
                    "generation_time_s": data["generation_time_s"]},
           "invariant": invariant_for(pde, data["dx"]).name,
           "persistence_one_step_test": ev.persistence_one_step(data, test), "per_seed": []}
    if pde == "nls":
        out["restriction"] = {"rule": "g*a^2 <= 4", "n_grid_cases_removed": int(len(data["corner"])),
                              "removed_by_split": {s: int((~nls_box_mask(data["theta"][ident.load_or_make_dataset(pde)[f"split_grid_{s}"]])).sum())
                                                   for s in ("train", "val", "test")}}
    rolls_seed0 = None
    for seed in seeds:
        if regime == "joint":
            models, info = run_seed(data, seed, device, log=log, ckpt_dir=os.path.join(CKPT_DIR, pde))
        else:
            models, info = run_seed_sweep_only(data, seed, device, load_experts(data, seed, device), log=log,
                                               ckpt_dir=os.path.join(CKPT_DIR, pde))
        rec = {"seed": seed, "train": _strip(info), "test": {}, "per_case": {}}
        rolls = {}
        for k in keys:
            res, per_case, roll = ev.evaluate_model(models[k], data, test, device)
            rec["test"][k], rec["per_case"][k], rolls[k] = res, per_case, roll
        rec["regions"] = _region_breakdown(pde, data["theta"][test], rec["per_case"])
        if len(data["corner"]):
            rec["corner"] = {"cases": data["corner"].tolist(), "test": {}, "per_case": {}}
            for k in keys:
                res, per_case, _ = ev.evaluate_model(models[k], data, data["corner"], device)
                rec["corner"]["test"][k], rec["corner"]["per_case"][k] = res, per_case
        e_f = {k: np.asarray(rec["per_case"][k]["rel_l2_vs_time"], float)[:, -1] for k in keys}
        rec["fusion_wins_frac"] = {k: float(np.mean(e_f["fusion"] < e_f[k])) for k in keys if k != "fusion"}
        log(f"[{pde}] seed {seed} TEST: " + "; ".join(
            f"{k}: 1-step mse {rec['test'][k]['one_step']['mse']:.3e} r2 {rec['test'][k]['one_step']['r2']:.5f}, "
            f"rollout final rel L2 median {rec['test'][k]['rollout']['rel_l2_final']['median']:.3e} "
            f"p90 {rec['test'][k]['rollout']['rel_l2_final']['p90']:.3e} diverged {rec['test'][k]['rollout']['n_diverged']}"
            for k in keys))
        out["per_seed"].append(rec)
        if rolls_seed0 is None:
            rolls_seed0 = rolls
            np.savez_compressed(os.path.join(DATA_DIR, f"psyncnet_{pde}{suffix}_rollouts_seed{seed}.npz"),
                                **{k: v for k, v in rolls.items()})
    out["total_time_s"] = time.perf_counter() - t_all
    out["gpu_train_time_s"] = float(sum(v["train_time_s"] for r in out["per_seed"] for v in r["train"].values()
                                        if isinstance(v, dict) and "train_time_s" in v))
    out["summary"] = summarize(out)
    path = os.path.join(RESULTS_DIR, f"psyncnet_{pde}{suffix}_metrics.json")
    ev.save_json(out, path)
    log(f"[{pde}] summary: {json.dumps(out['summary'], indent=1)}")
    log(f"[{pde}] total time {out['total_time_s']:.0f}s, GPU training time {out['gpu_train_time_s']:.0f}s; wrote {path}")
    logf.close()
    return out


def summarize(out):
    pde = out["pde"]
    keys = {"one_step_mse": ("one_step", "mse"), "one_step_r2": ("one_step", "r2"),
            "rollout_rel_l2_final_median": ("rollout", "rel_l2_final", "median"),
            "rollout_rel_l2_final_p90": ("rollout", "rel_l2_final", "p90"),
            "rollout_rel_l2_final_max": ("rollout", "rel_l2_final", "max"),
            "rollout_r2_pooled": ("rollout", "r2_pooled"), "rollout_mse_pooled": ("rollout", "mse_pooled"),
            "rollout_n_diverged": ("rollout", "n_diverged")}
    if pde == "allen_cahn":
        keys.update(interface_err_final_median=("allen_cahn", "interface_error_final", "median"),
                    interface_err_final_max=("allen_cahn", "interface_error_final", "max"),
                    interface_count_mismatch_final=("allen_cahn", "interface_count_mismatch_frac_final"),
                    interface_count_mismatch_all=("allen_cahn", "interface_count_mismatch_frac_all_times"),
                    energy_rel_err_final_median=("allen_cahn", "energy_rel_error_final", "median"),
                    energy_rel_err_final_max=("allen_cahn", "energy_rel_error_final", "max"),
                    energy_increase_step_frac=("allen_cahn", "energy_increase_step_frac"))
    else:
        keys.update(norm_dev_max_median=("nls", "norm_rel_dev_max_over_time", "median"),
                    norm_dev_max_max=("nls", "norm_rel_dev_max_over_time", "max"),
                    phase_err_final_median=("nls", "phase_error_final_rad", "median"),
                    phase_err_final_max=("nls", "phase_error_final_rad", "max"))

    def get(d, path):
        for p in path:
            d = d[p]
        return d

    def agg(block):
        res = {}
        for mk in out["per_seed"][0]["test"]:
            res[mk] = {}
            for name, path in keys.items():
                v = np.array([get(r_[block]["test"][mk] if block != "test" else r_["test"][mk], path)
                              for r_ in out["per_seed"]], float)
                res[mk][name] = {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
        return res

    s = {"test": agg("test")}
    s["fusion_wins_frac_median"] = {k: float(np.median([r["fusion_wins_frac"][k] for r in out["per_seed"]]))
                                    for k in out["per_seed"][0]["fusion_wins_frac"]}
    if "corner" in out["per_seed"][0]:
        s["corner"] = agg("corner")
    return s


def make_figures():
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(FIG_DIR, exist_ok=True)
    res, datas, picks = {}, {}, {}
    for pde in ("allen_cahn", "nls"):
        path = os.path.join(RESULTS_DIR, f"psyncnet_{pde}_metrics.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf8") as f:
            r = json.load(f)
        seed0 = r["per_seed"][0]
        res[pde] = {"t": r["t"], "param_names": r["param_names"], "per_case": seed0["per_case"],
                    "test_cases": r["test_cases"], "corner": seed0.get("corner")}
        datas[pde] = prepare_data(pde)
        z = np.load(os.path.join(DATA_DIR, f"psyncnet_{pde}_rollouts_seed{seed0['seed']}.npz"))
        picks[pde] = ev.plot_cases(pde, datas[pde], res[pde], {k: z[k] for k in z.files},
                                   os.path.join(FIG_DIR, f"psn_{pde}_cases.pdf"))
    ev.plot_error_vs_time(res, os.path.join(FIG_DIR, "psn_rollout_error_vs_time.pdf"))
    ev.plot_error_maps(res, datas, os.path.join(FIG_DIR, "psn_error_maps.pdf"))
    regimes = {}
    for pde in res:
        path = os.path.join(RESULTS_DIR, f"psyncnet_{pde}_sweep_only_metrics.json")
        if os.path.exists(path):
            with open(path, encoding="utf8") as f:
                so = json.load(f)
            regimes[pde] = {"joint": res[pde], "sweep_only": {"t": so["t"], "per_case": so["per_seed"][0]["per_case"]}}
    if regimes:
        ev.plot_regimes(regimes, os.path.join(FIG_DIR, "psn_regimes_error_vs_time.pdf"))
    print(json.dumps(picks, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description="Train PSyncNet models.")
    p.add_argument("pde", choices=["allen_cahn", "nls", "plot"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sweep-only", action="store_true",
                   help="regime sweep_only: fusão e baselines só nas varreduras (experts reaproveitados)")
    a = p.parse_args(argv)
    if a.pde == "plot":
        make_figures()
    else:
        run_experiment(a.pde, seeds=tuple(a.seeds), regime="sweep_only" if a.sweep_only else "joint")


if __name__ == "__main__":
    main()
