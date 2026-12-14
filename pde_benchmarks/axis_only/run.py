import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from pde_benchmarks.axis_only import data as D
from pde_benchmarks.axis_only import physics as PH
from pde_benchmarks.axis_only import protocol as PR
from pde_benchmarks.psyncnet import models as m
from pde_benchmarks.psyncnet import train as tr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

OUT_DIR = os.path.join(tr.RESULTS_DIR, "axis_only")

_FUSION = dict(epochs=30, lr=1e-3, batch_size=16, roll_batch=16, w2=0.15, patience=5)
_BASE = dict(lr=1e-3, batch_size=16, roll_batch=16, w2=0.15, patience=5)
CFG = {
    "bl": dict(residual=False, padding="zeros", K=6,
               expert=dict(epochs=50, lr=3e-4, batch_size=32, grad_clip=1.0, patience=10),
               fusion=_FUSION, baseline=_BASE,
               physics=dict(batch=16, pool=64, bank=512, val_bank=32, weight=1.0)),
    "allen_cahn": dict(residual=True, padding="circular", K=3, expert=tr.CFG["expert"], fusion=_FUSION,
                       baseline=_BASE, physics=dict(batch=16, pool=64, bank=2048, val_bank=32, weight=1.0)),
    "nls": dict(residual=True, padding="circular", K=3, expert=tr.CFG["expert"], fusion=_FUSION,
                baseline=_BASE, physics=dict(batch=16, pool=64, bank=2048, val_bank=32, weight=1.0)),
}
MODES, WIDTH = 10, 64
BANK_SEED_TRAIN, BANK_SEED_VAL = 10_000, 20_000
SMOKE = dict(epochs=1, max_steps=8, bank=8, val_bank=4, n_test=3)


def invariant_on_axis_data(pde, axis):
    if pde == "bl":
        from pde_benchmarks.psyncnet.bl_matched import BLMassBalance
        return BLMassBalance(axis["x"])
    return tr.invariant_for(pde, axis["dx"])



def train_stage(model, trainable, tensors, train_cases, val_cases, invariant, *, physics=None, epochs, lr,
                batch_size, w2=0.0, K=1, roll_batch=16, ramp=False, grad_clip=None, patience=5, seed=0,
                max_steps=None, log=print, tag=""):
    U, TH, PHYS = tensors
    dev = U.device
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(trainable, lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=patience, factor=0.5)
    pairs = m.one_step_pairs(train_cases, U.shape[1])
    starts = m.rollout_starts(train_cases, U.shape[1], K)
    inv = invariant if ramp else None
    best, best_state, best_epoch, hist, n_steps = float("inf"), None, -1, [], 0
    t0 = time.perf_counter()
    keys = ("total", "mse", "inv", "roll_mse", "roll_inv", "phys")
    for epoch in range(epochs):
        w = m.w_mb_schedule(epoch, epochs) if ramp else 0.0
        model.train()
        order = rng.permutation(len(pairs))
        tot, n_b, skipped, phys_skipped = dict.fromkeys(keys, 0.0), 0, 0, 0
        for b, i in enumerate(range(0, len(order), batch_size)):
            if max_steps is not None and b >= max_steps:
                break
            one = tr._idx(pairs[order[i:i + batch_size]], dev)
            roll = tr._idx(starts[rng.integers(0, len(starts), roll_batch)], dev) if w2 != 0.0 else None
            c = m.psyncnet_loss(model, U, TH, PHYS, one, roll, inv, w_inv=w, w2=w2, K=K)
            c["phys"] = physics.loss(model) if physics is not None else torch.zeros_like(c["mse"])
            if not torch.isfinite(c["phys"]):
                phys_skipped += 1
                c["phys"] = torch.zeros_like(c["mse"])
            total = c["total"] + (w * physics.weight * c["phys"] if physics is not None else 0.0)
            if not torch.isfinite(total):
                skipped += 1
                continue
            opt.zero_grad()
            total.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            opt.step()
            n_steps += 1
            c["total"] = total
            for k in keys:
                tot[k] += float(c[k].detach())
            n_b += 1
        if n_b == 0:
            raise RuntimeError(f"{tag}: every batch of epoch {epoch} had a non-finite loss")
        val = tr.validation_loss(model, tensors, val_cases, inv, w_inv=1.0 if ramp else 0.0, w2=w2, K=K)
        val["phys"] = physics.validate(model) if physics is not None else 0.0
        if physics is not None:
            val["sel"] += physics.weight * val["phys"]
        sched.step(val["sel"])
        rec = {"epoch": epoch, "w": w, "lr": opt.param_groups[0]["lr"], "skipped": skipped, "phys_skipped": phys_skipped,
               **{f"train_{k}": v / n_b for k, v in tot.items()}, **{f"val_{k}": v for k, v in val.items()}}
        hist.append(rec)
        mark = ""
        if val["sel"] < best:
            best, best_state, best_epoch, mark = val["sel"], copy.deepcopy(model.state_dict()), epoch, " *"
        log(f"[{tag}] epoch {epoch + 1}/{epochs} w={w:.3f} train={rec['train_total']:.4e} (mse {rec['train_mse']:.3e} "
            f"inv {rec['train_inv']:.3e} rmse {rec['train_roll_mse']:.3e} rinv {rec['train_roll_inv']:.3e} "
            f"phys {rec['train_phys']:.3e}) val_sel={val['sel']:.4e} (mse {val['mse']:.3e} rmse {val['roll_mse']:.3e} "
            f"phys {val['phys']:.3e}) lr={rec['lr']:.1e} skipped={skipped} phys_skipped={phys_skipped}"
            f"{' resets=%d' % physics.n_resets if physics is not None else ''} t={time.perf_counter() - t0:.0f}s{mark}")
    model.load_state_dict(best_state)
    return {"history": hist, "best_epoch": best_epoch, "best_val_sel": best, "train_time_s": time.perf_counter() - t0,
            "optimizer_steps": n_steps, "n_train_cases": int(len(train_cases)), "n_val_cases": int(len(val_cases)),
            "physics_resets": physics.n_resets if physics is not None else 0,
            "skipped_total": int(sum(r["skipped"] for r in hist)),
            "phys_skipped_total": int(sum(r["phys_skipped"] for r in hist)),
            "curve": [{k: r[k] for k in ("epoch", "w", "lr", "train_mse", "train_phys", "val_sel", "val_mse",
                                         "val_roll_mse", "val_phys", "phys_skipped")} for r in hist]}


def _n_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def build_expert(pde, C, device):
    c = CFG[pde]
    return m.MultiChannelFNO1d(MODES, WIDTH, C + 1, C, residual=c["residual"]).to(device)


def build_fusion(pde, C, P, device):
    c = CFG[pde]
    return m.MultiChannelAttentionFusion(C, P, embed_dim=64, num_heads=4, padding_mode=c["padding"]).to(device)


def build_baseline(pde, C, P, width, device):
    return m.ConditionedFNO(m.MultiChannelFNO1d(MODES, width, C + P, C, residual=CFG[pde]["residual"]).to(device))


def make_physics(pde, axis, banks, seed, device, law="volume", K=None):
    p = CFG[pde]["physics"]
    K = K or CFG[pde]["K"]
    kw = dict(law=law) if pde == "bl" else {}
    return PH.FreePhysics(pde, banks["train"], axis["x"], axis["n_t"], K=K, batch=p["batch"],
                          pool=p["pool"], seed=seed + 5000, device=device, **kw), \
        PH.FreePhysics(pde, banks["val"], axis["x"], axis["n_t"], K=K, batch=p["batch"],
                       pool=p["pool"], seed=0, device=device, **kw)


class _PhysicsWithValBank:

    def __init__(self, train_phys, val_phys, weight):
        self.train_phys, self.val_phys, self.weight = train_phys, val_phys, weight

    def loss(self, model):
        return self.train_phys.loss(model)

    def validate(self, model):
        return self.val_phys.validate(model)

    @property
    def n_resets(self):
        return self.train_phys.n_resets


def train_experts(pde, axis, seed, device, out_dir, info, log=print, smoke=False):
    cfg = CFG[pde]
    C = axis["U"].shape[2]
    plan = D.stage_plan(axis)
    tensors = tr._to_device(axis, device)
    invariant = invariant_on_axis_data(pde, axis)
    ep = (lambda e: SMOKE["epochs"]) if smoke else (lambda e: e)
    max_steps = SMOKE["max_steps"] if smoke else None
    ckpt = os.path.join(out_dir, pde)
    os.makedirs(ckpt, exist_ok=True)
    experts, expert_steps = [], 0
    for p, name in enumerate(axis["param_names"]):
        stage = f"expert_{name}"
        tr_c, va_c = plan[stage]
        PR.check_stage(axis, stage, tr_c, va_c)
        path = os.path.join(ckpt, f"seed{seed}_{stage}.pth")
        meta_path = path.replace(".pth", ".json")
        fno = build_expert(pde, C, device)
        if os.path.exists(path) and os.path.exists(meta_path):
            with open(meta_path, encoding="utf8") as f:
                meta = json.load(f)
            PR._require(meta["split_hash"] == axis["split_hash"] and meta["smoke"] == smoke,
                        f"R2: reused expert {path} was trained on another split")
            fno.load_state_dict(torch.load(path, map_location=device))
            log(f"[{pde} s{seed}] {stage}: reused {path} ({meta['optimizer_steps']} steps)")
        else:
            torch.manual_seed(seed * 100 + p)
            e = cfg["expert"]
            meta = train_stage(m.ExpertStep(fno, p), list(fno.parameters()), tensors, tr_c, va_c, invariant,
                               epochs=ep(e["epochs"]), lr=e["lr"], batch_size=e["batch_size"], grad_clip=e["grad_clip"],
                               patience=e["patience"], seed=seed * 100 + p, max_steps=max_steps, log=log,
                               tag=f"{pde} s{seed} {stage}")
            meta = {k: v for k, v in meta.items() if k != "history"} | {"split_hash": axis["split_hash"], "smoke": smoke}
            torch.save(fno.state_dict(), path)
            with open(meta_path, "w", encoding="utf8") as f:
                json.dump(meta, f, indent=1)
        info[stage] = meta
        expert_steps += meta["optimizer_steps"]
        experts.append(fno)
    return experts, expert_steps


def run_seed(pde, axis, banks, seed, loss_mode, device, out_dir, log=print, smoke=False):
    cfg = CFG[pde]
    C, P = axis["U"].shape[2], len(axis["param_names"])
    plan = D.stage_plan(axis)
    tensors = tr._to_device(axis, device)
    invariant = invariant_on_axis_data(pde, axis)
    ep = (lambda e: SMOKE["epochs"]) if smoke else (lambda e: e)
    max_steps = SMOKE["max_steps"] if smoke else None
    ckpt = os.path.join(out_dir, pde)
    info = {"seed": seed, "loss": loss_mode, "split_hash": axis["split_hash"]}
    experts, expert_steps = train_experts(pde, axis, seed, device, out_dir, info, log=log, smoke=smoke)
    phys = None
    if loss_mode == "physics":
        tp, vp = make_physics(pde, axis, banks, seed, device)
        phys = _PhysicsWithValBank(tp, vp, cfg["physics"]["weight"])
    f = cfg["fusion"]
    tr_c, va_c = plan["fusion"]
    PR.check_stage(axis, "fusion", tr_c, va_c)
    torch.manual_seed(seed)
    fusion = build_fusion(pde, C, P, device)
    net = m.PSyncNet(experts, fusion, residual=cfg["residual"]).freeze_experts()
    info["fusion"] = train_stage(net, list(fusion.parameters()), tensors, tr_c, va_c, invariant, physics=phys,
                                 epochs=ep(f["epochs"]), lr=f["lr"], batch_size=f["batch_size"], w2=f["w2"], K=cfg["K"],
                                 roll_batch=f["roll_batch"], ramp=True, patience=f["patience"], seed=seed,
                                 max_steps=max_steps, log=log, tag=f"{pde} s{seed} {loss_mode} fusion")
    b = cfg["baseline"]
    tr_c, va_c = plan["baseline"]
    PR.check_stage(axis, "baseline", tr_c, va_c)
    target = _n_params(net)
    width = m.matched_width(target, C + P, C, MODES)
    steps_psn = expert_steps + info["fusion"]["optimizer_steps"]
    per_epoch = int(np.ceil(len(tr_c) * (axis["n_t"] - 1) / b["batch_size"]))
    if smoke:
        per_epoch = min(per_epoch, max_steps)
    b_epochs = max(1, int(round(steps_psn / per_epoch)))
    if loss_mode == "physics":
        tp, vp = make_physics(pde, axis, banks, seed + 1000, device)
        phys = _PhysicsWithValBank(tp, vp, cfg["physics"]["weight"])
    torch.manual_seed(seed + 1000)
    base = build_baseline(pde, C, P, width, device)
    info["baseline"] = train_stage(base, list(base.parameters()), tensors, tr_c, va_c, invariant, physics=phys,
                                   epochs=SMOKE["epochs"] if smoke else b_epochs, lr=b["lr"], batch_size=b["batch_size"],
                                   w2=b["w2"], K=cfg["K"], roll_batch=b["roll_batch"], ramp=True, patience=b["patience"],
                                   seed=seed + 1000, max_steps=max_steps, log=log,
                                   tag=f"{pde} s{seed} {loss_mode} baseline")
    info["params"] = {"expert_each": _n_params(experts[0]), "fusion": _n_params(fusion), "psyncnet_total": target,
                      "baseline": _n_params(base), "baseline_width": width, "baseline_epochs": b_epochs,
                      "psyncnet_steps": steps_psn}
    torch.save(fusion.state_dict(), os.path.join(ckpt, f"seed{seed}_{loss_mode}_fusion.pth"))
    torch.save(base.fno.state_dict(), os.path.join(ckpt, f"seed{seed}_{loss_mode}_baseline.pth"))
    models = {"fusion": net, "baseline": base, **{f"expert_{n}": m.ExpertStep(e, p)
                                                   for p, (n, e) in enumerate(zip(axis["param_names"], experts))}}
    return models, info



def _bl_step(model):
    return lambda x4: model(x4[:, :1], x4[:, 1:, 0])[0][:, 0]


def evaluate_bl_models(models, test, cases, device):
    from pde_benchmarks.psyncnet import bl_matched as blm
    out = {}
    for label, model in models.items():
        model.eval()
        step = _bl_step(model)
        per_case = blm.one_step_per_case(step, test, cases, device)
        _, roll = blm.rollout_per_case(blm.StepModel(step, [model]), None, lambda s, e: None, test, cases)
        per_case.update(roll)
        rel = blm.rollout_rel_l2(step, test, cases, device)
        per_case["rollout_rel_l2_final"] = rel[:, -1].tolist()
        per_case["rollout_rel_l2_mean"] = rel[:, 1:].mean(axis=1).tolist()
        out[label] = per_case
    return out


def evaluate_field_models(pde, models, test, cases, device):
    from pde_benchmarks.psyncnet import evaluate as ev
    d = dict(pde=pde, U=test["U"], theta=test["theta"], theta_norm=test["theta_norm"], x=test["x"])
    out = {}
    for label, model in models.items():
        res, per_case, _ = ev.evaluate_model(model, d, cases, device)
        per_case["rollout_rel_l2_final"] = np.asarray(per_case["rel_l2_vs_time"], float)[:, -1].tolist()
        out[label] = {"aggregate": res, **per_case}
    return out


CASE_KEYS = {
    "bl": ("mse", "front_error", "mass_balance_abs", "rollout_mass_balance", "rollout_front_error",
           "breakthrough_rel_error", "rollout_rel_l2_final"),
    "allen_cahn": ("rollout_rel_l2_final", "interface_error_final", "energy_rel_error_final"),
    "nls": ("rollout_rel_l2_final", "norm_rel_dev_max", "phase_error_final"),
}


def _summ(v):
    v = np.asarray(v, float)
    f = v[~np.isnan(v)]
    if f.size == 0:
        return {"median": float("nan"), "p90": float("nan"), "max": float("nan"), "mean": float("nan"), "n_nan": int(v.size)}
    with np.errstate(invalid="ignore"):
        q = np.quantile(f, [0.5, 0.9])
    q = [float("inf") if np.isnan(x) else float(x) for x in q]
    return {"median": q[0], "p90": q[1], "max": float(np.max(f)), "mean": float(np.mean(f)), "n_nan": int(v.size - f.size)}


def summarize(pde, per_model, subsets):
    from pde_benchmarks.psyncnet import bl_matched as blm
    keys = CASE_KEYS[pde]
    out = {}
    for sub, idx in subsets.items():
        if len(idx) == 0:
            continue
        out[sub] = {}
        for label, pc in per_model.items():
            rec = {k: _summ(np.asarray(pc[k], float)[idx]) for k in keys}
            if pde == "bl":
                rec["breakthrough_detected"] = int(np.asarray(pc["breakthrough_detected"])[idx].sum())
            out[sub][label] = rec
        if "fusion" in per_model and "baseline" in per_model:
            out[sub]["fusion_vs_baseline"] = {k: blm.win_fraction(np.asarray(per_model["fusion"][k], float)[idx],
                                                                  np.asarray(per_model["baseline"][k], float)[idx])
                                              for k in keys}
    return out


def evaluate(pde, models, test, device, n_test=None):
    cases = np.arange(len(test["theta"]) if n_test is None else min(n_test, len(test["theta"])))
    subsets = {k: v[v < len(cases)] for k, v in test["subsets"].items()}
    per_model = evaluate_bl_models(models, test, cases, device) if pde == "bl" else \
        evaluate_field_models(pde, models, test, cases, device)
    res = {"n_test_cases": int(len(cases)), "summary": summarize(pde, per_model, subsets), "per_case": per_model}
    if pde == "nls" and test.get("corner") is not None and n_test is None:
        cr = test["corner"] | {"x": test["x"]}
        pc = evaluate_field_models(pde, models, cr, np.arange(len(cr["theta"])), device)
        res["corner"] = summarize(pde, pc, {"corner": np.arange(len(cr["theta"]))})["corner"]
    return res


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o



def prepare(pde, out_dir, seed=0, smoke=False):
    axis, test = D.load_axis(pde), D.load_test(pde)
    p = CFG[pde]["physics"]
    n_tr, n_va = (SMOKE["bank"], SMOKE["val_bank"]) if smoke else (p["bank"], p["val_bank"])
    cache = os.path.join(out_dir, "free_banks")
    banks = {"train": D.load_or_build_bank(pde, n_tr, BANK_SEED_TRAIN + seed, axis["x"], cache),
             "val": D.load_or_build_bank(pde, n_va, BANK_SEED_VAL, axis["x"], cache)}
    report = PR.verify_protocol(axis, test, D.stage_plan(axis), banks)
    return axis, test, banks, report


def run(pde, loss_mode, seeds, out_dir=OUT_DIR, smoke=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{pde}_{loss_mode}{'_smoke' if smoke else ''}"
    logf = open(os.path.join(out_dir, f"{tag}_train.log"), "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_all = time.perf_counter()
    out = {"pde": pde, "loss": loss_mode, "smoke": smoke, "config": CFG[pde],
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "per_seed": []}
    for seed in seeds:
        axis, test, banks, report = prepare(pde, out_dir, seed, smoke)
        log(f"[{pde} s{seed}] protocol verified: {json.dumps(report)}")
        out["protocol"] = report
        models, info = run_seed(pde, axis, banks, seed, loss_mode, device, out_dir, log=log, smoke=smoke)
        t0 = time.perf_counter()
        ev = evaluate(pde, models, test, device, SMOKE["n_test"] if smoke else None)
        info = {k: ({kk: vv for kk, vv in v.items() if kk != "history"} if isinstance(v, dict) else v)
                for k, v in info.items()}
        out["per_seed"].append({"seed": seed, "train": info, "test": ev, "eval_time_s": time.perf_counter() - t0})
        log(f"[{pde} s{seed}] test summary: {json.dumps(_jsonable(ev['summary']['all']))[:2000]}")
    out["total_time_s"] = time.perf_counter() - t_all
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(_jsonable(out), f, indent=1)
    log(f"[{pde}] total {out['total_time_s']:.0f}s; wrote {path}")
    logf.close()
    return out


def benchmark(pde, out_dir, n_steps=40, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axis, _, banks, _ = prepare(pde, out_dir, 0, smoke=False)
    cfg = CFG[pde]
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    inv = invariant_on_axis_data(pde, axis)
    plan = D.stage_plan(axis)
    experts = [build_expert(pde, C, device) for _ in range(P)]
    net = m.PSyncNet(experts, build_fusion(pde, C, P, device), residual=cfg["residual"]).freeze_experts()
    width = m.matched_width(_n_params(net), C + P, C, MODES)
    base = build_baseline(pde, C, P, width, device)
    res = {}

    def timed(name, model, params, stage, **kw):
        tensors_ = tensors
        train_cases = plan[stage][0]
        rng = np.random.default_rng(0)
        opt = torch.optim.Adam(params, lr=1e-3)
        physics = kw.pop("physics", None)
        pairs = m.one_step_pairs(train_cases, axis["n_t"])
        starts = m.rollout_starts(train_cases, axis["n_t"], kw.get("K", 1))
        model.train()
        t0 = None
        for i in range(n_steps + 5):
            if i == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            one = tr._idx(pairs[rng.integers(0, len(pairs), kw["batch_size"])], device)
            roll = tr._idx(starts[rng.integers(0, len(starts), 16)], device) if kw.get("w2", 0.0) else None
            c = m.psyncnet_loss(model, *tensors_, one, roll, inv if kw.get("w2", 0.0) else None, w_inv=1.0,
                                w2=kw.get("w2", 0.0), K=kw.get("K", 1))
            total = c["total"] + (physics.loss(model) if physics is not None else 0.0)
            opt.zero_grad()
            total.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        res[name] = (time.perf_counter() - t0) / n_steps
        print(f"[{pde} benchmark] {name}: {res[name] * 1e3:.1f} ms/step", flush=True)

    e_fno = build_expert(pde, C, device)
    timed("expert", m.ExpertStep(e_fno, 0), list(e_fno.parameters()), "expert_" + axis["param_names"][0],
          batch_size=cfg["expert"]["batch_size"])
    for mode in ("data", "physics"):
        for name, model, params in (("fusion", net, list(net.fusion.parameters())), ("baseline", base, list(base.parameters()))):
            phys = make_physics(pde, axis, banks, 0, device)[0] if mode == "physics" else None
            timed(f"{name}_{mode}", model, params, name, physics=phys, batch_size=16, w2=0.15, K=cfg["K"])
    t0 = time.perf_counter()
    tr.validation_loss(net, tensors, axis["val"], inv, w_inv=1.0, w2=0.15, K=cfg["K"])
    res["validation_data_fusion_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    make_physics(pde, axis, banks, 0, device)[1].validate(net)
    res["validation_physics_fusion_s"] = time.perf_counter() - t0
    print(json.dumps(res), flush=True)
    return res



def load_experts(pde, axis, seed, device, out_dir=OUT_DIR):
    ckpt, C, experts = os.path.join(out_dir, pde), axis["U"].shape[2], []
    for name in axis["param_names"]:
        path = os.path.join(ckpt, f"seed{seed}_expert_{name}.pth")
        with open(path.replace(".pth", ".json"), encoding="utf8") as f:
            meta = json.load(f)
        PR._require(meta["split_hash"] == axis["split_hash"] and not meta["smoke"],
                    f"R2: expert {path} was trained on another split")
        fno = build_expert(pde, C, device)
        fno.load_state_dict(torch.load(path, map_location=device))
        fno.eval()
        experts.append(fno)
    return experts


def bench_fusion_k(pde, Ks, seed=0, n_steps=30, out_dir=OUT_DIR, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axis = D.load_axis(pde)
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    experts = load_experts(pde, axis, seed, device, out_dir)
    train_cases = D.stage_plan(axis)["fusion"][0]
    pairs = m.one_step_pairs(train_cases, axis["n_t"])
    res = {}
    for K in Ks:
        net = m.PSyncNet(experts, build_fusion(pde, C, P, device), residual=CFG[pde]["residual"]).freeze_experts()
        opt = torch.optim.Adam(net.fusion.parameters(), lr=1e-3)
        starts = m.rollout_starts(train_cases, axis["n_t"], K)
        rng = np.random.default_rng(0)
        net.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for i in range(n_steps + 5):
            if i == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            one = tr._idx(pairs[rng.integers(0, len(pairs), 16)], device)
            roll = tr._idx(starts[rng.integers(0, len(starts), 16)], device)
            c = m.psyncnet_loss(net, *tensors, one, roll, None, w_inv=0.0, w2=0.15, K=K)
            opt.zero_grad()
            c["total"].backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / n_steps * 1e3
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else float("nan")
        per_epoch = int(np.ceil(len(pairs) / 16))
        res[K] = {"ms_per_step": ms, "peak_mem_mib": mem, "steps_per_epoch": per_epoch,
                  "min_per_epoch_train": ms * per_epoch / 6e4}
        print(f"[{pde} fusion-mse] K={K}: {ms:.1f} ms/step, pico {mem:.0f} MiB, "
              f"~{res[K]['min_per_epoch_train']:.1f} min/epoch (without validation)", flush=True)
    return res


def run_fusion_mse(pde, seed, K, out_dir=OUT_DIR, epochs=None, device=None, smoke=False, grad_clip=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = f"_clip{grad_clip:g}" if grad_clip else ""
    tag = f"{pde}_fusion_mse_K{K}{clip}_seed{seed}{'_smoke' if smoke else ''}"
    logf = open(os.path.join(out_dir, f"{tag}_train.log"), "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    axis, test = D.load_axis(pde), D.load_test(pde)
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    experts = load_experts(pde, axis, seed, device, out_dir)
    f = CFG[pde]["fusion"]
    tr_c, va_c = D.stage_plan(axis)["fusion"]
    PR.check_stage(axis, "fusion", tr_c, va_c)
    torch.manual_seed(seed)
    fusion = build_fusion(pde, C, P, device)
    net = m.PSyncNet(experts, fusion, residual=CFG[pde]["residual"]).freeze_experts()
    info = train_stage(net, list(fusion.parameters()), tensors, tr_c, va_c, None,
                       epochs=SMOKE["epochs"] if smoke else (epochs or f["epochs"]),
                       lr=f["lr"],
                       batch_size=f["batch_size"], w2=f["w2"], K=K, roll_batch=f["roll_batch"], ramp=False,
                       patience=f["patience"], seed=seed, max_steps=SMOKE["max_steps"] if smoke else None,
                       grad_clip=grad_clip, log=log, tag=f"{pde} s{seed} fusion-mse K={K}{clip}")
    torch.save(fusion.state_dict(), os.path.join(out_dir, pde, f"seed{seed}_fusion_mse_K{K}{clip}{'_smoke' if smoke else ''}.pth"))
    models = {f"fusion_mse_K{K}": net, "mean_experts": m.MeanExperts(experts).to(device)}
    with torch.no_grad():
        ev = evaluate(pde, models, test, device, SMOKE["n_test"] if smoke else None)
    out = {"pde": pde, "seed": seed, "K": K, "grad_clip": grad_clip, "loss": "MSE + w2*MSE_K (sem INV, sem PHYS)", "config": f,
           "train": {k: v for k, v in info.items() if k != "history"}, "test": ev}
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(_jsonable(out), fh, indent=1)
    log(f"[{tag}] test summary: {json.dumps(_jsonable(ev['summary']['all']))[:1500]}")
    log(f"[{tag}] wrote {path}")
    logf.close()
    return out


def run_fusion_phys(pde, seed, K, law, weight, out_dir=OUT_DIR, K_phys=None, device=None, smoke=False, init=None, epochs=None, suffix="",
                    grad_clip=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ft = f"_ft{epochs}" if init else ""
    kp = f"_kp{K_phys}" if K_phys else ""
    clip = f"_clip{grad_clip:g}" if grad_clip else ""
    tag = f"{pde}_fusion_phys_{law}_w{weight:g}{kp}_K{K}{ft}{clip}{suffix}_seed{seed}{'_smoke' if smoke else ''}"
    logf = open(os.path.join(out_dir, f"{tag}_train.log"), "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    axis, test, banks, report = prepare(pde, out_dir, seed, smoke)
    log(f"[{tag}] protocol verified: {json.dumps(report)}")
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    experts = load_experts(pde, axis, seed, device, out_dir)
    tp, vp = make_physics(pde, axis, banks, seed, device, law=law, K=K_phys)
    phys = _PhysicsWithValBank(tp, vp, weight)
    f = CFG[pde]["fusion"]
    tr_c, va_c = D.stage_plan(axis)["fusion"]
    PR.check_stage(axis, "fusion", tr_c, va_c)
    torch.manual_seed(seed)
    fusion = build_fusion(pde, C, P, device)
    if init:
        fusion.load_state_dict(torch.load(os.path.join(out_dir, pde, init), map_location=device))
        log(f"[{tag}] init from {init}")
    net = m.PSyncNet(experts, fusion, residual=CFG[pde]["residual"]).freeze_experts()
    info = train_stage(net, list(fusion.parameters()), tensors, tr_c, va_c, None, physics=phys,
                       epochs=SMOKE["epochs"] if smoke else (epochs or f["epochs"]),
                       lr=f["lr"] / 4 if init else f["lr"], batch_size=f["batch_size"],
                       w2=f["w2"], K=K, roll_batch=f["roll_batch"], ramp=True, patience=f["patience"], seed=seed,
                       max_steps=SMOKE["max_steps"] if smoke else None, grad_clip=grad_clip, log=log,
                       tag=f"{pde} s{seed} fusion-phys {law} w={weight:g} K={K}{clip}")
    torch.save(fusion.state_dict(), os.path.join(out_dir, pde, tag.replace(f"{pde}_", "", 1) + ".pth"))
    models = {"fusion": net, "mean_experts": m.MeanExperts(experts).to(device)}
    with torch.no_grad():
        ev = evaluate(pde, models, test, device, SMOKE["n_test"] if smoke else None)
    out = {"pde": pde, "seed": seed, "K": K, "law": law, "weight": weight, "K_phys": K_phys or CFG[pde]["K"],
           "init": init, "epochs": epochs, "grad_clip": grad_clip,
           "loss": "MSE + w2*MSE_K nos eixos + w(e)*peso*PHYS em θ livres", "config": f,
           "train": {k: v for k, v in info.items() if k != "history"}, "test": ev}
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(_jsonable(out), fh, indent=1)
    log(f"[{tag}] wrote {path}")
    logf.close()
    return out


def run_baseline_mse(pde, seed, K, out_dir=OUT_DIR, device=None, smoke=False, grad_clip=None, epochs=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = (f"_clip{grad_clip:g}" if grad_clip else "") + (f"_e{epochs}" if epochs else "")
    tag = f"{pde}_baseline_mse_K{K}{clip}_seed{seed}{'_smoke' if smoke else ''}"
    logf = open(os.path.join(out_dir, f"{tag}_train.log"), "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    axis, test = D.load_axis(pde), D.load_test(pde)
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    ckpt = os.path.join(out_dir, pde)
    experts = load_experts(pde, axis, seed, device, out_dir)
    fusion = build_fusion(pde, C, P, device)
    sm = "_smoke" if smoke else ""
    fusion.load_state_dict(torch.load(os.path.join(ckpt, f"seed{seed}_fusion_mse_K{K}{sm}.pth"), map_location=device))
    net = m.PSyncNet(experts, fusion, residual=CFG[pde]["residual"]).freeze_experts()
    with open(os.path.join(out_dir, f"{pde}_fusion_mse_K{K}_seed{seed}{sm}_metrics.json"), encoding="utf8") as fh:
        fusion_steps = json.load(fh)["train"]["optimizer_steps"]
    expert_steps = 0
    for name in axis["param_names"]:
        with open(os.path.join(ckpt, f"seed{seed}_expert_{name}.json"), encoding="utf8") as fh:
            expert_steps += json.load(fh)["optimizer_steps"]
    b = CFG[pde]["baseline"]
    tr_c, va_c = D.stage_plan(axis)["baseline"]
    PR.check_stage(axis, "baseline", tr_c, va_c)
    target = _n_params(net)
    width = m.matched_width(target, C + P, C, MODES)
    steps_psn = expert_steps + fusion_steps
    per_epoch = int(np.ceil(len(tr_c) * (axis["n_t"] - 1) / b["batch_size"]))
    b_epochs = epochs or max(1, int(round(steps_psn / per_epoch)))
    torch.manual_seed(seed + 1000)
    base = build_baseline(pde, C, P, width, device)
    log(f"[{tag}] params: psyncnet {target}, baseline {_n_params(base)} (width {width}); "
        f"steps psyncnet {steps_psn} (experts {expert_steps} + fusion {fusion_steps}) -> {b_epochs} epochs x {per_epoch}")
    info = train_stage(base, list(base.parameters()), tensors, tr_c, va_c, None,
                       epochs=SMOKE["epochs"] if smoke else b_epochs, lr=b["lr"], batch_size=b["batch_size"],
                       w2=b["w2"], K=K, roll_batch=b["roll_batch"], ramp=False, patience=b["patience"],
                       grad_clip=grad_clip, seed=seed + 1000, max_steps=SMOKE["max_steps"] if smoke else None,
                       log=log, tag=f"{pde} s{seed} baseline-mse K={K}{clip}")
    torch.save(base.fno.state_dict(), os.path.join(ckpt, f"seed{seed}_baseline_mse_K{K}{clip}{'_smoke' if smoke else ''}.pth"))
    models = {f"baseline_mse_K{K}": base, f"fusion_mse_K{K}": net, "mean_experts": m.MeanExperts(experts).to(device),
              **{f"expert_{n}": m.ExpertStep(e, p) for p, (n, e) in enumerate(zip(axis["param_names"], experts))}}
    with torch.no_grad():
        ev = evaluate(pde, models, test, device, SMOKE["n_test"] if smoke else None)
    out = {"pde": pde, "seed": seed, "K": K, "loss": "MSE + w2*MSE_K (sem INV, sem PHYS)", "config": b,
           "params": {"psyncnet_total": target, "baseline": _n_params(base), "baseline_width": width,
                      "psyncnet_steps": steps_psn, "baseline_epochs": b_epochs},
           "train": {k: v for k, v in info.items() if k != "history"}, "test": ev}
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(_jsonable(out), fh, indent=1)
    log(f"[{tag}] wrote {path}")
    logf.close()
    return out


def run_baseline_phys(pde, seed, K, law, weight, init, epochs, out_dir=OUT_DIR, K_phys=None, device=None,
                      smoke=False, grad_clip=None, suffix=""):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kp = f"_kp{K_phys}" if K_phys else ""
    tag = f"{pde}_baseline_phys_{law}_w{weight:g}{kp}_K{K}_ft{epochs}{suffix}_seed{seed}{'_smoke' if smoke else ''}"
    logf = open(os.path.join(out_dir, f"{tag}_train.log"), "w", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    axis, test, banks, report = prepare(pde, out_dir, seed, smoke)
    log(f"[{tag}] protocol verified: {json.dumps(report)}")
    C, P = axis["U"].shape[2], len(axis["param_names"])
    tensors = tr._to_device(axis, device)
    ckpt = os.path.join(out_dir, pde)
    experts = load_experts(pde, axis, seed, device, out_dir)
    target = _n_params(m.PSyncNet(experts, build_fusion(pde, C, P, device), residual=CFG[pde]["residual"]))
    width = m.matched_width(target, C + P, C, MODES)
    tp, vp = make_physics(pde, axis, banks, seed, device, law=law, K=K_phys)
    phys = _PhysicsWithValBank(tp, vp, weight)
    b = CFG[pde]["baseline"]
    tr_c, va_c = D.stage_plan(axis)["baseline"]
    PR.check_stage(axis, "baseline", tr_c, va_c)
    torch.manual_seed(seed + 1000)
    base = build_baseline(pde, C, P, width, device)
    base.fno.load_state_dict(torch.load(os.path.join(ckpt, init), map_location=device))
    log(f"[{tag}] init from {init} (width {width}, {_n_params(base)} params)")
    info = train_stage(base, list(base.parameters()), tensors, tr_c, va_c, None, physics=phys,
                       epochs=SMOKE["epochs"] if smoke else epochs, lr=b["lr"] / 4, batch_size=b["batch_size"],
                       w2=b["w2"], K=K, roll_batch=b["roll_batch"], ramp=True, patience=b["patience"],
                       grad_clip=grad_clip, seed=seed + 1000, max_steps=SMOKE["max_steps"] if smoke else None,
                       log=log, tag=f"{pde} s{seed} baseline-phys {law} w={weight:g} K={K}")
    torch.save(base.fno.state_dict(), os.path.join(ckpt, tag.replace(f"{pde}_", "", 1) + ".pth"))
    with torch.no_grad():
        ev = evaluate(pde, {"baseline_phys": base}, test, device, SMOKE["n_test"] if smoke else None)
    out = {"pde": pde, "seed": seed, "K": K, "law": law, "weight": weight, "K_phys": K_phys or CFG[pde]["K"],
           "init": init, "epochs": epochs, "grad_clip": grad_clip,
           "loss": "MSE + w2*MSE_K nos eixos + w(e)*peso*PHYS em θ livres", "config": b,
           "train": {k: v for k, v in info.items() if k != "history"}, "test": ev}
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(_jsonable(out), fh, indent=1)
    log(f"[{tag}] wrote {path}")
    logf.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate the axis-only surrogates.")
    p.add_argument("command", choices=["run", "verify", "benchmark", "experts", "fusion-mse", "fusion-phys", "baseline-mse",
                                          "baseline-phys", "bench-k"])
    p.add_argument("pde", choices=list(CFG))
    p.add_argument("--loss", choices=["data", "physics"], default="data")
    p.add_argument("--K", type=int, nargs="+", default=None, help="rollout steps in the training loss")
    p.add_argument("--epochs", type=int, default=None, help="number of epochs (default: CFG)")
    p.add_argument("--law", default="godunov", help="physics law for BL (physics.BL_LAWS)")
    p.add_argument("--phys-weight", type=float, nargs="+", default=[1.0], help="weight of the physics term")
    p.add_argument("--init", default=None, help="checkpoint to fine-tune (in out_dir/pde; {seed} = seed)")
    p.add_argument("--suffix", default="", help="suffix of the output file names")
    p.add_argument("--k-phys", type=int, default=None, help="steps per window of the free rollout")
    p.add_argument("--grad-clip", type=float, default=None, help="maximum gradient norm")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--smoke", action="store_true", help="one short epoch per stage, small banks and test set")
    a = p.parse_args(argv)
    if a.command == "verify":
        print(json.dumps(_jsonable(prepare(a.pde, a.out_dir, a.seeds[0], a.smoke)[3]), indent=1))
    elif a.command == "benchmark":
        benchmark(a.pde, a.out_dir)
    elif a.command == "bench-k":
        bench_fusion_k(a.pde, a.K or [CFG[a.pde]["K"]], a.seeds[0], out_dir=a.out_dir)
    elif a.command == "experts":
        axis = prepare(a.pde, a.out_dir, a.seeds[0], a.smoke)[0]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for seed in a.seeds:
            train_experts(a.pde, axis, seed, dev, a.out_dir, {}, smoke=a.smoke)
    elif a.command == "fusion-mse":
        for seed in a.seeds:
            for K in a.K or [CFG[a.pde]["K"]]:
                run_fusion_mse(a.pde, seed, K, a.out_dir, a.epochs, smoke=a.smoke, grad_clip=a.grad_clip)
    elif a.command == "fusion-phys":
        for seed in a.seeds:
            for K in a.K or [CFG[a.pde]["K"]]:
                for w in a.phys_weight:
                    run_fusion_phys(a.pde, seed, K, a.law, w, a.out_dir, K_phys=a.k_phys, smoke=a.smoke,
                                    init=a.init.format(seed=seed) if a.init else None, epochs=a.epochs,
                                    suffix=a.suffix, grad_clip=a.grad_clip)
    elif a.command == "baseline-phys":
        for seed in a.seeds:
            for K in a.K or [CFG[a.pde]["K"]]:
                for w in a.phys_weight:
                    run_baseline_phys(a.pde, seed, K, a.law, w, a.init.format(seed=seed), a.epochs, a.out_dir,
                                      K_phys=a.k_phys, smoke=a.smoke, grad_clip=a.grad_clip, suffix=a.suffix)
    elif a.command == "baseline-mse":
        for seed in a.seeds:
            for K in a.K or [CFG[a.pde]["K"]]:
                run_baseline_mse(a.pde, seed, K, a.out_dir, smoke=a.smoke, grad_clip=a.grad_clip, epochs=a.epochs)
    else:
        run(a.pde, a.loss, a.seeds, a.out_dir, a.smoke)


if __name__ == "__main__":
    main()
