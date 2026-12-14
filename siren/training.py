"""Two-stage training shared by all problems: AdaBelief, then L-BFGS from the best AdaBelief state."""
import copy
import random
import time

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_adabelief(model, cfg):
    from adabelief_pytorch import AdaBelief
    return AdaBelief(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-16,
                     weight_decay=cfg.get("weight_decay", 0.0),
                     weight_decouple=cfg.get("weight_decay", 0.0) > 0,
                     rectify=False, print_change_log=False)


def fit(model, loss_fn, cfg, snapshot=None, log_every=500):
    """Train `model` on `loss_fn(model) -> (loss, parts)`.

    cfg keys: epochs, lr, weight_decay, grad_clip, plateau (bool), lbfgs_max_iter, lbfgs_max_eval,
    lbfgs_history, lbfgs_tol_grad, lbfgs_tol_change, snapshots_adabelief, snapshots_lbfgs.
    `snapshot(name, phase, iteration, loss)` is called at the listed iterations, for the best
    AdaBelief state ("adabelief_best") and for the final state ("lbfgs_final").
    The model ends in the state with the lowest loss seen during L-BFGS.
    """
    snapshot = snapshot or (lambda *a: None)
    history = []

    opt = make_adabelief(model, cfg)
    sched = None
    if cfg.get("plateau"):
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1000, min_lr=1e-6)
    best = {"loss": float("inf"), "state": None, "iter": 0}
    _sync()
    t0 = time.perf_counter()
    for it in range(1, cfg["epochs"] + 1):
        opt.zero_grad()
        loss, parts = loss_fn(model)
        loss.backward()
        if cfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
        # parts["L"] is the loss of the state before this step
        if parts["L"] < best["loss"]:
            best = {"loss": parts["L"], "state": copy.deepcopy(model.state_dict()), "iter": it}
        opt.step()
        if sched is not None:
            sched.step(parts["L"])
        history.append({"phase": "adabelief", "iter": it, **parts})
        if it in cfg.get("snapshots_adabelief", ()):
            snapshot(f"adabelief_iter_{it}", "adabelief", it, parts["L"])
        if log_every and it % log_every == 0:
            print(f"[AdaBelief {it}/{cfg['epochs']}] " + " ".join(f"{k}={v:.3e}" for k, v in parts.items()))
    _sync()
    time1 = time.perf_counter() - t0
    model.load_state_dict(best["state"])
    snapshot("adabelief_best", "adabelief", best["iter"], best["loss"])

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg["lbfgs_max_iter"],
                              max_eval=cfg["lbfgs_max_eval"], history_size=cfg["lbfgs_history"],
                              tolerance_grad=cfg["lbfgs_tol_grad"], tolerance_change=cfg["lbfgs_tol_change"],
                              line_search_fn="strong_wolfe")
    best_l = {"loss": float("inf"), "state": copy.deepcopy(model.state_dict()), "call": 0}
    calls = [0]

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        loss, parts = loss_fn(model)
        if not torch.isfinite(loss):
            return loss
        loss.backward()
        calls[0] += 1
        k = calls[0]
        history.append({"phase": "lbfgs", "iter": k, **parts})
        if parts["L"] < best_l["loss"]:
            best_l.update(loss=parts["L"], state=copy.deepcopy(model.state_dict()), call=k)
        if k in cfg.get("snapshots_lbfgs", ()):
            snapshot(f"lbfgs_iter_{k}", "lbfgs", k, parts["L"])
        if log_every and k % log_every == 0:
            print(f"[L-BFGS {k}] " + " ".join(f"{kk}={v:.3e}" for kk, v in parts.items()))
        return loss

    _sync()
    t0 = time.perf_counter()
    if cfg["lbfgs_max_iter"] > 0:
        lbfgs.step(closure)
    _sync()
    time2 = time.perf_counter() - t0
    state = lbfgs.state[lbfgs._params[0]] if lbfgs.state else {}
    model.load_state_dict(best_l["state"])
    snapshot("lbfgs_final", "lbfgs", best_l["call"], best_l["loss"])

    info = {
        "time_stage1_s": time1, "time_lbfgs_s": time2, "time_total_s": time1 + time2,
        "stage1_best_iter": best["iter"], "stage1_best_loss": best["loss"],
        "lbfgs_closure_calls": calls[0], "lbfgs_iterations": int(state.get("n_iter", 0)),
        "lbfgs_best_loss": best_l["loss"],
    }
    return info, history
