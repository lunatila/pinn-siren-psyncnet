import numpy as np

from pde_benchmarks.axis_only import data as D


class ProtocolViolation(AssertionError):
    pass


def _require(cond, msg):
    if not cond:
        raise ProtocolViolation(msg)


def _min_distance(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.inf
    return float(np.min(np.max(np.abs(a[:, None, :] - b[None, :, :]), axis=-1)))


def check_axis_cases(pde, theta):
    n_off = D.off_reference(pde, theta).sum(axis=1)
    _require(np.all(n_off <= 1), f"R1: {int(np.sum(n_off > 1))} training-tensor case(s) have 2+ parameters off reference")
    return n_off


def check_stage(axis, name, train, val):
    plan = D.stage_plan(axis)
    _require(name in plan, f"R2: unknown stage {name!r}")
    n = len(axis["theta"])
    for part, idx, ref in (("train", train, plan[name][0]), ("val", val, plan[name][1])):
        idx = np.asarray(idx)
        _require(idx.size > 0, f"R2: stage {name} has no {part} cases")
        _require(np.all((idx >= 0) & (idx < n)), f"R2: stage {name} {part} indexes outside the axis tensor")
        _require(np.array_equal(np.sort(idx), np.sort(ref)), f"R2: stage {name} {part} cases differ from the single split")
    check_axis_cases(axis["pde"], axis["theta"][np.concatenate([train, val])])
    _require(D.split_hash(axis) == axis["split_hash"], "R2: split changed after it was defined")


def check_bank(pde, bank, x, test_theta_norm, n_check_grid=3):
    _require(set(bank) <= D.BANK_KEYS, f"R4: free bank has extra fields {sorted(set(bank) - D.BANK_KEYS)}")
    _require(bank["pde"] == pde, "R4: free bank is for another PDE")
    th = np.asarray(bank["theta"])
    _require(np.all(D.in_domain(pde, th)), "R4: free theta outside the domain")
    _require(np.allclose(bank["theta_norm"], D.normalize_theta(pde, th), atol=1e-6), "R4: free theta_norm mismatch")
    if pde == "bl":
        _require(bank["dtau"].shape == (len(th), D.BL_ROWS_PER_CASE), "R4: BL bank grid has the wrong shape")
        for i in range(len(th)):
            s0 = D.bl.self_similar_profile(x, float(bank["tau0"][i]), th[i, 0], th[i, 1])
            _require(np.allclose(bank["ic"][i, 0], s0, atol=1e-6), "R4: BL free initial state is not the analytic profile")
        for i in np.linspace(0, len(th) - 1, min(n_check_grid, len(th))).astype(int):
            taus, _ = D.bl_case_grid(*th[i], x)
            _require(np.allclose(bank["dtau"][i], np.diff(taus)) and np.isclose(bank["tau0"][i], taus[0]),
                     "R4: BL free time grid is not case_tau_grid")
    else:
        _require(np.allclose(bank["ic"], D.analytic_ic(pde, th, x), atol=1e-6), "R4: free initial state is not analytic")
    d_test = _min_distance(np.asarray(bank["theta_norm"], float), np.asarray(test_theta_norm, float))
    _require(d_test > 1e-6, "R4: a free theta coincides with a test theta")
    return d_test


def verify_protocol(axis, test, plan=None, banks=None):
    pde = axis["pde"]
    P = len(axis["param_names"])
    plan = D.stage_plan(axis) if plan is None else plan
    n_off = check_axis_cases(pde, axis["theta"])
    n_off_test = D.off_reference(pde, test["theta"]).sum(axis=1)
    _require(np.all(n_off_test >= 2), f"R1: {int(np.sum(n_off_test < 2))} test case(s) lie on an axis")
    if test.get("corner") is not None:
        _require(np.all(D.off_reference(pde, test["corner"]["theta"]).sum(axis=1) >= 2), "R1: corner case on an axis")
    d_axis_test = _min_distance(axis["theta_norm"].astype(float), test["theta_norm"].astype(float))
    _require(d_axis_test > 1e-6, "R1: a test theta coincides with an axis theta")
    tr, va = np.asarray(axis["train"]), np.asarray(axis["val"])
    _require(len(np.intersect1d(tr, va)) == 0, "R2: train and validation cases overlap")
    _require(np.array_equal(np.union1d(tr, va), np.arange(len(axis["theta"]))), "R2: split does not cover the axis cases once")
    _require(np.array_equal(np.argmax(D.off_reference(pde, axis["theta"]), axis=1), axis["sweep"]), "R2: sweep labels wrong")
    for p in range(P):
        in_p = axis["sweep"] == p
        _require(np.array_equal(axis["expert_train"][p], tr[in_p[tr]]), f"R2: expert {p} train is not the sweep part of the split")
        _require(np.array_equal(axis["expert_val"][p], va[in_p[va]]), f"R2: expert {p} val is not the sweep part of the split")
        n_val = max(1, int(round(D.VAL_FRAC * in_p.sum())))
        _require(len(axis["expert_val"][p]) == n_val, f"R2: sweep {p} validation size {len(axis['expert_val'][p])} != {n_val}")
    expected = D.stage_plan(axis)
    _require(set(plan) == set(expected), "R2: stage plan has missing or extra stages")
    for name, (s_tr, s_va) in plan.items():
        check_stage(axis, name, s_tr, s_va)
    d_banks = {}
    banks = banks or {}
    for key, bank in banks.items():
        d_banks[key] = check_bank(pde, bank, axis["x"], test["theta_norm"])
    if "train" in banks and "val" in banks:
        _require(_min_distance(np.asarray(banks["train"]["theta_norm"], float),
                               np.asarray(banks["val"]["theta_norm"], float)) > 1e-9, "R4: train and validation free banks overlap")
    return {"pde": pde, "split_hash": axis["split_hash"], "n_axis_cases": int(len(axis["theta"])),
            "n_train": int(len(tr)), "n_val": int(len(va)),
            "per_sweep_train_val": {axis["param_names"][p]: [int(len(axis["expert_train"][p])), int(len(axis["expert_val"][p]))]
                                    for p in range(P)},
            "max_params_off_reference_in_training_tensor": int(n_off.max()),
            "min_params_off_reference_in_test": int(n_off_test.min()), "n_test_cases": int(len(test["theta"])),
            "min_dist_axis_to_test": d_axis_test, "min_dist_free_to_test": d_banks,
            "free_bank_sizes": {k: int(len(b["theta"])) for k, b in banks.items()}}
