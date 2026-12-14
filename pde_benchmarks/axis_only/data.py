import hashlib
import os

import numpy as np

import bl_solver as bl
import generate_bl_datasets as gen
from pde_benchmarks.psyncnet import datasets as ds
from pde_benchmarks.psyncnet import identifiability as ident

DATA_DIR = ident.DATA_DIR
VAL_FRAC, SPLIT_SEED = 0.15, 42
AXIS_RTOL = 1e-6
NLS_MAX_GA2 = 4.0
BL_ROWS_PER_CASE = gen.N_TAU_STEPS - 1

PDES = {
    "bl": dict(names=("M", "n_w", "kappa"), refs=(gen.M_REF, gen.NW_REF, gen.KAPPA_REF),
               ranges=(gen.M_RANGE, gen.NW_RANGE, gen.KAPPA_RANGE), log=(True, False, True), C=1),
    "allen_cahn": dict(names=("eps", "lam"), refs=(ds.AC_EPS_REF, ds.AC_LAM_REF),
                       ranges=(ds.AC_EPS_RANGE, ds.AC_LAM_RANGE), log=(True, True), C=1),
    "nls": dict(names=("g", "a"), refs=(ds.NLS_G_REF, ds.NLS_A_REF),
                ranges=(ds.NLS_G_RANGE, ds.NLS_A_RANGE), log=(True, True), C=2),
}



def normalize_theta(pde, theta):
    cfg = PDES[pde]
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    out = np.empty_like(theta)
    for j, ((lo, hi), lg) in enumerate(zip(cfg["ranges"], cfg["log"])):
        out[:, j] = (np.log(theta[:, j]) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else \
            (theta[:, j] - lo) / (hi - lo)
    return out


def denormalize_theta(pde, z):
    cfg = PDES[pde]
    z = np.atleast_2d(np.asarray(z, dtype=float))
    out = np.empty_like(z)
    for j, ((lo, hi), lg) in enumerate(zip(cfg["ranges"], cfg["log"])):
        out[:, j] = np.exp(np.log(lo) + z[:, j] * (np.log(hi) - np.log(lo))) if lg else lo + z[:, j] * (hi - lo)
    return out


def off_reference(pde, theta, rtol=AXIS_RTOL):
    refs = np.asarray(PDES[pde]["refs"], dtype=float)
    return np.abs(np.atleast_2d(theta) - refs) > rtol * np.abs(refs)


def in_domain(pde, theta, tol=1e-9):
    theta = np.atleast_2d(theta)
    ok = np.ones(len(theta), dtype=bool)
    for j, (lo, hi) in enumerate(PDES[pde]["ranges"]):
        ok &= (theta[:, j] >= lo * (1 - tol)) & (theta[:, j] <= hi * (1 + tol))
    if pde == "nls":
        ok &= theta[:, 0] * theta[:, 1] ** 2 <= NLS_MAX_GA2 * (1 + 1e-12)
    return ok



def axis_split(sweep, n_sweeps, val_frac=VAL_FRAC, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for j in range(n_sweeps):
        cases = np.nonzero(np.asarray(sweep) == j)[0]
        order = rng.permutation(len(cases))
        n_val = max(1, int(round(val_frac * len(cases))))
        val.append(cases[order[:n_val]])
        train.append(cases[order[n_val:]])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


def split_hash(axis):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(axis["theta"], dtype=np.float64).tobytes())
    for key in ("train", "val"):
        h.update(key.encode())
        h.update(np.ascontiguousarray(axis[key], dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def stage_plan(axis):
    plan = {f"expert_{name}": (axis["expert_train"][p], axis["expert_val"][p])
            for p, name in enumerate(axis["param_names"])}
    plan["fusion"] = (axis["train"], axis["val"])
    plan["baseline"] = (axis["train"], axis["val"])
    return plan



def _bl_trajectories(path):
    from pde_benchmarks.psyncnet import bl_matched as blm
    z = np.load(path)
    U, th_norm_file = blm.trajectories_from_pairs(z["inputs"], z["targets"], BL_ROWS_PER_CASE)
    theta = blm._per_case(z["params"], BL_ROWS_PER_CASE).astype(np.float64)
    split = blm._per_case(z["split"], BL_ROWS_PER_CASE)
    return U, theta, th_norm_file, split, np.asarray(z["grid"], dtype=float)


def _finish_axis(pde, U, theta, x, n_t):
    cfg = PDES[pde]
    off = off_reference(pde, theta)
    if np.any(off.sum(axis=1) != 1):
        raise ValueError(f"{pde}: every axis case must have exactly one parameter off reference")
    sweep = np.argmax(off, axis=1)
    train, val = axis_split(sweep, len(cfg["names"]))
    axis = dict(pde=pde, U=np.ascontiguousarray(U, dtype=np.float32), theta=theta,
                theta_norm=normalize_theta(pde, theta).astype(np.float32), sweep=sweep, x=np.asarray(x, float),
                dx=float(x[1] - x[0]), n_t=int(n_t), param_names=list(cfg["names"]), train=train, val=val,
                expert_train=[train[sweep[train] == p] for p in range(len(cfg["names"]))],
                expert_val=[val[sweep[val] == p] for p in range(len(cfg["names"]))])
    axis["split_hash"] = split_hash(axis)
    return axis


def load_axis(pde, data_dir=DATA_DIR):
    if pde == "bl":
        U, theta, _, _, x = _bl_trajectories(os.path.join(data_dir, "fusion_sweep_combined.npz"))
        return _finish_axis(pde, U, theta, x, U.shape[1])
    z = np.load(os.path.join(data_dir, f"psyncnet_{pde}_sweeps40.npz"))
    grid = np.load(os.path.join(data_dir, f"psyncnet_{pde}.npz"))
    us, ths = [], []
    for name in PDES[pde]["names"]:
        us.append(z[f"u_{name}"])
        ths.append(z[f"theta_{name}"])
    U = np.concatenate(us).transpose(0, 1, 3, 2)
    return _finish_axis(pde, U, np.concatenate(ths).astype(np.float64), grid["x"], U.shape[1])


def load_test(pde, data_dir=DATA_DIR):
    if pde == "bl":
        U, theta, _, split, x = _bl_trajectories(os.path.join(data_dir, "fusion_multiparam.npz"))
        subsets = {"all": np.arange(len(U)), "paper": np.nonzero(split == 1)[0]}
        corner = None
    else:
        z = np.load(os.path.join(data_dir, f"psyncnet_{pde}.npz"))
        n_grid = len(z["split_grid_train"]) + len(z["split_grid_val"]) + len(z["split_grid_test"])
        U = z["u"][:n_grid].transpose(0, 1, 3, 2)
        theta = z["theta"][:n_grid].astype(np.float64)
        x = z["x"]
        paper = np.zeros(n_grid, dtype=bool)
        paper[z["split_grid_test"]] = True
        keep = in_domain(pde, theta)
        corner = dict(U=np.ascontiguousarray(U[~keep], dtype=np.float32), theta=theta[~keep],
                      theta_norm=normalize_theta(pde, theta[~keep]).astype(np.float32)) if (~keep).any() else None
        U, theta, paper = U[keep], theta[keep], paper[keep]
        subsets = {"all": np.arange(len(U)), "paper": np.nonzero(paper)[0]}
    return dict(pde=pde, U=np.ascontiguousarray(U, dtype=np.float32), theta=theta,
                theta_norm=normalize_theta(pde, theta).astype(np.float32), x=np.asarray(x, float),
                dx=float(x[1] - x[0]), subsets=subsets, corner=corner)



BANK_KEYS = {"pde", "seed", "theta", "theta_norm", "ic", "tau0", "dtau"}


def sample_free_theta(pde, n, seed):
    rng = np.random.default_rng(seed)
    P = len(PDES[pde]["names"])
    out = np.empty((0, P))
    while len(out) < n:
        th = denormalize_theta(pde, rng.uniform(size=(2 * n, P)))
        out = np.concatenate([out, th[in_domain(pde, th)]])
    return out[:n]


def analytic_ic(pde, theta, x):
    theta = np.atleast_2d(theta)
    x = np.asarray(x, float)
    if pde == "allen_cahn":
        return np.tile(ds.allen_cahn_ic(x)[None, None], (len(theta), 1, 1)).astype(np.float32)
    if pde == "nls":
        re = theta[:, 1:2] / np.cosh(x)[None]
        return np.stack([re, np.zeros_like(re)], axis=1).astype(np.float32)
    raise ValueError("BL initial states come from bl_case_grid")


def bl_case_grid(M, n_w, kappa, x):
    taus = gen.case_tau_grid(M, n_w, kappa)
    return taus, bl.self_similar_profile(x, taus[0], M, n_w)


def build_free_bank(pde, n, seed, x):
    theta = sample_free_theta(pde, n, seed)
    bank = dict(pde=pde, seed=int(seed), theta=theta, theta_norm=normalize_theta(pde, theta).astype(np.float32))
    if pde == "bl":
        tau0, dtau, ic = [], [], []
        for M, n_w, kappa in theta:
            taus, s0 = bl_case_grid(M, n_w, kappa, x)
            tau0.append(taus[0])
            dtau.append(np.diff(taus))
            ic.append(s0[None])
        bank.update(tau0=np.asarray(tau0), dtau=np.asarray(dtau), ic=np.asarray(ic, dtype=np.float32))
    else:
        bank["ic"] = analytic_ic(pde, theta, x)
    return bank


def load_or_build_bank(pde, n, seed, x, cache_dir=None):
    path = os.path.join(cache_dir, f"{pde}_free_bank_n{n}_seed{seed}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        bank = {k: z[k] for k in z.files}
        bank["pde"], bank["seed"] = str(bank["pde"]), int(bank["seed"])
        return bank
    bank = build_free_bank(pde, n, seed, x)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **bank)
    return bank
