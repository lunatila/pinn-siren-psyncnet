import os
import numpy as np
from scipy.stats import qmc

import bl_solver as bl

NX = 256
X_GRID = np.linspace(0.0, 1.0, NX)
N_TAU_STEPS = 100

M_REF, NW_REF, KAPPA_REF = 2.0, 2.0, 1.0
M_RANGE = (0.2, 5.0)
NW_RANGE = (1.5, 5.0)
KAPPA_RANGE = (0.2, 5.0)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _log_norm(x, lo, hi):
    return (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))


def tau_bounds(M, n_w, front_lo=0.05, front_hi=20.0):
    _, sigma = bl.welge_shock(M, n_w)
    return front_lo / sigma, front_hi / sigma


def case_tau_grid(M, n_w, kappa, n_steps=N_TAU_STEPS):
    tau_ref_lo, tau_ref_hi = tau_bounds(M, n_w)
    tau_ref_grid = np.geomspace(tau_ref_lo, tau_ref_hi, n_steps)
    ref_taus, ref_G = bl.cumulative_G(tau_ref_hi * 1.2, M, n_w)
    G_ref_at_grid = np.interp(tau_ref_grid, ref_taus, ref_G)
    target_G = kappa * G_ref_at_grid
    tau_max_init = tau_ref_hi * max(kappa, 1.0) * 1.5
    case_taus, case_G = bl.resolve_G_target(target_G, M, n_w, bl.N_O_REF, tau_max_init)
    return np.interp(target_G, case_G, case_taus)


def build_pairs(taus, M, n_w, param_channel_value):
    shock = bl.welge_shock(M, n_w)
    profiles = np.stack([bl.self_similar_profile(X_GRID, t, M, n_w, shock=shock) for t in taus])
    param_ch = np.full(NX, param_channel_value, dtype=np.float32)
    inputs = np.stack([
        np.stack([profiles[t].astype(np.float32), param_ch]) for t in range(len(taus) - 1)
    ])
    targets = profiles[1:].astype(np.float32)
    return inputs, targets


def generate_sweep_mobility(n_cases=50, out_dir=DATA_DIR):
    Ms = np.geomspace(*M_RANGE, n_cases)
    all_in, all_tg, all_M = [], [], []
    for M in Ms:
        taus = np.geomspace(*tau_bounds(M, NW_REF), N_TAU_STEPS)
        x_in, x_tg = build_pairs(taus, M, NW_REF, param_channel_value=_log_norm(M, *M_RANGE))
        all_in.append(x_in); all_tg.append(x_tg)
        all_M.append(np.full(len(x_in), M, dtype=np.float32))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sweep_mobility.npz")
    np.savez(out_path, inputs=np.concatenate(all_in), targets=np.concatenate(all_tg),
             param=np.concatenate(all_M), grid=X_GRID, param_name="mobility_ratio")
    return out_path


def generate_sweep_corey(n_cases=40, out_dir=DATA_DIR):
    nws = np.linspace(*NW_RANGE, n_cases)
    all_in, all_tg, all_nw = [], [], []
    for n_w in nws:
        taus = np.geomspace(*tau_bounds(M_REF, n_w), N_TAU_STEPS)
        nw_norm = (n_w - NW_RANGE[0]) / (NW_RANGE[1] - NW_RANGE[0])
        x_in, x_tg = build_pairs(taus, M_REF, n_w, param_channel_value=nw_norm)
        all_in.append(x_in); all_tg.append(x_tg)
        all_nw.append(np.full(len(x_in), n_w, dtype=np.float32))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sweep_corey.npz")
    np.savez(out_path, inputs=np.concatenate(all_in), targets=np.concatenate(all_tg),
             param=np.concatenate(all_nw), grid=X_GRID, param_name="corey_nw")
    return out_path


def generate_sweep_perm(n_cases=50, out_dir=DATA_DIR):
    kappas = np.geomspace(*KAPPA_RANGE, n_cases)
    all_in, all_tg, all_kappa = [], [], []
    for kappa in kappas:
        tau_case_grid = case_tau_grid(M_REF, NW_REF, kappa)
        kappa_norm = _log_norm(kappa, *KAPPA_RANGE)
        x_in, x_tg = build_pairs(tau_case_grid, M_REF, NW_REF, param_channel_value=kappa_norm)
        all_in.append(x_in); all_tg.append(x_tg)
        all_kappa.append(np.full(len(x_in), kappa, dtype=np.float32))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sweep_perm.npz")
    np.savez(out_path, inputs=np.concatenate(all_in), targets=np.concatenate(all_tg),
             param=np.concatenate(all_kappa), grid=X_GRID, param_name="permeability_ratio")
    return out_path


def generate_fusion_sweep_dataset(out_dir=DATA_DIR, val_frac=0.15, seed=42, rows_per_case=None):
    if rows_per_case is None:
        rows_per_case = N_TAU_STEPS - 1

    sweeps = [
        ("sweep_mobility.npz", lambda p: (p, NW_REF, KAPPA_REF)),
        ("sweep_corey.npz", lambda p: (M_REF, p, KAPPA_REF)),
        ("sweep_perm.npz", lambda p: (M_REF, NW_REF, p)),
    ]
    rng = np.random.default_rng(seed)

    all_inputs, all_targets, all_params, all_split, all_grids = [], [], [], [], []
    for filename, params_fn in sweeps:
        d = np.load(os.path.join(out_dir, filename))
        sat_n = d["inputs"][:, 0, :]
        swept_ch = d["inputs"][:, 1, :]
        targets = d["targets"]
        param = d["param"]
        sweep_grid = d["grid"]

        n_rows = len(param)
        n_cases = n_rows // rows_per_case
        assert n_cases * rows_per_case == n_rows, f"{filename}: rows not an exact multiple of rows_per_case"

        M_full = np.empty(n_rows, dtype=np.float32)
        nw_full = np.empty(n_rows, dtype=np.float32)
        kappa_full = np.empty(n_rows, dtype=np.float32)
        for i in range(n_rows):
            M_full[i], nw_full[i], kappa_full[i] = params_fn(param[i])

        NX = sat_n.shape[1]
        M_ch = np.stack([np.full(NX, _log_norm(m, *M_RANGE), dtype=np.float32) for m in M_full])
        nw_ch = np.stack([np.full(NX, (w - NW_RANGE[0]) / (NW_RANGE[1] - NW_RANGE[0]), dtype=np.float32) for w in nw_full])
        kappa_ch = np.stack([np.full(NX, _log_norm(k, *KAPPA_RANGE), dtype=np.float32) for k in kappa_full])
        if filename == "sweep_mobility.npz":
            M_ch = swept_ch
        elif filename == "sweep_corey.npz":
            nw_ch = swept_ch
        else:
            kappa_ch = swept_ch

        inputs = np.stack([sat_n, M_ch, nw_ch, kappa_ch], axis=1)
        params_arr = np.stack([M_full, nw_full, kappa_full], axis=1)

        case_order = rng.permutation(n_cases)
        n_val_cases = max(1, int(round(val_frac * n_cases)))
        val_cases = set(case_order[:n_val_cases].tolist())
        split = np.array([
            2 if (row // rows_per_case) in val_cases else 0
            for row in range(n_rows)
        ], dtype=np.int64)

        all_inputs.append(inputs)
        all_targets.append(targets)
        all_params.append(params_arr)
        all_split.append(split)
        all_grids.append(sweep_grid)

    for g in all_grids[1:]:
        assert np.array_equal(g, all_grids[0]), "sweep files have mismatched spatial grids"
    grid = all_grids[0]

    inputs = np.concatenate(all_inputs)
    targets = np.concatenate(all_targets)
    params = np.concatenate(all_params)
    split = np.concatenate(all_split)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fusion_sweep_combined.npz")
    np.savez(out_path, inputs=inputs, targets=targets, params=params, split=split,
             grid=grid, param_names=["mobility_ratio", "corey_nw", "permeability_ratio"])
    return out_path


def generate_fusion_dataset(n_cases=200, out_dir=DATA_DIR, seed=42):
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    unit = sampler.random(n=n_cases)
    l_bounds = [np.log(M_RANGE[0]), NW_RANGE[0], np.log(KAPPA_RANGE[0])]
    u_bounds = [np.log(M_RANGE[1]), NW_RANGE[1], np.log(KAPPA_RANGE[1])]
    scaled = qmc.scale(unit, l_bounds, u_bounds)
    Ms, NWs, Kappas = np.exp(scaled[:, 0]), scaled[:, 1], np.exp(scaled[:, 2])

    all_in, all_tg, all_params = [], [], []
    for M, n_w, kappa in zip(Ms, NWs, Kappas):
        taus = case_tau_grid(M, n_w, kappa)

        shock = bl.welge_shock(M, n_w)
        profiles = np.stack([bl.self_similar_profile(X_GRID, t, M, n_w, shock=shock) for t in taus])
        M_ch = np.full(NX, _log_norm(M, *M_RANGE), dtype=np.float32)
        nw_ch = np.full(NX, (n_w - NW_RANGE[0]) / (NW_RANGE[1] - NW_RANGE[0]), dtype=np.float32)
        kappa_ch = np.full(NX, _log_norm(kappa, *KAPPA_RANGE), dtype=np.float32)
        for t in range(len(taus) - 1):
            all_in.append(np.stack([profiles[t].astype(np.float32), M_ch, nw_ch, kappa_ch]))
            all_tg.append(profiles[t + 1].astype(np.float32))
            all_params.append([M, n_w, kappa])

    inputs = np.array(all_in, dtype=np.float32)
    targets = np.array(all_tg, dtype=np.float32)
    params = np.array(all_params, dtype=np.float32)

    n_cases_total = len(Ms)
    rng = np.random.default_rng(seed)
    case_order = rng.permutation(n_cases_total)
    train_idx, val_idx = int(0.7 * n_cases_total), int(0.8 * n_cases_total)
    train_cases = set(case_order[:train_idx].tolist())
    val_cases = set(case_order[train_idx:val_idx].tolist())
    n_per_case = (inputs.shape[0]) // n_cases_total

    def _case_split_label(case_idx):
        if case_idx in train_cases:
            return 0
        if case_idx in val_cases:
            return 2
        return 1

    split = np.array([_case_split_label(i // n_per_case) for i in range(inputs.shape[0])])

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fusion_multiparam.npz")
    np.savez(out_path, inputs=inputs, targets=targets, params=params, split=split,
             grid=X_GRID, param_names=["mobility_ratio", "corey_nw", "permeability_ratio"])
    return out_path


def generate_fusion_params(n_cases=200, seed=42, out_dir=DATA_DIR):
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    unit = sampler.random(n=n_cases)
    l_bounds = [np.log(M_RANGE[0]), NW_RANGE[0], np.log(KAPPA_RANGE[0])]
    u_bounds = [np.log(M_RANGE[1]), NW_RANGE[1], np.log(KAPPA_RANGE[1])]
    scaled = qmc.scale(unit, l_bounds, u_bounds)
    Ms, NWs, Kappas = np.exp(scaled[:, 0]), scaled[:, 1], np.exp(scaled[:, 2])
    params = np.stack([Ms, NWs, Kappas], axis=1).astype(np.float32)

    n_cases_total = len(Ms)
    rng = np.random.default_rng(seed)
    case_order = rng.permutation(n_cases_total)
    train_idx, val_idx = int(0.7 * n_cases_total), int(0.8 * n_cases_total)
    train_cases = set(case_order[:train_idx].tolist())
    val_cases = set(case_order[train_idx:val_idx].tolist())

    def _label(i):
        if i in train_cases:
            return 0
        if i in val_cases:
            return 2
        return 1

    split = np.array([_label(i) for i in range(n_cases_total)], dtype=np.int64)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fusion_params_only.npz")
    np.savez(out_path, params=params, split=split,
             param_names=["mobility_ratio", "corey_nw", "permeability_ratio"])
    return out_path


if __name__ == "__main__":
    print("Generating mobility-ratio sweep...")
    print(" ->", generate_sweep_mobility())
    print("Generating Corey-exponent (n_w) sweep...")
    print(" ->", generate_sweep_corey())
    print("Generating permeability-ratio sweep...")
    print(" ->", generate_sweep_perm())
    print("Generating joint fusion dataset...")
    print(" ->", generate_fusion_dataset())
