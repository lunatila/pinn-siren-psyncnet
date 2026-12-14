import numpy as np

from pde_benchmarks.allen_cahn.solver import solve_allen_cahn
from pde_benchmarks.nls.solver import solve_nls

AC_EPS_RANGE, AC_LAM_RANGE = (0.005, 0.03), (1.0, 10.0)
AC_EPS_REF, AC_LAM_REF = 0.01, 5.0
AC_X_RANGE, AC_T_FINAL = (-1.0, 1.0), 1.0

NLS_G_RANGE, NLS_A_RANGE = (0.5, 2.0), (0.5, 2.0)
NLS_G_REF, NLS_A_REF = 1.0, 1.0
NLS_X_RANGE, NLS_T_FINAL = (-10.0, 10.0), np.pi / 2.0

SPLIT_FRACS = (0.7, 0.1, 0.2)


def allen_cahn_ic(x):
    c = np.cos(np.pi * np.asarray(x, dtype=float))
    return 0.5 * c * (1.0 - c)


def stratified_log_grid(n1, n2, range1, range2, rng, jitter=True):
    l1, l2 = np.log(range1), np.log(range2)
    i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    r = rng.uniform(size=(2, n1, n2)) if jitter else np.full((2, n1, n2), 0.5)
    th1 = np.exp(l1[0] + (i + r[0]) / n1 * (l1[1] - l1[0]))
    th2 = np.exp(l2[0] + (j + r[1]) / n2 * (l2[1] - l2[0]))
    return np.stack([th1.ravel(), th2.ravel()], axis=1)


def split_by_case(n_cases, rng, fracs=SPLIT_FRACS):
    if n_cases < 3:
        raise ValueError(f"need at least 3 cases for a train/val/test split, got {n_cases}")
    order = rng.permutation(n_cases)
    n_train = max(1, int(fracs[0] * n_cases))
    n_val = max(1, int((fracs[0] + fracs[1]) * n_cases) - n_train)
    n_train = min(n_train, n_cases - n_val - 1)
    return (np.sort(order[:n_train]), np.sort(order[n_train:n_train + n_val]),
            np.sort(order[n_train + n_val:]))


def _sweep_thetas(n_sweep, ranges, refs):
    out = {}
    for j in range(2):
        th = np.tile(np.asarray(refs, dtype=float), (n_sweep, 1))
        th[:, j] = np.geomspace(*ranges[j], n_sweep)
        out[j] = th
    return out


def _assemble(theta, solve, n_sweep, ranges, refs, names, rng, x, t):
    u = solve(theta)
    train, val, test = split_by_case(len(theta), rng)
    d = dict(u=u, theta=theta, train_idx=train, val_idx=val, test_idx=test,
             x=x, t=t, dt=float(t[1] - t[0]), param_names=list(names), sweeps={})
    if n_sweep:
        for j, th in _sweep_thetas(n_sweep, ranges, refs).items():
            tr, va, te = split_by_case(n_sweep, rng)
            d["sweeps"][names[j]] = dict(u=solve(th), theta=th, train_idx=tr, val_idx=va, test_idx=te)
    return d


def solve_allen_cahn_family(theta, n_x=256, n_t=51, solve_factor=16, dt_max=1e-3):
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    xf = np.linspace(*AC_X_RANGE, n_x * solve_factor, endpoint=False)
    t = np.linspace(0.0, AC_T_FINAL, n_t)
    u0 = np.tile(allen_cahn_ic(xf), (len(theta), 1))
    u = solve_allen_cahn(xf, t, u0, eps=theta[:, 0], lam=theta[:, 1], dt_max=dt_max)
    return u[:, :, ::solve_factor, None].astype(np.float32), xf[::solve_factor], t


def make_allen_cahn_dataset(n_eps=16, n_lam=16, n_x=256, n_t=51, n_sweep=20, seed=42, jitter=True,
                            solve_factor=16, dt_max=1e-3):
    rng = np.random.default_rng(seed)
    theta = stratified_log_grid(n_eps, n_lam, AC_EPS_RANGE, AC_LAM_RANGE, rng, jitter)
    x = np.linspace(*AC_X_RANGE, n_x * solve_factor, endpoint=False)[::solve_factor]
    t = np.linspace(0.0, AC_T_FINAL, n_t)

    def solve(th):
        return solve_allen_cahn_family(th, n_x, n_t, solve_factor, dt_max)[0]

    return _assemble(theta, solve, n_sweep, (AC_EPS_RANGE, AC_LAM_RANGE), (AC_EPS_REF, AC_LAM_REF),
                     ("eps", "lam"), rng, x, t)


def solve_nls_family(theta, n_x=256, n_t=51, solve_factor=4, dt_max=8e-5):
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    xf = np.linspace(*NLS_X_RANGE, n_x * solve_factor, endpoint=False)
    t = np.linspace(0.0, NLS_T_FINAL, n_t)
    n_sub = int(np.ceil((t[1] - t[0]) / dt_max))
    h0 = theta[:, 1:2] / np.cosh(xf)[None, :]
    h = solve_nls(xf, t, h0, n_sub=n_sub, g=theta[:, 0])[:, :, ::solve_factor]
    return np.stack([h.real, h.imag], axis=-1).astype(np.float32), xf[::solve_factor], t


def make_nls_dataset(n_g=16, n_a=16, n_x=256, n_t=51, n_sweep=20, seed=42, jitter=True,
                     solve_factor=4, dt_max=8e-5):
    rng = np.random.default_rng(seed)
    theta = stratified_log_grid(n_g, n_a, NLS_G_RANGE, NLS_A_RANGE, rng, jitter)
    x = np.linspace(*NLS_X_RANGE, n_x * solve_factor, endpoint=False)[::solve_factor]
    t = np.linspace(0.0, NLS_T_FINAL, n_t)

    def solve(th):
        return solve_nls_family(th, n_x, n_t, solve_factor, dt_max)[0]

    return _assemble(theta, solve, n_sweep, (NLS_G_RANGE, NLS_A_RANGE), (NLS_G_REF, NLS_A_REF),
                     ("g", "a"), rng, x, t)


def make_pairs(u, idx):
    idx = np.asarray(idx)
    sel = u[idx]
    n_t = sel.shape[1]
    u_n = sel[:, :-1].reshape((-1,) + sel.shape[2:])
    u_np1 = sel[:, 1:].reshape((-1,) + sel.shape[2:])
    return u_n, u_np1, np.repeat(idx, n_t - 1)
