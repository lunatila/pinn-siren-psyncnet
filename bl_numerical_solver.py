import numpy as np

import bl_solver as bl
import generate_bl_datasets as gen

S_INJ = 1.0 - bl.S_OR


def godunov_upwind_step(S, dx, dt, M, n_w, n_o=bl.N_O_REF, S_init=bl.S_WC):
    S = np.asarray(S, dtype=float)
    f = bl.fractional_flow(S, M, n_w, n_o)
    S_new = S.copy()
    S_new[1:] = S[1:] - (dt / dx) * (f[1:] - f[:-1])
    S_new[0] = S[0]
    return S_new


def cfl_dt(S, dx, M, n_w, n_o=bl.N_O_REF, cfl=0.9):
    S = np.asarray(S, dtype=float)
    lo, hi = float(np.min(S)), float(np.max(S))
    probe = np.array([lo]) if hi - lo < 1e-12 else np.linspace(lo, hi, 200)
    max_speed = np.max(np.abs(bl.fractional_flow_derivative(probe, M, n_w, n_o)))
    max_speed = max(max_speed, 1e-8)
    return cfl * dx / max_speed


def solve_bl_numerical(M, n_w, kappa, tau_target, x_grid=None, n_o=bl.N_O_REF,
                        S_init=bl.S_WC, cfl=0.9, max_steps=2_000_000):
    if x_grid is None:
        x_grid = gen.X_GRID
    x_grid = np.asarray(x_grid, dtype=float)
    dx = float(x_grid[1] - x_grid[0])
    S = np.full_like(x_grid, S_init, dtype=float)
    if tau_target <= 0:
        return S
    S[0] = S_INJ

    t = 0.0
    steps = 0
    while t < tau_target:
        dt = cfl_dt(S, dx, M, n_w, n_o, cfl)
        dt = min(dt, tau_target - t)
        S = godunov_upwind_step(S, dx, dt, M, n_w, n_o, S_init)
        S[0] = S_INJ
        t += dt
        steps += 1
        if steps > max_steps:
            raise RuntimeError(
                f"solve_bl_numerical: exceeded max_steps={max_steps} marching to "
                f"tau_target={tau_target:.6g} (M={M}, n_w={n_w}, kappa={kappa}); "
                "refusing to loop forever -- check dx/cfl/tau_target for sanity."
            )
    return S
