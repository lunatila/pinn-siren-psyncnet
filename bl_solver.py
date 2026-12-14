import warnings

import numpy as np
from scipy.optimize import brentq

S_WC = 0.2
S_OR = 0.2
KRW0 = 1.0
KRO0 = 1.0
N_O_REF = 2.0


def normalized_saturation(Sw):
    Sw = np.asarray(Sw, dtype=float)
    return (Sw - S_WC) / (1.0 - S_OR - S_WC)


def corey_kr(Sw, n_w=2.0, n_o=N_O_REF):
    Sstar = np.clip(normalized_saturation(Sw), 0.0, 1.0)
    krw = KRW0 * Sstar ** n_w
    kro = KRO0 * (1.0 - Sstar) ** n_o
    return krw, kro


def fractional_flow(Sw, M, n_w=2.0, n_o=N_O_REF):
    krw, kro = corey_kr(Sw, n_w, n_o)
    return krw / (krw + kro / M)


def fractional_flow_derivative(Sw, M, n_w=2.0, n_o=N_O_REF):
    Sstar = np.clip(normalized_saturation(Sw), 1e-9, 1 - 1e-9)
    a, b = Sstar ** n_w, (1 - Sstar) ** n_o
    da, db = n_w * Sstar ** (n_w - 1), -n_o * (1 - Sstar) ** (n_o - 1)
    denom = a + b / M
    ddenom = da + db / M
    dfw_dSstar = (da * denom - a * ddenom) / denom ** 2
    dSstar_dSw = 1.0 / (1.0 - S_OR - S_WC)
    return dfw_dSstar * dSstar_dSw


def _welge_residual(Sw, M, n_w, n_o, S_init):
    fp = fractional_flow_derivative(np.array([Sw]), M, n_w, n_o)[0]
    fw = fractional_flow(np.array([Sw]), M, n_w, n_o)[0]
    fw0 = fractional_flow(np.array([S_init]), M, n_w, n_o)[0]
    return fp - (fw - fw0) / (Sw - S_init)


def welge_shock(M, n_w=2.0, n_o=N_O_REF, S_init=S_WC, n_grid=2000):
    Sw_grid = np.linspace(S_init + 1e-6, 1 - S_OR - 1e-9, n_grid)
    fw0 = fractional_flow(np.array([S_init]), M, n_w, n_o)[0]
    secant = (fractional_flow(Sw_grid, M, n_w, n_o) - fw0) / (Sw_grid - S_init)
    idx = int(np.argmax(secant))
    lo = Sw_grid[max(idx - 2, 0)]
    hi = Sw_grid[min(idx + 2, n_grid - 1)]
    S_f = brentq(_welge_residual, lo, hi, args=(M, n_w, n_o, S_init), xtol=1e-14)
    fw_f = fractional_flow(np.array([S_f]), M, n_w, n_o)[0]
    sigma = (fw_f - fw0) / (S_f - S_init)
    return float(S_f), float(sigma)


def default_front_threshold(S_f):
    return (S_WC + S_f) / 2


def _invert_fprime(xi_vals, M, n_w, n_o, S_f, n_grid=4000):
    Sw_grid = np.linspace(S_f, 1 - S_OR - 1e-9, n_grid)
    fp_grid = fractional_flow_derivative(Sw_grid, M, n_w, n_o)
    order = np.argsort(fp_grid)
    return np.interp(xi_vals, fp_grid[order], Sw_grid[order])


def self_similar_profile(x, tau, M, n_w=2.0, n_o=N_O_REF, S_init=S_WC, shock=None):
    x = np.asarray(x, dtype=float)
    S = np.full_like(x, S_init, dtype=float)
    if tau <= 0:
        return S
    S_f, sigma = shock if shock is not None else welge_shock(M, n_w, n_o, S_init)
    xi = x / tau
    fprime_Sf = fractional_flow_derivative(np.array([S_f]), M, n_w, n_o)[0]
    fprime_plateau = fractional_flow_derivative(np.array([1 - S_OR]), M, n_w, n_o)[0]

    rare_mask = (xi < fprime_Sf) & (xi >= fprime_plateau)
    if np.any(rare_mask):
        S[rare_mask] = _invert_fprime(xi[rare_mask], M, n_w, n_o, S_f)
    S[xi < fprime_plateau] = 1 - S_OR
    return S


def total_relative_mobility(Sw, M, n_w=2.0, n_o=N_O_REF):
    krw, kro = corey_kr(Sw, n_w, n_o)
    return krw + kro / M


def mobility_integral(tau, M, n_w=2.0, n_o=N_O_REF, nx=400, shock=None):
    x = np.linspace(0.0, 1.0, nx)
    S = self_similar_profile(x, max(tau, 1e-8), M, n_w, n_o, shock=shock)
    lam = total_relative_mobility(S, M, n_w, n_o)
    return np.trapezoid(1.0 / lam, x)


def cumulative_G(tau_max, M, n_w=2.0, n_o=N_O_REF, n_tau=200):
    shock = welge_shock(M, n_w, n_o)
    taus = np.linspace(0.0, tau_max, n_tau)
    I_vals = np.array([mobility_integral(t, M, n_w, n_o, shock=shock) for t in taus])
    G_vals = np.concatenate([[0.0], np.cumsum(0.5 * (I_vals[1:] + I_vals[:-1]) * np.diff(taus))])
    return taus, G_vals


def resolve_G_target(target_G, M, n_w, n_o, tau_max_init, max_retries=5):
    target_max = float(np.max(target_G))
    tau_max = tau_max_init
    taus, G_vals = cumulative_G(tau_max, M, n_w, n_o)
    tries = 0
    while target_max > G_vals[-1] and tries < max_retries:
        tau_max *= 2
        taus, G_vals = cumulative_G(tau_max, M, n_w, n_o)
        tries += 1
    if target_max > G_vals[-1]:
        raise RuntimeError(
            f"resolve_G_target: could not bracket target G={target_max:.6g} "
            f"(M={M}, n_w={n_w}, n_o={n_o}) after {tries} retries; max "
            f"reachable G={G_vals[-1]:.6g} at tau_max={tau_max:.6g}. "
            f"Refusing to extrapolate via np.interp."
        )
    return taus, G_vals


def tau_of_kappa(kappa, tau_ref, M=2.0, n_w=2.0, n_o=N_O_REF):
    tau_max = tau_ref * max(kappa, 1.0) * 3.0 + 1e-3
    taus, G_vals = cumulative_G(tau_max, M, n_w, n_o)
    G_ref = np.interp(tau_ref, taus, G_vals)
    target = kappa * G_ref
    taus, G_vals = resolve_G_target(target, M, n_w, n_o, tau_max)
    return float(np.interp(target, G_vals, taus))


def cumulative_volume(S, x_grid):
    return float(np.trapezoid(np.asarray(S), np.asarray(x_grid)))


def front_position(S, x_grid, threshold):
    S = np.asarray(S, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    above = S >= threshold
    if not above.any():
        return float(x_grid[0])
    if above.all():
        return float(x_grid[-1])
    idx = np.where(above[:-1] & ~above[1:])[0]
    if len(idx) == 0:
        warnings.warn(
            f"front_position: no falling crossing found for threshold={threshold}; "
            "treating as front-passed",
            RuntimeWarning,
        )
        return float(x_grid[-1])
    i = idx[0]
    x0, x1 = x_grid[i], x_grid[i + 1]
    S0, S1 = S[i], S[i + 1]
    frac = (S0 - threshold) / (S0 - S1)
    return float(x0 + frac * (x1 - x0))
