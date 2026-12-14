import numpy as np

_N_CONTOUR = 64


def _wavenumbers(x):
    n = x.shape[-1]
    dx = x[1] - x[0]
    return 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)


def _etdrk4_coefficients(L, h):
    r = np.exp(1j * np.pi * (np.arange(1, _N_CONTOUR + 1) - 0.5) / _N_CONTOUR)
    LR = h * L[..., None] + r
    E, E2 = np.exp(h * L), np.exp(0.5 * h * L)
    Q = h * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=-1))
    f1 = h * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=-1))
    f2 = h * np.real(np.mean((2.0 + LR + np.exp(LR) * (LR - 2.0)) / LR**3, axis=-1))
    f3 = h * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3, axis=-1))
    return E, E2, Q, f1, f2, f3


def solve_allen_cahn(x, t, u0, eps, lam, dt_max=1e-3):
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    single = u0.ndim == 1
    u = np.atleast_2d(u0).copy()
    B, n = u.shape
    eps = np.broadcast_to(np.asarray(eps, dtype=float), (B,))[:, None]
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (B,))[:, None]

    k = _wavenumbers(x)
    L = -(eps**2) * k[None, :] ** 2

    def nonlin(v_hat):
        w = np.fft.irfft(v_hat, n=n, axis=-1)
        return np.fft.rfft(lam * (w - w**3), axis=-1)

    coeff_cache = {}
    v = np.fft.rfft(u, axis=-1)
    out = [u.copy()]
    for t0, t1 in zip(t[:-1], t[1:]):
        n_steps = max(1, int(np.ceil((t1 - t0) / dt_max - 1e-9)))
        h = (t1 - t0) / n_steps
        key = round(h, 15)
        if key not in coeff_cache:
            coeff_cache[key] = _etdrk4_coefficients(L, h)
        E, E2, Q, f1, f2, f3 = coeff_cache[key]
        for _ in range(n_steps):
            Nv = nonlin(v)
            a = E2 * v + Q * Nv
            Na = nonlin(a)
            b = E2 * v + Q * Na
            Nb = nonlin(b)
            c = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nonlin(c)
            v = E * v + Nv * f1 + 2.0 * (Na + Nb) * f2 + Nc * f3
        out.append(np.fft.irfft(v, n=n, axis=-1))
    res = np.stack(out, axis=1)
    return res[0] if single else res


def ginzburg_landau_energy(u, x, eps, lam):
    u = np.asarray(u, dtype=float)
    x = np.asarray(x, dtype=float)
    n = u.shape[-1]
    dx = x[1] - x[0]

    def _expand(p):
        p = np.asarray(p, dtype=float)
        return p.reshape(p.shape + (1,) * (u.ndim - p.ndim))

    eps, lam = _expand(eps), _expand(lam)
    k = _wavenumbers(x)
    ux = np.fft.irfft(1j * k * np.fft.rfft(u, axis=-1), n=n, axis=-1)
    density = 0.5 * eps**2 * ux**2 + 0.25 * lam * (u**2 - 1.0) ** 2
    return np.sum(density, axis=-1) * dx
