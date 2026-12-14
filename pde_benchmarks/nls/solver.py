import numpy as np
import scipy.fft as sfft


def solve_nls(x, t, h0, n_sub=200, g=1.0):
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(len(x), d=dx)
    h = np.asarray(h0).astype(complex)
    g = np.asarray(g, dtype=float)
    if g.ndim:
        g = g[:, None]
    out = [h.copy()]
    for t0, t1 in zip(t[:-1], t[1:]):
        dt = (t1 - t0) / n_sub
        lin_half = np.exp(-0.25j * k**2 * dt)
        lin_full = lin_half * lin_half
        h = sfft.ifft(lin_half * sfft.fft(h, workers=-1), workers=-1)
        for step in range(n_sub):
            h = h * np.exp(1j * g * np.abs(h) ** 2 * dt)
            lin = lin_full if step < n_sub - 1 else lin_half
            h = sfft.ifft(lin * sfft.fft(h, workers=-1), workers=-1)
        out.append(h.copy())
    out = np.array(out)
    return out if out.ndim == 2 else np.moveaxis(out, 0, 1)
