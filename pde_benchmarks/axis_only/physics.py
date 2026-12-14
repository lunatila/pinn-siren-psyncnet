import numpy as np
import torch
import torch.nn.functional as F

import bl_solver as bl
from pde_benchmarks.psyncnet import models as m

BL_S_INJ = 1.0 - bl.S_OR
BL_F_IN = float(bl.fractional_flow(np.array([BL_S_INJ]), 2.0, 2.0)[0])



def bl_fractional_flow(S, M, n_w):
    s = torch.clamp((S - bl.S_WC) / (1.0 - bl.S_OR - bl.S_WC), 0.0, 1.0)
    krw = bl.KRW0 * s ** n_w
    kro = bl.KRO0 * (1.0 - s) ** bl.N_O_REF
    return krw / (krw + kro / M)


def bl_volume(S, x):
    return torch.trapezoid(S[:, 0], x, dim=-1)


def bl_balance_residuals(states, dtau, x, M, n_w, v_expected0):
    f_out = [bl_fractional_flow(s[:, 0, -1], M, n_w) for s in states]
    v_exp, res = v_expected0, []
    for k in range(1, len(states)):
        v_exp = v_exp + dtau[:, k - 1] * (BL_F_IN - 0.5 * (f_out[k - 1] + f_out[k]))
        res.append(bl_volume(states[k], x) - v_exp)
    return torch.stack(res), v_exp


def bl_cumulative_volume(S, x):
    s = S[:, 0]
    dx = (x[1:] - x[:-1])[None]
    c = torch.cumsum(0.5 * (s[:, 1:] + s[:, :-1]) * dx, dim=-1)
    return torch.cat([torch.zeros_like(c[:, :1]), c], dim=-1)


def bl_local_residuals(states, dtau, x, M, n_w):
    C = [bl_cumulative_volume(s, x) for s in states]
    f = [bl_fractional_flow(s[:, 0], M[:, None], n_w[:, None]) for s in states]
    res = []
    for k in range(1, len(states)):
        dt = dtau[:, k - 1, None]
        r = (C[k] - C[k - 1]) / dt - (BL_F_IN - 0.5 * (f[k - 1] + f[k]))
        res.append(r[:, 1:])
    return torch.stack(res)


def bl_shape_violation(states):
    out = []
    for s in states[1:]:
        v = s[:, 0]
        rise = F.relu(v[:, 1:] - v[:, :-1]).sum(dim=-1)
        bounds = (F.relu(bl.S_WC - v) + F.relu(v - BL_S_INJ)).mean(dim=-1)
        out.append(rise + bounds)
    return torch.stack(out)


def bl_max_wave_speed(M, n_w):
    probe = np.linspace(bl.S_WC, BL_S_INJ, 400)
    return np.array([bl.fractional_flow_derivative(probe, float(a), float(b)).max()
                     for a, b in zip(np.atleast_1d(M), np.atleast_1d(n_w))])


def bl_godunov_substeps(dtau, fp, dx, cfl=0.9):
    return np.ceil(np.asarray(dtau) / (cfl * dx / np.maximum(np.asarray(fp), 1e-8)))


def bl_godunov_step(S, dtau, x, M, n_w, fp=None, cfl=0.9):
    with torch.no_grad():
        s = S[:, 0].clamp(bl.S_WC, BL_S_INJ).clone()
        s[:, 0] = BL_S_INJ
        dx = float(x[1] - x[0])
        if fp is None:
            fp = torch.as_tensor(bl_max_wave_speed(M.cpu().numpy(), n_w.cpu().numpy()), device=S.device, dtype=S.dtype)
        n_sub = int(max(1, bl_godunov_substeps(dtau.cpu().numpy(), fp.cpu().numpy(), dx, cfl).max()))
        dt = (dtau / n_sub)[:, None]
        Mc, nc = M[:, None], n_w[:, None]
        for _ in range(n_sub):
            f = bl_fractional_flow(s, Mc, nc)
            s = torch.cat([s[:, :1], s[:, 1:] - dt / dx * (f[:, 1:] - f[:, :-1])], dim=-1)
        return s[:, None]


GODUNOV_MAX_SUB = 100


BL_LAWS = ("volume", "local", "local_shape", "godunov")



def ac_energy_increase(states, eps, lam, dx):
    E = [m.gl_energy(s, eps, lam, dx) for s in states]
    return torch.stack([(E[k] - E[k - 1]) / lam for k in range(1, len(E))])


def ac_odd_symmetry_violation(model, u, theta_norm):
    return torch.mean((model(u, theta_norm)[0] + model(-u, theta_norm)[0]) ** 2)



def nls_energy_parts(h, g, dx):
    hc = torch.complex(h[:, 0], h[:, 1])
    n = hc.shape[-1]
    k = 2.0 * np.pi * torch.fft.fftfreq(n, d=dx).to(device=h.device, dtype=h.dtype)
    hx = torch.fft.ifft(1j * k * torch.fft.fft(hc, dim=-1), dim=-1)
    kin = 0.5 * torch.sum(hx.real ** 2 + hx.imag ** 2, dim=-1) * dx
    pot = 0.5 * g * torch.sum((h[:, 0] ** 2 + h[:, 1] ** 2) ** 2, dim=-1) * dx
    return kin - pot, kin + pot


def nls_reference_invariants(h0, g, dx):
    H0, S0 = nls_energy_parts(h0, g, dx)
    return m.nls_norm(h0, dx), H0, S0


def nls_invariant_residuals(states, g, n0, h0, s0, dx):
    rn, rh = [], []
    for s in states[1:]:
        H, _ = nls_energy_parts(s, g, dx)
        rn.append((m.nls_norm(s, dx) - n0) / n0)
        rh.append((H - h0) / s0)
    return torch.stack(rn), torch.stack(rh)



STATE_BOUND = {"bl": 2.0, "allen_cahn": 3.0}


class FreePhysics:

    def __init__(self, pde, bank, x, n_t, *, K, batch, pool, seed, device, ac_odd=False, law="volume", shape_weight=1.0):
        if bank["pde"] != pde:
            raise ValueError(f"bank is for {bank['pde']!r}, not {pde!r}")
        if pde == "bl" and law not in BL_LAWS:
            raise ValueError(f"unknown BL law {law!r}")
        self.law, self.shape_weight = law, float(shape_weight)
        self.pde, self.K, self.batch, self.n_t, self.ac_odd = pde, int(K), int(batch), int(n_t), ac_odd
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.dx = float(x[1] - x[0])
        self.theta = torch.as_tensor(bank["theta"], dtype=torch.float32, device=device)
        self.theta_norm = torch.as_tensor(bank["theta_norm"], dtype=torch.float32, device=device)
        self.ic = torch.as_tensor(bank["ic"], dtype=torch.float32, device=device)
        self.dtau = torch.as_tensor(bank["dtau"], dtype=torch.float32, device=device) if pde == "bl" else None
        if pde == "bl" and self.dtau.shape[1] != self.n_t - 1:
            raise ValueError("BL bank grid length does not match n_t")
        self.n_bank = len(self.theta)
        self.horizon = np.full(self.n_bank, self.n_t - 1, dtype=np.int64)
        if pde == "bl" and law == "godunov":
            fp = bl_max_wave_speed(bank["theta"][:, 0], bank["theta"][:, 1])
            self.fp = torch.as_tensor(fp, dtype=torch.float32, device=device)
            need = bl_godunov_substeps(bank["dtau"], fp[:, None], float(x[1] - x[0]))
            over = need > GODUNOV_MAX_SUB
            self.horizon = np.where(over.any(axis=1), over.argmax(axis=1), self.n_t - 1).astype(np.int64)
            if np.any(self.horizon < self.K):
                raise ValueError("some bank rows have a Godunov horizon shorter than K")
        self.pool = int(min(pool, max(self.batch, self.n_bank)))
        self.row = np.zeros(self.pool, dtype=np.int64)
        self.step = np.zeros(self.pool, dtype=np.int64)
        self.state = self.ic[:1].repeat(self.pool, 1, 1).clone()
        self.carry = torch.zeros(self.pool, 3, device=device)
        self.n_resets = 0
        self._reset(np.arange(self.pool))

    def _initial_carry(self, rows):
        ic = self.ic[rows]
        out = torch.zeros(len(rows), 3, device=self.device)
        if self.pde == "bl":
            out[:, 0] = bl_volume(ic, self.x)
        elif self.pde == "nls":
            out[:] = torch.stack(nls_reference_invariants(ic, self.theta[rows, 0], self.dx), dim=1)
        return out

    def _reset(self, ids):
        ids = np.asarray(ids)
        if len(ids) == 0:
            return
        rows = self.rng.integers(0, self.n_bank, size=len(ids))
        self.row[ids], self.step[ids] = rows, 0
        t_rows, t_ids = torch.as_tensor(rows, device=self.device), torch.as_tensor(ids, device=self.device)
        self.state[t_ids] = self.ic[t_rows]
        self.carry[t_ids] = self._initial_carry(t_rows)
        self.n_resets += len(ids)

    def _out_of_range(self, s, carry):
        flat = s.reshape(len(s), -1)
        bad = ~torch.isfinite(flat).all(dim=1)
        if self.pde in STATE_BOUND:
            bad |= flat.abs().amax(dim=1) > STATE_BOUND[self.pde]
        else:
            bad |= m.nls_norm(s, self.dx) > 10.0 * carry[:, 0]
        return bad.cpu().numpy()

    def window(self, model, rows, start_state, start_step, carry, K):
        th_n, th = self.theta_norm[rows], self.theta[rows]
        states, s = [start_state], start_state
        for _ in range(K):
            s = model(s, th_n)[0]
            states.append(s)
        if self.pde == "bl":
            idx = torch.as_tensor(start_step, device=self.device)[:, None] + torch.arange(K, device=self.device)
            dtau = torch.gather(self.dtau[rows], 1, idx)
            if self.law in ("local", "local_shape"):
                loss = bl_local_residuals(states, dtau, self.x, th[:, 0], th[:, 1]).abs().mean()
                if self.law == "local_shape":
                    loss = loss + self.shape_weight * bl_shape_violation(states).mean()
                return loss, states, carry
            if self.law == "godunov":
                hor = torch.as_tensor(self.horizon, device=self.device)[rows]
                fp = self.fp[rows]
                res, mask = [], []
                for k in range(1, len(states)):
                    ok = idx[:, k - 1] < hor
                    tgt = bl_godunov_step(states[k - 1], torch.where(ok, dtau[:, k - 1], torch.zeros_like(dtau[:, k - 1])),
                                          self.x, th[:, 0], th[:, 1], fp=fp)
                    res.append(torch.mean(torch.abs(states[k] - tgt), dim=(1, 2)))
                    mask.append(ok)
                res = torch.stack(res)
                mask = torch.stack(mask).to(res.dtype)
                return (res * mask).sum() / mask.sum().clamp_min(1.0), states, carry
            res, v_end = bl_balance_residuals(states, dtau, self.x, th[:, 0], th[:, 1], carry[:, 0])
            new_carry = carry.clone()
            new_carry[:, 0] = v_end
            return res.abs().mean(), states, new_carry
        if self.pde == "allen_cahn":
            loss = F.relu(ac_energy_increase(states, th[:, 0], th[:, 1], self.dx)).mean()
            if self.ac_odd:
                loss = loss + torch.stack([ac_odd_symmetry_violation(model, u, th_n) for u in states[:-1]]).mean()
            return loss, states, carry
        rn, rh = nls_invariant_residuals(states, th[:, 0], carry[:, 0], carry[:, 1], carry[:, 2], self.dx)
        return (rn ** 2 + rh ** 2).mean(), states, carry

    def loss(self, model):
        ids = self.rng.choice(self.pool, size=min(self.batch, self.pool), replace=False)
        rows = torch.as_tensor(self.row[ids], device=self.device)
        t_ids = torch.as_tensor(ids, device=self.device)
        loss, states, carry = self.window(model, rows, self.state[t_ids], self.step[ids], self.carry[t_ids], self.K)
        with torch.no_grad():
            last, carry = states[-1].detach(), carry.detach()
            self.state[t_ids], self.carry[t_ids] = last, carry
        self.step[ids] += self.K
        done = (self.step[ids] + self.K > self.horizon[self.row[ids]]) | self._out_of_range(last, carry)
        self._reset(ids[done])
        return loss

    @torch.no_grad()
    def validate(self, model, chunk=64):
        model.eval()
        total, n = 0.0, 0
        for i in range(0, self.n_bank, chunk):
            rows = torch.arange(i, min(i + chunk, self.n_bank), device=self.device)
            start = np.zeros(len(rows), dtype=np.int64)
            loss, _, _ = self.window(model, rows, self.ic[rows], start, self._initial_carry(rows), self.n_t - 1)
            total += float(loss) * len(rows)
            n += len(rows)
        return total / n
