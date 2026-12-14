import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion_model_utils import SpectralConv1d, w_mb_schedule



class MultiChannelFNO1d(nn.Module):

    def __init__(self, modes=10, width=64, in_channels=2, out_channels=1, residual=False):
        super().__init__()
        self.out_channels, self.residual = out_channels, residual
        self.fc0 = nn.Linear(in_channels, width)
        self.conv0 = SpectralConv1d(width, width, modes)
        self.conv1 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.w1 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, out_channels)

    def forward(self, x):
        h = self.fc0(x.permute(0, 2, 1)).permute(0, 2, 1)
        h1 = self.conv0(h) + self.w0(h)
        h2 = self.conv1(F.relu(h1)) + self.w1(F.relu(h1))
        out = self.fc2(F.relu(self.fc1(h2.permute(0, 2, 1)))).permute(0, 2, 1)
        return out + x[:, :self.out_channels] if self.residual else out


class MultiChannelAttentionFusion(nn.Module):

    def __init__(self, state_channels=1, num_experts=2, embed_dim=64, num_heads=4, padding_mode="circular"):
        super().__init__()
        self.C, self.P, self.d = state_channels, num_experts, embed_dim
        conv = dict(kernel_size=5, padding=2, padding_mode=padding_mode)
        self.context_encoder = nn.Sequential(
            nn.Conv1d(state_channels + num_experts, 32, **conv), nn.ReLU(), nn.Conv1d(32, embed_dim, **conv))
        self.expert_encoder = nn.Linear(state_channels, embed_dim)
        self.cross_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.output_proj = nn.Sequential(nn.Linear(embed_dim, 32), nn.ReLU(), nn.Linear(32, state_channels))

    def forward(self, context, expert_outputs):
        B, _, N = context.shape
        q = self.context_encoder(context).permute(0, 2, 1).reshape(B * N, 1, self.d)
        kv = self.expert_encoder(expert_outputs.permute(0, 3, 1, 2)).reshape(B * N, self.P, self.d)
        att, w = self.cross_attention(q, kv, kv)
        out = self.output_proj(att.reshape(B, N, self.d)).permute(0, 2, 1)
        return out, w.reshape(B, N, self.P)


def _theta_channels(theta_norm, n):
    return theta_norm[:, :, None].expand(-1, -1, n)


class PSyncNet(nn.Module):

    def __init__(self, experts, fusion, residual=False):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.fusion = fusion
        self.residual = residual

    def freeze_experts(self):
        for e in self.experts:
            e.eval()
            for p in e.parameters():
                p.requires_grad_(False)
        return self

    def train(self, mode=True):
        super().train(mode)
        for e in self.experts:
            e.eval()
        return self

    def expert_outputs(self, state, theta_norm):
        n = state.shape[-1]
        return torch.stack([e(torch.cat([state, theta_norm[:, p:p + 1, None].expand(-1, 1, n)], dim=1))
                            for p, e in enumerate(self.experts)], dim=1)

    def forward(self, state, theta_norm):
        ctx = torch.cat([state, _theta_channels(theta_norm, state.shape[-1])], dim=1)
        y = self.expert_outputs(state, theta_norm)
        if not self.residual:
            return self.fusion(ctx, y)
        inc, w = self.fusion(ctx, y - state[:, None])
        return state + inc, w


class ExpertStep(nn.Module):

    def __init__(self, fno, index):
        super().__init__()
        self.fno, self.index = fno, index

    def forward(self, state, theta_norm):
        n = state.shape[-1]
        th = theta_norm[:, self.index:self.index + 1, None].expand(-1, 1, n)
        return self.fno(torch.cat([state, th], dim=1)), None


class MeanExperts(nn.Module):

    def __init__(self, experts):
        super().__init__()
        self.experts = nn.ModuleList(experts)

    def forward(self, state, theta_norm):
        n = state.shape[-1]
        y = torch.stack([e(torch.cat([state, theta_norm[:, p:p + 1, None].expand(-1, 1, n)], dim=1))
                         for p, e in enumerate(self.experts)], dim=1)
        return y.mean(dim=1), None


class ConditionedFNO(nn.Module):

    def __init__(self, fno):
        super().__init__()
        self.fno = fno

    def forward(self, state, theta_norm):
        return self.fno(torch.cat([state, _theta_channels(theta_norm, state.shape[-1])], dim=1)), None


def fno_param_count(width, in_channels, out_channels, modes=10):
    w = width
    return (in_channels * w + w) + 2 * (2 * w * w * modes) + 2 * (w * w + w) + (w * 64 + 64) + (64 * out_channels + out_channels)


def matched_width(target, in_channels, out_channels, modes=10):
    return min(range(8, 512), key=lambda w: abs(fno_param_count(w, in_channels, out_channels, modes) - target))



def nls_norm(h, dx):
    return torch.sum(h[:, 0] ** 2 + h[:, 1] ** 2, dim=-1) * dx


def gl_energy(u, eps, lam, dx):
    v = u[:, 0]
    n = v.shape[-1]
    k = 2.0 * np.pi * torch.fft.rfftfreq(n, d=dx).to(device=v.device, dtype=v.dtype)
    ux = torch.fft.irfft(1j * k * torch.fft.rfft(v, dim=-1), n=n, dim=-1)
    dens = 0.5 * eps[:, None] ** 2 * ux ** 2 + 0.25 * lam[:, None] * (v ** 2 - 1.0) ** 2
    return torch.sum(dens, dim=-1) * dx


class NLSNormViolation:

    def __init__(self, dx, squared=True):
        self.dx, self.squared = dx, squared
        self.name = "squared relative L2-norm deviation" if squared else "relative L2-norm deviation"

    def __call__(self, pred, prev, target, theta_phys):
        n_ref = nls_norm(target, self.dx)
        r = (nls_norm(pred, self.dx) - n_ref) / n_ref
        return torch.mean(r ** 2) if self.squared else torch.mean(torch.abs(r))


class AllenCahnDissipation:
    name = "energy-dissipation violation"

    def __init__(self, dx):
        self.dx = dx

    def __call__(self, pred, prev, target, theta_phys):
        eps, lam = theta_phys[:, 0], theta_phys[:, 1]
        inc = gl_energy(pred, eps, lam, self.dx) - gl_energy(prev, eps, lam, self.dx)
        return torch.mean(F.relu(inc) / lam)



def rollout_starts(cases, n_t, K):
    s = np.arange(n_t - K)
    return np.stack([np.repeat(np.asarray(cases), len(s)), np.tile(s, len(cases))], axis=1)


def one_step_pairs(cases, n_t):
    return rollout_starts(cases, n_t, 1)


def psyncnet_loss(model, U, TH, PHYS, one_idx, roll_idx, invariant, *, w_inv, w2, K):
    c, s = one_idx
    prev, target = U[c, s], U[c, s + 1]
    pred = model(prev, TH[c])[0]
    mse = torch.mean((pred - target) ** 2)
    inv = invariant(pred, prev, target, PHYS[c]) if invariant is not None else torch.zeros_like(mse)
    roll_mse, roll_inv = torch.zeros_like(mse), torch.zeros_like(mse)
    if w2 != 0.0:
        if roll_idx is None:
            raise ValueError("w2 != 0 requires a rollout batch")
        rc, rs = roll_idx
        state, th, phys = U[rc, rs], TH[rc], PHYS[rc]
        mses, invs = [], []
        for k in range(K):
            nxt = model(state, th)[0]
            tgt = U[rc, rs + k + 1]
            mses.append(torch.mean((nxt - tgt) ** 2))
            invs.append(invariant(nxt, state, tgt, phys) if invariant is not None else torch.zeros_like(mse))
            state = nxt
        roll_mse, roll_inv = torch.stack(mses).mean(), torch.stack(invs).mean()
    total = mse + w_inv * inv + w2 * (roll_mse + w_inv * roll_inv)
    return {"total": total, "mse": mse, "inv": inv, "roll_mse": roll_mse, "roll_inv": roll_inv}


@torch.no_grad()
def rollout(model, u0, theta_norm, n_steps):
    out, state = [u0], u0
    for _ in range(n_steps):
        state = model(state, theta_norm)[0]
        out.append(state)
    return torch.stack(out, dim=1)
