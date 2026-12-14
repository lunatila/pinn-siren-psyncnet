import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bl_torch import cumulative_volume_torch
import generate_bl_datasets as gen


def _norm_lin(v, lo, hi):
    return (v - lo) / (hi - lo)


def axis_proximity_weights(M, n_w, kappa, bandwidth=0.5):
    assert bandwidth > 0, f"bandwidth must be > 0, got {bandwidth}"
    M = np.atleast_1d(np.asarray(M, dtype=np.float64))
    n_w = np.atleast_1d(np.asarray(n_w, dtype=np.float64))
    kappa = np.atleast_1d(np.asarray(kappa, dtype=np.float64))

    d_mob = np.sqrt(
        (_norm_lin(n_w, *gen.NW_RANGE) - _norm_lin(gen.NW_REF, *gen.NW_RANGE)) ** 2
        + (gen._log_norm(kappa, *gen.KAPPA_RANGE) - gen._log_norm(gen.KAPPA_REF, *gen.KAPPA_RANGE)) ** 2
    )
    d_corey = np.sqrt(
        (gen._log_norm(M, *gen.M_RANGE) - gen._log_norm(gen.M_REF, *gen.M_RANGE)) ** 2
        + (gen._log_norm(kappa, *gen.KAPPA_RANGE) - gen._log_norm(gen.KAPPA_REF, *gen.KAPPA_RANGE)) ** 2
    )
    d_perm = np.sqrt(
        (gen._log_norm(M, *gen.M_RANGE) - gen._log_norm(gen.M_REF, *gen.M_RANGE)) ** 2
        + (_norm_lin(n_w, *gen.NW_RANGE) - _norm_lin(gen.NW_REF, *gen.NW_RANGE)) ** 2
    )

    d = np.stack([d_mob, d_corey, d_perm], axis=-1)
    w = np.exp(-(d ** 2) / (2 * bandwidth ** 2))
    w = w / w.sum(axis=-1, keepdims=True)

    result = torch.tensor(w, dtype=torch.float32)
    return result[0] if result.shape[0] == 1 else result


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        self.scale = (1 / (in_channels * out_channels))
        self.weights_real = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, self.modes))
        self.weights_imag = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, self.modes))

    def compl_mul1d(self, input_fft, weights_real, weights_imag):
        real = torch.einsum("bix,iox->box", input_fft.real, weights_real) - \
               torch.einsum("bix,iox->box", input_fft.imag, weights_imag)
        imag = torch.einsum("bix,iox->box", input_fft.real, weights_imag) + \
               torch.einsum("bix,iox->box", input_fft.imag, weights_real)
        return torch.complex(real, imag)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x_ft.size(-1), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes] = self.compl_mul1d(
            x_ft[:, :, :self.modes],
            self.weights_real,
            self.weights_imag
        )
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x


class FNO1d(nn.Module):
    def __init__(self, modes=8, width=16, in_channels=2):
        super().__init__()
        self.fc0 = nn.Linear(in_channels, width)
        self.conv0 = SpectralConv1d(width, width, modes)
        self.conv1 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.w1 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        batchsize, _, length = x.shape
        x = x.permute(0, 2, 1)
        x = self.fc0(x)
        x = x.permute(0, 2, 1)
        x1 = self.conv0(x) + self.w0(x)
        x2 = self.conv1(F.relu(x1)) + self.w1(F.relu(x1))
        x = x2.permute(0, 2, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(-1)


class ExpertAttentionFusion(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, num_experts=3):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_experts = num_experts
        
        self.context_encoder = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, embed_dim, kernel_size=5, padding=2),
        )
        
        self.expert_encoder = nn.Linear(1, embed_dim)
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, S_n_batch, expert_outputs):
        B, C, N = S_n_batch.shape
        
        context = self.context_encoder(S_n_batch).permute(0, 2, 1)
        
        expert_flat = expert_outputs.permute(0, 2, 1).unsqueeze(-1)
        expert_encoded = self.expert_encoder(expert_flat)
        
        Q = context.reshape(B * N, 1, self.embed_dim)
        KV = expert_encoded.reshape(B * N, self.num_experts, self.embed_dim)
        
        attn_out, attn_weights = self.cross_attention(Q, KV, KV)
        
        attn_out = attn_out.reshape(B, N, self.embed_dim)
        attn_weights = attn_weights.reshape(B, N, self.num_experts)
        
        output = self.output_proj(attn_out).squeeze(-1)
        
        return output, attn_weights


def get_expert_outputs(S_n_batch, experts):
    sat_n = S_n_batch[:, 0, :]
    M_ch, nw_ch, kappa_ch = S_n_batch[:, 1, :], S_n_batch[:, 2, :], S_n_batch[:, 3, :]
    with torch.no_grad():
        y_mob = experts[0](torch.stack([sat_n, M_ch], dim=1))
        y_cor = experts[1](torch.stack([sat_n, nw_ch], dim=1))
        y_perm = experts[2](torch.stack([sat_n, kappa_ch], dim=1))
        expert_outputs = torch.stack([y_mob, y_cor, y_perm], dim=1)
    return expert_outputs


def get_expert_outputs_grad(S_n_batch, experts):
    sat_n = S_n_batch[:, 0, :]
    M_ch, nw_ch, kappa_ch = S_n_batch[:, 1, :], S_n_batch[:, 2, :], S_n_batch[:, 3, :]
    y_mob = experts[0](torch.stack([sat_n, M_ch], dim=1))
    y_cor = experts[1](torch.stack([sat_n, nw_ch], dim=1))
    y_perm = experts[2](torch.stack([sat_n, kappa_ch], dim=1))
    expert_outputs = torch.stack([y_mob, y_cor, y_perm], dim=1)
    return expert_outputs


def fusion_rollout_step_train(S_current, M_ch, nw_ch, kappa_ch, experts, model):
    case_input = torch.stack([S_current, M_ch, nw_ch, kappa_ch], dim=1)
    expert_outputs = get_expert_outputs_grad(case_input, experts)
    pred, _ = model(case_input, expert_outputs)
    return pred


ROWS_PER_CASE = 99
K_MAX = 6


def build_rollout_index_pool(split: np.ndarray, split_value: int) -> np.ndarray:
    all_indices = np.arange(split.shape[0])
    step_index = all_indices % ROWS_PER_CASE
    eligible = (split == split_value) & (step_index <= ROWS_PER_CASE - K_MAX)
    return all_indices[eligible]


def build_rollout_targets(targets: np.ndarray, idx: np.ndarray, K: int) -> torch.Tensor:
    idx = np.asarray(idx)
    assert idx.size == 0 or idx.max() + K - 1 < targets.shape[0], (
        f"idx contains a start index that reads past targets' end for K={K}"
    )
    gathered = np.stack([targets[i:i + K] for i in idx], axis=0)
    return torch.tensor(gathered, dtype=torch.float32)


def sample_rollout_batch(
    inputs: np.ndarray,
    targets: np.ndarray,
    split: np.ndarray,
    split_value: int,
    K: int,
    batch_size: int,
    rng: np.random.Generator,
):
    pool = build_rollout_index_pool(split, split_value)
    if pool.size == 0:
        raise ValueError(f"no eligible rollout start indices for split_value={split_value}")
    idx = rng.choice(pool, size=batch_size, replace=True)
    rollout_S = torch.tensor(inputs[idx, 0, :], dtype=torch.float32)
    rollout_M = torch.tensor(inputs[idx, 1, :], dtype=torch.float32)
    rollout_nw = torch.tensor(inputs[idx, 2, :], dtype=torch.float32)
    rollout_kappa = torch.tensor(inputs[idx, 3, :], dtype=torch.float32)
    rollout_targets = build_rollout_targets(targets, idx, K)
    return rollout_S, rollout_M, rollout_nw, rollout_kappa, rollout_targets


def w_mb_schedule(epoch, num_epochs, w_mb_start=0.0, w_mb_end=1.0):
    return w_mb_start + (w_mb_end - w_mb_start) * (epoch / max(num_epochs - 1, 1))


def _step_mse_and_mb(pred, true, x_grid):
    mse = torch.mean((pred - true) ** 2)
    mb = torch.mean(torch.abs(
        cumulative_volume_torch(pred, x_grid) - cumulative_volume_torch(true, x_grid)
    ))
    return mse, mb


def rollout_loss_components(S_batch, Y_batch, model, experts, rollout_batch, *, w2, w_mb, K, x_grid):
    expert_outputs = get_expert_outputs(S_batch, experts)
    pred, _ = model(S_batch, expert_outputs)
    one_step_mse, one_step_mb = _step_mse_and_mb(pred, Y_batch, x_grid)

    if rollout_batch is None:
        if w2 != 0.0:
            raise ValueError(
                "rollout_batch is None but w2 != 0.0 -- rollout term requested "
                "with no batch to compute it from"
            )
        rollout_mse = torch.zeros((), device=one_step_mse.device, dtype=one_step_mse.dtype)
        rollout_mb = torch.zeros((), device=one_step_mse.device, dtype=one_step_mse.dtype)
    elif w2 == 0.0:
        rollout_mse = torch.zeros((), device=one_step_mse.device, dtype=one_step_mse.dtype)
        rollout_mb = torch.zeros((), device=one_step_mse.device, dtype=one_step_mse.dtype)
    else:
        assert K >= 1, "K must be >= 1 when rollout term is enabled (w2 != 0)"
        rollout_S, rollout_M, rollout_nw, rollout_kappa, rollout_targets = rollout_batch
        S_current = rollout_S
        step_mses, step_mbs = [], []
        for k in range(K):
            S_current = fusion_rollout_step_train(S_current, rollout_M, rollout_nw, rollout_kappa, experts, model)
            true_k = rollout_targets[:, k, :]
            step_mse, step_mb = _step_mse_and_mb(S_current, true_k, x_grid)
            step_mses.append(step_mse)
            step_mbs.append(step_mb)
        rollout_mse = torch.stack(step_mses).mean()
        rollout_mb = torch.stack(step_mbs).mean()

    total = one_step_mse + w_mb * one_step_mb + w2 * (rollout_mse + w_mb * rollout_mb)
    return {
        "one_step_mse": one_step_mse, "one_step_mb": one_step_mb,
        "rollout_mse": rollout_mse, "rollout_mb": rollout_mb, "total": total,
    }


def distillation_rollout_loss(model, experts, M_batch, n_w_batch, kappa_batch,
                               weights_batch, K, w_mb, x_grid, warmup_steps):
    dev = next(model.parameters()).device
    B = len(M_batch)
    NX = len(x_grid)

    M_norm = np.array([gen._log_norm(m, *gen.M_RANGE) for m in M_batch], dtype=np.float32)
    nw_norm = np.array([(w - gen.NW_RANGE[0]) / (gen.NW_RANGE[1] - gen.NW_RANGE[0]) for w in n_w_batch], dtype=np.float32)
    kappa_norm = np.array([gen._log_norm(k, *gen.KAPPA_RANGE) for k in kappa_batch], dtype=np.float32)

    M_ch = torch.tensor(M_norm, device=dev).unsqueeze(1).expand(B, NX)
    nw_ch = torch.tensor(nw_norm, device=dev).unsqueeze(1).expand(B, NX)
    kappa_ch = torch.tensor(kappa_norm, device=dev).unsqueeze(1).expand(B, NX)
    weights_batch = weights_batch.to(dev)

    S_current = torch.full((B, NX), gen.bl.S_WC, device=dev, dtype=torch.float32)

    with torch.no_grad():
        for _ in range(warmup_steps):
            case_input = torch.stack([S_current, M_ch, nw_ch, kappa_ch], dim=1)
            expert_outputs = get_expert_outputs(case_input, experts)
            S_current, _ = model(case_input, expert_outputs)

    total_mse = torch.zeros((), device=dev)
    total_mb = torch.zeros((), device=dev)
    for _ in range(K):
        case_input = torch.stack([S_current, M_ch, nw_ch, kappa_ch], dim=1)

        student_expert_outputs = get_expert_outputs_grad(case_input, experts)
        pred, _ = model(case_input, student_expert_outputs)

        pred_pseudo = (student_expert_outputs.detach() * weights_batch.unsqueeze(-1)).sum(dim=1)

        mse_step = torch.mean((pred - pred_pseudo) ** 2)
        mb_step = torch.mean(torch.abs(
            cumulative_volume_torch(pred, x_grid) - cumulative_volume_torch(pred_pseudo, x_grid)
        ))
        total_mse = total_mse + mse_step
        total_mb = total_mb + mb_step

        S_current = pred

    mse = total_mse / K
    mb = total_mb / K
    return {"mse": mse, "mb": mb, "total": mse + w_mb * mb}

