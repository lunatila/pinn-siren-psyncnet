import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import bl_solver as bl
import generate_bl_datasets as gen

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BREAKTHROUGH_MARGIN = 1.1


def compute_table3_metrics(model, experts, test_loader, get_expert_outputs):
    model.eval()
    mse_fusion, mse_mob, mse_cor, mse_perm = 0.0, 0.0, 0.0, 0.0
    sum_attn = torch.zeros(3, device=device)
    sum_attn_std = torch.zeros(3, device=device)
    n_points = 0
    with torch.no_grad():
        for S_n, Y in test_loader:
            S_n, Y = S_n.to(device), Y.to(device)
            expert_outputs = get_expert_outputs(S_n, experts)
            pred, attn = model(S_n, expert_outputs)
            mse_fusion += F.mse_loss(pred, Y, reduction="sum").item()
            mse_mob += F.mse_loss(expert_outputs[:, 0], Y, reduction="sum").item()
            mse_cor += F.mse_loss(expert_outputs[:, 1], Y, reduction="sum").item()
            mse_perm += F.mse_loss(expert_outputs[:, 2], Y, reduction="sum").item()
            sum_attn += attn.mean(dim=(0, 1))
            sum_attn_std += attn.std(dim=1).mean(dim=0)
            n_points += S_n.shape[0] * S_n.shape[2]
    n_batches = len(test_loader)
    rows = {
        "Attention Fusion": (mse_fusion / n_points, None, None),
        "Melody-Mobility": (mse_mob / n_points, (sum_attn[0] / n_batches).item(), (sum_attn_std[0] / n_batches).item()),
        "Melody-Corey": (mse_cor / n_points, (sum_attn[1] / n_batches).item(), (sum_attn_std[1] / n_batches).item()),
        "Melody-Perm": (mse_perm / n_points, (sum_attn[2] / n_batches).item(), (sum_attn_std[2] / n_batches).item()),
    }
    return rows


def compute_fixed_weight_ablation_metrics(experts, test_loader, get_expert_outputs, weights=(1/3, 1/3, 1/3)):
    w = torch.tensor(weights, device=device, dtype=torch.float32).view(1, 3, 1)
    mse_sum = 0.0
    n_points = 0
    front_errors = []
    shock_cache = {}

    def threshold_for(M_val, nw_val):
        key = (round(M_val, 4), round(nw_val, 4))
        if key not in shock_cache:
            S_f, _ = bl.welge_shock(M_val, nw_val)
            shock_cache[key] = bl.default_front_threshold(S_f)
        return shock_cache[key]

    with torch.no_grad():
        for S_n, Y in test_loader:
            S_n_dev, Y_dev = S_n.to(device), Y.to(device)
            expert_outputs = get_expert_outputs(S_n_dev, experts)
            pred = (expert_outputs * w).sum(dim=1)
            mse_sum += F.mse_loss(pred, Y_dev, reduction="sum").item()
            n_points += S_n_dev.shape[0] * S_n_dev.shape[2]

            pred_np = pred.cpu().numpy()
            true_np = Y.numpy()
            M_batch = [_invert_log_norm(v, *gen.M_RANGE) for v in S_n[:, 1, 0].numpy()]
            nw_batch = [_invert_lin_norm(v, *gen.NW_RANGE) for v in S_n[:, 2, 0].numpy()]
            for i in range(pred_np.shape[0]):
                thr = threshold_for(M_batch[i], nw_batch[i])
                fp_pred = bl.front_position(pred_np[i], gen.X_GRID, thr)
                fp_true = bl.front_position(true_np[i], gen.X_GRID, thr)
                front_errors.append(abs(fp_pred - fp_true))

    return {
        "mse": mse_sum / n_points,
        "front_position_error_mean": float(np.mean(front_errors)),
        "front_position_error_std": float(np.std(front_errors)),
        "n_samples": len(front_errors),
    }


def plot_case_panel(model, experts, get_expert_outputs, case_inputs, case_target,
                     param_label, out_path, x_grid=None):
    if x_grid is None:
        x_grid = np.linspace(0, 1, case_inputs.shape[-1])
    model.eval()
    with torch.no_grad():
        S_n = torch.tensor(case_inputs, dtype=torch.float32).unsqueeze(0).to(device)
        expert_outputs = get_expert_outputs(S_n, experts)
        pred, attn = model(S_n, expert_outputs)
    pred_np = pred[0].cpu().numpy()
    attn_np = attn[0].cpu().numpy()
    expert_np = expert_outputs[0].cpu().numpy()

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1 = axes[0]
    ax1.plot(x_grid, pred_np, label="Attention Fusion", color="blue", linewidth=2)
    ax1.plot(x_grid, expert_np[0], "--", label="Melody-Mobility", color="green", alpha=0.7)
    ax1.plot(x_grid, expert_np[1], "-.", label="Melody-Corey", color="orange", alpha=0.7)
    ax1.plot(x_grid, expert_np[2], ":", label="Melody-Perm", color="purple", alpha=0.7)
    ax1.plot(x_grid, case_target, label="Analytical BL reference", color="red", linewidth=2)
    ax1.set_ylabel("Water saturation $S_w$"); ax1.set_ylim([0, 1])
    ax1.legend(loc="upper right"); ax1.set_title(param_label); ax1.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.fill_between(x_grid, 0, attn_np[:, 0], alpha=0.5, label="Mobility", color="green")
    ax2.fill_between(x_grid, attn_np[:, 0], attn_np[:, 0] + attn_np[:, 1], alpha=0.5, label="Corey", color="orange")
    ax2.fill_between(x_grid, attn_np[:, 0] + attn_np[:, 1], 1, alpha=0.5, label="Permeability", color="purple")
    ax2.set_xlabel("Dimensionless position (x)"); ax2.set_ylabel("Attention weights")
    ax2.set_ylim([0, 1]); ax2.legend(loc="upper right"); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)


def _invert_log_norm(y, lo, hi):
    return float(np.exp(y * (np.log(hi) - np.log(lo)) + np.log(lo)))


def _invert_lin_norm(y, lo, hi):
    return float(y * (hi - lo) + lo)


def compute_front_and_mass_balance_metrics(model, experts, test_loader, get_expert_outputs):
    model.eval()
    front_errors, vol_errors_abs, vol_errors_rel = [], [], []
    shock_cache = {}

    def threshold_for(M_val, nw_val):
        key = (round(M_val, 4), round(nw_val, 4))
        if key not in shock_cache:
            S_f, _ = bl.welge_shock(M_val, nw_val)
            shock_cache[key] = bl.default_front_threshold(S_f)
        return shock_cache[key]

    with torch.no_grad():
        for S_n, Y in test_loader:
            S_n_dev = S_n.to(device)
            expert_outputs = get_expert_outputs(S_n_dev, experts)
            pred, _ = model(S_n_dev, expert_outputs)
            pred_np = pred.cpu().numpy()
            true_np = Y.numpy()

            M_batch = [_invert_log_norm(v, *gen.M_RANGE) for v in S_n[:, 1, 0].numpy()]
            nw_batch = [_invert_lin_norm(v, *gen.NW_RANGE) for v in S_n[:, 2, 0].numpy()]

            for i in range(pred_np.shape[0]):
                thr = threshold_for(M_batch[i], nw_batch[i])
                fp_pred = bl.front_position(pred_np[i], gen.X_GRID, thr)
                fp_true = bl.front_position(true_np[i], gen.X_GRID, thr)
                front_errors.append(abs(fp_pred - fp_true))

                v_pred = bl.cumulative_volume(pred_np[i], gen.X_GRID)
                v_true = bl.cumulative_volume(true_np[i], gen.X_GRID)
                vol_errors_abs.append(abs(v_pred - v_true))
                vol_errors_rel.append(abs(v_pred - v_true) / max(v_true, 1e-8))

    return {
        "front_position_error_mean": float(np.mean(front_errors)),
        "front_position_error_std": float(np.std(front_errors)),
        "mass_balance_abs_error_mean": float(np.mean(vol_errors_abs)),
        "mass_balance_abs_error_std": float(np.std(vol_errors_abs)),
        "mass_balance_rel_error_mean": float(np.mean(vol_errors_rel)),
        "mass_balance_rel_error_std": float(np.std(vol_errors_rel)),
        "n_samples": len(front_errors),
    }


def rollout_case(model, experts, get_expert_outputs, M, n_w, kappa, predict_fn=None):
    trained_taus = gen.case_tau_grid(M, n_w, kappa)
    tau_max_trained = float(trained_taus[-1])

    S_f, sigma = bl.welge_shock(M, n_w)
    threshold = bl.default_front_threshold(S_f)
    tau_bt = 1.0 / sigma
    tau_stop = max(BREAKTHROUGH_MARGIN * tau_bt, tau_max_trained)

    dtau = trained_taus[-1] - trained_taus[-2]
    assert dtau > 0, (
        f"rollout_case: non-positive tau step from case_tau_grid (dtau={dtau}) "
        f"for (M={M}, n_w={n_w}, kappa={kappa}) -- the while loop below would "
        "extend forever. This indicates case_tau_grid returned a non-monotonic "
        "or flat tau grid; check its G-target resolution for this case."
    )
    taus = list(trained_taus)
    while taus[-1] < tau_stop:
        taus.append(taus[-1] + dtau)
    taus = np.array(taus)

    shock = (S_f, sigma)
    S_current = bl.self_similar_profile(gen.X_GRID, taus[0], M, n_w, shock=shock)

    M_ch = np.full(gen.NX, gen._log_norm(M, *gen.M_RANGE), dtype=np.float32)
    nw_ch = np.full(gen.NX, (n_w - gen.NW_RANGE[0]) / (gen.NW_RANGE[1] - gen.NW_RANGE[0]), dtype=np.float32)
    kappa_ch = np.full(gen.NX, gen._log_norm(kappa, *gen.KAPPA_RANGE), dtype=np.float32)

    pred_profiles = [S_current]
    if predict_fn is None:
        model.eval()
    with torch.no_grad():
        for _ in range(len(taus) - 1):
            case_input = np.stack([S_current.astype(np.float32), M_ch, nw_ch, kappa_ch])
            S_n_batch = torch.tensor(case_input, dtype=torch.float32).unsqueeze(0).to(device)
            if predict_fn is not None:
                pred = predict_fn(S_n_batch)
            else:
                expert_outputs = get_expert_outputs(S_n_batch, experts)
                pred, _ = model(S_n_batch, expert_outputs)
            S_current = pred[0].cpu().numpy()
            pred_profiles.append(S_current)

    pred_front = np.array([bl.front_position(S, gen.X_GRID, threshold) for S in pred_profiles])
    true_front = np.minimum(sigma * taus, 1.0)

    true_profiles = [pred_profiles[0]] + [
        bl.self_similar_profile(gen.X_GRID, t, M, n_w, shock=shock) for t in taus[1:]
    ]
    pred_volume = np.array([bl.cumulative_volume(S, gen.X_GRID) for S in pred_profiles])
    true_volume = np.array([bl.cumulative_volume(S, gen.X_GRID) for S in true_profiles])
    volume_abs_error = np.abs(pred_volume - true_volume)

    return {
        "taus": taus,
        "pred_front": pred_front,
        "true_front": true_front,
        "volume_abs_error": volume_abs_error,
        "tau_max_trained": tau_max_trained,
        "tau_bt": tau_bt,
        "threshold": threshold,
    }


def _interpolate_breakthrough_tau(taus, pred_front):
    above = pred_front >= 1.0
    detected = bool(above.any())
    if above.any() and not above.all():
        i = np.argmax(above)
        if i == 0:
            return float(taus[0]), detected
        t0, t1 = taus[i - 1], taus[i]
        f0, f1 = pred_front[i - 1], pred_front[i]
        frac = (1.0 - f0) / (f1 - f0) if f1 != f0 else 0.0
        return float(t0 + frac * (t1 - t0)), detected
    elif above.all():
        return float(taus[0]), detected
    else:
        return float(taus[-1]), detected


def compute_breakthrough_metrics(model, experts, get_expert_outputs, test_params, predict_fn=None):
    rows = []
    for M, n_w, kappa in test_params:
        try:
            result = rollout_case(model, experts, get_expert_outputs, float(M), float(n_w), float(kappa),
                                   predict_fn=predict_fn)
        except Exception as e:
            print(f"compute_breakthrough_metrics: skipping case (M={M}, n_w={n_w}, kappa={kappa}) "
                  f"-- rollout_case raised {type(e).__name__}: {e}")
            continue

        taus, pred_front, true_front = result["taus"], result["pred_front"], result["true_front"]
        tau_bt, tau_max_trained = result["tau_bt"], result["tau_max_trained"]

        tau_bt_pred, breakthrough_detected = _interpolate_breakthrough_tau(taus, pred_front)

        bt_rel_error = abs(tau_bt_pred - tau_bt) / tau_bt
        front_abs_error = np.abs(pred_front - true_front)
        volume_abs_error = result["volume_abs_error"]

        trained_mask = taus <= tau_max_trained
        extrap_mask = taus > tau_max_trained

        rows.append({
            "M": float(M), "n_w": float(n_w), "kappa": float(kappa),
            "tau_bt_true": tau_bt, "tau_bt_pred": tau_bt_pred,
            "breakthrough_rel_error": bt_rel_error,
            "breakthrough_detected": breakthrough_detected,
            "in_distribution": tau_bt <= tau_max_trained,
            "front_error_trained_segment_mean": float(np.mean(front_abs_error[trained_mask])),
            "front_error_extrapolated_segment_mean": (
                float(np.mean(front_abs_error[extrap_mask])) if np.any(extrap_mask) else None
            ),
            "mass_balance_error_trained_segment_mean": float(np.mean(volume_abs_error[trained_mask])),
            "mass_balance_error_extrapolated_segment_mean": (
                float(np.mean(volume_abs_error[extrap_mask])) if np.any(extrap_mask) else None
            ),
        })

    in_dist = [r for r in rows if r["in_distribution"]]
    extrap = [r for r in rows if not r["in_distribution"]]

    def _agg(group, key):
        vals = [r[key] for r in group if r[key] is not None]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

    def _agg_detected(group, key):
        vals = [r[key] for r in group if r["breakthrough_detected"]]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

    summary = {
        "n_cases_total": len(rows),
        "n_cases_breakthrough_in_distribution": len(in_dist),
        "n_cases_breakthrough_extrapolated": len(extrap),
        "n_detected_in_distribution": sum(1 for r in in_dist if r["breakthrough_detected"]),
        "n_detected_extrapolated": sum(1 for r in extrap if r["breakthrough_detected"]),
        "breakthrough_rel_error_in_distribution": _agg_detected(in_dist, "breakthrough_rel_error"),
        "breakthrough_rel_error_extrapolated": _agg_detected(extrap, "breakthrough_rel_error"),
        "mass_balance_error_in_dist_segment": _agg(rows, "mass_balance_error_trained_segment_mean"),
        "mass_balance_error_extrap_segment": _agg(rows, "mass_balance_error_extrapolated_segment_mean"),
    }
    return summary, rows


def plot_front_position_vs_tau(model, experts, get_expert_outputs, M, n_w, kappa, out_path, param_label):
    result = rollout_case(model, experts, get_expert_outputs, M, n_w, kappa)
    taus, pred_front, true_front = result["taus"], result["pred_front"], result["true_front"]
    tau_bt, tau_max_trained = result["tau_bt"], result["tau_max_trained"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(taus, true_front, label="Analytical (exact)", color="red", linewidth=2)
    ax.plot(taus, pred_front, label="PSyncNet v2 (rollout)", color="blue", linewidth=2)
    ax.axvline(tau_bt, color="red", linestyle="--", alpha=0.6, label=r"True breakthrough $\tau_{bt}$")
    ax.axvline(tau_max_trained, color="gray", linestyle=":", alpha=0.6, label="End of trained range")
    ax.set_xlabel(r"Similarity time $\tau$")
    ax.set_ylabel("Front position (x)")
    ax.set_ylim([0, 1.05])
    ax.set_title(param_label)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def build_illustrative_case(M, n_w, kappa, t_index_frac=0.6, illustrative_front_hi=0.90):
    tau_lo, tau_hi = gen.tau_bounds(M, n_w, front_hi=illustrative_front_hi)
    taus = np.linspace(tau_lo, tau_hi, gen.N_TAU_STEPS)
    t_idx = int(t_index_frac * (len(taus) - 1))
    shock = bl.welge_shock(M, n_w)
    S_n = bl.self_similar_profile(gen.X_GRID, taus[t_idx], M, n_w, shock=shock)
    S_next = bl.self_similar_profile(gen.X_GRID, taus[t_idx + 1], M, n_w, shock=shock)
    M_ch = np.full(gen.NX, gen._log_norm(M, *gen.M_RANGE), dtype=np.float32)
    nw_ch = np.full(gen.NX, (n_w - gen.NW_RANGE[0]) / (gen.NW_RANGE[1] - gen.NW_RANGE[0]), dtype=np.float32)
    kappa_ch = np.full(gen.NX, gen._log_norm(kappa, *gen.KAPPA_RANGE), dtype=np.float32)
    case_input = np.stack([S_n.astype(np.float32), M_ch, nw_ch, kappa_ch])
    return case_input, S_next.astype(np.float32), taus[t_idx], shock


def detect_shock_from_attention(attn, x_grid, edge_margin=8, peak_frac=0.6):
    n = attn.shape[0]
    if n <= 2 * edge_margin:
        raise ValueError(f"edge_margin={edge_margin} too large for a grid of size {n}")
    d_attn = np.gradient(attn, x_grid, axis=0)
    grad_mag = np.linalg.norm(d_attn, axis=1)
    grad_mag_search = grad_mag.copy()
    grad_mag_search[:edge_margin] = -np.inf
    grad_mag_search[-edge_margin:] = -np.inf
    thresh = peak_frac * grad_mag_search.max()
    idx = int(np.argmax(grad_mag_search >= thresh))
    return float(x_grid[idx])


def compute_attention_shock_detection_table(model, experts, get_expert_outputs, test_params,
                                             t_index_fracs=(0.3, 0.45, 0.6, 0.75),
                                             illustrative_front_hi=0.90, edge_margin=8, peak_frac=0.6):
    model.eval()
    x_grid = gen.X_GRID
    dx = x_grid[1] - x_grid[0]
    rows = []
    for t_index_frac in t_index_fracs:
        errors = []
        front_position = None
        for M, n_w, kappa in test_params:
            case_input, _, tau_snapshot, (S_f, sigma) = build_illustrative_case(
                M, n_w, kappa, t_index_frac=t_index_frac, illustrative_front_hi=illustrative_front_hi)
            x_true = min(sigma * tau_snapshot, 1.0)
            if x_true >= 1.0 - 2 * dx:
                continue
            front_position = x_true
            with torch.no_grad():
                S_n = torch.tensor(case_input, dtype=torch.float32).unsqueeze(0).to(device)
                expert_outputs = get_expert_outputs(S_n, experts)
                _, attn = model(S_n, expert_outputs)
            attn_np = attn[0].cpu().numpy()
            x_hat = detect_shock_from_attention(attn_np, x_grid, edge_margin=edge_margin, peak_frac=peak_frac)
            errors.append(abs(x_hat - x_true))
        errors = np.array(errors)
        rows.append({
            "t_index_frac": t_index_frac,
            "front_position": front_position,
            "n_cases": len(errors),
            "mean_abs_error": float(errors.mean()) if len(errors) else float("nan"),
            "median_abs_error": float(np.median(errors)) if len(errors) else float("nan"),
            "max_abs_error": float(errors.max()) if len(errors) else float("nan"),
            "frac_within_2_cells": float(np.mean(errors <= 2 * dx)) if len(errors) else float("nan"),
        })
    return rows


def plot_attention_shock_detection_examples(model, experts, get_expert_outputs, M, n_w, kappa,
                                             t_index_fracs, out_path,
                                             illustrative_front_hi=0.90, edge_margin=8, peak_frac=0.6):
    model.eval()
    x_grid = gen.X_GRID
    n_rows = len(t_index_fracs)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, t_index_frac in enumerate(t_index_fracs):
        case_input, case_target, tau_snapshot, (S_f, sigma) = build_illustrative_case(
            M, n_w, kappa, t_index_frac=t_index_frac, illustrative_front_hi=illustrative_front_hi)
        x_true = min(sigma * tau_snapshot, 1.0)
        with torch.no_grad():
            S_n = torch.tensor(case_input, dtype=torch.float32).unsqueeze(0).to(device)
            expert_outputs = get_expert_outputs(S_n, experts)
            pred, attn = model(S_n, expert_outputs)
        pred_np = pred[0].cpu().numpy()
        attn_np = attn[0].cpu().numpy()
        x_hat = detect_shock_from_attention(attn_np, x_grid, edge_margin=edge_margin, peak_frac=peak_frac)

        d_attn = np.gradient(attn_np, x_grid, axis=0)
        grad_mag = np.linalg.norm(d_attn, axis=1)

        ax1, ax2 = axes[row]
        ax1.plot(x_grid, pred_np, color="blue", linewidth=2, label="Attention Fusion (pred)")
        ax1.plot(x_grid, case_target, color="red", linewidth=2, label="Analytical BL reference")
        ax1.axvline(x_true, color="black", linestyle="--", alpha=0.6, label=f"True shock x={x_true:.3f}")
        ax1.set_ylim([0, 1]); ax1.set_ylabel("$S_w$")
        ax1.set_title(f"Target front $\\approx${x_true:.2f}: saturation profile")
        ax1.legend(loc="upper right", fontsize=8); ax1.grid(alpha=0.3)

        ax2.plot(x_grid, grad_mag, color="green", linewidth=1.5, label=r"$||d\alpha/dx||$")
        ax2.axvline(x_true, color="black", linestyle="--", alpha=0.6, label=f"True shock x={x_true:.3f}")
        ax2.axvline(x_hat, color="green", linestyle=":", alpha=0.9,
                    label=f"Detected x={x_hat:.3f} (err={abs(x_hat - x_true):.4f})")
        ax2.set_ylabel(r"$||d\alpha/dx||$")
        ax2.set_title(f"Target front $\\approx${x_true:.2f}: attention-weight gradient magnitude")
        ax2.legend(loc="upper right", fontsize=8); ax2.grid(alpha=0.3)

        if row == n_rows - 1:
            ax1.set_xlabel("Dimensionless position (x)")
            ax2.set_xlabel("Dimensionless position (x)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
