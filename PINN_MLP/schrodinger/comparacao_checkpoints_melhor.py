import os
import argparse
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adabelief_pytorch import AdaBelief

_ap = argparse.ArgumentParser(
    description="Evolução de |h| ao longo do treinamento da PINN de Schrödinger (depth=6, width=100, "
                "N_f = 10000). Sem argumentos, usa a semente do artigo (1234).")
_ap.add_argument("--seed", type=int, default=1234,
                 help="semente (pontos de treino e inicialização da rede); padrão: 1234")
_ap.add_argument("--saida", default=None,
                 help="pasta de saída; padrão: resultados_arquitetura/seed_<semente>/ ao lado deste arquivo")
ARGS = _ap.parse_args()

from estudo_arquitetura import (PINN_Schrodinger, compute_loss, eval_errors, device, SEED,
                                N_ADABELIEF, MAX_ITER_LBFGS, OUT_DIR, x_ref, t_ref, Axt)
assert SEED == ARGS.seed, "estudo_arquitetura.py não leu a mesma semente da linha de comando"

BEST_DEPTH, BEST_WIDTH = 6, 100
CKPT_EVERY_AB    = 500
CKPT_EVERY_LBFGS = 1000
TIMES = [0.59, 0.79, 0.98]

CKPT_DIR = os.path.join(OUT_DIR, "checkpoints_melhor_d6_w100")
FIG_DIR  = os.path.join(OUT_DIR, "figs_high_quality")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
print(f"Dispositivo: {device} | semente: {SEED} | saída: {OUT_DIR}", flush=True)


torch.manual_seed(SEED)
np.random.seed(SEED)
model = PINN_Schrodinger(width=BEST_WIDTH, depth=BEST_DEPTH).to(device)
checkpoints = []

def salva_checkpoint(fase, iteracao):
    path = os.path.join(CKPT_DIR, f"{fase.lower()}_it{iteracao}.pt")
    torch.save(model.state_dict(), path)
    checkpoints.append((fase, iteracao, path))

opt_ab = AdaBelief(model.parameters(), lr=3e-4, eps=1e-16, betas=(0.9, 0.999),
                   weight_decouple=True, rectify=False, print_change_log=False)
sch_ab = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt_ab, mode="min", factor=0.5, patience=300, threshold=1e-4,
    threshold_mode="rel", cooldown=0, min_lr=1e-6)

model.train()
for it_ab in range(1, N_ADABELIEF + 1):
    opt_ab.zero_grad()
    losses = compute_loss(model)
    losses["TOTAL"].backward()
    opt_ab.step()
    sch_ab.step(losses["TOTAL"].item())
    if it_ab % CKPT_EVERY_AB == 0:
        print(f"[AdaBelief it {it_ab:6d}] Total {losses['TOTAL'].item():.3e}", flush=True)
        salva_checkpoint("AdaBelief", it_ab)

opt_lb = optim.LBFGS(model.parameters(), lr=0.5, max_iter=MAX_ITER_LBFGS, max_eval=MAX_ITER_LBFGS,
                     tolerance_grad=1e-9, tolerance_change=1e-9, history_size=100,
                     line_search_fn="strong_wolfe")
it = 0

def closure():
    global it
    opt_lb.zero_grad()
    losses = compute_loss(model)
    losses["TOTAL"].backward()
    it += 1
    if (N_ADABELIEF + it) % CKPT_EVERY_LBFGS == 0:
        print(f"[LBFGS it {N_ADABELIEF + it:6d}] Total {losses['TOTAL'].item():.3e}", flush=True)
        salva_checkpoint("LBFGS", N_ADABELIEF + it)
    return losses["TOTAL"]

opt_lb.step(closure)
if checkpoints[-1][1] != N_ADABELIEF + it:
    salva_checkpoint("LBFGS", N_ADABELIEF + it)

mse, rel_l2, r2, _ = eval_errors(model)
print(f"Final: MSE {mse:.3e} | L2 rel {rel_l2:.3e} | R2 {r2:.6f}", flush=True)


def slice_at_time(M, t_grid, t_star):
    j1 = np.searchsorted(t_grid, t_star)
    j0 = j1 - 1
    w = (t_star - t_grid[j0]) / (t_grid[j1] - t_grid[j0])
    return (1 - w) * M[:, j0] + w * M[:, j1]

x_line_t = torch.tensor(x_ref.reshape(-1, 1), dtype=torch.float32, device=device)
model_ck = PINN_Schrodinger(width=BEST_WIDTH, depth=BEST_DEPTH).to(device)

for fase, iteracao, path in checkpoints:
    model_ck.load_state_dict(torch.load(path, map_location=device))
    model_ck.eval()

    fig, axes = plt.subplots(1, len(TIMES) + 1, figsize=(16, 3.4),
                             gridspec_kw={"width_ratios": [0.45] + [1] * len(TIMES)})
    axes[0].axis("off")
    axes[0].text(0.0, 0.55, fase, fontsize=13, fontweight="bold", transform=axes[0].transAxes)
    axes[0].text(0.0, 0.40, f"Iteration {iteracao}", fontsize=12, transform=axes[0].transAxes)

    for ax, tp in zip(axes[1:], TIMES):
        with torch.no_grad():
            u, v = model_ck(x_line_t, torch.full_like(x_line_t, tp))
            y_pinn = torch.sqrt(u**2 + v**2).cpu().numpy().ravel()
        y_exact = slice_at_time(Axt, t_ref, tp)

        ax.plot(x_ref, y_exact, lw=2, color='blue', label='Exata')
        ax.plot(x_ref, y_pinn, lw=2, ls='--', color='red', label='PINN')
        ax.set_title(f'$t = {tp:.2f}$')
        ax.set_xlabel('$x$')
        ax.set_xlim(-5, 5)
        ax.set_ylim(0, 4.5)
        if ax is not axes[1]:
            ax.set_yticklabels([])
    axes[1].set_ylabel('$|h(x,t)|$')

    plt.tight_layout()
    if (fase, iteracao) == checkpoints[-1][:2]:
        nome = "FINAL"
    else:
        nome = f"adabelief_ep{iteracao}" if fase == "AdaBelief" else f"lbfgs_step{iteracao}"
    plt.savefig(os.path.join(FIG_DIR, f"comparison_exact_pinn_schrodinger_{nome}.png"),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

print(f"{len(checkpoints)} figuras salvas em {FIG_DIR}", flush=True)
