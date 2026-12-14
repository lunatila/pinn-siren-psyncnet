# -*- coding: utf-8 -*-
"""Estudo paramétrico da PINN (MLP tanh) de Schrödinger: número de camadas x número de neurônios.

Equação: i h_t + 0.5 h_xx + |h|^2 h = 0, x ∈ [-5, 5], t ∈ [0, pi/2], h = u + i v,
com h(x, 0) = 2 sech(x) e condições de contorno periódicas em h e h_x.

Treina cada configuração (depth ∈ {2, ..., 6} x width ∈ {20, ..., 120}; 30 treinos) com
AdaBelief (2000 it) + L-BFGS, sempre com os mesmos pontos de treino (LHS: 50 de IC, 50 de BC e
10 000 de colocação) e compara |h| com a solução de referência NLS.mat (MSE, erro relativo L2 e R2).
O parâmetro 'depth' conta as camadas lineares: depth=6 são 5 camadas ocultas (a rede "5x100" do
artigo é depth=6, width=100).

O que reproduz
--------------
A escolha da arquitetura usada no artigo (depth=6, width=100: maior R2 do estudo, MSE 3.03e-06 com
N_f = 10 000). A rodada depth=6, width=100 deste estudo é a mesma de comparacao_checkpoints_melhor.py.
A rodada da tabela do artigo (N_f = 20 000) sai de estudo_colocacao.py.

Como rodar
----------
    python estudo_arquitetura.py                 # semente 1234 (a do artigo)
    python estudo_arquitetura.py --seed 0 --saida resultados_arquitetura/seed_0

Saída (pasta --saida; padrão: resultados_arquitetura/seed_<semente>/ ao lado deste arquivo):
resultados_arquitetura.csv (uma linha por configuração; colunas depth, width, n_params, mse, rel_l2,
r2, max_abs_err, ...), modelo_d<depth>_w<width>.pt, historico_d<depth>_w<width>.csv e os mapas de calor.
Uma configuração que já está no CSV da pasta de saída é pulada; por isso cada semente deve ter a sua pasta.

Os pontos de treino são sorteados no dispositivo (GPU, se houver): a mesma semente dá pontos diferentes
em CPU e em GPU. O script não fixa aritmética determinística na GPU: o resultado final varia um pouco
de uma execução para outra.
"""

import os
import csv
import argparse
import math
import time
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adabelief_pytorch import AdaBelief

# ----- config -----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(torch.float32)

X_MIN, X_MAX = -5.0, 5.0
T_MIN, T_MAX = 0.0, math.pi/2

DEPTHS = [2, 3, 4, 5, 6]                  # parâmetro 'depth' da PINN_Schrodinger (camadas lineares = ocultas + 1)
WIDTHS = [20, 40, 60, 80, 100, 120]       # neurônios por camada
N_ADABELIEF = 2000
MAX_ITER_LBFGS = 50000

# ----- linha de comando (os valores padrão são os da rodada do artigo) -----
_ap = argparse.ArgumentParser(
    add_help=(__name__ == "__main__"),
    description="Estudo de arquitetura (camadas x neurônios) da PINN de Schrödinger. "
                "Sem argumentos, usa a semente do artigo (1234).")
_ap.add_argument("--seed", type=int, default=1234,
                 help="semente (pontos de treino e inicialização da rede); padrão: 1234")
_ap.add_argument("--saida", default=None,
                 help="pasta de saída; padrão: resultados_arquitetura/seed_<semente>/ ao lado deste arquivo")
# Quando este módulo é importado por comparacao_checkpoints_melhor.py, --seed e --saida são lidos da
# linha de comando daquele script (que tem as mesmas opções e já validou os argumentos).
ARGS = _ap.parse_args() if __name__ == "__main__" else _ap.parse_known_args()[0]
SEED = ARGS.seed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(ARGS.saida) if ARGS.saida else os.path.join(BASE_DIR, "resultados_arquitetura", f"seed_{SEED}")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(OUT_DIR, "resultados_arquitetura.csv")
FIELDS = ["depth", "width", "n_params", "loss_final", "loss_ic", "loss_bc", "loss_f",
          "iters_total", "mse", "rel_l2", "r2", "max_abs_err", "tempo_s"]


# =========================
# 1) Rede: entrada (t,x) → saída (u,v)
# =========================
class PINN_Schrodinger(nn.Module):
    def __init__(self, width=100, depth=5):
        super().__init__()
        layers = [nn.Linear(2, width)]
        for _ in range(depth-2):
            layers.append(nn.Tanh())
            layers.append(nn.Linear(width, width))
        layers.append(nn.Tanh())
        layers.append(nn.Linear(width, 2))
        self.net = nn.Sequential(*layers)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        uv = self.net(torch.cat([t, x], dim=1))
        return uv[:, [0]], uv[:, [1]]


# =========================
# 2) Amostragem LHS (IC/BC/F)
# =========================
def lhs(n, d):
    seg = torch.linspace(0., 1., n+1, device=device)
    u = torch.rand(n, d, device=device)
    pts = torch.empty(n, d, device=device)
    for j in range(d):
        perm = torch.randperm(n, device=device)
        pts[:, j] = seg[:-1][perm] + u[:, j]*(1.0/n)
    return pts

def lhs_1d(n, low, high):
    return low + (high - low) * lhs(n, 1).squeeze()

def lhs_2d(n, lows, highs):
    pts_unit = lhs(n, 2)
    x_f = lows[0] + (highs[0] - lows[0]) * pts_unit[:, [0]]
    t_f = lows[1] + (highs[1] - lows[1]) * pts_unit[:, [1]]
    return x_f, t_f

def sample_ic_lhs(N0=50):
    x = lhs_1d(N0, X_MIN, X_MAX).view(-1, 1)
    t = torch.zeros_like(x)
    u0 = 2.0 / torch.cosh(x)
    v0 = torch.zeros_like(u0)
    return x, t, u0, v0

def sample_bc_lhs(Nb=50):
    t = lhs_1d(Nb, T_MIN, T_MAX).view(-1, 1)
    xL = torch.full((Nb, 1), X_MIN, device=device)
    xR = torch.full((Nb, 1), X_MAX, device=device)
    return xL, xR, t

def sample_f_lhs(Nf=10000):
    eps = 1e-5
    return lhs_2d(Nf, lows=(X_MIN + eps, T_MIN + eps), highs=(X_MAX - eps, T_MAX))


# Mesmos pontos de treino para todas as configurações
torch.manual_seed(SEED)
np.random.seed(SEED)
x_ic, t_ic, u_ic, v_ic = sample_ic_lhs(N0=50)
xL_bc, xR_bc, t_bc     = sample_bc_lhs(Nb=50)
x_f,  t_f              = sample_f_lhs(Nf=10000)


# =========================
# 3) Resíduo da PDE e loss
# =========================
def pde_residual_schrodinger(x, t, model):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    u, v = model(x, t)
    ones = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    v_t = torch.autograd.grad(v, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v_x), create_graph=True)[0]

    mod2 = u*u + v*v
    f_R = -v_t + 0.5*u_xx + mod2*u
    f_I =  u_t + 0.5*v_xx + mod2*v
    return f_R, f_I

def compute_loss(model):
    u0_pred, v0_pred = model(x_ic, t_ic)
    L_ic = torch.mean((u0_pred - u_ic)**2 + (v0_pred - v_ic)**2)

    uL, vL = model(xL_bc, t_bc)
    uR, vR = model(xR_bc, t_bc)
    L_b_val = torch.mean((uL - uR)**2 + (vL - vR)**2)

    xL_req = xL_bc.clone().detach().requires_grad_(True)
    tL_req = t_bc.clone().detach().requires_grad_(True)
    uL2, vL2 = model(xL_req, tL_req)
    uL_x = torch.autograd.grad(uL2, xL_req, torch.ones_like(uL2), create_graph=True)[0]
    vL_x = torch.autograd.grad(vL2, xL_req, torch.ones_like(vL2), create_graph=True)[0]

    xR_req = xR_bc.clone().detach().requires_grad_(True)
    tR_req = t_bc.clone().detach().requires_grad_(True)
    uR2, vR2 = model(xR_req, tR_req)
    uR_x = torch.autograd.grad(uR2, xR_req, torch.ones_like(uR2), create_graph=True)[0]
    vR_x = torch.autograd.grad(vR2, xR_req, torch.ones_like(vR2), create_graph=True)[0]

    L_b_der = torch.mean((uL_x - uR_x)**2 + (vL_x - vR_x)**2)
    L_bc = L_b_val + L_b_der

    fR, fI = pde_residual_schrodinger(x_f, t_f, model)
    L_f = torch.mean(fR**2 + fI**2)

    return {"TOTAL": L_ic + L_bc + L_f, "IC": L_ic, "BC": L_bc, "F": L_f}


# =========================
# 4) Solução de referência (NLS.mat)
# =========================
# NLS.mat: solução numérica de referência do repositório de Raissi et al.
# (https://github.com/maziarraissi/PINNs, main/Data/NLS.mat); variáveis x (256), tt (201) e uu (256x201, complexa).
mat = scipy.io.loadmat(os.path.join(BASE_DIR, 'NLS.mat'))
x_ref = np.asarray(mat['x']).squeeze()
t_ref = np.asarray(mat['tt']).squeeze()
U_ref = np.asarray(mat['uu'])
Axt = np.abs(U_ref)                                            # |h|, shape (Nx, Nt)

X_ref, T_ref = np.meshgrid(x_ref, t_ref, indexing='ij')
x_ref_t = torch.tensor(X_ref.reshape(-1, 1), dtype=torch.float32, device=device)
t_ref_t = torch.tensor(T_ref.reshape(-1, 1), dtype=torch.float32, device=device)


@torch.no_grad()
def eval_errors(model):
    model.eval()
    u, v = model(x_ref_t, t_ref_t)
    A_pred = torch.sqrt(u**2 + v**2).reshape(X_ref.shape).cpu().numpy()
    err = A_pred - Axt
    mse = np.mean(err**2)
    rel_l2 = np.linalg.norm(err) / np.linalg.norm(Axt)
    r2 = 1.0 - np.sum(err**2) / np.sum((Axt - Axt.mean())**2)
    max_abs = np.max(np.abs(err))
    return mse, rel_l2, r2, max_abs


# =========================
# 5) Treinamento (AdaBelief + L-BFGS)
# =========================
def train_pinn(width, depth):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = PINN_Schrodinger(width=width, depth=depth).to(device)
    hist = {"total": [], "ic": [], "bc": [], "f": [], "phase": []}

    def log(losses, phase):
        hist["total"].append(losses["TOTAL"].item())
        hist["ic"].append(losses["IC"].item())
        hist["bc"].append(losses["BC"].item())
        hist["f"].append(losses["F"].item())
        hist["phase"].append(phase)
        n = len(hist["total"])
        if n % 2000 == 0:
            print(f"   [{phase} it {n:6d}] Total {hist['total'][-1]:.3e} | IC {hist['ic'][-1]:.3e} | "
                  f"BC {hist['bc'][-1]:.3e} | F {hist['f'][-1]:.3e}", flush=True)

    opt_ab = AdaBelief(model.parameters(), lr=3e-4, eps=1e-16, betas=(0.9, 0.999),
                       weight_decouple=True, rectify=False, print_change_log=False)
    sch_ab = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_ab, mode="min", factor=0.5, patience=300, threshold=1e-4,
        threshold_mode="rel", cooldown=0, min_lr=1e-6)

    model.train()
    for _ in range(N_ADABELIEF):
        opt_ab.zero_grad()
        losses = compute_loss(model)
        losses["TOTAL"].backward()
        opt_ab.step()
        sch_ab.step(losses["TOTAL"].item())
        log(losses, "AdaBelief")

    opt_lb = optim.LBFGS(model.parameters(), lr=0.5, max_iter=MAX_ITER_LBFGS, max_eval=MAX_ITER_LBFGS,
                         tolerance_grad=1e-9, tolerance_change=1e-9, history_size=100,
                         line_search_fn="strong_wolfe")

    def closure():
        opt_lb.zero_grad()
        losses = compute_loss(model)
        losses["TOTAL"].backward()
        log(losses, "LBFGS")
        return losses["TOTAL"]

    opt_lb.step(closure)
    return model, hist


# =========================
# 6) Loop sobre as configurações
# =========================
def load_results():
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline='') as f:
        return list(csv.DictReader(f))

def save_results(rows):
    with open(CSV_PATH, "w", newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    print(f"Dispositivo: {device}", flush=True)
    print(f"Semente: {SEED} | saída: {OUT_DIR}", flush=True)
    results = load_results()
    done = {(int(r["depth"]), int(r["width"])) for r in results}

    for depth in DEPTHS:
        for width in WIDTHS:
            if (depth, width) in done:
                print(f"[pulando] depth={depth}, width={width} (já treinado)", flush=True)
                continue

            print(f"\n===== Treinando depth={depth}, width={width} =====", flush=True)
            t0 = time.time()
            model, hist = train_pinn(width, depth)
            elapsed = time.time() - t0

            mse, rel_l2, r2, max_abs = eval_errors(model)
            row = {"depth": depth, "width": width,
                   "n_params": sum(p.numel() for p in model.parameters()),
                   "loss_final": hist["total"][-1], "loss_ic": hist["ic"][-1],
                   "loss_bc": hist["bc"][-1], "loss_f": hist["f"][-1],
                   "iters_total": len(hist["total"]),
                   "mse": mse, "rel_l2": rel_l2, "r2": r2, "max_abs_err": max_abs, "tempo_s": elapsed}
            results.append(row)
            save_results(results)

            tag = f"d{depth}_w{width}"
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"modelo_{tag}.pt"))
            with open(os.path.join(OUT_DIR, f"historico_{tag}.csv"), "w", newline='') as f:
                w = csv.writer(f)
                w.writerow(["total", "ic", "bc", "f", "phase"])
                w.writerows(zip(hist["total"], hist["ic"], hist["bc"], hist["f"], hist["phase"]))

            print(f">> depth={depth}, width={width} | params {row['n_params']} | "
                  f"Loss {row['loss_final']:.3e} | MSE {mse:.3e} | L2 rel {rel_l2:.3e} | "
                  f"R2 {r2:.6f} | {elapsed:.1f} s", flush=True)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Tabela final ---
    results = sorted(load_results(), key=lambda r: (int(r["depth"]), int(r["width"])))
    print("\n depth | width |     MSE     |   L2 rel    |    R2")
    for r in results:
        print(f" {int(r['depth']):5d} | {int(r['width']):5d} | {float(r['mse']):.4e} | "
              f"{float(r['rel_l2']):.4e} | {float(r['r2']):.6f}")

    # --- Mapas de calor ---
    for col, label, fname, use_log in [("mse", "MSE", "heatmap_mse", True),
                                       ("rel_l2", "Erro relativo $L_2$", "heatmap_rel_l2", True),
                                       ("r2", "$R^2$", "heatmap_r2", False)]:
        M = np.full((len(DEPTHS), len(WIDTHS)), np.nan)
        for r in results:
            i, j = DEPTHS.index(int(r["depth"])), WIDTHS.index(int(r["width"]))
            M[i, j] = float(r[col])

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        im = ax.imshow(np.log10(M) if use_log else M, cmap='viridis', aspect='auto', origin='lower')
        ax.set_xticks(range(len(WIDTHS)))
        ax.set_xticklabels(WIDTHS)
        ax.set_yticks(range(len(DEPTHS)))
        ax.set_yticklabels(DEPTHS)
        ax.set_xlabel('Neurônios por camada')
        ax.set_ylabel('Número de camadas')
        for i in range(len(DEPTHS)):
            for j in range(len(WIDTHS)):
                if np.isfinite(M[i, j]):
                    txt = f"{M[i, j]:.1e}" if use_log else f"{M[i, j]:.4f}"
                    ax.text(j, i, txt, ha='center', va='center', color='white', fontsize=8)
        fig.colorbar(im, ax=ax, label=f"log$_{{10}}$({label})" if use_log else label)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.pdf"), bbox_inches='tight')
        plt.close(fig)

    print("\nConcluído.", flush=True)
