# -*- coding: utf-8 -*-
"""PINN (MLP tanh) da equação de Schrödinger não linear: rodada do artigo e estudo dos pontos de colocação.

Equação: i h_t + 0.5 h_xx + |h|^2 h = 0, x ∈ [-5, 5], t ∈ [0, pi/2], h = u + i v,
com h(x, 0) = 2 sech(x) e condições de contorno periódicas em h e h_x.

Estratégias de amostragem dos pontos de colocação: grid uniforme, LHS, amostragem aleatória
uniforme e Sobol (scrambled). No estudo, Nf ∈ {10000, 20000, 30000, 40000, 50000}.

Arquitetura fixa (melhor do estudo_arquitetura.py): depth=6, width=100, isto é, 6 camadas lineares =
5 camadas ocultas de 100 neurônios (a rede "5x100" do artigo, 40 902 parâmetros).
Mesmo treino (AdaBelief 2000 it + L-BFGS), mesma inicialização da rede e mesmos pontos
de IC/BC em todas as rodadas — só os pontos de colocação mudam.
Métricas sobre |h| na grade completa do NLS.mat (256×201).

O que reproduz
--------------
* Sem argumentos: a rodada do MLP da tabela de erros dos benchmarks do artigo (Material Suplementar):
  LHS, N_f = 20 000, semente 1234 (MSE 2.9094e-06, L2 rel 1.907e-03, R2 0.999994).
* Com --estrategias grid lhs random sobol --nf 20000: a tabela das estratégias de amostragem.
* Com outra --seed: as rodadas das cinco sementes (42, 0, 1, 2, 3). A semente muda os pontos de
  IC/BC, os pontos de colocação e a inicialização da rede.

Como rodar
----------
    python estudo_colocacao.py                       # rodada do artigo (lhs, N_f = 20000, semente 1234)
    python estudo_colocacao.py --seed 0              # outra semente
    python estudo_colocacao.py --estrategias grid lhs random sobol --nf 10000 20000 30000 40000 50000
                                                     # estudo completo (20 treinos)

Saída (pasta --saida; padrão: resultados_colocacao/seed_<semente>/ ao lado deste arquivo):
resultados_colocacao.csv (uma linha por treino; colunas method, n_f, mse, rel_l2, r2, max_abs_err, ...),
modelo_<estratégia>_n<Nf>.pt, historico_<estratégia>_n<Nf>.csv e as figuras. Um treino que já está no
CSV da pasta de saída é pulado; por isso cada semente deve ter a sua pasta.

Reprodutibilidade: o script não fixa aritmética determinística na GPU. A rodada do artigo foi o sexto
treino do estudo completo (no mesmo processo, depois dos quatro treinos com N_f = 10 000 e do grid com
N_f = 20 000). Um treino isolado parte dos mesmos pontos e da mesma rede (perda inicial idêntica), mas
os arredondamentos na GPU passam a diferir nas iterações seguintes e o MSE final muda em cerca de 3 %
(refeita isolada, a semente 1234 deu MSE 2.82e-06).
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
EPS = 1e-5

DEPTH, WIDTH = 6, 100
METHODS = ["grid", "lhs", "random", "sobol"]
METHOD_LABELS = {"grid": "Grid uniforme", "lhs": "LHS",
                 "random": "Aleatória uniforme", "sobol": "Sobol"}
N_LIST = [10000, 20000, 30000, 40000, 50000]
N0, NB = 50, 50
N_ADABELIEF = 2000
MAX_ITER_LBFGS = 50000

# ----- linha de comando (os valores padrão são os da rodada do artigo) -----
_ap = argparse.ArgumentParser(
    description="PINN (MLP tanh) da equação de Schrödinger não linear. Sem argumentos, roda a "
                "configuração do artigo: LHS, N_f = 20000, semente 1234.")
_ap.add_argument("--seed", type=int, default=1234,
                 help="semente (pontos de IC/BC, pontos de colocação e inicialização da rede); padrão: 1234")
_ap.add_argument("--estrategias", nargs="+", default=["lhs"], choices=METHODS, metavar="ESTRATEGIA",
                 help="estratégias de amostragem dos pontos de colocação a treinar "
                      "(grid, lhs, random, sobol); padrão: lhs")
_ap.add_argument("--nf", nargs="+", type=int, default=[20000], metavar="NF",
                 help="números de pontos de colocação a treinar; padrão: 20000")
_ap.add_argument("--saida", default=None,
                 help="pasta de saída; padrão: resultados_colocacao/seed_<semente>/ ao lado deste arquivo")
# Se o módulo for importado, valem os valores padrão (a linha de comando é de quem importou).
ARGS = _ap.parse_args() if __name__ == "__main__" else _ap.parse_args([])
SEED = ARGS.seed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(ARGS.saida) if ARGS.saida else os.path.join(BASE_DIR, "resultados_colocacao", f"seed_{SEED}")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(OUT_DIR, "resultados_colocacao.csv")
FIELDS = ["method", "n_f", "grid_shape", "loss_final", "loss_ic", "loss_bc", "loss_f",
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
# 2) Amostragem
# =========================
def lhs(n, d, gen=None):
    seg = torch.linspace(0., 1., n+1)
    u = torch.rand(n, d, generator=gen)
    pts = torch.empty(n, d)
    for j in range(d):
        perm = torch.randperm(n, generator=gen)
        pts[:, j] = seg[:-1][perm] + u[:, j]*(1.0/n)
    return pts

def grid_shape(n):
    """Par (nx, nt) com nx*nt = n exatamente, o mais próximo possível de quadrado (nx >= nt)."""
    nt = int(math.isqrt(n))
    while n % nt:
        nt -= 1
    return n // nt, nt

def sample_unit(method, n, seed):
    """n pontos em [0,1]^2 (colunas: x, t)."""
    gen = torch.Generator().manual_seed(seed)
    if method == "grid":
        nx, nt = grid_shape(n)
        gx, gt = torch.meshgrid(torch.linspace(0., 1., nx), torch.linspace(0., 1., nt), indexing='ij')
        return torch.stack([gx.reshape(-1), gt.reshape(-1)], dim=1)
    if method == "lhs":
        return lhs(n, 2, gen)
    if method == "random":
        return torch.rand(n, 2, generator=gen)
    if method == "sobol":
        # n não é potência de 2 → perde-se parte do balanceamento; mantido para N iguais entre métodos
        return torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n)
    raise ValueError(method)

def sample_f(method, n, seed=SEED):
    p = sample_unit(method, n, seed)
    lows, highs = (X_MIN + EPS, T_MIN + EPS), (X_MAX - EPS, T_MAX)
    x_f = lows[0] + (highs[0] - lows[0]) * p[:, [0]]
    t_f = lows[1] + (highs[1] - lows[1]) * p[:, [1]]
    return x_f.to(device), t_f.to(device)


# IC/BC fixos (LHS, mesma semente) para todas as rodadas
_gen = torch.Generator().manual_seed(SEED)
x_ic = (X_MIN + (X_MAX - X_MIN) * lhs(N0, 1, _gen)).to(device)
t_ic = torch.zeros_like(x_ic)
u_ic = 2.0 / torch.cosh(x_ic)
v_ic = torch.zeros_like(u_ic)
t_bc = (T_MIN + (T_MAX - T_MIN) * lhs(NB, 1, _gen)).to(device)
xL_bc = torch.full((NB, 1), X_MIN, device=device)
xR_bc = torch.full((NB, 1), X_MAX, device=device)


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

def compute_loss(model, x_f, t_f):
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
def train_pinn(x_f, t_f):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = PINN_Schrodinger(width=WIDTH, depth=DEPTH).to(device)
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
        losses = compute_loss(model, x_f, t_f)
        losses["TOTAL"].backward()
        opt_ab.step()
        sch_ab.step(losses["TOTAL"].item())
        log(losses, "AdaBelief")

    opt_lb = optim.LBFGS(model.parameters(), lr=0.5, max_iter=MAX_ITER_LBFGS, max_eval=MAX_ITER_LBFGS,
                         tolerance_grad=1e-9, tolerance_change=1e-9, history_size=100,
                         line_search_fn="strong_wolfe")

    def closure():
        opt_lb.zero_grad()
        losses = compute_loss(model, x_f, t_f)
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


# Paleta categórica (4 primeiros slots da paleta validada) + marcadores distintos
COLORS = {"grid": "#2a78d6", "lhs": "#eb6834", "random": "#1baf7a", "sobol": "#eda100"}
MARKERS = {"grid": "s", "lhs": "o", "random": "^", "sobol": "D"}


def plot_distribuicoes(n=2000):
    """Visualização das 4 estratégias com poucos pontos (só ilustrativa)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, m in zip(axes, METHODS):
        x_f, t_f = sample_f(m, n)
        ax.scatter(t_f.cpu().numpy(), x_f.cpu().numpy(), s=1.5, color=COLORS[m], linewidths=0)
        ax.set_title(f"{METHOD_LABELS[m]} (N={n})", fontsize=10)
        ax.set_xlabel('$t$')
        ax.set_xlim(T_MIN, T_MAX)
        ax.set_ylim(X_MIN, X_MAX)
    axes[0].set_ylabel('$x$')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "distribuicao_pontos.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, "distribuicao_pontos.pdf"), bbox_inches='tight')
    plt.close(fig)


def plot_metricas(results):
    for col, label, fname, use_log in [("rel_l2", "Erro relativo $L_2$ de $|h|$", "rel_l2_vs_n", True),
                                       ("mse", "MSE de $|h|$", "mse_vs_n", True),
                                       ("max_abs_err", "Erro absoluto máximo", "max_err_vs_n", True),
                                       ("tempo_s", "Tempo de treino (s)", "tempo_vs_n", False)]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for m in METHODS:
            rows = sorted([r for r in results if r["method"] == m], key=lambda r: int(r["n_f"]))
            if not rows:
                continue
            ns = [int(r["n_f"]) for r in rows]
            ys = [float(r[col]) for r in rows]
            ax.plot(ns, ys, color=COLORS[m], marker=MARKERS[m], lw=2, ms=7, label=METHOD_LABELS[m])
        if use_log:
            ax.set_yscale('log')
        ax.set_xticks(N_LIST)
        ax.set_xticklabels([f"{n//1000}k" for n in N_LIST])
        ax.set_xlabel('Número de pontos de colocação $N_f$')
        ax.set_ylabel(label)
        ax.grid(True, which='both', alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.pdf"), bbox_inches='tight')
        plt.close(fig)


if __name__ == "__main__":
    print(f"Dispositivo: {device} | arquitetura depth={DEPTH}, width={WIDTH}", flush=True)
    print(f"Semente: {SEED} | estratégias: {ARGS.estrategias} | Nf: {ARGS.nf} | saída: {OUT_DIR}", flush=True)
    plot_distribuicoes()
    results = load_results()
    done = {(r["method"], int(r["n_f"])) for r in results}

    for n_f in ARGS.nf:
        for method in ARGS.estrategias:
            if (method, n_f) in done:
                print(f"[pulando] {method}, Nf={n_f} (já treinado)", flush=True)
                continue

            x_f, t_f = sample_f(method, n_f)
            shape = "x".join(map(str, grid_shape(n_f))) if method == "grid" else ""
            print(f"\n===== Treinando {method}, Nf={n_f} {shape} =====", flush=True)
            t0 = time.time()
            model, hist = train_pinn(x_f, t_f)
            elapsed = time.time() - t0

            mse, rel_l2, r2, max_abs = eval_errors(model)
            row = {"method": method, "n_f": n_f, "grid_shape": shape,
                   "loss_final": hist["total"][-1], "loss_ic": hist["ic"][-1],
                   "loss_bc": hist["bc"][-1], "loss_f": hist["f"][-1],
                   "iters_total": len(hist["total"]),
                   "mse": mse, "rel_l2": rel_l2, "r2": r2, "max_abs_err": max_abs, "tempo_s": elapsed}
            results.append(row)
            save_results(results)
            plot_metricas(results)

            tag = f"{method}_n{n_f}"
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"modelo_{tag}.pt"))
            with open(os.path.join(OUT_DIR, f"historico_{tag}.csv"), "w", newline='') as f:
                w = csv.writer(f)
                w.writerow(["total", "ic", "bc", "f", "phase"])
                w.writerows(zip(hist["total"], hist["ic"], hist["bc"], hist["f"], hist["phase"]))

            print(f">> {method}, Nf={n_f} | Loss {row['loss_final']:.3e} | MSE {mse:.3e} | "
                  f"L2 rel {rel_l2:.3e} | R2 {r2:.6f} | {elapsed:.1f} s", flush=True)

            del model, x_f, t_f
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Tabela final ---
    results = sorted(load_results(), key=lambda r: (METHODS.index(r["method"]), int(r["n_f"])))
    print("\n método  |   Nf   |     MSE     |   L2 rel    |    R2     | tempo (s)")
    for r in results:
        print(f" {r['method']:7s} | {int(r['n_f']):6d} | {float(r['mse']):.4e} | "
              f"{float(r['rel_l2']):.4e} | {float(r['r2']):.6f} | {float(r['tempo_s']):8.1f}")
    plot_metricas(results)
    print("\nConcluído.", flush=True)
