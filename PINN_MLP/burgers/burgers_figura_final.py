"""Figura da solução final da PINN de Burgers (rodada do artigo: LHS, Nf = 10000, 5 x 30) x referência.

NÃO treina nada: carrega <saida>/lhs_n10000/modelo.pt, gravado por burgers_colocacao.py (rode-o antes
com a mesma --seed/--saida), e burgers_shock.mat.
Grava <saida>/lhs_n10000/imagens/LBFGS_iteration_<N>.pdf e .png: uma linha com 4 painéis
(t = 0.25, 0.5, 0.75, 0.99), referência em azul contínuo e PINN em vermelho tracejado. N = avaliações do
L-BFGS (total do histórico menos as épocas do AdaBelief); o modelo salvo é o de menor perda.
Antes, confere o MSE na malha 400 x 400 com o valor de resultados_colocacao.csv (no artigo, semente 42:
1.035097e-05).

Uso:
    python burgers_figura_final.py                        # rodada do artigo (semente 42)
    python burgers_figura_final.py --seed 0               # rodada de outra semente
    python burgers_figura_final.py --saida pasta/de/saida # mesma pasta dada a burgers_colocacao.py
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # precisa vir antes de importar torch

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch

import burgers as B
from burgers_colocacao import N_CAMADAS, N_NEURONIOS, pasta_saida_padrao

parser = argparse.ArgumentParser(
    description="Figura da solução final da PINN de Burgers (rodada LHS, N_f = 10000 de "
                "burgers_colocacao.py) contra a referência. Não treina.")
parser.add_argument("--seed", type=int, default=B.SEED,
                    help="Semente da rodada de burgers_colocacao.py (padrão: %(default)s).")
parser.add_argument("--saida", default=None,
                    help="Pasta de saída usada em burgers_colocacao.py (padrão: "
                         "resultados/colocacao/seed_<semente>/ ao lado deste script).")
args = parser.parse_args()

OUT_DIR = os.path.abspath(args.saida) if args.saida else pasta_saida_padrao(args.seed)
RODADA = os.path.join(OUT_DIR, "lhs_n10000")
TEMPOS = [0.25, 0.5, 0.75, 0.99]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(os.path.join(RODADA, "modelo.pt"), map_location=device)
model = B.PINN(width=N_NEURONIOS, n_hidden=N_CAMADAS).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Conferência com o estudo de colocação
_, _, u_ref = B.load_reference()
_, _, u_pred = B.predict_on_grid(model, device)
mse_csv = "linha não encontrada"
csv_path = os.path.join(OUT_DIR, "resultados_colocacao.csv")
if os.path.exists(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["metodo"], r["n_f"]) == ("lhs", "10000"):
                mse_csv = r["mse"]
print(f"MSE 400x400: {B.compute_metrics(u_ref, u_pred)['mse']:.6e} (CSV: {mse_csv})")

n_aval_lbfgs = len(np.load(os.path.join(RODADA, "historico.npz"))["total"]) - B.EPOCHS_WARM

data = scipy.io.loadmat(B.REFERENCE_PATH)
x_ref, t_ref, usol = data["x"].flatten(), data["t"].flatten(), data["usol"]   # usol: (len(x), len(t))
x = np.linspace(B.X_MIN, B.X_MAX, 1001)

fig, axs = plt.subplots(1, 4, figsize=(20, 3.85), sharey=True)
fig.subplots_adjust(left=0.115, right=0.99, bottom=0.17, top=0.9, wspace=0.12)
for ax, t in zip(axs, TEMPOS):
    j = int(np.argmin(np.abs(t_ref - t)))           # coluna da referência no tempo pedido
    xt = torch.tensor(x, dtype=torch.float32, device=device).reshape(-1, 1)
    with torch.no_grad():
        u = model(xt, torch.full_like(xt, float(t_ref[j]))).cpu().numpy().ravel()
    ax.plot(x_ref, usol[:, j], "b-", lw=2)
    ax.plot(x, u, "r--", lw=2)
    ax.set_title(rf"$t = {round(float(t_ref[j]), 2):g}$", fontsize=14)
    ax.set_xlabel(r"$x$", fontsize=12)
    ax.set_xlim(B.X_MIN, B.X_MAX)
    ax.set_ylim(-1.2, 1.2)
axs[0].set_ylabel(r"$u(x, t)$", fontsize=12)
fig.text(0.005, 0.53, "L-BFGS", fontsize=13, fontweight="bold", ha="left", va="bottom")
fig.text(0.005, 0.50, f"Iteration {n_aval_lbfgs}", fontsize=11, ha="left", va="top")

pasta = os.path.join(RODADA, "imagens")
os.makedirs(pasta, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(pasta, f"LBFGS_iteration_{n_aval_lbfgs}.{ext}"), dpi=300)
print(f"gravado: {os.path.join(pasta, f'LBFGS_iteration_{n_aval_lbfgs}')}.pdf/.png")
