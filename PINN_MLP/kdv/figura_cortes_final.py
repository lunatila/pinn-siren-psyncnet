# -*- coding: utf-8 -*-
"""Figuras de cortes do KdV (rodada do artigo: amostragem LHS, N_f = 20.000, semente 42; MSE 1.76e-4 da tabela do artigo).

NÃO treina nada: carrega os checkpoints de "modelos salvos/lhs/" (gravados por korteweg_de_vries_mini_batch.py)
e a solução de referência KdV.mat (na pasta deste script).
Mesmo estilo das figuras de cortes do Allen-Cahn: t = 0.50, 0.75 e 1.00, referência em azul contínuo,
PINN em vermelho tracejado, sem grade, otimizador e passo à esquerda.

  - solucao_cortes_final.{png,pdf}: modelo final (best_model_lbfgs.pth; passo de resultados/metricas_lhs.json),
    com legenda "Analytical / PINN".
  - AdaBelief_iteration_1000 e AdaBelief_iteration_2000.{png,pdf}: AdaBelief nas épocas 1000 e 2000
    (a fase do AdaBelief vai até a época 2000), sem legenda.
Saída: plotagens/lhs/

Uso (depois de rodar korteweg_de_vries_mini_batch.py com a amostragem lhs):
    python figura_cortes_final.py                          # rodada na pasta deste script
    python figura_cortes_final.py --saida sementes/seed_0  # rodada gravada em outra pasta (--saida do treino)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn

PASTA = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(
    description="Figuras de cortes do KdV a partir dos checkpoints da rodada lhs (não treina nada).")
parser.add_argument("--saida", default=None,
                    help='pasta de saída usada no treino, com "modelos salvos/lhs", "plotagens/lhs" e '
                         '"resultados/metricas_lhs.json" (padrão: a pasta deste script)')
args = parser.parse_args()

PASTA_SAIDA = os.path.abspath(args.saida) if args.saida else PASTA
PASTA_MODELOS = os.path.join(PASTA_SAIDA, "modelos salvos", "lhs")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEMPOS = [0.50, 0.75, 1.00]


class MLP(nn.Module):   # igual a korteweg_de_vries_mini_batch.py (width = 128, depth = 6)
    def __init__(self, in_dim=2, out_dim=1, width=128, depth=6, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


mat = scipy.io.loadmat(os.path.join(PASTA, "KdV.mat"))
x_ref, t_ref, U_ref = mat["x"].squeeze(), mat["tt"].squeeze(), mat["uu"]
X_ref, T_ref = np.meshgrid(x_ref, t_ref, indexing="ij")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def prever(arquivo):
    estado = torch.load(os.path.join(PASTA_MODELOS, arquivo), map_location=device, weights_only=False)
    model = MLP().to(device)
    model.load_state_dict(estado["model"] if "model" in estado else estado)   # checkpoints do AdaBelief: {'model', ...}
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_ref).float().reshape(-1, 1).to(device),
                     torch.from_numpy(T_ref).float().reshape(-1, 1).to(device)).reshape(len(x_ref), len(t_ref)).cpu().numpy()


def figura(arquivo, otimizador, passo, nome, legenda):
    u_pred = prever(arquivo)
    print(f"{arquivo}: MSE {np.mean((u_pred - U_ref) ** 2):.6e}")
    fig, axes = plt.subplots(1, len(TEMPOS), figsize=(10.2, 2.7), sharey=True)
    for ax, tv in zip(axes, TEMPOS):
        j = np.argmin(np.abs(t_ref - tv))
        ax.plot(x_ref, U_ref[:, j], "b-", lw=2, label="Analytical")    # referência: azul contínuo
        ax.plot(x_ref, u_pred[:, j], "r--", lw=2, label="PINN")        # PINN: vermelho tracejado
        ax.set_title(f"$t = {t_ref[j]:.2f}$"); ax.set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$u(x,t)$")
    if legenda:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.18, bottom=0.31 if legenda else 0.21, wspace=0.1)
    fig.text(0.005, 0.56, otimizador, fontsize=13, fontweight="bold", ha="left", va="bottom")
    fig.text(0.005, 0.53, f"Iteration {passo}", fontsize=11, ha="left", va="top")
    caminho = os.path.join(PASTA_SAIDA, "plotagens", "lhs", nome)
    fig.savefig(caminho + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(caminho + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("  gravado:", caminho + ".{png,pdf}")


met = json.load(open(os.path.join(PASTA_SAIDA, "resultados", "metricas_lhs.json"), encoding="utf-8"))
print(f"MSE do modelo final em metricas_lhs.json: {met['mse']:.6e}")
figura("best_model_lbfgs.pth", "L-BFGS", met["iter_lbfgs"], "solucao_cortes_final", legenda=True)
for ep in (1000, 2000):
    figura(f"adabelief_epoch_{ep:05d}.pth", "AdaBelief", ep, f"AdaBelief_iteration_{ep}", legenda=False)
