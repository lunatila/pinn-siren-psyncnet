# -*- coding: utf-8 -*-
"""Comparação, no caso não convexo, entre a solução analítica, a PINN Variante A (com difusão,
ε = 2.5e-3) e a PINN Variante B (sem difusão, fluxo de Oleinik).

Não treina nada. Lê os modelos finais de
    resultados/non_convex/seed_<N>/modelos/modelo_adabelief_lbfgs.pt
    resultados/variante_B/seed_<N>/checkpoints_lbfgs/lbfgs_BEST.pt
e grava resultados/figuras/comparacao_nonconvex_oleinik.{png,pdf,svg}: uma linha com quatro painéis
(t_D = 0.12, 0.23, 0.35, 0.47), analítica em preto, Variante A em azul tracejado e Variante B em
vermelho pontilhado. As duas variantes resolvem a mesma física e têm a mesma solução analítica.

Uso:
    python figura_variantes_a_b.py --seed 42
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from bl_comum import CASOS, PASTA_RESULTADOS, RODADA_B, TEMPOS_PERFIS, carregar_modelo, pasta_rodada, prever, welge

X = np.linspace(0, 1, 1001)
COR_ANALITICA, COR_A, COR_B = "black", "tab:blue", "tab:red"


def main():
    ap = argparse.ArgumentParser(description="Figura: solução analítica x Variante A x Variante B.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resultados", default=PASTA_RESULTADOS, help="pasta com <rodada>/seed_<N>/")
    a = ap.parse_args()

    W = welge(CASOS["non_convex"])
    modelo_a = carregar_modelo(os.path.join(pasta_rodada(a.resultados, "non_convex", a.seed),
                                            "modelos", "modelo_adabelief_lbfgs.pt"))
    modelo_b = carregar_modelo(os.path.join(pasta_rodada(a.resultados, RODADA_B, a.seed),
                                            "checkpoints_lbfgs", "lbfgs_BEST.pt"))

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.4), dpi=300, sharey=True)
    for ax, t in zip(axs, TEMPOS_PERFIS):
        ax.plot(X, W["sw_xt"](X, t), color=COR_ANALITICA, ls="-", lw=2.2)
        ax.plot(X, prever(modelo_a, X, t), color=COR_A, ls="--", lw=1.8)
        ax.plot(X, prever(modelo_b, X, t), color=COR_B, ls=":", lw=2.2)
        ax.set_title(rf"$t_D = {t}$", fontsize=14)
        ax.set_xlabel(r"$x_D$", fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 0.85)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
    axs[0].set_ylabel(r"$S_w$", fontsize=12)

    fig.legend(handles=[
        Line2D([0], [0], color=COR_ANALITICA, ls="-", lw=2.2, label="Analytical"),
        Line2D([0], [0], color=COR_A, ls="--", lw=1.8, label=r"PINN non-convex ($\varepsilon = 2.5\times10^{-3}$)"),
        Line2D([0], [0], color=COR_B, ls=":", lw=2.2, label="PINN Oleinik"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=12, frameon=False)

    fig.tight_layout()
    pasta_figuras = os.path.join(a.resultados, "figuras")
    os.makedirs(pasta_figuras, exist_ok=True)
    base = os.path.join(pasta_figuras, "comparacao_nonconvex_oleinik")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base + ".svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Figura salva em:", base + ".{png,pdf,svg}")


if __name__ == "__main__":
    main()
