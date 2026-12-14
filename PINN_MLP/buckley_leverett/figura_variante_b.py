# -*- coding: utf-8 -*-
"""Evolução da PINN Variante B (sem difusão, fluxo de Oleinik) no caso não convexo: perfis da rede
(vermelho tracejado) e da solução analítica (azul contínuo) em t_D = 0.12, 0.23, 0.35 e 0.47.

Não treina nada. Lê de resultados/variante_B/seed_<N>/ os modelos gravados por treinar_variante_b.py
    checkpoints_adabelief/adabelief_best_upto_epN.pt     (melhor estado até a época N)
    checkpoints_lbfgs/lbfgs_BEST.pt                      (modelo final)
e grava em resultados/variante_B/seed_<N>/imagens/, em .png, .pdf e .svg:
    comparison_analytical_pinn_adabelief_epN     uma figura por época pedida em --epocas
    comparison_analytical_pinn_lbfgs_BEST        modelo final; o rótulo diz qual das avaliações da função
                                                 no L-BFGS teve a menor perda

Uso:
    python figura_variante_b.py --seed 42 --epocas 500 1000
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bl_comum import PASTA_RESULTADOS, PINN, RODADA_B, TEMPOS_PERFIS, device, pasta_rodada, referencia_variante_b

N_X = 300


def carregar(arquivo):
    """Rede em float32 (a precisão do treino da Variante B) e o conteúdo do arquivo."""
    dados = torch.load(arquivo, map_location=device, weights_only=False)
    modelo = PINN().to(device)
    modelo.load_state_dict(dados["model_state_dict"])
    modelo.eval()
    return modelo, dados


def figura(modelo, analitica, otimizador, rotulo, destino):
    x_np = np.linspace(0, 1, N_X)
    x = torch.linspace(0, 1, N_X).reshape(-1, 1).to(device)
    fig, axes = plt.subplots(1, len(TEMPOS_PERFIS), figsize=(20, 4), dpi=300, sharey=True)
    for ax, t in zip(axes, TEMPOS_PERFIS):
        ax.plot(x_np, analitica(x_np / t), color="blue", linestyle="-", linewidth=2)
        with torch.no_grad():
            s_pinn = modelo(x, torch.full_like(x, t)).squeeze().cpu().numpy()
        ax.plot(x_np, s_pinn, color="red", linestyle="--", linewidth=2)
        ax.set_title(rf"$t_D = {t}$", fontsize=14)
        ax.set_xlabel(r"$x_D$", fontsize=12)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.05, 1.0)
        ax.tick_params(axis="both", labelsize=10, width=2, length=4)
        for borda in ax.spines.values():
            borda.set_linewidth(1)
    axes[0].set_ylabel(r"$S_w$", fontsize=12)

    plt.tight_layout(rect=[0.10, 0, 1, 1])
    fig.text(0.02, 0.56, otimizador, ha="left", va="bottom", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.54, rotulo, ha="left", va="top", fontsize=11)

    fig.savefig(destino + ".png", dpi=1200, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(destino + ".pdf", format="pdf", bbox_inches="tight")
    fig.savefig(destino + ".svg", format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Perfis da PINN Variante B contra a solução analítica.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epocas", nargs="*", type=int, default=[500, 1000],
                    help="épocas do AdaBelief a desenhar (múltiplos de 500)")
    ap.add_argument("--resultados", default=PASTA_RESULTADOS, help="pasta com variante_B/seed_<N>/")
    a = ap.parse_args()

    pasta = pasta_rodada(a.resultados, RODADA_B, a.seed)
    pasta_imagens = os.path.join(pasta, "imagens")
    os.makedirs(pasta_imagens, exist_ok=True)
    analitica = referencia_variante_b()[0]
    plt.rcParams.update({"savefig.dpi": 1200, "pdf.fonttype": 42, "ps.fonttype": 42})

    for ep in a.epocas:
        modelo, _ = carregar(os.path.join(pasta, "checkpoints_adabelief", f"adabelief_best_upto_ep{ep}.pt"))
        figura(modelo, analitica, "AdaBelief", f"Iteration {ep}",
               os.path.join(pasta_imagens, f"comparison_analytical_pinn_adabelief_ep{ep}"))

    modelo, dados = carregar(os.path.join(pasta, "checkpoints_lbfgs", "lbfgs_BEST.pt"))
    perdas = dados["history"]["total"]
    figura(modelo, analitica, "LBFGS", f"Evaluation {int(np.argmin(perdas)) + 1} of {len(perdas)}",
           os.path.join(pasta_imagens, "comparison_analytical_pinn_lbfgs_BEST"))
    print(f"{len(a.epocas) + 1} figuras em {pasta_imagens}")


if __name__ == "__main__":
    main()
