# -*- coding: utf-8 -*-
"""Perfis Sw(x) da PINN Variante A (vermelho tracejado) e da solução analítica (azul contínuo).

Não treina nada. Para cada rodada pedida, lê os modelos gravados em resultados/<rodada>/seed_<N>/modelos/
e grava em resultados/<rodada>/seed_<N>/imagens/ uma figura por modelo salvo (.pdf e .png): uma linha com
quatro painéis (t_D = 0.12, 0.23, 0.35, 0.47), com o otimizador e a iteração à esquerda.

Nomes dos arquivos:
    AdaBelief_iteration_N   época N do AdaBelief
    LBFGS_iteration_N       N-ésima avaliação da função no L-BFGS (cada iteração do L-BFGS faz várias)
O último LBFGS_iteration_N é o modelo final, com N = total de avaliações registrado em treino_log.txt;
são esses os painéis da figura das soluções finais do artigo.

Uso:
    python figura_perfis.py --rodadas convex non_convex concave --seed 42
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bl_comum import CASOS, PASTA_RESULTADOS, RODADAS_A, TEMPOS_PERFIS, carregar_modelo, pasta_rodada, prever, welge

X = np.linspace(0, 1, 1001)


def modelos_salvos(pasta_modelos, n_epocas, n_aval_lbfgs):
    """(arquivo, otimizador, iteração) dos modelos de uma rodada, em ordem de treino.

    O modelo final (modelo_adabelief_lbfgs.pt) leva o total de avaliações do L-BFGS. modelo_adabelief.pt
    fica de fora: é o mesmo estado de lbfgs_iter_00000 (o L-BFGS parte dele). Arquivos com iteração além
    do fim desta rodada (sobras de uma execução anterior na mesma pasta) são ignorados."""
    lista = []
    for arq in glob.glob(os.path.join(pasta_modelos, "*_iter_*.pt")):
        m = re.fullmatch(r"(adabelief|lbfgs)_iter_(\d+)\.pt", os.path.basename(arq))
        if not m:
            continue
        it = int(m.group(2))
        if m.group(1) == "adabelief" and it < n_epocas:
            lista.append((arq, "AdaBelief", it))
        elif m.group(1) == "lbfgs" and it < n_aval_lbfgs:
            lista.append((arq, "L-BFGS", it))
    lista.append((os.path.join(pasta_modelos, "modelo_adabelief_lbfgs.pt"), "L-BFGS", n_aval_lbfgs))
    return sorted(lista, key=lambda c: (c[1] != "AdaBelief", c[2]))


def n_avaliacoes_lbfgs(pasta):
    with open(os.path.join(pasta, "treino_log.txt"), encoding="utf-8") as fh:
        return int(re.search(r"avaliações: (\d+)", fh.read()).group(1))


def figura(modelo, W, otimizador, rotulo, destino):
    fig, axs = plt.subplots(1, 4, figsize=(20, 3.85), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.17, top=0.9, wspace=0.12)
    for ax, t in zip(axs, TEMPOS_PERFIS):
        ax.plot(X, W["sw_xt"](X, t), "b-", lw=2)
        ax.plot(X, prever(modelo, X, t), "r--", lw=2)
        ax.set_title(rf"$t_D = {t}$", fontsize=14)
        ax.set_xlabel(r"$x_D$", fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.05, 1.05)
        for borda in ax.spines.values():
            borda.set_linewidth(1.4)
            borda.set_color("black")
        ax.tick_params(width=1.2)
    axs[0].set_ylabel(r"$S_w(x_D, t_D)$", fontsize=12)
    fig.text(0.005, 0.53, otimizador, fontsize=13, fontweight="bold", ha="left", va="bottom")
    fig.text(0.005, 0.50, rotulo, fontsize=11, ha="left", va="top")
    for ext in ("pdf", "png"):
        fig.savefig(f"{destino}.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Perfis da PINN Variante A contra a solução analítica.")
    ap.add_argument("--rodadas", nargs="+", default=list(RODADAS_A), choices=list(RODADAS_A))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resultados", default=PASTA_RESULTADOS, help="pasta com <rodada>/seed_<N>/")
    a = ap.parse_args()

    for rodada in a.rodadas:
        c = CASOS[RODADAS_A[rodada][0]]
        W = welge(c)
        pasta = pasta_rodada(a.resultados, rodada, a.seed)
        pasta_imagens = os.path.join(pasta, "imagens")
        os.makedirs(pasta_imagens, exist_ok=True)
        lista = modelos_salvos(os.path.join(pasta, "modelos"), c["epocas"], n_avaliacoes_lbfgs(pasta))
        for arq, otimizador, it in lista:
            nome = f"{otimizador.replace('-', '')}_iteration_{it}"
            figura(carregar_modelo(arq), W, otimizador, f"Iteration {it}", os.path.join(pasta_imagens, nome))
        print(f"{rodada}: {len(lista)} figuras em {pasta_imagens}")


if __name__ == "__main__":
    main()
