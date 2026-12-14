"""Figuras de cortes da rodada final do Allen-Cahn (grade + RAD, semente 44), no estilo das figuras do artigo.

NÃO treina nada: carrega os checkpoints de uma rodada de allen_cahn_pipeline.py (por padrão
resultados/grid/semente_44/ na pasta do script, que é a rodada do artigo) e ac.mat (pasta do script).
O desenho segue figuras_solucao() de allen_cahn_pipeline.py (fonte, tempos), com as cores das outras figuras
do artigo (referência em azul contínuo, PINN em vermelho tracejado), sem grade e com o otimizador e o passo
à esquerda. Para cada figura, imprime o MSE do checkpoint contra a referência.

  - solucao_cortes_rad.{png,pdf}: modelo final (fase4_final.pth = L-BFGS da fase 4, N = avaliações lidas de
    historico_fase4.npz), com legenda "Analytical / PINN", 3 tempos. Com a pasta de saída padrão, substitui a
    figura de mesmo nome gravada pelo pipeline (a do pipeline tem grade e 4 tempos).
  - AdaBelief_iteration_4000 e AdaBelief_iteration_6000.{png,pdf}: fase 1 (AdaBelief), épocas 4000 e 6000,
    3 tempos, sem legenda.
  - LBFGS_iteration_<N>.{png,pdf}: linha de baixo da Fig. S11 do material suplementar: o mesmo modelo final,
    com 4 tempos e com legenda.
  - AdaBelief_iteration_2000 e AdaBelief_iteration_5000.{png,pdf}: linhas de cima da Fig. S11, com 4 tempos,
    sem grade e sem legenda. Esses dois estados NÃO vêm de allen_cahn_pipeline.py: são checkpoints
    (adabelief_model_epoch_2000.pth e adabelief_model_epoch_5000.pth) de uma versão anterior do pipeline, sem
    RAD, como diz a legenda da figura. Só são desenhados se a pasta desses checkpoints for dada em
    --checkpoints-antigos.

Uso (depois de rodar allen_cahn_pipeline.py):
  python figura_cortes_final.py
  python figura_cortes_final.py --pasta PASTA_DA_RODADA --saida PASTA_DAS_FIGURAS
"""
import argparse
import os

AC_DIR = os.path.dirname(os.path.abspath(__file__))   # pasta do script, onde está ac.mat

ap = argparse.ArgumentParser(
    description="Figuras de cortes (referência x PINN) do Allen-Cahn a partir dos checkpoints de uma rodada "
                "de allen_cahn_pipeline.py. Não treina nada.")
ap.add_argument("--pasta", default=os.path.join(AC_DIR, "resultados", "grid", "semente_44"),
                help="pasta da rodada, com checkpoints/ e historico_fase4.npz "
                     "(padrão: resultados/grid/semente_44 na pasta do script)")
ap.add_argument("--saida", default=None, metavar="PASTA",
                help="pasta onde gravar as figuras (padrão: figuras/ dentro da pasta da rodada)")
ap.add_argument("--checkpoints-antigos", default=None, metavar="PASTA",
                help="pasta com adabelief_model_epoch_2000.pth e adabelief_model_epoch_5000.pth da versão "
                     "anterior do pipeline (linhas de cima da Fig. S11); sem esta opção, elas não são feitas")
args = ap.parse_args()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn

PASTA = args.pasta
if not os.path.isfile(os.path.join(PASTA, "historico_fase4.npz")):
    raise SystemExit(f"Rodada não encontrada em {PASTA}: rode antes allen_cahn_pipeline.py ou indique --pasta.")
SAIDA = args.saida or os.path.join(PASTA, "figuras")
os.makedirs(SAIDA, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):   # igual a allen_cahn_pipeline.py (LARGURA = 128, PROFUNDIDADE = 6)
    def __init__(self, in_dim=2, out_dim=1, width=128, depth=6, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


mat = scipy.io.loadmat(os.path.join(AC_DIR, "ac.mat"))
x_ref, t_ref, U_ref = mat["x"].squeeze(), mat["tt"].squeeze(), mat["uu"]
X_ref, T_ref = np.meshgrid(x_ref, t_ref, indexing="ij")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
TEMPOS = [0.50, 0.75, 1.00]   # as figuras de três tempos não mostram t = 0.25


def prever(ckpt):
    """ckpt: nome em PASTA/checkpoints ou caminho completo; aceita state_dict puro ou {'model': ...}."""
    caminho = ckpt if os.path.isabs(ckpt) else os.path.join(PASTA, "checkpoints", ckpt)
    estado = torch.load(caminho, map_location=device, weights_only=False)
    model = MLP().to(device)
    model.load_state_dict(estado["model"] if "model" in estado else estado)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_ref).float().reshape(-1, 1).to(device),
                     torch.from_numpy(T_ref).float().reshape(-1, 1).to(device)).reshape(len(x_ref), len(t_ref)).cpu().numpy()


def figura(ckpt, otimizador, passo, nome, legenda, tempos=TEMPOS):
    u_pred = prever(ckpt)
    print(f"{os.path.basename(ckpt)}: MSE {np.mean((u_pred - U_ref) ** 2):.6e}")
    fig, axes = plt.subplots(1, len(tempos), figsize=(3.4 * len(tempos), 2.7), sharey=True)
    for ax, tv in zip(axes, tempos):
        j = np.argmin(np.abs(t_ref - tv))
        ax.plot(x_ref, U_ref[:, j], "b-", lw=2, label="Analytical")     # referência: azul contínuo
        ax.plot(x_ref, u_pred[:, j], "r--", lw=2, label="PINN")         # PINN: vermelho tracejado
        ax.set_title(f"$t = {t_ref[j]:.2f}$"); ax.set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$u(x,t)$")
    if legenda:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.18 if len(tempos) == 3 else 0.14, bottom=0.31 if legenda else 0.21, wspace=0.1)
    fig.text(0.005, 0.56, otimizador, fontsize=13, fontweight="bold", ha="left", va="bottom")
    fig.text(0.005, 0.53, f"Iteration {passo}", fontsize=11, ha="left", va="top")
    caminho = os.path.join(SAIDA, nome)
    fig.savefig(caminho + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(caminho + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("  gravado:", caminho + ".{png,pdf}")


# modelo final: L-BFGS da fase 4 (aceito); o passo é o nº de avaliações registradas
n_aval_lbfgs = len(np.load(os.path.join(PASTA, "historico_fase4.npz"))["lbfgs_t"])
figura("fase4_final.pth", "L-BFGS", n_aval_lbfgs, "solucao_cortes_rad", legenda=True)
for ep in (4000, 6000):
    figura(f"fase1_epoca_{ep}.pth", "AdaBelief", ep, f"AdaBelief_iteration_{ep}", legenda=False)

# Fig. S11 do suplementar, linhas de cima: AdaBelief nas épocas 2000 e 5000 da versão anterior do pipeline
# (sem RAD). Esses checkpoints não são gerados por allen_cahn_pipeline.py; só entram com --checkpoints-antigos.
# Quatro tempos, como a linha do L-BFGS da figura do artigo; sem grade e sem legenda.
if args.checkpoints_antigos:
    ANTIGO = os.path.abspath(args.checkpoints_antigos)
    for ep in (2000, 5000):
        figura(os.path.join(ANTIGO, f"adabelief_model_epoch_{ep}.pth"), "AdaBelief", ep,
               f"AdaBelief_iteration_{ep}", legenda=False, tempos=[0.25, 0.50, 0.75, 1.00])
# linha de baixo da Fig. S11: modelo final (L-BFGS da fase 4), também com 4 tempos e com legenda
figura("fase4_final.pth", "L-BFGS", n_aval_lbfgs, f"LBFGS_iteration_{n_aval_lbfgs}", legenda=True,
       tempos=[0.25, 0.50, 0.75, 1.00])
