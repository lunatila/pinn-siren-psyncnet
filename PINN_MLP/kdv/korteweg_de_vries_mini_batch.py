# -*- coding: utf-8 -*-
"""PINN (MLP com tanh) para a equação de Korteweg-de Vries, treinada com mini-batches.

Problema:
    u_t + u u_x + 0.0025 u_xxx = 0,   x em [-1, 1], t em [0, 1]
    u(x, 0) = cos(pi x), contorno periódico em x (u e u_x iguais em x = -1 e x = 1)

Método:
    rede MLP (x, t) -> u com 6 camadas ocultas de 128 neurônios e ativação tanh;
    200 pontos de condição inicial, 200 instantes de contorno e N_f0 = 20000 pontos de colocação;
    loss = 100 * L_IC + L_BC + L_EDP;
    AdaBelief por 2000 épocas (mini-batches de 2048 pontos de colocação e 128 de IC, contorno
    em full-batch), seguido de L-BFGS em full-batch (até 10000 iterações);
    o modelo final é comparado com a solução de referência KdV.mat (MSE, RMSE, MAD, erro L2 e R2).

Resultado que reproduz:
    sem argumentos (amostragem lhs, semente 42) roda a configuração do artigo, MSE = 1.7583e-04.
    As outras amostragens (grid, random, sobol) são as do estudo dos pontos de colocação: mesma rede,
    mesmo treino e mesmos pontos de IC/BC; só muda como os N_f0 pontos de colocação da EDP são
    distribuídos no domínio (ver rodar_avaliacao.py). As rodadas com outras sementes do artigo
    (42, 0, 1, 2, 3) usam a amostragem lhs e só trocam --seed.

Uso:
    python korteweg_de_vries_mini_batch.py                          # rodada do artigo (lhs, semente 42)
    python korteweg_de_vries_mini_batch.py lhs --seed 0 --saida sementes/seed_0
    python korteweg_de_vries_mini_batch.py sobol                    # outra amostragem: grid | lhs | random | sobol

Saídas (dentro da pasta de saída; padrão: a pasta deste script):
    modelos salvos/<amostragem>/        checkpoints .pth (AdaBelief e L-BFGS)
    plotagens/<amostragem>/             figuras .png/.pdf
    resultados/metricas_<amostragem>.json   métricas do modelo final

Dependências: torch, numpy, scipy, matplotlib e adabelief-pytorch (pip install adabelief-pytorch).
O arquivo KdV.mat (solução de referência) tem de estar na pasta deste script.
"""

import os
import argparse
import json
import time
import math
import random
from itertools import cycle  # para repetir os mini-batches da IC enquanto percorre os da EDP
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import torch.optim.lr_scheduler as lr_sched
from torch.utils.data import TensorDataset, DataLoader
import scipy.io

try:
    import adabelief_pytorch as ab
except ImportError:
    raise ImportError("Pacote 'adabelief-pytorch' não encontrado. Instale com: pip install adabelief-pytorch")

PASTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))

### Tipo de amostragem dos pontos de colocação, semente e pasta de saída (linha de comando)

AMOSTRAGENS = {
    'grid':   'Grid uniforme',
    'lhs':    'Latin Hypercube (LHS)',
    'random': 'Aleatória uniforme',
    'sobol':  'Sobol',
}

parser = argparse.ArgumentParser(
    description='PINN (MLP tanh) para a equação de Korteweg-de Vries com mini-batches. '
                'Sem argumentos, roda a configuração do artigo (amostragem lhs, semente 42).')
parser.add_argument('amostragem', nargs='?', default='lhs', type=str.lower, choices=list(AMOSTRAGENS),
                    help='amostragem dos pontos de colocação da EDP (padrão: lhs, a do artigo)')
parser.add_argument('--seed', type=int, default=42,
                    help='semente dos geradores aleatórios (padrão: 42, a do artigo)')
parser.add_argument('--saida', default=None,
                    help='pasta de saída, onde são criadas as subpastas "modelos salvos", "plotagens" e '
                         '"resultados" (padrão: a pasta deste script)')
args = parser.parse_args()

AMOSTRAGEM = args.amostragem
print("Amostragem dos pontos de colocação =", AMOSTRAGENS[AMOSTRAGEM])

# verifica a solução de referência ANTES de treinar (evita perder o treino no final)
ARQ_REF = os.path.join(PASTA_SCRIPT, 'KdV.mat')
if not os.path.exists(ARQ_REF):
    raise FileNotFoundError(
        f"Arquivo 'KdV.mat' não encontrado em {PASTA_SCRIPT}.\n"
        "Baixe em https://github.com/maziarraissi/PINNs/tree/master/main/Data e coloque nesta pasta."
    )

# todas as saídas (.pth, .png, .pdf, .json) ficam na pasta de saída; os caminhos abaixo são relativos a ela
PASTA_SAIDA = os.path.abspath(args.saida) if args.saida else PASTA_SCRIPT
os.makedirs(PASTA_SAIDA, exist_ok=True)
os.chdir(PASTA_SAIDA)

### Organização das saídas (uma subpasta por amostragem)

PASTA_MODELOS    = os.path.join('modelos salvos', AMOSTRAGEM)   # checkpoints .pth
PASTA_PLOTS      = os.path.join('plotagens', AMOSTRAGEM)        # figuras .png/.pdf
PASTA_RESULTADOS = 'resultados'                                 # métricas .json/.csv
os.makedirs(PASTA_MODELOS, exist_ok=True)
os.makedirs(PASTA_PLOTS, exist_ok=True)
os.makedirs(PASTA_RESULTADOS, exist_ok=True)

SALVAR_A_CADA = 500                # salva o modelo a cada N iterações (AdaBelief e L-BFGS)
ARQ_BEST_ADAM  = os.path.join(PASTA_MODELOS, 'best_model.pth')
ARQ_BEST_LBFGS = os.path.join(PASTA_MODELOS, 'best_model_lbfgs.pth')

def mostrar():
    # plt.show() bloqueia o script até a janela ser fechada; aqui não bloqueia
    plt.show(block=False)
    plt.pause(0.1)

def salvar_fig(nome, fig=None, dpi=300, pdf=False):
    # salva a figura em PASTA_PLOTS como <nome>.png (e <nome>.pdf, se pdf=True)
    fig = fig if fig is not None else plt.gcf()
    caminho = os.path.join(PASTA_PLOTS, nome)
    fig.savefig(caminho + '.png', dpi=dpi, bbox_inches='tight')
    print(f"Figura salva em: {caminho}.png")
    if pdf:
        fig.savefig(caminho + '.pdf', bbox_inches='tight')
        print(f"Figura salva em: {caminho}.pdf")

SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Rodando em =", device)

### Domínio e número de pontos de treino

x_min = -1.0
x_max = 1.0
t_min = 0.0
t_max = 1.0

N_ic = 200
N_bc = 200
N_f0 = 20000

### Tamanho dos mini-batches

B_ic = 128     # tamanho do mini-batch da IC
B_f = 2048     # tamanho do mini-batch da EDP

### Estrutura da Rede

# É uma rede MLP com 6 camadas ocultas (7 camadas lineares). Cada camada oculta tem 128 neurônios
# e ativação tanh.

class MLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, width=128, depth=6, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x, t):
        z = torch.cat([x, t], dim=1)  # [N,2]
        return self.net(z)

### Latin Hypercube Sampling

# n     - número de pontos desejados
# lows  - limites inferiores do domínio  [x_min, t_min]
# highs - limites superiores do domínio  [x_max, t_max]

def lhs(n, lows, highs, device, generator=None):
    d = len(lows)
    lows  = torch.tensor(lows,  dtype=torch.float32, device=device)
    highs = torch.tensor(highs, dtype=torch.float32, device=device)

    base = (torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
            + torch.rand(n, d, device=device, generator=generator)) / n

    out = torch.empty_like(base)
    for j in range(d):
        perm = torch.randperm(n, device=device, generator=generator)
        out[:, j] = base[perm, j]

    return lows + (highs - lows) * out

### Amostragem dos pontos de colocação

def amostrar_colocacao(metodo, n, lows, highs, seed=SEED):
    """
    Gera ~n pontos (x,t) no retângulo [lows, highs] (sempre na CPU, com gerador próprio
    semeado, para que os pontos sejam os mesmos em qualquer máquina) e retorna tensor (n,2).
      grid   : malha uniforme nx x nt, com espaçamento ~igual em x e t (inclui as bordas)
      lhs    : Latin Hypercube
      random : uniforme i.i.d.
      sobol  : sequência de Sobol embaralhada (scrambled)
    """
    g = torch.Generator().manual_seed(seed)
    lo = torch.tensor(lows,  dtype=torch.float32)
    hi = torch.tensor(highs, dtype=torch.float32)

    if metodo == 'grid':
        Lx, Lt = highs[0] - lows[0], highs[1] - lows[1]
        nx = max(2, round(math.sqrt(n * Lx / Lt)))
        nt = max(2, round(n / nx))
        xs = torch.linspace(lows[0], highs[0], nx)
        ts = torch.linspace(lows[1], highs[1], nt)
        X, T = torch.meshgrid(xs, ts, indexing='ij')
        XT = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
        print(f"Grid uniforme: {nx} (x) x {nt} (t) = {XT.shape[0]} pontos")
    elif metodo == 'lhs':
        XT = lhs(n, lows, highs, 'cpu', generator=g)
    elif metodo == 'random':
        XT = lo + (hi - lo) * torch.rand(n, 2, generator=g)
    elif metodo == 'sobol':
        sobol = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
        XT = lo + (hi - lo) * sobol.draw(n).float()
    else:
        raise ValueError(metodo)

    return XT

### Definições físicas do problema

# 1) Condição inicial:

def ic_func(x):
    return torch.cos(torch.pi * x)

# 2) Resíduo da EDP:

def pde_residual(model, x, t):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)
    u = model(x, t)

    # retain_graph=True para que o grafo não seja liberado depois das derivadas de primeira ordem
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx, x, torch.ones_like(u_xx), create_graph=True, retain_graph=True)[0]

    return u_t + u * u_x + 0.0025*u_xxx

# 3) Condições de contorno periódicas:

def periodic_bc_loss(model, t_b, x_l=-1.0, x_r=1.0):
    # avaliando a função nos extremos
    xL = torch.ones_like(t_b) * x_l
    xR = torch.ones_like(t_b) * x_r
    uL = model(xL, t_b)
    uR = model(xR, t_b)

    # avaliando as derivadas espaciais nos extremos
    xL_ = xL.clone().detach().requires_grad_(True)
    xR_ = xR.clone().detach().requires_grad_(True)
    uL_ = model(xL_, t_b)
    uR_ = model(xR_, t_b)

    # retain_graph=True para que o grafo não seja liberado
    uL_x = torch.autograd.grad(uL_, xL_, torch.ones_like(uL_), create_graph=True, retain_graph=True)[0]
    uR_x = torch.autograd.grad(uR_, xR_, torch.ones_like(uR_), create_graph=True, retain_graph=True)[0]

    return ((uL - uR)**2).mean() + ((uL_x - uR_x)**2).mean()

### Conjuntos iniciais - definindo a amostragem de pontos para treinamento

# 1) Condição inicial:
x_ic = torch.rand(N_ic, 1) * (x_max - x_min) + x_min
t_ic = torch.zeros_like(x_ic)
u_ic = ic_func(x_ic)

# 2) Condições de contorno:
t_bc = torch.rand(N_bc, 1) * (t_max - t_min) + t_min

# 3) Pontos de colocação da EDP, com a amostragem escolhida
XT_f = amostrar_colocacao(AMOSTRAGEM, N_f0, [x_min, t_min], [x_max, t_max]).to(device)
N_f = XT_f.shape[0]   # no grid pode diferir levemente de N_f0 (nx*nt)
x_f = XT_f[:, 0:1]
t_f = XT_f[:, 1:2]

### Figura dos pontos de treino (apenas para visualização)

plt.figure(figsize=(4, 4))
plt.scatter(x_f.cpu().numpy(), t_f.cpu().numpy(), s=10, alpha=0.6, label='EDP')
plt.scatter(x_ic.cpu().numpy(), t_ic.cpu().numpy(), s=20, alpha=0.8, color='red', label='IC')
plt.scatter(torch.full_like(t_bc, x_min).cpu().numpy(), t_bc.cpu().numpy(), s=20, alpha=0.8, color='green', label='BC')
plt.scatter(torch.full_like(t_bc, x_max).cpu().numpy(), t_bc.cpu().numpy(), s=20, alpha=0.8, color='green')  # sem label, para não repetir na legenda

plt.xlabel('x')
plt.ylabel('t')
plt.title(f'Pontos de Amostragem ({AMOSTRAGENS[AMOSTRAGEM]}, IC, BC)')
plt.grid(True)
plt.legend()
salvar_fig('pontos_amostragem')
mostrar()

# --- Dataset e Loader da IC ---
ic_dataset = TensorDataset(x_ic, t_ic, u_ic)
ic_loader = DataLoader(ic_dataset, batch_size=B_ic, shuffle=True)

# --- Dataset e Loader da EDP ---
f_dataset = TensorDataset(x_f, t_f)
f_loader = DataLoader(f_dataset, batch_size=B_f, shuffle=True)

# Contorno: full-batch
t_bc = t_bc.to(device)

### Perfis u(x,t) em instantes fixos: solução exata (azul) x PINN (vermelho tracejado)

def _fmt_ticks(casas):
    # formata com 'casas' decimais e sinal de menos tipográfico (−), como no padrão do matplotlib
    return FuncFormatter(lambda v, _: f'{v:.{casas}f}'.replace('-', '−'))

_mat_ref  = scipy.io.loadmat(ARQ_REF)
x_ref_kdv = np.asarray(_mat_ref['x']).squeeze()
t_ref_kdv = np.asarray(_mat_ref['tt']).squeeze()
U_ref_kdv = np.asarray(_mat_ref['uu'])          # shape (len(x), len(t))

T_PERFIS = [0.25, 0.50, 0.75, 0.99]             # instantes de cada painel

def plot_perfis(model, metodo, rotulo, nome, dpi=300, pdf=False, exibir=False):
    """
    Figura 1 x len(T_PERFIS): exata (azul) e PINN (vermelho tracejado),
    com o nome do método em negrito e o rótulo (ex.: 'Epoch 3000') à esquerda.
    Salva em PASTA_PLOTS/<nome>.png (e .pdf se pdf=True).
    """
    estava_treinando = model.training
    model.eval()

    x_pinn = torch.linspace(x_min, x_max, 400).reshape(-1, 1).to(device)
    x_pinn_np = x_pinn.cpu().numpy().ravel()

    # limites de y com 10% de folga em torno da solução exata
    u_lo, u_hi = U_ref_kdv.min(), U_ref_kdv.max()
    folga = 0.1 * (u_hi - u_lo)

    fig, axes = plt.subplots(1, len(T_PERFIS), figsize=(19.5, 3.75), sharey=True)

    for ax, t_val in zip(axes, T_PERFIS):
        j = np.argmin(np.abs(t_ref_kdv - t_val))
        ax.plot(x_ref_kdv, U_ref_kdv[:, j], color='blue', linewidth=2.5)

        with torch.no_grad():
            u_pinn = model(x_pinn, torch.full_like(x_pinn, t_val)).cpu().numpy().ravel()
        ax.plot(x_pinn_np, u_pinn, color='red', linestyle='--', linewidth=2.5)

        ax.set_title(rf'$t = {t_val:g}$', fontsize=14)
        ax.set_xlabel(r'$x$', fontsize=12)
        ax.set_xlim(x_min, x_max)
        ax.set_xticks(np.linspace(x_min, x_max, 9))
        ax.xaxis.set_major_formatter(_fmt_ticks(2))
        ax.tick_params(labelsize=10)

    axes[0].set_ylim(u_lo - folga, u_hi + folga)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.5))
    axes[0].yaxis.set_major_formatter(_fmt_ticks(1))
    axes[0].set_ylabel(r'$u(x,t)$', fontsize=12)

    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.14, top=0.92, wspace=0.13)

    # rótulo à esquerda: método em negrito + época/iteração
    fig.text(0.001, 0.59, metodo, fontsize=13, fontweight='bold', ha='left', va='center')
    fig.text(0.001, 0.525, rotulo, fontsize=11, ha='left', va='center')

    salvar_fig(nome, fig=fig, dpi=dpi, pdf=pdf)

    if exibir:
        mostrar()
    else:
        plt.close(fig)   # checkpoints: só salva, não abre janela

    if estava_treinando:
        model.train()

# re-semeia aqui para que a inicialização da rede e o embaralhamento dos mini-batches
# sejam idênticos em todas as amostragens (só os pontos de colocação mudam)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

model = MLP().to(device)
optimizer = ab.AdaBelief(model.parameters(), lr=1e-3, eps=1e-16, betas=(0.9, 0.999), weight_decouple=True, rectify=False)

scheduler = lr_sched.ReduceLROnPlateau(
    optimizer,
    mode='min',      # queremos minimizar a loss
    factor=0.5,      # multiplica o lr por 0.5 quando aciona
    patience=1000,   # se passar 1000 épocas sem melhorar, reduz
    threshold=1e-4,  # melhoria mínima para ser considerada “melhor”
    min_lr=1e-6      # não deixa o lr ficar menor que isso
)

epochs = 2000      # épocas do AdaBelief

loss_history_t  = []
loss_history_ic = []
loss_history_bc = []
loss_history_f  = []
best_loss = float('inf')

model.train()

# para repetir os mini-batches da IC enquanto percorre os da EDP
ic_cycle = cycle(ic_loader)

t0_adam = time.perf_counter()

# Ctrl+C interrompe só o treino AdaBelief; o script segue para o L-BFGS e os gráficos
try:
    for epoch in range(epochs):

        # 1) percorre todos os mini-batches da EDP
        for x_f_b, t_f_b in f_loader:
            x_f_b = x_f_b.to(device)
            t_f_b = t_f_b.to(device)

            # pega um batch de IC (ciclando se acabar)
            x_ic_b, t_ic_b, u_ic_b = next(ic_cycle)
            x_ic_b = x_ic_b.to(device)
            t_ic_b = t_ic_b.to(device)
            u_ic_b = u_ic_b.to(device)

            optimizer.zero_grad()

            # ---- IC (mini-batch) ----
            u_pred_ic = model(x_ic_b, t_ic_b)
            loss_ic = torch.mean((u_pred_ic - u_ic_b)**2)

            # ---- BC (full-batch) ----
            loss_bc = periodic_bc_loss(model, t_bc)

            # ---- EDP (mini-batch) ----
            f_b = pde_residual(model, x_f_b, t_f_b)
            loss_f = torch.mean(f_b**2)

            # peso 100 na loss da IC
            loss = 100 * loss_ic + loss_bc + loss_f

            loss.backward()
            optimizer.step()

        # se a loss divergir (NaN/inf), para o treino e usa o melhor modelo salvo
        if not math.isfinite(loss.item()):
            print(f"Loss não finita no epoch {epoch+1}; interrompendo o AdaBelief.")
            break

        # 2) logging 1x por epoch (valores do ÚLTIMO mini-batch do epoch, não a média das batches)
        loss_history_t.append(loss.item())
        loss_history_ic.append(loss_ic.item())
        loss_history_bc.append(loss_bc.item())
        loss_history_f.append(loss_f.item())

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch
            }
            torch.save(best_state, ARQ_BEST_ADAM)

        # checkpoint periódico
        if (epoch + 1) % SALVAR_A_CADA == 0:
            arq = os.path.join(PASTA_MODELOS, f'adabelief_epoch_{epoch+1:05d}.pth')
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'loss': loss.item()
            }, arq)
            print(f"Checkpoint salvo: {arq}")
            plot_perfis(model, 'AdaBelief', f'Epoch {epoch+1}', f'perfis_adabelief_epoch_{epoch+1:05d}')

        scheduler.step(loss.item())   # ele olha a loss total (do último mini-batch) desse epoch

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Loss_t={loss.item():.3e} | "
                  f"IC={loss_ic.item():.3e} | "
                  f"BC={loss_bc.item():.3e} | "
                  f"PDE={loss_f.item():.3e}")
except KeyboardInterrupt:
    print("\nTreino AdaBelief interrompido pelo usuário (Ctrl+C). Seguindo com o melhor modelo salvo.")

tempo_adam = time.perf_counter() - t0_adam

### Histórico da loss no treino com AdaBelief

plt.figure(figsize=(4, 4))

plt.plot(loss_history_ic, label=r'$\mathcal{L}_{IC}$')
plt.plot(loss_history_bc, label=r'$\mathcal{L}_{BC}$')
plt.plot(loss_history_f, label=r'$\mathcal{L}_{EDP}$')
plt.plot(loss_history_t, label=r'$\mathcal{L}_{T}$')
plt.yscale('log')
plt.xscale('log')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
salvar_fig('loss_adabelief')
mostrar()

# 1) Carrega o melhor modelo salvo pelo AdaBelief
if not os.path.exists(ARQ_BEST_ADAM):
    raise RuntimeError(f"Nenhum checkpoint '{ARQ_BEST_ADAM}' foi salvo (treino interrompido cedo demais ou loss NaN desde o início).")

# weights_only=False: o checkpoint também guarda o estado do otimizador (PyTorch >= 2.6 bloquearia)
checkpoint = torch.load(ARQ_BEST_ADAM, map_location=device, weights_only=False)

# ATENÇÃO: esta segunda construção da rede consome números do gerador aleatório (inicialização
# dos pesos, logo sobrescritos pelo checkpoint). Ela é mantida para preservar a sequência de
# números aleatórios da rodada do artigo.
model = MLP().to(device)
model.load_state_dict(checkpoint['model'])
print("Carregado modelo do AdaBelief salvo no epoch:", checkpoint['epoch'])

# 2) Cria o L-BFGS a partir desse modelo carregado
# O L-BFGS roda em blocos de SALVAR_A_CADA iterações (o estado/histórico é mantido entre
# blocos), para salvar um checkpoint ao fim de cada bloco. Total = LBFGS_MAX_ITER.
LBFGS_MAX_ITER = 10000
lbfgs_optimizer = torch.optim.LBFGS(
    model.parameters(),
    lr=0.01,
    max_iter=SALVAR_A_CADA,
    max_eval=SALVAR_A_CADA * 5,
    history_size=50,
    tolerance_grad=1e-7,
    tolerance_change=1e-9,
    line_search_fn='strong_wolfe'
)

model.train()

# dados completos no device
x_ic_all = x_ic.to(device)
t_ic_all = t_ic.to(device)
u_ic_all = u_ic.to(device)
t_bc_all = t_bc.to(device)
x_f_all  = x_f.to(device)
t_f_all  = t_f.to(device)

# --- histórico do L-BFGS ---
lbfgs_loss_t  = []
lbfgs_loss_ic = []
lbfgs_loss_bc = []
lbfgs_loss_f  = []

def closure():
    lbfgs_optimizer.zero_grad()

    u_pred_ic = model(x_ic_all, t_ic_all)
    loss_ic = torch.mean((u_pred_ic - u_ic_all)**2)

    loss_bc = periodic_bc_loss(model, t_bc_all)

    f = pde_residual(model, x_f_all, t_f_all)
    loss_f = torch.mean(f**2)

    loss = 100*loss_ic + loss_bc + loss_f

    # registrar histórico (com loss total SEM o peso 100 da IC)
    lbfgs_loss_t.append((loss_ic + loss_bc + loss_f).item())
    lbfgs_loss_ic.append(loss_ic.item())
    lbfgs_loss_bc.append(loss_bc.item())
    lbfgs_loss_f.append(loss_f.item())

    loss.backward()
    return loss

# Executa o L-BFGS (Ctrl+C interrompe só esta etapa)
estado_lbfgs = lbfgs_optimizer.state[lbfgs_optimizer.param_groups[0]['params'][0]]
t0_lbfgs = time.perf_counter()
try:
    for _ in range(LBFGS_MAX_ITER // SALVAR_A_CADA):
        n_antes = estado_lbfgs.get('n_iter', 0)
        lbfgs_optimizer.step(closure)
        n_iter = estado_lbfgs.get('n_iter', 0)

        # checkpoint periódico
        arq = os.path.join(PASTA_MODELOS, f'lbfgs_iter_{n_iter:05d}.pth')
        torch.save({
            'model': model.state_dict(),
            'iter': n_iter,
            'loss': lbfgs_loss_t[-1] if lbfgs_loss_t else float('nan')
        }, arq)
        print(f"Checkpoint salvo: {arq}")
        plot_perfis(model, 'L-BFGS', f'Iteration {n_iter}', f'perfis_lbfgs_iter_{n_iter:05d}')

        # menos iterações que o bloco = o L-BFGS convergiu (tolerâncias atingidas)
        if n_iter - n_antes < SALVAR_A_CADA:
            print(f"L-BFGS convergiu após {n_iter} iterações.")
            break
except KeyboardInterrupt:
    print("\nL-BFGS interrompido pelo usuário (Ctrl+C).")

tempo_lbfgs = time.perf_counter() - t0_lbfgs

# calcular a loss final apenas uma vez, SEM chamar closure de novo

# 1) Parte que não precisa de autograd (IC)
with torch.no_grad():
    u_pred_ic = model(x_ic_all, t_ic_all)
    loss_ic = torch.mean((u_pred_ic - u_ic_all)**2)

# 2) Parte que precisa de autograd (contorno + EDP)
with torch.enable_grad():
    loss_bc = periodic_bc_loss(model, t_bc_all)
    f = pde_residual(model, x_f_all, t_f_all)
    loss_f = torch.mean(f**2)

# mesmo peso usado no AdaBelief (100*IC), senão a comparação com best_loss não é justa
final_loss = (100 * loss_ic + loss_bc + loss_f).item()

print(f"L-BFGS final loss: {final_loss:.3e}")

# salvar se for melhor; senão volta para o melhor modelo do AdaBelief
if math.isfinite(final_loss) and final_loss < best_loss:
    best_loss = final_loss
    torch.save(model.state_dict(), ARQ_BEST_LBFGS)
    print("Novo melhor modelo salvo após L-BFGS.")
    metodo_final, rotulo_final = 'L-BFGS', f"Iteration {estado_lbfgs.get('n_iter', 0)}"
else:
    model.load_state_dict(checkpoint['model'])
    metodo_final, rotulo_final = 'AdaBelief', f"Epoch {checkpoint['epoch'] + 1}"
    print("L-BFGS não melhorou o melhor modelo anterior; usando o modelo do AdaBelief.")

model.eval()

### Histórico da loss: AdaBelief (um valor por época) seguido do L-BFGS (um valor por avaliação)

full_loss_t  = loss_history_t  + lbfgs_loss_t
full_loss_ic = loss_history_ic + lbfgs_loss_ic
full_loss_bc = loss_history_bc + lbfgs_loss_bc
full_loss_f  = loss_history_f  + lbfgs_loss_f

iters = np.arange(1, len(full_loss_t) + 1)

plt.figure(figsize=(4,4))

plt.loglog(iters, full_loss_ic, label=r'$\mathcal{L}_{IC}$')
plt.loglog(iters, full_loss_bc, label=r'$\mathcal{L}_{BC}$')
plt.loglog(iters, full_loss_f,  label=r'$\mathcal{L}_{EDP}$')
plt.loglog(iters, full_loss_t,  label=r'$\mathcal{L}_T$')

plt.xlabel('Épocas')
plt.ylabel('Loss')

plt.legend()
plt.grid()
plt.tight_layout()

salvar_fig('loss_history', dpi=300, pdf=True)
mostrar()

### Mapa da solução da PINN em uma malha 200 x 200

n_pts = 200
x_plot = torch.linspace(x_min, x_max, n_pts).reshape(-1, 1)
t_plot = torch.linspace(t_min, t_max, n_pts).reshape(-1, 1)

X_grid, T_grid = torch.meshgrid(x_plot.squeeze(), t_plot.squeeze(), indexing='xy')
X_flat = X_grid.reshape(-1, 1).to(device)
T_flat = T_grid.reshape(-1, 1).to(device)

with torch.no_grad():
    U_pred_grid = model(X_flat, T_flat).reshape(n_pts, n_pts).cpu().numpy()

plt.figure(figsize=(5, 4))
plt.imshow(U_pred_grid.T, extent=[t_min, t_max, x_min, x_max], origin='lower', aspect='auto', cmap='jet')
plt.colorbar(label='u(x,t)')
plt.xlabel('t')
plt.ylabel('x')
salvar_fig('solucao_pinn')
mostrar()

### Mapa da solução de referência (KdV.mat, já carregada acima em x_ref_kdv, t_ref_kdv e U_ref_kdv)

plt.figure(figsize=(5, 4), dpi=150)
img = plt.pcolormesh(t_ref_kdv, x_ref_kdv, U_ref_kdv, cmap='jet', shading='auto')
cbar = plt.colorbar(img)
cbar.set_label(r'$u(t,x)$', fontsize=11)
plt.xlabel(r'$t$', fontsize=11)
plt.ylabel(r'$x$', fontsize=11)
plt.tight_layout()
salvar_fig('solucao_referencia', dpi=600)
mostrar()

### Predição do modelo final na malha da solução de referência e mapa do erro absoluto

X_ref_grid, T_ref_grid = np.meshgrid(x_ref_kdv, t_ref_kdv, indexing='ij')
X_ref_flat = torch.from_numpy(X_ref_grid).float().reshape(-1, 1).to(device)
T_ref_flat = torch.from_numpy(T_ref_grid).float().reshape(-1, 1).to(device)

with torch.no_grad():
    U_pred_ref_flat = model(X_ref_flat, T_ref_flat)
U_pred_ref_grid = U_pred_ref_flat.reshape(len(x_ref_kdv), len(t_ref_kdv)).cpu().numpy()

erro_absoluto = np.abs(U_pred_ref_grid - U_ref_kdv)

plt.figure(figsize=(5, 4))
im = plt.imshow(
    erro_absoluto,
    extent=[t_ref_kdv.min(), t_ref_kdv.max(), x_ref_kdv.min(), x_ref_kdv.max()],
    origin='lower',
    aspect='auto',
    cmap='jet'
)
cbar = plt.colorbar(im)
cbar.set_label('Erro absoluto')
plt.xlabel('t')
plt.ylabel('x')
salvar_fig('erro_absoluto', dpi=1200, pdf=True)
mostrar()

### Perfis do modelo final (melhor entre AdaBelief e L-BFGS), em alta resolução e em PDF vetorial

plot_perfis(model, metodo_final, rotulo_final, 'perfis_final', dpi=600, pdf=True, exibir=True)

### Métricas do modelo final contra a solução de referência (na malha de KdV.mat)

# Erro quadrático médio (MSE), sua raiz (RMSE) e erro absoluto médio (MAD)
mse = np.mean((U_pred_ref_grid - U_ref_kdv)**2)
rmse = np.sqrt(mse)
mad = np.mean(np.abs(U_pred_ref_grid - U_ref_kdv))

print(f"MSE: {mse:.4e}")
print(f"RMSE: {rmse:.4e}")
print(f"MAD: {mad:.4e}")

# Erro L2 absoluto (norma da diferença) e relativo (dividido pela norma da referência)
diff_l2_norm = np.linalg.norm(U_pred_ref_grid - U_ref_kdv)
ref_l2_norm = np.linalg.norm(U_ref_kdv)
relative_l2_error = diff_l2_norm / ref_l2_norm

print(f"Absolute L2 Error: {diff_l2_norm:.4e}")
print(f"Relative L2 Error: {relative_l2_error:.4e}")

# Coeficiente de determinação R² = 1 - SS_res / SS_tot
r2 = 1 - np.sum((U_pred_ref_grid - U_ref_kdv)**2) / np.sum((U_ref_kdv - U_ref_kdv.mean())**2)
print(f"R2: {r2:.6f}")

### Salva as métricas desta amostragem (lidas por rodar_avaliacao.py para a tabela comparativa)

resultados = {
    'amostragem':     AMOSTRAGEM,
    'nome':           AMOSTRAGENS[AMOSTRAGEM],
    'N_f':            int(N_f),
    'mse':            float(mse),
    'rmse':           float(rmse),
    'mad':            float(mad),
    'l2_abs':         float(diff_l2_norm),
    'l2_rel':         float(relative_l2_error),
    'r2':             float(r2),
    'loss_final':     float(best_loss),
    'modelo_final':   f"{metodo_final} ({rotulo_final})",
    'epoca_best_adam': int(checkpoint['epoch']) + 1,
    'iter_lbfgs':     int(estado_lbfgs.get('n_iter', 0)),
    'tempo_adam_s':   round(tempo_adam, 1),
    'tempo_lbfgs_s':  round(tempo_lbfgs, 1),
}
arq_res = os.path.join(PASTA_RESULTADOS, f'metricas_{AMOSTRAGEM}.json')
with open(arq_res, 'w', encoding='utf-8') as fp:
    json.dump(resultados, fp, indent=2, ensure_ascii=False)
print(f"Métricas salvas em: {arq_res}")

# mantém as janelas dos gráficos abertas até o usuário fechá-las
plt.show()
