# -*- coding: utf-8 -*-
"""
Pipeline completo da equação de Allen-Cahn com PINN:

    u_t - 0.0001 u_xx + 5u^3 - 5u = 0,   x ∈ [-1,1], t ∈ [0,1]
    u(0,x) = x^2 cos(pi x),  condições de contorno periódicas

Rede: MLP com tanh, 6 camadas ocultas de 128 neurônios.

Para cada estratégia de amostragem e cada semente:
  Fase 1 - treino com AdaBelief em mini-batch (Wight & Zhao, 2020: C0 = 100 na IC)
  Fase 2 - refinamento por reamostragem baseada no resíduo da EDP (tercis):
           mantém os pontos de resíduo médio + alto e completa com LHS, várias rodadas
  Fase 3 - L-BFGS full-batch nos pontos da última rodada
  Fase 4 - refinamento RAD (Wu et al., 2023) a partir do modelo da fase 3:
           AdaBelief com reamostragem adaptativa pelo resíduo + L-BFGS

Ao final, grava resumo.csv e imprime uma tabela com o erro L2 relativo de cada
etapa e as métricas do modelo final (após a fase 4) de cada rodada.

Resultado que reproduz: a rodada do artigo é a estratégia 'grid' com a semente 44
(MSE final 8.8081e-05, L2 relativo 1.3233e-02), que é o padrão do script. As
rodadas das outras sementes (42, 0, 1, 2, 3) usam a mesma estratégia, e o estudo
das estratégias de amostragem ('lhs', 'grid', 'random', 'sobol', semente 44) sai
com --estudo-colocacao.

Arquivo necessário na pasta do script: ac.mat (solução de referência, Raissi et al.)
Dependência extra: pip install adabelief-pytorch

Uso:
  python allen_cahn_pipeline.py                      rodada do artigo (grid, semente 44)
  python allen_cahn_pipeline.py --sementes 0         outra semente (aceita várias)
  python allen_cahn_pipeline.py --estudo-colocacao   as quatro estratégias de amostragem
  python allen_cahn_pipeline.py --estrategias lhs    estratégia(s) à escolha
  python allen_cahn_pipeline.py --saida PASTA        pasta de saída (padrão: resultados/
                                                     na pasta do script)

O pipeline completo leva algumas horas por rodada numa GPU.

Reprodução bit a bit. Cada rodada (estratégia, semente) começa redefinindo todas as
sementes, e os números sorteados não dependem de quais outras rodadas estão no mesmo
processo. Mesmo assim, o PRIMEIRO treino de um processo não dá os mesmos bits que a
mesma rodada treinada depois de outra no mesmo processo: na GPU, os gradientes do
primeiro backward do processo diferem no último bit, e a diferença cresce ao longo do
treino. As duas situações são, cada uma, reprodutíveis. Por isso:
  - a rodada do artigo (grid, semente 44) e as das outras sementes foram, cada uma, o
    primeiro treino do seu processo: rode uma semente por processo
    (--sementes 42, depois --sementes 0, ...), e não várias de uma vez;
  - no estudo das estratégias, 'lhs' foi treinada numa execução e 'grid', 'random' e
    'sobol' em outra, nessa ordem ('lhs' já estava na pasta de saída e foi só
    carregada). Para repetir essa sequência:
        python allen_cahn_pipeline.py --estrategias lhs
        python allen_cahn_pipeline.py --estudo-colocacao
    Com --estudo-colocacao numa pasta de saída vazia, 'grid' é o segundo treino do
    processo e não sai igual, bit a bit, à rodada do artigo.

Saídas na pasta de saída:
  config.json, resumo.csv (uma linha por rodada: L2 de cada etapa e L2_rel, MSE,
                           R2, MAD e max do modelo final)
  <estratégia>/semente_<s>/
    metricas.json, checkpoints.csv (métricas de cada checkpoint), historico_fase*.npz,
    pontos_rodada_<i>.npz, pontos_rad_ciclo_<c>.npz (pontos de colocação)
    checkpoints/  fase1_epoca_<e>.pth, fase1_final.pth,
                  fase2_rodada_<i>_epoca_<e>.pth, fase2_rodada_<i>.pth (melhor da rodada),
                  fase3_aval_<n>.pth, final.pth,
                  fase4_epoca_<e>.pth, fase4_melhor.pth, fase4_lbfgs_aval_<n>.pth, fase4_final.pth
    figuras/      cortes_<checkpoint>.png/.pdf (otimizador + época à esquerda),
                  cortes_todos_<etapa>.png/.pdf (checkpoints de cada etapa empilhados),
                  solucao_mapas, solucao_cortes, loss (fase 3), *_rad (fase 4),
                  rad_pontos_ciclos, rad_validacao

Se a execução for interrompida, rodar de novo retoma de onde parou (fase 1 e
fases 1-3 já concluídas são carregadas do disco; a fase 4 roda se ainda não
estiver no metricas.json). Pela mesma razão, uma rodada que já está na pasta de
saída não é treinada de novo: para refazê-la do zero, use outra pasta em --saida.
"""

import argparse
import os

# pasta do script: é onde fica ac.mat e, por padrão, a pasta de saída
pasta_script = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

# Sementes (--sementes). A rodada do artigo é a da semente 44, que foi a melhor entre
# 42, 43 e 44 numa versão anterior do pipeline, sem a fase 4 (RAD).
SEMENTES = [44]

# Estratégia de amostragem dos conjuntos base de pontos de colocação: fase 1 (N_F1),
# conjunto inicial da fase 2 (N_F2) e base fixa do RAD (RAD_N_UNIF). As partes
# adaptativas (complemento dos tercis, candidatos do RAD) e a validação do RAD são
# sempre LHS. Opções: 'lhs', 'grid', 'random', 'sobol' (--estrategias). A rodada do
# artigo usa 'grid'; --estudo-colocacao roda as quatro, nesta ordem: lhs, grid,
# random, sobol (ver "Reprodução bit a bit" no cabeçalho).
ESTRATEGIAS = ['grid']

# Determinismo bit a bit na GPU (mais lento, ~5-20%). Com False, a mesma semente
# sorteia os mesmos pontos e pesos iniciais, mas o resultado pode variar levemente.
DETERMINISTICO = True

ARQUIVO_REF = 'ac.mat'      # lido da pasta do script
PASTA_SAIDA = os.path.join(pasta_script, 'resultados')      # --saida

# Domínio
x_min, x_max = -1.0, 1.0
t_min, t_max = 0.0, 1.0

# Rede
LARGURA = 128
PROFUNDIDADE = 6            # n° de camadas ocultas

# Fase 1 - AdaBelief mini-batch
N_IC = 512
N_BC = 200
N_F1 = 30000
B_IC = 128
B_F = 2048
EPOCAS_FASE1 = 6000
LR_FASE1 = 5e-4
C0_FASE1 = 100              # peso da Loss_{ic}

# Fase 2 - refinamento por tercis
N_F2 = 10000
RODADAS_FASE2 = [(3e-4, 2000)] * 5     # (lr, épocas) de cada rodada
C0_FASE2 = 1
QUANTIL_CORTE = 0.33                   # descarta os pontos abaixo deste quantil do |resíduo|

# Fase 3 - L-BFGS
LBFGS_MAX_ITER = 10000
LBFGS_MAX_EVAL = 15000

# Fase 4 - RAD (Wu et al., 2023) a partir do modelo final da fase 3
# densidade p ∝ |r|^k / média(|r|^k) + c; pontos = base fixa (amostrada com a estratégia
# escolhida) + parte adaptativa sorteada de novo a cada ciclo; melhor modelo pela loss num
# conjunto fixo de validação
RAD_N_UNIF = 15000          # base uniforme fixa (estratégia escolhida; grade na rodada do artigo)
RAD_N_ADAPT = 15000         # parte adaptativa, reamostrada a cada ciclo
RAD_N_CAND = 100000         # candidatos avaliados a cada reamostragem
RAD_N_VAL = 20000           # pontos fixos de validação (nunca entram no treino)
RAD_K = 1.0
RAD_C = 1.0
RAD_CICLOS = 5
RAD_EPOCAS = 500            # épocas por ciclo
RAD_C0 = 100                # peso da Loss_{ic}
RAD_LR_INI = 1e-4           # decaimento cosseno até RAD_LR_FIM
RAD_LR_FIM = 1e-5
RAD_VAL_CADA = 100          # épocas entre avaliações na validação

LOG_CADA = 500              # épocas entre mensagens (fase 1); fase 2 usa LOG_CADA // 5

# Checkpoints intermediários
SALVAR_FASE1 = 500          # épocas
SALVAR_FASE2 = 200          # épocas dentro de cada rodada (e épocas da fase 4)
SALVAR_LBFGS = 500          # avaliações da função no L-BFGS

# =============================================================================

def opcoes_linha_de_comando():
    """Sementes, estratégias e pasta de saída. Sem argumentos, valem os padrões acima
    (rodada do artigo: estratégia 'grid', semente 44)."""
    ap = argparse.ArgumentParser(
        description="PINN (MLP tanh) para a equação de Allen-Cahn: AdaBelief, refinamento por "
                    "tercis do resíduo, L-BFGS e RAD. Sem argumentos, reproduz a rodada do "
                    "artigo (estratégia grid, semente 44).")
    ap.add_argument('--sementes', type=int, nargs='+', default=SEMENTES, metavar='S',
                    help="semente(s) a rodar (padrão: 44, a do artigo; as outras do artigo: 42 0 1 2 3). "
                         "Para reproduzir bit a bit, uma semente por execução (ver o cabeçalho do script)")
    grupo = ap.add_mutually_exclusive_group()
    grupo.add_argument('--estrategias', nargs='+', default=ESTRATEGIAS, metavar='E',
                       choices=['lhs', 'grid', 'random', 'sobol'],
                       help="estratégia(s) de amostragem dos pontos de colocação: lhs, grid, random, "
                            "sobol (padrão: grid, a do artigo)")
    grupo.add_argument('--estudo-colocacao', action='store_true',
                       help="roda as quatro estratégias (lhs, grid, random, sobol), como no estudo "
                            "dos pontos de colocação (para reproduzir bit a bit, rode antes "
                            "--estrategias lhs; ver o cabeçalho do script)")
    ap.add_argument('--saida', default=PASTA_SAIDA, metavar='PASTA',
                    help="pasta de saída (padrão: resultados/ na pasta do script)")
    return ap.parse_args()

if __name__ == '__main__':
    # lido aqui, antes de importar o torch, para que --help responda na hora
    args = opcoes_linha_de_comando()
    SEMENTES = args.sementes
    ESTRATEGIAS = ['lhs', 'grid', 'random', 'sobol'] if args.estudo_colocacao else args.estrategias
    PASTA_SAIDA = args.saida

if DETERMINISTICO:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # precisa vir antes de usar CUDA

import copy
import csv
import json
import math
import random
import time

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import adabelief_pytorch as ab
except ImportError:
    raise SystemExit("Instale o AdaBelief:  pip install adabelief-pytorch")

if DETERMINISTICO:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Rodando em =", device)
if device.type == 'cuda':
    print("GPU:", torch.cuda.get_device_name(0))
print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | determinístico={DETERMINISTICO}")


def ambiente():
    """Versões e hardware, para registrar junto dos resultados."""
    import platform
    from importlib.metadata import version
    amb = {'python': platform.python_version(), 'sistema': platform.platform(),
           'torch': torch.__version__, 'cuda': torch.version.cuda,
           'cudnn': torch.backends.cudnn.version(), 'numpy': np.__version__,
           'scipy': scipy.__version__, 'adabelief_pytorch': version('adabelief-pytorch'),
           'matplotlib': matplotlib.__version__, 'dispositivo': str(device),
           'deterministico': DETERMINISTICO}
    if device.type == 'cuda':
        amb['gpu'] = torch.cuda.get_device_name(0)
    return amb

def definir_semente(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

### Estrutura da Rede

class MLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, width=LARGURA, depth=PROFUNDIDADE, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x, t):
        z = torch.cat([x, t], dim=1)  # [N,2]
        return self.net(z)

### Latin Hypercubes Sampling

def lhs(n, lows, highs, device):
    d = len(lows)
    lows  = torch.tensor(lows,  dtype=torch.float32, device=device)
    highs = torch.tensor(highs, dtype=torch.float32, device=device)

    base = (torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
            + torch.rand(n, d, device=device)) / n

    out = torch.empty_like(base)
    for j in range(d):
        perm = torch.randperm(n, device=device)
        out[:, j] = base[perm, j]

    return lows + (highs - lows) * out

def forma_grid(n):
    """(nx, nt) com nx*nt = n exatamente, o mais próximo possível de quadrado (nx >= nt)."""
    nt = math.isqrt(n)
    while n % nt:
        nt -= 1
    return n // nt, nt

def amostrar(estrategia, n):
    """n pontos (x, t) no domínio. Só usa o gerador da GPU (ou nenhum), para que a
    inicialização da rede, sorteada no gerador da CPU, seja a mesma em todas as estratégias
    (numa máquina sem GPU os pontos saem do gerador da CPU e isso deixa de valer)."""
    lows, highs = [x_min, t_min], [x_max, t_max]
    if estrategia == 'lhs':
        return lhs(n, lows, highs, device)
    if estrategia == 'grid':
        nx, nt = forma_grid(n)
        gx, gt = torch.meshgrid(torch.linspace(x_min, x_max, nx, device=device),
                                torch.linspace(t_min, t_max, nt, device=device), indexing='ij')
        return torch.stack([gx.reshape(-1), gt.reshape(-1)], dim=1)
    if estrategia == 'random':
        u = torch.rand(n, 2, device=device)
    elif estrategia == 'sobol':
        # n não é potência de 2: perde-se parte do balanceamento, mas o N fica igual entre estratégias
        semente = int(torch.randint(0, 2**31 - 1, (1,), device=device).item())
        u = torch.quasirandom.SobolEngine(2, scramble=True, seed=semente).draw(n).to(device)
    else:
        raise ValueError(f'estratégia desconhecida: {estrategia}')
    lows = torch.tensor(lows, device=device)
    highs = torch.tensor(highs, device=device)
    return lows + (highs - lows) * u

### Definições físicas do problema

def ic_func(x):
    return x**2*torch.cos(torch.pi * x)

def pde_residual(model, x, t):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)
    u = model(x, t)

    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]

    return u_t - 0.0001 * u_xx + 5 * u ** 3 - 5 * u

def periodic_bc_loss(model, t_b, x_l = -1.0, x_r = 1.0):
    # avaliando a função e a derivada espacial nos dois extremos em uma única passada
    n = t_b.shape[0]
    x_lr = torch.cat([torch.full_like(t_b, x_l), torch.full_like(t_b, x_r)], dim=0).requires_grad_(True)
    t_lr = torch.cat([t_b, t_b], dim=0)
    u_lr = model(x_lr, t_lr)
    u_lr_x = torch.autograd.grad(u_lr, x_lr, torch.ones_like(u_lr), create_graph=True)[0]

    uL, uR = u_lr[:n], u_lr[n:]
    uL_x, uR_x = u_lr_x[:n], u_lr_x[n:]

    return ((uL - uR)**2).mean() + ((uL_x - uR_x)**2).mean()

### Referência (apenas para avaliar o erro; nunca entra no treino)

mat = scipy.io.loadmat(os.path.join(pasta_script, ARQUIVO_REF))
x_ref = mat['x'].squeeze(); t_ref = mat['tt'].squeeze(); U_ref = mat['uu']
X_ref, T_ref = np.meshgrid(x_ref, t_ref, indexing='ij')
X_ref_t = torch.from_numpy(X_ref).float().reshape(-1, 1).to(device)
T_ref_t = torch.from_numpy(T_ref).float().reshape(-1, 1).to(device)

def prever_ref(model):
    model.eval()
    with torch.no_grad():
        u = model(X_ref_t, T_ref_t).reshape(len(x_ref), len(t_ref)).cpu().numpy()
    model.train()
    return u

def metricas(model):
    d = prever_ref(model) - U_ref
    return {'L2_rel': float(np.linalg.norm(d) / np.linalg.norm(U_ref)),
            'MSE': float(np.mean(d**2)),
            'R2': float(1 - np.sum(d**2) / np.sum((U_ref - U_ref.mean())**2)),
            'MAD': float(np.mean(np.abs(d))),
            'max': float(np.abs(d).max())}

def fmt(m):
    return " | ".join(f"{k}={v:.4e}" for k, v in m.items())

### Fase 1 - AdaBelief mini-batch

def fase1(model, x_ic, t_ic, u_ic, t_bc, x_f, t_f, pasta):
    optimizer = ab.AdaBelief(model.parameters(), lr=LR_FASE1, eps=1e-16, betas=(0.9, 0.999),
                             weight_decouple=True, rectify=False, print_change_log=False)
    hist = {'t': [], 'ic': [], 'bc': [], 'f': []}

    perm_ic = torch.randperm(N_IC, device=device)
    pos_ic = 0
    inicio = time.time()

    for epoch in range(EPOCAS_FASE1):
        perm_f = torch.randperm(x_f.shape[0], device=device)
        for idx_f in perm_f.split(B_F):
            # mini-batch da IC, ciclando quando acabar
            if pos_ic >= N_IC:
                perm_ic = torch.randperm(N_IC, device=device)
                pos_ic = 0
            idx_ic = perm_ic[pos_ic:pos_ic + B_IC]
            pos_ic += B_IC

            optimizer.zero_grad()
            loss_ic = torch.mean((model(x_ic[idx_ic], t_ic[idx_ic]) - u_ic[idx_ic])**2)
            loss_bc = periodic_bc_loss(model, t_bc)
            loss_f = torch.mean(pde_residual(model, x_f[idx_f], t_f[idx_f])**2)
            loss = C0_FASE1 * loss_ic + loss_bc + loss_f
            loss.backward()
            optimizer.step()

        hist['t'].append(loss.item()); hist['ic'].append(loss_ic.item())
        hist['bc'].append(loss_bc.item()); hist['f'].append(loss_f.item())

        if (epoch + 1) % LOG_CADA == 0:
            print(f"  [fase 1] época {epoch+1}/{EPOCAS_FASE1} | loss={loss.item():.3e} | "
                  f"IC={loss_ic.item():.3e} | BC={loss_bc.item():.3e} | PDE={loss_f.item():.3e} | "
                  f"L2 rel={metricas(model)['L2_rel']:.4e} | {time.time() - inicio:.0f} s")
        if (epoch + 1) % SALVAR_FASE1 == 0:
            torch.save(model.state_dict(), os.path.join(pasta, 'checkpoints', f'fase1_epoca_{epoch+1}.pth'))

    np.savez(os.path.join(pasta, 'historico_fase1.npz'), **{k: np.array(v) for k, v in hist.items()})
    return time.time() - inicio

### Fase 2 - refinamento por tercis do resíduo da EDP

def refinar_por_residuo_medio_alto(model, x_f, t_f):
    model.eval()
    r_abs = pde_residual(model, x_f, t_f).detach().abs().view(-1)
    model.train()

    corte = torch.quantile(r_abs, QUANTIL_CORTE)
    mask = r_abs > corte
    x_mantidos, t_mantidos = x_f[mask], t_f[mask]

    N_f, N_mantidos = x_f.shape[0], x_mantidos.shape[0]
    if N_mantidos >= N_f:
        idx = torch.randperm(N_mantidos, device=device)[:N_f]
        x_novo, t_novo = x_mantidos[idx], t_mantidos[idx]
    else:
        XT_extra = lhs(N_f - N_mantidos, [x_min, t_min], [x_max, t_max], device)
        x_novo = torch.cat([x_mantidos, XT_extra[:, :1]], dim=0)
        t_novo = torch.cat([t_mantidos, XT_extra[:, 1:]], dim=0)

    print(f"  Refino: mantidos {N_mantidos} (resíduo médio+alto), {N_f - N_mantidos} novos via LHS | "
          f"|r| médio={r_abs.mean():.3e}, max={r_abs.max():.3e}")
    return x_novo.detach(), t_novo.detach()

def treinar_rodada(model, lr, epocas, x_ic, t_ic, u_ic, t_bc, x_f, t_f, hist, rodada, ao_fim_epoca=None):
    optimizer = ab.AdaBelief(model.parameters(), lr=lr, eps=1e-16, betas=(0.9, 0.999),
                             weight_decouple=True, rectify=False, print_change_log=False)
    best_loss = float('inf')
    log = max(LOG_CADA // 5, 1)

    for epoch in range(epocas):
        perm_f = torch.randperm(x_f.shape[0], device=device)
        for idx_f in perm_f.split(B_F):
            optimizer.zero_grad()
            loss_ic = torch.mean((model(x_ic, t_ic) - u_ic)**2)
            loss_bc = periodic_bc_loss(model, t_bc)
            loss_f = torch.mean(pde_residual(model, x_f[idx_f], t_f[idx_f])**2)
            loss = C0_FASE2 * loss_ic + loss_bc + loss_f
            loss.backward()
            optimizer.step()

        hist['t'].append(loss.item()); hist['ic'].append(loss_ic.item())
        hist['bc'].append(loss_bc.item()); hist['f'].append(loss_f.item())

        # melhor modelo pela loss da última batch da época (critério do refino original)
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        if ao_fim_epoca is not None:   # ex.: salvar checkpoints intermediários
            ao_fim_epoca(epoch)

        if (epoch + 1) % log == 0:
            print(f"  [rodada {rodada}] época {epoch+1}/{epocas} | loss={loss.item():.3e} | "
                  f"IC={loss_ic.item():.3e} | BC={loss_bc.item():.3e} | PDE={loss_f.item():.3e} | "
                  f"L2 rel={metricas(model)['L2_rel']:.4e}")

    # a próxima rodada parte do melhor modelo desta
    model.load_state_dict(best_state)
    return best_epoch, best_loss

### Fase 3 - L-BFGS

def fase3(model, x_ic, t_ic, u_ic, t_bc, x_f, t_f, pasta):
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=LBFGS_MAX_ITER,
                              max_eval=LBFGS_MAX_EVAL, history_size=200, tolerance_grad=1e-14,
                              tolerance_change=1e-16, line_search_fn='strong_wolfe')
    hist = {'t': [], 'ic': [], 'bc': [], 'f': []}

    def loss_total(guardar=False):
        loss_ic = torch.mean((model(x_ic, t_ic) - u_ic)**2)
        loss_bc = periodic_bc_loss(model, t_bc)
        loss_f = torch.mean(pde_residual(model, x_f, t_f)**2)
        loss = C0_FASE2 * loss_ic + loss_bc + loss_f
        if guardar:
            hist['t'].append(loss.item()); hist['ic'].append(loss_ic.item())
            hist['bc'].append(loss_bc.item()); hist['f'].append(loss_f.item())
        return loss

    def closure():
        lbfgs.zero_grad()
        loss = loss_total(guardar=True)
        loss.backward()
        n = len(hist['t'])
        if n % SALVAR_LBFGS == 0:
            torch.save(model.state_dict(), os.path.join(pasta, 'checkpoints', f'fase3_aval_{n}.pth'))
        return loss

    estado_antes = copy.deepcopy(model.state_dict())
    loss_antes = loss_total().item()
    inicio = time.time()
    lbfgs.step(closure)
    loss_depois = loss_total().item()
    print(f"  L-BFGS: {len(hist['t'])} avaliações em {time.time() - inicio:.1f} s | "
          f"loss full-batch {loss_antes:.3e} -> {loss_depois:.3e}")

    rejeitado = not loss_depois < loss_antes   # também cobre NaN
    if rejeitado:
        print("  L-BFGS não reduziu a loss; mantendo o modelo anterior")
        model.load_state_dict(estado_antes)
    return hist, rejeitado

### Fase 4 - refinamento RAD + L-BFGS

def residuo_abs(model, x, t, bloco=10000):
    # |r| ponto a ponto, em blocos e sem guardar o grafo (só para avaliação)
    return torch.cat([pde_residual(model, x[i:i+bloco], t[i:i+bloco]).detach().abs().view(-1)
                      for i in range(0, x.shape[0], bloco)])

def amostrar_rad(model, n, n_cand):
    """Sorteia n pontos (sem reposição) entre n_cand candidatos LHS, com p ∝ |r|^k / média + c."""
    XT = lhs(n_cand, [x_min, t_min], [x_max, t_max], device)
    x_c, t_c = XT[:, :1], XT[:, 1:]
    rk = residuo_abs(model, x_c, t_c) ** RAD_K
    idx = torch.multinomial(rk / rk.mean() + RAD_C, n, replacement=False)
    return x_c[idx], t_c[idx], rk

def fase4_rad(model, x_ic, t_ic, u_ic, t_bc, pasta, estrategia):
    pasta_ck = os.path.join(pasta, 'checkpoints')
    XT_unif = amostrar(estrategia, RAD_N_UNIF)
    x_unif, t_unif = XT_unif[:, :1], XT_unif[:, 1:]
    XT_val = lhs(RAD_N_VAL, [x_min, t_min], [x_max, t_max], device)
    x_val, t_val = XT_val[:, :1], XT_val[:, 1:]

    def loss_partes(x_f, t_f):
        loss_ic = torch.mean((model(x_ic, t_ic) - u_ic)**2)
        loss_bc = periodic_bc_loss(model, t_bc)
        loss_f = torch.mean(pde_residual(model, x_f, t_f)**2)
        return RAD_C0 * loss_ic + loss_bc + loss_f, loss_ic, loss_bc, loss_f

    def validacao():
        r = residuo_abs(model, x_val, t_val)
        with torch.no_grad():
            loss_ic = torch.mean((model(x_ic, t_ic) - u_ic)**2)
        return (RAD_C0 * loss_ic + periodic_bc_loss(model, t_bc).detach() + torch.mean(r**2)).item()

    best_val = validacao()
    best_state, best_epoca = copy.deepcopy(model.state_dict()), 0
    hist = {'t': [], 'ic': [], 'bc': [], 'f': []}
    hist_val = [(0, best_val, metricas(model)['L2_rel'])]
    print(f"  Modelo inicial: val={best_val:.3e} | L2 rel={hist_val[0][2]:.4e}")

    optimizer = ab.AdaBelief(model.parameters(), lr=RAD_LR_INI, eps=1e-16, betas=(0.9, 0.999),
                             weight_decouple=True, rectify=False, print_change_log=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RAD_CICLOS * RAD_EPOCAS,
                                                           eta_min=RAD_LR_FIM)
    epoca = 0
    inicio = time.time()
    for ciclo in range(1, RAD_CICLOS + 1):
        x_ad, t_ad, r_cand = amostrar_rad(model, RAD_N_ADAPT, RAD_N_CAND)
        x_f, t_f = torch.cat([x_unif, x_ad]), torch.cat([t_unif, t_ad])
        np.savez(os.path.join(pasta, f'pontos_rad_ciclo_{ciclo}.npz'),
                 x=x_ad.cpu().numpy().ravel(), t=t_ad.cpu().numpy().ravel())
        print(f"  Ciclo {ciclo}/{RAD_CICLOS} | resíduo dos candidatos: médio={r_cand.mean():.3e}, "
              f"max={r_cand.max():.3e}")

        for _ in range(RAD_EPOCAS):
            for idx_f in torch.randperm(x_f.shape[0], device=device).split(B_F):
                optimizer.zero_grad()
                loss, loss_ic, loss_bc, loss_f = loss_partes(x_f[idx_f], t_f[idx_f])
                loss.backward()
                optimizer.step()
            scheduler.step()
            epoca += 1
            hist['t'].append(loss.item()); hist['ic'].append(loss_ic.item())
            hist['bc'].append(loss_bc.item()); hist['f'].append(loss_f.item())

            if epoca % SALVAR_FASE2 == 0:
                torch.save(model.state_dict(), os.path.join(pasta_ck, f'fase4_epoca_{epoca}.pth'))
            if epoca % RAD_VAL_CADA == 0:
                val = validacao()
                l2 = metricas(model)['L2_rel']
                hist_val.append((epoca, val, l2))
                marca = ''
                if val < best_val:
                    best_val, best_state, best_epoca = val, copy.deepcopy(model.state_dict()), epoca
                    marca = ' *'
                print(f"  [RAD] época {epoca} | loss={loss.item():.3e} | IC={loss_ic.item():.3e} | "
                      f"BC={loss_bc.item():.3e} | PDE={loss_f.item():.3e} | val={val:.3e} | L2 rel={l2:.4e}{marca}")
    tempo_adab = time.time() - inicio

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(pasta_ck, 'fase4_melhor.pth'))
    m_melhor = metricas(model)
    print(f"  Melhor pela validação: época {best_epoca} | {fmt(m_melhor)}")

    # L-BFGS full-batch nos pontos do último ciclo; aceito só se melhorar a validação
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=LBFGS_MAX_ITER, max_eval=LBFGS_MAX_EVAL,
                              history_size=200, tolerance_grad=1e-14, tolerance_change=1e-16,
                              line_search_fn='strong_wolfe')
    hist3 = {'t': [], 'ic': [], 'bc': [], 'f': []}

    def closure():
        lbfgs.zero_grad()
        loss, loss_ic, loss_bc, loss_f = loss_partes(x_f, t_f)
        hist3['t'].append(loss.item()); hist3['ic'].append(loss_ic.item())
        hist3['bc'].append(loss_bc.item()); hist3['f'].append(loss_f.item())
        loss.backward()
        if len(hist3['t']) % SALVAR_LBFGS == 0:
            torch.save(model.state_dict(), os.path.join(pasta_ck, f"fase4_lbfgs_aval_{len(hist3['t'])}.pth"))
        return loss

    inicio = time.time()
    lbfgs.step(closure)
    val_lbfgs = validacao()
    rejeitado = not val_lbfgs < best_val
    print(f"  L-BFGS: {len(hist3['t'])} avaliações em {time.time() - inicio:.1f} s | "
          f"validação {best_val:.3e} -> {val_lbfgs:.3e}")
    if rejeitado:
        print("  L-BFGS não melhorou a validação; mantendo o melhor modelo do AdaBelief")
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(pasta_ck, 'fase4_final.pth'))

    np.savez(os.path.join(pasta, 'historico_fase4.npz'),
             **{f'adabelief_{k}': np.array(v) for k, v in hist.items()},
             **{f'lbfgs_{k}': np.array(v) for k, v in hist3.items()}, val=np.array(hist_val))
    return {'melhor_epoca': best_epoca, 'melhor': m_melhor, 'final': metricas(model),
            'lbfgs_avaliacoes': len(hist3['t']), 'lbfgs_rejeitado': rejeitado,
            'tempo_adabelief_s': tempo_adab, 'tempo_lbfgs_s': time.time() - inicio}

def figuras_rad(pasta):
    pasta_fig = os.path.join(pasta, 'figuras')
    fig, axes = plt.subplots(1, RAD_CICLOS, figsize=(3 * RAD_CICLOS, 3), sharey=True)
    for i, ax in enumerate(np.atleast_1d(axes), start=1):
        p = np.load(os.path.join(pasta, f'pontos_rad_ciclo_{i}.npz'))
        ax.scatter(p['t'], p['x'], s=0.3, alpha=0.4)
        ax.set_title(f'Ciclo {i}'); ax.set_xlabel(r'$t$')
        ax.set_xlim(t_min, t_max); ax.set_ylim(x_min, x_max)
    np.atleast_1d(axes)[0].set_ylabel(r'$x$')
    fig.tight_layout()
    salvar(fig, pasta_fig, 'rad_pontos_ciclos')

    hv = np.load(os.path.join(pasta, 'historico_fase4.npz'))['val']
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogy(hv[:, 0], hv[:, 1], 'o-', label='Loss de validação')
    ax.semilogy(hv[:, 0], hv[:, 2], 's-', label=r'Erro $L_2$ relativo')
    for i in range(1, RAD_CICLOS):
        ax.axvline(i * RAD_EPOCAS, color='gray', ls=':', lw=1)
    ax.set_xlabel('Épocas (RAD)'); ax.grid(True); ax.legend()
    fig.tight_layout()
    salvar(fig, pasta_fig, 'rad_validacao')

### Figuras

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def salvar(fig, pasta, nome):
    fig.savefig(os.path.join(pasta, f'{nome}.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(pasta, f'{nome}.pdf'), bbox_inches='tight')
    plt.close(fig)

def figuras_solucao(model, pasta, titulo, sufixo=''):
    u_pred = prever_ref(model)
    ext = [t_ref.min(), t_ref.max(), x_ref.min(), x_ref.max()]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, dados, tit, kw in [
        (axes[0], u_pred, titulo, dict(cmap='jet', vmin=U_ref.min(), vmax=U_ref.max())),
        (axes[1], U_ref, 'Referência', dict(cmap='jet', vmin=U_ref.min(), vmax=U_ref.max())),
        (axes[2], np.abs(u_pred - U_ref), 'Erro absoluto', dict(cmap='jet')),
    ]:
        im = ax.imshow(dados, extent=ext, origin='lower', aspect='auto', **kw)
        fig.colorbar(im, ax=ax)
        ax.set_title(tit); ax.set_xlabel(r'$t$'); ax.set_ylabel(r'$x$')
    fig.tight_layout()
    salvar(fig, pasta, f'solucao_mapas{sufixo}')

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, tv in zip(axes, [0.25, 0.50, 0.75, 1.00]):
        j = np.argmin(np.abs(t_ref - tv))
        ax.plot(x_ref, U_ref[:, j], 'r-', lw=2, label='Exata')
        ax.plot(x_ref, u_pred[:, j], 'b--', lw=2, label='PINN')
        ax.set_title(f'$t = {t_ref[j]:.2f}$'); ax.set_xlabel(r'$x$'); ax.grid(True)
    axes[0].set_ylabel(r'$u(x,t)$')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.25, wspace=0.1)
    salvar(fig, pasta, f'solucao_cortes{sufixo}')

def figura_loss(pasta, h1, h2, h3):
    fig, ax = plt.subplots(figsize=(5, 4))
    n1, n2 = len(h1['t']), len(h2['t'])
    for chave, rotulo in [('ic', r'$\mathcal{L}_{IC}$'), ('bc', r'$\mathcal{L}_{BC}$'),
                          ('f', r'$\mathcal{L}_{EDP}$'), ('t', r'$\mathcal{L}_{T}$')]:
        y = np.concatenate([h1[chave], h2[chave], h3[chave]])
        ax.loglog(np.arange(1, len(y) + 1), np.maximum(y, 1e-300), lw=1, label=rotulo)
    for xv in (n1, n1 + n2):
        ax.axvline(xv, color='gray', ls=':', lw=1)
    ax.set_xlabel('Épocas (fases 1 e 2) / avaliações (L-BFGS)')
    ax.set_ylabel('Loss')
    ax.grid(True); ax.legend()
    fig.tight_layout()
    salvar(fig, pasta, 'loss')

# Cortes exata x PINN com o otimizador e o passo à esquerda
TEMPOS_CORTES = [0.25, 0.50, 0.75, 1.00]
ESTILO_CORTES = {'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 11}

def linha_cortes(axes, u_pred, mostrar_x=True):
    for k, (ax, tv) in enumerate(zip(axes, TEMPOS_CORTES)):
        j = np.argmin(np.abs(t_ref - tv))
        ax.plot(x_ref, U_ref[:, j], 'b-', lw=2)
        ax.plot(x_ref, u_pred[:, j], 'r--', lw=2)
        ax.set_title(f'$t = {t_ref[j]:.2f}$')
        ax.set_xlim(-1, 1); ax.set_ylim(-1.15, 1.15)
        ax.set_xticks(np.arange(-1, 1.01, 0.25))
        ax.tick_params(labelsize=9)
        if mostrar_x:
            ax.set_xlabel('$x$')
        else:
            ax.tick_params(labelbottom=False)
        if k == 0:
            ax.set_ylabel('$u(x,t)$')
        else:
            ax.tick_params(labelleft=False)

def rotulo_cortes(fig, ax, otimizador, passo):
    # na margem esquerda da figura, centrado verticalmente na linha
    pos = ax.get_position()
    y = pos.y0 + pos.height / 2
    fig.text(0.005, y + 0.01, otimizador, fontsize=13, fontweight='bold', ha='left', va='bottom')
    fig.text(0.005, y, passo, fontsize=11, ha='left', va='top')

def lista_checkpoints(pasta, res):
    """(arquivo, otimizador, passo) de todos os checkpoints, na ordem do treino."""
    ck = os.path.join(pasta, 'checkpoints')
    def epocas(prefixo):
        return sorted(int(a[len(prefixo):-4]) for a in os.listdir(ck)
                      if a.startswith(prefixo) and a.endswith('.pth') and a[len(prefixo):-4].isdigit())

    lista = [(f'fase1_epoca_{e}.pth', 'AdaBelief', f'Epoch {e}') for e in epocas('fase1_epoca_')]
    inicio = EPOCAS_FASE1
    for i, (_, n_ep) in enumerate(RODADAS_FASE2, start=1):
        lista += [(f'fase2_rodada_{i}_epoca_{e}.pth', 'AdaBelief', f'Epoch {inicio + e}')
                  for e in epocas(f'fase2_rodada_{i}_epoca_')]
        melhor = res['fase2'][i - 1]['melhor_epoca']
        lista.append((f'fase2_rodada_{i}.pth', 'AdaBelief', f'Epoch {inicio + melhor}'))
        inicio += n_ep
    lista += [(f'fase3_aval_{n}.pth', 'L-BFGS', f'Evaluation {n}') for n in epocas('fase3_aval_')]
    lista.append(('final.pth', 'L-BFGS', f"Evaluation {res['fase3_avaliacoes']} (final)"
                  + ('\n(rejected)' if res['fase3_rejeitado'] else '')))

    if 'fase4' in res:
        r4 = res['fase4']
        lista += [(f'fase4_epoca_{e}.pth', 'AdaBelief + RAD', f'Epoch {e}') for e in epocas('fase4_epoca_')]
        lista.append(('fase4_melhor.pth', 'AdaBelief + RAD', f"Epoch {r4['melhor_epoca']}"))
        lista += [(f'fase4_lbfgs_aval_{n}.pth', 'L-BFGS (RAD)', f'Evaluation {n}')
                  for n in epocas('fase4_lbfgs_aval_')]
        lista.append(('fase4_final.pth', 'L-BFGS (RAD)', f"Evaluation {r4['lbfgs_avaliacoes']}"
                      + ('\n(rejected)' if r4['lbfgs_rejeitado'] else '')))
    return lista

def figuras_checkpoints(pasta, res):
    """Uma figura de cortes por checkpoint, uma com todos empilhados e checkpoints.csv."""
    saida = os.path.join(pasta, 'figuras')
    linhas = []
    with plt.rc_context(ESTILO_CORTES), \
         open(os.path.join(pasta, 'checkpoints.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['checkpoint', 'otimizador', 'passo', 'L2_rel', 'MSE', 'R2', 'MAD', 'max'])
        for arq, otim, passo in lista_checkpoints(pasta, res):
            model = MLP().to(device)
            model.load_state_dict(torch.load(os.path.join(pasta, 'checkpoints', arq), map_location=device))
            u_pred = prever_ref(model)
            m = metricas(model)
            w.writerow([arq, otim, passo.replace('\n', ' ')] +
                       [f'{m[k]:.6e}' for k in ('L2_rel', 'MSE', 'R2', 'MAD', 'max')])

            if not os.path.exists(os.path.join(saida, f'cortes_{arq[:-4]}.png')):
                fig, axes = plt.subplots(1, 4, figsize=(20, 3.8))
                linha_cortes(axes, u_pred)
                fig.subplots_adjust(left=0.14, right=0.99, wspace=0.12, bottom=0.15)
                rotulo_cortes(fig, axes[0], otim, passo)
                salvar(fig, saida, f'cortes_{arq[:-4]}')
            linhas.append((grupo_checkpoint(arq), u_pred, otim, passo))

        # uma figura empilhada por etapa (fase 1, cada rodada da fase 2, fase 3, fase 4)
        for g in dict.fromkeys(l[0] for l in linhas):
            sub = [l[1:] for l in linhas if l[0] == g]
            fig, axes = plt.subplots(len(sub), 4, figsize=(20, 3.4 * len(sub)), squeeze=False)
            for r, (u_pred, _, _) in enumerate(sub):
                linha_cortes(axes[r], u_pred, mostrar_x=(r == len(sub) - 1))
            fig.subplots_adjust(left=0.14, right=0.99, top=1 - 0.1 / len(sub),
                                bottom=0.15 / len(sub), wspace=0.12, hspace=0.3)
            for r, (_, otim, passo) in enumerate(sub):
                rotulo_cortes(fig, axes[r][0], otim, passo)
            salvar(fig, saida, f'cortes_todos_{g}')
    print(f"Figuras de {len(linhas)} checkpoints em {saida}")

def grupo_checkpoint(arq):
    if arq.startswith('fase2_rodada_'):
        return arq[:len('fase2_rodada_1')]
    if arq.startswith('fase4'):
        return 'fase4'
    if arq.startswith('fase3') or arq == 'final.pth':
        return 'fase3'
    return 'fase1'

### Execução por semente

def pontos_ic_bc(s):
    """Pontos de IC e BC da semente (os mesmos em todas as fases)."""
    definir_semente(s)
    x_ic = (torch.rand(N_IC, 1) * (x_max - x_min) + x_min).to(device)
    t_ic = torch.zeros_like(x_ic)
    u_ic = ic_func(x_ic)
    t_bc = (torch.rand(N_BC, 1) * (t_max - t_min) + t_min).to(device)
    return x_ic, t_ic, u_ic, t_bc

def rodar_semente(s, estrategia='lhs'):
    pasta = os.path.join(PASTA_SAIDA, estrategia, f'semente_{s}')
    os.makedirs(os.path.join(pasta, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(pasta, 'figuras'), exist_ok=True)
    arq_metricas = os.path.join(pasta, 'metricas.json')

    print(f"\n{'=' * 70}\nEstratégia {estrategia} | semente {s}\n{'=' * 70}")
    if os.path.exists(arq_metricas):
        print(f"Fases 1-3 já concluídas, carregando {arq_metricas}")
        with open(arq_metricas, encoding='utf-8') as f:
            res = json.load(f)
    else:
        res = fases_1a3(s, pasta, estrategia)
        with open(arq_metricas, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)

    # ---- Fase 4 ----
    if 'fase4' not in res:
        print("\nFase 4: RAD + L-BFGS a partir de final.pth")
        x_ic, t_ic, u_ic, t_bc = pontos_ic_bc(s)
        model = MLP().to(device)
        model.load_state_dict(torch.load(os.path.join(pasta, 'checkpoints', 'final.pth'), map_location=device))
        definir_semente(s + 200000)
        res['fase4'] = fase4_rad(model, x_ic, t_ic, u_ic, t_bc, pasta, estrategia)
        print(f"Fase 4: {fmt(res['fase4']['final'])}")
        with open(arq_metricas, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
        figuras_solucao(model, os.path.join(pasta, 'figuras'), f'PINN + RAD ({estrategia}, semente {s})',
                        sufixo='_rad')
        figuras_rad(pasta)

    figuras_checkpoints(pasta, res)
    return res

def fases_1a3(s, pasta, estrategia):
    pasta_ck = os.path.join(pasta, 'checkpoints')
    pasta_fig = os.path.join(pasta, 'figuras')
    x_ic, t_ic, u_ic, t_bc = pontos_ic_bc(s)
    res = {'semente': s, 'estrategia': estrategia}

    XT_f1 = amostrar(estrategia, N_F1)
    x_f1, t_f1 = XT_f1[:, :1], XT_f1[:, 1:]

    model = MLP().to(device)

    # ---- Fase 1 ----
    arq_fase1 = os.path.join(pasta_ck, 'fase1_final.pth')
    if os.path.exists(arq_fase1):
        print("Fase 1: já concluída, carregando", arq_fase1)
        model.load_state_dict(torch.load(arq_fase1, map_location=device))
        res['tempo_fase1_s'] = None
    else:
        print("Fase 1: AdaBelief mini-batch")
        res['tempo_fase1_s'] = fase1(model, x_ic, t_ic, u_ic, t_bc, x_f1, t_f1, pasta)
        torch.save(model.state_dict(), arq_fase1)
    res['fase1'] = metricas(model)
    print(f"Fase 1: {fmt(res['fase1'])}")

    # ---- Fase 2 ----
    # semente própria para a fase 2, para não depender de a fase 1 ter sido carregada do disco
    definir_semente(s + 100000)
    XT_f2 = amostrar(estrategia, N_F2)
    x_f, t_f = XT_f2[:, :1], XT_f2[:, 1:]

    print("\nFase 2: refinamento por tercis do resíduo")
    h2 = {'t': [], 'ic': [], 'bc': [], 'f': []}
    res['fase2'] = []
    inicio = time.time()
    for i, (lr, epocas) in enumerate(RODADAS_FASE2, start=1):
        print(f" Rodada {i}/{len(RODADAS_FASE2)} (lr={lr}, {epocas} épocas)")
        x_f, t_f = refinar_por_residuo_medio_alto(model, x_f, t_f)
        np.savez(os.path.join(pasta, f'pontos_rodada_{i}.npz'),
                 x=x_f.cpu().numpy().ravel(), t=t_f.cpu().numpy().ravel())

        def salvar_intermediario(epoch, i=i):
            if (epoch + 1) % SALVAR_FASE2 == 0:
                torch.save(model.state_dict(), os.path.join(pasta_ck, f'fase2_rodada_{i}_epoca_{epoch+1}.pth'))

        best_epoch, best_loss = treinar_rodada(model, lr, epocas, x_ic, t_ic, u_ic, t_bc,
                                               x_f, t_f, h2, i, salvar_intermediario)
        m = metricas(model)
        res['fase2'].append({**m, 'melhor_epoca': best_epoch + 1})
        torch.save(model.state_dict(), os.path.join(pasta_ck, f'fase2_rodada_{i}.pth'))
        print(f" Rodada {i}: melhor época {best_epoch + 1} (loss={best_loss:.3e}) | {fmt(m)}")
    res['tempo_fase2_s'] = time.time() - inicio

    # ---- Fase 3 ----
    print("\nFase 3: L-BFGS")
    inicio = time.time()
    h3, res['fase3_rejeitado'] = fase3(model, x_ic, t_ic, u_ic, t_bc, x_f, t_f, pasta)
    res['tempo_fase3_s'] = time.time() - inicio
    res['fase3_avaliacoes'] = len(h3['t'])
    res['fase3'] = metricas(model)
    torch.save(model.state_dict(), os.path.join(pasta_ck, 'final.pth'))
    print(f"Fase 3: {fmt(res['fase3'])}")

    # ---- Históricos e figuras ----
    arq_h1 = os.path.join(pasta, 'historico_fase1.npz')
    h1 = dict(np.load(arq_h1)) if os.path.exists(arq_h1) else {k: np.array([]) for k in h2}
    np.savez(os.path.join(pasta, 'historico_fase2.npz'), **{k: np.array(v) for k, v in h2.items()})
    np.savez(os.path.join(pasta, 'historico_fase3.npz'), **{k: np.array(v) for k, v in h3.items()})
    figuras_solucao(model, pasta_fig, f'PINN (semente {s})')
    figura_loss(pasta_fig, h1, h2, h3)
    return res

### Principal

if __name__ == '__main__':
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    with open(os.path.join(PASTA_SAIDA, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'config': {k: v for k, v in globals().items()
                              if k.isupper() and isinstance(v, (int, float, str, bool, list))},
                   'ambiente': ambiente()}, f, indent=2)

    resultados = [{'estrategia': e, **rodar_semente(s, e)} for e in ESTRATEGIAS for s in SEMENTES]

    # ---- Resumo ----
    etapas = (['fase1'] + [f'rodada_{i}' for i in range(1, len(RODADAS_FASE2) + 1)] +
              ['fase3', 'rad_melhor', 'rad_final'])

    def l2(r, etapa):
        if etapa.startswith('rodada_'):
            return r['fase2'][int(etapa.split('_')[1]) - 1]['L2_rel']
        if etapa.startswith('rad_'):
            return r['fase4'][etapa[4:]]['L2_rel']
        return r[etapa]['L2_rel']

    def final(r):
        # recalculado do checkpoint, para incluir métricas acrescentadas depois do treino (ex.: R2)
        model = MLP().to(device)
        model.load_state_dict(torch.load(os.path.join(PASTA_SAIDA, r['estrategia'], f"semente_{r['semente']}",
                                                      'checkpoints', 'fase4_final.pth'), map_location=device))
        return metricas(model)

    finais = [final(r) for r in resultados]
    chaves = ('L2_rel', 'MSE', 'R2', 'MAD', 'max')
    with open(os.path.join(PASTA_SAIDA, 'resumo.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['estrategia', 'semente'] + [f'L2_{e}' for e in etapas] + [f'{k}_final' for k in chaves])
        for r, m in zip(resultados, finais):
            w.writerow([r['estrategia'], r['semente']] + [f"{l2(r, e):.6e}" for e in etapas] +
                       [f"{m[k]:.6e}" for k in chaves])

    rotulos = [f"{r['estrategia']}/s{r['semente']}" for r in resultados]
    print(f"\n{'=' * 70}\nRESUMO - erro L2 relativo por etapa\n{'=' * 70}")
    print(f"{'etapa':>10s} | " + " | ".join(f"{x:>11s}" for x in rotulos))
    for e in etapas:
        print(f"{e:>10s} | " + " | ".join(f"{l2(r, e):11.4e}" for r in resultados))
    print("Modelo final (após RAD):")
    for k in chaves:
        print(f"{k:>10s} | " + " | ".join(f"{m[k]:11.4e}" for m in finais))
    print(f"\nResultados em {os.path.abspath(PASTA_SAIDA)}")
