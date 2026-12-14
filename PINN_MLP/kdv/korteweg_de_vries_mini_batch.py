import os
import argparse
import json
import time
import math
import random
from itertools import cycle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import torch.optim.lr_scheduler as lr_sched
from torch.utils.data import TensorDataset, DataLoader
import scipy.io

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import adabelief_pytorch as ab
except ImportError:
    raise ImportError("Pacote 'adabelief-pytorch' não encontrado. Instale com: pip install adabelief-pytorch")

PASTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))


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

ARQ_REF = os.path.join(PASTA_SCRIPT, 'KdV.mat')
if not os.path.exists(ARQ_REF):
    raise FileNotFoundError(
        f"Arquivo 'KdV.mat' não encontrado em {PASTA_SCRIPT}.\n"
        "Baixe em https://github.com/maziarraissi/PINNs/tree/master/main/Data e coloque nesta pasta."
    )

PASTA_SAIDA = os.path.abspath(args.saida) if args.saida else PASTA_SCRIPT
os.makedirs(PASTA_SAIDA, exist_ok=True)
os.chdir(PASTA_SAIDA)


PASTA_MODELOS    = os.path.join('modelos salvos', AMOSTRAGEM)
PASTA_PLOTS      = os.path.join('plotagens', AMOSTRAGEM)
PASTA_RESULTADOS = 'resultados'
os.makedirs(PASTA_MODELOS, exist_ok=True)
os.makedirs(PASTA_PLOTS, exist_ok=True)
os.makedirs(PASTA_RESULTADOS, exist_ok=True)

SALVAR_A_CADA = 500
ARQ_BEST_ADAM  = os.path.join(PASTA_MODELOS, 'best_model.pth')
ARQ_BEST_LBFGS = os.path.join(PASTA_MODELOS, 'best_model_lbfgs.pth')

def mostrar():
    plt.show(block=False)
    plt.pause(0.1)

def salvar_fig(nome, fig=None, dpi=300, pdf=False):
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


x_min = -1.0
x_max = 1.0
t_min = 0.0
t_max = 1.0

N_ic = 200
N_bc = 200
N_f0 = 20000


B_ic = 128
B_f = 2048



class MLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, width=128, depth=6, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x, t):
        z = torch.cat([x, t], dim=1)
        return self.net(z)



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


def amostrar_colocacao(metodo, n, lows, highs, seed=SEED):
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



def ic_func(x):
    return torch.cos(torch.pi * x)


def pde_residual(model, x, t):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)
    u = model(x, t)

    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx, x, torch.ones_like(u_xx), create_graph=True, retain_graph=True)[0]

    return u_t + u * u_x + 0.0025*u_xxx


def periodic_bc_loss(model, t_b, x_l=-1.0, x_r=1.0):
    xL = torch.ones_like(t_b) * x_l
    xR = torch.ones_like(t_b) * x_r
    uL = model(xL, t_b)
    uR = model(xR, t_b)

    xL_ = xL.clone().detach().requires_grad_(True)
    xR_ = xR.clone().detach().requires_grad_(True)
    uL_ = model(xL_, t_b)
    uR_ = model(xR_, t_b)

    uL_x = torch.autograd.grad(uL_, xL_, torch.ones_like(uL_), create_graph=True, retain_graph=True)[0]
    uR_x = torch.autograd.grad(uR_, xR_, torch.ones_like(uR_), create_graph=True, retain_graph=True)[0]

    return ((uL - uR)**2).mean() + ((uL_x - uR_x)**2).mean()


x_ic = torch.rand(N_ic, 1) * (x_max - x_min) + x_min
t_ic = torch.zeros_like(x_ic)
u_ic = ic_func(x_ic)

t_bc = torch.rand(N_bc, 1) * (t_max - t_min) + t_min

XT_f = amostrar_colocacao(AMOSTRAGEM, N_f0, [x_min, t_min], [x_max, t_max]).to(device)
N_f = XT_f.shape[0]
x_f = XT_f[:, 0:1]
t_f = XT_f[:, 1:2]


plt.figure(figsize=(4, 4))
plt.scatter(x_f.cpu().numpy(), t_f.cpu().numpy(), s=10, alpha=0.6, label='EDP')
plt.scatter(x_ic.cpu().numpy(), t_ic.cpu().numpy(), s=20, alpha=0.8, color='red', label='IC')
plt.scatter(torch.full_like(t_bc, x_min).cpu().numpy(), t_bc.cpu().numpy(), s=20, alpha=0.8, color='green', label='BC')
plt.scatter(torch.full_like(t_bc, x_max).cpu().numpy(), t_bc.cpu().numpy(), s=20, alpha=0.8, color='green')

plt.xlabel('x')
plt.ylabel('t')
plt.title(f'Pontos de Amostragem ({AMOSTRAGENS[AMOSTRAGEM]}, IC, BC)')
plt.grid(True)
plt.legend()
salvar_fig('pontos_amostragem')
mostrar()

ic_dataset = TensorDataset(x_ic, t_ic, u_ic)
ic_loader = DataLoader(ic_dataset, batch_size=B_ic, shuffle=True)

f_dataset = TensorDataset(x_f, t_f)
f_loader = DataLoader(f_dataset, batch_size=B_f, shuffle=True)

t_bc = t_bc.to(device)


def _fmt_ticks(casas):
    return FuncFormatter(lambda v, _: f'{v:.{casas}f}'.replace('-', '−'))

_mat_ref  = scipy.io.loadmat(ARQ_REF)
x_ref_kdv = np.asarray(_mat_ref['x']).squeeze()
t_ref_kdv = np.asarray(_mat_ref['tt']).squeeze()
U_ref_kdv = np.asarray(_mat_ref['uu'])

T_PERFIS = [0.25, 0.50, 0.75, 0.99]

def plot_perfis(model, metodo, rotulo, nome, dpi=300, pdf=False, exibir=False):
    estava_treinando = model.training
    model.eval()

    x_pinn = torch.linspace(x_min, x_max, 400).reshape(-1, 1).to(device)
    x_pinn_np = x_pinn.cpu().numpy().ravel()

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

    fig.text(0.001, 0.59, metodo, fontsize=13, fontweight='bold', ha='left', va='center')
    fig.text(0.001, 0.525, rotulo, fontsize=11, ha='left', va='center')

    salvar_fig(nome, fig=fig, dpi=dpi, pdf=pdf)

    if exibir:
        mostrar()
    else:
        plt.close(fig)

    if estava_treinando:
        model.train()

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

model = MLP().to(device)
optimizer = ab.AdaBelief(model.parameters(), lr=1e-3, eps=1e-16, betas=(0.9, 0.999), weight_decouple=True, rectify=False)

scheduler = lr_sched.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=1000,
    threshold=1e-4,
    min_lr=1e-6
)

epochs = 2000

loss_history_t  = []
loss_history_ic = []
loss_history_bc = []
loss_history_f  = []
best_loss = float('inf')

model.train()

ic_cycle = cycle(ic_loader)

t0_adam = time.perf_counter()

try:
    for epoch in range(epochs):

        for x_f_b, t_f_b in f_loader:
            x_f_b = x_f_b.to(device)
            t_f_b = t_f_b.to(device)

            x_ic_b, t_ic_b, u_ic_b = next(ic_cycle)
            x_ic_b = x_ic_b.to(device)
            t_ic_b = t_ic_b.to(device)
            u_ic_b = u_ic_b.to(device)

            optimizer.zero_grad()

            u_pred_ic = model(x_ic_b, t_ic_b)
            loss_ic = torch.mean((u_pred_ic - u_ic_b)**2)

            loss_bc = periodic_bc_loss(model, t_bc)

            f_b = pde_residual(model, x_f_b, t_f_b)
            loss_f = torch.mean(f_b**2)

            loss = 100 * loss_ic + loss_bc + loss_f

            loss.backward()
            optimizer.step()

        if not math.isfinite(loss.item()):
            print(f"Loss não finita no epoch {epoch+1}; interrompendo o AdaBelief.")
            break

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

        scheduler.step(loss.item())

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Loss_t={loss.item():.3e} | "
                  f"IC={loss_ic.item():.3e} | "
                  f"BC={loss_bc.item():.3e} | "
                  f"PDE={loss_f.item():.3e}")
except KeyboardInterrupt:
    print("\nTreino AdaBelief interrompido pelo usuário (Ctrl+C). Seguindo com o melhor modelo salvo.")

tempo_adam = time.perf_counter() - t0_adam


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

if not os.path.exists(ARQ_BEST_ADAM):
    raise RuntimeError(f"Nenhum checkpoint '{ARQ_BEST_ADAM}' foi salvo (treino interrompido cedo demais ou loss NaN desde o início).")

checkpoint = torch.load(ARQ_BEST_ADAM, map_location=device, weights_only=False)

model = MLP().to(device)
model.load_state_dict(checkpoint['model'])
print("Carregado modelo do AdaBelief salvo no epoch:", checkpoint['epoch'])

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

x_ic_all = x_ic.to(device)
t_ic_all = t_ic.to(device)
u_ic_all = u_ic.to(device)
t_bc_all = t_bc.to(device)
x_f_all  = x_f.to(device)
t_f_all  = t_f.to(device)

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

    lbfgs_loss_t.append((loss_ic + loss_bc + loss_f).item())
    lbfgs_loss_ic.append(loss_ic.item())
    lbfgs_loss_bc.append(loss_bc.item())
    lbfgs_loss_f.append(loss_f.item())

    loss.backward()
    return loss

estado_lbfgs = lbfgs_optimizer.state[lbfgs_optimizer.param_groups[0]['params'][0]]
t0_lbfgs = time.perf_counter()
try:
    for _ in range(LBFGS_MAX_ITER // SALVAR_A_CADA):
        n_antes = estado_lbfgs.get('n_iter', 0)
        lbfgs_optimizer.step(closure)
        n_iter = estado_lbfgs.get('n_iter', 0)

        arq = os.path.join(PASTA_MODELOS, f'lbfgs_iter_{n_iter:05d}.pth')
        torch.save({
            'model': model.state_dict(),
            'iter': n_iter,
            'loss': lbfgs_loss_t[-1] if lbfgs_loss_t else float('nan')
        }, arq)
        print(f"Checkpoint salvo: {arq}")
        plot_perfis(model, 'L-BFGS', f'Iteration {n_iter}', f'perfis_lbfgs_iter_{n_iter:05d}')

        if n_iter - n_antes < SALVAR_A_CADA:
            print(f"L-BFGS convergiu após {n_iter} iterações.")
            break
except KeyboardInterrupt:
    print("\nL-BFGS interrompido pelo usuário (Ctrl+C).")

tempo_lbfgs = time.perf_counter() - t0_lbfgs


with torch.no_grad():
    u_pred_ic = model(x_ic_all, t_ic_all)
    loss_ic = torch.mean((u_pred_ic - u_ic_all)**2)

with torch.enable_grad():
    loss_bc = periodic_bc_loss(model, t_bc_all)
    f = pde_residual(model, x_f_all, t_f_all)
    loss_f = torch.mean(f**2)

final_loss = (100 * loss_ic + loss_bc + loss_f).item()

print(f"L-BFGS final loss: {final_loss:.3e}")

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


plt.figure(figsize=(5, 4), dpi=150)
img = plt.pcolormesh(t_ref_kdv, x_ref_kdv, U_ref_kdv, cmap='jet', shading='auto')
cbar = plt.colorbar(img)
cbar.set_label(r'$u(t,x)$', fontsize=11)
plt.xlabel(r'$t$', fontsize=11)
plt.ylabel(r'$x$', fontsize=11)
plt.tight_layout()
salvar_fig('solucao_referencia', dpi=600)
mostrar()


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


plot_perfis(model, metodo_final, rotulo_final, 'perfis_final', dpi=600, pdf=True, exibir=True)


mse = np.mean((U_pred_ref_grid - U_ref_kdv)**2)
rmse = np.sqrt(mse)
mad = np.mean(np.abs(U_pred_ref_grid - U_ref_kdv))

print(f"MSE: {mse:.4e}")
print(f"RMSE: {rmse:.4e}")
print(f"MAD: {mad:.4e}")

diff_l2_norm = np.linalg.norm(U_pred_ref_grid - U_ref_kdv)
ref_l2_norm = np.linalg.norm(U_ref_kdv)
relative_l2_error = diff_l2_norm / ref_l2_norm

print(f"Absolute L2 Error: {diff_l2_norm:.4e}")
print(f"Relative L2 Error: {relative_l2_error:.4e}")

r2 = 1 - np.sum((U_pred_ref_grid - U_ref_kdv)**2) / np.sum((U_ref_kdv - U_ref_kdv.mean())**2)
print(f"R2: {r2:.6f}")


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

plt.show()
