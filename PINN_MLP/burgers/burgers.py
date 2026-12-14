"""PINN (MLP com tanh) para a equação de Burgers: u_t + u u_x - nu u_xx = 0, nu = 0.01/pi,
x em [-1, 1], t em [0, 1], u(x, 0) = -sin(pi x), u(-1, t) = u(1, t) = 0.
Treinamento em duas fases: AdaBelief (warm-up) + L-BFGS (refino).

Este arquivo é o módulo-base dos outros scripts da pasta (rede, perda, treino, leitura da
solução de referência e métricas):
    burgers_colocacao.py     -> rodada do artigo (rede 5 x 30, LHS, N_f = 10 000) e estudo de colocação
    burgers_figura_final.py  -> figura da solução final

Rodado sozinho, treina a configuração-base (rede 5 x 20, colocação em malha 400 x 400), que NÃO é a
rodada final do artigo.

Uso:
    python burgers.py                           # treina, avalia e compara com a referência
    python burgers.py --seed 0                  # outra semente
    python burgers.py --saida pasta/de/saida    # outra pasta de saída
    python burgers.py --apenas-avaliar          # carrega o modelo salvo e só avalia

Saída (padrão: resultados/rodada_base/seed_<semente>/ ao lado deste script): burgers_pinn_BEST.pt,
checkpoints_adabelief/, checkpoints_lbfgs/ e as figuras. As métricas são impressas na tela.

Referência: burgers_shock.mat (github.com/maziarraissi/PINNs), lido da pasta deste script.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # precisa vir antes de importar torch

import argparse

import matplotlib
matplotlib.use("Agg")  # execução sem display interativo
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
from adabelief_pytorch import AdaBelief
from scipy.interpolate import RectBivariateSpline


# ============================================================
# 1) CONFIGURAÇÕES
# ============================================================
SEED = 42                  # semente do artigo (padrão de --seed em todos os scripts)

# Problema físico
NU = 0.01 / np.pi          # viscosidade
X_MIN, X_MAX = -1.0, 1.0
T_MIN, T_MAX = 0.0, 1.0

# Malhas
N_X, N_T = 400, 400        # treino e avaliação

# Arquitetura
HIDDEN_WIDTH = 20
N_HIDDEN_LAYERS = 5

# Fase 1: AdaBelief
EPOCHS_WARM = 5000         # ajuste livre: 3k–15k (artigo: 5000)
LR_WARM = 1e-3
CLIP_GRAD_MAX = 1.0
PRINT_EVERY_ADABELIEF = 200
SAVE_EVERY_ADABELIEF = 500

# Fase 2: L-BFGS
LBFGS_MAX_ITER = 50000
PRINT_EVERY_LBFGS = 100
SAVE_EVERY_LBFGS = 300

# Caminhos (relativos à pasta deste script)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REFERENCE_PATH = os.path.join(BASE_DIR, "burgers_shock.mat")  # github.com/maziarraissi/PINNs


def pasta_saida_padrao(seed):
    """Pasta de saída padrão da rodada-base: resultados/rodada_base/seed_<semente>/."""
    return os.path.join(BASE_DIR, "resultados", "rodada_base", f"seed_{seed}")


# Saídas da rodada-base; main() redefine as quatro conforme --seed/--saida
OUTPUT_DIR = pasta_saida_padrao(SEED)
CKPT_DIR_ADABELIEF = os.path.join(OUTPUT_DIR, "checkpoints_adabelief")
CKPT_DIR_LBFGS = os.path.join(OUTPUT_DIR, "checkpoints_lbfgs")
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "burgers_pinn_BEST.pt")


# ============================================================
# 2) UTILITÁRIOS
# ============================================================
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_fig(name, formats=("png",), dpi=200):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for fmt in formats:
        plt.savefig(os.path.join(OUTPUT_DIR, f"{name}.{fmt}"), dpi=dpi, bbox_inches="tight")
    plt.close()


# ============================================================
# 3) REDE NEURAL
# ============================================================
class PINN(nn.Module):
    def __init__(self, width=HIDDEN_WIDTH, n_hidden=N_HIDDEN_LAYERS):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]          # entrada: (x, t)
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))                 # saída: u
        # O nome "hidden" é mantido para compatibilidade com checkpoints antigos
        self.hidden = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.hidden(torch.cat([x, t], dim=1))


# ============================================================
# 4) FÍSICA: condições inicial/de fronteira e resíduo da EDP
# ============================================================
def condicao_inicial(x):
    return -torch.sin(np.pi * x)


def condicao_fronteira(x, t):
    return torch.zeros_like(t)


def edp_residual(x, t, model, nu=NU):
    x.requires_grad = True
    t.requires_grad = True

    u = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]       # du/dt
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]       # du/dx
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]  # d²u/dx²

    return u_t + u * u_x - nu * u_xx


# ============================================================
# 5) PONTOS DE TREINO
# ============================================================
def make_grid(n_x, n_t, device):
    """Malha (x, t) achatada com indexação 'xy' (linhas = t, colunas = x)."""
    x = torch.linspace(X_MIN, X_MAX, n_x)
    t = torch.linspace(T_MIN, T_MAX, n_t)
    X, T = torch.meshgrid(x, t, indexing="xy")
    return X.reshape(-1, 1).to(device), T.reshape(-1, 1).to(device)


def make_training_points(device):
    x = torch.linspace(X_MIN, X_MAX, N_X).view(-1, 1).to(device)  # condição inicial
    t = torch.linspace(T_MIN, T_MAX, N_T).view(-1, 1).to(device)  # fronteiras
    x_f, t_f = make_grid(N_X, N_T, device)                         # colocação da EDP
    return x, t, x_f, t_f


# ============================================================
# 6) FUNÇÃO DE PERDA (usada pelo AdaBelief e pelo L-BFGS)
# ============================================================
def compute_losses(model, pts):
    x, t, x_f, t_f = pts

    # Condição inicial
    loss_ic = torch.mean((model(x, torch.zeros_like(x)) - condicao_inicial(x)) ** 2)

    # Condições de fronteira
    x_left, x_right = torch.full_like(t, -1), torch.full_like(t, 1)
    loss_bc = torch.mean(
        (model(x_left, t) - condicao_fronteira(x_left, t)) ** 2 +
        (model(x_right, t) - condicao_fronteira(x_right, t)) ** 2
    )

    # Resíduo da EDP
    loss_pde = torch.mean(edp_residual(x_f, t_f, model) ** 2)

    return loss_ic + loss_bc + loss_pde, loss_ic, loss_bc, loss_pde


# ============================================================
# 7) TREINAMENTO
# ============================================================
class TrainingTracker:
    """Guarda o histórico das perdas e o melhor estado do modelo."""

    def __init__(self):
        self.history = {"total": [], "ic": [], "bc": [], "pde": []}
        self.best = {"loss": float("inf"), "iter": -1, "phase": "", "state": None}

    def __len__(self):
        return len(self.history["total"])

    def record(self, model, losses, iteration, phase):
        for key, value in zip(("total", "ic", "bc", "pde"), losses):
            self.history[key].append(float(value.detach().cpu()))

        if self.history["total"][-1] < self.best["loss"]:
            self.best.update(
                loss=self.history["total"][-1], iter=iteration, phase=phase,
                state={k: v.detach().clone() for k, v in model.state_dict().items()},
            )

    def log(self, label):
        h, b = self.history, self.best
        print(f"[{label}] Total {h['total'][-1]:.3e} | IC {h['ic'][-1]:.3e} | "
              f"BC {h['bc'][-1]:.3e} | PDE {h['pde'][-1]:.3e} | "
              f"Best {b['loss']:.3e} ({b['phase']})")

    def save_best_ckpt(self, path, **meta):
        torch.save({**meta, "best_loss_upto": self.best["loss"],
                    "model_state_dict": self.best["state"]}, path)

    def restore_best(self, model):
        if self.best["state"] is not None:
            model.load_state_dict(self.best["state"])


def train_adabelief(model, pts, tracker, ckpt_dir=None):
    """ckpt_dir=None desativa os checkpoints periódicos."""
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    opt = AdaBelief(model.parameters(), lr=LR_WARM, eps=1e-16,
                    betas=(0.9, 0.999), weight_decay=1e-6, rectify=False)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=500, min_lr=1e-6)

    model.train()
    for epoch in range(1, EPOCHS_WARM + 1):
        opt.zero_grad()
        losses = compute_losses(model, pts)
        losses[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_MAX)
        opt.step()
        scheduler.step(float(losses[0].detach().cpu()))

        tracker.record(model, losses, iteration=epoch, phase="AdaBelief")

        if epoch % PRINT_EVERY_ADABELIEF == 0:
            tracker.log(f"AdaBelief ep {epoch:6d}")
        if ckpt_dir and epoch % SAVE_EVERY_ADABELIEF == 0:
            tracker.save_best_ckpt(
                os.path.join(ckpt_dir, f"adabelief_best_upto_ep{epoch}.pt"),
                optimizer="AdaBelief", epoch=epoch)

    tracker.restore_best(model)  # parte do melhor ponto do warm-up


def train_lbfgs(model, pts, tracker, ckpt_dir=None):
    """ckpt_dir=None desativa os checkpoints periódicos."""
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    optimizer = optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=LBFGS_MAX_ITER, max_eval=LBFGS_MAX_ITER,
        history_size=50, tolerance_grad=1e-9, tolerance_change=1e-9,
        line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        losses = compute_losses(model, pts)
        losses[0].backward()

        k = len(tracker)  # índice global (continua a contagem do AdaBelief)
        tracker.record(model, losses, iteration=k, phase="LBFGS")

        if k % PRINT_EVERY_LBFGS == 0:
            tracker.log(f"LBFGS it {k:6d}")
        if ckpt_dir and k % SAVE_EVERY_LBFGS == 0:
            tracker.save_best_ckpt(
                os.path.join(ckpt_dir, f"lbfgs_best_upto_step_{k}.pt"),
                optimizer="LBFGS", step=k)
        return losses[0]

    model.train()
    optimizer.step(closure)


def train(model, device, model_path, save_ckpts=True, seed=SEED):
    """Treina (AdaBelief + L-BFGS), restaura o melhor estado e salva o modelo.

    `seed` só é gravada junto do modelo; a semente é aplicada por quem chama (set_seed).
    """
    pts = make_training_points(device)
    tracker = TrainingTracker()

    train_adabelief(model, pts, tracker, CKPT_DIR_ADABELIEF if save_ckpts else None)
    train_lbfgs(model, pts, tracker, CKPT_DIR_LBFGS if save_ckpts else None)

    best = tracker.best
    print("Treino concluído.")
    print(f"Melhor perda geral: {best['loss']:.3e} ({best['phase']}) @ it/ep {best['iter']}")
    tracker.restore_best(model)

    torch.save({"seed": seed, "best_loss": best["loss"], "best_phase": best["phase"],
                "model_state_dict": best["state"]}, model_path)
    print(f"Modelo salvo em {model_path}")
    return tracker


# ============================================================
# 8) GRÁFICOS
# ============================================================
def plot_losses(history):
    plt.figure(figsize=(4, 4), dpi=150)
    plt.plot(history["ic"], label=r"$\mathcal{L}_{IC}$")
    plt.plot(history["bc"], label=r"$\mathcal{L}_{BC}$")
    plt.plot(history["pde"], label=r"$\mathcal{L}_{F}$")
    plt.plot(history["total"], label=r"$\mathcal{L}_{T}$")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Número de treinamento")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.grid()
    save_fig("perdas_burgers")


def plot_pinn_solution(x_test, t_test, u_pred):
    plt.figure(figsize=(5, 4))
    plt.imshow(u_pred, extent=[-1, 1, 0, 1], origin="lower", aspect="auto", cmap="jet")
    plt.contourf(x_test, t_test, u_pred, levels=250, cmap="jet")
    plt.colorbar(label="u(t, x)")
    plt.xlabel("t")
    plt.ylabel("x")
    plt.grid(True)
    save_fig("solucao_pinn_burgers")


def plot_time_slices(x, t, u_pred, time_indices=(0,)):
    plt.figure(figsize=(5, 3))
    for i in time_indices:
        plt.plot(x, u_pred[i], label=f"t = {t[i]:.2f}")
    plt.xlabel("x")
    plt.ylabel("|Erro|")
    plt.title("Solução do modelo")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_fig("corte_t0_burgers")


def plot_reference(x_ref, t_ref, usol_ref):
    X, T = np.meshgrid(x_ref, t_ref, indexing="ij")
    plt.figure(figsize=(6, 5), dpi=150)
    cp = plt.contourf(T, X, usol_ref, levels=250, cmap="jet")
    plt.colorbar(cp, label="u(t,x)")
    plt.xlabel("t")
    plt.ylabel("x")
    save_fig("solucao_referencia_burgers", formats=("png", "pdf"), dpi=300)


def plot_interpolated_reference(x_new, t_new, usol):
    plt.figure(figsize=(5, 4), dpi=150)
    plt.imshow(usol, extent=[x_new[0], x_new[-1], t_new[0], t_new[-1]],
               origin="lower", aspect="auto", cmap="jet")
    plt.colorbar(label="u(t,x)")
    plt.xlabel("t")
    plt.ylabel("x")
    save_fig("usol_interpolada_alta_res", formats=("png", "pdf"), dpi=300)


def plot_abs_error(x_new, t_new, diff):
    plt.figure(figsize=(5, 4), dpi=150)
    plt.imshow(diff, extent=[x_new[0], x_new[-1], t_new[0], t_new[-1]],
               origin="lower", aspect="auto", cmap="jet")
    plt.colorbar(label="|u_(x,t) - u_sol(x,t)|")
    plt.xlabel("x")
    plt.ylabel("t")
    save_fig("diferenca_solucoes_alta_res", formats=("png", "pdf"), dpi=300)


# ============================================================
# 9) AVALIAÇÃO E COMPARAÇÃO COM A REFERÊNCIA
# ============================================================
def predict_on_grid(model, device):
    """Retorna (x, t, u) com shape (N_T, N_X): linhas = t, colunas = x."""
    x_test, t_test = make_grid(N_X, N_T, device)
    model.eval()
    with torch.no_grad():
        u_pred = model(x_test, t_test)
    shape = (N_T, N_X)
    return (x_test.cpu().numpy().reshape(shape),
            t_test.cpu().numpy().reshape(shape),
            u_pred.cpu().numpy().reshape(shape))


def load_reference():
    """Carrega burgers_shock.mat e interpola para a malha de avaliação.

    Retorna (x_ref, t_ref, usol_ref) originais, (x_new, t_new) e u_ref com
    shape (N_T, N_X), mesmo layout de u_pred.
    """
    data = scipy.io.loadmat(REFERENCE_PATH)
    x_ref, t_ref, usol_ref = data["x"].flatten(), data["t"].flatten(), data["usol"]  # usol: (len(x), len(t))
    print(f"Referência: x {x_ref.shape}, t {t_ref.shape}, usol {usol_ref.shape}")

    x_new = np.linspace(x_ref.min(), x_ref.max(), N_X)
    t_new = np.linspace(t_ref.min(), t_ref.max(), N_T)
    usol = RectBivariateSpline(x_ref, t_ref, usol_ref)(x_new, t_new)  # (N_X, N_T)
    return (x_ref, t_ref, usol_ref), (x_new, t_new), usol.T


def compute_metrics(u_ref, u_pred):
    diff = u_ref - u_pred
    return {
        "mse": np.mean(diff ** 2),
        "erro_abs_medio": np.mean(np.abs(diff)),
        "erro_abs_max": np.max(np.abs(diff)),
        "l2_rel_espectral": np.linalg.norm(diff, 2) / np.linalg.norm(u_ref, 2),  # norma 2 matricial (maior valor singular)
        "l2_rel_frobenius": np.linalg.norm(diff) / np.linalg.norm(u_ref),        # L2 relativo usual
        "r2": 1.0 - np.sum(diff ** 2) / np.sum((u_ref - u_ref.mean()) ** 2),
    }


def print_metrics(metrics):
    print(f"Erro MSE: {metrics['mse']:.3e}")
    print(f"Erro absoluto médio: {metrics['erro_abs_medio']:.3e}")
    print(f"Erro absoluto máximo: {metrics['erro_abs_max']:.3e}")
    print(f"Erro L2 Relativo (norma espectral, como no original): {metrics['l2_rel_espectral']:.3e}")
    print(f"Erro L2 Relativo (Frobenius): {metrics['l2_rel_frobenius']:.3e}")
    print(f"R²: {metrics['r2']:.6f}")


def evaluate(model, device):
    print("Begin evaluation")
    x_test, t_test, u_pred = predict_on_grid(model, device)
    plot_pinn_solution(x_test, t_test, u_pred)
    plot_time_slices(x_test[0], t_test[:, 0], u_pred, time_indices=[0])

    if not os.path.exists(REFERENCE_PATH):
        print(f"\n[AVISO] '{REFERENCE_PATH}' não encontrado — "
              "pulando a comparação com a solução de referência.")
        return

    (x_ref, t_ref, usol_ref), (x_new, t_new), u_ref = load_reference()
    plot_reference(x_ref, t_ref, usol_ref)
    plot_interpolated_reference(x_new, t_new, u_ref.T)
    plot_abs_error(x_new, t_new, np.abs(u_ref - u_pred))

    print_metrics(compute_metrics(u_ref, u_pred))


# ============================================================
# 10) EXECUÇÃO
# ============================================================
def main():
    global OUTPUT_DIR, CKPT_DIR_ADABELIEF, CKPT_DIR_LBFGS, BEST_MODEL_PATH

    parser = argparse.ArgumentParser(
        description="PINN de Burgers, rodada-base (rede 5 x 20, colocação em malha 400 x 400): "
                    "AdaBelief + L-BFGS. A rodada do artigo é a de burgers_colocacao.py.")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Semente (padrão: %(default)s).")
    parser.add_argument("--saida", default=None,
                        help="Pasta de saída (padrão: resultados/rodada_base/seed_<semente>/ "
                             "ao lado deste script).")
    parser.add_argument("--apenas-avaliar", action="store_true",
                        help="Carrega o modelo salvo em vez de treinar.")
    args = parser.parse_args()

    OUTPUT_DIR = os.path.abspath(args.saida) if args.saida else pasta_saida_padrao(args.seed)
    CKPT_DIR_ADABELIEF = os.path.join(OUTPUT_DIR, "checkpoints_adabelief")
    CKPT_DIR_LBFGS = os.path.join(OUTPUT_DIR, "checkpoints_lbfgs")
    BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "burgers_pinn_BEST.pt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using", device)
    model = PINN().to(device)

    if args.apenas_avaliar:
        ckpt = torch.load(BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        tracker = train(model, device, model_path=BEST_MODEL_PATH, seed=args.seed)
        plot_losses(tracker.history)

    evaluate(model, device)


if __name__ == "__main__":
    main()
