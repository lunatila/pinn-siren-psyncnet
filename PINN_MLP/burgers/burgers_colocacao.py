import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import burgers as B

N_CAMADAS, N_NEURONIOS = 5, 30
METHODS = ["grid", "lhs", "random", "sobol"]
METHOD_LABELS = {"grid": "Grid uniforme", "lhs": "LHS",
                 "random": "Aleatória uniforme", "sobol": "Sobol"}
N_LIST = [10000, 20000, 30000, 40000, 50000]

METODO_ARTIGO, NF_ARTIGO = "lhs", 10000


def pasta_saida_padrao(seed):
    return os.path.join(B.BASE_DIR, "resultados", "colocacao", f"seed_{seed}")


OUT_DIR = pasta_saida_padrao(B.SEED)
CSV_PATH = os.path.join(OUT_DIR, "resultados_colocacao.csv")
CSV_FIELDS = ["metodo", "n_f", "grid_shape", "melhor_perda", "fase_melhor", "n_iteracoes",
              "tempo_s", "mse", "erro_abs_medio", "erro_abs_max",
              "l2_rel_espectral", "l2_rel_frobenius", "r2"]

COLORS = {"grid": "#2a78d6", "lhs": "#eb6834", "random": "#1baf7a", "sobol": "#eda100"}
MARKERS = {"grid": "s", "lhs": "o", "random": "^", "sobol": "D"}


def lhs(n, d, gen):
    seg = torch.linspace(0., 1., n + 1)
    u = torch.rand(n, d, generator=gen)
    pts = torch.empty(n, d)
    for j in range(d):
        perm = torch.randperm(n, generator=gen)
        pts[:, j] = seg[:-1][perm] + u[:, j] * (1.0 / n)
    return pts


def grid_shape(n):
    nt = math.isqrt(n)
    while n % nt:
        nt -= 1
    return n // nt, nt


def sample_unit(method, n, seed):
    gen = torch.Generator().manual_seed(seed)
    if method == "grid":
        nx, nt = grid_shape(n)
        gx, gt = torch.meshgrid(torch.linspace(0., 1., nx), torch.linspace(0., 1., nt), indexing="ij")
        return torch.stack([gx.reshape(-1), gt.reshape(-1)], dim=1)
    if method == "lhs":
        return lhs(n, 2, gen)
    if method == "random":
        return torch.rand(n, 2, generator=gen)
    if method == "sobol":
        return torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n)
    raise ValueError(method)


def sample_f(method, n, device, seed=B.SEED):
    p = sample_unit(method, n, seed)
    x_f = B.X_MIN + (B.X_MAX - B.X_MIN) * p[:, [0]]
    t_f = B.T_MIN + (B.T_MAX - B.T_MIN) * p[:, [1]]
    return x_f.to(device), t_f.to(device)


def run_one(method, n_f, device, u_ref, seed=B.SEED):
    run_dir = os.path.join(OUT_DIR, f"{method}_n{n_f}")
    os.makedirs(run_dir, exist_ok=True)

    x_ic = torch.linspace(B.X_MIN, B.X_MAX, B.N_X).view(-1, 1).to(device)
    t_bc = torch.linspace(B.T_MIN, B.T_MAX, B.N_T).view(-1, 1).to(device)
    x_f, t_f = sample_f(method, n_f, device, seed)
    pts = (x_ic, t_bc, x_f, t_f)

    B.set_seed(seed)
    model = B.PINN(width=N_NEURONIOS, n_hidden=N_CAMADAS).to(device)
    tracker = B.TrainingTracker()

    t0 = time.time()
    B.train_adabelief(model, pts, tracker, ckpt_dir=None)
    B.train_lbfgs(model, pts, tracker, ckpt_dir=None)
    tempo = time.time() - t0
    tracker.restore_best(model)

    torch.save({"seed": seed, "metodo": method, "n_f": n_f, "best_loss": tracker.best["loss"],
                "best_phase": tracker.best["phase"], "model_state_dict": tracker.best["state"]},
               os.path.join(run_dir, "modelo.pt"))

    _, _, u_pred = B.predict_on_grid(model, device)
    metrics = B.compute_metrics(u_ref, u_pred)
    B.print_metrics(metrics)

    np.savez_compressed(os.path.join(run_dir, "campos.npz"),
                        u_pred=u_pred, erro_abs=np.abs(u_ref - u_pred))
    np.savez_compressed(os.path.join(run_dir, "historico.npz"),
                        **{k: np.array(v) for k, v in tracker.history.items()})

    append_row({
        "metodo": method, "n_f": n_f,
        "grid_shape": "x".join(map(str, grid_shape(n_f))) if method == "grid" else "",
        "melhor_perda": f"{tracker.best['loss']:.6e}", "fase_melhor": tracker.best["phase"],
        "n_iteracoes": len(tracker), "tempo_s": f"{tempo:.1f}",
        **{k: f"{v:.6e}" for k, v in metrics.items()},
    })


def load_results():
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(row):
    novo = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if novo:
            writer.writeheader()
        writer.writerow(row)


def plot_distribuicoes(n=2000, seed=B.SEED):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, m in zip(axes, METHODS):
        x_f, t_f = sample_f(m, n, "cpu", seed)
        ax.scatter(t_f.numpy(), x_f.numpy(), s=1.5, color=COLORS[m], linewidths=0)
        ax.set_title(f"{METHOD_LABELS[m]} (N={n})", fontsize=10)
        ax.set_xlabel("$t$")
        ax.set_xlim(B.T_MIN, B.T_MAX)
        ax.set_ylim(B.X_MIN, B.X_MAX)
    axes[0].set_ylabel("$x$")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "distribuicao_pontos.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "distribuicao_pontos.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_metricas(results):
    for col, label, fname, use_log in [("l2_rel_frobenius", "Erro relativo $L_2$", "rel_l2_vs_n", True),
                                       ("mse", "MSE", "mse_vs_n", True),
                                       ("erro_abs_max", "Erro absoluto máximo", "max_err_vs_n", True),
                                       ("tempo_s", "Tempo de treino (s)", "tempo_vs_n", False)]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for m in METHODS:
            rows = sorted([r for r in results if r["metodo"] == m], key=lambda r: int(r["n_f"]))
            if not rows:
                continue
            ax.plot([int(r["n_f"]) for r in rows], [float(r[col]) for r in rows],
                    color=COLORS[m], marker=MARKERS[m], lw=2, ms=7, label=METHOD_LABELS[m])
        if use_log:
            ax.set_yscale("log")
        ax.set_xticks(N_LIST)
        ax.set_xticklabels([f"{n // 1000}k" for n in N_LIST])
        ax.set_xlabel("Número de pontos de colocação $N_f$")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(OUT_DIR, f"{fname}.pdf"), bbox_inches="tight")
        plt.close(fig)


def main():
    global OUT_DIR, CSV_PATH

    parser = argparse.ArgumentParser(
        description="PINN de Burgers (rede 5 x 30): rodada do artigo (sem argumentos: LHS, "
                    "N_f = 10000, semente 42) e estudo dos pontos de colocação (--estudo).")
    parser.add_argument("--seed", type=int, default=B.SEED,
                        help="Semente dos pontos de colocação e da inicialização da rede "
                             "(padrão: %(default)s).")
    parser.add_argument("--saida", default=None,
                        help="Pasta de saída (padrão: resultados/colocacao/seed_<semente>/ "
                             "ao lado deste script).")
    parser.add_argument("--metodo", nargs="+", choices=METHODS, default=[METODO_ARTIGO],
                        help="Estratégia(s) de amostragem dos pontos de colocação (padrão: lhs).")
    parser.add_argument("--nf", nargs="+", type=int, default=[NF_ARTIGO],
                        help="Quantidade(s) de pontos de colocação N_f (padrão: 10000).")
    parser.add_argument("--estudo", action="store_true",
                        help="Estudo completo: as 4 estratégias x N_f = 10000, 20000, 30000, 40000, "
                             "50000 (ignora --metodo e --nf).")
    args = parser.parse_args()

    seed = args.seed
    metodos, n_list = (METHODS, N_LIST) if args.estudo else (args.metodo, args.nf)
    OUT_DIR = os.path.abspath(args.saida) if args.saida else pasta_saida_padrao(seed)
    CSV_PATH = os.path.join(OUT_DIR, "resultados_colocacao.csv")

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} | {N_CAMADAS} camadas ocultas x {N_NEURONIOS} neurônios | semente {seed}")
    plot_distribuicoes(seed=seed)

    _, _, u_ref = B.load_reference()
    feitas = {(r["metodo"], int(r["n_f"])) for r in load_results()}
    combos = [(m, n) for n in n_list for m in metodos]

    for i, (m, n) in enumerate(combos, 1):
        if (m, n) in feitas:
            print(f"[{i}/{len(combos)}] {m}, Nf={n}: já concluída, pulando.")
            continue
        print(f"\n{'=' * 60}\n[{i}/{len(combos)}] {METHOD_LABELS[m]}, Nf={n}\n{'=' * 60}")
        run_one(m, n, device, u_ref, seed)
        plot_metricas(load_results())
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = sorted(load_results(), key=lambda r: (METHODS.index(r["metodo"]), int(r["n_f"])))
    print("\n método  |   Nf   |     MSE     |   L2 rel    |    R2     | tempo (s)")
    for r in results:
        print(f" {r['metodo']:7s} | {int(r['n_f']):6d} | {float(r['mse']):.4e} | "
              f"{float(r['l2_rel_frobenius']):.4e} | {float(r['r2']):.6f} | {float(r['tempo_s']):8.1f}")
    plot_metricas(results)
    print(f"\nConcluído. Resultados em {OUT_DIR}")


if __name__ == "__main__":
    main()
