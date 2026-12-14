# PINN_MLP: physics-informed neural networks with a tanh MLP

Code for the PINN results obtained with the tanh multilayer perceptron in the paper

> *Shock Capture in Buckley–Leverett Displacement: Physics-Informed Neural Networks Compared With Parameter-Aware Neural Operators*, SPE Journal (under review),

and in its Supplementary Material. Table, figure, and section numbers below are those of the revised
manuscript (R2). There is one folder per equation:

| Folder | Equation | Results |
|---|---|---|
| `buckley_leverett/` | Buckley–Leverett: Variant A (viscous) and Variant B (inviscid, Oleinik-type flux) | Tables 3 and 4, Fig. 3; Tables S1, S25, S28, S29; Figs. S23 and S25; Section S11 |
| `burgers/` | Burgers | Tables S11, S12, S26; Fig. S9 |
| `allen_cahn/` | Allen–Cahn | Tables S11, S13, S26; Fig. S11 |
| `kdv/` | Korteweg–de Vries | Tables S11, S14, S26; Fig. S13 |
| `schrodinger/` | Nonlinear Schrödinger | Tables S11, S15, S26; Fig. S15 |

The SIREN runs and the PSyncNet v2 / FNO surrogates are not in this folder.

The comments, the command-line help, and the names of the output files are in Portuguese. A short glossary:
*rodada* = run, *semente* = seed, *treinar* = train, *avaliar* = evaluate, *resumo* / *resumir* = summary /
summarize, *resultados* = results, *saída* = output, *figura* = figure, *colocação* = collocation,
*amostragem* = sampling, *estudo* = study.

## Installation

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the runs of the paper (Python 3.14, PyTorch 2.12.1 with CUDA 13.0,
Windows 11, one NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB). Install the PyTorch build that matches your CUDA
version from https://pytorch.org. Without a GPU the scripts run on the CPU, much more slowly.

Every script has a header that explains what it does and accepts `--help`. Run each script from inside its own
folder. Models, logs, tables, and figures are written to output folders (`resultados/`, `resultados_*/`,
`plotagens/`, `modelos salvos/`) that are not part of the repository.

## Buckley–Leverett

Runs (names used by the scripts and by the output folders):

| Run | Case | Formulation |
|---|---|---|
| `convex` | convex flux | Variant A, ε = 5×10⁻³ |
| `non_convex` | non-convex flux | Variant A, ε = 2.5×10⁻³ |
| `concave` | concave flux | Variant A, ε = 10⁻³ |
| `non_convex_eps1e-2`, `non_convex_eps1e-3` | non-convex flux | Variant A, ε = 10⁻² and 10⁻³ |
| `variante_B` | non-convex flux | Variant B (no diffusion, Oleinik-type flux) |

To redo everything (from inside `buckley_leverett/`):

```bash
python rodar_sementes.py --seeds 42 0 1 2 3 --workers 2   # 30 trainings: 6 runs x 5 seeds
python avaliar_sementes.py --seeds 42 0 1 2 3             # metrics of each seed and across seeds
python figura_perfis.py --rodadas convex non_convex concave --seed 42
python figura_variantes_a_b.py --seed 42
python figura_variante_b.py --seed 42 --epocas 500 1000
```

A single training: `python treinar_variante_a.py --rodada non_convex --seed 42` or
`python treinar_variante_b.py --seed 42`. On the GPU of the paper, with seed 42, the trainings took about 2.5 min
(convex), 13.5 min (non-convex), 4 min (concave), and 6 min (Variant B); the non-convex runs with ε = 10⁻² took 50
to 70 min.

| Result | Script | Output |
|---|---|---|
| Table 3 (Variant A and Variant B, non-convex case) | `avaliar_sementes.py` | `resultados/resumo_sementes.md`, `.csv`, `.json` (runs `non_convex` and `variante_B`, and the A/B ratios) |
| Table 4 (front-position and mass-balance errors, MLP columns) | `avaliar_sementes.py` | same files |
| Fig. 3 (analytical, Variant A, and Variant B) | `figura_variantes_a_b.py` | `resultados/figuras/comparacao_nonconvex_oleinik.*` |
| Table S1 (L-BFGS iterations) and Table S25 (values of each seed) | `avaliar_sementes.py` | same files |
| Table S28 (MSE of Variant A in the three cases, MLP column) | `avaliar_sementes.py` | same files |
| Table S29 (sensitivity to ε) | `avaliar_sementes.py` | same files (runs `non_convex*`) |
| Section S11 (times, mean absolute error, and injected volume of Variant B) | `avaliar_sementes.py` and `treinar_variante_b.py` | `resumo_sementes.json` and `resultados/variante_B/seed_42/treino_log.json` |
| Fig. S23 (evolution of Variant B during training) | `figura_variante_b.py` | `resultados/variante_B/seed_42/imagens/` |
| Fig. S25 (final solutions of Variant A, seed 42) | `figura_perfis.py` | `resultados/<run>/seed_42/imagens/LBFGS_iteration_N.pdf`, with the largest N of each run |

`bl_comum.py` holds what the other scripts share: the three cases, the network, the analytical solution (Welge
construction), and the evaluation utilities.

Values to compare with (global MSE against the analytical solution):

| Run | Seed 42 | Five seeds (mean ± sample std) |
|---|---|---|
| `convex` | 7.7155×10⁻³ | (9.14 ± 1.51)×10⁻³ |
| `non_convex` | 9.2606×10⁻⁴ | (5.59 ± 2.21)×10⁻⁴ |
| `concave` | 2.7638×10⁻⁴ | (2.79 ± 0.10)×10⁻⁴ |
| `variante_B` | 5.6183×10⁻⁵ | (4.70 ± 1.38)×10⁻⁵ |

### Bit-for-bit reproduction

With the same GPU and package versions, the Buckley–Leverett trainings reproduce the weights of the paper bit for
bit. For this reason the training scripts keep three details of the original runs that do not change the method but
do change the floating-point rounding; each is marked by a comment in the code:

- in `treinar_variante_a.py`, the network is instantiated twice (the first instance is discarded) and the loss is
  evaluated once before training;
- in `treinar_variante_b.py`, the residual computes two derivatives that it does not use.

On another GPU, operating system, or package version the numbers change in the last digits and, because training
amplifies these differences, the final errors have the same order of magnitude but are not identical. Variant B
draws its training points with the random generator of the device; on a CPU the points are different.

## Benchmark equations

Each folder contains the reference solution of its equation (`.mat`). The four files are those of the repository
of Raissi et al. (https://github.com/maziarraissi/PINNs), unchanged: `AC.mat` (here named `ac.mat`), `KdV.mat`, and
`NLS.mat` from `main/Data`, and `burgers_shock.mat` from `appendix/Data`. That repository is distributed under the
MIT license (Copyright (c) 2018 maziarraissi).

| Result | Command (from inside the folder of the equation) | Output |
|---|---|---|
| Burgers, Table S11 (seed 42) | `python burgers_colocacao.py` | `resultados/colocacao/seed_42/resultados_colocacao.csv` |
| Burgers, Table S12 (collocation sampling) | `python burgers_colocacao.py --estudo` | same file |
| Burgers, Fig. S9 (bottom row) | `python burgers_figura_final.py` | `resultados/colocacao/seed_42/lhs_n10000/imagens/` |
| Allen–Cahn, Table S11 (grid, seed 44) | `python allen_cahn_pipeline.py` | `resultados/resumo.csv` and `resultados/grid/semente_44/metricas.json` |
| Allen–Cahn, Table S13 (collocation sampling) | `python allen_cahn_pipeline.py --estrategias lhs`, then `python allen_cahn_pipeline.py --estudo-colocacao` | `resultados/resumo.csv` |
| Allen–Cahn, Fig. S11 (bottom row) | `python figura_cortes_final.py` | `resultados/grid/semente_44/figuras/` |
| KdV, Table S11 (LHS, seed 42) | `python korteweg_de_vries_mini_batch.py` | `resultados/metricas_lhs.json` |
| KdV, Table S14 (collocation sampling) | `python rodar_avaliacao.py` | `resultados/comparacao_amostragens.csv` |
| KdV, Fig. S13 | `python figura_cortes_final.py` | `plotagens/lhs/` |
| Schrödinger, Table S11 (LHS, seed 1234) | `python estudo_colocacao.py` | `resultados_colocacao/seed_1234/resultados_colocacao.csv` |
| Schrödinger, Table S15 (collocation sampling) | `python estudo_colocacao.py --estrategias grid lhs random sobol --nf 20000` | same file |
| Schrödinger, Fig. S15 | `python comparacao_checkpoints_melhor.py` | `resultados_arquitetura/seed_1234/figs_high_quality/` |
| Table S26 (five seeds of the four equations) | from this folder: `python rodar_sementes_benchmarks.py`, then `python resumir_sementes_benchmarks.py` | `resultados/resumo_sementes.md`, `.csv`, `.json` |

Values to compare with (global MSE against the reference solution, runs of Table S11): Burgers 1.04×10⁻⁵ (see the
note below), Allen–Cahn 8.8081×10⁻⁵, KdV 1.7583×10⁻⁴, Schrödinger 2.9094×10⁻⁶.

Notes:

- `burgers/burgers.py` and `schrodinger/estudo_arquitetura.py` are imported by the other scripts of their folders
  (network, loss, training, and metrics). Run alone, `burgers.py` trains a base configuration that is not a run of
  the paper, and `estudo_arquitetura.py` repeats the depth × width study that selected the Schrödinger network, which
  the paper does not report.
- The top rows of Figs. S9 (Burgers) and S11 (Allen–Cahn) show intermediate epochs of earlier runs, as their
  captions say; these scripts do not generate them.
- Burgers and Schrödinger do not set the deterministic mode of the GPU, and a run repeated with the same seed can
  give a close but not identical error. For Burgers, seed 42 gave an MSE of 1.04×10⁻⁵ in the original run
  (Table S11) and 9.28×10⁻⁶ when repeated (Table S26); `python burgers_colocacao.py` reproduces the value of the
  repeated run (9.284756×10⁻⁶). For Schrödinger, the header of `estudo_colocacao.py` explains the difference of
  about 3% between the run of Table S11 and the same run repeated alone.
- Allen–Cahn: for a bit-for-bit reproduction each seed must be a separate process (this is what
  `rodar_sementes_benchmarks.py` does), and the sampling study must follow the sequence of the table above; the
  header of `allen_cahn_pipeline.py` explains why.
- Time of one run on the GPU of the paper, measured while the GPU was shared with other trainings: Burgers, 9 to
  13 min; Schrödinger, 40 to 65 min; KdV, 1 to 2.5 h; Allen–Cahn, 2 to 3 h. With a free GPU it is less (Burgers
  takes 2 min).
