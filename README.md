# PSyncNet v2 and the Godunov residual for Buckley–Leverett displacement

Code for the parameter-aware surrogates of the paper

> *Shock Capture in Buckley–Leverett Displacement: Physics-Informed Neural Networks Compared With Parameter-Aware Neural Operators*, SPE Journal (under review).

The repository reproduces the surrogate results of the paper: PSyncNet v2 (three FNO experts, one per physical
parameter, combined by an attention fusion) and a single parameter-conditioned FNO of the same size, each trained
with the data loss only and fine-tuned with the discrete Godunov residual, evaluated by free autoregressive rollout
on 200 jointly sampled test cases (Table 5 of the paper). It also contains the PINNs of the paper: the SIREN
(section 4) and the tanh MLP (section 5).

## Installation

Python 3.10 or later. A CUDA GPU is recommended; everything also runs on a CPU, more slowly.

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version from https://pytorch.org if the default one does not.

## 1. Generate the data (about 1 min)

```bash
python scripts/make_data.py
```

All data are synthetic and come from the analytical Buckley–Leverett solution (Welge construction). The script
writes the three one-parameter sweeps (mobility ratio *M*, Corey exponent *n_w*, permeability ratio *κ*), which are
the training data, and the 200 Latin-hypercube test cases, in which the three parameters vary jointly. The
generation is deterministic and gives the same files as those used in the paper.

## 2. Evaluate the trained models of seed 0

```bash
python scripts/evaluate_checkpoints.py
```

`checkpoints/bl/` contains the four models of training seed 0 (about 7 MB). The script runs the rollout of the 200
test cases with each model and prints the metrics of Table 5 for this seed. On a GTX 1650 it takes about 10 min.
Expected output (seed 0):

| Metric | PSyncNet v2 data-only | PSyncNet v2 + Godunov | FNO data-only | FNO + Godunov |
|---|---|---|---|---|
| Breakthrough within ±10% (of 200) | 51 | 100 | 137 | 113 |
| Breakthrough within ±20% (of 200) | 78 | 153 | 158 | 179 |
| No breakthrough | 41 | 20 | 23 | 0 |
| Median \|e\| | 0.203 | 0.089 | 0.052 | 0.087 |
| 90th percentile of \|e\| | 0.632 | 0.264 | 0.215 | 0.202 |
| Bias of e | +0.109 | +0.067 | +0.019 | +0.063 |
| Median final relative L2 error | 0.0184 | 0.0083 | 0.0103 | 0.0121 |

Here *e* = (τ_pred − τ_true)/τ_true is the relative breakthrough-time error over the cases with breakthrough. On a
different GPU the rollouts can differ in the last digits, which may move a case across a tolerance (we observed one
case in ±20% and differences in the third decimal of the continuous errors).

Seed 0 is one of the 30 training seeds of the paper; Table 5 reports the mean ± standard deviation over the 30 seeds.

## 3. Train a seed from scratch

```bash
python scripts/train_seed.py --seed 0            # full training, as in the paper
python scripts/train_seed.py --seed 0 --smoke    # quick check that the pipeline runs
python scripts/evaluate_checkpoints.py --ckpt-dir results/axis_only --seed 0
```

`train_seed.py` runs the stages of the paper in order (see its docstring): the three experts, the fusion with the
data loss, its fine-tuning with the Godunov residual (weight 0.1, 10 epochs), the single FNO with the same size, data,
loss, and number of optimizer steps, and the same Godunov fine-tuning of the FNO. Checkpoints, logs, and per-case
metrics are written to `results/axis_only/`. Each stage can also be run alone with
`python -m pde_benchmarks.axis_only.run <stage> bl ...` (`--help` lists the options).

Training is not bit-for-bit reproducible across GPUs; the spread between seeds reported in the paper (Table 5 and
Fig. 4) is the reference for comparing a new run.

## 4. SIREN PINNs

`siren/` trains the SIREN PINNs of the paper on the three Buckley–Leverett cases and on the four benchmarks (Burgers,
Allen–Cahn, KdV, NLS). Training has two stages: AdaBelief, then L-BFGS with a strong Wolfe line search, each one
keeping its best state. The configurations in `siren/problems/` are those of the paper.

```bash
python -m siren.train bl --case convex            # also non_convex, concave
python -m siren.train burgers                     # also allen_cahn, kdv, nls
python -m siren.train kdv --omegas 1 2 4 6 9 12 20 30 --seeds 42
python -m siren.train bl --case concave --smoke   # quick check that the pipeline runs
```

The default seeds are 42, 0, 1, 2, 3. Each run writes the final model, the loss history, a `summary.json` with the
metrics, and the predictions at intermediate iterations to `results/siren/<problem>/omega_<w>/seed_<s>/`. The
benchmark references are the data sets of Raissi et al. (2019), downloaded to `data/raissi/` on first use.

```bash
python -m siren.summarize results/siren/bl/convex     # mean ± standard deviation over seeds, per ω0
python -m siren.evaluate_bl --case convex results/siren/bl/convex/omega_12/seed_*/model_final.pth
python -m siren.plot results/siren/bl/convex/omega_12/seed_42
```

The Buckley–Leverett metrics (MSE on a 200 × 200 grid, front-position error at *t* = 0.12, 0.23, 0.35, 0.47, and
mass-balance error before breakthrough) are computed against the Welge solution in double precision, as in the
paper. In the convex case the run with weight 10 on the initial condition is replaced by the one with weight 10 on
the boundary condition when the inlet saturation error exceeds 0.1. As for the surrogates, training is not
bit-for-bit reproducible across GPUs; the spread between seeds reported in the paper is the reference.

## 5. tanh-MLP PINNs

`PINN_MLP/` has the tanh-MLP PINNs of the paper: Variants A and B for Buckley–Leverett and the four benchmark PDEs.
Its own README, [`PINN_MLP/README.md`](PINN_MLP/README.md), lists the command, output, and expected values for each
table and figure.

## Layout

| Path | Content |
|---|---|
| `bl_solver.py`, `generate_bl_datasets.py` | analytical Buckley–Leverett solution and data generation |
| `bl_numerical_solver.py` | first-order Godunov finite-volume solver (reference and timing) |
| `pde_benchmarks/axis_only/physics.py` | the discrete Godunov residual applied to the network's own rollouts |
| `pde_benchmarks/axis_only/data.py`, `protocol.py` | data sets, the single case split, and checks that test data never reach training |
| `pde_benchmarks/axis_only/run.py` | training stages and evaluation |
| `pde_benchmarks/psyncnet/models.py` | FNO experts, attention fusion, PSyncNet v2, and the conditioned FNO |
| `evaluate_bl.py`, `pde_benchmarks/psyncnet/bl_matched.py` | rollout, breakthrough, front, and volume metrics |
| `scripts/` | the three entry points above |
| `siren/model.py`, `siren/training.py` | SIREN network and the AdaBelief + L-BFGS training |
| `siren/problems/` | configuration, training points, residual, and metrics of each problem |
| `siren/train.py`, `summarize.py`, `evaluate_bl.py`, `plot.py` | the SIREN entry points above |
| `PINN_MLP/` | tanh-MLP PINNs (Buckley–Leverett Variants A and B, benchmarks); see its README |
| `checkpoints/bl/` | trained models of seed 0 |

## Citation

If you use this code, please cite the paper above (the full reference will be added upon publication).

## License

MIT; see [LICENSE](LICENSE).
