"""Train SIREN PINNs.

    python -m siren.train burgers --seeds 42 0 1 2 3
    python -m siren.train kdv --omegas 1 2 4 6 9 12 20 30 --seeds 42 0 1
    python -m siren.train bl --case convex --seeds 42 0 1 2 3

Each run writes model_final.pth, history.csv, summary.json and snapshots/*.npz (predictions on the evaluation
grid) to <out>/<problem>/omega_<w>/seed_<s>; completed runs are skipped.
"""
import argparse
import csv
import json
import os
import platform

import numpy as np
import torch

from .metrics import global_metrics
from .model import Siren
from .problems import PROBLEMS, buckley_leverett
from .training import fit, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hardware():
    return {"device": str(device), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "python": platform.python_version(), "numpy": np.__version__}


def build_model(cfg):
    return Siren(2, cfg["width"], cfg["hidden_layers"], cfg["out"], cfg["omega_0"]).to(device)


@torch.no_grad()
def predict_grid(model, x, t, batch=200_000):
    X, T = np.meshgrid(x, t, indexing="ij")
    XT = torch.tensor(np.stack([X.ravel(), T.ravel()], 1), dtype=torch.float32, device=device)
    model.eval()
    out = torch.cat([model(XT[i:i + batch]) for i in range(0, XT.shape[0], batch)]).cpu().numpy().astype(np.float64)
    model.train()
    if out.shape[1] == 2:
        return (out[:, 0] + 1j * out[:, 1]).reshape(x.size, t.size)
    return out.reshape(x.size, t.size)


def float64_predictor(model):
    m = Siren(2, model.net[0].linear.out_features, len(model.net) - 2, 1, model.net[0].omega_0).double()
    m.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    m.eval()

    @torch.no_grad()
    def predict(x, t):
        x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
        X = torch.tensor(np.stack([x.ravel(), t.ravel()], 1), dtype=torch.float64)
        return np.concatenate([m(X[i:i + 400_000]).numpy().ravel() for i in range(0, X.shape[0], 400_000)])

    return predict


def train_one(problem, cfg, seed, run_dir, grid, ref=None):
    """grid = (x, t) of the snapshots; ref = reference solution on that grid (benchmarks only)."""
    os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
    set_seed(seed)
    data = problem.training_data(cfg, device)
    model = build_model(cfg)

    def snapshot(name, phase, iteration, loss):
        np.savez_compressed(os.path.join(run_dir, "snapshots", f"{name}.npz"), x=grid[0], t=grid[1],
                            u_pred=predict_grid(model, *grid), phase=phase, iteration=iteration, loss=loss)

    info, history = fit(model, lambda m: problem.loss(m, data, cfg), cfg, snapshot)
    torch.save(model.state_dict(), os.path.join(run_dir, "model_final.pth"))
    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    u_pred = np.load(os.path.join(run_dir, "snapshots", "lbfgs_final.npz"))["u_pred"]
    if ref is not None:
        x, t = grid
        metrics = global_metrics(np.abs(u_pred), np.abs(ref)) if np.iscomplexobj(ref) else global_metrics(u_pred, ref)
        metrics.update(problem.problem_metrics(u_pred, ref, x, t, cfg))
    else:
        metrics = buckley_leverett.evaluate(float64_predictor(model), cfg)
        metrics["inlet_err"] = buckley_leverett.inlet_error(u_pred, cfg)
    summary = {"seed": seed, "omega_0": cfg["omega_0"], "n_params": sum(p.numel() for p in model.parameters()),
               **info, "metrics": metrics, "cfg": cfg, "hardware": hardware()}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"{run_dir}: MSE {metrics['mse']:.3e} | L-BFGS {info['lbfgs_iterations']} iterations | "
          f"{info['time_total_s'] / 60:.1f} min")
    return summary


def done(run_dir):
    path = os.path.join(run_dir, "summary.json")
    return json.load(open(path)) if os.path.exists(path) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train SIREN PINNs.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem", choices=sorted(PROBLEMS))
    ap.add_argument("--case", choices=sorted(buckley_leverett.CASES), help="Buckley-Leverett case")
    ap.add_argument("--omegas", type=float, nargs="+", help="omega_0 values (default: the value of the paper)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--out", default="results/siren")
    ap.add_argument("--data-dir", default="data/raissi")
    ap.add_argument("--smoke", action="store_true", help="a few iterations only, to test the pipeline")
    a = ap.parse_args(argv)

    problem = PROBLEMS[a.problem]
    if a.problem == "bl":
        if a.case is None:
            ap.error("bl needs --case")
        base = buckley_leverett.config(a.case)
        out_dir = os.path.join(a.out, "bl", a.case)
        grid, ref = (buckley_leverett.GRID_X, buckley_leverett.GRID_T), None
    else:
        base = dict(problem.CONFIG)
        out_dir = os.path.join(a.out, a.problem)
        x, t, ref = problem.reference(base, a.data_dir)
        grid = (x, t)
    base["problem"] = a.problem
    if a.smoke:
        base.update(epochs=20, lbfgs_max_iter=10, lbfgs_max_eval=15, snapshots_adabelief=[10],
                    snapshots_lbfgs=[5], n_f=1000)
        out_dir += "_smoke"

    for omega in a.omegas or [base["omega_0"]]:
        for seed in a.seeds:
            variants = base.get("weights", [("", base.get("w_ic"), base.get("w_bc"))])
            for k, (tag, w_ic, w_bc) in enumerate(variants):
                cfg = dict(base, omega_0=omega, w_ic=w_ic, w_bc=w_bc)
                run_dir = os.path.join(out_dir, f"omega_{omega:g}" + (f"_{tag}" if tag else ""), f"seed_{seed}")
                s = done(run_dir) or train_one(problem, cfg, seed, run_dir, grid, ref)
                inlet = s["metrics"].get("inlet_err", 0.0)
                if len(variants) == 1 or inlet <= base["inlet_tol"]:
                    break
                print(f"{run_dir}: inlet error {inlet:.3f} > {base['inlet_tol']}, trying the next loss weights")


if __name__ == "__main__":
    main()
