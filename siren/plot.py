"""Predicted and reference profiles of one run at a few times.

    python -m siren.plot results/siren/burgers/omega_6/seed_42 --times 0.25 0.5 0.75 0.99
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .problems import PROBLEMS, buckley_leverett


def main(argv=None):
    ap = argparse.ArgumentParser(description='Predicted and reference profiles of one run at a few times.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--snapshot", default="lbfgs_final")
    ap.add_argument("--times", type=float, nargs="+", default=[0.12, 0.23, 0.35, 0.47])
    ap.add_argument("--data-dir", default="data/raissi")
    a = ap.parse_args(argv)
    cfg = json.load(open(os.path.join(a.run_dir, "summary.json")))["cfg"]
    z = np.load(os.path.join(a.run_dir, "snapshots", f"{a.snapshot}.npz"))
    x, t, u = z["x"], z["t"], np.abs(z["u_pred"])
    if cfg["problem"] == "bl":
        X, T = np.meshgrid(x, t, indexing="ij")
        ref = buckley_leverett.welge(cfg)["s_xt"](X, T)
    else:
        ref = np.abs(PROBLEMS[cfg["problem"]].reference(cfg, a.data_dir)[2])
    fig, axes = plt.subplots(1, len(a.times), figsize=(4 * len(a.times), 3.2), sharey=True)
    for ax, tt in zip(np.atleast_1d(axes), a.times):
        j = int(np.argmin(np.abs(t - tt)))
        ax.plot(x, ref[:, j], "-", color="blue", lw=1.8, label="reference")
        ax.plot(x, u[:, j], "--", color="red", lw=1.8, label="SIREN")
        ax.set_title(f"t = {t[j]:.2f}")
        ax.set_xlabel("x")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    path = os.path.join(a.run_dir, f"profiles_{a.snapshot}.pdf")
    fig.savefig(path)
    print("written to", path)


if __name__ == "__main__":
    main()
