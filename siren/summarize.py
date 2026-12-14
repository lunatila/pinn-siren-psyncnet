"""Mean and sample standard deviation over seeds, one row per omega_0 (and loss-weight variant).

    python -m siren.summarize results/siren/kdv
    python -m siren.summarize results/siren/bl/convex
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

BASE_KEYS = ["mse", "rel_l2", "r2", "one_minus_r2_min_t", "max_abs"]
BL_KEYS = ["mse", "front_err", "front_err_0.25", "mass_err", "breakthrough_pinn", "inlet_err"]


def summarize(root):
    rows = []
    for group in sorted(glob.glob(os.path.join(root, "omega_*"))):
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(group, "seed_*", "summary.json")))]
        if not runs:
            continue
        keys = BL_KEYS if "front_err" in runs[0]["metrics"] else BASE_KEYS + runs[0]["cfg"].get("metric_keys", [])
        row = {"group": os.path.basename(group), "omega_0": runs[0]["omega_0"], "n_params": runs[0]["n_params"],
               "seeds": " ".join(str(r["seed"]) for r in runs)}
        values = {k: [r["metrics"][k] for r in runs if k in r["metrics"]] for k in keys}
        values["lbfgs_iterations"] = [r["lbfgs_iterations"] for r in runs]
        values["time_min"] = [r["time_total_s"] / 60 for r in runs]
        for k, v in values.items():
            if v:
                v = np.asarray(v, float)
                row[k] = v.mean()
                row[k + "_std"] = v.std(ddof=1) if v.size > 1 else 0.0
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description='Mean and sample standard deviation over seeds, one row per omega_0 (and loss-weight variant).', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    a = ap.parse_args(argv)
    rows = summarize(a.root)
    if not rows:
        raise SystemExit(f"no completed runs under {a.root}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = os.path.join(a.root, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['group']:>20s}  seeds {r['seeds']:<12s}  MSE {r['mse']:.3e} +- {r['mse_std']:.1e}")
    print("written to", path)


if __name__ == "__main__":
    main()
