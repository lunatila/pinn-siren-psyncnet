"""Evaluate trained Buckley-Leverett SIREN models against the Welge solution (metrics of the paper).

    python -m siren.evaluate_bl --case convex path/to/model_final.pth [more .pth files]
"""
import argparse
import json

import numpy as np
import torch

from .model import Siren
from .problems import buckley_leverett as bl
from .train import float64_predictor


def main(argv=None):
    ap = argparse.ArgumentParser(description='Evaluate trained Buckley-Leverett SIREN models against the Welge solution (metrics of the paper).', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, choices=sorted(bl.CASES))
    ap.add_argument("models", nargs="+")
    a = ap.parse_args(argv)
    cfg = bl.config(a.case)
    results = []
    for path in a.models:
        model = Siren(2, cfg["width"], cfg["hidden_layers"], 1, cfg["omega_0"])
        model.load_state_dict(torch.load(path, map_location="cpu"))
        m = bl.evaluate(float64_predictor(model), cfg)
        results.append(m)
        extra = "".join(f" | {k} {v:.3e}" for k, v in m.items() if k.startswith("front_err_0") and not k.endswith("_std_t"))
        print(f"{path}: MSE {m['mse']:.3e} | front {m['front_err']:.3e}{extra} | mass {m['mass_err']:.3e}")
    if len(results) > 1:
        for k in [k for k in results[0] if k in ("mse", "mass_err") or (k.startswith("front_err") and "std" not in k)]:
            v = np.array([r[k] for r in results])
            print(f"{k}: {v.mean():.3e} +- {v.std(ddof=1):.3e} over {v.size} models")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
