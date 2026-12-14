import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from pde_benchmarks.axis_only import data as D
from pde_benchmarks.axis_only import run as RN
from pde_benchmarks.axis_only import seed_summary as SS
from pde_benchmarks.psyncnet import models as m

PDE, K = "bl", 12
FILES = {
    "PSyncNet data-only": "seed{s}_fusion_mse_K12.pth",
    "PSyncNet + Godunov": "fusion_phys_godunov_w0.1_K12_ft10_seed{s}.pth",
    "FNO data-only": "seed{s}_baseline_mse_K12_clip1_e65.pth",
    "FNO + Godunov": "baseline_phys_godunov_w0.1_K12_ft10_seed{s}.pth",
}
SHOW = [("bt_within_10", "BT +-10% (of 200)", "{:.0f}"), ("bt_within_20", "BT +-20% (of 200)", "{:.0f}"),
        ("no_bt", "No BT", "{:.0f}"), ("bt_abs_rel_err_median", "|e| median", "{:.3f}"),
        ("bt_abs_rel_err_p90", "|e| p90", "{:.3f}"), ("bt_bias_mean", "bias of e", "{:+.3f}"),
        ("l2_final_median", "final L2 (median)", "{:.4f}"), ("mb_rollout_median", "volume error (median)", "{:.4f}")]


def load_models(seed, ckpt_dir, device):
    axis = D.load_axis(PDE)
    C, P = axis["U"].shape[2], len(axis["param_names"])
    experts = RN.load_experts(PDE, axis, seed, device, out_dir=ckpt_dir)
    folder = os.path.join(ckpt_dir, PDE)
    models = {}
    for name in ("PSyncNet data-only", "PSyncNet + Godunov"):
        fusion = RN.build_fusion(PDE, C, P, device)
        fusion.load_state_dict(torch.load(os.path.join(folder, FILES[name].format(s=seed)), map_location=device))
        models[name] = m.PSyncNet(experts, fusion, residual=RN.CFG[PDE]["residual"]).freeze_experts()
    target = RN._n_params(models["PSyncNet data-only"])
    width = m.matched_width(target, C + P, C, RN.MODES)
    for name in ("FNO data-only", "FNO + Godunov"):
        base = RN.build_baseline(PDE, C, P, width, device)
        base.fno.load_state_dict(torch.load(os.path.join(folder, FILES[name].format(s=seed)), map_location=device))
        models[name] = base
    return models


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate trained surrogates on the 200 Buckley-Leverett test cases.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-dir", default=os.path.join(ROOT, "checkpoints"),
                    help="folder that contains bl/<checkpoint files> (default: the shipped seed-0 models)")
    ap.add_argument("--out", default=None, help="optional JSON file for the per-model metrics")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}; seed {a.seed}; checkpoints in {a.ckpt_dir}")
    models = load_models(a.seed, a.ckpt_dir, device)
    test = D.load_test(PDE)
    with torch.no_grad():
        ev = RN.evaluate(PDE, models, test, device)
    res = {name: SS.metrics(ev["per_case"][name]) for name in models}
    print(f"\n{'':24s}" + "".join(f"{n:>20s}" for n in models))
    for key, label, fmt in SHOW:
        print(f"{label:24s}" + "".join(f"{fmt.format(res[n][key]):>20s}" for n in models))
    if a.out:
        with open(a.out, "w", encoding="utf8") as fh:
            json.dump({"seed": a.seed, "metrics": res}, fh, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
