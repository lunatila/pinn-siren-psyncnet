import argparse
import json
import os

import numpy as np

from pde_benchmarks.axis_only import run as RN

PSN_VARIANT = os.environ.get("PSN_VARIANT", "")
V = f"_{PSN_VARIANT}" if PSN_VARIANT else ""
MODELS = {
    "PSyncNet data-only": (f"bl_fusion_mse_K12{V}_seed{{s}}_metrics.json", "fusion_mse_K12"),
    "PSyncNet + Godunov": (f"bl_fusion_phys_godunov_w0.1_K12_ft10{V}_seed{{s}}_metrics.json", "fusion"),
    "FNO data-only": ("bl_baseline_mse_K12_clip1_e65_seed{s}_metrics.json", "baseline_mse_K12"),
    "FNO + Godunov": ("bl_baseline_phys_godunov_w0.1_K12_ft10_seed{s}_metrics.json", "baseline_phys"),
}


def per_case(seed, model):
    fname, key = MODELS[model]
    with open(os.path.join(RN.OUT_DIR, fname.format(s=seed)), encoding="utf8") as fh:
        pc = json.load(fh)["test"]["per_case"][key]
    if "tau_bt_pred" not in pc:
        with open(os.path.join(RN.OUT_DIR, "bl_breakthrough_signed_fusion_mse_seed0.json"), encoding="utf8") as fh:
            sg = json.load(fh)["K12"]
        assert list(map(bool, sg["detected"])) == list(map(bool, pc["breakthrough_detected"]))
        pc["tau_bt_pred"], pc["tau_bt_true"] = sg["tau_pred"], sg["tau_true"]
    return pc


def bt_arrays(pc):
    det = np.asarray(pc["breakthrough_detected"], bool)
    tp = np.asarray([np.nan if v is None else v for v in pc["tau_bt_pred"]], float)
    tt = np.asarray(pc["tau_bt_true"], float)
    e = np.where(det, (tp - tt) / tt, np.nan)
    return det, e, tp, tt


def metrics(pc):
    l2 = np.asarray(pc["rollout_rel_l2_final"], float)
    det, e, tp, tt = bt_arrays(pc)
    a = np.abs(e[det])
    return {"l2_final_median": float(np.median(l2)), "l2_final_mean": float(np.mean(l2)),
            "mb_rollout_median": float(np.median(np.asarray(pc["rollout_mass_balance"], float))),
            "bt_within_10": int((a <= 0.1).sum()), "bt_within_20": int((a <= 0.2).sum()), "no_bt": int((~det).sum()),
            "bt_abs_rel_err_median": float(np.median(a)), "bt_abs_rel_err_mean": float(np.mean(a)),
            "bt_abs_rel_err_p90": float(np.quantile(a, 0.9)), "bt_bias_mean": float(np.mean(e[det])),
            "bt_abs_err_tau_median": float(np.median(np.abs(tp - tt)[det]))}


def paired(pc_a, pc_b):
    da, ea, _, _ = bt_arrays(pc_a)
    db, eb, _, _ = bt_arrays(pc_b)
    both = da & db
    return {"n_both": int(both.sum()), "a_abs_median": float(np.median(np.abs(ea[both]))),
            "b_abs_median": float(np.median(np.abs(eb[both]))),
            "frac_a_better": float(np.mean(np.abs(ea[both]) < np.abs(eb[both])))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args(argv)
    out = {"seeds": a.seeds, "per_seed": {}, "paired_psyncnet_vs_fno_godunov": {}}
    for s in a.seeds:
        pcs = {mdl: per_case(s, mdl) for mdl in MODELS}
        out["per_seed"][s] = {mdl: metrics(pc) for mdl, pc in pcs.items()}
        out["paired_psyncnet_vs_fno_godunov"][s] = paired(pcs["PSyncNet + Godunov"], pcs["FNO + Godunov"])
    agg = {}
    for mdl in MODELS:
        agg[mdl] = {}
        for k in out["per_seed"][a.seeds[0]][mdl]:
            v = np.array([out["per_seed"][s][mdl][k] for s in a.seeds], float)
            agg[mdl][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                           "min": float(v.min()), "max": float(v.max())}
    out["aggregate"] = agg
    path = os.path.join(RN.OUT_DIR, f"bl_seed_summary{V}.json")
    with open(path, "w", encoding="utf8") as fh:
        json.dump(out, fh, indent=1)
    keys = list(out["per_seed"][a.seeds[0]][list(MODELS)[0]])
    for mdl in MODELS:
        print(f"\n{mdl}")
        for k in keys:
            per = " ".join(f"{out['per_seed'][s][mdl][k]:.4g}" for s in a.seeds)
            print(f"  {k:26s} {agg[mdl][k]['mean']:.4g} ± {agg[mdl][k]['std']:.2g}   [{per}]")
    print("\npaired |e| (PSyncNet+G vs FNO+G):", json.dumps(out["paired_psyncnet_vs_fno_godunov"]))
    print("wrote", path)


if __name__ == "__main__":
    main()
