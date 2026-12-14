import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the four surrogates of one seed from scratch.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="full experts, then one short epoch per stage and a small test set")
    a = ap.parse_args(argv)
    s, smoke = str(a.seed), ["--smoke"] if a.smoke else []
    sfx = "_smoke" if a.smoke else ""
    ft = ["--epochs", "1"] if a.smoke else ["--epochs", "10"]
    stages = [
        ["experts", "bl", "--seeds", s],
        ["fusion-mse", "bl", "--K", "12", "--seeds", s],
        ["fusion-phys", "bl", "--K", "12", "--law", "godunov", "--phys-weight", "0.1",
         "--init", f"seed{{seed}}_fusion_mse_K12{sfx}.pth", *ft, "--seeds", s],
        ["baseline-mse", "bl", "--K", "12", "--grad-clip", "1", "--seeds", s],
        ["baseline-phys", "bl", "--K", "12", "--law", "godunov", "--phys-weight", "0.1", "--grad-clip", "1",
         "--init", f"seed{{seed}}_baseline_mse_K12_clip1{sfx}.pth", *ft, "--seeds", s],
    ]
    if not a.smoke:
        stages.append(["baseline-mse", "bl", "--K", "12", "--grad-clip", "1", "--epochs", "65", "--seeds", s])
    os.makedirs(os.path.join(ROOT, "results", "axis_only", "bl"), exist_ok=True)
    for st in stages:
        cmd = [sys.executable, "-m", "pde_benchmarks.axis_only.run", *st, *([] if st[0] == "experts" else smoke)]
        print("\n>>>", " ".join(cmd[1:]), flush=True)
        t0 = time.time()
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"<<< {st[0]} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
