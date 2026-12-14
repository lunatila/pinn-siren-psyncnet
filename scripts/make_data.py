import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import generate_bl_datasets as gen


def main():
    out = os.path.join(ROOT, "data")
    os.makedirs(out, exist_ok=True)
    for label, fn in (("mobility-ratio sweep", gen.generate_sweep_mobility),
                      ("Corey-exponent sweep", gen.generate_sweep_corey),
                      ("permeability-ratio sweep", gen.generate_sweep_perm)):
        print(f"{label} ->", fn(out_dir=out))
    print("training set ->", gen.generate_fusion_sweep_dataset(out_dir=out))
    print("test set ->", gen.generate_fusion_dataset(out_dir=out))


if __name__ == "__main__":
    main()
