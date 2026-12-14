# -*- coding: utf-8 -*-
"""Tabela das sementes das PINNs (MLP tanh) dos benchmarks: Burgers, Schrödinger, KdV e Allen-Cahn.

Não treina nada. Lê as métricas gravadas pelas rodadas lançadas por rodar_sementes_benchmarks.py:
    burgers/resultados/colocacao/seed_<N>/resultados_colocacao.csv        (linha lhs, N_f = 10000)
    schrodinger/resultados_colocacao/seed_<N>/resultados_colocacao.csv    (linha lhs, N_f = 20000)
    kdv/resultados/sementes/seed_<N>/resultados/metricas_lhs.json
    allen_cahn/resultados/sementes/seed_<N>/grid/semente_<N>/metricas.json   (fase 4, modelo final)

Entre sementes: média ± desvio padrão amostral (ddof = 1), mínimo, máximo e razão máx./mín. do MSE e do
erro L2 relativo. Entram na estatística as sementes 42, 0, 1, 2 e 3; outras sementes que estejam nas
pastas (por exemplo 1234 no Schrödinger e 44 no Allen-Cahn, as das rodadas das tabelas de cada equação)
aparecem na tabela, mas ficam fora da estatística.

Uso:
    python resumir_sementes_benchmarks.py
Grava resultados/resumo_sementes.json, .csv e .md nesta pasta.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
SEMENTES_DA_ESTATISTICA = (42, 0, 1, 2, 3)


def linha_do_csv(caminho, **filtro):
    with open(caminho, encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if all(r[k] == v for k, v in filtro.items()))


def ler_burgers(pasta, seed):
    r = linha_do_csv(os.path.join(pasta, "resultados_colocacao.csv"), metodo="lhs", n_f="10000")
    return {"seed": seed, "mse": float(r["mse"]), "l2_rel": float(r["l2_rel_frobenius"]), "r2": float(r["r2"])}


def ler_schrodinger(pasta, seed):
    r = linha_do_csv(os.path.join(pasta, "resultados_colocacao.csv"), method="lhs", n_f="20000")
    return {"seed": seed, "mse": float(r["mse"]), "l2_rel": float(r["rel_l2"]), "r2": float(r["r2"])}


def ler_kdv(pasta, seed):
    with open(os.path.join(pasta, "resultados", "metricas_lhs.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    return {"seed": seed, "mse": r["mse"], "l2_rel": r["l2_rel"], "r2": r["r2"], "modelo_final": r["modelo_final"]}


def ler_allen_cahn(pasta, seed):
    with open(os.path.join(pasta, "grid", f"semente_{seed}", "metricas.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    f = r["fase4"]["final"]
    return {"seed": seed, "mse": f["MSE"], "l2_rel": f["L2_rel"], "r2": f["R2"],
            "l2_rel_fase1": r["fase1"]["L2_rel"], "l2_rel_fase3": r["fase3"]["L2_rel"]}


# benchmark -> (rótulo, pasta das sementes relativa à raiz, função de leitura)
BENCHMARKS = {
    "burgers":     ("Burgers (5×30, LHS, N_f = 10 000)",
                    os.path.join("burgers", "resultados", "colocacao"), ler_burgers),
    "schrodinger": ("Schrödinger (5×100, LHS, N_f = 20 000), erro em |h|",
                    os.path.join("schrodinger", "resultados_colocacao"), ler_schrodinger),
    "kdv":         ("KdV (6×128, LHS, N_f = 20 000)",
                    os.path.join("kdv", "resultados", "sementes"), ler_kdv),
    "allen_cahn":  ("Allen–Cahn (6×128, grade + RAD)",
                    os.path.join("allen_cahn", "resultados", "sementes"), ler_allen_cahn),
}


def estatistica(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "media": float(v.mean()), "dp": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "min": float(v.min()), "max": float(v.max()), "razao_max_min": float(v.max() / v.min()),
            "media_geometrica": float(np.exp(np.mean(np.log(v))))}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console do Windows
    ap = argparse.ArgumentParser(description="Tabela das sementes das PINNs dos benchmarks.")
    ap.add_argument("--raiz", default=AQUI, help="pasta que contém burgers/, schrodinger/, kdv/ e allen_cahn/")
    a = ap.parse_args()

    saida, linhas_csv = {}, []
    md = ["# Benchmarks do MLP: dispersão entre sementes", ""]
    for bench, (rotulo, sub, ler) in BENCHMARKS.items():
        rodadas = []
        pastas = [p for p in glob.glob(os.path.join(a.raiz, sub, "seed_*")) if re.search(r"seed_(\d+)$", p)]
        for pasta in sorted(pastas, key=lambda p: int(re.search(r"seed_(\d+)$", p).group(1))):
            seed = int(re.search(r"seed_(\d+)$", pasta).group(1))
            try:
                rodadas.append(ler(pasta, seed))
            except (FileNotFoundError, StopIteration):
                pass                                   # rodada ainda não concluída
        conjunto = [r for r in rodadas if r["seed"] in SEMENTES_DA_ESTATISTICA]
        if not conjunto:
            continue
        est = {k: estatistica([r[k] for r in conjunto]) for k in ("mse", "l2_rel")}
        saida[bench] = {"rotulo": rotulo, "rodadas": rodadas, "entre_sementes": est,
                        "sementes_na_estatistica": [r["seed"] for r in conjunto]}

        md += [f"## {rotulo}", "", "| Rodada | MSE | L2 relativo | R² |", "|---|---|---|---|"]
        for r in rodadas:
            nota = "" if r["seed"] in SEMENTES_DA_ESTATISTICA else " (fora da estatística)"
            md.append(f"| Semente {r['seed']}{nota} | {r['mse']:.4e} | {r['l2_rel']:.4e} | {r['r2']:.6f} |")
            linhas_csv.append({"benchmark": bench, **{k: r.get(k) for k in ("seed", "mse", "l2_rel", "r2")}})
        m, l = est["mse"], est["l2_rel"]
        md += [f"| **Entre sementes {sorted(saida[bench]['sementes_na_estatistica'])} (n = {m['n']})** | "
               f"**{m['media']:.2e} ± {m['dp']:.2e}** | **{l['media']:.2e} ± {l['dp']:.2e}** | |",
               f"| Mín. – máx. | {m['min']:.2e} – {m['max']:.2e} (×{m['razao_max_min']:.1f}) | "
               f"{l['min']:.2e} – {l['max']:.2e} (×{l['razao_max_min']:.1f}) | |", ""]

    if not saida:
        raise SystemExit(f"Nenhuma rodada concluída em {a.raiz}. Rode antes rodar_sementes_benchmarks.py.")

    pasta = os.path.join(a.raiz, "resultados")
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "resumo_sementes.json"), "w", encoding="utf-8") as fh:
        json.dump(saida, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(pasta, "resumo_sementes.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas_csv[0].keys()))
        w.writeheader()
        w.writerows(linhas_csv)
    with open(os.path.join(pasta, "resumo_sementes.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
