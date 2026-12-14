# -*- coding: utf-8 -*-
"""Treina as PINNs (MLP tanh) dos quatro benchmarks para várias sementes, na configuração das rodadas
que estão nas tabelas do artigo. Só a semente muda de uma rodada para outra.

    burgers      burgers/burgers_colocacao.py               rede 5 x 30, LHS, N_f = 10 000
    schrodinger  schrodinger/estudo_colocacao.py            rede 5 x 100, LHS, N_f = 20 000
    kdv          kdv/korteweg_de_vries_mini_batch.py lhs    rede 6 x 128, LHS, N_f = 20 000
    allen_cahn   allen_cahn/allen_cahn_pipeline.py          rede 6 x 128, grade + refinamento (RAD)

Cada tarefa é um processo separado (uma semente por processo), e as saídas vão para:
    burgers/resultados/colocacao/seed_<N>/
    schrodinger/resultados_colocacao/seed_<N>/
    kdv/resultados/sementes/seed_<N>/
    allen_cahn/resultados/sementes/seed_<N>/
Tarefas que já têm o arquivo de métricas são puladas. Depois, resumir_sementes_benchmarks.py monta a tabela.

Uso (as cinco sementes do artigo nos quatro benchmarks):
    python rodar_sementes_benchmarks.py
Só algumas tarefas, no formato benchmark:semente, na ordem de execução:
    python rodar_sementes_benchmarks.py --tarefas burgers:42 kdv:0 allen_cahn:3 --workers 2
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

AQUI = os.path.dirname(os.path.abspath(__file__))
BENCHMARKS = ["burgers", "schrodinger", "kdv", "allen_cahn"]
SEMENTES = [42, 0, 1, 2, 3]


def pasta_saida(bench, seed):
    """Pasta em que a rodada (bench, seed) grava os seus arquivos."""
    return {
        "burgers":     os.path.join(AQUI, "burgers", "resultados", "colocacao", f"seed_{seed}"),
        "schrodinger": os.path.join(AQUI, "schrodinger", "resultados_colocacao", f"seed_{seed}"),
        "kdv":         os.path.join(AQUI, "kdv", "resultados", "sementes", f"seed_{seed}"),
        "allen_cahn":  os.path.join(AQUI, "allen_cahn", "resultados", "sementes", f"seed_{seed}"),
    }[bench]


def arquivo_metricas(bench, seed):
    """Arquivo que a rodada grava ao terminar (é ele que resumir_sementes_benchmarks.py lê)."""
    d = pasta_saida(bench, seed)
    return {
        "burgers":     os.path.join(d, "resultados_colocacao.csv"),
        "schrodinger": os.path.join(d, "resultados_colocacao.csv"),
        "kdv":         os.path.join(d, "resultados", "metricas_lhs.json"),
        "allen_cahn":  os.path.join(d, "grid", f"semente_{seed}", "metricas.json"),
    }[bench]


def comando(bench, seed):
    d = pasta_saida(bench, seed)
    return {
        "burgers":     ["burgers_colocacao.py", "--seed", str(seed), "--saida", d],
        "schrodinger": ["estudo_colocacao.py", "--seed", str(seed), "--saida", d],
        "kdv":         ["korteweg_de_vries_mini_batch.py", "lhs", "--seed", str(seed), "--saida", d],
        "allen_cahn":  ["allen_cahn_pipeline.py", "--sementes", str(seed), "--saida", d],
    }[bench]


def rodar(bench, seed):
    if os.path.exists(arquivo_metricas(bench, seed)):
        return bench, seed, 0.0, "já concluída (pulada)"
    d = pasta_saida(bench, seed)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    t0 = time.time()
    with open(os.path.join(d, "treino_log.txt"), "a", encoding="utf-8") as log:
        rc = subprocess.run([sys.executable, "-u"] + comando(bench, seed), cwd=os.path.join(AQUI, bench), env=env,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc == 0 and os.path.exists(arquivo_metricas(bench, seed)):
        return bench, seed, dt, "ok"
    return bench, seed, dt, f"FALHOU (ver {os.path.join(d, 'treino_log.txt')})"


def main():
    ap = argparse.ArgumentParser(description="Treina as PINNs dos benchmarks para várias sementes.")
    ap.add_argument("--tarefas", nargs="+", default=[f"{b}:{s}" for b in BENCHMARKS for s in SEMENTES],
                    help="benchmark:semente (padrão: os quatro benchmarks com as sementes 42 0 1 2 3)")
    ap.add_argument("--workers", type=int, default=1, help="treinos em paralelo")
    a = ap.parse_args()

    tarefas = []
    for t in a.tarefas:
        bench, _, seed = t.partition(":")
        if bench not in BENCHMARKS or not seed.isdigit():
            ap.error(f"tarefa inválida: {t!r} (use benchmark:semente, com benchmark em {BENCHMARKS})")
        tarefas.append((bench, int(seed)))

    print(f"{len(tarefas)} treinos, {a.workers} em paralelo", flush=True)
    falhas = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for bench, seed, dt, msg in ex.map(lambda bs: rodar(*bs), tarefas):
            print(f"[{time.strftime('%H:%M:%S')}] {bench} seed={seed}: {msg} ({dt / 60:.1f} min)", flush=True)
            falhas += msg.startswith("FALHOU")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
