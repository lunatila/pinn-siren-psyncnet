# -*- coding: utf-8 -*-
"""Treina as PINNs do Buckley-Leverett para várias sementes.

Para cada rodada e semente chama treinar_variante_a.py (rodadas convex, non_convex, concave,
non_convex_eps1e-2 e non_convex_eps1e-3) ou treinar_variante_b.py (rodada variante_B).
Cada treino grava em resultados/<rodada>/seed_<N>/. Rodadas que já têm o modelo final são puladas,
a menos que se use --forcar.

Uso (as cinco sementes do artigo, duas rodadas em paralelo na mesma GPU):
    python rodar_sementes.py --seeds 42 0 1 2 3 --workers 2
Só algumas rodadas:
    python rodar_sementes.py --rodadas non_convex variante_B --seeds 42
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from bl_comum import PASTA_RESULTADOS, RODADA_B, RODADAS_A, pasta_rodada

AQUI = os.path.dirname(os.path.abspath(__file__))
TODAS = list(RODADAS_A) + [RODADA_B]


def modelo_final(rodada, seed):
    pasta = pasta_rodada(PASTA_RESULTADOS, rodada, seed)
    if rodada == RODADA_B:
        return os.path.join(pasta, "checkpoints_lbfgs", "lbfgs_BEST.pt")
    return os.path.join(pasta, "modelos", "modelo_adabelief_lbfgs.pt")


def rodar(rodada, seed, forcar):
    final = modelo_final(rodada, seed)
    if os.path.exists(final) and not forcar:
        return rodada, seed, 0.0, "já concluída (pulada)"
    if rodada == RODADA_B:
        comando = [sys.executable, "-u", "treinar_variante_b.py", "--seed", str(seed)]
    else:
        comando = [sys.executable, "-u", "treinar_variante_a.py", "--rodada", rodada, "--seed", str(seed)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    p = subprocess.run(comando, cwd=AQUI, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if p.returncode == 0 and os.path.exists(final):
        return rodada, seed, dt, "ok"
    return rodada, seed, dt, "FALHOU:\n" + "\n".join(p.stderr.splitlines()[-15:])


def main():
    ap = argparse.ArgumentParser(description="Treina as PINNs do Buckley-Leverett para várias sementes.")
    ap.add_argument("--rodadas", nargs="+", default=TODAS, choices=TODAS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--workers", type=int, default=1, help="treinos em paralelo")
    ap.add_argument("--forcar", action="store_true", help="treina de novo mesmo se já houver modelo final")
    a = ap.parse_args()

    tarefas = [(r, s) for r in a.rodadas for s in a.seeds]
    print(f"{len(tarefas)} treinos, {a.workers} em paralelo. O andamento de cada um fica em "
          f"resultados/<rodada>/seed_<N>/treino_log.txt", flush=True)
    falhas = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for rodada, seed, dt, msg in ex.map(lambda rs: rodar(*rs, a.forcar), tarefas):
            print(f"[{time.strftime('%H:%M:%S')}] {rodada} seed={seed}: {msg} ({dt / 60:.1f} min)", flush=True)
            falhas += msg.startswith("FALHOU")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
