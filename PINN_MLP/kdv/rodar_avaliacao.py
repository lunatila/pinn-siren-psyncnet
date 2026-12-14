# -*- coding: utf-8 -*-
"""
Estudo dos pontos de colocação da equação de Korteweg-de Vries.

Roda korteweg_de_vries_mini_batch.py para cada tipo de amostragem dos pontos de colocação
(grid, lhs, random, sobol), em sequência, e monta a tabela comparativa das métricas.
A rodada 'lhs' com a semente 42 é a rodada do artigo (MSE = 1.7583e-04).

Uso:
    python rodar_avaliacao.py                 # roda as que ainda não têm resultado
    python rodar_avaliacao.py --refazer       # roda todas de novo
    python rodar_avaliacao.py grid sobol      # roda só as escolhidas
    python rodar_avaliacao.py --seed 0 --saida estudo_seed_0   # outra semente, em outra pasta

Saídas (dentro da pasta de saída; padrão: a pasta deste script):
    logs/<amostragem>.log                 # saída completa de cada treino
    resultados/metricas_<amostragem>.json # métricas de cada treino
    resultados/comparacao_amostragens.csv # tabela comparativa
"""

import os
import sys
import csv
import json
import argparse
import subprocess

AMOSTRAGENS = ['grid', 'lhs', 'random', 'sobol']

PASTA  = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(PASTA, 'korteweg_de_vries_mini_batch.py')

parser = argparse.ArgumentParser(
    description='Roda korteweg_de_vries_mini_batch.py para cada amostragem dos pontos de colocação '
                'e monta a tabela comparativa das métricas.')
parser.add_argument('amostragens', nargs='*', type=str.lower, choices=AMOSTRAGENS,
                    help='amostragens a rodar (padrão: todas)')
parser.add_argument('--refazer', action='store_true',
                    help='roda de novo mesmo as amostragens que já têm resultado')
parser.add_argument('--seed', type=int, default=42,
                    help='semente passada ao script de treino (padrão: 42, a do artigo)')
parser.add_argument('--saida', default=None,
                    help='pasta de saída (padrão: a pasta deste script)')
args = parser.parse_args()

PASTA_SAIDA = os.path.abspath(args.saida) if args.saida else PASTA
os.makedirs(PASTA_SAIDA, exist_ok=True)
os.chdir(PASTA_SAIDA)
os.makedirs('logs', exist_ok=True)
os.makedirs('resultados', exist_ok=True)

refazer  = args.refazer
pedidas  = args.amostragens or AMOSTRAGENS

# sem janelas: as figuras são só salvas em plotagens/<amostragem>/
env = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8')

for amostragem in pedidas:
    arq_res = os.path.join('resultados', f'metricas_{amostragem}.json')
    if os.path.exists(arq_res) and not refazer:
        print(f"[{amostragem}] já tem resultado ({arq_res}); pulando. Use --refazer para rodar de novo.")
        continue

    arq_log = os.path.join('logs', f'{amostragem}.log')
    print(f"[{amostragem}] treinando... (log em {arq_log})", flush=True)
    with open(arq_log, 'w', encoding='utf-8') as log:
        ret = subprocess.run([sys.executable, '-u', SCRIPT, amostragem,
                              '--seed', str(args.seed), '--saida', PASTA_SAIDA],
                             stdout=log, stderr=subprocess.STDOUT, env=env)
    if ret.returncode != 0:
        print(f"[{amostragem}] FALHOU (código {ret.returncode}); veja {arq_log}", flush=True)
    else:
        print(f"[{amostragem}] concluído.", flush=True)

### Tabela comparativa

linhas = []
for amostragem in AMOSTRAGENS:
    arq_res = os.path.join('resultados', f'metricas_{amostragem}.json')
    if os.path.exists(arq_res):
        with open(arq_res, encoding='utf-8') as fp:
            linhas.append(json.load(fp))

if not linhas:
    sys.exit("Nenhum resultado encontrado.")

colunas = ['nome', 'N_f', 'mse', 'l2_rel', 'r2', 'rmse', 'mad', 'loss_final',
           'modelo_final', 'tempo_adam_s', 'tempo_lbfgs_s']

arq_csv = os.path.join('resultados', 'comparacao_amostragens.csv')
with open(arq_csv, 'w', newline='', encoding='utf-8-sig') as fp:
    w = csv.DictWriter(fp, fieldnames=colunas, extrasaction='ignore', delimiter=';')
    w.writeheader()
    w.writerows(linhas)

print()
print(f"{'Amostragem':<24}{'N_f':>7}{'MSE':>12}{'L2 rel':>12}{'R2':>11}  Modelo final")
for r in linhas:
    print(f"{r['nome']:<24}{r['N_f']:>7}{r['mse']:>12.4e}{r['l2_rel']:>12.4e}{r['r2']:>11.6f}  {r['modelo_final']}")
print(f"\nTabela salva em: {arq_csv}")
