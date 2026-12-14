# -*- coding: utf-8 -*-
"""Métricas de cada semente das PINNs do Buckley-Leverett (Variantes A e B) e dispersão entre sementes.

Não treina nada: lê os modelos finais gravados por treinar_variante_a.py e treinar_variante_b.py em
    resultados/<rodada>/seed_<N>/modelos/modelo_adabelief_lbfgs.pt        (Variante A)
    resultados/variante_B/seed_<N>/checkpoints_lbfgs/lbfgs_BEST.pt        (Variante B)

Métricas (a referência é sempre a solução analítica):
    MSE, erro absoluto médio (MAE), R² e L2 relativo no domínio, em uma malha de 200 x 200 pontos.
    Frente: |x_PINN - x_analítico| na primeira travessia descendente do limiar, em x = linspace(0, 1, 10001),
            nos tempos t = 0.12, 0.23, 0.35 e 0.47. Limiar = (Sw_inicial + Sw_frente) / 2 nos casos com choque;
            no côncavo (rarefação pura) usam-se as isolinhas Sw = 0.5 e Sw = 0.25.
    Massa:  |V_PINN - V_analítico| / V_analítico, com V = ∫ Sw dx (trapézio, 20001 pontos),
            em t = 0.05, 0.10, ..., 0.50 antes do breakthrough.
    Breakthrough: primeiro t em que Sw(1, t) sobe acima do limiar.
Dentro de cada semente, frente e massa são média ± desvio padrão amostral sobre os tempos.
Entre sementes: média ± desvio padrão amostral (ddof = 1) dos valores das sementes, mais mínimo e máximo.

As duas variantes são avaliadas como nas rodadas do artigo: a Variante A em float64, contra a solução
de Welge de bl_comum.py, com t ∈ [1e-4, 1] no MSE; a Variante B em float32, contra a solução analítica
discretizada em 1000 saturações, com t ∈ [0.01, 1] no MSE.

Uso:
    python avaliar_sementes.py --seeds 42 0 1 2 3

Grava resumo_sementes.json, resumo_sementes.csv e resumo_sementes.md na pasta de resultados.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import torch

from bl_comum import (CASOS, EPS_CANTO, PASTA_RESULTADOS, PINN, RODADA_B, RODADAS_A, TEMPOS_PERFIS, carregar_modelo,
                      device, metricas, pasta_rodada, prever, referencia_variante_b, travessia, welge)

ROTULOS = {
    "convex":             "Convexo A (ε = 5×10⁻³)",
    "non_convex":         "Não convexo A (ε = 2.5×10⁻³)",
    "concave":            "Côncavo A (ε = 10⁻³)",
    "non_convex_eps1e-2": "Não convexo A, ε = 10⁻²",
    "non_convex_eps1e-3": "Não convexo A, ε = 10⁻³",
    RODADA_B:             "Não convexo B (Oleinik, sem difusão)",
}

# grandezas resumidas entre sementes
CAMPOS_ENTRE_SEMENTES = ["mse", "mae", "r2", "l2_rel", "frente_abs_media", "frente_sinal_media", "massa_rel_media",
                         "massa_sinal_media", "massa_rel_ultimo_t", "iso025_abs_media", "t_bt_pinn",
                         "loss_final", "lbfgs_iter", "lbfgs_aval"]
# colunas do CSV (uma linha por rodada e semente)
CAMPOS_CSV = ["mse", "r2", "l2_rel", "frente_abs_media", "frente_abs_dp", "frente_sinal_media", "frente_n_validos",
              "massa_rel_media", "massa_rel_dp", "massa_sinal_media", "massa_rel_ultimo_t", "iso025_abs_media",
              "iso025_abs_dp", "t_bt_welge", "t_bt_pinn", "loss_adabelief", "loss_final", "lbfgs_iter",
              "lbfgs_aval", "grad_max"]


def media_dp(v):
    """Média e desvio padrão amostral dos valores finitos."""
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan"))


def n_cruzamentos(s, limiar):
    """Número de vezes que o perfil cruza o limiar (mais de 1 indica perfil não monótono)."""
    return int(np.sum(np.diff(np.sign(s - limiar)) != 0))


# ------------------------------------------------------------------ Variante A
def ler_log_variante_a(caminho):
    """Perdas, contagem do L-BFGS e erro no domínio gravados por treinar_variante_a.py."""
    out = {"loss_adabelief": None, "loss_final": None, "lbfgs_iter": None, "lbfgs_aval": None,
           "grad_max": None, "mse_log": None, "r2_log": None}
    if not os.path.isfile(caminho):
        return out
    with open(caminho, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    m = re.findall(r"Melhor loss AdaBelief:\s*([0-9.eE+-]+)", txt)
    out["loss_adabelief"] = float(m[-1]) if m else None
    m = re.findall(r"Melhor loss final:\s*([0-9.eE+-]+)", txt)
    out["loss_final"] = float(m[-1]) if m else None
    m = re.search(r"Itera\S+es:\s*(\d+)\s*\|\s*avalia\S+es:\s*(\d+)\s*\|\s*maior gradiente:\s*([0-9.eE+-]+)", txt)
    if m:
        out["lbfgs_iter"], out["lbfgs_aval"], out["grad_max"] = int(m.group(1)), int(m.group(2)), float(m.group(3))
    m = re.search(r"^Dom\S+nio\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", txt, re.M)
    if m:
        out["r2_log"], out["mse_log"] = float(m.group(1)), float(m.group(2))
    return out


def avaliar_variante_a(rodada, pasta):
    """Métricas do modelo final da Variante A gravado em pasta/modelos."""
    caso, eps = RODADAS_A[rodada]
    c = CASOS[caso]
    W = welge(c)
    m = carregar_modelo(os.path.join(pasta, "modelos", "modelo_adabelief_lbfgs.pt"))

    sw_ini = c["swr"]
    choque = W["sw_frente"] > sw_ini + 1e-2
    limiar = (sw_ini + W["sw_frente"]) / 2 if choque else 0.5

    # erro no domínio (mesma malha do script de treino)
    X, T = np.meshgrid(np.linspace(0, 1, 200), np.linspace(EPS_CANTO, 1, 200))
    sw_pinn, sw_ref = prever(m, X, T), W["sw_xt"](X.ravel(), T.ravel())
    r2, mse, l2 = (float(v) for v in metricas(sw_pinn, sw_ref))
    mae = float(np.mean(np.abs(sw_pinn - sw_ref)))

    # breakthrough (define também os tempos válidos para a frente e para a massa)
    tt = np.linspace(0, 1, 100001)
    t_bt_w = travessia(tt, W["sw_xt"](np.ones_like(tt), tt), limiar, descendo=False)
    t_bt_p = travessia(tt, prever(m, np.ones_like(tt), tt), limiar, descendo=False)
    t_lim_frente = t_bt_w if np.isfinite(t_bt_w) else np.inf    # nan: o limiar não chega a x = 1 em t ≤ 1
    t_lim_massa = 1 / max(W["v_choque"], W["dfw"](sw_ini))      # primeira chegada de qualquer saturação a x = 1

    # posição da frente
    xf = np.linspace(0, 1, 10001)
    f_tempos, f_erro, f_cruz = [], [], []
    for t in TEMPOS_PERFIS:
        if not t < t_lim_frente:
            continue
        sw_pinn = prever(m, xf, t)
        xa = travessia(xf, W["sw_xt"](xf, t), limiar, descendo=True)
        xp = travessia(xf, sw_pinn, limiar, descendo=True)
        f_tempos.append(t)
        f_erro.append(xp - xa)
        f_cruz.append(n_cruzamentos(sw_pinn, limiar))
    f_abs = [abs(e) for e in f_erro]
    fm, fd = media_dp(f_abs)

    # balanço de massa
    xm = np.linspace(0, 1, 20001)
    m_tempos, m_rel, m_sinal = [], [], []
    for k in range(1, 11):
        t = round(0.05 * k, 2)
        if not t < t_lim_massa:
            continue
        va = float(np.trapezoid(W["sw_xt"](xm, t), xm))
        vp = float(np.trapezoid(prever(m, xm, t), xm))
        m_tempos.append(t)
        m_rel.append(abs(vp - va) / va)
        m_sinal.append((vp - va) / va)
    mm, md = media_dp(m_rel)

    res = {"caso": rodada, "rotulo": ROTULOS[rodada], "variante": "A", "eps": eps,
           "tipo": "choque" if choque else "rarefação pura",
           "sw_frente": W["sw_frente"], "v_choque": W["v_choque"], "limiar": limiar,
           "mse": mse, "mae": mae, "r2": r2, "l2_rel": l2,
           "frente_tempos": f_tempos, "frente_erro": f_erro, "frente_n_cruzamentos": f_cruz,
           "frente_n_validos": int(np.sum(np.isfinite(f_abs))), "frente_n_tempos": len(TEMPOS_PERFIS),
           "frente_abs_media": fm, "frente_abs_dp": fd, "frente_sinal_media": media_dp(f_erro)[0],
           "massa_tempos": m_tempos, "massa_erro_rel": m_rel,
           "massa_rel_media": mm, "massa_rel_dp": md, "massa_sinal_media": media_dp(m_sinal)[0],
           "massa_rel_ultimo_t": m_rel[-1] if m_rel else float("nan"),
           "t_bt_welge": t_bt_w, "t_bt_pinn": t_bt_p}

    if not choque:      # côncavo: segunda isolinha (Sw = 0.25), mesma regra de travessia
        e = []
        for t in TEMPOS_PERFIS:
            xa = travessia(xf, W["sw_xt"](xf, t), 0.25, descendo=True)
            xp = travessia(xf, prever(m, xf, t), 0.25, descendo=True)
            e.append(xp - xa)
        res["iso025_erro"] = e
        res["iso025_abs_media"], res["iso025_abs_dp"] = media_dp(np.abs(e))
        res["iso025_sinal_media"] = media_dp(e)[0]

    res.update(ler_log_variante_a(os.path.join(pasta, "treino_log.txt")))
    if res["mse_log"] is not None:      # o log tem 5 algarismos significativos
        res["mse_confere_com_log"] = bool(abs(res["mse_log"] - mse) <= 6e-5 * mse)
    return res


# ------------------------------------------------------------------ Variante B
def avaliar_variante_b(pasta):
    """Métricas do modelo final da Variante B gravado em pasta/checkpoints_lbfgs."""
    interp, v_choque, s_frente = referencia_variante_b()
    ck = torch.load(os.path.join(pasta, "checkpoints_lbfgs", "lbfgs_BEST.pt"), map_location=device,
                    weights_only=False)
    model = PINN().to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    def pinn(x, t):
        x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        tt = np.full_like(x, t) if np.isscalar(t) else np.asarray(t, dtype=np.float32).reshape(-1, 1)
        with torch.no_grad():
            out = model(torch.from_numpy(x).to(device), torch.from_numpy(tt).to(device))
        return out.cpu().numpy().astype(np.float64).ravel()

    def analitica(x, t):
        return np.asarray(interp(np.asarray(x) / t), dtype=np.float64)

    # erro no domínio
    x_err, t_err = np.linspace(0, 1, 200), np.linspace(0.01, 1.0, 200)
    Sp = np.concatenate([pinn(x_err, t) for t in t_err])
    Sa = np.concatenate([analitica(x_err, t) for t in t_err])
    r2, mse, l2 = (float(v) for v in metricas(Sp, Sa))
    mae = float(np.mean(np.abs(Sp - Sa)))

    t_bt = 1.0 / v_choque
    limiar = (0.0 + s_frente) / 2

    # posição da frente
    xf = np.linspace(0, 1, 10001)
    f_erro, f_cruz = [], []
    for t in TEMPOS_PERFIS:
        if t >= t_bt:
            continue
        sa_t, sp_t = analitica(xf, t), pinn(xf, t)
        xa = travessia(xf, sa_t, limiar, descendo=True)
        xp = travessia(xf, sp_t, limiar, descendo=True)
        f_erro.append(float(xp - xa))
        f_cruz.append(n_cruzamentos(sp_t, limiar))
    fm, fd = media_dp(np.abs(f_erro))

    # balanço de massa
    xm = np.linspace(0.0, 1.0, 20001)
    m_tempos, m_rel, m_sinal = [], [], []
    for k in range(1, 11):
        t = round(0.05 * k, 2)
        if t >= t_bt:
            continue
        va, vp = np.trapezoid(analitica(xm, t), xm), np.trapezoid(pinn(xm, t), xm)
        m_tempos.append(t)
        m_rel.append(float(abs(vp - va) / va))
        m_sinal.append(float((vp - va) / va))
    mm, md = media_dp(m_rel)

    # breakthrough
    tt = np.linspace(1e-6, 1, 100001)
    t_bt_p = travessia(tt, pinn(np.ones_like(tt), tt), limiar, descendo=False)

    res = {"caso": RODADA_B, "rotulo": ROTULOS[RODADA_B], "variante": "B", "eps": 0.0,
           "tipo": "choque", "sw_frente": s_frente, "v_choque": v_choque, "limiar": limiar,
           "mse": mse, "mae": mae, "r2": r2, "l2_rel": l2,
           "frente_tempos": TEMPOS_PERFIS, "frente_erro": f_erro, "frente_n_cruzamentos": f_cruz,
           "frente_n_validos": int(np.sum(np.isfinite(f_erro))), "frente_n_tempos": len(TEMPOS_PERFIS),
           "frente_abs_media": fm, "frente_abs_dp": fd, "frente_sinal_media": media_dp(f_erro)[0],
           "massa_tempos": m_tempos, "massa_erro_rel": m_rel, "massa_rel_media": mm, "massa_rel_dp": md,
           "massa_sinal_media": media_dp(m_sinal)[0], "massa_rel_ultimo_t": m_rel[-1],
           "t_bt_welge": t_bt, "t_bt_pinn": t_bt_p,
           "loss_adabelief": None, "loss_final": float(ck["best_loss"]),
           "lbfgs_iter": None, "lbfgs_aval": len(ck["history"]["total"]), "grad_max": None}
    log_json = os.path.join(pasta, "treino_log.json")
    if os.path.isfile(log_json):
        with open(log_json, encoding="utf-8") as fh:
            lg = json.load(fh)
        res["loss_adabelief"] = lg["adabelief"]["melhor_perda"]
        res["lbfgs_iter"] = lg["lbfgs"]["iteracoes"]
    return res


# ------------------------------------------------------------------ resumo
def estatistica(linhas, campo):
    """Média, desvio padrão amostral, mínimo e máximo de um campo entre as sementes."""
    v = np.asarray([r.get(campo) for r in linhas if r.get(campo) is not None and np.isfinite(r.get(campo))], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "media": float(v.mean()), "dp": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "min": float(v.min()), "max": float(v.max()),
            "razao_max_min": float(v.max() / v.min()) if v.min() > 0 else float("nan")}


def razoes_a_sobre_b(sem_a, sem_b, entre_a, entre_b):
    """Quantas vezes o erro da Variante A é maior que o da Variante B no caso não convexo."""
    campos = ["frente_abs_media", "massa_rel_media", "mse"]
    pa = {r["seed"]: r for r in sem_a}
    pb = {r["seed"]: r for r in sem_b}
    comuns = [s for s in pa if s in pb]
    razoes = {"por_semente": {str(s): {c: pa[s][c] / pb[s][c] for c in campos} for s in comuns},
              "razao_das_medias": {c: entre_a[c]["media"] / entre_b[c]["media"] for c in campos}}
    razoes["min"] = {c: min(razoes["por_semente"][str(s)][c] for s in comuns) for c in campos}
    razoes["max"] = {c: max(razoes["por_semente"][str(s)][c] for s in comuns) for c in campos}
    return razoes


def fmt(v, nd=2):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{nd}e}"


def fmt_pm(media, dp, nd=2):
    if media is None or not np.isfinite(media):
        return "–"
    if dp is None or not np.isfinite(dp):
        return f"{media:.{nd}e}"
    return f"{media:.{nd}e} ± {dp:.{nd}e}"


def tabela_md(rotulo, por_seed, entre, avisos):
    """Tabela em Markdown de uma rodada: uma linha por semente e o resumo entre sementes."""
    md = [f"## {rotulo}", ""] + [f"- {a}" for a in avisos] + ([""] if avisos else [])
    md += ["| Rodada | MSE | R² | \\|Erro da frente\\| (média ± dp nos tempos) | Erro médio da frente (com sinal) | "
           "Erro rel. de massa (média ± dp) | t_bt PINN | Perda final | L-BFGS it. / aval. |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in por_seed:
        frente = fmt_pm(r["frente_abs_media"], r["frente_abs_dp"])
        if r["frente_n_validos"] < r["frente_n_tempos"]:
            frente += f" [só {r['frente_n_validos']} de {r['frente_n_tempos']} tempos]"
        if max(r["frente_n_cruzamentos"] or [1]) > 1:
            frente += f" [cruzamentos: {r['frente_n_cruzamentos']}]"
        sinal = "–" if not np.isfinite(r["frente_sinal_media"]) else f"{r['frente_sinal_media']:+.1e}"
        t_bt = "–" if (r["t_bt_pinn"] is None or not np.isfinite(r["t_bt_pinn"])) else f"{r['t_bt_pinn']:.4f}"
        it = "–" if r.get("lbfgs_iter") is None else str(r["lbfgs_iter"])
        md.append(f"| Semente {r['seed']} | {fmt(r['mse'], 4)} | {r['r2']:.4f} | {frente} | {sinal} | "
                  f"{fmt_pm(r['massa_rel_media'], r['massa_rel_dp'])} | {t_bt} | {fmt(r.get('loss_final'), 3)} | "
                  f"{it} / {r.get('lbfgs_aval', '–')} |")
    if len(por_seed) > 1:
        def media(campo):
            s = entre[campo]
            return fmt_pm(s["media"], s["dp"]) if s else "–"

        def faixa(campo):
            s = entre[campo]
            return f"{fmt(s['min'])} – {fmt(s['max'])} (×{s['razao_max_min']:.1f})" if s else "–"

        r2, t_bt = entre["r2"], entre["t_bt_pinn"]
        md.append(f"| **Entre sementes (n = {len(por_seed)})** | **{media('mse')}** | "
                  f"**{r2['media']:.4f} ± {r2['dp']:.4f}** | **{media('frente_abs_media')}** | | "
                  f"**{media('massa_rel_media')}** | "
                  + ("**{:.4f} ± {:.4f}**".format(t_bt["media"], t_bt["dp"]) if t_bt else "–") + " | | |")
        md.append(f"| Mín. – máx. | {faixa('mse')} | {r2['min']:.4f} – {r2['max']:.4f} | "
                  f"{faixa('frente_abs_media')} | | {faixa('massa_rel_media')} | | | |")
    if por_seed and "iso025_abs_media" in por_seed[0]:
        md += ["", "Isolinha Sw = 0.25 (segunda isolinha do caso côncavo):", "",
               "| Rodada | \\|Erro\\| (média ± dp nos tempos) | Erro médio (com sinal) |", "|---|---|---|"]
        for r in por_seed:
            md.append(f"| Semente {r['seed']} | {fmt_pm(r['iso025_abs_media'], r['iso025_abs_dp'])} | "
                      f"{r['iso025_sinal_media']:+.1e} |")
        s = entre["iso025_abs_media"]
        if s and s["n"] > 1:
            md.append(f"| **Entre sementes** | **{fmt_pm(s['media'], s['dp'])}** "
                      f"(mín. {fmt(s['min'])}, máx. {fmt(s['max'])}) | |")
    return md + [""]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console do Windows
    ap = argparse.ArgumentParser(description="Métricas por semente das PINNs do Buckley-Leverett.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--resultados", default=PASTA_RESULTADOS, help="pasta com <rodada>/seed_<N>/")
    a = ap.parse_args()

    saida = {"seeds": a.seeds, "casos": {}}
    md = ["# PINN no Buckley–Leverett: dispersão entre sementes", "",
          f"Sementes: {', '.join(map(str, a.seeds))}. A semente muda a inicialização dos pesos e o sorteio dos "
          "pontos de colocação; todo o resto é igual. Dentro de cada semente, frente e massa são média ± desvio "
          "padrão sobre os tempos. A linha «entre sementes» é média ± desvio padrão amostral dos valores das "
          "sementes.", ""]
    linhas_csv = []

    for rodada in list(RODADAS_A) + [RODADA_B]:
        por_seed, avisos = [], []
        for s in a.seeds:
            pasta = pasta_rodada(a.resultados, rodada, s)
            if rodada == RODADA_B:
                if not os.path.isfile(os.path.join(pasta, "checkpoints_lbfgs", "lbfgs_BEST.pt")):
                    continue
                r = avaliar_variante_b(pasta)
            else:
                if not os.path.isfile(os.path.join(pasta, "modelos", "modelo_adabelief_lbfgs.pt")):
                    continue
                r = avaliar_variante_a(rodada, pasta)
                if r.get("mse_confere_com_log") is False:
                    avisos.append(f"**ATENÇÃO:** semente {s}: MSE recalculado ({r['mse']:.4e}) difere do log de "
                                  f"treino ({r['mse_log']:.4e}).")
            r["seed"] = s
            por_seed.append(r)
            linhas_csv.append({"caso": rodada, "seed": s, **{campo: r.get(campo) for campo in CAMPOS_CSV}})
        if not por_seed:
            continue
        entre = {campo: estatistica(por_seed, campo) for campo in CAMPOS_ENTRE_SEMENTES}
        saida["casos"][rodada] = {"rotulo": ROTULOS[rodada], "sementes": por_seed, "entre_sementes": entre,
                                  "avisos": avisos}
        md += tabela_md(ROTULOS[rodada], por_seed, entre, avisos)

    # razões A / B no caso não convexo
    cA, cB = saida["casos"].get("non_convex"), saida["casos"].get(RODADA_B)
    if cA and cB:
        razoes = razoes_a_sobre_b(cA["sementes"], cB["sementes"], cA["entre_sementes"], cB["entre_sementes"])
        saida["razoes_A_sobre_B_nao_convexo"] = razoes
        nomes = {"frente_abs_media": "Erro da frente", "massa_rel_media": "Erro de massa", "mse": "MSE"}
        md += ["## Variante A ÷ Variante B no caso não convexo (mesma semente nas duas)", "",
               "Quantas vezes o erro da Variante A é maior que o da Variante B.", "",
               "| Rodada | " + " | ".join(nomes.values()) + " |", "|---|---|---|---|"]
        for s, rz in razoes["por_semente"].items():
            md.append(f"| Semente {s} | " + " | ".join(f"×{rz[c]:.1f}" for c in nomes) + " |")
        md += ["| **Razão das médias entre sementes** | "
               + " | ".join(f"**×{razoes['razao_das_medias'][c]:.1f}**" for c in nomes) + " |",
               "| Mín. – máx. | "
               + " | ".join(f"×{razoes['min'][c]:.1f} – ×{razoes['max'][c]:.1f}" for c in nomes) + " |", ""]

    if not saida["casos"]:
        raise SystemExit(f"Nenhum modelo encontrado em {a.resultados}. Rode antes rodar_sementes.py.")

    os.makedirs(a.resultados, exist_ok=True)
    with open(os.path.join(a.resultados, "resumo_sementes.json"), "w", encoding="utf-8") as fh:
        json.dump(saida, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(a.resultados, "resumo_sementes.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas_csv[0].keys()))
        w.writeheader()
        w.writerows(linhas_csv)
    with open(os.path.join(a.resultados, "resumo_sementes.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
