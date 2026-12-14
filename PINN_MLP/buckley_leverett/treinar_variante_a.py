# -*- coding: utf-8 -*-
"""PINN Variante A para o problema de Buckley-Leverett: EDP com termo difusivo,

    dSw/dt + d fw(Sw)/dx - ε d²Sw/dx² = 0,    Sw(x, 0) = swr,    Sw(0, t) = 1 - sor.

Treino em duas etapas: AdaBelief (float32) e, a partir do melhor estado, L-BFGS (float64).
A semente controla a inicialização dos pesos e o sorteio dos pontos de colocação (hipercubo latino).

Uso:
    python treinar_variante_a.py --rodada non_convex --seed 42

Rodadas (definidas em bl_comum.py): convex, non_convex, concave, non_convex_eps1e-2, non_convex_eps1e-3.

Saída em resultados/<rodada>/seed_<N>/ (ou na pasta dada em --saida):
    treino_log.txt                      perdas, contagem do L-BFGS e métricas contra a solução analítica
    modelos/adabelief_iter_XXXXX.pt     pesos a cada 500 épocas do AdaBelief
    modelos/lbfgs_iter_XXXXX.pt         pesos a cada 500 avaliações do L-BFGS
    modelos/modelo_adabelief.pt         melhor estado do AdaBelief
    modelos/modelo_adabelief_lbfgs.pt   modelo final (float64)
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # exigido pelo modo determinístico do PyTorch na GPU

import argparse
import platform
import random

import numpy as np
import torch
from adabelief_pytorch import AdaBelief
from scipy.stats import qmc

from bl_comum import (CASOS, EPS_CANTO, PASTA_RESULTADOS, PINN, RODADAS_A, TEMPOS_PERFIS, Registro, device,
                      fluxo_fracionario, metricas, pasta_rodada, prever, welge)

N_IC = 300        # pontos da condição inicial
N_BC = 300        # pontos da condição de contorno
N_F = 25000       # pontos de colocação (hipercubo latino)


def fixar_semente(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def derivada(saida, entrada):
    return torch.autograd.grad(saida, entrada, grad_outputs=torch.ones_like(saida), create_graph=True)[0]


def residuo_edp(modelo, x, t, c, eps_difusao):
    """Resíduo da EDP: dSw/dt + d(fw)/dx - ε d²Sw/dx²."""
    Sw = modelo(x, t)
    fw = fluxo_fracionario(c, Sw.clamp(c["swr"], 1 - c["sor"]))   # Sw no intervalo físico para o fluxo

    dSw_dt = derivada(Sw, t)
    dfw_dx = derivada(fw, x)
    dSw_dx = derivada(Sw, x)
    dSw_dxx = derivada(dSw_dx, x)
    return dSw_dt + dfw_dx - eps_difusao * dSw_dxx


def perda(modelo, pontos, c, eps_difusao):
    """Perda total (condição inicial + condição de contorno + EDP) e as três parcelas, sem peso."""
    loss_ic = torch.mean((modelo(pontos["x_ic"], pontos["t_ic"]) - pontos["S_ic"]) ** 2)
    loss_bc = torch.mean((modelo(pontos["x_bc"], pontos["t_bc"]) - pontos["S_bc"]) ** 2)
    loss_f = torch.mean(residuo_edp(modelo, pontos["x_f"], pontos["t_f"], c, eps_difusao) ** 2)
    loss_total = c["peso_ic"] * loss_ic + loss_bc + loss_f
    return loss_total, loss_ic.item(), loss_bc.item(), loss_f.item()


def pontos_de_treino(c, seed):
    """Pontos da condição inicial, do contorno e de colocação (float32)."""
    # condição inicial Sw(x, 0) = swr, evitando x = 0
    x_ic = torch.linspace(EPS_CANTO, 1, N_IC, device=device).reshape(-1, 1)
    t_ic = torch.zeros_like(x_ic)
    S_ic = torch.full_like(x_ic, c["swr"])

    # condição de contorno (injeção) Sw(0, t) = 1 - sor, evitando t = 0
    t_bc = torch.linspace(EPS_CANTO, 1, N_BC, device=device).reshape(-1, 1)
    x_bc = torch.zeros_like(t_bc)
    S_bc = torch.full_like(t_bc, 1 - c["sor"])

    # pontos de colocação: hipercubo latino em (x, t) ∈ [EPS_CANTO, 1]²
    amostra = qmc.LatinHypercube(d=2, rng=seed).random(n=N_F)
    amostra = qmc.scale(amostra, [EPS_CANTO, EPS_CANTO], [1, 1])
    x_f = torch.tensor(amostra[:, 0:1], dtype=torch.float32, device=device).requires_grad_(True)
    t_f = torch.tensor(amostra[:, 1:2], dtype=torch.float32, device=device).requires_grad_(True)

    return {"x_ic": x_ic, "t_ic": t_ic, "S_ic": S_ic, "x_bc": x_bc, "t_bc": t_bc, "S_bc": S_bc,
            "x_f": x_f, "t_f": t_f}


def para_float64(pontos):
    novos = {k: v.double() for k, v in pontos.items() if k not in ("x_f", "t_f")}
    novos["x_f"] = pontos["x_f"].detach().double().requires_grad_(True)
    novos["t_f"] = pontos["t_f"].detach().double().requires_grad_(True)
    return novos


def main():
    ap = argparse.ArgumentParser(description="Treina a PINN Variante A (Buckley-Leverett com termo difusivo).")
    ap.add_argument("--rodada", default="non_convex", choices=list(RODADAS_A))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default=None, help="pasta de saída (padrão: resultados/<rodada>/seed_<N>)")
    a = ap.parse_args()

    caso, eps_difusao = RODADAS_A[a.rodada]
    c = CASOS[caso]
    pasta = a.saida or pasta_rodada(PASTA_RESULTADOS, a.rodada, a.seed)
    pasta_modelos = os.path.join(pasta, "modelos")
    os.makedirs(pasta_modelos, exist_ok=True)
    log = Registro(pasta)

    fixar_semente(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    log(f"Rodada: {a.rodada} | caso: {caso} | eps: {eps_difusao} | seed: {a.seed}")
    log(f"Dispositivo: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    log(f"python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__}")

    pontos = pontos_de_treino(c, a.seed)

    # Nas rodadas do artigo a rede foi instanciada duas vezes depois de fixar a semente, e a segunda
    # instância foi a treinada. A primeira é descartada aqui, mas consome os mesmos números aleatórios;
    # sem ela os pesos iniciais (e os resultados de cada semente) seriam outros.
    fixar_semente(a.seed)
    PINN()
    modelo = PINN().to(device)

    # Perda antes do treino. Esta avaliação também faz parte da reprodução das rodadas do artigo, em que ela
    # era feita: retirá-la altera o arredondamento em ponto flutuante do treino na GPU (a perda se afasta da
    # original na sétima casa decimal a partir da época 7). Sem ela o treino continua correto, mas os pesos
    # finais deixam de coincidir bit a bit com os do artigo.
    loss, l_ic, l_bc, l_f = perda(modelo, pontos, c, eps_difusao)
    log(f"Perda inicial: {loss.item():.4e} | IC: {l_ic:.2e} | BC: {l_bc:.2e} | EDP: {l_f:.2e}")

    # ---------------------------------------------------------------- AdaBelief (float32)
    otimizador = AdaBelief(modelo.parameters(), lr=6e-4, eps=1e-16, betas=(0.9, 0.999),
                           weight_decay=0.0, rectify=False, print_change_log=False)
    melhor = {"perda": float("inf"), "estado": None}
    ultima = {}

    def closure():
        """Calcula a perda e os gradientes; o otimizador chama esta função dentro do step()."""
        otimizador.zero_grad()
        loss, l_ic, l_bc, l_f = perda(modelo, pontos, c, eps_difusao)
        loss.backward()
        ultima.update(total=loss.item(), ic=l_ic, bc=l_bc, edp=l_f)
        if ultima["total"] < melhor["perda"]:
            melhor["perda"] = ultima["total"]
            melhor["estado"] = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        return loss

    for epoca in range(c["epocas"]):
        otimizador.step(closure)
        if epoca % 500 == 0:
            log(f"[AdaBelief {epoca}] Loss: {ultima['total']:.4e} | IC: {ultima['ic']:.2e} | "
                f"BC: {ultima['bc']:.2e} | EDP: {ultima['edp']:.2e}")
            torch.save(modelo.state_dict(), os.path.join(pasta_modelos, f"adabelief_iter_{epoca:05d}.pt"))

    modelo.load_state_dict(melhor["estado"])
    torch.save(melhor["estado"], os.path.join(pasta_modelos, "modelo_adabelief.pt"))
    log(f"Melhor loss AdaBelief: {melhor['perda']:.4e}")

    # ---------------------------------------------------------------- L-BFGS (float64)
    modelo = modelo.double()
    pontos = para_float64(pontos)
    lbfgs = torch.optim.LBFGS(modelo.parameters(), lr=1.0, max_iter=5000,
                              tolerance_grad=1e-9, tolerance_change=1e-12,
                              history_size=100, line_search_fn="strong_wolfe")
    melhor_lbfgs = {"perda": float("inf"), "estado": None, "avaliacoes": 0}

    def closure_lbfgs():
        lbfgs.zero_grad()
        loss, l_ic, l_bc, l_f = perda(modelo, pontos, c, eps_difusao)
        loss.backward()
        L = loss.item()
        if L < melhor_lbfgs["perda"]:
            melhor_lbfgs["perda"] = L
            melhor_lbfgs["estado"] = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        n = melhor_lbfgs["avaliacoes"]
        if n % 500 == 0:
            log(f"[LBFGS {n}] Loss: {L:.4e} | IC: {l_ic:.2e} | BC: {l_bc:.2e} | EDP: {l_f:.2e}")
            torch.save(modelo.state_dict(), os.path.join(pasta_modelos, f"lbfgs_iter_{n:05d}.pt"))
        melhor_lbfgs["avaliacoes"] += 1
        return loss

    lbfgs.step(closure_lbfgs)      # uma única chamada: o L-BFGS itera até max_iter ou até as tolerâncias

    n_iter = lbfgs.state[lbfgs._params[0]]["n_iter"]
    g_max = max(p.grad.abs().max().item() for p in modelo.parameters())
    log(f"Iterações: {n_iter} | avaliações: {melhor_lbfgs['avaliacoes']} | maior gradiente: {g_max:.2e}")

    modelo.load_state_dict(melhor_lbfgs["estado"])
    modelo.eval()
    torch.save(melhor_lbfgs["estado"], os.path.join(pasta_modelos, "modelo_adabelief_lbfgs.pt"))
    log(f"Melhor loss final:     {melhor_lbfgs['perda']:.4e}")

    # ---------------------------------------------------------------- erro contra a solução analítica
    W = welge(c)
    log(f"Velocidade do choque: {W['v_choque']:.4f} | Sw na frente: {W['sw_frente']:.4f}")
    log(f"{'Conjunto':<12} {'R2':>10} {'MSE':>12} {'L2 rel.':>12}")
    x_perfil = np.linspace(0, 1, 500)
    for t in TEMPOS_PERFIS:
        r2, mse, l2 = metricas(prever(modelo, x_perfil, t), W["sw_xt"](x_perfil, t))
        log(f"{f't = {t}':<12} {r2:>10.4f} {mse:>12.4e} {l2:>12.4e}")

    # domínio inteiro (t > 0, pois a solução analítica não é definida em t = 0)
    X, T = np.meshgrid(np.linspace(0, 1, 200), np.linspace(EPS_CANTO, 1, 200))
    r2, mse, l2 = metricas(prever(modelo, X, T), W["sw_xt"](X.ravel(), T.ravel()))
    log(f"{'Domínio':<12} {r2:>10.4f} {mse:>12.4e} {l2:>12.4e}")


if __name__ == "__main__":
    main()
