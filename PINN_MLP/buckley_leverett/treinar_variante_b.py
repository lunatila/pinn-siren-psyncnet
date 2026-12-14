import argparse
import json
import os
import platform
import time

import numpy as np
import torch
from adabelief_pytorch import AdaBelief
from torch.optim.lr_scheduler import ReduceLROnPlateau

from bl_comum import PASTA_RESULTADOS, PINN, RODADA_B, Registro, device, pasta_rodada

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

krw_max = 1.0
krg_max = 0.7
nu_g = 2
nu_w = 2
Sgr = 0.0
Swr = 0.2
mu_g = 0.2
mu_w = 1.0

N_IC = 200
N_BC = 200
N_F = 20000
EPOCAS = 8000
SALVAR_A_CADA = 500


def ponto_do_choque():
    S_vals = np.linspace(Sgr, 1 - Swr, 500)

    Se = (S_vals - Sgr) / (1 - Sgr - Swr)
    krg = krg_max * Se**nu_g
    krw = krw_max * (1 - Se)**nu_w

    lamb_g = krg / mu_g
    lamb_w = krw / mu_w
    fg_vals = lamb_g / (lamb_g + lamb_w)

    m_vals = (fg_vals[1:] - fg_vals[0]) / (S_vals[1:] - S_vals[0])
    idx = np.argmax(m_vals)
    S_star = S_vals[idx + 1]
    sigma = fg_vals[idx + 1] / S_star
    return S_star, sigma


def fluxo_fracionario(Sg):
    Se = (Sg - Sgr) / (1 - Sgr - Swr)
    Se = torch.clamp(Se, 0.0, 1.0)

    krg = krg_max * Se**nu_g
    krw = krw_max * (1 - Se)**nu_w

    lambda_g = krg / mu_g
    lambda_w = krw / mu_w
    return lambda_g / (lambda_g + lambda_w + 1e-10)


def fluxo_fracionario_oleinik(Sg, S_star, sigma):
    fg = fluxo_fracionario(Sg)
    return torch.where(Sg < S_star, sigma * Sg, fg)


def lhs(N, lows, highs):
    d = len(lows)

    cut = torch.linspace(0.0, 1.0, N + 1, device=device)
    u = torch.rand(N, d, device=device)

    a = cut[:-1].unsqueeze(1)
    b = cut[1:].unsqueeze(1)
    rdpoints = a + (b - a) * u

    H = torch.empty_like(rdpoints)
    for j in range(d):
        perm = torch.randperm(N, device=device)
        H[:, j] = rdpoints[perm, j]

    lows = torch.tensor(lows, device=device).view(1, d)
    highs = torch.tensor(highs, device=device).view(1, d)
    return lows + (highs - lows) * H


def residuo_edp(x, t, model, S_star, sigma):
    x.requires_grad_(True)
    t.requires_grad_(True)

    Sg = model(x, t)
    dSg_dt = torch.autograd.grad(Sg, t, grad_outputs=torch.ones_like(Sg), create_graph=True)[0]

    fg = fluxo_fracionario_oleinik(Sg, S_star, sigma)
    dfg_dx = torch.autograd.grad(fg, x, grad_outputs=torch.ones_like(fg), create_graph=True)[0]

    dSg_dx = torch.autograd.grad(Sg, x, grad_outputs=torch.ones_like(Sg), retain_graph=True, create_graph=True)[0]
    torch.autograd.grad(dSg_dx, x, grad_outputs=torch.ones_like(dSg_dx), create_graph=True)

    return dSg_dt + dfg_dx


def perda(model, pontos, S_star, sigma):
    x_ic, t_ic, S_ic, x_bc, t_bc, S_bc, x_f, t_f = pontos

    loss_ic = torch.mean((model(x_ic, t_ic) - S_ic)**2)
    loss_bc = torch.mean((model(x_bc, t_bc) - S_bc)**2)
    loss_f = torch.mean(residuo_edp(x_f, t_f, model, S_star, sigma)**2)

    pred_f = model(x_f, t_f)
    loss_pos = torch.mean(torch.relu(-pred_f)**2) + torch.mean(torch.relu(pred_f - 1)**2)

    loss_total = loss_ic + loss_bc + loss_f + loss_pos
    return loss_total, loss_ic.item(), loss_bc.item(), loss_f.item()


def sincronizar():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description="Treina a PINN Variante B (Buckley-Leverett com fluxo de Oleinik).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default=None, help="pasta de saída (padrão: resultados/variante_B/seed_<N>)")
    a = ap.parse_args()

    pasta = a.saida or pasta_rodada(PASTA_RESULTADOS, RODADA_B, a.seed)
    pasta_adabelief = os.path.join(pasta, "checkpoints_adabelief")
    pasta_lbfgs = os.path.join(pasta, "checkpoints_lbfgs")
    os.makedirs(pasta_adabelief, exist_ok=True)
    os.makedirs(pasta_lbfgs, exist_ok=True)
    log = Registro(pasta)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    ambiente = {"device": str(device),
                "gpu_cpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
                "pytorch": torch.__version__, "cuda": torch.version.cuda,
                "operating_system": platform.platform()}
    log(f"Variante B | seed: {a.seed} | dispositivo: {device} ({ambiente['gpu_cpu']}) | torch {torch.__version__}")

    S_star_val, sigma_val = ponto_do_choque()
    S_star = torch.tensor(S_star_val, dtype=torch.float32).to(device)
    sigma = torch.tensor(sigma_val, dtype=torch.float32).to(device)
    log(f"Saturação do choque S* = {S_star_val:.4f} | inclinação σ = {sigma_val:.4f}")

    x_ic = lhs(N_IC, lows=[0.0], highs=[1.0])
    t_ic = torch.zeros_like(x_ic)
    S_ic = torch.zeros_like(x_ic)

    t_bc = lhs(N_BC, lows=[0.0], highs=[1.0])
    x_bc = torch.zeros_like(t_bc)
    S_bc = (1 - Swr) * torch.ones_like(t_bc)

    XT_f = lhs(N_F, lows=[0.0, 0.0], highs=[1.0, 1.0])
    x_f = XT_f[:, 0:1]
    t_f = XT_f[:, 1:2]
    pontos = (x_ic, t_ic, S_ic, x_bc, t_bc, S_bc, x_f, t_f)

    model = PINN().to(device)

    optimizer = AdaBelief(model.parameters(), lr=1e-3, eps=1e-16, betas=(0.9, 0.999),
                          weight_decay=1e-4, rectify=False, print_change_log=False)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000, min_lr=1e-6)

    hist_adabelief = {"total": [], "ic": [], "bc": [], "pde": []}
    best_loss_adabelief = float('inf')
    best_state_adabelief = None

    sincronizar()
    inicio = time.perf_counter()
    for epoch in range(EPOCAS):
        model.train()
        optimizer.zero_grad()
        loss, loss_ic, loss_bc, loss_f = perda(model, pontos, S_star, sigma)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.item())

        L = float(loss.item())
        hist_adabelief["total"].append(L)
        hist_adabelief["ic"].append(float(loss_ic))
        hist_adabelief["bc"].append(float(loss_bc))
        hist_adabelief["pde"].append(float(loss_f))

        if L < best_loss_adabelief:
            best_loss_adabelief = L
            best_state_adabelief = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % SALVAR_A_CADA == 0:
            torch.save({"optimizer": "AdaBelief", "epoch": epoch + 1, "best_loss_upto": best_loss_adabelief,
                        "model_state_dict": best_state_adabelief},
                       os.path.join(pasta_adabelief, f"adabelief_best_upto_ep{epoch + 1}.pt"))

        if epoch % 100 == 0:
            log(f"[AdaBelief {epoch}] Loss: {L:.4e} | IC: {loss_ic:.2e} | BC: {loss_bc:.2e} | PDE: {loss_f:.2e}")

    torch.save({"optimizer": "AdaBelief", "best_loss": best_loss_adabelief,
                "model_state_dict": best_state_adabelief, "history": hist_adabelief},
               os.path.join(pasta_adabelief, "adabelief_BEST.pt"))
    sincronizar()
    tempo_adabelief = time.perf_counter() - inicio
    log(f"Melhor loss AdaBelief: {best_loss_adabelief:.4e}")

    model.load_state_dict(best_state_adabelief)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.05, max_iter=20000,
                              tolerance_grad=1e-15, tolerance_change=1e-15,
                              history_size=100, line_search_fn="strong_wolfe")

    hist_lbfgs = {"total": [], "ic": [], "bc": [], "pde": []}
    info = {"best_loss": float("inf"), "best_state": None, "step": 0}

    def closure():
        model.train()
        lbfgs.zero_grad()
        loss, ic, bc, f = perda(model, pontos, S_star, sigma)
        loss.backward()

        L = float(loss.item())
        hist_lbfgs["total"].append(L)
        hist_lbfgs["ic"].append(float(ic))
        hist_lbfgs["bc"].append(float(bc))
        hist_lbfgs["pde"].append(float(f))

        if L < info["best_loss"]:
            info["best_loss"] = L
            info["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if info["step"] % 50 == 0:
            log(f"[LBFGS {info['step']}] Loss: {L:.4e} | IC: {ic:.2e} | BC: {bc:.2e} | PDE: {f:.2e}")
        info["step"] += 1
        return loss

    sincronizar()
    inicio = time.perf_counter()
    lbfgs.step(closure)
    sincronizar()
    tempo_lbfgs = time.perf_counter() - inicio

    model.load_state_dict(info["best_state"])
    torch.save({"optimizer": "LBFGS", "best_loss": info["best_loss"],
                "model_state_dict": info["best_state"], "history": hist_lbfgs},
               os.path.join(pasta_lbfgs, "lbfgs_BEST.pt"))

    n_iter = int(lbfgs.state[lbfgs._params[0]].get("n_iter", 0))
    log(f"Iterações: {n_iter} | avaliações: {info['step']}")
    log(f"Melhor loss final:     {info['best_loss']:.4e}")

    with open(os.path.join(pasta, "treino_log.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "seed": a.seed,
            "config": {"N_ic": N_IC, "N_bc": N_BC, "N_f": N_F, "Swr": Swr,
                       "S_star_treino": float(S_star_val), "sigma_treino": float(sigma_val)},
            "tempos_segundos": {"adabelief": tempo_adabelief, "lbfgs": tempo_lbfgs},
            "hardware": ambiente,
            "adabelief": {"epocas": EPOCAS, "melhor_perda": best_loss_adabelief,
                          "perda_epoca_0": hist_adabelief["total"][0]},
            "lbfgs": {"iteracoes": n_iter, "avaliacoes_closure": info["step"],
                      "melhor_avaliacao": int(np.argmin(hist_lbfgs["total"])) + 1,
                      "melhor_perda": info["best_loss"]},
            "perda_final": info["best_loss"],
        }, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
