import os

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import interp1d

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PASTA_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPS_CANTO = 1e-4
TEMPOS_PERFIS = [0.12, 0.23, 0.35, 0.47]

CASOS = {
    "convex":     {"kro": 1.0, "krw": 0.7, "no": 1, "nw": 1, "mu_o": 0.5, "mu_w": 1.0, "swr": 0.0, "sor": 0.0,
                   "peso_ic": 10, "epocas": 6000, "n_welge": 2001, "edge_order": 2},
    "non_convex": {"kro": 1.0, "krw": 0.7, "no": 2, "nw": 2, "mu_o": 1.0, "mu_w": 0.2, "swr": 0.0, "sor": 0.2,
                   "peso_ic": 1, "epocas": 10000, "n_welge": 2000, "edge_order": 1},
    "concave":    {"kro": 1.0, "krw": 0.7, "no": 3, "nw": 1, "mu_o": 1.0, "mu_w": 0.2, "swr": 0.0, "sor": 0.0,
                   "peso_ic": 1, "epocas": 10000, "n_welge": 2001, "edge_order": 2},
}

RODADAS_A = {
    "convex":             ("convex", 0.005),
    "non_convex":         ("non_convex", 0.0025),
    "concave":            ("concave", 0.001),
    "non_convex_eps1e-2": ("non_convex", 0.01),
    "non_convex_eps1e-3": ("non_convex", 0.001),
}
RODADA_B = "variante_B"


def pasta_rodada(resultados, rodada, seed):
    return os.path.join(resultados, rodada, f"seed_{seed}")


class Registro:

    def __init__(self, pasta):
        self.arquivo = open(os.path.join(pasta, "treino_log.txt"), "w", encoding="utf-8")

    def __call__(self, mensagem=""):
        print(mensagem, flush=True)
        self.arquivo.write(mensagem + "\n")
        self.arquivo.flush()


class PINN(nn.Module):

    def __init__(self, n_camadas=7, n_neuronios=20):
        super().__init__()
        camadas = [nn.Linear(2, n_neuronios), nn.Tanh()]
        for _ in range(n_camadas - 1):
            camadas += [nn.Linear(n_neuronios, n_neuronios), nn.Tanh()]
        camadas.append(nn.Linear(n_neuronios, 1))
        self.hidden = nn.Sequential(*camadas)

    def forward(self, x, t):
        return self.hidden(torch.cat([x, t], dim=1))


def fluxo_fracionario(c, sw):
    krw = c["krw"] * ((sw - c["swr"]) / (1 - c["sor"] - c["swr"])) ** c["nw"]
    kro = c["kro"] * ((1 - sw - c["sor"]) / (1 - c["sor"] - c["swr"])) ** c["no"]
    lambda_w, lambda_o = krw / c["mu_w"], kro / c["mu_o"]
    return lambda_w / (lambda_w + lambda_o)


def welge(c):
    sw_ini = c["swr"]
    sw_a = np.linspace(c["swr"], 1 - c["sor"], c["n_welge"])
    fw_a = fluxo_fracionario(c, sw_a)
    dfw_a = np.gradient(fw_a, sw_a, edge_order=c["edge_order"])

    m = (fw_a[1:] - fw_a[0]) / (sw_a[1:] - sw_a[0])
    i = int(np.argmax(m)) + 1
    v_choque = float(m[i - 1])

    v_ramo = np.minimum(dfw_a[i:], v_choque)[::-1]
    s_ramo = sw_a[i:][::-1]

    def sw_xt(x, t):
        x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
        xi = np.full(x.shape, np.inf)
        np.divide(x, t, out=xi, where=t > 0)
        xi[(t <= 0) & (x <= 0)] = 0.0
        return np.where(xi > v_choque, sw_ini, np.interp(xi, v_ramo, s_ramo))

    return {"v_choque": v_choque, "sw_frente": float(sw_a[i]), "sw_xt": sw_xt,
            "dfw": lambda s: float(np.interp(s, sw_a, dfw_a))}


def referencia_variante_b():
    krw_max, krg_max, nu_g, nu_w, Sgr, Swr, mu_g, mu_w = 1.0, 0.7, 2, 2, 0.0, 0.2, 0.2, 1.0
    num_data = 1000
    Sg = np.linspace(0, 1 - Swr, num_data)
    Sw = 1 - Sg
    krw = krw_max * ((Sw - Swr) / (1 - Swr - Sgr)) ** nu_w
    krg = krg_max * ((1 - Sw - Sgr) / (1 - Swr - Sgr)) ** nu_g
    lambda_w, lambda_g = krw / mu_w, krg / mu_g
    fg = lambda_g / (lambda_g + lambda_w)
    incl = (fg - fg[0]) / (Sg - Sg[0] + 1e-8)
    i_max = int(np.argmax(incl))
    v_choque, S_frente = float(incl[i_max]), float(Sg[i_max])
    dfg = np.gradient(fg, Sg)
    velocidade = np.array([v_choque if i < i_max else dfg[i] for i in range(num_data)])
    interp = interp1d(velocidade, Sg, bounds_error=False, fill_value=(1 - Swr, 0.0))
    return interp, v_choque, S_frente


def carregar_modelo(arquivo):
    dados = torch.load(arquivo, map_location=device, weights_only=False)
    pesos = dados["model_state_dict"] if "model_state_dict" in dados else dados
    modelo = PINN().double().to(device)
    modelo.load_state_dict({k: v.double() for k, v in pesos.items()})
    modelo.eval()
    return modelo


def prever(modelo, x, t):
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    x_t = torch.tensor(x.ravel(), dtype=torch.float64, device=device).reshape(-1, 1)
    t_t = torch.tensor(t.ravel(), dtype=torch.float64, device=device).reshape(-1, 1)
    with torch.no_grad():
        return modelo(x_t, t_t).cpu().numpy().ravel()


def travessia(z, s, limiar, descendo):
    lado = s < limiar if descendo else s > limiar
    idx = np.where(lado[1:] & ~lado[:-1])[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    return float(z[i] + (limiar - s[i]) * (z[i + 1] - z[i]) / (s[i + 1] - s[i]))


def metricas(sw_pred, sw_ref):
    mse = np.mean((sw_pred - sw_ref) ** 2)
    r2 = 1 - np.sum((sw_pred - sw_ref) ** 2) / np.sum((sw_ref - np.mean(sw_ref)) ** 2)
    l2 = np.linalg.norm(sw_pred - sw_ref) / np.linalg.norm(sw_ref)
    return r2, mse, l2
