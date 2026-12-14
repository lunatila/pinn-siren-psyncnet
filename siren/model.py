"""SIREN (Sitzmann et al., 2020) used as the PINN representation."""
import math

import torch
import torch.nn as nn


class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_f, 1 / in_f)
            else:
                b = math.sqrt(6 / in_f) / omega_0
                self.linear.weight.uniform_(-b, b)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class Siren(nn.Module):
    """`hidden_layers` sine layers after the first one, then a linear output layer."""

    def __init__(self, in_f, width, hidden_layers, out_f, omega_first, omega_hidden=None):
        super().__init__()
        omega_hidden = omega_first if omega_hidden is None else omega_hidden
        layers = [SineLayer(in_f, width, is_first=True, omega_0=omega_first)]
        layers += [SineLayer(width, width, omega_0=omega_hidden) for _ in range(hidden_layers)]
        final = nn.Linear(width, out_f)
        with torch.no_grad():
            b = math.sqrt(6 / width) / omega_hidden
            final.weight.uniform_(-b, b)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
