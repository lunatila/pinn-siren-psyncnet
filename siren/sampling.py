import torch


def lhs(n, lows, highs):
    """Latin hypercube sample of n points in the box [lows, highs], drawn with the torch generator."""
    d = len(lows)
    lows = torch.tensor(lows, dtype=torch.float32)
    highs = torch.tensor(highs, dtype=torch.float32)
    base = (torch.arange(n, dtype=torch.float32).unsqueeze(1) + torch.rand(n, d)) / n
    out = torch.empty_like(base)
    for j in range(d):
        out[:, j] = base[torch.randperm(n), j]
    return lows + (highs - lows) * out


def grad(y, X):
    return torch.autograd.grad(y, X, torch.ones_like(y), create_graph=True)[0]
