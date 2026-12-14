import torch


def cumulative_volume_torch(S, x_grid):
    if not torch.is_tensor(S):
        S = torch.as_tensor(S)
    if not torch.is_tensor(x_grid):
        x_grid = torch.as_tensor(x_grid)
    x_grid = x_grid.to(dtype=S.dtype, device=S.device)
    return torch.trapezoid(S, x_grid, dim=-1)
