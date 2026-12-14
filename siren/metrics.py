import numpy as np


def trapz(y, x, axis=0):
    return np.trapezoid(y, x, axis=axis) if hasattr(np, "trapezoid") else np.trapz(y, x, axis=axis)


def r2_metrics(u_pred, u_ref, tol=1e-12):
    """Global R^2 and the smallest R^2 over time; t = 0 and times where the reference is constant are skipped."""
    e2 = (u_pred - u_ref) ** 2
    ss_tot = np.sum((u_ref - u_ref.mean()) ** 2)
    ss_tot_t = np.sum((u_ref - u_ref.mean(axis=0, keepdims=True)) ** 2, axis=0)
    ok = ss_tot_t > tol * max(ss_tot_t.max(), tol)
    ok[0] = False
    r2_t = 1.0 - e2.sum(axis=0)[ok] / ss_tot_t[ok]
    r2 = 1.0 - e2.sum() / ss_tot
    return {"r2": float(r2), "one_minus_r2": float(1.0 - r2),
            "r2_min_t": float(r2_t.min()), "one_minus_r2_min_t": float(1.0 - r2_t.min())}


def global_metrics(u_pred, u_ref):
    e = u_pred - u_ref
    return {"mse": float(np.mean(e ** 2)), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))), "max_abs": float(np.max(np.abs(e))),
            "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(u_ref)), **r2_metrics(u_pred, u_ref)}
