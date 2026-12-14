"""Reference solutions of Raissi et al. (2019), downloaded on first use."""
import os
import urllib.request

import numpy as np
import scipy.io

BASE = "https://raw.githubusercontent.com/maziarraissi/PINNs/master"
FILES = {
    "burgers": ("burgers_shock.mat", f"{BASE}/appendix/Data/burgers_shock.mat", "t", "usol"),
    "allen_cahn": ("AC.mat", f"{BASE}/main/Data/AC.mat", "tt", "uu"),
    "kdv": ("KdV.mat", f"{BASE}/main/Data/KdV.mat", "tt", "uu"),
    "nls": ("NLS.mat", f"{BASE}/main/Data/NLS.mat", "tt", "uu"),
}


def load(problem, data_dir="data/raissi"):
    """Return x, t and the solution on the (x, t) grid, shape (x.size, t.size)."""
    name, url, tkey, ukey = FILES[problem]
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    mat = scipy.io.loadmat(path)
    x = np.asarray(mat["x"]).squeeze().astype(np.float64)
    t = np.asarray(mat[tkey]).squeeze().astype(np.float64)
    u = np.asarray(mat[ukey])
    u = u.astype(np.complex128) if problem == "nls" else np.real(u).astype(np.float64)
    if u.shape == (t.size, x.size):
        u = u.T
    assert u.shape == (x.size, t.size), u.shape
    return x, t, u
