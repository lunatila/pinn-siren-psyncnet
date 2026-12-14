from . import allen_cahn, buckley_leverett, burgers, kdv, nls

PROBLEMS = {
    "burgers": burgers,
    "allen_cahn": allen_cahn,
    "kdv": kdv,
    "nls": nls,
    "bl": buckley_leverett,
}
