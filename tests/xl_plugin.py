"""pycel plugin: NORMINV is not built into pycel, so the tests supply it."""
from scipy.stats import norm


def norminv(p, mean, sd):
    return float(norm.ppf(p, loc=mean, scale=sd))


def product(*args):
    """PRODUCT over scalars and ranges (pycel passes ranges as nested tuples)."""
    out = 1.0

    def walk(x):
        nonlocal out
        if isinstance(x, (tuple, list)):
            for y in x:
                walk(y)
        elif isinstance(x, (int, float)):
            out *= x
    for a in args:
        walk(a)
    return out
