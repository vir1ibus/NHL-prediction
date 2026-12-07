import numpy as np


def thinning(table, pi):
    """Прореживаем броски игрока с вероятностью pi для его позиции."""
    n = np.arange(len(table), dtype=float)
    p = np.zeros_like(table)
    pi = np.asarray(pi)
    one, zero = pi == 1, pi == 0
    p[0, zero] = table[:, zero].sum(axis=0)
    p[:, one] = table[:, one]
    active = ~(one | zero)
    x = pi[active, None]
    odds = x / (1 - x)
    terms = np.exp(np.log1p(-x) * n)
    t = table[:, active].transpose(1, 0, 2)
    for y in range(len(p)):
        p[y, active] = np.einsum("jn,jnm->jm", terms, t)
        terms *= np.maximum(n - y, 0) * odds / (y + 1)
    return p
