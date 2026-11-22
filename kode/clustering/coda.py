"""Helpers for compositional data (shares that sum to 1), shared by the Task 3 scripts."""
import numpy as np

# Shares are rounded to 4 decimals, so the smallest detectable share is 0.0001.
# delta = 0.65 x detection limit is the usual choice (Martin-Fernandez et al., 2003).
DELTA = 0.65 * 1e-4


def close(x):
    """Rescale each row to sum to exactly 1 (rounding left sums of 0.9996-1.0005)."""
    return x / x.sum(axis=1, keepdims=True)


def multiplicative_replacement(x, delta=DELTA):
    """Replace zeros by delta and shrink the non-zero parts so each row still sums to 1."""
    x = close(x)
    zeros = x == 0
    n_zero = zeros.sum(axis=1, keepdims=True)
    return np.where(zeros, delta, x * (1 - n_zero * delta))


def clr(x):
    """Centered log-ratio: log of each part minus the row mean of the logs. Needs x > 0."""
    logx = np.log(x)
    return logx - logx.mean(axis=1, keepdims=True)
