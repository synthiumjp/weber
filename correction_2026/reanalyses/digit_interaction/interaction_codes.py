"""Synthetic number codes built from digits only, in which the digits interact. None contains the size of the number as such.

Every kind returns a signal Z (numbers x dimensions). `share` is the share of the mean squared distance that comes from a vector unique to each
number (0 = digits only, 0.5 = half and half), with the same convention as numcode.synth.make_code. Z is scaled as in make_code (mean squared
norm = d), so signal and noise have the same relation as in the earlier checks of the rule."""
import numpy as np
from numcode import synth

KINDS = {
    "pairs":       "digits, plus an independent random vector for every pair of digits in two places (half of the digit signal)",
    "context":     "the vector of a digit depends on every digit to its left (independent random vectors)",
    "mixing":      "a random nonlinear layer (tanh) applied to the digits",
    "lead_random": "tens and units vectors multiplied by a random strength that depends on the leading digit",
    "fall_0.25":   "tens and units vectors multiplied by (leading digit)^-0.25",
    "fall_0.5":    "tens and units vectors multiplied by (leading digit)^-0.5",
    "fall_1":      "tens and units vectors multiplied by (leading digit)^-1",
}


def digits_of(nums):
    """hundreds, tens, units; -1 where the number has no digit in that place. Also the leading digit and the number of digits."""
    n = np.asarray(nums).astype(int)
    u = n % 10
    t = np.where(n >= 10, (n // 10) % 10, -1)
    h = np.where(n >= 100, (n // 100) % 10, -1)
    nd = np.where(n >= 100, 3, np.where(n >= 10, 2, 1))
    lead = np.where(nd == 3, h, np.where(nd == 2, t, u))
    return h, t, u, lead, nd


def digit_signal(kind, nums, d, rng):
    h, t, u, lead, nd = digits_of(nums)
    tab = lambda k: rng.standard_normal((k, d))
    L = tab(4)[nd]                                              # length of the number
    H, T, U = tab(11)[h + 1], tab(11)[t + 1], tab(11)[u + 1]    # one random vector per digit and place
    if kind == "pairs":
        P = tab(121)[(h + 1) * 11 + t + 1] + tab(121)[(h + 1) * 11 + u + 1] + tab(121)[(t + 1) * 11 + u + 1]
        return L + H + T + U + P
    if kind == "context":
        return L + H + tab(121)[(h + 1) * 11 + t + 1] + tab(1331)[((h + 1) * 11 + t + 1) * 11 + u + 1]
    if kind == "mixing":
        X = np.zeros((len(u), 37))
        r = np.arange(len(u))
        X[r, h + 1] = 1; X[r, 11 + t + 1] = 1; X[r, 22 + u + 1] = 1; X[r, 33 + nd] = 1
        return np.tanh(1.5 * X @ rng.standard_normal((37, d)) + rng.standard_normal(d))
    if kind == "lead_random":
        g = np.exp(0.4 * rng.standard_normal(10))[lead]
    elif kind.startswith("fall_"):
        g = lead.astype(float) ** (-float(kind[5:]))
    else:
        raise ValueError(kind)
    g3 = np.where(nd >= 2, g, 1.0)[:, None]                     # units weakened in 2- and 3-digit numbers
    gt = np.where(nd == 3, g, 1.0)[:, None]                     # tens weakened in 3-digit numbers only (in 2-digit numbers it leads)
    return L + H + gt * T + g3 * U


def signal(kind, nums, d, seed, share):
    rng = np.random.default_rng(seed)
    Z = digit_signal(kind, nums, d, rng)
    Z = Z - Z.mean(0)
    if share > 0:
        I = rng.standard_normal(Z.shape); I = I - I.mean(0)
        a, b = synth._mean_pair(synth._pair_d2(I)), synth._mean_pair(synth._pair_d2(Z))
        Z = Z * np.sqrt(a * (1 - share) / share / b) + I
        Z = Z - Z.mean(0)
    return Z * np.sqrt(d / np.mean((Z ** 2).sum(1)))
