"""Digit-only number codes in which the digits are ORDERED (4 is closer to 5 than to 9) and interact. Counterpart of ../digit_interaction/interaction_codes.py,
where digits were unrelated. None contains the size of the number as such. In each place a digit is (digit - 4.5) times a random direction, as in the
place_ordinal code of numcode.synth; a missing digit is 0. A small vector codes the number of digits. Same scaling and same `share` as before."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "digit_interaction"))
import interaction_codes as ic
from numcode import synth

KINDS = {
    "pairs":       "ordered digits, plus the products of the digit values in two places along random directions (half of the digit signal)",
    "context":     "the direction along which a digit is ordered depends on every digit to its left (independent random directions)",
    "mixing":      "a random nonlinear layer (tanh) applied to the ordered digit values",
    "lead_random": "tens and units steps multiplied by a random strength that depends on the leading digit",
    "fall_0.25":   "tens and units steps multiplied by (leading digit)^-0.25",
    "fall_0.5":    "tens and units steps multiplied by (leading digit)^-0.5",
    "fall_1":      "tens and units steps multiplied by (leading digit)^-1",
}


def digit_signal(kind, nums, d, rng):
    h, t, u, lead, nd = ic.digits_of(nums)
    S = np.sqrt(99 / 12)                                            # standard deviation of the digits 0 to 9
    v = lambda x: np.where(x >= 0, (x - 4.5) / S, 0.0)[:, None]     # ordered digit value, 0 where there is no digit
    H, T, U = v(h), v(t), v(u)
    w = lambda *k: rng.standard_normal(k + (d,))
    L = 0.3 * w(4)[nd]
    if kind == "pairs":
        return L + H * w() + T * w() + U * w() + H * T * w() + H * U * w() + T * U * w()
    if kind == "context":
        return L + H * w() + T * w(11)[h + 1] + U * w(121)[(h + 1) * 11 + t + 1]
    if kind == "mixing":
        X = np.hstack([H, T, U, (nd == 1)[:, None], (nd == 2)[:, None], (nd == 3)[:, None]]).astype(float)
        return np.tanh(1.5 * X @ w(6) + w())
    if kind == "lead_random":
        g = np.exp(0.4 * rng.standard_normal(10))[lead]
    elif kind.startswith("fall_"):
        g = lead.astype(float) ** (-float(kind[5:]))
    else:
        raise ValueError(kind)
    g3 = np.where(nd >= 2, g, 1.0)[:, None]                         # as before: a digit that leads is not weakened
    gt = np.where(nd == 3, g, 1.0)[:, None]
    return L + H * w() + gt * T * w() + g3 * U * w()


def signal(kind, nums, d, seed, share):
    rng = np.random.default_rng(seed)
    Z = digit_signal(kind, nums, d, rng); Z = Z - Z.mean(0)
    if share > 0:
        I = rng.standard_normal(Z.shape); I = I - I.mean(0)
        a, b = synth._mean_pair(synth._pair_d2(I)), synth._mean_pair(synth._pair_d2(Z))
        Z = Z * np.sqrt(a * (1 - share) / share / b) + I; Z = Z - Z.mean(0)
    return Z * np.sqrt(d / np.mean((Z ** 2).sum(1)))
