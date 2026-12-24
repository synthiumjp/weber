"""Structure of the codes only: exact distances, no noise, rule not applied."""
import run_ordered as O, ordered_codes as oc, numpy as np
R = O.R; N = {n: i for i, n in enumerate(R.NUMS)}
for kind in oc.KINDS:
    q, near = [], []
    for s in range(12):
        Z = oc.signal(kind, R.NUMS, 768, s, 0.0); d2 = lambda a, b: float(((Z[N[a]] - Z[N[b]]) ** 2).sum())
        st = lambda h: np.mean([d2(100 * h + 10 * t + u, 100 * h + 10 * t + 10 + u) for t in range(9) for u in range(10)])
        q.append(st(1) / st(4)); near.append(np.mean([d2(100 * h + 40 + u, 100 * h + 90 + u) / d2(100 * h + 40 + u, 100 * h + 50 + u) for h in (1, 2, 3, 4) for u in range(10)]))
    print("%-12s tens step in the 100s / in the 400s: mean %.2f (%.2f to %.2f); 4 to 9 against 4 to 5: %.1f" % (kind, np.mean(q), min(q), max(q), np.mean(near)))
    assert min(near) > 2                                            # ordered: 4 is closer to 5 than to 9
    if kind.startswith("fall_"): assert abs(np.mean(q) / 4 ** (2 * float(kind[5:])) - 1) < 0.02
H, _ = O.dataset("fall_1@0.5", 0); print(H.shape, np.isfinite(H).all()); print("OK")
