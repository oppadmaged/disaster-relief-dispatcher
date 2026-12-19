"""benchmark_stats.py - comparison statistics for the four-algorithm benchmark.

Standard library + numpy only (matches the project tech stack).

Input shape: results[scenario_id][algorithm] = {"distance": float, "feasible": bool}
For stochastic algorithms, collapse repeated runs into one entry per scenario
(e.g. the median-distance run) BEFORE calling these functions.
"""
import math
import numpy as np

EPS = 1e-9


def best_known(scenario):
    """Best feasible distance any algorithm found on one scenario (not a proven optimum)."""
    feas = [r["distance"] for r in scenario.values() if r["feasible"]]
    return min(feas) if feas else None


def gaps(results, algos):
    """gap[algo][i] = percent gap to best-known on scenario i; None if infeasible."""
    out = {a: [] for a in algos}
    for scenario in results.values():
        ref = best_known(scenario)
        for a in algos:
            r = scenario[a]
            if ref is None or not r["feasible"]:
                out[a].append(None)
            else:
                out[a].append(100.0 * (r["distance"] - ref) / ref)
    return out


def _same(x, y):
    return x == y or abs(x - y) < EPS


def average_ranks(gap, algos):
    """Mean rank per algorithm (1 = best). Ties share the mean rank; infeasible ranks last."""
    n = len(gap[algos[0]])
    totals = {a: 0.0 for a in algos}
    for i in range(n):
        vals = sorted(
            ((math.inf if gap[a][i] is None else gap[a][i]), a) for a in algos
        )
        j = 0
        while j < len(vals):
            k = j
            while k + 1 < len(vals) and _same(vals[k + 1][0], vals[j][0]):
                k += 1
            shared = (j + k) / 2 + 1
            for m in range(j, k + 1):
                totals[vals[m][1]] += shared
            j = k + 1
    return {a: totals[a] / n for a in algos}


def sign_test(gap_a, gap_b):
    """Exact two-sided sign test over paired scenarios.
    Returns (wins_a, wins_b, ties, p_value). Lower gap wins; infeasible loses."""
    wa = wb = ties = 0
    for x, y in zip(gap_a, gap_b):
        x = math.inf if x is None else x
        y = math.inf if y is None else y
        if _same(x, y):
            ties += 1
        elif x < y:
            wa += 1
        else:
            wb += 1
    n = wa + wb
    if n == 0:
        return wa, wb, ties, 1.0
    k = min(wa, wb)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return wa, wb, ties, p


def summary(gap, algos):
    """One row per algorithm: feasibility rate, gap statistics, average rank."""
    ranks = average_ranks(gap, algos)
    rows = []
    for a in algos:
        feas = [g for g in gap[a] if g is not None]
        rows.append({
            "algorithm": a,
            "feasible_rate": len(feas) / len(gap[a]),
            "mean_gap": float(np.mean(feas)) if feas else None,
            "median_gap": float(np.median(feas)) if feas else None,
            "std_gap": float(np.std(feas)) if feas else None,
            "avg_rank": ranks[a],
        })
    return rows


def evals_to_target(history, ref, tol=0.05):
    """history = [(evaluations, best_feasible_distance_so_far or None), ...] in order.
    Evaluations needed to get within tol of the best-known distance; None if never."""
    for evals, best in history:
        if best is not None and best <= ref * (1 + tol):
            return evals
    return None


def gap_at_fraction(history, ref, budget, frac=0.10):
    """Percent gap reached once frac * budget evaluations were used (early efficiency)."""
    cutoff = frac * budget
    best = None
    for evals, d in history:
        if evals <= cutoff and d is not None:
            best = d
    return None if best is None else 100.0 * (best - ref) / ref


def _selftest():
    ok = lambda d, f=True: {"distance": d, "feasible": f}
    res = {1: {"A": ok(100), "B": ok(100), "C": ok(105), "D": ok(90, False)}}
    g = gaps(res, ["A", "B", "C", "D"])
    assert g["D"] == [None] and abs(g["C"][0] - 5.0) < 1e-9
    r = average_ranks(g, ["A", "B", "C", "D"])
    assert r == {"A": 1.5, "B": 1.5, "C": 3.0, "D": 4.0}, r
    assert sign_test([0] * 10, [1] * 10) == (10, 0, 0, 2 / 1024)
    wa, wb, t, p = sign_test([0] * 7 + [1] * 3, [1] * 7 + [0] * 3)
    assert (wa, wb, t) == (7, 3, 0) and abs(p - 0.34375) < 1e-12
    hist = [(10, None), (100, 130.0), (500, 104.0), (1000, 101.0)]
    assert evals_to_target(hist, 100.0) == 500
    gap = gap_at_fraction(hist, 100.0, 1000, 0.10)
    assert gap is not None and abs(gap - 30.0) < 1e-9
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
