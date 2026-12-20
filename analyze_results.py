"""analyze_results.py - ranks and sign tests from a saved benchmark.json.

Usage (from the project folder, next to benchmark_stats.py):
    python benchmark.py                      # creates results/benchmarks/benchmark.json
    python analyze_results.py                # prints the comparison
    python analyze_results.py other.json     # or analyse another file

Needs only the standard library + numpy (through benchmark_stats.py).
Also writes results/benchmarks/statistics.json next to the input file.
"""
import json
import sys
from pathlib import Path

from benchmark_stats import average_ranks, gaps, sign_test, summary


def analyse(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    algos = list(data["runs"])
    results = {}
    for index, seed in enumerate(data["scenario_seeds"]):
        results[seed] = {
            name: {
                "distance": data["runs"][name][index]["output"]["total_distance"],
                "feasible": data["runs"][name][index]["output"]["violations"] == 0,
            }
            for name in algos
        }
    gap = gaps(results, algos)
    ranks = average_ranks(gap, algos)
    leader = min(algos, key=lambda name: ranks[name])
    tests = {}
    for name in algos:
        if name != leader:
            wins_leader, wins_other, ties, p_value = sign_test(gap[leader], gap[name])
            tests[name] = {"wins_leader": wins_leader, "wins_other": wins_other,
                           "ties": ties, "p_value": p_value}
    return {"scenarios": len(results), "per_algorithm": summary(gap, algos),
            "best_average_rank": leader, "sign_tests": tests}


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/benchmarks/benchmark.json")
    report = analyse(path)
    print(f"{report['scenarios']} scenarios. Gap = % above the best distance any algorithm found on that scenario.\n")
    for row in report["per_algorithm"]:
        print(f"{row['algorithm']:20s} feasible {row['feasible_rate']:.0%}  "
              f"mean gap {row['mean_gap']:.2f}%  median {row['median_gap']:.2f}%  "
              f"average rank {row['avg_rank']:.2f}")
    leader = report["best_average_rank"]
    print(f"\nBest average rank: {leader}")
    for name, test in report["sign_tests"].items():
        print(f"  {leader} vs {name}: {test['wins_leader']}-{test['wins_other']} "
              f"(ties {test['ties']}), p = {test['p_value']:.3f}")
    print("\np < 0.05 would suggest a real difference; larger p means the scenarios cannot separate them.")
    out = path.parent / "statistics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
