import json
import sys
from pathlib import Path

from benchmark_stats import average_ranks, gaps, sign_test, summary


def analyse(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    algos = list(data["runs"])
    by_seed = {
        name: {r["scenario_seed"]: r["output"] for r in data["runs"][name]}
        for name in algos
    }
    results = {}
    for index, seed in enumerate(data["scenario_seeds"]):
        results[seed] = {}
        for name in algos:
            output = by_seed[name].get(seed, data["runs"][name][index]["output"])
            results[seed][name] = {
                "distance": output["total_distance"],
                "feasible": output["violations"] == 0,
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
        mean_g = f"{row['mean_gap']:.2f}%" if row["mean_gap"] is not None else "N/A"
        med_g = f"{row['median_gap']:.2f}%" if row["median_gap"] is not None else "N/A"
        print(f"{row['algorithm']:20s} feasible {row['feasible_rate']:.0%}  "
              f"mean gap {mean_g:7s}  median {med_g:7s}  "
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
