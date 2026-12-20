import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # "Agg" ya3ny save el charts as PNG men gher ma tefta7 new window
import matplotlib.pyplot as plt
import numpy as np

from alg1_solvers import run_simulated_annealing, run_tabu_search
from alg2_solvers import run_genetic_algorithm, run_hill_climbing
from core import generate_initial_state
from environment import generate_scenario
from models import BenchmarkSummary, SolverConfig

# Kol algorithm yaa5od nafs 3adad el evaluations 3ashan el mokarna tb2a 3adla.
EQUAL_BUDGET = 5000

# El 4 algorithms:Algo-name -> Algo-function
ALGORITHMS = {
    "Simulated Annealing": run_simulated_annealing,
    "Tabu Search": run_tabu_search,
    "Hill Climbing": run_hill_climbing,
    "Genetic Algorithm": run_genetic_algorithm,
}

# 4 charts to draw, kol wa7ed: (value to plot, its std or None, el title, el y-axis label)
CHARTS = [
    ("mean_distance", "std_distance", "Solution Quality: Mean Feasible Distance", "Distance"),
    ("mean_convergence_evaluations", "std_convergence_evaluations",
     "Convergence Speed: Evaluations to Get Within 5% of Best", "Function evaluations"),
    ("mean_execution_time", "std_execution_time", "Execution Time", "Seconds"),
    ("feasibility_rate", None, "Reliability: Share of Feasible Runs", "Feasible runs (0 to 1)"),
]


def run_comparison(scenario, config, initial_state, run_seed=0, stop_event=None):
    """Bysha3'al el 4 algorithms 3ala nafs el scenario w nafs no2tet el bedaya w nafs el budget."""
    # Law el user ma7addesh max_evaluations, nesta5dem EQUAL_BUDGET.
    budget = config.max_evaluations or EQUAL_BUDGET
    # replace() makes a copy of el config, bas bel budget el gedeed (el original mesh bayet8ayar)
    config = replace(config, max_iterations=budget, max_evaluations=budget)
    # Dictionary: esm el algorithm -> el natiga beta3to.
    # initial_state.copy() 3ashan kol algorithm yebda2 men nos5a nedeefa.
    return {
        name: solver(scenario, config, initial_state.copy(),
                     run_seed=run_seed + i, stop_event=stop_event)
        for i, (name, solver) in enumerate(ALGORITHMS.items())
    }


# Helpers so8ayareen: el mean w el std using numpy, w None law el list fadya.
def _mean(values):
    return float(np.mean(values)) if values else None


def _std(values):
    return float(np.std(values)) if values else None


def summarize_algorithm(algorithm, run_records, quality_target=None):
    """Bye7seb el motawaset le algorithm wa7ed 3ala kol el runs.

    quality_target: target distance le kol run (list) aw rakam wa7ed lel kol.
    El run "converged" 3and awel no2ta tkon feasible w a2al men el target beta3ha.
    """
    outputs = [record["output"] for record in run_records]
    # Law el target rakam wa7ed, nekarraro le kol run.
    if not isinstance(quality_target, list):
        quality_target = [quality_target] * len(outputs)

    # Feasible = el 7elool elly ma feehash ay violations (mafeesh truck shayel aktar men el max capacity).
    feasible = [o for o in outputs if o["violations"] == 0]

    # Convergence speed: kam evaluation e7tag l7ad ma wesel lel target?
    speeds = []
    for output, target in zip(outputs, quality_target):
        if target is None or output["violations"] != 0:
            continue
        for point in output["convergence_history"]:
            if point.get("violations", 1) == 0 and point["best_distance"] <= target:
                speeds.append(point["function_evaluations"])
                break  # 5alas la2eena awel mara wesel feeha, nw2af

    distances = [o["total_distance"] for o in feasible]
    times = [o["execution_time"] for o in outputs]
    # BenchmarkSummary gaya men models.py (el shared contract )
    return BenchmarkSummary(
        algorithm=algorithm,
        num_runs=len(outputs),
        feasible_runs=len(feasible),
        mean_distance=_mean(distances),
        std_distance=_std(distances),
        mean_convergence_evaluations=_mean(speeds),
        std_convergence_evaluations=_std(speeds),
        mean_execution_time=_mean(times) or 0.0,
        std_execution_time=_std(times) or 0.0,
        feasibility_rate=len(feasible) / len(outputs) if outputs else 0.0,
        mean_capacity_utilization=(
            _mean([o["capacity_utilization"] for o in outputs]) or 0.0
        ),
    )


def run_repeated_experiment(scenario_seeds, num_villages, num_trucks, truck_capacity,
                            config_options=None):
    """Bysha3'al el moqarna 3ala scenario random wa7ed le kol seed."""
    # El settings el default, w law el user eda settings tanya bt-8atty 3aleehom.
    options = {"max_iterations": 500, "max_evaluations": 5000, **(config_options or {})}
    runs = {name: [] for name in ALGORITHMS}  # kol algorithm leeh list b nata2ego
    targets = []

    for seed in scenario_seeds:
        # Nafs el seed = nafs el scenario bezabt (3ashan el natayeg tet3ad).
        scenario = generate_scenario(num_villages, num_trucks, truck_capacity, seed=seed)
        config = SolverConfig(num_trucks, truck_capacity, **options)
        initial_state = generate_initial_state(scenario, config, seed=seed + 10000)
        results = run_comparison(scenario, config, initial_state, run_seed=seed + 20000)

        # Ne7faz result kol algorithm ma3 el seeds beta3to
        for i, (name, output) in enumerate(results.items()):
            runs[name].append({"scenario_seed": seed, "algorithm_seed": seed + 20000 + i,
                               "output": output})
        # El target lel scenario da: 5% fo2 a7san distance feasible ay algorithm la2aha.
        feasible = [o["total_distance"] for o in results.values() if o["violations"] == 0]
        targets.append(min(feasible) * 1.05 if feasible else None)

    # asdict bt7awel el BenchmarkSummary le dictionary 3adi 3ashan yet7efez JSON.
    summaries = {name: asdict(summarize_algorithm(name, records, targets))
                 for name, records in runs.items()}
    return {"scenario_seeds": scenario_seeds, "summaries": summaries, "runs": runs}


def save_benchmark_results(results, json_path, output_directory):
    """Bye7faz kol el natayeg JSON, w bar chart (PNG) le kol metric."""
    # 1) El JSON (mkdir bt3mel el folder law mesh mawgood).
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2) El charts
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    summaries = results["summaries"]
    names = list(summaries)

    for field, std_field, title, ylabel in CHARTS:
        # El arqam elly hatb2a 3amadat (law None ne7ot 0).
        values = [summaries[n][field] or 0.0 for n in names]
        # Error bars = el std, btwarrik el natayeg mtba3tara add eh.
        errors = [summaries[n][std_field] or 0.0 for n in names] if std_field else None
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.bar(names, values, yerr=errors, capsize=5)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=20)  # nemayel asamy el algorithms 3ashan ma tda5alsh f ba3d
        figure.tight_layout()
        figure.savefig(directory / f"{field}.png")
        plt.close(figure)  # ne2fel el figure 3ashan ne save memory (kol loop bt3mel figure gedeed)


if __name__ == "__main__":
    # El goz2 da byeshta8al bas lama tekteb:  python benchmark.py
    # Seeds sabta (1 le 30) = nafs el 30 scenarios kol mara, ya3ny el natayeg tet3ad (reproducible).
    results = run_repeated_experiment(
        scenario_seeds=list(range(1, 31)),
        num_villages=10,
        num_trucks=4,
        truck_capacity=100.0,
        # SA settings tuned on separate scenarios (seeds 101-120), not on the 30 reported ones.
        config_options={"initial_temp": 100.0, "cooling_rate": 0.999},
    )
    save_benchmark_results(results, "results/benchmarks/benchmark.json", "results/charts")
    for name, s in results["summaries"].items():
        print(f"{name}: mean distance {s['mean_distance']}, "
              f"feasible {s['feasible_runs']}/{s['num_runs']}, "
              f"time {s['mean_execution_time']:.3f} s")
    print("Saved results/benchmarks/benchmark.json and charts in results/charts/")
