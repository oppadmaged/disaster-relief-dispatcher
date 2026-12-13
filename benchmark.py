from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alg1_solvers import run_simulated_annealing, run_tabu_search
from alg2_solvers import run_genetic_algorithm, run_hill_climbing
from core import generate_initial_state
from environment import generate_scenario
from models import BenchmarkSummary, Scenario, SolverConfig, SolverOutput


def run_comparison(
    scenario: Scenario,
    config: SolverConfig,
    initial_state,
    run_seed: int = 0,
    stop_event=None,
) -> dict[str, SolverOutput]:
    comparison_config = SolverConfig(
        num_trucks=config.num_trucks,
        truck_capacity=config.truck_capacity,
        max_iterations=config.max_iterations,
        max_evaluations=config.max_evaluations,
        initial_temp=config.initial_temp,
        cooling_rate=config.cooling_rate,
        tabu_tenure=config.tabu_tenure,
        population_size=config.population_size,
        mutation_rate=config.mutation_rate,
        overload_penalty=config.overload_penalty,
    )
    runners = [
        ("Simulated Annealing", run_simulated_annealing),
        ("Tabu Search", run_tabu_search),
        ("Hill Climbing", run_hill_climbing),
        ("Genetic Algorithm", run_genetic_algorithm),
    ]
    results: dict[str, SolverOutput] = {}
    for offset, (name, runner) in enumerate(runners):
        results[name] = runner(
            scenario,
            comparison_config,
            initial_state.copy(),
            run_seed=run_seed + offset,
            stop_event=stop_event,
        )
    return results


def summarize_algorithm(
    algorithm: str,
    run_records: list[dict],
    quality_target: float | None = None,
) -> BenchmarkSummary:
    feasible = [
        record
        for record in run_records
        if record["output"]["violations"] == 0
    ]
    distances = [
        record["output"]["total_distance"]
        for record in feasible
    ]
    execution_times = [
        record["output"]["execution_time"]
        for record in run_records
    ]
    convergence_evaluations: list[float] = []
    if feasible and quality_target is not None:
        for record in feasible:
            history = record["output"]["convergence_history"]
            for point in history:
                if (
                    point.get("violations", 1) == 0
                    and point["best_distance"] <= quality_target
                ):
                    convergence_evaluations.append(
                        float(point["function_evaluations"])
                    )
                    break
    utilizations = [
        record["output"]["capacity_utilization"]
        for record in run_records
    ]

    num_runs = len(run_records)
    feasible_runs = len(feasible)
    return BenchmarkSummary(
        algorithm=algorithm,
        num_runs=num_runs,
        feasible_runs=feasible_runs,
        mean_distance=float(np.mean(distances)) if distances else None,
        std_distance=float(np.std(distances)) if distances else None,
        mean_convergence_evaluations=(
            float(np.mean(convergence_evaluations))
            if convergence_evaluations
            else None
        ),
        std_convergence_evaluations=(
            float(np.std(convergence_evaluations))
            if convergence_evaluations
            else None
        ),
        mean_execution_time=float(np.mean(execution_times)),
        std_execution_time=float(np.std(execution_times)),
        feasibility_rate=feasible_runs / num_runs if num_runs else 0.0,
        mean_capacity_utilization=float(np.mean(utilizations)),
    )


def run_repeated_experiment(
    scenario_seeds: list[int],
    num_villages: int,
    num_trucks: int,
    truck_capacity: float,
    config_options: dict | None = None,
) -> dict:
    records: dict[str, list[dict]] = {
        "Simulated Annealing": [],
        "Tabu Search": [],
        "Hill Climbing": [],
        "Genetic Algorithm": [],
    }
    options = config_options or {}

    for scenario_seed in scenario_seeds:
        scenario = generate_scenario(
            num_villages,
            num_trucks,
            truck_capacity,
            seed=scenario_seed,
        )
        config = SolverConfig(
            num_trucks=num_trucks,
            truck_capacity=truck_capacity,
            max_iterations=options.get("max_iterations", 500),
            max_evaluations=options.get("max_evaluations", 5000),
            initial_temp=options.get("initial_temp", 1000.0),
            cooling_rate=options.get("cooling_rate", 0.995),
            tabu_tenure=options.get("tabu_tenure", 15),
            population_size=options.get("population_size", 50),
            mutation_rate=options.get("mutation_rate", 0.1),
            overload_penalty=options.get("overload_penalty", 10000.0),
        )
        initial_state = generate_initial_state(
            scenario,
            config,
            seed=scenario_seed + 10000,
        )
        results = run_comparison(
            scenario,
            config,
            initial_state,
            run_seed=scenario_seed + 20000,
        )
        for algorithm, output in results.items():
            algorithm_offsets = {
                "Simulated Annealing": 0,
                "Tabu Search": 1,
                "Hill Climbing": 2,
                "Genetic Algorithm": 3,
            }
            records[algorithm].append(
                {
                    "scenario_seed": scenario_seed,
                    "algorithm_seed": (
                        scenario_seed
                        + 20000
                        + algorithm_offsets[algorithm]
                    ),
                    "output": output,
                }
            )

    all_feasible_distances = [
        record["output"]["total_distance"]
        for run_records in records.values()
        for record in run_records
        if record["output"]["violations"] == 0
    ]
    quality_target = (
        min(all_feasible_distances) * 1.05
        if all_feasible_distances
        else None
    )
    summaries = {
        algorithm: asdict(
            summarize_algorithm(
                algorithm,
                run_records,
                quality_target=quality_target,
            )
        )
        for algorithm, run_records in records.items()
    }
    return {
        "scenario_seeds": scenario_seeds,
        "runs": records,
        "summaries": summaries,
    }


def save_benchmark_results(
    results: dict,
    json_path: str | Path,
    output_directory: str | Path,
) -> None:
    json_destination = Path(json_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "scenario_seeds": results["scenario_seeds"],
        "summaries": results["summaries"],
        "runs": results["runs"],
    }
    json_destination.write_text(
        json.dumps(serializable, indent=2),
        encoding="utf-8",
    )

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    algorithms = list(results["summaries"])
    distances = [
        results["summaries"][algorithm]["mean_distance"]
        if results["summaries"][algorithm]["mean_distance"] is not None
        else 0.0
        for algorithm in algorithms
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(algorithms, distances)
    axis.set_title("Mean Feasible Fleet Distance")
    axis.set_ylabel("Distance")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(directory / "mean_distance.png")
    plt.close(figure)