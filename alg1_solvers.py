from __future__ import annotations

import math
import random
import time
from threading import Event

from core import evaluate_state, get_neighbors
from models import (
    ConvergencePoint,
    EvaluationMetrics,
    ProgressCallback,
    Scenario,
    StepMetrics,
    SolverConfig,
    SolverOutput,
    State,
)


def _is_better(candidate: State, incumbent: State) -> bool:
    return (
        candidate.violations,
        candidate.objective_cost,
    ) < (
        incumbent.violations,
        incumbent.objective_cost,
    )


def _step_metrics(
    best_metrics: EvaluationMetrics,
    function_evaluations: int,
    start_time: float,
) -> StepMetrics:
    return {
        "best_distance": best_metrics["total_distance"],
        "function_evaluations": function_evaluations,
        "truck_distances": best_metrics["truck_distances"],
        "assigned_villages": best_metrics["assigned_villages"],
        "capacity_utilization": best_metrics["capacity_utilization"],
        "truck_capacity_utilization": best_metrics["truck_capacity_utilization"],
        "violations": best_metrics["violations"],
        "execution_time": time.perf_counter() - start_time,
    }


def _make_output(
    algorithm: str,
    best_state: State,
    best_metrics: EvaluationMetrics,
    convergence_history: list[ConvergencePoint],
    execution_time: float,
    function_evaluations: int,
) -> SolverOutput:
    village_to_truck = {
        village_id: truck_index
        for truck_index, route in enumerate(best_state.routes)
        for village_id in route
    }
    return {
        "algorithm": algorithm,
        "truck_routes": [route[:] for route in best_state.routes],
        "village_to_truck": village_to_truck,
        "total_distance": best_metrics["total_distance"],
        "truck_distances": best_metrics["truck_distances"],
        "assigned_villages": best_metrics["assigned_villages"],
        "capacity_utilization": best_metrics["capacity_utilization"],
        "truck_capacity_utilization": best_metrics["truck_capacity_utilization"],
        "violations": best_metrics["violations"],
        "convergence_history": convergence_history,
        "execution_time": execution_time,
        "function_evaluations": function_evaluations,
    }


def run_simulated_annealing(
    scenario: Scenario,
    config: SolverConfig,
    initial_state: State,
    run_seed: int = 0,
    callback: ProgressCallback | None = None,
    stop_event: Event | None = None,
) -> SolverOutput:
    start_time = time.perf_counter()
    rng = random.Random(run_seed)
    function_evaluations = 0
    temperature = config.initial_temp

    current_state = initial_state.copy()
    current_metrics = evaluate_state(current_state, scenario, config)
    function_evaluations += 1
    best_state = current_state.copy()
    best_metrics = current_metrics

    convergence_history: list[ConvergencePoint] = [
        {
            "iteration": 0,
            "function_evaluations": function_evaluations,
            "best_distance": best_metrics["total_distance"],
            "violations": best_metrics["violations"],
        }
    ]
    if callback is not None:
        callback(
            0,
            current_state,
            current_state.objective_cost,
            best_state,
            best_state.objective_cost,
            _step_metrics(
                best_metrics,
                function_evaluations,
                start_time,
            ),
        )

    for iteration in range(1, config.max_iterations + 1):
        if stop_event is not None and stop_event.is_set():
            break
        if (
            config.max_evaluations is not None
            and function_evaluations >= config.max_evaluations
        ):
            break

        neighbors = get_neighbors(current_state)
        if not neighbors:
            break

        candidate = rng.choice(neighbors)
        candidate_metrics = evaluate_state(candidate, scenario, config)
        function_evaluations += 1

        delta = candidate.objective_cost - current_state.objective_cost
        accepted = delta <= 0
        if delta > 0 and temperature > 1e-12:
            accepted = rng.random() < math.exp(-delta / temperature)
        if accepted:
            current_state = candidate
            current_metrics = candidate_metrics

        if _is_better(current_state, best_state):
            best_state = current_state.copy()
            best_metrics = current_metrics

        temperature *= config.cooling_rate
        convergence_history.append(
            {
                "iteration": iteration,
                "function_evaluations": function_evaluations,
                "best_distance": best_metrics["total_distance"],
                "violations": best_metrics["violations"],
            }
        )
        if callback is not None:
            callback(
                iteration,
                current_state,
                current_state.objective_cost,
                best_state,
                best_state.objective_cost,
                _step_metrics(
                    best_metrics,
                    function_evaluations,
                    start_time,
                ),
            )

    return _make_output(
        "Simulated Annealing",
        best_state,
        best_metrics,
        convergence_history,
        time.perf_counter() - start_time,
        function_evaluations,
    )


def run_tabu_search(
    scenario: Scenario,
    config: SolverConfig,
    initial_state: State,
    run_seed: int = 0,
    callback: ProgressCallback | None = None,
    stop_event: Event | None = None,
) -> SolverOutput:
    start_time = time.perf_counter()
    function_evaluations = 0

    current_state = initial_state.copy()
    current_metrics = evaluate_state(current_state, scenario, config)
    function_evaluations += 1
    best_state = current_state.copy()
    best_metrics = current_metrics

    tabu_list: list[tuple[tuple[int, ...], ...]] = [
        tuple(tuple(route) for route in current_state.routes)
    ]
    convergence_history: list[ConvergencePoint] = [
        {
            "iteration": 0,
            "function_evaluations": function_evaluations,
            "best_distance": best_metrics["total_distance"],
            "violations": best_metrics["violations"],
        }
    ]
    if callback is not None:
        callback(
            0,
            current_state,
            current_state.objective_cost,
            best_state,
            best_state.objective_cost,
            _step_metrics(
                best_metrics,
                function_evaluations,
                start_time,
            ),
        )

    for iteration in range(1, config.max_iterations + 1):
        if stop_event is not None and stop_event.is_set():
            break

        neighbors = get_neighbors(current_state)
        if not neighbors:
            break

        admissible: list[tuple[State, EvaluationMetrics]] = []
        for neighbor in neighbors:
            if (
                config.max_evaluations is not None
                and function_evaluations >= config.max_evaluations
            ):
                break

            neighbor_metrics = evaluate_state(neighbor, scenario, config)
            function_evaluations += 1
            signature = tuple(tuple(route) for route in neighbor.routes)
            aspiration = _is_better(neighbor, best_state)
            if signature not in tabu_list or aspiration:
                admissible.append((neighbor, neighbor_metrics))

        if not admissible:
            break

        current_state, current_metrics = min(
            admissible,
            key=lambda item: (
                item[0].violations,
                item[0].objective_cost,
            ),
        )
        tabu_list.append(tuple(tuple(route) for route in current_state.routes))
        if len(tabu_list) > config.tabu_tenure:
            tabu_list.pop(0)

        if _is_better(current_state, best_state):
            best_state = current_state.copy()
            best_metrics = current_metrics

        convergence_history.append(
            {
                "iteration": iteration,
                "function_evaluations": function_evaluations,
                "best_distance": best_metrics["total_distance"],
                "violations": best_metrics["violations"],
            }
        )
        if callback is not None:
            callback(
                iteration,
                current_state,
                current_state.objective_cost,
                best_state,
                best_state.objective_cost,
                _step_metrics(
                    best_metrics,
                    function_evaluations,
                    start_time,
                ),
            )

    return _make_output(
        "Tabu Search",
        best_state,
        best_metrics,
        convergence_history,
        time.perf_counter() - start_time,
        function_evaluations,
    )