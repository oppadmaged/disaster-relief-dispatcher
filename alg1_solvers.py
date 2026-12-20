from __future__ import annotations

import math
import random
import time
from threading import Event

from core import apply_move, evaluate_state, list_moves, random_neighbor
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

        candidate = random_neighbor(current_state, rng)
        if candidate is None:
            break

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
    """Tabu search with a village-based memory and a sampled candidate list.

    Memory: after a move, the villages it touched may not be moved again for `tabu_tenure` steps
    (unless the move gives a new best solution). The default tenure scales with the number of villages.
    Candidate list: each step scores `tabu_candidate_size` random moves instead of all of them, so the same
    evaluation budget buys many more steps (None = score every move).
    """
    rng = random.Random(run_seed)
    start_time = time.perf_counter()
    function_evaluations = 0

    current_state = initial_state.copy()
    current_metrics = evaluate_state(current_state, scenario, config)
    function_evaluations += 1
    best_state = current_state.copy()
    best_metrics = current_metrics

    tabu_until: dict[int, int] = {}
    tenure = config.tabu_tenure or max(2, round(0.3 * len(scenario.villages)))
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
            _step_metrics(best_metrics, function_evaluations, start_time),
        )

    for iteration in range(1, config.max_iterations + 1):
        if stop_event is not None and stop_event.is_set():
            break
        if config.max_evaluations is not None and function_evaluations >= config.max_evaluations:
            break

        moves = list_moves(current_state)
        if not moves:
            break
        if config.tabu_candidate_size:
            moves = rng.sample(moves, min(config.tabu_candidate_size, len(moves)))

        choice = None    # best move that is allowed
        fallback = None  # best move overall, used if every sampled move is tabu
        for move in moves:
            if config.max_evaluations is not None and function_evaluations >= config.max_evaluations:
                break
            neighbor, touched = apply_move(current_state, move)
            neighbor_metrics = evaluate_state(neighbor, scenario, config)
            function_evaluations += 1
            key = (neighbor.violations, neighbor.objective_cost)
            is_tabu = any(tabu_until.get(village, 0) > iteration for village in touched)
            if not is_tabu or _is_better(neighbor, best_state):
                if choice is None or key < choice[0]:
                    choice = (key, touched, neighbor, neighbor_metrics)
            if fallback is None or key < fallback[0]:
                fallback = (key, touched, neighbor, neighbor_metrics)

        if choice is None:
            choice = fallback
        if choice is None:
            break
        _, touched, current_state, current_metrics = choice
        for village in touched:
            tabu_until[village] = iteration + tenure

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
                _step_metrics(best_metrics, function_evaluations, start_time),
            )

    return _make_output(
        "Tabu Search",
        best_state,
        best_metrics,
        convergence_history,
        time.perf_counter() - start_time,
        function_evaluations,
    )
