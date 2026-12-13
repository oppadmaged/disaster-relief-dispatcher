from __future__ import annotations

import random
import time
from threading import Event

from core import decode_giant_tour, encode_state, evaluate_state, get_neighbors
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


def run_hill_climbing(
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

        best_neighbor: State | None = None
        best_neighbor_metrics: EvaluationMetrics | None = None
        evaluated_all_neighbors = True
        for neighbor in neighbors:
            if (
                config.max_evaluations is not None
                and function_evaluations >= config.max_evaluations
            ):
                evaluated_all_neighbors = False
                break
            neighbor_metrics = evaluate_state(neighbor, scenario, config)
            function_evaluations += 1
            if (
                best_neighbor is None
                or _is_better(neighbor, best_neighbor)
            ):
                best_neighbor = neighbor
                best_neighbor_metrics = neighbor_metrics

        if not evaluated_all_neighbors:
            break
        if best_neighbor is None or best_neighbor_metrics is None:
            break
        if not _is_better(best_neighbor, current_state):
            break

        current_state = best_neighbor
        current_metrics = best_neighbor_metrics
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
        "Hill Climbing",
        best_state,
        best_metrics,
        convergence_history,
        time.perf_counter() - start_time,
        function_evaluations,
    )


def _order_crossover(
    parent1: list[int],
    parent2: list[int],
    rng: random.Random,
) -> list[int]:
    if len(parent1) < 2:
        return parent1[:]

    first, second = sorted(rng.sample(range(len(parent1)), 2))
    copied = set(parent1[first:second + 1])
    remainder = [village_id for village_id in parent2 if village_id not in copied]
    child: list[int | None] = [None] * len(parent1)
    child[first:second + 1] = parent1[first:second + 1]

    remainder_index = 0
    for target_index in list(range(second + 1, len(parent1))) + list(range(0, first)):
        child[target_index] = remainder[remainder_index]
        remainder_index += 1

    return [village_id for village_id in child if village_id is not None]


def _mutate(chromosome: list[int], mutation_rate: float, rng: random.Random) -> list[int]:
    mutated = chromosome[:]
    if len(mutated) < 2 or rng.random() >= mutation_rate:
        return mutated

    first, second = sorted(rng.sample(range(len(mutated)), 2))
    if rng.random() < 0.5:
        mutated[first], mutated[second] = mutated[second], mutated[first]
    else:
        mutated[first:second + 1] = reversed(mutated[first:second + 1])
    return mutated


def run_genetic_algorithm(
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

    chromosome_values = list(range(1, scenario.num_villages + 1))
    population: list[list[int]] = [encode_state(initial_state)]
    for _ in range(1, config.population_size):
        chromosome = chromosome_values[:]
        rng.shuffle(chromosome)
        population.append(chromosome)

    population_scores: list[tuple[list[int], State, EvaluationMetrics]] = []
    for chromosome in population:
        if (
            config.max_evaluations is not None
            and function_evaluations >= config.max_evaluations
        ):
            break
        if stop_event is not None and stop_event.is_set():
            break

        state = decode_giant_tour(chromosome, scenario, config)
        metrics = evaluate_state(state, scenario, config)
        function_evaluations += 1
        population_scores.append((chromosome, state, metrics))

    if not population_scores:
        empty_state = initial_state.copy()
        empty_metrics = evaluate_state(empty_state, scenario, config)
        function_evaluations += 1
        population_scores.append((encode_state(empty_state), empty_state, empty_metrics))

    population_scores.sort(
        key=lambda item: (
            item[1].violations,
            item[1].objective_cost,
        )
    )
    best_state = population_scores[0][1].copy()
    best_metrics = population_scores[0][2]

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
            best_state,
            best_state.objective_cost,
            best_state,
            best_state.objective_cost,
            _step_metrics(
                best_metrics,
                function_evaluations,
                start_time,
            ),
        )

    for generation in range(1, config.max_iterations + 1):
        if stop_event is not None and stop_event.is_set():
            break
        if (
            config.max_evaluations is not None
            and function_evaluations >= config.max_evaluations
        ):
            break

        elite_count = min(2, len(population_scores))
        next_population = [
            (chromosome[:], state.copy(), metrics)
            for chromosome, state, metrics in population_scores[:elite_count]
        ]

        while len(next_population) < len(population_scores):
            if (
                config.max_evaluations is not None
                and function_evaluations >= config.max_evaluations
            ):
                break

            tournament1 = rng.sample(population_scores, min(3, len(population_scores)))
            tournament2 = rng.sample(population_scores, min(3, len(population_scores)))
            parent1 = min(
                tournament1,
                key=lambda item: (item[1].violations, item[1].objective_cost),
            )[0]
            parent2 = min(
                tournament2,
                key=lambda item: (item[1].violations, item[1].objective_cost),
            )[0]

            child = _order_crossover(parent1, parent2, rng)
            child = _mutate(child, config.mutation_rate, rng)
            child_state = decode_giant_tour(child, scenario, config)
            child_metrics = evaluate_state(child_state, scenario, config)
            function_evaluations += 1
            next_population.append((child, child_state, child_metrics))

        population_scores = sorted(
            next_population,
            key=lambda item: (
                item[1].violations,
                item[1].objective_cost,
            ),
        )
        generation_best = population_scores[0][1]
        generation_metrics = population_scores[0][2]
        if _is_better(generation_best, best_state):
            best_state = generation_best.copy()
            best_metrics = generation_metrics

        convergence_history.append(
            {
                "iteration": generation,
                "function_evaluations": function_evaluations,
                "best_distance": best_metrics["total_distance"],
                "violations": best_metrics["violations"],
            }
        )
        if callback is not None:
            callback(
                generation,
                generation_best,
                generation_best.objective_cost,
                best_state,
                best_state.objective_cost,
                _step_metrics(
                    best_metrics,
                    function_evaluations,
                    start_time,
                ),
            )

    return _make_output(
        "Genetic Algorithm",
        best_state,
        best_metrics,
        convergence_history,
        time.perf_counter() - start_time,
        function_evaluations,
    )