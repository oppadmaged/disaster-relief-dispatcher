from __future__ import annotations

import random
import time

import numpy as np

from models import (
    ConvergencePoint,
    EvaluationMetrics,
    Scenario,
    SolverConfig,
    SolverOutput,
    State,
    StepMetrics,
)


def is_better(candidate: State, incumbent: State) -> bool:
    return (
        candidate.violations,
        candidate.objective_cost,
    ) < (
        incumbent.violations,
        incumbent.objective_cost,
    )


def step_metrics(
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


def make_output(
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


def encode_state(state: State) -> list[int]:
    return [village_id for route in state.routes for village_id in route]


def decode_giant_tour(
    chromosome: list[int],
    scenario: Scenario,
    config: SolverConfig,
) -> State:
    valid_ids = set(range(1, scenario.num_villages + 1))
    villages = [
        village_id
        for village_id in chromosome
        if village_id in valid_ids
    ]
    if len(villages) != len(set(villages)):
        unique = []
        seen = set()
        for village_id in villages:
            if village_id not in seen:
                seen.add(village_id)
                unique.append(village_id)
        villages = unique

    missing = [village_id for village_id in sorted(valid_ids) if village_id not in villages]
    villages.extend(missing)

    demands = {
        village.id: village.demand
        for village in scenario.nodes
        if village.id != 0
    }
    prefix_load = [0.0]
    for village_id in villages:
        prefix_load.append(prefix_load[-1] + demands[village_id])

    memo: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}

    def partition(
        start: int,
        trucks_left: int,
    ) -> tuple[float, tuple[int, ...]]:
        key = (start, trucks_left)
        if key in memo:
            return memo[key]
        if trucks_left == 0:
            return (float("inf"), ())
        if start == len(villages):
            if trucks_left == 1:
                return (0.0, (start,))
            return (0.0, (start,) * trucks_left)
        if trucks_left == 1:
            overload = max(
                0.0,
                prefix_load[len(villages)] - prefix_load[start] - config.truck_capacity,
            )
            return (overload, (len(villages),))

        best_overload = float("inf")
        best_boundaries: tuple[int, ...] = ()
        for end in range(start + 1, len(villages) + 1):
            segment_load = prefix_load[end] - prefix_load[start]
            overload = max(0.0, segment_load - config.truck_capacity)
            rest_overload, rest_boundaries = partition(end, trucks_left - 1)
            candidate_overload = overload + rest_overload
            candidate_boundaries = (end,) + rest_boundaries
            if candidate_overload < best_overload:
                best_overload = candidate_overload
                best_boundaries = candidate_boundaries

        memo[key] = (best_overload, best_boundaries)
        return memo[key]

    _, boundaries = partition(0, config.num_trucks)
    routes: list[list[int]] = []
    start = 0
    for end in boundaries:
        routes.append(villages[start:end])
        start = end
    while len(routes) < config.num_trucks:
        routes.append([])
    return State(routes=routes[:config.num_trucks])


def generate_initial_state(
    scenario: Scenario,
    config: SolverConfig,
    seed: int | None = None,
) -> State:
    run_seed = scenario.seed if seed is None else seed
    rng = random.Random(run_seed)
    chromosome = list(range(1, scenario.num_villages + 1))
    rng.shuffle(chromosome)
    return decode_giant_tour(chromosome, scenario, config)


def evaluate_state(
    state: State,
    scenario: Scenario,
    config: SolverConfig,
) -> EvaluationMetrics:
    num_nodes = len(scenario.nodes)
    village_ids = set(range(1, num_nodes))
    structural_violations = 0
    assigned_ids: set[int] = set()
    total_overload = 0.0
    truck_distances: list[float] = []
    truck_loads: list[float] = []
    truck_capacity_utilization: list[float] = []

    if len(state.routes) != config.num_trucks:
        structural_violations += 1

    for route in state.routes:
        if 0 in route:
            structural_violations += 1

        truck_load = 0.0
        truck_distance = 0.0
        for village_id in route:
            if village_id not in range(1, num_nodes):
                structural_violations += 1
                continue
            assigned_ids.add(village_id)
            truck_load += scenario.nodes[village_id].demand

        truck_loads.append(truck_load)
        if config.truck_capacity <= 0:
            structural_violations += 1
            truck_capacity_utilization.append(0.0)
        else:
            truck_capacity_utilization.append(
                truck_load / config.truck_capacity * 100.0
            )

        overload = max(0.0, truck_load - config.truck_capacity)
        if overload > 0:
            total_overload += overload
            structural_violations += 1

        previous = 0
        for village_id in route:
            if village_id not in range(1, num_nodes):
                continue
            distance = float(scenario.distance_matrix[previous, village_id])
            if np.isinf(distance):
                structural_violations += 1
            elif not np.isnan(distance):
                truck_distance += distance
            previous = village_id

        if route:
            distance = float(scenario.distance_matrix[previous, 0])
            if np.isinf(distance):
                structural_violations += 1
            elif not np.isnan(distance):
                truck_distance += distance

        truck_distances.append(truck_distance)

    if len(assigned_ids) < len(village_ids):
        structural_violations += 1

    flattened = [village_id for route in state.routes for village_id in route]
    if len(flattened) != len(set(flattened)):
        structural_violations += 1
    if any(village_id not in village_ids for village_id in flattened):
        structural_violations += 1

    total_distance = float(sum(truck_distances))
    total_load = float(sum(truck_loads))
    capacity_denominator = config.num_trucks * config.truck_capacity
    capacity_utilization = (
        total_load / capacity_denominator * 100.0
        if capacity_denominator > 0
        else 0.0
    )

    violations = structural_violations
    objective_cost = (
        total_distance
        + config.overload_penalty * total_overload
        + config.overload_penalty * structural_violations
    )

    state.total_distance = total_distance
    state.overload_amount = total_overload
    state.objective_cost = float(objective_cost)
    state.violations = violations
    state.evaluated = True

    return {
        "objective_cost": float(objective_cost),
        "total_distance": total_distance,
        "total_overload": float(total_overload),
        "truck_distances": truck_distances,
        "assigned_villages": len(assigned_ids & village_ids),
        "capacity_utilization": float(capacity_utilization),
        "truck_capacity_utilization": truck_capacity_utilization,
        "violations": violations,
    }


def get_neighbors(state: State) -> list[State]:
    neighbors: list[State] = []
    signatures: set[tuple[tuple[int, ...], ...]] = set()

    for source_index, source_route in enumerate(state.routes):
        for village_position, village_id in enumerate(source_route):
            for target_index, target_route in enumerate(state.routes):
                if source_index == target_index:
                    continue

                for target_position in range(len(target_route) + 1):
                    candidate_routes = [route[:] for route in state.routes]
                    candidate_routes[source_index].pop(village_position)
                    candidate_routes[target_index].insert(target_position, village_id)
                    signature = tuple(tuple(route) for route in candidate_routes)
                    if signature not in signatures:
                        signatures.add(signature)
                        neighbors.append(State(routes=candidate_routes))

    for route_index, route in enumerate(state.routes):
        if len(route) < 2:
            continue

        for left in range(len(route)):
            for right in range(left + 1, len(route)):
                candidate_routes = [candidate[:] for candidate in state.routes]
                candidate_routes[route_index][left], candidate_routes[route_index][right] = (
                    candidate_routes[route_index][right],
                    candidate_routes[route_index][left],
                )
                signature = tuple(tuple(candidate) for candidate in candidate_routes)
                if signature not in signatures:
                    signatures.add(signature)
                    neighbors.append(State(routes=candidate_routes))

                candidate_routes = [candidate[:] for candidate in state.routes]
                candidate_routes[route_index][left:right + 1] = reversed(
                    candidate_routes[route_index][left:right + 1]
                )
                signature = tuple(tuple(candidate) for candidate in candidate_routes)
                if signature not in signatures:
                    signatures.add(signature)
                    neighbors.append(State(routes=candidate_routes))

    return neighbors


def random_neighbor(
    state: State,
    rng: random.Random,
    relocate_probability: float = 0.8,
) -> State | None:
    """One random neighbor (relocate, swap, or segment reversal) without building the whole neighborhood.

    Relocations are the majority of the full neighborhood, so they are picked most of the time;
    they are also the only move that can fix an overloaded truck.
    """
    routes = [route[:] for route in state.routes]
    nonempty = [index for index, route in enumerate(routes) if route]
    multi = [index for index, route in enumerate(routes) if len(route) >= 2]
    can_relocate = bool(nonempty) and len(routes) > 1
    if not can_relocate and not multi:
        return None

    if can_relocate and (not multi or rng.random() < relocate_probability):
        source = rng.choice(nonempty)
        target = rng.choice([index for index in range(len(routes)) if index != source])
        village_id = routes[source].pop(rng.randrange(len(routes[source])))
        routes[target].insert(rng.randint(0, len(routes[target])), village_id)
    else:
        index = rng.choice(multi)
        left, right = sorted(rng.sample(range(len(routes[index])), 2))
        if rng.random() < 0.5:
            routes[index][left], routes[index][right] = routes[index][right], routes[index][left]
        else:
            routes[index][left:right + 1] = reversed(routes[index][left:right + 1])
    return State(routes=routes)


def list_moves(state: State) -> list[tuple]:
    """Every possible move as a small tuple, without building the neighbor states yet."""
    routes = state.routes
    moves: list[tuple] = []
    for source, route in enumerate(routes):
        for position in range(len(route)):
            for target in range(len(routes)):
                if target != source:
                    for insert_at in range(len(routes[target]) + 1):
                        moves.append(("relocate", source, position, target, insert_at))
        for left in range(len(route)):
            for right in range(left + 1, len(route)):
                moves.append(("swap", source, left, right))
                moves.append(("reverse", source, left, right))
    return moves


def apply_move(state: State, move: tuple) -> tuple[State, tuple[int, ...]]:
    """Return (new state, the villages the move touched). The input state is not changed."""
    routes = [route[:] for route in state.routes]
    kind = move[0]
    if kind == "relocate":
        _, source, position, target, insert_at = move
        village_id = routes[source].pop(position)
        routes[target].insert(insert_at, village_id)
        touched = (village_id,)
    else:
        _, index, left, right = move
        touched = (routes[index][left], routes[index][right])
        if kind == "swap":
            routes[index][left], routes[index][right] = routes[index][right], routes[index][left]
        else:
            routes[index][left:right + 1] = reversed(routes[index][left:right + 1])
    return State(routes=routes), touched
