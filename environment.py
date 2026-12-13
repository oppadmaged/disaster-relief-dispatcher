from __future__ import annotations

import json
import math
import random
from pathlib import Path

import networkx as nx
import numpy as np

from models import RoadEdge, RoadStatus, Scenario, Village


def euclidean_distance(first: Village, second: Village) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)


def build_scenario(
    nodes: list[Village],
    edges: list[RoadEdge],
    seed: int | None = None,
) -> Scenario:
    if not nodes:
        raise ValueError("Scenario must contain a depot.")
    if nodes[0].id != 0:
        raise ValueError("The depot must have Node ID 0.")
    if any(node.id != index for index, node in enumerate(nodes)):
        raise ValueError("Node IDs must be ordered from 0 to N.")
    node_ids = {node.id for node in nodes}
    if len(node_ids) != len(nodes):
        raise ValueError("Node IDs must be unique.")
    for edge in edges:
        if edge.u not in node_ids or edge.v not in node_ids:
            raise ValueError("Every road endpoint must reference an existing node.")
        if edge.u == edge.v:
            raise ValueError("Roads cannot connect a node to itself.")

    graph = nx.Graph()
    graph.add_nodes_from([node.id for node in nodes])
    for edge in edges:
        if edge.status == RoadStatus.AVAILABLE:
            graph.add_edge(edge.u, edge.v, weight=edge.distance)

    if not nx.is_connected(graph):
        raise ValueError("Every village must be reachable from the depot.")

    length_dict = dict(nx.all_pairs_dijkstra_path_length(graph))
    path_dict = dict(nx.all_pairs_dijkstra_path(graph))
    size = len(nodes)
    distance_matrix = np.full((size, size), np.inf, dtype=float)
    shortest_paths: dict[int, dict[int, list[int]]] = {
        node_id: {} for node_id in graph.nodes
    }

    for source in graph.nodes:
        for target in graph.nodes:
            if target in length_dict[source]:
                distance_matrix[source, target] = float(length_dict[source][target])
            shortest_paths[source][target] = path_dict[source].get(target, [])

    return Scenario(
        nodes=nodes,
        edges=edges,
        distance_matrix=distance_matrix,
        shortest_paths=shortest_paths,
        seed=seed,
    )


def validate_fleet_capacity(
    scenario: Scenario,
    num_trucks: int,
    truck_capacity: float,
) -> tuple[bool, str]:
    if num_trucks < 1:
        return False, "The fleet must contain at least one truck."
    if truck_capacity <= 0:
        return False, "Truck capacity must be greater than zero."

    demands = [village.demand for village in scenario.villages]
    if any(demand > truck_capacity for demand in demands):
        return False, "At least one village demand exceeds a truck's capacity."
    if sum(demands) > num_trucks * truck_capacity:
        return False, "The total village demand exceeds the fleet capacity."

    remaining_capacity = [truck_capacity for _ in range(num_trucks)]
    sorted_demands = sorted(demands, reverse=True)
    memo: dict[tuple[int, tuple[float, ...]], bool] = {}

    def place_villages(index: int) -> bool:
        if index == len(sorted_demands):
            return True
        demand = sorted_demands[index]
        state_key = (index, tuple(sorted(remaining_capacity, reverse=True)))
        if state_key in memo:
            return memo[state_key]
        tried: set[int] = set()
        for truck_index in sorted(
            range(num_trucks),
            key=lambda position: remaining_capacity[position],
        ):
            if truck_index in tried:
                continue
            tried.add(truck_index)
            if remaining_capacity[truck_index] >= demand:
                remaining_capacity[truck_index] -= demand
                if place_villages(index + 1):
                    memo[state_key] = True
                    return True
                remaining_capacity[truck_index] += demand
        memo[state_key] = False
        return False

    if place_villages(0):
        return True, ""
    return False, "Village demands cannot be partitioned among the trucks."


def generate_scenario(
    num_villages: int,
    num_trucks: int,
    truck_capacity: float,
    seed: int | None = None,
) -> Scenario:
    if num_villages < 1:
        raise ValueError("num_villages must be at least 1.")
    if num_trucks < 1:
        raise ValueError("num_trucks must be at least 1.")
    if truck_capacity <= 0:
        raise ValueError("truck_capacity must be greater than zero.")

    if seed is None:
        seed = random.Random().randrange(1, 1_000_000)

    for attempt in range(101):
        attempt_seed = seed + attempt
        rng = random.Random(attempt_seed)
        nodes = [Village(id=0, x=50.0, y=50.0, population=0, demand=0.0)]
        max_village_demand = max(1, int(truck_capacity * 0.5))
        for village_id in range(1, num_villages + 1):
            nodes.append(
                Village(
                    id=village_id,
                    x=rng.uniform(5.0, 95.0),
                    y=rng.uniform(5.0, 95.0),
                    population=rng.randint(100, 3000),
                    demand=float(rng.randint(1, max_village_demand)),
                )
            )

        edges: list[RoadEdge] = []
        for u in range(len(nodes)):
            for v in range(u + 1, len(nodes)):
                roll = rng.random()
                if roll < 0.65:
                    status = RoadStatus.AVAILABLE
                elif roll < 0.85:
                    status = RoadStatus.DAMAGED
                else:
                    status = RoadStatus.BLOCKED
                distance = euclidean_distance(nodes[u], nodes[v])
                edges.append(
                    RoadEdge(
                        u=u,
                        v=v,
                        status=status,
                        distance=distance,
                    )
                )

        available_graph = nx.Graph()
        available_graph.add_nodes_from([node.id for node in nodes])
        for edge in edges:
            if edge.status == RoadStatus.AVAILABLE:
                available_graph.add_edge(edge.u, edge.v)

        if not nx.is_connected(available_graph):
            repaired_edges: list[RoadEdge] = []
            for edge in edges:
                if edge.u + 1 == edge.v:
                    repaired_edges.append(
                        RoadEdge(
                            u=edge.u,
                            v=edge.v,
                            status=RoadStatus.AVAILABLE,
                            distance=edge.distance,
                        )
                    )
                else:
                    repaired_edges.append(edge)
            edges = repaired_edges

        scenario = build_scenario(nodes, edges, attempt_seed)
        valid, _ = validate_fleet_capacity(
            scenario,
            num_trucks,
            truck_capacity,
        )
        if valid:
            return scenario

    raise RuntimeError("Unable to generate a fleet-feasible scenario.")


def save_scenario(scenario: Scenario, path: str | Path) -> None:
    payload = {
        "seed": scenario.seed,
        "nodes": [
            {
                "id": node.id,
                "x": node.x,
                "y": node.y,
                "population": node.population,
                "demand": node.demand,
            }
            for node in scenario.nodes
        ],
        "edges": [
            {
                "u": edge.u,
                "v": edge.v,
                "status": edge.status.value,
                "distance": edge.distance,
            }
            for edge in scenario.edges
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_scenario(path: str | Path) -> Scenario:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = [Village(**node) for node in payload["nodes"]]
    edges = [
        RoadEdge(
            u=edge["u"],
            v=edge["v"],
            status=RoadStatus(edge["status"]),
            distance=edge["distance"],
        )
        for edge in payload["edges"]
    ]
    return build_scenario(nodes, edges, payload.get("seed"))