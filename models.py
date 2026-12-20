from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, TypeAlias, TypedDict

import numpy as np


class RoadStatus(str, Enum):
    AVAILABLE = "available"
    DAMAGED = "damaged"
    BLOCKED = "blocked"

@dataclass(frozen=True)
class Village:
    id: int
    x: float
    y: float
    population: int
    demand: float

@dataclass(frozen=True)
class RoadEdge:
    u: int
    v: int
    status: RoadStatus
    distance: float

@dataclass
class Scenario:
    nodes: list[Village]
    edges: list[RoadEdge]
    distance_matrix: np.ndarray
    shortest_paths: dict[int, dict[int, list[int]]]
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("Scenario must contain the depot as Node 0.")
        if any(node.id != index for index, node in enumerate(self.nodes)):
            raise ValueError("Scenario.nodes must be ordered by Node ID, starting with depot 0.")
        expected_size = len(self.nodes)
        if self.distance_matrix.shape != (expected_size, expected_size):
            raise ValueError(
                "Scenario.distance_matrix must have shape "
                f"({expected_size}, {expected_size})."
            )
        if self.nodes[0].demand != 0:
            raise ValueError("The depot demand must be zero.")
        if any(node.demand < 0 for node in self.nodes):
            raise ValueError("Village demand values must not be negative.")
        if any(node.population < 0 for node in self.nodes):
            raise ValueError("Village population values must not be negative.")

    @property
    def depot(self) -> Village:
        return self.nodes[0]

    @property
    def villages(self) -> list[Village]:
        return self.nodes[1:]

    @property
    def num_villages(self) -> int:
        return len(self.nodes) - 1

@dataclass
class SolverConfig:
    num_trucks: int
    truck_capacity: float
    max_iterations: int = 1000
    max_evaluations: int | None = None
    initial_temp: float = 1000.0
    cooling_rate: float = 0.995
    tabu_tenure: int | None = None
    population_size: int = 50
    mutation_rate: float = 0.1
    overload_penalty: float = 10000.0
    tabu_candidate_size: int | None = 20

    def __post_init__(self) -> None:
        if self.num_trucks < 1:
            raise ValueError("num_trucks must be at least 1.")
        if self.truck_capacity <= 0:
            raise ValueError("truck_capacity must be greater than zero.")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must not be negative.")
        if self.max_evaluations is not None and self.max_evaluations < 1:
            raise ValueError("max_evaluations must be at least 1 or None.")
        if self.initial_temp < 0:
            raise ValueError("initial_temp must not be negative.")
        if not 0 < self.cooling_rate < 1:
            raise ValueError("cooling_rate must be between 0 and 1.")
        if self.tabu_tenure is not None and self.tabu_tenure < 1:
            raise ValueError("tabu_tenure must be at least 1.")
        if self.population_size < 1:
            raise ValueError("population_size must be at least 1.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be between 0 and 1.")
        if self.overload_penalty < 0:
            raise ValueError("overload_penalty must not be negative.")
        if self.tabu_candidate_size is not None and self.tabu_candidate_size < 1:
            raise ValueError("tabu_candidate_size must be at least 1 or None.")


@dataclass
class State:
    routes: list[list[int]]
    total_distance: float = 0.0
    overload_amount: float = 0.0
    objective_cost: float = 0.0
    violations: int = 0
    evaluated: bool = False

    @property
    def is_feasible(self) -> bool:
        return self.evaluated and self.violations == 0

    def copy(self) -> State:
        return State(
            routes=[route[:] for route in self.routes],
            total_distance=self.total_distance,
            overload_amount=self.overload_amount,
            objective_cost=self.objective_cost,
            violations=self.violations,
            evaluated=self.evaluated,
        )


class EvaluationMetrics(TypedDict):
    objective_cost: float
    total_distance: float
    total_overload: float
    truck_distances: list[float]
    assigned_villages: int
    capacity_utilization: float
    truck_capacity_utilization: list[float]
    violations: int


class StepMetrics(TypedDict):
    best_distance: float
    function_evaluations: int
    truck_distances: list[float]
    assigned_villages: int
    capacity_utilization: float
    truck_capacity_utilization: list[float]
    violations: int
    execution_time: float


class ConvergencePoint(TypedDict):
    iteration: int
    function_evaluations: int
    best_distance: float
    violations: int


class SolverOutput(TypedDict):
    algorithm: str
    truck_routes: list[list[int]]
    village_to_truck: dict[int, int]
    total_distance: float
    truck_distances: list[float]
    assigned_villages: int
    capacity_utilization: float
    truck_capacity_utilization: list[float]
    violations: int
    convergence_history: list[ConvergencePoint]
    execution_time: float
    function_evaluations: int


ProgressCallback: TypeAlias = Callable[
    [int, State, float, State, float, StepMetrics],
    None,
]


@dataclass
class BenchmarkSummary:
    algorithm: str
    num_runs: int
    feasible_runs: int
    mean_distance: float | None
    std_distance: float | None
    mean_convergence_evaluations: float | None
    std_convergence_evaluations: float | None
    mean_execution_time: float
    std_execution_time: float
    feasibility_rate: float
    mean_capacity_utilization: float
    converged_runs: int = 0
