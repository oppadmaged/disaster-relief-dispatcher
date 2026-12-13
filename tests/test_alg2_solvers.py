import unittest

from alg2_solvers import run_genetic_algorithm, run_hill_climbing
from core import generate_initial_state
from environment import generate_scenario
from models import SolverConfig


class AlgorithmTwoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = generate_scenario(6, 2, 40.0, seed=101)
        self.config = SolverConfig(
            num_trucks=2,
            truck_capacity=40.0,
            max_iterations=10,
            max_evaluations=150,
            population_size=12,
            mutation_rate=0.2,
        )
        self.initial = generate_initial_state(self.scenario, self.config, seed=303)

    def test_hill_climbing_respects_evaluation_budget(self) -> None:
        output = run_hill_climbing(
            self.scenario,
            self.config,
            self.initial,
            run_seed=404,
        )

        self.assertLessEqual(output["function_evaluations"], 150)
        self.assertEqual(output["algorithm"], "Hill Climbing")

    def test_genetic_algorithm_respects_evaluation_budget(self) -> None:
        original_routes = [route[:] for route in self.initial.routes]
        output = run_genetic_algorithm(
            self.scenario,
            self.config,
            self.initial,
            run_seed=505,
        )

        self.assertLessEqual(output["function_evaluations"], 150)
        self.assertEqual(self.initial.routes, original_routes)
        self.assertEqual(output["algorithm"], "Genetic Algorithm")

    def test_hill_climbing_stops_when_neighbor_budget_is_partial(self) -> None:
        limited_config = SolverConfig(
            num_trucks=2,
            truck_capacity=40.0,
            max_iterations=10,
            max_evaluations=1,
        )
        output = run_hill_climbing(
            self.scenario,
            limited_config,
            self.initial,
            run_seed=606,
        )

        self.assertEqual(output["function_evaluations"], 1)
        self.assertEqual(output["convergence_history"][0]["iteration"], 0)
        self.assertEqual(len(output["convergence_history"]), 1)


if __name__ == "__main__":
    unittest.main()