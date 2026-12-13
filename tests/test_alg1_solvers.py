import unittest

from alg1_solvers import run_simulated_annealing, run_tabu_search
from core import generate_initial_state
from environment import generate_scenario
from models import SolverConfig


class AlgorithmOneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = generate_scenario(6, 2, 40.0, seed=101)
        self.config = SolverConfig(
            num_trucks=2,
            truck_capacity=40.0,
            max_iterations=20,
            max_evaluations=100,
            initial_temp=100.0,
            cooling_rate=0.9,
            tabu_tenure=5,
        )
        self.initial = generate_initial_state(self.scenario, self.config, seed=303)

    def test_simulated_annealing_respects_evaluation_budget(self) -> None:
        original_routes = [route[:] for route in self.initial.routes]
        output = run_simulated_annealing(
            self.scenario,
            self.config,
            self.initial,
            run_seed=404,
        )

        self.assertLessEqual(output["function_evaluations"], 100)
        self.assertEqual(self.initial.routes, original_routes)
        self.assertEqual(set(output), {
            "algorithm",
            "truck_routes",
            "village_to_truck",
            "total_distance",
            "truck_distances",
            "assigned_villages",
            "capacity_utilization",
            "truck_capacity_utilization",
            "violations",
            "convergence_history",
            "execution_time",
            "function_evaluations",
        })

    def test_tabu_search_respects_evaluation_budget(self) -> None:
        output = run_tabu_search(
            self.scenario,
            self.config,
            self.initial,
            run_seed=505,
        )

        self.assertLessEqual(output["function_evaluations"], 100)
        self.assertGreater(len(output["convergence_history"]), 0)


if __name__ == "__main__":
    unittest.main()