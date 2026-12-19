import json
import random
import unittest
from unittest import mock

import benchmark
from benchmark import run_comparison, run_repeated_experiment, summarize_algorithm
from core import generate_initial_state, random_neighbor
from environment import generate_scenario
from models import SolverConfig, State


class RandomNeighborTests(unittest.TestCase):
    def test_keeps_every_village_exactly_once_and_changes_the_state(self) -> None:
        rng = random.Random(1)
        state = State(routes=[[1, 2, 3], [4, 5], []])
        for _ in range(300):
            neighbor = random_neighbor(state, rng)
            if neighbor is None:
                self.fail("A valid move should exist for this state.")
            flat = sorted(v for route in neighbor.routes for v in route)
            self.assertEqual(flat, [1, 2, 3, 4, 5])
            self.assertEqual(len(neighbor.routes), 3)
            self.assertNotEqual(neighbor.routes, state.routes)
        self.assertEqual(state.routes, [[1, 2, 3], [4, 5], []])  # input untouched

    def test_returns_none_when_no_move_exists(self) -> None:
        self.assertIsNone(random_neighbor(State(routes=[[1]]), random.Random(0)))


class EqualBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = generate_scenario(8, 3, 100.0, seed=11)

    def _config(self, **kwargs) -> SolverConfig:
        return SolverConfig(num_trucks=3, truck_capacity=100.0, **kwargs)

    def test_every_algorithm_gets_the_same_evaluation_budget(self) -> None:
        config = self._config(max_iterations=5, max_evaluations=300)
        initial = generate_initial_state(self.scenario, config)
        results = run_comparison(self.scenario, config, initial, run_seed=1)
        for output in results.values():
            self.assertLessEqual(output["function_evaluations"], 300)
        self.assertGreaterEqual(results["Simulated Annealing"]["function_evaluations"], 299)
        self.assertGreaterEqual(results["Genetic Algorithm"]["function_evaluations"], 299)

    def test_default_budget_is_used_when_none_is_given(self) -> None:
        config = self._config(max_iterations=5)
        initial = generate_initial_state(self.scenario, config)
        with mock.patch.object(benchmark, "EQUAL_BUDGET", 200):
            results = run_comparison(self.scenario, config, initial, run_seed=1)
        self.assertGreaterEqual(results["Simulated Annealing"]["function_evaluations"], 199)
        for output in results.values():
            self.assertLessEqual(output["function_evaluations"], 200)


class ConvergenceTargetTests(unittest.TestCase):
    @staticmethod
    def _record(history):
        return {"output": {
            "violations": 0,
            "total_distance": history[-1][1],
            "execution_time": 0.1,
            "capacity_utilization": 50.0,
            "convergence_history": [
                {"iteration": i, "function_evaluations": e, "best_distance": d, "violations": 0}
                for i, (e, d) in enumerate(history)
            ],
        }}

    def test_each_scenario_uses_its_own_target(self) -> None:
        cheap = self._record([(1, 130.0), (50, 104.0), (90, 100.0)])
        costly = self._record([(1, 1300.0), (70, 1040.0), (95, 1000.0)])
        result = summarize_algorithm("X", [cheap, costly], quality_target=[105.0, 1050.0])
        self.assertEqual(result.mean_convergence_evaluations, (50 + 70) / 2)

    def test_a_single_number_still_works(self) -> None:
        record = self._record([(1, 130.0), (50, 104.0)])
        result = summarize_algorithm("X", [record], quality_target=105.0)
        self.assertEqual(result.mean_convergence_evaluations, 50.0)


class StatisticsTests(unittest.TestCase):
    def test_experiment_reports_ranks_and_sign_tests_as_json(self) -> None:
        results = run_repeated_experiment(
            scenario_seeds=[1, 2, 3, 4],
            num_villages=6,
            num_trucks=2,
            truck_capacity=60.0,
            config_options={"max_evaluations": 200, "population_size": 8},
        )
        stats = results["statistics"]
        json.dumps(stats)  # must be serialisable
        self.assertEqual(len(stats["per_algorithm"]), 4)
        self.assertIn(stats["best_average_rank"], results["summaries"])
        self.assertEqual(len(stats["sign_tests_vs_best_average_rank"]), 3)
        for test in stats["sign_tests_vs_best_average_rank"].values():
            self.assertEqual(test["wins_leader"] + test["wins_other"] + test["ties"], 4)
            self.assertTrue(0.0 <= test["p_value"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
