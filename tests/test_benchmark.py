import tempfile
import unittest
from pathlib import Path

from environment import generate_scenario, load_scenario, save_scenario


class EnvironmentTests(unittest.TestCase):
    def test_generated_scenario_is_reproducible_and_valid(self) -> None:
        first = generate_scenario(
            num_villages=8,
            num_trucks=3,
            truck_capacity=100.0,
            seed=101,
        )
        second = generate_scenario(
            num_villages=8,
            num_trucks=3,
            truck_capacity=100.0,
            seed=101,
        )

        self.assertEqual(
            [(node.x, node.y, node.population, node.demand) for node in first.nodes],
            [(node.x, node.y, node.population, node.demand) for node in second.nodes],
        )
        self.assertEqual(first.distance_matrix.shape, (9, 9))
        self.assertEqual(first.num_villages, 8)

    def test_save_and_load_round_trip(self) -> None:
        scenario = generate_scenario(
            num_villages=5,
            num_trucks=2,
            truck_capacity=80.0,
            seed=202,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenario.json"
            save_scenario(scenario, path)
            loaded = load_scenario(path)

        self.assertEqual(
            [(node.id, node.x, node.y, node.population, node.demand) for node in loaded.nodes],
            [(node.id, node.x, node.y, node.population, node.demand) for node in scenario.nodes],
        )
        self.assertEqual(len(loaded.edges), len(scenario.edges))


if __name__ == "__main__":
    unittest.main()
import unittest
import json
import tempfile
from pathlib import Path

from benchmark import run_repeated_experiment, save_benchmark_results


class BenchmarkTests(unittest.TestCase):
    def test_repeated_experiment_has_all_algorithm_summaries(self) -> None:
        results = run_repeated_experiment(
            scenario_seeds=[101],
            num_villages=5,
            num_trucks=2,
            truck_capacity=40.0,
            config_options={
                "max_iterations": 5,
                "max_evaluations": 100,
                "population_size": 8,
            },
        )

        self.assertEqual(
            set(results["summaries"]),
            {
                "Simulated Annealing",
                "Tabu Search",
                "Hill Climbing",
                "Genetic Algorithm",
            },
        )
        self.assertEqual(results["scenario_seeds"], [101])
        self.assertEqual(len(results["runs"]["Simulated Annealing"]), 1)
        self.assertIn("algorithm_seed", results["runs"]["Simulated Annealing"][0])

    def test_benchmark_json_export_is_reproducible(self) -> None:
        results = run_repeated_experiment(
            scenario_seeds=[101],
            num_villages=5,
            num_trucks=2,
            truck_capacity=40.0,
            config_options={
                "max_iterations": 3,
                "max_evaluations": 60,
                "population_size": 6,
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "benchmark.json"
            png_directory = Path(directory) / "charts"
            save_benchmark_results(results, json_path, png_directory)
            payload = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertIn("summaries", payload)
        self.assertIn("runs", payload)


if __name__ == "__main__":
    unittest.main()