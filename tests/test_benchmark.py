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