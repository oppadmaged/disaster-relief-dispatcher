import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import analyze_results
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

    def test_analyze_results_handles_all_infeasible_algorithm(self) -> None:
        payload = {
            "scenario_seeds": [1],
            "runs": {
                "A": [{"scenario_seed": 1, "output": {"total_distance": 100.0, "violations": 0}}],
                "B": [{"scenario_seed": 1, "output": {"total_distance": 90.0, "violations": 1}}],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "benchmark.json"
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.object(sys, "argv", ["analyze_results.py", str(json_path)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    analyze_results.main()
            stats = json.loads((Path(directory) / "statistics.json").read_text(encoding="utf-8"))
        self.assertEqual(stats["best_average_rank"], "A")
        self.assertIsNone(stats["per_algorithm"][1]["mean_gap"])


if __name__ == "__main__":
    unittest.main()