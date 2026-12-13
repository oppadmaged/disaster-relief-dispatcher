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
            [
                (node.x, node.y, node.population, node.demand)
                for node in first.nodes
            ],
            [
                (node.x, node.y, node.population, node.demand)
                for node in second.nodes
            ],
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
            [
                (node.id, node.x, node.y, node.population, node.demand)
                for node in loaded.nodes
            ],
            [
                (node.id, node.x, node.y, node.population, node.demand)
                for node in scenario.nodes
            ],
        )
        self.assertEqual(len(loaded.edges), len(scenario.edges))


if __name__ == "__main__":
    unittest.main()
