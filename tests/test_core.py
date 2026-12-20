import unittest

import numpy as np

from core import (
    decode_giant_tour,
    encode_state,
    evaluate_state,
    generate_initial_state,
    get_neighbors,
)
from models import Scenario, SolverConfig, State, Village


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = [
            Village(id=0, x=0.0, y=0.0, population=0, demand=0.0),
            Village(id=1, x=1.0, y=0.0, population=100, demand=4.0),
            Village(id=2, x=2.0, y=0.0, population=200, demand=6.0),
        ]
        self.scenario = Scenario(
            nodes=self.nodes,
            edges=[],
            distance_matrix=np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]),
            shortest_paths={
                0: {0: [0], 1: [0, 1], 2: [0, 2]},
                1: {0: [1, 0], 1: [1], 2: [1, 2]},
                2: {0: [2, 0], 1: [2, 1], 2: [2]},
            },
            seed=101,
        )

    def test_scenario_properties(self) -> None:
        self.assertEqual(self.scenario.depot.id, 0)
        self.assertEqual([village.id for village in self.scenario.villages], [1, 2])
        self.assertEqual(self.scenario.num_villages, 2)

    def test_state_copy_is_deep_for_routes(self) -> None:
        state = State(routes=[[1, 2], []], evaluated=True)
        copied = state.copy()

        copied.routes[0].append(99)

        self.assertEqual(state.routes, [[1, 2], []])
        self.assertEqual(copied.routes, [[1, 2, 99], []])

    def test_solver_config_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            SolverConfig(num_trucks=0, truck_capacity=20)
        with self.assertRaises(ValueError):
            SolverConfig(num_trucks=2, truck_capacity=0)
        with self.assertRaises(ValueError):
            SolverConfig(num_trucks=2, truck_capacity=20, cooling_rate=1.0)
        with self.assertRaises(ValueError):
            SolverConfig(num_trucks=2, truck_capacity=20, tabu_candidate_size=0)

    def test_decode_encode_round_trip(self) -> None:
        config = SolverConfig(num_trucks=2, truck_capacity=10)
        state = generate_initial_state(self.scenario, config, seed=101)
        chromosome = encode_state(state)
        decoded = decode_giant_tour(chromosome, self.scenario, config)

        self.assertEqual(decoded.routes, state.routes)

    def test_evaluate_state_and_neighbors_preserve_structure(self) -> None:
        config = SolverConfig(num_trucks=2, truck_capacity=10)
        state = State(routes=[[1], [2]])
        metrics = evaluate_state(state, self.scenario, config)

        self.assertEqual(metrics["assigned_villages"], 2)
        self.assertEqual(state.violations, 0)
        self.assertEqual(state.is_feasible, True)

        neighbors = get_neighbors(state)
        self.assertGreater(len(neighbors), 0)
        self.assertTrue(all(len(neighbor.routes) == 2 for neighbor in neighbors))

    def test_decoder_partitions_chromosome_with_minimum_overload(self) -> None:
        nodes = [
            Village(id=0, x=0.0, y=0.0, population=0, demand=0.0),
            Village(id=1, x=1.0, y=0.0, population=100, demand=6.0),
            Village(id=2, x=2.0, y=0.0, population=100, demand=6.0),
            Village(id=3, x=3.0, y=0.0, population=100, demand=4.0),
            Village(id=4, x=4.0, y=0.0, population=100, demand=4.0),
        ]
        scenario = Scenario(
            nodes=nodes,
            edges=[],
            distance_matrix=np.zeros((5, 5)),
            shortest_paths={},
            seed=101,
        )
        config = SolverConfig(num_trucks=2, truck_capacity=10)
        decoded = decode_giant_tour([1, 2, 3, 4], scenario, config)
        metrics = evaluate_state(decoded, scenario, config)

        self.assertLessEqual(metrics["violations"], 1)
        self.assertEqual(
            decode_giant_tour(
                encode_state(decoded),
                scenario,
                config,
            ).routes,
            decoded.routes,
        )

    def test_decoder_allows_empty_trucks_and_minimizes_distance(self) -> None:
        nodes = [
            Village(id=0, x=0.0, y=0.0, population=0, demand=0.0),
            Village(id=1, x=10.0, y=0.0, population=100, demand=10.0),
            Village(id=2, x=11.0, y=0.0, population=100, demand=10.0),
            Village(id=3, x=12.0, y=0.0, population=100, demand=10.0),
        ]
        coords = [(n.x, n.y) for n in nodes]
        dm = np.array(
            [
                [abs(coords[i][0] - coords[j][0]) for j in range(4)]
                for i in range(4)
            ],
            dtype=float,
        )
        scenario = Scenario(
            nodes=nodes,
            edges=[],
            distance_matrix=dm,
            shortest_paths={},
            seed=1,
        )
        config = SolverConfig(num_trucks=3, truck_capacity=30.0)
        decoded = decode_giant_tour([1, 2, 3], scenario, config)
        self.assertEqual(decoded.routes, [[1, 2, 3], [], []])


if __name__ == "__main__":
    unittest.main()