import threading
import unittest

from alg1_solvers import run_tabu_search
from core import apply_move, generate_initial_state, list_moves
from environment import generate_scenario
from models import SolverConfig, State


class MoveTests(unittest.TestCase):
    def test_every_move_keeps_each_village_exactly_once(self) -> None:
        state = State(routes=[[1, 2, 3], [4, 5], []])
        moves = list_moves(state)
        self.assertGreater(len(moves), 0)
        for move in moves:
            neighbor, touched = apply_move(state, move)
            self.assertEqual(sorted(v for route in neighbor.routes for v in route), [1, 2, 3, 4, 5])
            self.assertTrue(touched)
        self.assertEqual(state.routes, [[1, 2, 3], [4, 5], []])

    def test_relocate_touches_only_the_moved_village(self) -> None:
        state = State(routes=[[1, 2], [3]])
        neighbor, touched = apply_move(state, ("relocate", 0, 1, 1, 0))
        self.assertEqual(neighbor.routes, [[1], [2, 3]])
        self.assertEqual(touched, (2,))

    def test_list_moves_has_no_duplicate_neighbor_states(self) -> None:
        state = State(routes=[[1, 2, 3, 4], [5, 6, 7], []])
        moves = list_moves(state)
        signatures = {
            tuple(tuple(route) for route in apply_move(state, move)[0].routes)
            for move in moves
        }
        self.assertEqual(len(moves), len(signatures))


class TabuSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = generate_scenario(10, 4, 100.0, seed=3)

    def _config(
        self,
        max_evaluations: int = 1000,
        tabu_candidate_size: int | None = 20,
    ) -> SolverConfig:
        return SolverConfig(
            num_trucks=4,
            truck_capacity=100.0,
            max_iterations=5000,
            max_evaluations=max_evaluations,
            tabu_candidate_size=tabu_candidate_size,
        )

    def test_respects_budget_and_never_ends_worse_than_the_start(self) -> None:
        config = self._config()
        initial = generate_initial_state(self.scenario, config, seed=1)
        output = run_tabu_search(self.scenario, config, initial, run_seed=2)
        self.assertLessEqual(output["function_evaluations"], 1000)
        first = output["convergence_history"][0]
        self.assertLessEqual(output["violations"], first["violations"])
        if output["violations"] == first["violations"]:
            self.assertLessEqual(output["total_distance"], first["best_distance"] + 1e-9)

    def test_candidate_list_buys_more_steps_than_the_full_neighborhood(self) -> None:
        sampled = self._config(tabu_candidate_size=20)
        full = self._config(tabu_candidate_size=None)
        initial = generate_initial_state(self.scenario, sampled, seed=1)
        a = run_tabu_search(self.scenario, sampled, initial.copy(), run_seed=2)
        b = run_tabu_search(self.scenario, full, initial.copy(), run_seed=2)
        self.assertGreater(len(a["convergence_history"]), 2 * len(b["convergence_history"]))

    def test_same_seed_gives_same_result_and_input_is_not_changed(self) -> None:
        config = self._config(max_evaluations=400)
        initial = generate_initial_state(self.scenario, config, seed=1)
        before = [route[:] for route in initial.routes]
        first = run_tabu_search(self.scenario, config, initial, run_seed=5)
        second = run_tabu_search(self.scenario, config, initial, run_seed=5)
        self.assertEqual(first["truck_routes"], second["truck_routes"])
        self.assertEqual(initial.routes, before)

    def test_stop_event_and_callback(self) -> None:
        config = self._config()
        initial = generate_initial_state(self.scenario, config, seed=1)
        stop = threading.Event()
        stop.set()
        output = run_tabu_search(self.scenario, config, initial, run_seed=1, stop_event=stop)
        self.assertEqual(output["function_evaluations"], 1)
        calls = []
        run_tabu_search(self.scenario, self._config(max_evaluations=200), initial, run_seed=1,
                        callback=lambda *args: calls.append(args[0]))
        self.assertEqual(calls[0], 0)
        self.assertGreater(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
