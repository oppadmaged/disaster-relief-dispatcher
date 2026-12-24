from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import json
import math
from typing import Literal

from alg1_solvers import run_simulated_annealing, run_tabu_search
from alg2_solvers import run_genetic_algorithm, run_hill_climbing
from benchmark import EQUAL_BUDGET, run_comparison
from core import generate_initial_state
from dashboard import DashboardPanel
from environment import (
    build_scenario,
    euclidean_distance,
    generate_scenario,
    load_scenario,
    save_scenario,
    validate_fleet_capacity,
)
from models import RoadEdge, RoadStatus, Scenario, SolverConfig, State, Village


class DisasterDispatchApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Disaster Relief Aid Truck Dispatcher")
        self.geometry("1520x760")

        self.scenario: Scenario | None = None
        self.initial_state: State | None = None
        self.running = False
        self.run_generation = 0
        self.stop_event = threading.Event()
        self.update_queue: queue.Queue = queue.Queue()
        self.truck_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
        self._last_solution_routes: list[list[int]] | None = None
        self._animation_active = False
        self._animation_after_id: str | None = None
        self._animation_states: list[dict] = []
        self.control_column = 0

        self.control_panel = ttk.Frame(self)
        self.control_panel.pack(side="top", fill="x", padx=8, pady=8)
        self.canvas = tk.Canvas(self, bg="white")
        self.canvas.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self._last_routes: list[list[int]] | None = None
        self._manual_window: tk.Toplevel | None = None
        self.canvas.bind("<Configure>", lambda _e: self.draw_map(self._last_routes))
        self.dashboard_panel = DashboardPanel(self)
        self.dashboard_panel.pack(side="right", fill="both", padx=8, pady=8)

        self.num_villages_scale = self._scale(
            "Affected villages",
            1,
            30,
            10,
        )
        self.num_trucks_scale = self._scale(
            "Relief trucks",
            1,
            10,
            3,
        )
        self.capacity_scale = self._scale(
            "Truck capacity",
            10,
            500,
            100,
        )
        self.initial_temp_scale = self._scale(
            "Initial temperature",
            1,
            5000,
            1000,
        )
        self.cooling_scale = self._scale(
            "Cooling rate",
            500,
            999,
            985
        )
        self.iterations_scale = self._scale(
            "Iterations",
            1,
            5000,
            500,
        )
        self.animation_speed_scale = self._scale(
            "Animation speed",
            1,
            10,
            5,
        )

        ttk.Label(self.control_panel, text="Truck simulation").grid(
            row=0,
            column=10,
            padx=4,
            pady=2,
        )
        self.simulate_button = ttk.Button(
            self.control_panel,
            text="Simulate Trucks",
            command=self.simulate_trucks,
            state="disabled",
        )
        self.simulate_button.grid(row=1, column=10, padx=3, pady=2)

        ttk.Label(self.control_panel, text="Algorithm").grid(
            row=0,
            column=12,
            padx=4,
            pady=2,
        )
        self.algorithm_combo = ttk.Combobox(
            self.control_panel,
            state="readonly",
            values=[
                "Simulated Annealing",
                "Tabu Search",
                "Hill Climbing",
                "Genetic Algorithm",
            ],
            width=22,
        )
        self.algorithm_combo.set("Simulated Annealing")
        self.algorithm_combo.grid(row=1, column=12, padx=4, pady=2)

        buttons = [
            ("Generate", self.generate_scenario),
            ("Manual", self.open_manual_scenario),
            ("Run Algorithm", self.run_algorithm),
            ("Run Comparison", self.run_comparison),
            ("Stop", self.stop_running),
            ("Reset", self.reset_simulation),
            ("Load JSON", self.load_scenario),
            ("Save JSON", self.save_scenario),
        ]
        for column, (text, command) in enumerate(buttons, start=13):
            ttk.Button(
                self.control_panel,
                text=text,
                command=command,
            ).grid(row=1, column=column, padx=3, pady=2)
        ttk.Label(
            self.control_panel,
            text=f"Comparison: {EQUAL_BUDGET:,} evaluations per algorithm",
        ).grid(row=0, column=13, columnspan=len(buttons), sticky="w", padx=3, pady=2)

        self.generate_scenario()
        self.after(30, self.poll_queue)

    def open_manual_scenario(self) -> None:
        if self.running or self._animation_active:
            return
        if self._manual_window is not None and self._manual_window.winfo_exists():
            self._manual_window.lift()
            self._manual_window.focus_force()
            return

        window = tk.Toplevel(self)
        self._manual_window = window
        window.title("Manual Scenario JSON")
        window.geometry("720x520")

        instructions = (
            "Provide nodes (x, y in 0-100) and edges. Depot must have id 0 and demand 0.\n"
            "Road status: available, damaged, or blocked. Distance is auto-calculated if omitted."
        )
        ttk.Label(window, text=instructions).pack(anchor="w", padx=10, pady=8)

        text_frame = ttk.Frame(window)
        text_frame.pack(fill="both", expand=True, padx=10, pady=8)
        scrollbar = ttk.Scrollbar(text_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        text = tk.Text(text_frame, wrap="none", yscrollcommand=scrollbar.set)
        text.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=text.yview)

        text.insert(
            "1.0",
            json.dumps(
                {
                    "nodes": [
                        {"id": 0, "x": 50, "y": 50, "population": 0, "demand": 0},
                        {"id": 1, "x": 20, "y": 30, "population": 500, "demand": 20},
                        {"id": 2, "x": 80, "y": 70, "population": 700, "demand": 25},
                    ],
                    "edges": [
                        {"u": 0, "v": 1, "status": "available"},
                        {"u": 0, "v": 2, "status": "available"},
                        {"u": 1, "v": 2, "status": "blocked"},
                    ],
                    "seed": 101,
                },
                indent=2,
            ),
        )

        def apply_scenario() -> None:
            try:
                payload = json.loads(text.get("1.0", "end"))
                nodes = [Village(**node) for node in payload["nodes"]]
                if nodes and nodes[0].demand != 0:
                    raise ValueError("Depot demand must be 0.")
                if any(not (0 <= n.x <= 100 and 0 <= n.y <= 100) for n in nodes):
                    raise ValueError("Node x and y coordinates must be between 0 and 100.")
                node_map = {node.id: node for node in nodes}
                edges = []
                for edge in payload["edges"]:
                    dist = (
                        float(edge["distance"])
                        if edge.get("distance") is not None
                        else euclidean_distance(node_map[edge["u"]], node_map[edge["v"]])
                    )
                    if dist <= 0:
                        raise ValueError("Road distance must be greater than zero.")
                    edges.append(
                        RoadEdge(
                            u=edge["u"],
                            v=edge["v"],
                            status=RoadStatus(edge["status"]),
                            distance=dist,
                        )
                    )
                scenario = build_scenario(
                    nodes,
                    edges,
                    payload.get("seed"),
                )
                config = self._config()
                valid, reason = validate_fleet_capacity(
                    scenario,
                    config.num_trucks,
                    config.truck_capacity,
                )
                if not valid:
                    messagebox.showerror("Invalid fleet capacity", reason)
                    return
                self.scenario = scenario
                self.num_villages_scale.set(scenario.num_villages)
                self.initial_state = generate_initial_state(
                    scenario,
                    config,
                    seed=scenario.seed,
                )
                self.reset_simulation()
                self.draw_map()
                window.destroy()
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                messagebox.showerror("Invalid scenario", str(error))

        ttk.Button(window, text="Apply", command=apply_scenario).pack(pady=8)

    def _scale(
        self,
        label: str,
        minimum: int,
        maximum: int,
        default: int,
    ) -> tk.Scale:
        frame = ttk.Frame(self.control_panel)
        frame.grid(
            row=0,
            rowspan=2,
            column=self.control_column,
            padx=3,
            pady=2,
        )
        self.control_column += 1
        ttk.Label(frame, text=label).pack()
        scale = tk.Scale(
            frame,
            from_=minimum,
            to=maximum,
            orient="horizontal",
            resolution=1,
        )
        scale.set(default)
        scale.pack()
        return scale

    def _config(self) -> SolverConfig:
        return SolverConfig(
            num_trucks=int(self.num_trucks_scale.get()),
            truck_capacity=float(self.capacity_scale.get()),
            max_iterations=int(self.iterations_scale.get()),
            initial_temp=float(self.initial_temp_scale.get()),
            cooling_rate=float(self.cooling_scale.get()) / 1000.0,
        )

    def generate_scenario(self) -> None:
        if self.running or self._animation_active:
            return
        config = self._config()
        seed = None
        self.scenario = generate_scenario(
            int(self.num_villages_scale.get()),
            config.num_trucks,
            config.truck_capacity,
            seed=seed,
        )
        self.initial_state = generate_initial_state(
            self.scenario,
            config,
            seed=self.scenario.seed,
        )
        self.reset_simulation()
        self.draw_map()

    def load_scenario(self) -> None:
        if self.running or self._animation_active:
            return
        path = filedialog.askopenfilename(
            title="Load disaster scenario",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        self.scenario = load_scenario(path)
        config = self._config()
        self.initial_state = generate_initial_state(
            self.scenario,
            config,
            seed=self.scenario.seed,
        )
        self.reset_simulation()
        self.draw_map()

    def save_scenario(self) -> None:
        if self.scenario is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save disaster scenario",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            save_scenario(self.scenario, path)

    def _canvas_position(self, village) -> tuple[float, float]:
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        padding = 40
        x = padding + village.x / 100.0 * (width - 2 * padding)
        y = height - padding - village.y / 100.0 * (height - 2 * padding)
        return x, y

    def draw_map(self, routes: list[list[int]] | None = None) -> None:
        self._last_routes = routes
        self.canvas.delete("all")
        if self.scenario is None:
            return

        colors = {
            RoadStatus.AVAILABLE: "#7aa17a",
            RoadStatus.DAMAGED: "#f0a040",
            RoadStatus.BLOCKED: "#d9534f",
        }
        for edge in self.scenario.edges:
            u = self.scenario.nodes[edge.u]
            v = self.scenario.nodes[edge.v]
            u_point = self._canvas_position(u)
            v_point = self._canvas_position(v)
            options = {"fill": colors[edge.status], "width": 2}
            if edge.status == RoadStatus.DAMAGED:
                options["dash"] = (6, 4)
            if edge.status == RoadStatus.BLOCKED:
                options["dash"] = (2, 4)
            self.canvas.create_line(
                u_point[0],
                u_point[1],
                v_point[0],
                v_point[1],
                **options,
            )

        if routes:
            for truck_index, route in enumerate(routes):
                if not route:
                    continue
                nodes = [0] + route + [0]
                for u, v in zip(nodes, nodes[1:]):
                    path = self.scenario.shortest_paths[u][v]
                    for source, target in zip(path, path[1:]):
                        source_village = self.scenario.nodes[source]
                        target_village = self.scenario.nodes[target]
                        source_point = self._canvas_position(source_village)
                        target_point = self._canvas_position(target_village)
                        self.canvas.create_line(
                            source_point[0],
                            source_point[1],
                            target_point[0],
                            target_point[1],
                            fill=self.truck_colors[
                                truck_index % len(self.truck_colors)
                            ],
                            width=4,
                        )

        depot = self.scenario.nodes[0]
        depot_point = self._canvas_position(depot)
        self.canvas.create_rectangle(
            depot_point[0] - 8,
            depot_point[1] - 8,
            depot_point[0] + 8,
            depot_point[1] + 8,
            fill="#111111",
        )
        self.canvas.create_text(
            depot_point[0],
            depot_point[1] - 14,
            text="Depot",
        )

        for village in self.scenario.villages:
            village_point = self._canvas_position(village)
            self.canvas.create_oval(
                village_point[0] - 7,
                village_point[1] - 7,
                village_point[0] + 7,
                village_point[1] + 7,
                fill="#4d79ff",
            )
            self.canvas.create_text(
                village_point[0],
                village_point[1] - 14,
                text=(
                    f"V{village.id}\n"
                    f"Pop: {village.population} | Dem: {village.demand:g}"
                ),
            )

        if self._animation_active:
            self._draw_animated_trucks()

    def _route_node_ids(self, route: list[int]) -> list[int]:
        if self.scenario is None:
            return []
        route_stops = [0] + route + [0]
        node_ids = [0]
        for source, target in zip(route_stops, route_stops[1:]):
            path = self.scenario.shortest_paths[source][target]
            if path:
                node_ids.extend(path[1:])
        return node_ids

    def _route_points(self, node_ids: list[int]) -> list[tuple[float, float]]:
        if self.scenario is None:
            return []
        return [
            self._canvas_position(self.scenario.nodes[node_id])
            for node_id in node_ids
        ]

    def _point_on_route(
        self,
        points: list[tuple[float, float]],
        progress: float,
    ) -> tuple[float, float, float]:
        if not points:
            return 0.0, 0.0, 0.0
        if len(points) == 1:
            return points[0][0], points[0][1], 0.0

        segment_lengths = [
            math.hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(points, points[1:])
        ]
        total_length = sum(segment_lengths)
        if total_length <= 0:
            return points[0][0], points[0][1], 0.0

        remaining = min(1.0, max(0.0, progress)) * total_length
        for index, segment_length in enumerate(segment_lengths):
            start = points[index]
            end = points[index + 1]
            if remaining <= segment_length or index == len(segment_lengths) - 1:
                if segment_length <= 0:
                    return end[0], end[1], total_length
                ratio = min(1.0, remaining / segment_length)
                x = start[0] + (end[0] - start[0]) * ratio
                y = start[1] + (end[1] - start[1]) * ratio
                return x, y, total_length
            remaining -= segment_length

        return points[-1][0], points[-1][1], total_length

    def _draw_animated_trucks(self) -> None:
        if self.scenario is None:
            return
        for state in self._animation_states:
            points = self._route_points(state["nodes"])
            x, y, _ = self._point_on_route(points, state["progress"])
            color = self.truck_colors[state["truck_index"] % len(self.truck_colors)]
            state["body"] = self.canvas.create_rectangle(
                x - 12,
                y - 8,
                x + 12,
                y + 8,
                fill=color,
                outline="white",
                width=1,
            )
            state["label"] = self.canvas.create_text(
                x,
                y,
                text=f"T{state['truck_index'] + 1}",
                fill="white",
                font=("TkDefaultFont", 7, "bold"),
            )

    def simulate_trucks(self) -> None:
        if self.running or self._animation_active or self._last_solution_routes is None:
            return

        self._animation_states = []
        for truck_index, route in enumerate(self._last_solution_routes):
            self._animation_states.append(
                {
                    "truck_index": truck_index,
                    "nodes": self._route_node_ids(route),
                    "progress": 0.0,
                    "body": None,
                    "label": None,
                }
            )

        self._animation_active = True
        self._set_controls("disabled")
        self.animation_speed_scale.configure(state="normal")
        self.draw_map(self._last_solution_routes)
        self._animate_trucks()

    def _animate_trucks(self) -> None:
        if not self._animation_active or self.scenario is None:
            return

        speed_level = int(self.animation_speed_scale.get())
        pixels_per_frame = 1.0 + speed_level * 0.75
        all_finished = True

        for state in self._animation_states:
            points = self._route_points(state["nodes"])
            _, _, total_length = self._point_on_route(points, state["progress"])
            if total_length > 0:
                state["progress"] = min(
                    1.0,
                    state["progress"] + pixels_per_frame / total_length,
                )
            else:
                state["progress"] = 1.0

            x, y, _ = self._point_on_route(points, state["progress"])
            self.canvas.coords(
                state["body"],
                x - 12,
                y - 8,
                x + 12,
                y + 8,
            )
            self.canvas.coords(state["label"], x, y)
            if state["progress"] < 1.0:
                all_finished = False

        if all_finished:
            self._animation_active = False
            self._animation_after_id = None
            self._set_controls("normal")
            return

        self._animation_after_id = self.after(30, self._animate_trucks)

    def _cancel_truck_animation(self) -> None:
        if self._animation_after_id is not None:
            try:
                self.after_cancel(self._animation_after_id)
            except tk.TclError:
                pass
        self._animation_after_id = None
        self._animation_active = False
        self._animation_states = []

    def _prepare_run(self) -> tuple[Scenario, SolverConfig, State] | None:
        if self.running or self._animation_active:
            return None
        scenario = self.scenario
        initial_state = self.initial_state
        if scenario is None or initial_state is None:
            return None
        config = self._config()
        valid, reason = validate_fleet_capacity(
            scenario,
            config.num_trucks,
            config.truck_capacity,
        )
        if not valid:
            messagebox.showerror("Invalid fleet capacity", reason)
            return None
        if len(initial_state.routes) != config.num_trucks:
            initial_state = generate_initial_state(
                scenario,
                config,
                seed=scenario.seed,
            )
            self.initial_state = initial_state
            self.draw_map(initial_state.routes)
        return scenario, config, initial_state

    def run_algorithm(self) -> None:
        prepared = self._prepare_run()
        if prepared is None:
            return
        scenario, config, initial_state = prepared
        algorithm = self.algorithm_combo.get()
        runners = {
            "Simulated Annealing": run_simulated_annealing,
            "Tabu Search": run_tabu_search,
            "Hill Climbing": run_hill_climbing,
            "Genetic Algorithm": run_genetic_algorithm,
        }
        runner = runners[algorithm]
        self._cancel_truck_animation()
        self._last_solution_routes = None
        self.draw_map(self.initial_state.routes if self.initial_state is not None else None)
        self.running = True
        self.run_generation += 1
        generation = self.run_generation
        self.stop_event = threading.Event()
        self._set_controls("disabled")

        def execute() -> None:
            def callback(
                iteration,
                current_state,
                current_cost,
                best_state,
                best_cost,
                metrics,
            ) -> None:
                if generation == self.run_generation:
                    self.update_queue.put((iteration, metrics, best_state))

            output = runner(
                scenario,
                config,
                initial_state.copy(),
                run_seed=(scenario.seed or 0) + 20000,
                callback=callback,
                stop_event=self.stop_event,
            )
            if generation == self.run_generation:
                self.update_queue.put(("output", output))

        threading.Thread(target=execute, daemon=True).start()

    def run_comparison(self) -> None:
        prepared = self._prepare_run()
        if prepared is None:
            return
        scenario, config, initial_state = prepared
        self._cancel_truck_animation()
        self._last_solution_routes = None
        self.draw_map(initial_state.routes)
        self.running = True
        self.run_generation += 1
        generation = self.run_generation
        self.stop_event = threading.Event()
        self._set_controls("disabled")

        def execute() -> None:
            results = run_comparison(
                scenario,
                config,
                initial_state,
                run_seed=(scenario.seed or 0) + 30000,
                stop_event=self.stop_event,
            )
            if generation == self.run_generation:
                self.update_queue.put(("comparison", results))

        threading.Thread(target=execute, daemon=True).start()

    def stop_running(self) -> None:
        if self._animation_active:
            self._cancel_truck_animation()
            self._set_controls("normal")
            self.draw_map(self._last_solution_routes)
            return
        if self.running:
            self.stop_event.set()

    def show_comparison(self, results: dict) -> None:
        window = tk.Toplevel(self)
        window.title("Algorithm Comparison")

        columns = (
            "Algorithm",
            "Distance",
            "Violations",
            "Evaluations",
            "Time (s)",
        )
        table = ttk.Treeview(window, columns=columns, show="headings", height=4)
        for column in columns:
            table.heading(column, text=column)
            table.column(column, width=150, anchor="center")
        table.pack(fill="both", expand=True, padx=12, pady=12)

        for algorithm, output in results.items():
            table.insert(
                "",
                "end",
                values=(
                    algorithm,
                    f"{output['total_distance']:.2f}",
                    output["violations"],
                    output["function_evaluations"],
                    f"{output['execution_time']:.3f}",
                ),
            )

    def reset_simulation(self) -> None:
        self.stop_event.set()
        self._cancel_truck_animation()
        self._last_solution_routes = None
        self.run_generation += 1
        self.running = False
        self._set_controls("normal")
        self.dashboard_panel.reset()
        while True:
            try:
                self.update_queue.get_nowait()
            except queue.Empty:
                break
        if self.initial_state is not None:
            self.draw_map(self.initial_state.routes)

    def _set_controls(self, state: Literal["normal", "disabled"]) -> None:
        for child in self.control_panel.winfo_children():
            if isinstance(child, (tk.Button, ttk.Button, tk.Scale)):
                if isinstance(child, ttk.Button) and child.cget("text") == "Stop":
                    continue
                child.configure(state=state)
            for descendant in child.winfo_children():
                if isinstance(descendant, tk.Scale):
                    descendant.configure(state=state)
        self.algorithm_combo.configure(state="disabled" if state == "disabled" else "readonly")
        self.simulate_button.configure(
            state=(
                "normal"
                if state == "normal" and self._last_solution_routes is not None
                else "disabled"
            )
        )

    def poll_queue(self) -> None:
        latest_update = None
        for _ in range(self.update_queue.qsize()):
            try:
                latest_update = self.update_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(latest_update, tuple) and len(latest_update) == 3:
                self.dashboard_panel.put_update(latest_update[:2])

        if isinstance(latest_update, tuple):
            if len(latest_update) == 3:
                iteration, metrics, best_state = latest_update
                self.draw_map(best_state.routes)
        if isinstance(latest_update, tuple) and latest_update[0] == "output":
            self.running = False
            self._last_solution_routes = [
                list(route) for route in latest_update[1]["truck_routes"]
            ]
            self._set_controls("normal")
            self.draw_map(self._last_solution_routes)
        if isinstance(latest_update, tuple) and latest_update[0] == "comparison":
            self.running = False
            self._set_controls("normal")
            self.show_comparison(latest_update[1])

        self.dashboard_panel.poll_queue()
        self.after(30, self.poll_queue)