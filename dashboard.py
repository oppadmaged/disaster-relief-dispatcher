from __future__ import annotations

import queue
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class DashboardPanel(tk.Frame):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.update_queue: queue.Queue = queue.Queue()
        self.total_distance_label = ttk.Label(self, text="Total Distance: 0.0")
        self.assigned_label = ttk.Label(self, text="Assigned Villages: 0")
        self.fleet_utilization_label = ttk.Label(
            self,
            text="Fleet Capacity Utilization: 0.0%",
        )
        self.truck_utilization_label = ttk.Label(
            self,
            text="Truck Utilization:",
        )
        self.truck_distance_label = ttk.Label(
            self,
            text="Truck Distances:",
        )
        self.violations_label = ttk.Label(self, text="Constraint Violations: 0")
        self.execution_time_label = ttk.Label(self, text="Execution Time: 0.0 s")
        self.evaluations_label = ttk.Label(self, text="Function Evaluations: 0")

        for label in (
            self.total_distance_label,
            self.assigned_label,
            self.fleet_utilization_label,
            self.truck_utilization_label,
            self.truck_distance_label,
            self.violations_label,
            self.execution_time_label,
            self.evaluations_label,
        ):
            label.pack(anchor="w", padx=8, pady=2)

        self.figure = Figure(figsize=(4.5, 3.2), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_title("Convergence")
        self.axes.set_xlabel("Iteration")
        self.axes.set_ylabel("Best Total Distance")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self.iterations: list[int] = []
        self.distances: list[float] = []
        self._draw_count = 0

    def put_update(self, update: tuple) -> None:
        self.update_queue.put(update)

    def poll_queue(self) -> None:
        latest_update = None
        for _ in range(self.update_queue.qsize()):
            try:
                latest_update = self.update_queue.get_nowait()
            except queue.Empty:
                break
        if latest_update is not None:
            iteration, metrics = latest_update
            self._apply_metrics(iteration, metrics)

    def _apply_metrics(self, iteration: int, metrics: dict) -> None:
        best_distance = float(metrics["best_distance"])
        if not self.iterations or self.iterations[-1] != iteration:
            self.iterations.append(iteration)
            self.distances.append(best_distance)

        self.total_distance_label.config(
            text=f"Total Distance: {best_distance:.2f}"
        )
        self.assigned_label.config(
            text=(
                "Assigned Villages: "
                f"{metrics['assigned_villages']}"
            )
        )
        self.fleet_utilization_label.config(
            text=(
                "Fleet Capacity Utilization: "
                f"{metrics['capacity_utilization']:.2f}%"
            )
        )
        truck_utilizations = ", ".join(
            f"Truck {index + 1}: {value:.2f}%"
            for index, value in enumerate(metrics["truck_capacity_utilization"])
        )
        self.truck_utilization_label.config(
            text=f"Truck Utilization: {truck_utilizations}"
        )
        truck_distances = ", ".join(
            f"Truck {index + 1}: {value:.2f}"
            for index, value in enumerate(metrics["truck_distances"])
        )
        self.truck_distance_label.config(
            text=f"Truck Distances: {truck_distances}"
        )
        self.violations_label.config(
            text=f"Constraint Violations: {metrics['violations']}"
        )
        self.execution_time_label.config(
            text=f"Execution Time: {metrics['execution_time']:.3f} s"
        )
        self.evaluations_label.config(
            text=(
                "Function Evaluations: "
                f"{metrics['function_evaluations']}"
            )
        )

        self._draw_count += 1
        if (
            iteration == 0
            or iteration % 25 == 0
        ):
            self.axes.clear()
            self.axes.plot(self.iterations, self.distances)
            self.axes.set_title("Convergence")
            self.axes.set_xlabel("Iteration")
            self.axes.set_ylabel("Best Total Distance")
            self.canvas.draw_idle()

    def reset(self) -> None:
        while True:
            try:
                self.update_queue.get_nowait()
            except queue.Empty:
                break
        self.iterations.clear()
        self.distances.clear()
        self._draw_count = 0
        self.total_distance_label.config(text="Total Distance: 0.0")
        self.assigned_label.config(text="Assigned Villages: 0")
        self.fleet_utilization_label.config(
            text="Fleet Capacity Utilization: 0.0%"
        )
        self.truck_utilization_label.config(text="Truck Utilization:")
        self.truck_distance_label.config(text="Truck Distances:")
        self.violations_label.config(text="Constraint Violations: 0")
        self.execution_time_label.config(text="Execution Time: 0.0 s")
        self.evaluations_label.config(text="Function Evaluations: 0")
        self.axes.clear()
        self.axes.set_title("Convergence")
        self.axes.set_xlabel("Iteration")
        self.axes.set_ylabel("Best Total Distance")
        self.canvas.draw_idle()