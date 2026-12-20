import queue
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Kol label leeh esm, w el kalam elly byban feh abl ma ay algorithm yeshta8al.
DEFAULT_TEXTS = {
    "distance": "Total Distance: 0.0",
    "assigned": "Assigned Villages: 0",
    "fleet_utilization": "Fleet Capacity Utilization: 0.0%",
    "truck_utilization": "Truck Utilization:",
    "truck_distances": "Truck Distances:",
    "violations": "Constraint Violations: 0",
    "time": "Execution Time: 0.0 s",
    "evaluations": "Function Evaluations: 0",
}


class DashboardPanel(tk.Frame):
    """Da el dashboard elly 3al yemeen: labels feha el arqam + convergence chart."""

    def __init__(self, master):
        super().__init__(master)
        # El queue di zay "sandou2 bosta": el GUI byeb3at feeh el updates w ehna nesta5dem menha.
        self.update_queue = queue.Queue()

        # Bne3mel el 8 labels b loop, w nesheelhom f dictionary 3ashan nwesal-lohom bel esm.
        self.labels = {}
        for name in DEFAULT_TEXTS:
            self.labels[name] = ttk.Label(self)
            self.labels[name].pack(anchor="w", padx=8, pady=2)

        # El chart: Figure men matplotlib, w FigureCanvasTkAgg bt7oto gowa tkinter.
        self.figure = Figure(figsize=(4.5, 3.2), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        # El no2at elly hatetrasem: x = iteration, y = a7san distance l7ad delwa2ty.
        self.iterations = []
        self.distances = []
        self.reset()  # nebda2 kol 7aga with zero

    def put_update(self, update):
        """El GUI byenady di: update = (iteration, metrics dict)."""
        self.update_queue.put(update)

    def poll_queue(self):
        """El GUI byenady di kol 30 ms.

        Kol update by-zawed no2ta fel chart, w el labels bt-orod a5er update bas.
        """
        latest = None
        # Nefaddy el queue kolaha
        while not self.update_queue.empty():
            iteration, metrics = latest = self.update_queue.get_nowait()
            # Law el iteration gedeed (mesh mtkarar), nezawdo fel chart.
            if not self.iterations or self.iterations[-1] != iteration:
                self.iterations.append(iteration)
                self.distances.append(float(metrics["best_distance"]))
        # Law gah ay update, n7adth el labels w nersem el chart tany.
        if latest is not None:
            self._show_metrics(latest[1])
            self._draw_chart()

    def _show_metrics(self, m):
        # Nekteb nesbet kol truck f satr wa7ed, masalan "Truck 1: 92.00%, Truck 2: ..."
        truck_util = ", ".join(
            f"Truck {i + 1}: {v:.2f}%" for i, v in enumerate(m["truck_capacity_utilization"])
        )
        truck_dist = ", ".join(
            f"Truck {i + 1}: {v:.2f}" for i, v in enumerate(m["truck_distances"])
        )
        # El kalam el gedeed le kol label (:.2f 2 numbers after decimal).
        texts = {
            "distance": f"Total Distance: {m['best_distance']:.2f}",
            "assigned": f"Assigned Villages: {m['assigned_villages']}",
            "fleet_utilization": f"Fleet Capacity Utilization: {m['capacity_utilization']:.2f}%",
            "truck_utilization": f"Truck Utilization: {truck_util}",
            "truck_distances": f"Truck Distances: {truck_dist}",
            "violations": f"Constraint Violations: {m['violations']}",
            "time": f"Execution Time: {m['execution_time']:.3f} s", #3 numbers after decimal(time needs to be specific)
            "evaluations": f"Function Evaluations: {m['function_evaluations']}",
        }
        for name, text in texts.items():
            self.labels[name].config(text=text)

    def _draw_chart(self):
        # Nemsa7 el chart el adeem w nersem el line men el awel.
        self.axes.clear()
        self.axes.plot(self.iterations, self.distances)
        self.axes.set_title("Convergence")
        self.axes.set_xlabel("Iteration")
        self.axes.set_ylabel("Best Total Distance")
        self.canvas.draw_idle()

    def reset(self):
        # Reset Button: nefaddy el queue, nemsa7 el no2at, w nerga3 el labels lel zero.
        while not self.update_queue.empty():
            self.update_queue.get_nowait()
        self.iterations.clear()
        self.distances.clear()
        for name, text in DEFAULT_TEXTS.items():
            self.labels[name].config(text=text)
        self._draw_chart()
