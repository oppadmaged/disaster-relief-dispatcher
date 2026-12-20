# Disaster Relief Aid Truck Dispatcher

A Python desktop app for planning relief deliveries from a depot to affected villages across a damaged road network. The objective is to visit every village, respect truck capacities, use available roads, and reduce total fleet distance.

## What it does

- Generates reproducible random scenarios or lets you create, load, and save scenarios as JSON.
- Shows the depot, village population and demand, road conditions, and truck routes on a map.
- Runs Simulated Annealing, Tabu Search, Hill Climbing, or a Genetic Algorithm.
- Compares all four algorithms on the same scenario and displays route progress and performance metrics.

## Run

Developed and tested with Python 3.12 and Tkinter.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

On Debian or Ubuntu, install `python3-venv` and `python3-tk` if they are not already available.

Generate or load a scenario, choose an algorithm, then select **Run Algorithm**. Use **Run Comparison** to compare all four algorithms on that same scenario.

## Benchmark

Run the 30-scenario comparison benchmark (saves `results/benchmarks/benchmark.json` and charts in `results/charts/`), then compute paired ranks and sign-test statistics (`results/benchmarks/statistics.json`):

```bash
python benchmark.py
python analyze_results.py
```

The benchmark runs all four algorithms on seeds 1–30 with 10 villages, 4 trucks (capacity 100), a 5,000-evaluation budget, and Simulated Annealing tuned to `initial_temp=100.0`, `cooling_rate=0.999`.

## Tests

```bash
python -m unittest discover -s tests
```
