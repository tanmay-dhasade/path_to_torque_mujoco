# Path to Torque MuJoCo

Motion planning and time-parameterized trajectory generation for a Franka
Panda in MuJoCo. The project currently has a working Python planning and
execution loop, project-owned Python and C++ TOPPRA implementations, and a
benchmark suite with an OMPL RRT-Connect planning baseline.

## Current project state

- A MuJoCo Panda scene has two work sites and a collision-enabled obstacle
  between them. Grasp targets are sampled at runtime and visualized.
- Damped least-squares IK generates joint goals. MuJoCo geometry-distance
  checks reject invalid goals and validate RRT-Connect edges against robot and
  scene collisions.
- A collision-checked path optimizer shortens RRT paths and blends corners.
- Python TOPPRA computes a discretized joint velocity and acceleration
  constrained speed profile and drives the simulated robot between alternating
  sites. The parameterizer is implemented in this project without the external
  TOPPRA package.
- C++ TOPPRA is implemented as a standalone C++17 library with a command-line
  benchmark executable. Its benchmarked trajectory duration matches the Python
  result on the shared input path.
- OMPL RRT-Connect is included as a separate planning baseline. OMPL plans and
  simplifies geometric paths; it does not provide the same time parameterization
  operation as TOPPRA.

See [the problem definition](docs/PROBLEM_DEFINITION.md) for the system
boundary, task cycle, assumptions, and success criteria. The
[environment guide](docs/ENVIRONMENT.md) covers setup, controls, and the scene.

## Run the MuJoCo scene

Install the Python project and launch the viewer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/scene.py
```

Press Enter to sample a target and start planning. The session alternates
between the two work sites after each successful arrival. Close the viewer to
stop the simulation.

Run the project checks with:

```bash
python -m unittest discover -s tests -v
```

## Benchmark results

The current benchmark uses a deterministic 7-DOF joint path for linear Python
timing and Python/C++ TOPPRA, and a separate fixed 7D obstacle planning problem
for OMPL. OMPL planning time is reported separately because it measures path
search rather than trajectory parameterization.

On the current seven-run sample, Python TOPPRA took 23.972 ms and C++ TOPPRA
took 0.225 ms median compute time. Both produced a 5.699 s trajectory under the
same joint limits. Linear timing took 0.088 ms and produced a 2.757 s path; it
does not enforce acceleration limits. OMPL RRT-Connect solved all seven trials
with a median planning time of 1.265 ms. These are initial synthetic benchmark
results, not a robot hardware performance claim.

![Runtime and trajectory duration comparison](benchmark_results/parameterizer_comparison.png)

![OMPL planning baseline](benchmark_results/ompl_planning.png)

The full [benchmark report](benchmark_results/benchmark_report.md) and
[machine-readable results](benchmark_results/benchmark_results.json) include
the run settings and measurements. Reproduce them with:

```bash
sudo apt install libompl-dev
python scripts/benchmark_trajectories.py --repeats 7
```

The script builds the C++ and OMPL executables and refreshes the report, CSV,
JSON, and chart files in `benchmark_results/`.

## Future scope

1. Use OMPL to generate paths for the Panda scene with the same state space,
   collision checker, start and goal pairs as the project RRT-Connect planner.
2. Apply shared path simplification and TOPPRA to OMPL paths, measuring planner
   time, parameterization time, path length, trajectory duration, and success
   rate separately.
3. Improve the discretized TOPPRA implementation and compare it against a
   trusted reference on paths with sharp curvature and near-limit constraints.
4. Add repeatable benchmark datasets from actual Panda scene planning runs and
   expand the C++ implementation toward the full planning and execution stack.
5. Measure tracking error, collision-clearance behavior, and execution timing
   in MuJoCo before drawing conclusions about real-robot performance.
