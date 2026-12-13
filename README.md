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
- Project RRT-Connect is benchmarked directly against OMPL RRT-Connect on the
  same synthetic 7D obstacle problem. OMPL plans geometric paths; the planner
  comparison is separate from trajectory time parameterization.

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

The trajectory methods use a shared deterministic 7-DOF path. Both RRT-Connect
planners use the same 7D bounds, start and goal, rectangular obstacle, planner
range, and edge-check resolution. The seven-run sample measured:

| Method | Median compute/planning time | Other result |
|---|---:|---|
| Linear Python timing | 0.161 ms | 2.757 s trajectory; no acceleration constraint |
| Python TOPPRA | 29.197 ms | 5.699 s trajectory |
| C++ TOPPRA | 0.274 ms | 5.699 s trajectory |
| Project Python RRT-Connect | 16.684 ms | 7/7 success; 3.845 rad median path |
| OMPL RRT-Connect | 1.218 ms | 7/7 success; 3.837 rad median path |

OMPL was about 14 times faster on this synthetic planning case, with a similar
median path length. The project planner uses a goal bias and iteration cap;
OMPL uses its own connect strategy and a time limit, so this is an initial
implementation comparison rather than a fully controlled algorithm study.
These synthetic results are not a robot hardware performance claim.

![Runtime and trajectory duration comparison](benchmark_results/parameterizer_comparison.png)

![Project and OMPL RRT-Connect comparison](benchmark_results/rrt_connect_comparison.png)

The full [benchmark report](benchmark_results/benchmark_report.md) and
[machine-readable results](benchmark_results/benchmark_results.json) include
the run settings and measurements. Reproduce them with:

```bash
sudo apt install libompl-dev
python scripts/benchmark_trajectories.py --repeats 7
```

The script builds the C++ and OMPL executables and refreshes the report, CSV,
JSON, and chart files in `benchmark_results/`. The CSV and JSON include both
trajectory parameterization and planner measurements.

## Future scope

1. Compare both RRT-Connect planners on actual Panda scene start and goal pairs
   using the same MuJoCo collision checker.
2. Apply shared path simplification and TOPPRA to OMPL paths, measuring planner
   time, parameterization time, path length, trajectory duration, and success
   rate separately.
3. Improve the discretized TOPPRA implementation and compare it against a
   trusted reference on paths with sharp curvature and near-limit constraints.
4. Add repeatable benchmark datasets from actual Panda scene planning runs and
   expand the C++ implementation toward the full planning and execution stack.
5. Measure tracking error, collision-clearance behavior, and execution timing
   in MuJoCo before drawing conclusions about real-robot performance.
