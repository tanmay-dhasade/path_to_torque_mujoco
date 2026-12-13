# Path to Torque MuJoCo

Motion planning and time-parameterized trajectory generation for a Franka
Panda in MuJoCo. The project currently has a working Python planning and
execution loop, project-owned Python and C++ TOPPRA implementations, and a
benchmark suite with an OMPL RRT-Connect planning baseline.

# Demo

![Looping MuJoCo Panda planning demo](media/panda_planning_demo.gif)

[Open the full-resolution screencast](https://github.com/user-attachments/assets/5d06dd93-47e5-4b6a-b222-93b29ac7978b)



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
- C++ TOPPRA and the project RRT-Connect are implemented as standalone C++17
  libraries with benchmark executables. C++ TOPPRA matches the Python duration
  on the shared path; C++ RRT-Connect ports the project's sampling and connect
  strategy.
- Project Python/C++ RRT-Connect are benchmarked against OMPL RRT-Connect on
  the same synthetic 7D obstacle problem. OMPL plans geometric paths; planner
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

The trajectory methods use a shared deterministic 7-DOF path. The fixed-pair
planner comparison gives all three RRT-Connect implementations the same 7D
bounds, start and goal, rectangular obstacle, planner range, and edge-check
resolution. The seven-run sample measured:

| Method | Median compute/planning time | Other result |
|---|---:|---|
| Linear Python timing | 0.180 ms | 2.757 s trajectory; no acceleration constraint |
| Python TOPPRA | 42.505 ms | 5.699 s trajectory |
| C++ TOPPRA | 0.363 ms | 5.699 s trajectory |
| Project Python RRT-Connect | 18.292 ms | 7/7 success; 3.845 rad median path |
| Project C++ RRT-Connect | 0.098 ms | 7/7 success; 3.797 rad median path |
| OMPL RRT-Connect | 1.212 ms | 7/7 success; 3.837 rad median path |

The C++ port was about 186 times faster than the Python implementation on this
run, with the same median planner iteration count and similar path length. It
was about 12 times faster than OMPL; Python was about 15 times slower than
OMPL. The planners use the same seeds and settings, but Python and C++ use
different random number generators and therefore explore different paths. The
project planners use a goal bias and iteration cap; OMPL uses its own connect
strategy and a time limit, so this is an initial implementation comparison
rather than a fully controlled algorithm study. Validity-sample counts and the
full configuration are in the report.
These synthetic results are not a robot hardware performance claim.

### Random start/goal pair scaling

I also generated 1,000 random start/goal pairs on opposite sides of the
obstacle. Each direct start-to-goal segment intersects the obstacle. All three
planners received the same ordered pairs, and all solved every pair at the
10-, 100-, and 1,000-pair checkpoints.

| Problems | Python total planning time | C++ total planning time | OMPL total planning time |
|---:|---:|---:|---:|
| 10 | 0.231 s | 0.00085 s | 0.00127 s |
| 100 | 2.043 s | 0.00881 s | 0.01015 s |
| 1,000 | 19.495 s | 0.07871 s | 0.11568 s |

These totals sum each planner’s internal planning times; dataset generation and
executable startup are excluded. Python and C++ use a 3,000-iteration cap,
while OMPL has a 0.1 s limit per pair. This benchmark is synthetic; the next
step is to compare on random Panda configurations with the MuJoCo collision
checker.

![Random-pair RRT-Connect scaling](benchmark_results/rrt_random_pairs_comparison.png)

The [random-pair report](benchmark_results/rrt_random_pairs_report.md) includes
per-pair summaries, validity checks, and raw results. Reproduce it with:

```bash
python scripts/benchmark_rrt_random_pairs.py --counts 10 100 1000
```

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

1. Compare all three RRT-Connect implementations on actual Panda scene start and goal pairs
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
