# Trajectory benchmark report

- Path: deterministic 7-DOF joint path (8 waypoints).
- Repetitions: 7; velocity limit: 0.5 rad/s per joint; acceleration limit: 1.0 rad/s² per joint.
- Linear Python, Python TOPPRA, and C++ TOPPRA use the same path.
- Project RRT-Connect and OMPL RRT-Connect use the same 7D bounds, start/goal, rectangular obstacle, 0.2 rad range, and 0.02 rad edge-check resolution.

| Method | Median compute time | Trajectory duration |
|---|---:|---:|
| Linear Python | 0.161 ms | 2.757 s |
| TOPPRA Python | 29.197 ms | 5.699 s |
| TOPPRA C++ | 0.274 ms | 5.699 s |

## RRT-Connect planner comparison

Both planners solve the same synthetic configuration-space problem. The project planner uses a 0.15 goal bias and a 3,000 iteration cap; OMPL uses a 2 s solve timeout and matching range and validity-check resolution.

| Planner | Success | Median planning time | Median path length | Median path states |
|---|---:|---:|---:|---:|
| Project Python RRT-Connect | success 7/7 | 16.684 ms | 3.845 rad | 21 |
| OMPL RRT-Connect | success 7/7 | 1.218 ms | 3.837 rad | 21 |

OMPL results are planner-only; they are not time parameterized. The three trajectory methods above use a separate shared joint path.

Charts: `parameterizer_comparison.png` and `rrt_connect_comparison.png`.
