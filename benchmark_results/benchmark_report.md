# Trajectory benchmark report

- Path: deterministic 7-DOF joint path (8 waypoints).
- Repetitions: 7; velocity limit: 0.5 rad/s per joint; acceleration limit: 1.0 rad/s² per joint.
- Linear Python, Python TOPPRA, and C++ TOPPRA use the same path.
- Project Python/C++ RRT-Connect and OMPL use the same 7D bounds, start/goal, rectangular obstacle, 0.2 rad range, and 0.02 rad edge-check resolution.

| Method | Median compute time | Trajectory duration |
|---|---:|---:|
| Linear Python | 0.180 ms | 2.757 s |
| TOPPRA Python | 42.505 ms | 5.699 s |
| TOPPRA C++ | 0.363 ms | 5.699 s |

## RRT-Connect planner comparison

All planners solve the same synthetic configuration-space problem. Project Python and C++ use the same implementation strategy, 0.15 goal bias, 3,000 iteration cap, and edge checker. OMPL uses a 2 s solve timeout and matching range and validity-check resolution.

| Planner | Success | Median planning time | Median path length | Median states | Validity samples |
|---|---:|---:|---:|---:|---:|
| Project Python RRT-Connect | success 7/7 | 18.292 ms | 3.845 rad | 21 | 1269 |
| Project C++ RRT-Connect | success 7/7 | 0.098 ms | 3.797 rad | 20 | 1446 |
| OMPL RRT-Connect | success 7/7 | 1.212 ms | 3.837 rad | 21 | 1152 |

OMPL results are planner-only; they are not time parameterized. The three trajectory methods above use a separate shared joint path.

Charts: `parameterizer_comparison.png` and `rrt_connect_comparison.png`.
