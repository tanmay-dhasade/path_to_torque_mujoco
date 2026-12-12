# Trajectory benchmark report

- Path: deterministic 7-DOF joint path (8 waypoints).
- Repetitions: 7; velocity limit: 0.5 rad/s per joint; acceleration limit: 1.0 rad/s² per joint.
- Linear Python, Python TOPPRA, and C++ TOPPRA use the same path.
- OMPL RRT-Connect is a separate collision-aware planning benchmark, not a time parameterizer.

| Method | Median compute time | Trajectory duration |
|---|---:|---:|
| Linear Python | 0.088 ms | 2.757 s |
| TOPPRA Python | 23.972 ms | 5.699 s |
| TOPPRA C++ | 0.225 ms | 5.699 s |

## OMPL RRT-Connect planner baseline

- Status: success 7/7.
- Median planning time: 1.265 ms.
- Median path length: 3.857 rad in 7D; median states: 21.

Charts: `parameterizer_comparison.png` and `ompl_planning.png`.
