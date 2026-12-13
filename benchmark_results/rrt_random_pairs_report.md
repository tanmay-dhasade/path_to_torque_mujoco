# RRT-Connect random-pair benchmark

- Random start/goal pairs generated: 1000
- Pair seed: 7331; planner seed base: 7331
- Every start is sampled left of the obstacle and every goal right of it; q1 stays within ±0.15 rad so the direct edge intersects the obstacle.
- Each planner receives the exact same ordered pair list. Python/C++ use a 3,000 outer-iteration limit; OMPL uses a 0.1 s solve timeout per pair.
- Python and C++ use different RNG implementations. The per-pair seed values match, but their random streams and resulting paths differ.
- Times are planner-reported times summed over the requested prefix. Executable startup and dataset generation are excluded.

| Planner | Pairs | Successes | Total planning time | Median per pair | Median path length | Median validity samples |
|---|---:|---:|---:|---:|---:|---:|
| Python RRT-Connect | 10 | 10/10 | 0.2305 s | 25.870 ms | 4.571 rad | 1588 |
| Python RRT-Connect | 100 | 100/100 | 2.0429 s | 19.821 ms | 4.408 rad | 1376 |
| Python RRT-Connect | 1000 | 1000/1000 | 19.4955 s | 18.123 ms | 4.149 rad | 1269 |
| C++ RRT-Connect | 10 | 10/10 | 0.0008 s | 0.075 ms | 4.134 rad | 1250 |
| C++ RRT-Connect | 100 | 100/100 | 0.0088 s | 0.084 ms | 4.143 rad | 1319 |
| C++ RRT-Connect | 1000 | 1000/1000 | 0.0787 s | 0.070 ms | 4.111 rad | 1266 |
| OMPL RRT-Connect | 10 | 10/10 | 0.0013 s | 0.116 ms | 4.362 rad | 1032 |
| OMPL RRT-Connect | 100 | 100/100 | 0.0101 s | 0.086 ms | 4.189 rad | 816 |
| OMPL RRT-Connect | 1000 | 1000/1000 | 0.1157 s | 0.097 ms | 4.203 rad | 835 |

The planner success and path-length results use the same individual start/goal cases, but are not TOPPRA time-parameterized.

![RRT-Connect timing and success-rate scaling](rrt_random_pairs_comparison.png)
