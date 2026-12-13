"""Benchmark linear timing, Python/C++ TOPPRA, and the OMPL planner baseline."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from panda_planning import LinearJointTrajectory, RRTConnect, TOPPRA


ROOT = Path(__file__).resolve().parents[1]
CPP_DIR = ROOT / "cpp"
PLANNING_BOUNDS = np.tile(np.array([[-1.0, 1.0]]), (7, 1))
PLANNING_START = np.array([-0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
PLANNING_GOAL = np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
PLANNING_STEP_SIZE = 0.2
PLANNING_EDGE_RESOLUTION = 0.02


def _cmake() -> str:
    """Find a working CMake binary, skipping broken Python shims."""
    candidates = [shutil.which("cmake"), "/usr/bin/cmake"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            result = subprocess.run(
                [candidate, "--version"], capture_output=True, text=True
            )
            if result.returncode == 0:
                return candidate
    raise RuntimeError("CMake is required to build the C++ benchmark")


def _make_path(seed: int) -> np.ndarray:
    """Create one deterministic 7-DOF path shared by all parameterizers."""
    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, 0.13, size=(7, 7))
    path = np.vstack((np.zeros(7), np.cumsum(increments, axis=0)))
    return path


def _write_path(path: np.ndarray, destination: Path) -> None:
    np.savetxt(destination, path, delimiter=",", fmt="%.17g")


def _benchmark_python(path: np.ndarray, repeats: int) -> dict[str, float]:
    velocity = np.full(7, 0.5)
    acceleration = np.full(7, 1.0)
    linear_times: list[float] = []
    linear_durations: list[float] = []
    toppra_times: list[float] = []
    toppra_durations: list[float] = []
    linear_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

    for _ in range(repeats):
        started = time.perf_counter()
        linear = LinearJointTrajectory.from_path(path, velocity)
        linear_times.append(time.perf_counter() - started)
        linear_durations.append(linear.duration)

        parameterizer = TOPPRA(velocity, acceleration, max_path_step=0.04)
        started = time.perf_counter()
        trajectory = parameterizer.parameterize(path)
        toppra_times.append(time.perf_counter() - started)
        toppra_durations.append(trajectory.duration)

    return {
        "linear_time": statistics.median(linear_times),
        "linear_duration": statistics.median(linear_durations),
        "python_toppra_time": statistics.median(toppra_times),
        "python_toppra_duration": statistics.median(toppra_durations),
        "path_length": linear_length,
    }


def _build(build_dir: Path) -> tuple[Path, Path | None]:
    cmake = _cmake()
    subprocess.run(
        [cmake, "-S", str(CPP_DIR), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run([cmake, "--build", str(build_dir), "-j2"], check=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    toppra = build_dir / f"toppra_bench{suffix}"
    ompl = build_dir / f"ompl_rrt_bench{suffix}"
    if not toppra.exists():
        raise RuntimeError(f"C++ TOPPRA benchmark was not built: {toppra}")
    return toppra, ompl if ompl.exists() else None


def _benchmark_cpp(executable: Path, path: np.ndarray, repeats: int) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="panda_benchmark_") as temporary:
        csv_path = Path(temporary) / "path.csv"
        _write_path(path, csv_path)
        times: list[float] = []
        durations: list[float] = []
        count = 0
        for _ in range(repeats):
            output = subprocess.run(
                [str(executable), str(csv_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            duration, elapsed, count = output.split(",")
            durations.append(float(duration))
            times.append(float(elapsed))
    return {
        "cpp_toppra_time": statistics.median(times),
        "cpp_toppra_duration": statistics.median(durations),
        "cpp_grid_points": float(count),
    }


def _planning_state_is_free(configuration: np.ndarray) -> bool:
    """Shared synthetic 7D rectangular obstacle used by both planners."""
    inside_obstacle = (
        -0.15 < configuration[0] < 0.15
        and -0.3 < configuration[1] < 0.3
    )
    return bool(np.all(configuration >= -1.0) and np.all(configuration <= 1.0) and not inside_obstacle)


def _planning_edge_is_free(start: np.ndarray, goal: np.ndarray) -> bool:
    """Check an interpolated edge at the configured maximum joint-space step."""
    distance = float(np.linalg.norm(goal - start))
    steps = max(1, int(np.ceil(distance / PLANNING_EDGE_RESOLUTION)))
    for fraction in np.linspace(0.0, 1.0, steps + 1):
        if not _planning_state_is_free(start + fraction * (goal - start)):
            return False
    return True


def _benchmark_python_rrt(repeats: int, seed: int) -> dict[str, object]:
    """Run project RRT-Connect on the identical synthetic problem as OMPL."""
    times: list[float] = []
    lengths: list[float] = []
    waypoints: list[int] = []
    successes = 0
    for repeat in range(repeats):
        planner = RRTConnect(
            PLANNING_BOUNDS,
            _planning_edge_is_free,
            step_size=PLANNING_STEP_SIZE,
            max_iterations=3000,
            goal_bias=0.15,
            seed=seed + repeat,
        )
        result = planner.plan(PLANNING_START, PLANNING_GOAL)
        times.append(result.planning_time)
        if result.status == "success" and result.path is not None:
            successes += 1
            waypoints.append(len(result.path))
            lengths.append(float(np.linalg.norm(np.diff(result.path, axis=0), axis=1).sum()))
        else:
            waypoints.append(0)
            lengths.append(float("nan"))
    successful_lengths = [length for length in lengths if np.isfinite(length)]
    successful_waypoints = [count for count in waypoints if count > 0]
    return {
        "status": f"success {successes}/{repeats}",
        "planning_time": statistics.median(times),
        "path_length": statistics.median(successful_lengths) if successful_lengths else None,
        "waypoints": statistics.median(successful_waypoints) if successful_waypoints else None,
        "step_size": PLANNING_STEP_SIZE,
        "edge_resolution": PLANNING_EDGE_RESOLUTION,
        "goal_bias": 0.15,
        "max_iterations": 3000,
    }


def _benchmark_ompl(
    executable: Path | None, repeats: int, timeout: float, seed: int
) -> dict[str, object]:
    if executable is None:
        return {"status": "unavailable: OMPL not detected during CMake configure"}
    times: list[float] = []
    lengths: list[float] = []
    states: list[int] = []
    successes = 0
    for repeat in range(repeats):
        output = subprocess.run(
            [str(executable), str(timeout), str(seed + repeat)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status, elapsed, count, length = output.splitlines()[-1].split(",")
        successes += status == "success"
        times.append(float(elapsed))
        states.append(int(count))
        lengths.append(float(length))
    return {
        "status": f"success {successes}/{repeats}",
        "ompl_planning_time": statistics.median(times),
        "ompl_path_length": statistics.median(lengths),
        "ompl_states": statistics.median(states),
    }


def _write_report(output_dir: Path, measurements: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(measurements, indent=2) + "\n", encoding="utf-8"
    )

    parameterizers = [
        ("Linear Python", measurements.get("linear_time"), measurements.get("linear_duration")),
        ("TOPPRA Python", measurements.get("python_toppra_time"), measurements.get("python_toppra_duration")),
        ("TOPPRA C++", measurements.get("cpp_toppra_time"), measurements.get("cpp_toppra_duration")),
    ]
    with (output_dir / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([
            "method",
            "median_compute_seconds",
            "trajectory_duration_seconds",
            "successes",
            "trials",
            "median_path_length_rad",
            "median_path_states",
        ])
        for row in parameterizers:
            writer.writerow([*row, "", "", "", ""])
        project_rrt = measurements["project_rrt"]
        writer.writerow([
            "Project Python RRT-Connect",
            project_rrt["planning_time"],
            "",
            project_rrt["status"],
            measurements["repeats"],
            project_rrt["path_length"],
            project_rrt["waypoints"],
        ])
        ompl_metrics = measurements["ompl"]
        writer.writerow([
            "OMPL RRT-Connect",
            ompl_metrics.get("ompl_planning_time", ""),
            "",
            ompl_metrics.get("status", "unavailable"),
            measurements["repeats"],
            ompl_metrics.get("ompl_path_length", ""),
            ompl_metrics.get("ompl_states", ""),
        ])

    labels = [row[0] for row in parameterizers]
    compute = [float(row[1]) * 1e3 for row in parameterizers]
    durations = [float(row[2]) for row in parameterizers]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = ["#5470c6", "#91cc75", "#fac858"]
    axes[0].bar(labels, compute, color=colors)
    axes[0].set_ylabel("Median computation time (ms)")
    axes[0].set_yscale("log")
    axes[0].set_title("Trajectory parameterization runtime")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(labels, durations, color=colors)
    axes[1].set_ylabel("Trajectory duration (s)")
    axes[1].set_title("Duration for the same joint path")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "parameterizer_comparison.png", dpi=180)
    plt.close(fig)

    ompl_status = measurements["ompl"].get("status", "unknown")  # type: ignore[union-attr]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    if "ompl_planning_time" in measurements["ompl"]:  # type: ignore[operator]
        ompl = measurements["ompl"]  # type: ignore[assignment]
        project_rrt = measurements["project_rrt"]  # type: ignore[assignment]
        axes[0].bar(
            ["Project Python", "OMPL"],
            [float(project_rrt["planning_time"]) * 1e3, float(ompl["ompl_planning_time"]) * 1e3],
            color=["#5470c6", "#ee6666"],
        )
        axes[0].set_ylabel("Median planning time (ms, log scale)")
        axes[0].set_yscale("log")
        axes[0].set_title("Planning time")
        axes[0].grid(axis="y", alpha=0.25)
        axes[1].bar(
            ["Project Python", "OMPL"],
            [float(project_rrt["path_length"]), float(ompl["ompl_path_length"])],
            color=["#5470c6", "#ee6666"],
        )
        axes[1].set_ylabel("Median path length (rad in 7D)")
        axes[1].set_title("Path length")
        axes[1].grid(axis="y", alpha=0.25)
    else:
        for axis in axes:
            axis.axis("off")
        axes[0].text(0.5, 0.6, "OMPL benchmark unavailable", ha="center", fontsize=13)
        axes[0].text(0.5, 0.43, str(ompl_status), ha="center", wrap=True)
    fig.suptitle("RRT-Connect on the same 7D obstacle problem")
    fig.tight_layout()
    fig.savefig(output_dir / "rrt_connect_comparison.png", dpi=180)
    plt.close(fig)

    lines = [
        "# Trajectory benchmark report",
        "",
        f"- Path: deterministic 7-DOF joint path ({measurements['path_waypoints']} waypoints).",
        f"- Repetitions: {measurements['repeats']}; velocity limit: 0.5 rad/s per joint; acceleration limit: 1.0 rad/s² per joint.",
        "- Linear Python, Python TOPPRA, and C++ TOPPRA use the same path.",
        "- Project RRT-Connect and OMPL RRT-Connect use the same 7D bounds, start/goal, rectangular obstacle, 0.2 rad range, and 0.02 rad edge-check resolution.",
        "",
        "| Method | Median compute time | Trajectory duration |",
        "|---|---:|---:|",
    ]
    for name, runtime, duration in parameterizers:
        lines.append(f"| {name} | {float(runtime) * 1e3:.3f} ms | {float(duration):.3f} s |")
    lines.extend(["", "## RRT-Connect planner comparison", ""])
    project_rrt = measurements["project_rrt"]
    lines.extend([
        "Both planners solve the same synthetic configuration-space problem. The project planner uses a 0.15 goal bias and a 3,000 iteration cap; OMPL uses a 2 s solve timeout and matching range and validity-check resolution.",
        "",
        "| Planner | Success | Median planning time | Median path length | Median path states |",
        "|---|---:|---:|---:|---:|",
        f"| Project Python RRT-Connect | {project_rrt['status']} | {float(project_rrt['planning_time']) * 1e3:.3f} ms | {float(project_rrt['path_length']):.3f} rad | {int(project_rrt['waypoints'])} |",
    ])
    ompl = measurements["ompl"]
    if "ompl_planning_time" in ompl:  # type: ignore[operator]
        lines.append(f"| OMPL RRT-Connect | {ompl_status} | {float(ompl['ompl_planning_time']) * 1e3:.3f} ms | {float(ompl['ompl_path_length']):.3f} rad | {int(ompl['ompl_states'])} |")  # type: ignore[index]
    else:
        lines.append(f"| OMPL RRT-Connect | {ompl_status} | — | — | — |")
    lines.extend(["", "OMPL results are planner-only; they are not time parameterized. The three trajectory methods above use a separate shared joint path."])
    lines.extend(["", "Charts: `parameterizer_comparison.png` and `rrt_connect_comparison.png`."])
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ompl-timeout", type=float, default=2.0)
    parser.add_argument("--build-dir", type=Path, default=CPP_DIR / "build")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmark_results")
    args = parser.parse_args()
    if args.repeats <= 0 or args.ompl_timeout <= 0:
        parser.error("--repeats and --ompl-timeout must be positive")

    path = _make_path(args.seed)
    toppra_cpp, ompl_executable = _build(args.build_dir)
    measurements: dict[str, object] = {
        "seed": args.seed,
        "repeats": args.repeats,
        "path_waypoints": len(path),
        "path_dimension": int(path.shape[1]),
        "joint_velocity_limit": 0.5,
        "joint_acceleration_limit": 1.0,
        **_benchmark_python(path, args.repeats),
        **_benchmark_cpp(toppra_cpp, path, args.repeats),
        "project_rrt": _benchmark_python_rrt(args.repeats, args.seed),
    }
    measurements["ompl"] = _benchmark_ompl(
        ompl_executable, args.repeats, args.ompl_timeout, args.seed
    )
    _write_report(args.output_dir, measurements)
    print(json.dumps(measurements, indent=2))
    print(f"\nReport and charts written to {args.output_dir}")


if __name__ == "__main__":
    main()
