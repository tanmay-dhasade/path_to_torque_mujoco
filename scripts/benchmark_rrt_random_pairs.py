"""Compare Python, C++, and OMPL RRT-Connect on random start/goal pairs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark_trajectories import CPP_DIR, ROOT, _cmake, _planning_edge_is_free
from panda_planning import RRTConnect


def _random_pairs(count: int, seed: int) -> np.ndarray:
    """Make random valid endpoints on opposite sides of the fixed obstacle."""
    rng = np.random.default_rng(seed)
    pairs = np.empty((count, 14), dtype=float)
    for index in range(count):
        start = rng.uniform(-0.6, 0.6, size=7)
        goal = rng.uniform(-0.6, 0.6, size=7)
        start[0] = rng.uniform(-0.95, -0.3)
        goal[0] = rng.uniform(0.3, 0.95)
        start[1] = rng.uniform(-0.15, 0.15)
        goal[1] = rng.uniform(-0.15, 0.15)
        pairs[index] = np.concatenate((start, goal))
    return pairs


def _python_runs(pairs: np.ndarray, seed: int) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    bounds = np.tile(np.array([[-1.0, 1.0]]), (7, 1))
    for index, pair in enumerate(pairs):
        start, goal = pair[:7], pair[7:]
        validity_samples = [0]

        def edge_free(a: np.ndarray, b: np.ndarray) -> bool:
            return _planning_edge_is_free(a, b, validity_samples)

        planner = RRTConnect(
            bounds,
            edge_free,
            step_size=0.2,
            max_iterations=3000,
            goal_bias=0.15,
            seed=seed + index,
        )
        result = planner.plan(start, goal)
        path_length = None
        path_states = 0
        if result.status == "success" and result.path is not None:
            if not np.allclose(result.path[0], start) or not np.allclose(result.path[-1], goal):
                raise RuntimeError(f"Python RRT returned wrong endpoints for pair {index}")
            if any(
                not _planning_edge_is_free(a, b)
                for a, b in zip(result.path, result.path[1:])
            ):
                raise RuntimeError(f"Python RRT returned an invalid edge for pair {index}")
            path_length = float(np.linalg.norm(np.diff(result.path, axis=0), axis=1).sum())
            path_states = len(result.path)
        results.append({
            "success": result.status == "success",
            "planning_time_seconds": result.planning_time,
            "path_length": path_length,
            "path_states": path_states,
            "iterations": result.iterations,
            "validity_samples": validity_samples[0],
        })
    return results


def _read_batch_output(output: str, *, ompl: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in output.splitlines():
        fields = line.split(",")
        if fields[0] not in {"success", "failed"}:
            continue
        if ompl:
            status, elapsed, length, states, checks = fields
            iterations = None
        else:
            status, elapsed, length, states, iterations, checks = fields
        rows.append({
            "success": status == "success",
            "planning_time_seconds": float(elapsed),
            "path_length": float(length) if status == "success" else None,
            "path_states": int(states),
            "iterations": int(iterations) if iterations is not None else None,
            "validity_samples": int(checks),
        })
    return rows


def _summarize(results: list[dict[str, object]], count: int) -> dict[str, object]:
    selected = results[:count]
    times = [float(result["planning_time_seconds"]) for result in selected]
    successful = [result for result in selected if result["success"]]
    lengths = [float(result["path_length"]) for result in successful]
    checks = [int(result["validity_samples"]) for result in selected]
    return {
        "problems": count,
        "successes": len(successful),
        "success_rate": len(successful) / count,
        "total_planning_time_seconds": float(sum(times)),
        "median_planning_time_seconds": float(statistics.median(times)),
        "mean_planning_time_seconds": float(statistics.mean(times)),
        "median_path_length": float(statistics.median(lengths)) if lengths else None,
        "median_validity_samples": float(statistics.median(checks)),
    }


def _build(build_dir: Path) -> tuple[Path, Path, Path | None]:
    cmake = _cmake()
    subprocess.run(
        [cmake, "-S", str(CPP_DIR), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run([cmake, "--build", str(build_dir), "-j2"], check=True)
    suffix = ".exe" if __import__("sys").platform == "win32" else ""
    cpp_rrt = build_dir / f"rrt_connect_random_batch{suffix}"
    ompl_rrt = build_dir / f"ompl_rrt_random_batch{suffix}"
    if not cpp_rrt.exists():
        raise RuntimeError(f"C++ batch planner was not built: {cpp_rrt}")
    return cpp_rrt, ompl_rrt if ompl_rrt.exists() else None, build_dir


def _write_results(output_dir: Path, document: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rrt_random_pairs_results.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8"
    )

    records = document["summary"]
    with (output_dir / "rrt_random_pairs_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([
            "planner", "problems", "successes", "success_rate",
            "total_planning_time_seconds", "median_planning_time_seconds",
            "mean_planning_time_seconds", "median_path_length_rad",
            "median_validity_samples",
        ])
        for planner, summaries in records.items():
            for result in summaries:
                writer.writerow([
                    planner,
                    result["problems"],
                    result["successes"],
                    result["success_rate"],
                    result["total_planning_time_seconds"],
                    result["median_planning_time_seconds"],
                    result["mean_planning_time_seconds"],
                    result["median_path_length"],
                    result["median_validity_samples"],
                ])

    planner_names = list(records)
    counts = [summary["problems"] for summary in next(iter(records.values()))]
    colors = {"Python RRT-Connect": "#5470c6", "C++ RRT-Connect": "#fac858", "OMPL RRT-Connect": "#ee6666"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for planner in planner_names:
        summaries = records[planner]
        color = colors[planner]
        axes[0].plot(
            counts,
            [item["total_planning_time_seconds"] for item in summaries],
            marker="o", label=planner, color=color,
        )
        axes[1].plot(
            counts,
            [item["median_planning_time_seconds"] * 1e3 for item in summaries],
            marker="o", label=planner, color=color,
        )
        axes[2].plot(
            counts,
            [item["success_rate"] * 100.0 for item in summaries],
            marker="o", label=planner, color=color,
        )
    axes[0].set_ylabel("Total planning time (s)")
    axes[0].set_title("Accumulated planner time (log scale)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Median time per problem (ms)")
    axes[1].set_title("Per-problem latency (log scale)")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Successful plans (%)")
    axes[2].set_title("Success rate")
    axes[2].set_ylim(0.0, 105.0)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(counts, labels=[str(count) for count in counts])
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("RRT-Connect on shared random start/goal pairs")
    fig.tight_layout()
    fig.savefig(output_dir / "rrt_random_pairs_comparison.png", dpi=180)
    plt.close(fig)

    lines = [
        "# RRT-Connect random-pair benchmark",
        "",
        f"- Random start/goal pairs generated: {document['pair_count']}",
        f"- Pair seed: {document['seed']}; planner seed base: {document['seed']}",
        "- Every start is sampled left of the obstacle and every goal right of it; q1 stays within ±0.15 rad so the direct edge intersects the obstacle.",
        "- Each planner receives the exact same ordered pair list. Python/C++ use a 3,000 outer-iteration limit; OMPL uses a 0.1 s solve timeout per pair.",
        "- Python and C++ use different RNG implementations. The per-pair seed values match, but their random streams and resulting paths differ.",
        "- Times are planner-reported times summed over the requested prefix. Executable startup and dataset generation are excluded.",
        "",
        "| Planner | Pairs | Successes | Total planning time | Median per pair | Median path length | Median validity samples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for planner, summaries in records.items():
        for summary in summaries:
            length = "—" if summary["median_path_length"] is None else f"{summary['median_path_length']:.3f} rad"
            lines.append(
                f"| {planner} | {summary['problems']} | {summary['successes']}/{summary['problems']} | "
                f"{summary['total_planning_time_seconds']:.4f} s | "
                f"{summary['median_planning_time_seconds'] * 1e3:.3f} ms | "
                f"{length} | {summary['median_validity_samples']:.0f} |"
            )
    lines.extend([
        "",
        "The planner success and path-length results use the same individual start/goal cases, but are not TOPPRA time-parameterized.",
        "",
        "![RRT-Connect timing and success-rate scaling](rrt_random_pairs_comparison.png)",
    ])
    (output_dir / "rrt_random_pairs_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[10, 100, 1000])
    parser.add_argument("--seed", type=int, default=7331)
    parser.add_argument("--ompl-timeout", type=float, default=0.1)
    parser.add_argument("--build-dir", type=Path, default=CPP_DIR / "build")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmark_results")
    args = parser.parse_args()
    if any(count <= 0 for count in args.counts) or args.ompl_timeout <= 0:
        parser.error("counts and OMPL timeout must be positive")
    counts = sorted(set(args.counts))
    pairs = _random_pairs(max(counts), args.seed)
    cpp_rrt, ompl_rrt, _ = _build(args.build_dir)

    python_started = time.perf_counter()
    python_results = _python_runs(pairs, args.seed)
    python_wall = time.perf_counter() - python_started
    with tempfile.TemporaryDirectory(prefix="rrt_random_pairs_") as temporary:
        pairs_file = Path(temporary) / "pairs.csv"
        np.savetxt(pairs_file, pairs, delimiter=",", fmt="%.17g")
        cpp_output = subprocess.run(
            [str(cpp_rrt), str(pairs_file), str(args.seed)],
            capture_output=True, text=True, check=True,
        ).stdout
        cpp_results = _read_batch_output(cpp_output, ompl=False)
        if ompl_rrt is not None:
            ompl_output = subprocess.run(
                [str(ompl_rrt), str(pairs_file), str(args.seed), str(args.ompl_timeout)],
                capture_output=True, text=True, check=True,
            ).stdout
            ompl_results = _read_batch_output(ompl_output, ompl=True)
        else:
            ompl_results = []
    if len(python_results) != len(pairs) or len(cpp_results) != len(pairs):
        raise RuntimeError("Python or C++ planner did not return one result per pair")
    if ompl_rrt is not None and len(ompl_results) != len(pairs):
        raise RuntimeError("OMPL did not return one result per pair")

    all_results = {
        "Python RRT-Connect": python_results,
        "C++ RRT-Connect": cpp_results,
    }
    if ompl_rrt is not None:
        all_results["OMPL RRT-Connect"] = ompl_results
    summaries = {
        planner: [_summarize(results, count) for count in counts]
        for planner, results in all_results.items()
    }
    document = {
        "seed": args.seed,
        "pair_count": len(pairs),
        "counts": counts,
        "python_wall_time_seconds_including_validation": python_wall,
        "python_iteration_cap": 3000,
        "cpp_iteration_cap": 3000,
        "ompl_timeout_seconds_per_pair": args.ompl_timeout,
        "summary": summaries,
        "raw_results": all_results,
    }
    _write_results(args.output_dir, document)
    print(json.dumps({"summary": summaries, "python_wall_seconds": python_wall}, indent=2))
    print(f"\nRandom-pair report and charts written to {args.output_dir}")


if __name__ == "__main__":
    main()
