"""Bidirectional RRT-Connect in a bounded Euclidean configuration space."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time

import numpy as np


Configuration = np.ndarray
EdgeValidator = Callable[[Configuration, Configuration], bool]


@dataclass(frozen=True)
class PlanResult:
    """Outcome and diagnostics from one RRT-Connect planning attempt."""

    status: str
    path: np.ndarray | None
    iterations: int
    planning_time: float
    optimization_time: float = 0.0


class _Tree:
    """Parent-linked tree rooted at one planning endpoint."""

    def __init__(self, root: Configuration):
        self.nodes = [root.copy()]
        self.parents: list[int | None] = [None]

    def nearest_index(self, target: Configuration) -> int:
        distances = np.linalg.norm(np.asarray(self.nodes) - target, axis=1)
        return int(np.argmin(distances))

    def add(self, configuration: Configuration, parent: int) -> int:
        self.nodes.append(configuration.copy())
        self.parents.append(parent)
        return len(self.nodes) - 1

    def path_to_root(self, node_index: int) -> list[Configuration]:
        path = []
        while node_index is not None:
            path.append(self.nodes[node_index])
            node_index = self.parents[node_index]
        return path


class RRTConnect:
    """Bidirectional RRT-Connect planner with edge-level validity checking.

    The planner is independent of MuJoCo. Supply an ``edge_free`` callback
    that validates the whole interpolated edge, such as
    ``PandaEnvironment.is_edge_collision_free``.
    """

    def __init__(
        self,
        bounds: Sequence[Sequence[float]],
        edge_free: EdgeValidator,
        *,
        step_size: float = 0.2,
        max_iterations: int = 3000,
        goal_bias: float = 0.15,
        seed: int | None = None,
    ):
        self.bounds = np.asarray(bounds, dtype=float)
        if (
            self.bounds.ndim != 2
            or self.bounds.shape[1] != 2
            or self.bounds.shape[0] == 0
            or not np.all(np.isfinite(self.bounds))
            or np.any(self.bounds[:, 0] >= self.bounds[:, 1])
        ):
            raise ValueError("bounds must contain finite [min, max] pairs")
        if not callable(edge_free):
            raise ValueError("edge_free must be a callable edge validator")
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if not isinstance(max_iterations, int) or max_iterations < 0:
            raise ValueError("max_iterations must be a non-negative integer")
        if not np.isfinite(goal_bias) or not 0.0 <= goal_bias <= 1.0:
            raise ValueError("goal_bias must be between zero and one")

        self.edge_free = edge_free
        self.step_size = float(step_size)
        self.max_iterations = max_iterations
        self.goal_bias = float(goal_bias)
        self.rng = np.random.default_rng(seed)

    def plan(self, start: Configuration, goal: Configuration) -> PlanResult:
        """Plan a collision-checked path from ``start`` to ``goal``.

        Returns a result with ``status`` equal to ``success``, ``invalid_start``,
        ``invalid_goal``, or ``max_iterations``. Successful paths include both
        endpoints.
        """
        started = time.perf_counter()
        start_q = np.asarray(start, dtype=float)
        goal_q = np.asarray(goal, dtype=float)
        if start_q.shape != (self.bounds.shape[0],) or not np.all(np.isfinite(start_q)):
            raise ValueError("start must be a finite configuration matching bounds")
        if goal_q.shape != start_q.shape or not np.all(np.isfinite(goal_q)):
            raise ValueError("goal must be a finite configuration matching start")
        if not self._within_bounds(start_q):
            return self._result("invalid_start", None, 0, started)
        if not self._within_bounds(goal_q):
            return self._result("invalid_goal", None, 0, started)
        if not self.edge_free(start_q, start_q):
            return self._result("invalid_start", None, 0, started)
        if not self.edge_free(goal_q, goal_q):
            return self._result("invalid_goal", None, 0, started)
        if np.allclose(start_q, goal_q, rtol=0.0, atol=1e-10):
            return self._result("success", np.asarray([start_q.copy()]), 0, started)
        if self.edge_free(start_q, goal_q):
            return self._result(
                "success", np.asarray([start_q.copy(), goal_q.copy()]), 0, started
            )

        start_tree = _Tree(start_q)
        goal_tree = _Tree(goal_q)
        first_is_start_tree = True

        for iteration in range(1, self.max_iterations + 1):
            if self.rng.random() < self.goal_bias:
                sample = goal_tree.nodes[0].copy()
            else:
                sample = self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1])

            extend_status, new_index = self._extend(start_tree, sample)
            if extend_status != "trapped":
                connect_status, connect_index = self._connect(
                    goal_tree, start_tree.nodes[new_index]
                )
                if connect_status == "reached":
                    path = self._join_paths(
                        start_tree,
                        new_index,
                        goal_tree,
                        connect_index,
                        first_is_start_tree,
                    )
                    return self._result("success", np.asarray(path), iteration, started)

            start_tree, goal_tree = goal_tree, start_tree
            first_is_start_tree = not first_is_start_tree

        return self._result("max_iterations", None, self.max_iterations, started)

    def _within_bounds(self, configuration: Configuration) -> bool:
        return bool(
            np.all(configuration >= self.bounds[:, 0])
            and np.all(configuration <= self.bounds[:, 1])
        )

    def _extend(
        self,
        tree: _Tree,
        target: Configuration,
    ) -> tuple[str, int | None]:
        nearest_index = tree.nearest_index(target)
        nearest = tree.nodes[nearest_index]
        direction = target - nearest
        distance = float(np.linalg.norm(direction))
        if distance <= 1e-10:
            return "reached", nearest_index

        candidate = (
            target.copy()
            if distance <= self.step_size
            else nearest + direction * (self.step_size / distance)
        )
        if not self._within_bounds(candidate) or not self.edge_free(nearest, candidate):
            return "trapped", None

        candidate_index = tree.add(candidate, nearest_index)
        status = "reached" if distance <= self.step_size else "advanced"
        return status, candidate_index

    def _connect(
        self,
        tree: _Tree,
        target: Configuration,
    ) -> tuple[str, int | None]:
        while True:
            status, node_index = self._extend(tree, target)
            if status != "advanced":
                return status, node_index

    @staticmethod
    def _join_paths(
        first_tree: _Tree,
        first_index: int,
        second_tree: _Tree,
        second_index: int,
        first_is_start_tree: bool,
    ) -> list[Configuration]:
        first_path = first_tree.path_to_root(first_index)[::-1]
        second_path = second_tree.path_to_root(second_index)[::-1]
        start_path, goal_path = (
            (first_path, second_path)
            if first_is_start_tree
            else (second_path, first_path)
        )
        if np.allclose(start_path[-1], goal_path[-1], rtol=0.0, atol=1e-10):
            return start_path + goal_path[-2::-1]
        return start_path + goal_path[::-1]

    @staticmethod
    def _result(
        status: str,
        path: np.ndarray | None,
        iterations: int,
        started: float,
    ) -> PlanResult:
        return PlanResult(status, path, iterations, time.perf_counter() - started)
