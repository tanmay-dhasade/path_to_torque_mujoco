"""Collision-checked shortcutting and corner blending for joint-space paths."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from panda_planning.rrt_connect import EdgeValidator


class PathOptimizer:
    """Shorten RRT paths and round their corners while validating every edge."""

    def __init__(
        self,
        edge_free: EdgeValidator,
        *,
        shortcut_attempts: int = 200,
        blend_fraction: float = 0.2,
        blend_resolution: float = 0.04,
        seed: int | None = None,
    ):
        if not callable(edge_free):
            raise ValueError("edge_free must be a callable edge validator")
        if not isinstance(shortcut_attempts, int) or shortcut_attempts < 0:
            raise ValueError("shortcut_attempts must be a non-negative integer")
        if not np.isfinite(blend_fraction) or not 0.0 < blend_fraction <= 0.25:
            raise ValueError("blend_fraction must be in (0, 0.25]")
        if not np.isfinite(blend_resolution) or blend_resolution <= 0:
            raise ValueError("blend_resolution must be finite and positive")

        self.edge_free = edge_free
        self.shortcut_attempts = shortcut_attempts
        self.blend_fraction = float(blend_fraction)
        self.blend_resolution = float(blend_resolution)
        self.rng = np.random.default_rng(seed)

    def optimize(self, path: Sequence[Sequence[float]]) -> np.ndarray:
        """Return a shortened, corner-blended path with the original endpoints."""
        configurations = np.asarray(path, dtype=float)
        if (
            configurations.ndim != 2
            or configurations.shape[0] == 0
            or configurations.shape[1] == 0
            or not np.all(np.isfinite(configurations))
        ):
            raise ValueError("path must contain finite joint configurations")
        configurations = self._remove_duplicates(configurations)
        shortcut_path = self._shortcut(configurations)
        if len(shortcut_path) <= 2:
            return shortcut_path

        fraction = self.blend_fraction
        for _ in range(5):
            blended = self._blend(shortcut_path, fraction)
            if self._path_is_free(blended):
                return blended
            fraction *= 0.5
        return shortcut_path

    def _shortcut(self, path: np.ndarray) -> np.ndarray:
        result = path.copy()
        for _ in range(self.shortcut_attempts):
            if len(result) <= 2:
                break
            first = int(self.rng.integers(0, len(result) - 2))
            second = int(self.rng.integers(first + 2, len(result)))
            if self.edge_free(result[first], result[second]):
                result = np.concatenate((result[: first + 1], result[second:]), axis=0)
        return result

    def _blend(self, path: np.ndarray, fraction: float) -> np.ndarray:
        entries: dict[int, np.ndarray] = {}
        exits: dict[int, np.ndarray] = {}
        for index in range(1, len(path) - 1):
            incoming = path[index] - path[index - 1]
            outgoing = path[index + 1] - path[index]
            incoming_length = float(np.linalg.norm(incoming))
            outgoing_length = float(np.linalg.norm(outgoing))
            if incoming_length <= 1e-12 or outgoing_length <= 1e-12:
                continue
            blend_distance = fraction * min(incoming_length, outgoing_length)
            entries[index] = path[index] - incoming * (blend_distance / incoming_length)
            exits[index] = path[index] + outgoing * (blend_distance / outgoing_length)

        result = [path[0].copy()]
        for index in range(1, len(path) - 1):
            if index not in entries:
                result.append(path[index].copy())
                continue
            entry = entries[index]
            exit_point = exits[index]
            if np.linalg.norm(entry - result[-1]) > 1e-12:
                result.append(entry)
            curve_length_bound = float(
                np.linalg.norm(path[index] - entry)
                + np.linalg.norm(exit_point - path[index])
            )
            sample_count = max(2, int(np.ceil(curve_length_bound / self.blend_resolution)))
            for sample in range(1, sample_count + 1):
                t = sample / sample_count
                point = (
                    (1.0 - t) ** 2 * entry
                    + 2.0 * (1.0 - t) * t * path[index]
                    + t**2 * exit_point
                )
                if np.linalg.norm(point - result[-1]) > 1e-12:
                    result.append(point)

        if np.linalg.norm(path[-1] - result[-1]) > 1e-12:
            result.append(path[-1].copy())
        return np.asarray(result)

    def _path_is_free(self, path: np.ndarray) -> bool:
        if len(path) == 1:
            return self.edge_free(path[0], path[0])
        return all(
            self.edge_free(start, end)
            for start, end in zip(path, path[1:])
        )

    @staticmethod
    def _remove_duplicates(path: np.ndarray) -> np.ndarray:
        retained = [path[0].copy()]
        retained.extend(
            configuration.copy()
            for configuration in path[1:]
            if np.linalg.norm(configuration - retained[-1]) > 1e-12
        )
        return np.asarray(retained)
