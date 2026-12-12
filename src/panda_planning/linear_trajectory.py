"""Piecewise-linear joint paths with constant-speed segment timing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearJointTrajectory:
    """Joint path with segment durations set by per-joint speed limits.

    Each segment is interpolated linearly in joint space. Segment timing keeps
    joint speeds within the configured limits, but velocity can jump at a
    waypoint; this simple trajectory is intended as a pre-TOPPRA baseline.
    """

    path: np.ndarray
    times: np.ndarray

    @classmethod
    def from_path(
        cls,
        path: Sequence[Sequence[float]],
        velocity_limits: Sequence[float],
    ) -> LinearJointTrajectory:
        """Build a time-parameterized trajectory from a joint-space path."""
        configurations = np.asarray(path, dtype=float)
        limits = np.asarray(velocity_limits, dtype=float)
        if configurations.ndim != 2 or configurations.shape[0] == 0:
            raise ValueError("path must contain one or more joint configurations")
        if limits.shape != (configurations.shape[1],):
            raise ValueError("velocity limits must match path joint dimensions")
        if not np.all(np.isfinite(configurations)):
            raise ValueError("path configurations must be finite")
        if not np.all(np.isfinite(limits)) or np.any(limits <= 0):
            raise ValueError("joint velocity limits must be finite and positive")

        retained = [configurations[0].copy()]
        for configuration in configurations[1:]:
            if np.linalg.norm(configuration - retained[-1]) > 1e-12:
                retained.append(configuration.copy())
        path_array = np.asarray(retained)
        if len(path_array) == 1:
            return cls(path_array, np.array([0.0]))

        segment_durations = np.max(
            np.abs(np.diff(path_array, axis=0)) / limits[None, :], axis=1
        )
        times = np.concatenate(([0.0], np.cumsum(segment_durations)))
        return cls(path_array, times)

    @property
    def duration(self) -> float:
        """Total trajectory time in seconds."""
        return float(self.times[-1])

    def sample(self, time: float) -> np.ndarray:
        """Interpolate the joint command at ``time`` seconds."""
        if not np.isfinite(time):
            raise ValueError("sample time must be finite")
        if time <= 0.0 or self.duration == 0.0:
            return self.path[0].copy()
        if time >= self.duration:
            return self.path[-1].copy()

        segment = int(np.searchsorted(self.times, time, side="right") - 1)
        fraction = (time - self.times[segment]) / (
            self.times[segment + 1] - self.times[segment]
        )
        return self.path[segment] + fraction * (
            self.path[segment + 1] - self.path[segment]
        )
