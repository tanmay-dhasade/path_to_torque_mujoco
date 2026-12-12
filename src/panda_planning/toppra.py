"""Discrete TOPPRA path parameterization with joint acceleration limits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimeParameterizedTrajectory:
    """Joint path with a reachable squared-speed profile and time grid."""

    path: np.ndarray
    path_s: np.ndarray
    squared_speeds: np.ndarray
    times: np.ndarray
    path_derivatives: np.ndarray
    path_second_derivatives: np.ndarray

    @property
    def duration(self) -> float:
        """Total trajectory time in seconds."""
        return float(self.times[-1])

    def sample(self, time: float) -> np.ndarray:
        """Sample the path using constant scalar acceleration per grid interval."""
        if not np.isfinite(time):
            raise ValueError("sample time must be finite")
        if time <= 0.0 or self.duration == 0.0:
            return self.path[0].copy()
        if time >= self.duration:
            return self.path[-1].copy()

        index = int(np.searchsorted(self.times, time, side="right") - 1)
        elapsed = time - self.times[index]
        ds = self.path_s[index + 1] - self.path_s[index]
        v0 = np.sqrt(self.squared_speeds[index])
        scalar_acceleration = (
            self.squared_speeds[index + 1] - self.squared_speeds[index]
        ) / (2.0 * ds)
        path_position = (
            self.path_s[index]
            + v0 * elapsed
            + 0.5 * scalar_acceleration * elapsed**2
        )
        fraction = np.clip((path_position - self.path_s[index]) / ds, 0.0, 1.0)
        return self.path[index] + fraction * (
            self.path[index + 1] - self.path[index]
        )


class TOPPRA:
    """Reachability-based time-optimal path parameterization for joint paths.

    The path is parameterized by joint-space arc length ``s``. The state is
    squared path speed ``x = s_dot**2`` and the control is path acceleration
    ``u = s_ddot``. At each path interval, joint acceleration constraints are
    linear inequalities in the squared speeds at its endpoints. A backward
    controllability pass and a forward maximum-reachability pass compute the
    feasible speed profile.
    """

    _EVALUATION_FRACTIONS = (0.0, 0.5, 1.0)

    def __init__(
        self,
        velocity_limits: Sequence[float],
        acceleration_limits: Sequence[float],
        *,
        max_path_step: float = 0.04,
    ):
        self.velocity_limits = np.asarray(velocity_limits, dtype=float)
        self.acceleration_limits = np.asarray(acceleration_limits, dtype=float)
        if self.velocity_limits.ndim != 1 or self.velocity_limits.size == 0:
            raise ValueError("velocity_limits must be a non-empty one-dimensional array")
        if self.acceleration_limits.shape != self.velocity_limits.shape:
            raise ValueError("velocity and acceleration limits must have matching shapes")
        if (
            not np.all(np.isfinite(self.velocity_limits))
            or np.any(self.velocity_limits <= 0)
            or not np.all(np.isfinite(self.acceleration_limits))
            or np.any(self.acceleration_limits <= 0)
        ):
            raise ValueError("joint velocity and acceleration limits must be finite and positive")
        if not np.isfinite(max_path_step) or max_path_step <= 0:
            raise ValueError("max_path_step must be finite and positive")
        self.max_path_step = float(max_path_step)

    def parameterize(
        self,
        path: Sequence[Sequence[float]],
    ) -> TimeParameterizedTrajectory:
        """Compute a feasible, time-optimal speed profile along ``path``."""
        configurations = self._resample_path(path)
        if len(configurations) == 1:
            return TimeParameterizedTrajectory(
                path=configurations,
                path_s=np.array([0.0]),
                squared_speeds=np.array([0.0]),
                times=np.array([0.0]),
                path_derivatives=np.zeros_like(configurations),
                path_second_derivatives=np.zeros_like(configurations),
            )

        segment_lengths = np.linalg.norm(np.diff(configurations, axis=0), axis=1)
        path_s = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        derivatives, second_derivatives = self._path_derivatives(
            configurations, path_s
        )
        node_speed_limits = self._squared_speed_limits(derivatives)
        squared_speeds = self._reachable_speed_profile(
            segment_lengths,
            derivatives,
            second_derivatives,
            node_speed_limits,
        )
        times = self._time_grid(segment_lengths, squared_speeds)
        return TimeParameterizedTrajectory(
            path=configurations,
            path_s=path_s,
            squared_speeds=squared_speeds,
            times=times,
            path_derivatives=derivatives,
            path_second_derivatives=second_derivatives,
        )

    def _resample_path(self, path: Sequence[Sequence[float]]) -> np.ndarray:
        configurations = np.asarray(path, dtype=float)
        if (
            configurations.ndim != 2
            or configurations.shape[0] == 0
            or configurations.shape[1] != self.velocity_limits.size
            or not np.all(np.isfinite(configurations))
        ):
            raise ValueError("path must contain finite configurations matching the joint limits")

        resampled = [configurations[0].copy()]
        for start, end in zip(configurations, configurations[1:]):
            distance = float(np.linalg.norm(end - start))
            if distance <= 1e-12:
                continue
            steps = max(1, int(np.ceil(distance / self.max_path_step)))
            resampled.extend(
                start + fraction * (end - start)
                for fraction in np.linspace(0.0, 1.0, steps + 1)[1:]
            )
        if len(resampled) == 2:
            start, end = resampled
            resampled.insert(1, 0.5 * (start + end))
        return np.asarray(resampled)

    @staticmethod
    def _path_derivatives(
        path: np.ndarray,
        path_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        segment_lengths = np.diff(path_s)
        tangents = np.diff(path, axis=0) / segment_lengths[:, None]
        first = np.empty_like(path)
        second = np.zeros_like(path)
        first[0] = tangents[0]
        first[-1] = tangents[-1]
        if len(path) > 2:
            left = segment_lengths[:-1]
            right = segment_lengths[1:]
            first[1:-1] = (
                right[:, None] * tangents[:-1]
                + left[:, None] * tangents[1:]
            ) / (left + right)[:, None]
            second[1:-1] = (
                2.0 * (tangents[1:] - tangents[:-1])
                / (left + right)[:, None]
            )
            second[0] = second[1]
            second[-1] = second[-2]
        return first, second

    def _squared_speed_limits(self, derivatives: np.ndarray) -> np.ndarray:
        ratios = np.divide(
            self.velocity_limits[None, :],
            np.abs(derivatives),
            out=np.full_like(derivatives, np.inf),
            where=np.abs(derivatives) > 1e-12,
        )
        return np.min(ratios**2, axis=1)

    def _interval_for_next_speed(
        self,
        index: int,
        fixed_x: float,
        distance: float,
        derivatives: np.ndarray,
        second_derivatives: np.ndarray,
        node_speed_limits: np.ndarray,
    ) -> tuple[float, float] | None:
        """Feasible interval for x[k+1] when x[k] is fixed."""
        lower, upper = 0.0, float(node_speed_limits[index + 1])
        ds = distance
        for fraction in self._EVALUATION_FRACTIONS:
            tangent = (
                (1.0 - fraction) * derivatives[index]
                + fraction * derivatives[index + 1]
            )
            curvature = (
                (1.0 - fraction) * second_derivatives[index]
                + fraction * second_derivatives[index + 1]
            )
            # q_ddot = q_s * (x1 - x0)/(2 ds) + q_ss * x(fraction).
            coefficient_x0 = -tangent / (2.0 * ds) + curvature * (1.0 - fraction)
            coefficient_x1 = tangent / (2.0 * ds) + curvature * fraction
            for joint in range(self.velocity_limits.size):
                interval = self._constrain_interval(
                    lower,
                    upper,
                    coefficient_x1[joint],
                    coefficient_x0[joint] * fixed_x,
                    -self.acceleration_limits[joint],
                    self.acceleration_limits[joint],
                )
                if interval is None:
                    return None
                lower, upper = interval

            velocity_cap = self._point_squared_speed_limit(tangent)
            interval = self._constrain_interval(
                lower,
                upper,
                fraction,
                (1.0 - fraction) * fixed_x,
                -np.inf,
                velocity_cap,
            )
            if interval is None:
                return None
            lower, upper = interval
        return lower, upper

    def _interval_for_previous_speed(
        self,
        index: int,
        fixed_x_next: float,
        distance: float,
        derivatives: np.ndarray,
        second_derivatives: np.ndarray,
        node_speed_limits: np.ndarray,
    ) -> tuple[float, float] | None:
        """Feasible interval for x[k] when x[k+1] is fixed."""
        lower, upper = 0.0, float(node_speed_limits[index])
        ds = distance
        for fraction in self._EVALUATION_FRACTIONS:
            tangent = (
                (1.0 - fraction) * derivatives[index]
                + fraction * derivatives[index + 1]
            )
            curvature = (
                (1.0 - fraction) * second_derivatives[index]
                + fraction * second_derivatives[index + 1]
            )
            coefficient_x0 = -tangent / (2.0 * ds) + curvature * (1.0 - fraction)
            coefficient_x1 = tangent / (2.0 * ds) + curvature * fraction
            for joint in range(self.velocity_limits.size):
                interval = self._constrain_interval(
                    lower,
                    upper,
                    coefficient_x0[joint],
                    coefficient_x1[joint] * fixed_x_next,
                    -self.acceleration_limits[joint],
                    self.acceleration_limits[joint],
                )
                if interval is None:
                    return None
                lower, upper = interval

            velocity_cap = self._point_squared_speed_limit(tangent)
            interval = self._constrain_interval(
                lower,
                upper,
                1.0 - fraction,
                fraction * fixed_x_next,
                -np.inf,
                velocity_cap,
            )
            if interval is None:
                return None
            lower, upper = interval
        return lower, upper

    def _maximum_previous_speed(
        self,
        index: int,
        next_speed_cap: float,
        distance: float,
        derivatives: np.ndarray,
        second_derivatives: np.ndarray,
        node_speed_limits: np.ndarray,
    ) -> float | None:
        """Maximize x[k] over the feasible two-speed interval polygon."""
        # Keep a polygon in (x[k], x[k+1]); intersect it with each affine
        # acceleration and velocity constraint, then project onto x[k].
        polygon = [
            (0.0, 0.0),
            (float(node_speed_limits[index]), 0.0),
            (float(node_speed_limits[index]), float(next_speed_cap)),
            (0.0, float(next_speed_cap)),
        ]
        ds = distance
        constraints: list[tuple[float, float, float]] = []
        for fraction in self._EVALUATION_FRACTIONS:
            tangent = (1.0 - fraction) * derivatives[index] + fraction * derivatives[index + 1]
            curvature = (1.0 - fraction) * second_derivatives[index] + fraction * second_derivatives[index + 1]
            coefficient_x0 = -tangent / (2.0 * ds) + curvature * (1.0 - fraction)
            coefficient_x1 = tangent / (2.0 * ds) + curvature * fraction
            for joint in range(self.velocity_limits.size):
                constraints.append((coefficient_x0[joint], coefficient_x1[joint], self.acceleration_limits[joint]))
            velocity_cap = self._point_squared_speed_limit(tangent)
            constraints.append((1.0 - fraction, fraction, velocity_cap))

        # Clip against a*x0 + b*x1 <= c and its lower-bound counterpart.
        for coefficient_x0, coefficient_x1, bound in constraints:
            for sign in (1.0, -1.0):
                a, b, c = sign * coefficient_x0, sign * coefficient_x1, bound
                clipped: list[tuple[float, float]] = []
                if not polygon:
                    return None
                for start, end in zip(polygon, polygon[1:] + polygon[:1]):
                    start_value = a * start[0] + b * start[1] - c
                    end_value = a * end[0] + b * end[1] - c
                    start_inside = start_value <= 1e-10
                    end_inside = end_value <= 1e-10
                    if start_inside:
                        clipped.append(start)
                    if start_inside != end_inside:
                        fraction = start_value / (start_value - end_value)
                        clipped.append((
                            start[0] + fraction * (end[0] - start[0]),
                            start[1] + fraction * (end[1] - start[1]),
                        ))
                polygon = clipped
        if not polygon:
            return None
        return max(vertex[0] for vertex in polygon)

    def _point_squared_speed_limit(self, tangent: np.ndarray) -> float:
        nonzero = np.abs(tangent) > 1e-12
        if not np.any(nonzero):
            return np.inf
        return float(
            np.min(
                (self.velocity_limits[nonzero] / np.abs(tangent[nonzero])) ** 2
            )
        )

    @staticmethod
    def _constrain_interval(
        lower: float,
        upper: float,
        coefficient: float,
        offset: float,
        minimum: float,
        maximum: float,
    ) -> tuple[float, float] | None:
        """Intersect an interval with min <= coefficient*x + offset <= max."""
        if abs(coefficient) <= 1e-12:
            if offset < minimum - 1e-10 or offset > maximum + 1e-10:
                return None
            return lower, upper
        first = (minimum - offset) / coefficient
        second = (maximum - offset) / coefficient
        constraint_lower, constraint_upper = min(first, second), max(first, second)
        lower = max(lower, constraint_lower)
        upper = min(upper, constraint_upper)
        if lower > upper + 1e-10:
            return None
        return lower, max(lower, upper)

    def _reachable_speed_profile(
        self,
        segment_lengths: np.ndarray,
        derivatives: np.ndarray,
        second_derivatives: np.ndarray,
        node_speed_limits: np.ndarray,
    ) -> np.ndarray:
        count = len(node_speed_limits)
        controllable = node_speed_limits.copy()
        controllable[-1] = 0.0

        for index in range(count - 2, -1, -1):
            maximum_previous = self._maximum_previous_speed(
                index,
                controllable[index + 1],
                segment_lengths[index],
                derivatives,
                second_derivatives,
                node_speed_limits,
            )
            if maximum_previous is None:
                raise ValueError(f"TOPPRA backward pass found no feasible speed at path index {index}")
            controllable[index] = min(node_speed_limits[index], maximum_previous)

        squared_speeds = np.zeros(count)
        for index in range(count - 1):
            interval = self._interval_for_next_speed(
                index,
                squared_speeds[index],
                segment_lengths[index],
                derivatives,
                second_derivatives,
                node_speed_limits,
            )
            if interval is None:
                raise ValueError(f"TOPPRA forward pass found no feasible speed at path index {index}")
            lower = interval[0]
            upper = min(interval[1], controllable[index + 1])
            if lower > upper + 1e-10:
                raise ValueError(f"TOPPRA forward/backward passes disagree at path index {index + 1}")
            squared_speeds[index + 1] = max(lower, upper)
        squared_speeds[-1] = 0.0
        return squared_speeds

    @staticmethod
    def _time_grid(segment_lengths: np.ndarray, squared_speeds: np.ndarray) -> np.ndarray:
        speeds = np.sqrt(np.maximum(squared_speeds, 0.0))
        segment_times = np.empty(len(segment_lengths))
        for index, (distance, start_speed, end_speed) in enumerate(
            zip(segment_lengths, speeds, speeds[1:])
        ):
            total_speed = start_speed + end_speed
            if total_speed <= 1e-12:
                raise ValueError(f"TOPPRA produced zero speed across moving segment {index}")
            segment_times[index] = 2.0 * distance / total_speed
        return np.concatenate(([0.0], np.cumsum(segment_times)))
