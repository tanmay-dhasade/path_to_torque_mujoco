"""Checks for the project-owned reachability-based path parameterizer."""

import unittest

import numpy as np

from panda_planning import TOPPRA


class ToppraTests(unittest.TestCase):
    def test_straight_path_starts_and_stops_within_joint_limits(self) -> None:
        trajectory = TOPPRA([0.5], [1.0], max_path_step=0.05).parameterize(
            [[0.0], [1.0]]
        )

        self.assertGreater(trajectory.duration, 0.0)
        self.assertAlmostEqual(trajectory.squared_speeds[0], 0.0)
        self.assertAlmostEqual(trajectory.squared_speeds[-1], 0.0)
        self.assertLessEqual(np.max(np.sqrt(trajectory.squared_speeds)), 0.5 + 1e-9)
        np.testing.assert_allclose(trajectory.sample(0.0), [0.0])
        np.testing.assert_allclose(trajectory.sample(trajectory.duration), [1.0])

        segment_accelerations = np.diff(trajectory.squared_speeds) / (
            2.0 * np.diff(trajectory.path_s)
        )
        self.assertLessEqual(np.max(np.abs(segment_accelerations)), 1.0 + 1e-8)

    def test_curved_joint_path_respects_node_velocity_and_acceleration_bounds(self) -> None:
        velocity_limits = np.array([0.6, 0.4])
        acceleration_limits = np.array([1.2, 0.8])
        trajectory = TOPPRA(
            velocity_limits,
            acceleration_limits,
            max_path_step=0.025,
        ).parameterize([[0.0, 0.0], [0.5, 0.1], [0.8, 0.6]])

        joint_speeds = np.abs(trajectory.path_derivatives) * np.sqrt(
            trajectory.squared_speeds[:, None]
        )
        self.assertTrue(np.all(joint_speeds <= velocity_limits + 1e-8))
        self.assertTrue(np.all(np.isfinite(trajectory.times)))
        self.assertTrue(np.all(np.diff(trajectory.times) > 0.0))
        for index, distance in enumerate(np.diff(trajectory.path_s)):
            scalar_acceleration = (
                trajectory.squared_speeds[index + 1]
                - trajectory.squared_speeds[index]
            ) / (2.0 * distance)
            for fraction in (0.0, 0.5, 1.0):
                tangent = (
                    (1.0 - fraction) * trajectory.path_derivatives[index]
                    + fraction * trajectory.path_derivatives[index + 1]
                )
                curvature = (
                    (1.0 - fraction) * trajectory.path_second_derivatives[index]
                    + fraction * trajectory.path_second_derivatives[index + 1]
                )
                squared_speed = (
                    (1.0 - fraction) * trajectory.squared_speeds[index]
                    + fraction * trajectory.squared_speeds[index + 1]
                )
                joint_acceleration = (
                    tangent * scalar_acceleration + curvature * squared_speed
                )
                self.assertTrue(
                    np.all(np.abs(joint_acceleration) <= acceleration_limits + 1e-8)
                )
        for time in np.linspace(0.0, trajectory.duration, 101):
            command = trajectory.sample(float(time))
            self.assertTrue(np.all(np.isfinite(command)))
            self.assertTrue(np.all(command >= trajectory.path.min(axis=0) - 1e-9))
            self.assertTrue(np.all(command <= trajectory.path.max(axis=0) + 1e-9))

    def test_stationary_path_has_zero_duration(self) -> None:
        trajectory = TOPPRA([0.5, 0.5], [1.0, 1.0]).parameterize(
            [[0.2, -0.3], [0.2, -0.3]]
        )

        self.assertEqual(trajectory.duration, 0.0)
        np.testing.assert_allclose(trajectory.sample(10.0), [0.2, -0.3])


if __name__ == "__main__":
    unittest.main()
