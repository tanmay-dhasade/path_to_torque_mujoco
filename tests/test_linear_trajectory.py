import unittest

import numpy as np

from panda_planning import LinearJointTrajectory


class LinearJointTrajectoryTests(unittest.TestCase):
    def test_segment_timing_respects_velocity_limits(self) -> None:
        path = [[0.0, 0.0], [1.0, -0.5], [1.5, 0.5]]
        trajectory = LinearJointTrajectory.from_path(path, [0.5, 0.25])

        self.assertAlmostEqual(trajectory.duration, 6.0)
        np.testing.assert_allclose(trajectory.sample(1.0), [0.5, -0.25])
        np.testing.assert_allclose(trajectory.sample(2.0), [1.0, -0.5])
        np.testing.assert_allclose(trajectory.sample(4.0), [1.25, 0.0])
        np.testing.assert_allclose(trajectory.sample(6.0), path[-1])

    def test_duplicate_waypoints_are_removed_and_single_point_has_zero_duration(
        self,
    ) -> None:
        trajectory = LinearJointTrajectory.from_path(
            [[0.2, -0.3], [0.2, -0.3], [0.2, -0.3]],
            [0.5, 0.5],
        )

        self.assertEqual(trajectory.duration, 0.0)
        self.assertEqual(trajectory.path.shape, (1, 2))
        np.testing.assert_allclose(trajectory.sample(10.0), [0.2, -0.3])


if __name__ == "__main__":
    unittest.main()
