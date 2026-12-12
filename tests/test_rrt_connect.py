import unittest

import numpy as np

from panda_planning import RRTConnect


class RRTConnectTests(unittest.TestCase):
    def test_returns_direct_path_when_edge_is_free(self) -> None:
        planner = RRTConnect(
            [[-1.0, 1.0], [-1.0, 1.0]],
            lambda start, end: True,
            seed=3,
        )
        start = np.array([-0.5, 0.0])
        goal = np.array([0.5, 0.25])

        result = planner.plan(start, goal)

        self.assertEqual(result.status, "success")
        np.testing.assert_allclose(result.path, [start, goal])
        self.assertEqual(result.iterations, 0)

    def test_connects_around_an_obstacle_with_valid_edges(self) -> None:
        def edge_free(start: np.ndarray, end: np.ndarray) -> bool:
            steps = max(2, int(np.ceil(np.linalg.norm(end - start) / 0.01)))
            for fraction in np.linspace(0.0, 1.0, steps + 1):
                point = start + fraction * (end - start)
                if 0.4 <= point[0] <= 0.6 and abs(point[1]) <= 0.2:
                    return False
            return True

        planner = RRTConnect(
            [[-0.2, 1.2], [-0.5, 0.5]],
            edge_free,
            step_size=0.15,
            max_iterations=4000,
            goal_bias=0.1,
            seed=4,
        )
        start = np.array([0.0, 0.0])
        goal = np.array([1.0, 0.0])

        result = planner.plan(start, goal)

        self.assertEqual(result.status, "success")
        self.assertIsNotNone(result.path)
        assert result.path is not None
        np.testing.assert_allclose(result.path[0], start)
        np.testing.assert_allclose(result.path[-1], goal)
        for edge_start, edge_end in zip(result.path, result.path[1:]):
            self.assertTrue(edge_free(edge_start, edge_end))

    def test_rejects_invalid_start_and_goal(self) -> None:
        def edge_free(start: np.ndarray, end: np.ndarray) -> bool:
            start_free = np.all(start >= 0.0) and not np.allclose(start, [0.0, 0.2])
            end_free = np.all(end >= 0.0) and not np.allclose(end, [0.0, 0.2])
            return bool(start_free and end_free)

        planner = RRTConnect([[0.0, 1.0], [0.0, 1.0]], edge_free)

        self.assertEqual(planner.plan([-0.1, 0.2], [0.8, 0.8]).status, "invalid_start")
        self.assertEqual(planner.plan([0.2, 0.2], [1.1, 0.8]).status, "invalid_goal")
        self.assertEqual(planner.plan([0.0, 0.2], [0.8, 0.8]).status, "invalid_start")


if __name__ == "__main__":
    unittest.main()
