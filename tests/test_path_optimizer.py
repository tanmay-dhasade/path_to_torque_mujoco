import unittest

import numpy as np

from panda_planning import PathOptimizer


def box_edge_free(start: np.ndarray, end: np.ndarray) -> bool:
    steps = max(2, int(np.ceil(np.linalg.norm(end - start) / 0.01)))
    for fraction in np.linspace(0.0, 1.0, steps + 1):
        point = start + fraction * (end - start)
        if 0.4 <= point[0] <= 0.6 and 0.4 <= point[1] <= 0.6:
            return False
    return True


class PathOptimizerTests(unittest.TestCase):
    def test_shortcuts_detours_when_direct_edge_is_free(self) -> None:
        optimizer = PathOptimizer(lambda start, end: True, seed=2)
        path = np.array([[0.0, 0.0], [0.2, 0.1], [0.5, 0.2], [1.0, 0.3]])

        optimized = optimizer.optimize(path)

        self.assertEqual(optimized.shape[0], 2)
        np.testing.assert_allclose(optimized[0], path[0])
        np.testing.assert_allclose(optimized[-1], path[-1])

    def test_blends_corner_and_keeps_every_edge_collision_free(self) -> None:
        optimizer = PathOptimizer(
            box_edge_free,
            shortcut_attempts=50,
            blend_fraction=0.2,
            blend_resolution=0.03,
            seed=4,
        )
        path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

        optimized = optimizer.optimize(path)

        self.assertGreater(optimized.shape[0], path.shape[0])
        np.testing.assert_allclose(optimized[0], path[0])
        np.testing.assert_allclose(optimized[-1], path[-1])
        for start, end in zip(optimized, optimized[1:]):
            self.assertTrue(box_edge_free(start, end))


if __name__ == "__main__":
    unittest.main()
