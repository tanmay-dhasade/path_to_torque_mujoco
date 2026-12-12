import unittest

import mujoco
import numpy as np

from panda_env import PandaEnvironment


class PandaEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = PandaEnvironment()

    def test_home_configuration_is_collision_free(self) -> None:
        self.assertEqual(self.environment.q.shape, (7,))
        self.assertTrue(self.environment.is_collision_free(self.environment.q))
        self.assertEqual(self.environment.configuration_collisions(self.environment.q), ())

    def test_clearance_margins_do_not_change_live_contact_geometry(self) -> None:
        block_id = mujoco.mj_name2id(
            self.environment.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "center_block",
        )

        self.assertEqual(self.environment.model.geom_margin[block_id], 0.0)
        self.assertGreater(
            self.environment.obstacle_margin,
            self.environment.runtime_obstacle_margin,
        )

    def test_grasp_targets_alternate_and_stay_inside_site_bounds(self) -> None:
        left = self.environment.advance_grasp_target()
        right = self.environment.advance_grasp_target()

        self.assertEqual(left.site_name, "work_site_left")
        self.assertEqual(right.site_name, "work_site_right")
        for target in (left, right):
            site = next(
                item
                for item in self.environment.config["sites"]
                if item["name"] == target.site_name
            )
            half_x, half_y, _ = site["half_extents"]
            margin = self.environment.grasp_margin
            self.assertLessEqual(site["x"] - half_x + margin, target.position[0])
            self.assertLessEqual(target.position[0], site["x"] + half_x - margin)
            self.assertLessEqual(site["y"] - half_y + margin, target.position[1])
            self.assertLessEqual(target.position[1], site["y"] + half_y - margin)
            self.assertAlmostEqual(target.position[2], site["grasp_height"])
            self.assertAlmostEqual(np.linalg.norm(target.quaternion), 1.0)

    def test_resample_keeps_target_on_current_site(self) -> None:
        initial = self.environment.advance_grasp_target()

        replacement = self.environment.resample_grasp_target()
        next_site = self.environment.advance_grasp_target()

        self.assertEqual(replacement.site_name, initial.site_name)
        self.assertNotEqual(replacement.position.tolist(), initial.position.tolist())
        self.assertEqual(next_site.site_name, "work_site_right")

    def test_pose_ik_converges_without_changing_live_state(self) -> None:
        target = self.environment.advance_grasp_target()
        initial_q = self.environment.q
        solution = self.environment.inverse_kinematics(
            target.position,
            orientation=target.quaternion,
        )

        self.assertIsNotNone(solution)
        assert solution is not None
        np.testing.assert_array_equal(self.environment.q, initial_q)
        self.assertLessEqual(
            np.linalg.norm(
                self.environment._ik_data.xpos[self.environment._hand_body_id]
                - target.position
            ),
            0.005,
        )
        actual_quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(
            actual_quaternion,
            self.environment._ik_data.xmat[self.environment._hand_body_id],
        )
        orientation_error = np.zeros(3)
        mujoco.mju_subQuat(
            orientation_error,
            target.quaternion,
            actual_quaternion,
        )
        self.assertLessEqual(np.linalg.norm(orientation_error), 0.05)

    def test_collision_checker_detects_robot_contact_with_center_block(self) -> None:
        solution = self.environment.inverse_kinematics([0.5, -0.22, 0.12])
        self.assertIsNotNone(solution)
        assert solution is not None

        collisions = self.environment.configuration_collisions(solution)

        self.assertTrue(collisions)
        self.assertTrue(
            any(collision.body1 == "world" or collision.body2 == "world" for collision in collisions)
        )
        self.assertFalse(self.environment.is_collision_free(solution))

    def test_collision_checker_rejects_out_of_limit_configuration(self) -> None:
        invalid_q = np.full(7, 100.0)

        self.assertFalse(self.environment.is_collision_free(invalid_q))
        with self.assertRaisesRegex(ValueError, "outside the arm joint limits"):
            self.environment.configuration_collisions(invalid_q)

    def test_site_pose_returns_world_frame_position_and_quaternion(self) -> None:
        pose = self.environment.site_pose("work_site_left")

        np.testing.assert_allclose(pose.position, [0.5, -0.22, 0.01])
        np.testing.assert_allclose(pose.quaternion, [1.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
