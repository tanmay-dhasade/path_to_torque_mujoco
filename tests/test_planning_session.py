import unittest

import numpy as np

from panda_env import PandaEnvironment
from panda_planning import PlanningSession


class PlanningSessionTests(unittest.TestCase):
    def test_enter_action_plans_alternating_site_targets(self) -> None:
        environment = PandaEnvironment()
        session = PlanningSession(environment)
        home_q = environment.q.copy()

        left_result = session.plan_next_target()
        self.assertIsNotNone(left_result)
        assert left_result is not None
        self.assertEqual(left_result.status, "success")
        self.assertEqual(environment.active_grasp_target.site_name, "work_site_left")
        self.assertIsNotNone(session.end_effector_path)
        self.assertTrue(session.executing)

        for _ in range(5000):
            session.step()
            environment.step()
            target = environment.active_grasp_target
            if target is not None and target.site_name == "work_site_right":
                break

        self.assertIsNotNone(environment.active_grasp_target)
        assert environment.active_grasp_target is not None
        self.assertEqual(environment.active_grasp_target.site_name, "work_site_right")
        self.assertFalse(np.array_equal(environment.q, home_q))
        self.assertIsNotNone(session.result)
        assert session.result is not None and session.result.path is not None
        self.assertEqual(session.result.status, "success")
        self.assertTrue(session.executing)
        self.assertIsNotNone(session.end_effector_path)


if __name__ == "__main__":
    unittest.main()
