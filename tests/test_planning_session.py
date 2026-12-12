import unittest

from panda_env import PandaEnvironment
from panda_planning import PlanningSession


class PlanningSessionTests(unittest.TestCase):
    def test_enter_action_plans_alternating_site_targets(self) -> None:
        session = PlanningSession(PandaEnvironment())

        left_result = session.plan_next_target()
        self.assertIsNotNone(left_result)
        assert left_result is not None
        self.assertEqual(left_result.status, "success")
        self.assertEqual(session.environment.active_grasp_target.site_name, "work_site_left")
        self.assertIsNotNone(session.end_effector_path)

        right_result = session.plan_next_target()
        self.assertIsNotNone(right_result)
        assert right_result is not None
        self.assertEqual(right_result.status, "success")
        self.assertEqual(session.environment.active_grasp_target.site_name, "work_site_right")
        self.assertIsNotNone(session.end_effector_path)


if __name__ == "__main__":
    unittest.main()
