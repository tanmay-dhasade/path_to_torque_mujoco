"""Connect sampled Panda targets, IK, collision checking, and RRT-Connect."""

from __future__ import annotations

import numpy as np

from panda_env import PandaEnvironment
from panda_planning.rrt_connect import PlanResult, RRTConnect


class PlanningSession:
    """Coordinate a single-target planning attempt for the live environment."""

    def __init__(self, environment: PandaEnvironment):
        self.environment = environment
        self.status = "Press Enter to sample a target and plan a path."
        self.result: PlanResult | None = None
        self.goal_q: np.ndarray | None = None
        self.end_effector_path: np.ndarray | None = None
        self.generation = 0

    def plan_next_target(self) -> PlanResult | None:
        """Sample the next site target, solve IK, validate it, and plan a path."""
        target = self.environment.advance_grasp_target()
        self.result = None
        self.goal_q = None
        self.end_effector_path = None
        self.status = f"Solving IK for {target.site_name}..."
        print(self.status)

        planner_config = self.environment.config.get("planner", {})
        max_target_attempts = int(planner_config.get("target_attempts", 12))
        if max_target_attempts <= 0:
            raise ValueError("planner.target_attempts must be positive")
        goal_q = None
        last_failure = "IK did not converge"
        for attempt in range(max_target_attempts):
            if attempt:
                target = self.environment.resample_grasp_target()
            goal_q = self.environment.inverse_kinematics(
                target.position,
                orientation=target.quaternion,
            )
            if goal_q is None:
                last_failure = "IK did not converge"
                continue
            collisions = self.environment.configuration_collisions(goal_q)
            if collisions:
                last_failure = f"IK goal has {len(collisions)} collision contacts"
                goal_q = None
                continue
            break

        if goal_q is None:
            self.status = (
                f"Could not find a valid IK goal for {target.site_name} in "
                f"{max_target_attempts} samples ({last_failure}); press Enter to try the next site."
            )
            print(self.status)
            self.generation += 1
            return None

        planner = RRTConnect(
            self.environment.joint_limits,
            self.environment.is_edge_collision_free,
            step_size=float(planner_config.get("step_size", 0.2)),
            max_iterations=int(planner_config.get("max_iterations", 3000)),
            goal_bias=float(planner_config.get("goal_bias", 0.15)),
            seed=int(planner_config.get("seed", self.environment.config["simulation"].get("seed", 0))),
        )
        self.goal_q = goal_q
        self.status = f"Planning from current configuration to {target.site_name}..."
        print(self.status)
        self.result = planner.plan(self.environment.q, goal_q)
        if self.result.path is None:
            self.status = (
                f"Planning failed for {target.site_name}: {self.result.status} "
                f"after {self.result.iterations} iterations."
            )
            print(self.status)
            self.generation += 1
            return self.result

        self.end_effector_path = np.asarray(
            [self.environment.forward_kinematics(q).position for q in self.result.path]
        )
        self.status = (
            f"Path found to {target.site_name}: {len(self.result.path)} waypoints, "
            f"{self.result.planning_time:.3f} s. Press Enter to plan to the other site."
        )
        print(self.status)
        self.generation += 1
        return self.result
