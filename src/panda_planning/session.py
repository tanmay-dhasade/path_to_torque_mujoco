"""Connect sampled Panda targets, IK, collision checking, and RRT-Connect."""

from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
import mujoco

from panda_env import PandaEnvironment
from panda_planning.path_optimizer import PathOptimizer
from panda_planning.rrt_connect import PlanResult, RRTConnect
from panda_planning.toppra import TOPPRA, TimeParameterizedTrajectory


class PlanningSession:
    """Plan and execute alternating target legs in the live environment."""

    def __init__(self, environment: PandaEnvironment):
        self.environment = environment
        self.status = "Press Enter to sample a target and plan a path."
        self.result: PlanResult | None = None
        self.raw_path: np.ndarray | None = None
        self.trajectory: TimeParameterizedTrajectory | None = None
        self.goal_q: np.ndarray | None = None
        self.end_effector_path: np.ndarray | None = None
        self.executing = False
        self._execution_time = 0.0
        self._settling_time = 0.0
        self._execution_steps = 0
        self.last_execution_collisions = ()
        self.generation = 0

    def plan_next_target(self) -> PlanResult | None:
        """Sample, validate, and plan the next target, then start execution."""
        if self.executing:
            self.status = "A trajectory is still executing; wait for it to finish."
            return None
        target = self.environment.advance_grasp_target()
        self.result = None
        self.raw_path = None
        self.trajectory = None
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

        self.raw_path = self.result.path.copy()
        optimization_config = self.environment.config.get("optimization", {})
        optimizer = PathOptimizer(
            self.environment.is_edge_collision_free,
            shortcut_attempts=int(optimization_config.get("shortcut_attempts", 200)),
            blend_fraction=float(optimization_config.get("blend_fraction", 0.2)),
            blend_resolution=float(optimization_config.get("blend_resolution", 0.04)),
            seed=int(planner_config.get("seed", self.environment.config["simulation"].get("seed", 0))),
        )
        optimization_started = time.perf_counter()
        optimized_path = optimizer.optimize(self.raw_path)
        optimization_time = time.perf_counter() - optimization_started
        self.result = replace(
            self.result,
            path=optimized_path,
            optimization_time=optimization_time,
        )
        self.end_effector_path = np.asarray(
            [self.environment.forward_kinematics(q).position for q in self.result.path]
        )
        execution_config = self.environment.config.get("execution", {})
        velocity_limits = execution_config.get("velocity_limits", [0.5] * 7)
        acceleration_limits = execution_config.get("acceleration_limits", [1.0] * 7)
        parameterizer = TOPPRA(
            velocity_limits,
            acceleration_limits,
            max_path_step=float(execution_config.get("max_path_step", 0.04)),
        )
        try:
            self.trajectory = parameterizer.parameterize(self.result.path)
        except ValueError as error:
            self.status = f"TOPPRA failed for {target.site_name}: {error}"
            print(self.status)
            self.generation += 1
            return self.result
        self._execution_time = 0.0
        self._settling_time = 0.0
        self._execution_steps = 0
        self.executing = True
        self.status = (
            f"Path to {target.site_name}: {len(self.raw_path)} RRT waypoints reduced to "
            f"{len(self.result.path)}, planning {self.result.planning_time:.3f} s, "
            f"optimization {self.result.optimization_time:.3f} s, TOPPRA "
            f"{self.trajectory.duration:.2f} s; executing "
            "trajectory."
        )
        print(self.status)
        self.generation += 1
        return self.result

    def step(self) -> None:
        """Advance trajectory execution and start the next site leg on arrival."""
        if not self.executing or self.trajectory is None or self.goal_q is None:
            return

        timestep = float(self.environment.model.opt.timestep)
        if self._execution_time < self.trajectory.duration:
            self.environment.command(self.trajectory.sample(self._execution_time))
            self._execution_time = min(
                self._execution_time + timestep,
                self.trajectory.duration,
            )
        else:
            self.environment.command(self.goal_q)
            self._settling_time += timestep

        self._execution_steps += 1
        execution_config = self.environment.config.get("execution", {})
        check_interval = int(execution_config.get("collision_check_interval", 10))
        if check_interval <= 0:
            raise ValueError("execution.collision_check_interval must be positive")
        if self._execution_steps % check_interval == 0:
            collisions = self.environment.configuration_collisions(
                self.environment.q,
                site_margin=self.environment.runtime_collision_margin,
                obstacle_margin=self.environment.runtime_obstacle_margin,
            )
            if collisions:
                self.last_execution_collisions = collisions
                self.executing = False
                self.environment.command(self.environment.q)
                details = set()
                for item in collisions:
                    geom1 = mujoco.mj_id2name(
                        self.environment.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        item.geom1,
                    ) or item.body1
                    geom2 = mujoco.mj_id2name(
                        self.environment.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        item.geom2,
                    ) or item.body2
                    details.add(
                        f"{geom1}/{geom2} at {item.distance * 100.0:.1f} cm"
                    )
                self.status = (
                    "Execution stopped inside the configured clearance margin: "
                    + ", ".join(sorted(details))
                )
                print(self.status)
                return

        if self._execution_time >= self.trajectory.duration:
            tolerance = float(execution_config.get("arrival_tolerance", 0.02))
            if np.max(np.abs(self.environment.q - self.goal_q)) <= tolerance:
                arrived_site = self.environment.active_grasp_target.site_name
                self.executing = False
                print(f"Reached {arrived_site}; planning the next site.")
                self.plan_next_target()
                return

            settle_timeout = float(execution_config.get("settle_timeout", 5.0))
            if self._settling_time >= settle_timeout:
                self.executing = False
                self.environment.command(self.environment.q)
                self.status = f"Execution timed out while settling at {self.environment.active_grasp_target.site_name}."
                print(self.status)
