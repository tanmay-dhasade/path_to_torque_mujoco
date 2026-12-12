"""Build and control the project's Panda MuJoCo scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco_menagerie as menagerie
import numpy as np
import yaml


@dataclass(frozen=True)
class SitePose:
    """World-frame pose of a named work-site frame.

    Attributes:
        position: Site position in meters, as an ``(x, y, z)`` NumPy array.
        quaternion: Site orientation in MuJoCo ``(w, x, y, z)`` order.
    """

    position: np.ndarray
    quaternion: np.ndarray


@dataclass(frozen=True)
class GraspTarget:
    """Sampled grasp pose in a work site's world-frame region."""

    site_name: str
    position: np.ndarray
    quaternion: np.ndarray


@dataclass(frozen=True)
class Collision:
    """A MuJoCo contact involving the robot at a checked configuration."""

    body1: str
    body2: str
    geom1: int
    geom2: int
    distance: float


class PandaEnvironment:
    """Panda model, configured work sites, and a MuJoCo stepping interface.

    The environment loads robot and scene settings from YAML, compiles the
    MuJoCo model, and initializes the arm at its configured home position.
    Joint configurations and commands use radians.
    """

    def __init__(self, config_path: str | Path | None = None):
        """Load the configured Panda scene and initialize its state.

        Args:
            config_path: Optional path to a scene YAML file. When omitted,
                ``config/scene.yaml`` in the project root is used.

        Raises:
            FileNotFoundError: If the selected configuration file is missing.
            KeyError: If a required configuration section or field is absent.
            ValueError: If the configuration does not define seven arm joints
                and actuators.
        """
        default_config = Path(__file__).resolve().parents[2] / "config" / "scene.yaml"
        path = default_config if config_path is None else Path(config_path)
        with path.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)

        robot_config = self.config["robot"]
        self.joint_names = tuple(robot_config["joint_names"])
        self.actuator_names = tuple(robot_config["actuator_names"])
        self.gripper_joint_names = tuple(robot_config["gripper_joint_names"])
        self.gripper_open_joint_positions = np.asarray(
            robot_config["gripper_open_joint_positions"], dtype=float
        )
        self.home_q = np.deg2rad(np.asarray(robot_config["home_q_degrees"], dtype=float))
        if len(self.joint_names) != 7 or len(self.actuator_names) != 7 or self.home_q.shape != (7,):
            raise ValueError("the Panda configuration must specify seven arm joints and actuators")

        spec = menagerie.get(robot_config["model"]).spec()
        self._add_work_sites(spec, self.config["sites"])
        self._add_obstacles(spec, self.config.get("obstacles", []))
        self.model = spec.compile()
        self.model.opt.timestep = float(self.config["simulation"]["timestep"])
        self.collision_margin = float(self.config["simulation"].get("collision_margin", 0.0))
        if not np.isfinite(self.collision_margin) or self.collision_margin < 0:
            raise ValueError("collision_margin must be finite and non-negative")
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._fk_data = mujoco.MjData(self.model)
        self._collision_data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.config["simulation"].get("seed", 0))
        self.grasp_margin = float(self.config["simulation"].get("grasp_margin", 0.0))
        self.grasp_orientation = np.asarray(
            self.config["simulation"].get("grasp_orientation_wxyz", [1.0, 0.0, 0.0, 0.0]),
            dtype=float,
        )
        if (
            self.grasp_orientation.shape != (4,)
            or not np.all(np.isfinite(self.grasp_orientation))
            or np.linalg.norm(self.grasp_orientation) <= 1e-12
        ):
            raise ValueError("grasp_orientation_wxyz must be a finite nonzero quaternion")
        self.grasp_orientation /= np.linalg.norm(self.grasp_orientation)
        self._next_site_index = 0
        self._active_site_index: int | None = None
        self.active_grasp_target: GraspTarget | None = None

        self._joint_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names])
        self._qpos_addresses = self.model.jnt_qposadr[self._joint_ids].copy()
        self._dof_addresses = self.model.jnt_dofadr[self._joint_ids].copy()
        self._actuator_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.actuator_names])
        self._gripper_joint_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.gripper_joint_names]
        )
        self._gripper_qpos_addresses = self.model.jnt_qposadr[self._gripper_joint_ids].copy()
        self._gripper_actuator_id = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, robot_config["gripper_actuator_name"]
        )
        if self.gripper_open_joint_positions.shape != self._gripper_qpos_addresses.shape:
            raise ValueError("gripper open positions must match the configured gripper joints")
        self.gripper_open_control = float(robot_config["gripper_open_control"])
        self._joint_bounds = self.model.jnt_range[self._joint_ids].copy()
        self._hand_body_id = self._id(
            mujoco.mjtObj.mjOBJ_BODY, robot_config["end_effector_body"]
        )
        for site in self.config["sites"]:
            geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, f"{site['name']}_pad")
            self.model.geom_margin[geom_id] = max(self.model.geom_margin[geom_id], self.collision_margin)
        for obstacle in self.config.get("obstacles", []):
            geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, obstacle["name"])
            self.model.geom_margin[geom_id] = max(self.model.geom_margin[geom_id], self.collision_margin)
        self._site_ids = {
            site["name"]: self._id(mujoco.mjtObj.mjOBJ_SITE, f"{site['name']}_frame")
            for site in self.config["sites"]
        }
        self.reset()

    @staticmethod
    def _add_work_sites(spec: mujoco.MjSpec, sites: list[dict]) -> None:
        """Add collision-enabled pad boxes and invisible frame sites to a model spec.

        Each site's ``x`` and ``y`` fields set the pad center. The pad rests at
        ground height. Its named MuJoCo site is an invisible frame at the center
        of the pad's top surface, not a grasp target.
        """
        for site in sites:
            name = site["name"]
            x, y = float(site["x"]), float(site["y"])
            half_extents = site["half_extents"]
            spec.worldbody.add_geom(
                name=f"{name}_pad",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x, y, half_extents[2]],
                size=half_extents,
                rgba=[0.25, 0.38, 0.52, 1.0],
                contype=1,
                conaffinity=1,
            )
            spec.worldbody.add_site(
                name=f"{name}_frame",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[x, y, 2.0 * half_extents[2]],
                size=[0.001],
                rgba=[0.0, 0.0, 0.0, 0.0],
            )

    @staticmethod
    def _add_obstacles(spec: mujoco.MjSpec, obstacles: list[dict]) -> None:
        """Add configured static, collision-enabled box obstacles."""
        for obstacle in obstacles:
            half_extents = obstacle["half_extents"]
            spec.worldbody.add_geom(
                name=obstacle["name"],
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[obstacle["x"], obstacle["y"], half_extents[2]],
                size=half_extents,
                rgba=obstacle.get("rgba", [0.75, 0.2, 0.15, 1.0]),
                contype=1,
                conaffinity=1,
            )

    def _id(self, object_type: mujoco.mjtObj, name: str) -> int:
        """Return a named MuJoCo object's ID or raise an informative error."""
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"MuJoCo model is missing {object_type} '{name}'")
        return object_id

    @property
    def q(self) -> np.ndarray:
        """Current seven arm-joint positions in radians, returned as a copy."""
        return self.data.qpos[self._qpos_addresses].copy()

    @property
    def joint_limits(self) -> np.ndarray:
        """Arm joint limits as an ``(7, 2)`` array of radians."""
        return self._joint_bounds.copy()

    def forward_kinematics(self, q: np.ndarray) -> SitePose:
        """Return the Panda hand pose for ``q`` without changing live state."""
        configuration = np.asarray(q, dtype=float)
        if configuration.shape != (7,) or not np.all(np.isfinite(configuration)):
            raise ValueError("FK configuration must contain seven finite values")
        if np.any(configuration < self._joint_bounds[:, 0]) or np.any(
            configuration > self._joint_bounds[:, 1]
        ):
            raise ValueError("FK configuration is outside the arm joint limits")
        data = self._fk_data
        data.qpos[:] = self.data.qpos
        data.qpos[self._qpos_addresses] = configuration
        data.qpos[self._gripper_qpos_addresses] = self.gripper_open_joint_positions
        mujoco.mj_forward(self.model, data)
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, data.xmat[self._hand_body_id])
        return SitePose(data.xpos[self._hand_body_id].copy(), quaternion)

    def site_pose(self, name: str) -> SitePose:
        """Return a configured work-site frame pose in world coordinates.

        Args:
            name: Work-site name from the ``sites`` list in the scene YAML.

        Raises:
            KeyError: If ``name`` does not identify a configured work site.
        """
        if name not in self._site_ids:
            raise KeyError(f"unknown site {name!r}; available sites: {tuple(self._site_ids)}")
        site_id = self._site_ids[name]
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[site_id])
        return SitePose(self.data.site_xpos[site_id].copy(), quaternion)

    def clear_grasp_target(self) -> None:
        """Clear the current runtime grasp target, if one is active."""
        self.active_grasp_target = None
        self._active_site_index = None

    def advance_grasp_target(self) -> GraspTarget:
        """Replace the current target with a sample from the next work site.

        The site order cycles through the configured ``sites`` list. This
        method is used by the viewer's Enter key now and can also be called by
        future execution logic when the robot reaches its active target.

        Returns:
            The newly sampled target, including its source site and position.

        Raises:
            ValueError: If no sites are configured or a site's grasp region is
                too small for the configured sampling margin.
        """
        sites = self.config["sites"]
        if not sites:
            raise ValueError("cannot sample a grasp target without configured sites")

        self.clear_grasp_target()
        site_index = self._next_site_index
        target = self._sample_site_target(site_index)
        self._next_site_index = (site_index + 1) % len(sites)
        return target

    def resample_grasp_target(self) -> GraspTarget:
        """Sample another point within the currently active work site."""
        if self._active_site_index is None:
            raise ValueError("cannot resample because no work site is active")
        return self._sample_site_target(self._active_site_index)

    def _sample_site_target(self, site_index: int) -> GraspTarget:
        """Sample a configured site region without advancing the site cycle."""
        sites = self.config["sites"]
        site = sites[site_index]
        half_x, half_y, _ = map(float, site["half_extents"])
        margin = self.grasp_margin
        if not np.isfinite(margin) or margin < 0 or margin >= min(half_x, half_y):
            raise ValueError("grasp margin must be non-negative and smaller than site half-extents")

        position = np.array(
            [
                self.rng.uniform(float(site["x"]) - half_x + margin, float(site["x"]) + half_x - margin),
                self.rng.uniform(float(site["y"]) - half_y + margin, float(site["y"]) + half_y - margin),
                float(site["grasp_height"]),
            ],
            dtype=float,
        )
        self.active_grasp_target = GraspTarget(
            site["name"], position, self.grasp_orientation.copy()
        )
        self._active_site_index = site_index
        return self.active_grasp_target

    def inverse_kinematics(
        self,
        position: np.ndarray,
        start_q: np.ndarray | None = None,
        orientation: np.ndarray | None = None,
        *,
        tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        max_iterations: int = 500,
        damping: float = 0.05,
        max_joint_step: float = 0.1,
    ) -> np.ndarray | None:
        """Solve Panda hand pose IK using damped least squares.

        The target position represents the hand body's origin. When no target
        orientation is supplied, the configured grasp orientation is used. The
        live simulation state is not modified.

        Args:
            position: Desired world-frame hand position in meters.
            start_q: Optional initial arm configuration in radians. The current
                simulated arm configuration is used by default.
            orientation: Optional desired hand quaternion in MuJoCo ``(w, x,
                y, z)`` order.
            tolerance: Position error threshold in meters.
            orientation_tolerance: Angular error threshold in radians.
            max_iterations: Maximum number of DLS updates.
            damping: Positive damping factor for the Jacobian solve.
            max_joint_step: Maximum absolute change per joint per iteration,
                in radians.

        Returns:
            A seven-joint solution in radians, or ``None`` if the target does
            not converge within the iteration limit.

        Raises:
            ValueError: If inputs or solver parameters are invalid.
        """
        target = np.asarray(position, dtype=float)
        target_quaternion = (
            self.grasp_orientation.copy()
            if orientation is None
            else np.asarray(orientation, dtype=float).copy()
        )
        q = self.q if start_q is None else np.asarray(start_q, dtype=float).copy()
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("IK target must contain three finite position values")
        if (
            target_quaternion.shape != (4,)
            or not np.all(np.isfinite(target_quaternion))
            or np.linalg.norm(target_quaternion) <= 1e-12
        ):
            raise ValueError("IK orientation must be a finite nonzero quaternion")
        target_quaternion /= np.linalg.norm(target_quaternion)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("IK start_q must contain seven finite joint values")
        if (
            not np.isfinite(tolerance) or tolerance <= 0
            or not np.isfinite(orientation_tolerance) or orientation_tolerance <= 0
            or max_iterations <= 0
            or not np.isfinite(damping) or damping <= 0
            or not np.isfinite(max_joint_step) or max_joint_step <= 0
        ):
            raise ValueError("IK tolerance, damping, step size, and iteration count must be positive")
        if np.any(q < self._joint_bounds[:, 0]) or np.any(q > self._joint_bounds[:, 1]):
            raise ValueError("IK start_q is outside the arm joint limits")

        data = self._ik_data
        data.qpos[:] = self.data.qpos
        data.qpos[self._gripper_qpos_addresses] = self.gripper_open_joint_positions
        data.qvel[:] = 0.0
        jacobian = np.zeros((3, self.model.nv))
        angular_jacobian = np.zeros((3, self.model.nv))
        dof_addresses = self.model.jnt_dofadr[self._joint_ids]
        for _ in range(max_iterations):
            data.qpos[self._qpos_addresses] = q
            mujoco.mj_forward(self.model, data)
            position_error = target - data.xpos[self._hand_body_id]
            current_quaternion = np.zeros(4)
            mujoco.mju_mat2Quat(current_quaternion, data.xmat[self._hand_body_id])
            local_rotation_error = np.zeros(3)
            mujoco.mju_subQuat(
                local_rotation_error, target_quaternion, current_quaternion
            )
            rotation_error = (
                data.xmat[self._hand_body_id].reshape(3, 3) @ local_rotation_error
            )
            if (
                np.linalg.norm(position_error) <= tolerance
                and np.linalg.norm(rotation_error) <= orientation_tolerance
            ):
                return q.copy()

            mujoco.mj_jacBody(
                self.model,
                data,
                jacobian,
                angular_jacobian,
                self._hand_body_id,
            )
            orientation_weight = 0.25
            arm_jacobian = np.vstack(
                (
                    jacobian[:, dof_addresses],
                    orientation_weight * angular_jacobian[:, dof_addresses],
                )
            )
            error = np.concatenate(
                (position_error, orientation_weight * rotation_error)
            )
            delta_q = arm_jacobian.T @ np.linalg.solve(
                arm_jacobian @ arm_jacobian.T + damping**2 * np.eye(6), error
            )
            delta_q = np.clip(delta_q, -max_joint_step, max_joint_step)
            q = np.clip(
                q + delta_q,
                self._joint_bounds[:, 0],
                self._joint_bounds[:, 1],
            )
        return None

    def configuration_collisions(self, q: np.ndarray) -> tuple[Collision, ...]:
        """Return robot self-collisions and robot-to-scene contacts at ``q``.

        The checker evaluates a scratch MuJoCo data object, with the gripper
        held open. Contacts between two world-attached scene geoms are ignored.
        Configured environment geom margins provide clearance around pads and
        obstacles.

        Args:
            q: Seven arm joint positions in radians.

        Raises:
            ValueError: If ``q`` is malformed or outside the joint limits.
        """
        configuration = np.asarray(q, dtype=float)
        if configuration.shape != (7,) or not np.all(np.isfinite(configuration)):
            raise ValueError("collision-check configuration must contain seven finite values")
        if np.any(configuration < self._joint_bounds[:, 0]) or np.any(
            configuration > self._joint_bounds[:, 1]
        ):
            raise ValueError("collision-check configuration is outside the arm joint limits")

        data = self._collision_data
        data.qpos[:] = self.data.qpos
        data.qpos[self._qpos_addresses] = configuration
        data.qpos[self._gripper_qpos_addresses] = self.gripper_open_joint_positions
        data.qvel[:] = 0.0
        data.ctrl[self._actuator_ids] = configuration
        data.ctrl[self._gripper_actuator_id] = self.gripper_open_control
        mujoco.mj_forward(self.model, data)

        collisions = []
        for contact in data.contact[: data.ncon]:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            if body1 == 0 and body2 == 0:
                continue
            collisions.append(
                Collision(
                    body1=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body1) or "world",
                    body2=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body2) or "world",
                    geom1=geom1,
                    geom2=geom2,
                    distance=float(contact.dist),
                )
            )
        return tuple(collisions)

    def is_collision_free(self, q: np.ndarray) -> bool:
        """Return whether ``q`` is within limits and has no robot contacts."""
        try:
            return not self.configuration_collisions(q)
        except ValueError:
            return False

    def is_edge_collision_free(
        self,
        start_q: np.ndarray,
        end_q: np.ndarray,
        resolution: float = 0.04,
    ) -> bool:
        """Check interpolated joint configurations along a straight joint edge."""
        start = np.asarray(start_q, dtype=float)
        end = np.asarray(end_q, dtype=float)
        if (
            start.shape != (7,)
            or end.shape != (7,)
            or not np.all(np.isfinite(start))
            or not np.all(np.isfinite(end))
            or not np.isfinite(resolution)
            or resolution <= 0
        ):
            return False
        steps = max(1, int(np.ceil(np.linalg.norm(end - start) / resolution)))
        return all(
            self.is_collision_free(start + (end - start) * (index / steps))
            for index in range(steps + 1)
        )

    def reset(self, q: np.ndarray | None = None) -> None:
        """Reset MuJoCo and set the arm and position actuators to ``q``.

        Args:
            q: Optional seven-joint configuration in radians. The configured
                home pose is used when omitted.

        Raises:
            ValueError: If ``q`` does not contain seven finite values.
        """
        configuration = self.home_q if q is None else np.asarray(q, dtype=float)
        if configuration.shape != (7,) or not np.all(np.isfinite(configuration)):
            raise ValueError("robot configuration must contain seven finite joint values")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qpos_addresses] = configuration
        self.data.qvel[self._dof_addresses] = 0.0
        self.data.qpos[self._gripper_qpos_addresses] = self.gripper_open_joint_positions
        self.data.ctrl[self._actuator_ids] = configuration
        self.data.ctrl[self._gripper_actuator_id] = self.gripper_open_control
        mujoco.mj_forward(self.model, self.data)
        self.clear_grasp_target()
        self._next_site_index = 0
        self._active_site_index = None

    def command(self, q: np.ndarray) -> None:
        """Set the seven position-actuator targets without teleporting the arm.

        Args:
            q: Desired joint positions in radians.

        Raises:
            ValueError: If ``q`` does not contain seven finite values.
        """
        configuration = np.asarray(q, dtype=float)
        if configuration.shape != (7,) or not np.all(np.isfinite(configuration)):
            raise ValueError("robot command must contain seven finite joint values")
        self.data.ctrl[self._actuator_ids] = configuration

    def step(self) -> None:
        """Advance the MuJoCo simulation by one configured timestep."""
        mujoco.mj_step(self.model, self.data)
