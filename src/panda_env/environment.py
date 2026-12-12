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
    """World-frame pose of a named grasp site.

    Attributes:
        position: Site position in meters, as an ``(x, y, z)`` NumPy array.
        quaternion: Site orientation in MuJoCo ``(w, x, y, z)`` order.
    """

    position: np.ndarray
    quaternion: np.ndarray


@dataclass(frozen=True)
class GraspTarget:
    """Sampled grasp point in a work site's world-frame region."""

    site_name: str
    position: np.ndarray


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
        self.home_q = np.deg2rad(np.asarray(robot_config["home_q_degrees"], dtype=float))
        if len(self.joint_names) != 7 or len(self.actuator_names) != 7 or self.home_q.shape != (7,):
            raise ValueError("the Panda configuration must specify seven arm joints and actuators")

        spec = menagerie.get(robot_config["model"]).spec()
        self._add_work_sites(spec, self.config["sites"])
        self._add_obstacles(spec, self.config.get("obstacles", []))
        self.model = spec.compile()
        self.model.opt.timestep = float(self.config["simulation"]["timestep"])
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.config["simulation"].get("seed", 0))
        self.grasp_margin = float(self.config["simulation"].get("grasp_margin", 0.0))
        self._next_site_index = 0
        self.active_grasp_target: GraspTarget | None = None

        self._joint_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names])
        self._qpos_addresses = self.model.jnt_qposadr[self._joint_ids].copy()
        self._dof_addresses = self.model.jnt_dofadr[self._joint_ids].copy()
        self._actuator_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.actuator_names])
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

    def site_pose(self, name: str) -> SitePose:
        """Return a configured work-site frame pose in world coordinates.

        Args:
            name: Work-site name from the ``sites`` list in the scene YAML.

        Raises:
            KeyError: If ``name`` does not identify a configured grasp site.
        """
        if name not in self._site_ids:
            raise KeyError(f"unknown site {name!r}; available sites: {tuple(self._site_ids)}")
        site_id = self._site_ids[name]
        return SitePose(self.data.site_xpos[site_id].copy(), self.data.site_xquat[site_id].copy())

    def clear_grasp_target(self) -> None:
        """Clear the current runtime grasp target, if one is active."""
        self.active_grasp_target = None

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
        site = sites[self._next_site_index]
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
        self.active_grasp_target = GraspTarget(site["name"], position)
        self._next_site_index = (self._next_site_index + 1) % len(sites)
        return self.active_grasp_target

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
        self.data.ctrl[self._actuator_ids] = configuration
        mujoco.mj_forward(self.model, self.data)
        self.clear_grasp_target()
        self._next_site_index = 0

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
