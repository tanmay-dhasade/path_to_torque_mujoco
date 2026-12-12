"""Interactive viewer loop for the Panda MuJoCo environment."""

from __future__ import annotations

import time

import glfw
import mujoco.viewer
import numpy as np

from panda_planning.session import PlanningSession


def run_viewer(session: PlanningSession) -> None:
    """Run the environment in MuJoCo's passive interactive viewer.

    The loop advances trajectory execution, steps MuJoCo, synchronizes the
    viewer, then waits for the remainder of the model timestep to approximate
    real-time playback. It returns when the viewer window closes.

    Args:
        session: Planning session whose environment is displayed. Enter samples
            the next target, solves IK, validates the goal, and runs RRT-Connect.
    """
    environment = session.environment
    viewer_handle = None

    def on_key(key: int) -> None:
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            session.plan_next_target()
        elif key == glfw.KEY_Q and viewer_handle is not None:
            viewer_handle.close()

    with mujoco.viewer.launch_passive(
        environment.model,
        environment.data,
        key_callback=on_key,
    ) as viewer:
        viewer_handle = viewer
        rendered_generation = -1
        while viewer.is_running():
            started = time.perf_counter()
            session.step()
            environment.step()
            if session.generation != rendered_generation:
                _sync_planning_visuals(viewer, session)
                rendered_generation = session.generation
            viewer.sync()
            remaining = environment.model.opt.timestep - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)


def _sync_planning_visuals(viewer, session: PlanningSession) -> None:
    """Draw the sampled target and planned end-effector path in the viewer."""
    user_scene = viewer.user_scn
    if user_scene is None or user_scene.maxgeom == 0:
        return

    target = session.environment.active_grasp_target
    path = session.end_effector_path
    with viewer.lock():
        geom_index = 0
        if target is not None and geom_index < user_scene.maxgeom:
            mujoco.mjv_initGeom(
                user_scene.geoms[geom_index],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.02, 0.0, 0.0]),
                target.position,
                np.eye(3).flatten(),
                np.array([0.2, 0.9, 0.25, 1.0], dtype=np.float32),
            )
            geom_index += 1

        if path is not None and len(path) > 1:
            segment_count = min(len(path) - 1, user_scene.maxgeom - geom_index)
            if segment_count > 0:
                indices = np.linspace(0, len(path) - 1, segment_count + 1, dtype=int)
                for start_index, end_index in zip(indices, indices[1:]):
                    geom = user_scene.geoms[geom_index]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_LINE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).flatten(),
                        np.array([0.15, 0.55, 1.0, 1.0], dtype=np.float32),
                    )
                    mujoco.mjv_connector(
                        geom,
                        mujoco.mjtGeom.mjGEOM_LINE,
                        3.0,
                        path[start_index],
                        path[end_index],
                    )
                    geom_index += 1
        user_scene.ngeom = geom_index
