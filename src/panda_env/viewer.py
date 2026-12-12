"""Interactive viewer loop for the Panda MuJoCo environment."""

from __future__ import annotations

import time

import glfw
import mujoco.viewer
import numpy as np

from panda_env.environment import PandaEnvironment


def run_viewer(environment: PandaEnvironment) -> None:
    """Run the environment in MuJoCo's passive interactive viewer.

    The loop advances one simulation step, synchronizes the viewer, then waits
    for the remainder of the model timestep to approximate real-time playback.
    It returns when the viewer window closes.

    Args:
        environment: Initialized environment whose model and data the viewer
            displays and whose ``step`` method advances the simulation.
    """
    viewer_handle = None

    def on_key(key: int) -> None:
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            environment.advance_grasp_target()
        elif key == glfw.KEY_Q and viewer_handle is not None:
            viewer_handle.close()

    with mujoco.viewer.launch_passive(
        environment.model,
        environment.data,
        key_callback=on_key,
    ) as viewer:
        viewer_handle = viewer
        while viewer.is_running():
            started = time.perf_counter()
            environment.step()
            _sync_target_marker(viewer, environment)
            viewer.sync()
            remaining = environment.model.opt.timestep - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)


def _sync_target_marker(viewer, environment: PandaEnvironment) -> None:
    """Show the current sampled target as a green sphere in the user scene."""
    user_scene = viewer.user_scn
    if user_scene is None or user_scene.maxgeom == 0:
        return

    target = environment.active_grasp_target
    with viewer.lock():
        if target is None:
            user_scene.ngeom = 0
            return

        mujoco.mjv_initGeom(
            user_scene.geoms[0],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.02, 0.0, 0.0]),
            target.position,
            np.eye(3).flatten(),
            np.array([0.2, 0.9, 0.25, 1.0], dtype=np.float32),
        )
        user_scene.ngeom = 1
