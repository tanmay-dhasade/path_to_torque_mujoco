# MuJoCo environment

## Included scene

The project-owned environment loads the `franka_emika_panda` model through
`mujoco_menagerie`, then adds two collision-enabled work-site pads, an
invisible named MuJoCo frame on each pad, and a collision-enabled block between
the pads. The frames identify work areas; they are not grasp targets. Grasp
poses are sampled at runtime and visualized as planning targets. Press Enter
to sample the next target, solve IK, check the goal, and run joint-space
RRT-Connect from the current arm configuration. Invalid IK or colliding goals
are resampled within that site up to `planner.target_attempts`. Press Enter
again to replace the target and plan to the other site. The site order cycles. The viewer shows
the target and planned end-effector route; the robot remains at its current
configuration because trajectory generation and execution are not implemented
yet. The robot starts at its configured seven-joint home pose, with position
actuators holding that pose.

The sites, obstacle, grasp sampling margin, and robot settings are in
`config/scene.yaml`. Grasp positions are sampled uniformly inside each pad's
XY bounds, inset by the configured margin, at its configured grasp height.
All grasp targets share the configured `grasp_orientation_wxyz` quaternion.
Lengths are in meters,
angles are in radians in code (home angles are supplied in degrees), and
simulation time is controlled by MuJoCo's model timestep.

## Python setup

Use Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Start the scene and viewer with:

```bash
python scripts/scene.py
```

Close the viewer window to stop the simulation. The model package provides the
Panda assets; the project does not duplicate those assets.

Run the environment and planning checks with:

```bash
python -m unittest discover -s tests -v
```

## Environment API

`PandaEnvironment` owns the compiled MuJoCo model and data. It exposes the
robot's seven arm joint coordinates and the two site poses by name. Its `step`
method advances the simulation by one MuJoCo step. Scene setup is separate from
the planner, trajectory parameterizer, and viewer.

The environment also provides pose IK and configuration collision checks:

- `inverse_kinematics(position, orientation=...)` uses damped least squares on
  the Panda hand body. It returns a joint configuration or `None` if it does
  not converge. An IK result still needs a collision check.
- `configuration_collisions(q)` returns robot self-contacts and contacts
  between the robot and scene geometry. It checks the arm with the gripper held
  open and applies the configured scene-geometry clearance margin.
- `is_collision_free(q)` returns `False` for out-of-limit configurations or
  any reported robot contact.

These checks evaluate scratch MuJoCo data, so they do not move the live viewer
state. `is_edge_collision_free(start_q, end_q, resolution)` interpolates in
joint space and checks each sampled configuration. RRT-Connect uses that method
for every proposed edge. Its implementation is in
`src/panda_planning/rrt_connect.py`; the viewer-to-environment planning flow is
in `src/panda_planning/session.py`.
