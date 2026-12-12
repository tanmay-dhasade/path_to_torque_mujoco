# MuJoCo environment

## Included scene

The project-owned environment loads the `franka_emika_panda` model through
`mujoco_menagerie`, then adds two collision-enabled work-site pads, an
invisible named MuJoCo frame on each pad, and a collision-enabled block between
the pads. The frames identify work areas; they are not grasp targets. Grasp
poses are sampled at runtime and visualized as planning targets. Press Enter
to sample the next target, solve IK, validate the goal, and plan with
joint-space RRT-Connect. Invalid IK or colliding goals are resampled within
that site up to `planner.target_attempts`. A successful path is shortened with
collision-checked shortcuts and rounded with collision-checked quadratic corner
blends. The optimized path is parameterized by the project-owned, discrete
TOPPRA implementation and sent to the Panda's position actuators. It computes
a reachable squared-speed profile under the configured joint velocity and
acceleration limits. The raw RRT path and optimization timing are retained for
comparison. After the robot settles at
the target, the session clears that target and plans the next site
automatically. The site order cycles until the viewer is closed. The viewer
shows the active target and planned end-effector route. The robot starts at its
configured seven-joint home pose, with position actuators holding that pose.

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
method advances the simulation by one MuJoCo step.

The environment also provides pose IK and configuration collision checks:

- `inverse_kinematics(position, orientation=...)` uses damped least squares on
  the Panda hand body. It returns a joint configuration or `None` if it does
  not converge. An IK result still needs a collision check.
- `configuration_collisions(q)` returns robot self-contacts and contacts
  between the robot and scene geometry. It checks the arm with the gripper held
  open and applies the configured scene-geometry clearance margin.
- `is_collision_free(q)` returns `False` for out-of-limit configurations or
  any reported robot contact.

Planning uses a 2.5 cm margin around site pads and a 5 cm margin around the
center obstacle. Execution stops at 2.5 cm from both. Clearance is measured
with MuJoCo geometry-distance queries, so safety margins do not change physical
contact behavior. The Panda base's contact with the floor is explicitly
allowed. Joint-space edges are checked every 0.02 rad. TOPPRA uses the
configured joint velocity and acceleration limits and samples the smoothed path
at `execution.max_path_step`. Runtime collision checks continue during
execution. A positive reported distance means execution stopped before physical
contact.

These checks evaluate scratch MuJoCo data, so they do not move the live viewer
state. `is_edge_collision_free(start_q, end_q, resolution)` interpolates in
joint space and checks each sampled configuration. RRT-Connect uses that method
for every proposed edge. Its implementation is in
`src/panda_planning/rrt_connect.py`; the viewer-to-environment planning flow is
in `src/panda_planning/session.py`.

The time parameterizer is implemented in `src/panda_planning/toppra.py` without
the external TOPPRA package. It applies discretized forward reachability and
backward controllability passes to a joint-space path. Acceleration constraints
are evaluated at the start, midpoint, and end of each discretized interval. The
execution loop monitors collisions and checks whether the arm settles within
the configured joint tolerance before starting the next leg.
