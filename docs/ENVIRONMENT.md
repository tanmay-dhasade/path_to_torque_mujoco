# MuJoCo environment

## Included scene

The project-owned environment loads the `franka_emika_panda` model through
`mujoco_menagerie`, then adds two collision-enabled work-site pads, an
invisible named MuJoCo frame on each pad, and a collision-enabled block between
the pads. The frames identify work areas; they are not grasp targets. Grasp
poses are sampled at runtime and visualized as planning targets. Press Enter
to sample a target on the next site; pressing Enter again clears the displayed
target and samples on the other site. The site order cycles. For now this is a
manual step because motion planning and execution are not implemented yet. The
same target-advance method can be called automatically after a future executor
confirms arrival. The robot starts at its configured seven-joint home pose,
with position actuators holding that pose.

The sites, obstacle, grasp sampling margin, and robot settings are in
`config/scene.yaml`. Grasp positions are sampled uniformly inside each pad's
XY bounds, inset by the configured margin, at its configured grasp height.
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

## Environment API

`PandaEnvironment` owns the compiled MuJoCo model and data. It exposes the
robot's seven arm joint coordinates and the two site poses by name. Its `step`
method advances the simulation by one MuJoCo step. Scene setup is separate from
the planner, trajectory parameterizer, and viewer.
