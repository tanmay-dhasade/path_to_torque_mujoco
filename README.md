# Path to Torque MuJoCo

Project for developing a trajectory generation and motion planning stack for a
Franka Panda in MuJoCo. Work begins with a Python implementation of joint-space
RRT-Connect and TOPPRA-style time parameterization, followed by a C++ port and
benchmarks against Python and OMPL.

## Project definition

See [the planning problem](docs/PROBLEM_DEFINITION.md) for the system boundary,
task cycle, assumptions, success criteria, and decisions to settle.

## Environment

The initial MuJoCo scene loads the Franka Panda model, adds two work-site pads
with named grasp sites, and opens a passive viewer. Setup and launch steps are
in [the environment guide](docs/ENVIRONMENT.md).
