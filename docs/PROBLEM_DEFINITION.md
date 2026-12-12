# Planning problem definition

## Objective

Develop a reproducible motion-planning and trajectory-generation stack for a
Franka Emika Panda in MuJoCo. The first implementation is Python, followed by a
C++ implementation. Benchmark both against an OMPL baseline using the same
robot, scene, start/goal cases, collision checks, and termination criteria.

## Initial task

The scene contains two work sites, each represented by a MuJoCo site/frame and
a graspable workspace region. At the beginning of a cycle, sample one valid
grasp target for each site. The robot visits the two targets in alternating
order, planning from its current joint configuration to the next target, and
continues until stopped by the user or a configured trial limit.

Each target is a tool/end-effector pose. Inverse kinematics produces a goal
joint configuration (or a set of candidates); the path planner searches in the
Panda's seven-dimensional arm joint space. The initial planner is bidirectional
RRT-Connect. A geometric joint path is then time-parameterized subject to joint
velocity and acceleration limits and executed by MuJoCo position actuators.

The initial scope is arm motion between grasp poses. Gripper grasp/release
physics, object attachment and transport are outside the first milestone unless
needed to define the site target. The robot should reach and settle at the
target pose before the next leg is planned.

## Inputs and outputs

**Inputs**

- MuJoCo model, robot state, joint bounds, and actuator configuration.
- Two site frames and their grasp pose sampling regions.
- Obstacle geometry and collision policy.
- Start state, planning parameters, timing limits, and random seed.
- A stop condition for repeated site visits.

**Outputs**

- A valid goal joint configuration for the selected grasp pose.
- A collision-checked joint-space path, or a reported planning failure.
- A time-parameterized joint trajectory satisfying configured kinematic limits.
- Execution result and per-stage timing/quality metrics.

## Required constraints

1. Joint configurations remain within the Panda arm's limits.
2. Start and goal configurations are valid under the declared collision policy.
3. Every checked path segment is collision-free at the configured resolution.
4. The generated trajectory respects configured joint velocity and
   acceleration bounds; actuator tracking and physical torque constraints are
   measured separately.
5. Failed IK, planning, parameterization, and execution are explicit outcomes,
   not silently accepted motions.
6. Python, C++, and OMPL comparisons use equivalent problem instances and
   report the same metrics.

## Initial assumptions

- Planning state: seven arm joint positions; gripper state is held fixed.
- Task space: each site provides a target pose for the Panda hand/tool frame.
- Sites are visited in alternating order. Both grasp targets are sampled at
  cycle setup, though only the next target is planned/executed at a time.
- Planning and timing happen from the measured/current simulated joint state
  for each leg.
- The first milestone uses a deterministic seed and a fixed scene for
  reproducible comparisons.
- “TOPPRA from scratch” means implementing the TOPPRA algorithm in our code,
  rather than merely using a wrapper. We should verify the algorithmic
  formulation against primary references before implementation; the reference
  prototype's NumPy reachability pass is not assumed to be TOPPRA-equivalent.

## Success criteria

- The robot repeatedly reaches both site targets without collision in the
  nominal scene.
- Runs are reproducible with fixed seeds and produce structured logs.
- A path is only reported successful if it passes validity checking and its
  executed trajectory meets declared arrival/settling tolerances.
- Benchmark reports success rate, planning time, time-parameterization time,
  total compute time, path length, trajectory duration, and execution error.
- Benchmark methodology clearly separates planner-only cost from the full
  planning-to-execution pipeline.

## Decisions to resolve before implementation

1. What exactly does “simultaneously” mean: sample both site poses at cycle
   start (current working assumption), or solve both IK targets concurrently?
2. Are site targets fixed tool poses, sampled position plus fixed orientation,
   or grasp regions that should yield multiple IK candidates?
3. Which Panda hand/tool frame and grasp orientation should define the targets?
4. Should the robot merely visit targets, or should gripper closure and object
   transfer be part of the task?
5. Which geometry is collision-enabled: site surfaces, the Panda hand/fingers,
   carried objects, and any table or fixtures?
6. What are the accepted IK position/orientation tolerances and arrival/settling
   tolerances?
7. Which joint velocity/acceleration limits are the shared benchmark limits?
8. What is the stop condition (manual stop, number of cycles, or wall-clock
   duration)?
9. Should path smoothing/blending be included in the first benchmark, and must
   every smoothed edge be revalidated?

## Staged milestones

1. Freeze the task and collision semantics; reproduce and inspect the reference
   environment.
2. Build a minimal owned MuJoCo scene and validate robot/site coordinates.
3. Establish IK and collision validity checks.
4. Implement and validate Python RRT-Connect.
5. Implement TOPPRA and validate limit satisfaction on known paths.
6. Execute repeated site-to-site legs and log failures and metrics.
7. Port the same interfaces and scenarios to C++.
8. Add OMPL using the same state space and validity checker.
9. Run reproducible benchmarks and document results.
