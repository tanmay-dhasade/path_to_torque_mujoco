#include <ompl/base/ProblemDefinition.h>
#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <ompl/util/RandomNumbers.h>

#include <chrono>
#include <iostream>
#include <memory>

#include <cstddef>

namespace ob = ompl::base;
namespace og = ompl::geometric;

int main(int argc, char** argv) {
  const double timeout = argc > 1 ? std::stod(argv[1]) : 2.0;
  const auto seed = argc > 2 ? static_cast<std::uint_fast32_t>(std::stoul(argv[2])) : 2026U;
  ompl::RNG::setSeed(seed);
  auto space = std::make_shared<ob::RealVectorStateSpace>(7);
  ob::RealVectorBounds bounds(7);
  bounds.setLow(-1.0);
  bounds.setHigh(1.0);
  space->setBounds(bounds);

  og::SimpleSetup setup(space);
  std::size_t validity_samples = 0;
  setup.setStateValidityChecker([&validity_samples](const ob::State* state) {
    ++validity_samples;
    const auto* q = state->as<ob::RealVectorStateSpace::StateType>();
    // A fixed rectangular configuration-space obstacle gives a repeatable
    // 7D RRT-Connect planning problem.
    return !(q->values[0] > -0.15 && q->values[0] < 0.15 &&
             q->values[1] > -0.3 && q->values[1] < 0.3);
  });
  setup.getSpaceInformation()->setStateValidityCheckingResolution(
      0.02 / space->getMaximumExtent());

  ob::ScopedState<> start(space), goal(space);
  for (unsigned int joint = 0; joint < 7; ++joint) {
    start[joint] = 0.0;
    goal[joint] = 0.0;
  }
  start[0] = -0.8;
  goal[0] = 0.8;
  setup.setStartAndGoalStates(start, goal);
  auto planner = std::make_shared<og::RRTConnect>(setup.getSpaceInformation());
  planner->setRange(0.2);
  setup.setPlanner(planner);
  setup.setup();

  const auto started = std::chrono::steady_clock::now();
  const ob::PlannerStatus status = setup.solve(timeout);
  const auto finished = std::chrono::steady_clock::now();
  const double elapsed = std::chrono::duration<double>(finished - started).count();
  if (!status) {
    std::cout.precision(12);
    std::cout << "failed," << elapsed << ",0,0," << validity_samples << '\n';
    return 0;
  }
  const auto& path = setup.getSolutionPath();
  std::cout.precision(12);
  std::cout << "success," << elapsed << ',' << path.getStateCount() << ','
            << path.length() << ',' << validity_samples << '\n';
  return 0;
}
