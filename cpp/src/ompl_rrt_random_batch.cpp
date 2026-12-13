#include <ompl/base/ProblemDefinition.h>
#include <ompl/base/ScopedState.h>
#include <ompl/base/PlannerTerminationCondition.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <ompl/util/RandomNumbers.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace ob = ompl::base;
namespace og = ompl::geometric;

namespace {

std::vector<double> read_row(const std::string& line) {
  std::stringstream stream(line);
  std::vector<double> row;
  std::string value;
  while (std::getline(stream, value, ',')) row.push_back(std::stod(value));
  return row;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: ompl_rrt_random_batch PAIRS.csv BASE_SEED TIMEOUT_SECONDS\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "could not open pair CSV\n";
    return 2;
  }
  const std::uint64_t base_seed = std::stoull(argv[2]);
  const double timeout = std::stod(argv[3]);
  std::string line;
  std::size_t case_index = 0;
  std::cout.precision(12);
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto row = read_row(line);
    if (row.size() != 14) {
      std::cerr << "each row must contain 14 joint values\n";
      return 2;
    }
    ompl::RNG::setSeed(static_cast<std::uint_fast32_t>(base_seed + case_index));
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
      return !(q->values[0] > -0.15 && q->values[0] < 0.15 &&
               q->values[1] > -0.3 && q->values[1] < 0.3);
    });
    setup.getSpaceInformation()->setStateValidityCheckingResolution(
        0.02 / space->getMaximumExtent());

    ob::ScopedState<> start(space), goal(space);
    for (unsigned int joint = 0; joint < 7; ++joint) {
      start[joint] = row[joint];
      goal[joint] = row[joint + 7];
    }
    setup.setStartAndGoalStates(start, goal);
    auto planner = std::make_shared<og::RRTConnect>(setup.getSpaceInformation());
    planner->setRange(0.2);
    setup.setPlanner(planner);
    setup.setup();

    const auto started = std::chrono::steady_clock::now();
    const auto status = setup.solve(ob::timedPlannerTerminationCondition(timeout));
    const auto finished = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(finished - started).count();
    if (!status) {
      std::cout << "failed," << elapsed << ",0,0," << validity_samples << '\n';
    } else {
      const auto& path = setup.getSolutionPath();
      std::cout << "success," << elapsed << ',' << path.length() << ','
                << path.getStateCount() << ',' << validity_samples << '\n';
    }
    ++case_index;
  }
  return 0;
}
