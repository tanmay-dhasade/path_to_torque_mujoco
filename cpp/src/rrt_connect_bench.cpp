#include "panda_planning/rrt_connect.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr double kEdgeResolution = 0.02;
std::size_t validity_samples = 0;

double norm(const panda_planning::Configuration& vector) {
  double squared = 0.0;
  for (double value : vector) squared += value * value;
  return std::sqrt(squared);
}

bool state_is_free(const panda_planning::Configuration& q) {
  ++validity_samples;
  for (double value : q) {
    if (value < -1.0 || value > 1.0) return false;
  }
  const bool inside_obstacle = q[0] > -0.15 && q[0] < 0.15 &&
                               q[1] > -0.3 && q[1] < 0.3;
  return !inside_obstacle;
}

bool edge_is_free(const panda_planning::Configuration& start,
                  const panda_planning::Configuration& goal) {
  panda_planning::Configuration delta(start.size());
  double squared_distance = 0.0;
  for (std::size_t i = 0; i < start.size(); ++i) {
    delta[i] = goal[i] - start[i];
    squared_distance += delta[i] * delta[i];
  }
  const double distance = std::sqrt(squared_distance);
  const auto steps = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(distance / kEdgeResolution)));
  for (std::size_t step = 0; step <= steps; ++step) {
    const double fraction = static_cast<double>(step) / static_cast<double>(steps);
    panda_planning::Configuration q(start.size());
    for (std::size_t joint = 0; joint < start.size(); ++joint)
      q[joint] = start[joint] + fraction * delta[joint];
    if (!state_is_free(q)) return false;
  }
  return true;
}

double path_length(const std::vector<panda_planning::Configuration>& path) {
  double length = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    panda_planning::Configuration delta(path[i].size());
    for (std::size_t joint = 0; joint < delta.size(); ++joint)
      delta[joint] = path[i][joint] - path[i - 1][joint];
    length += norm(delta);
  }
  return length;
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint64_t seed = argc > 1 ? std::stoull(argv[1]) : 2026;
  panda_planning::Bounds bounds(7, {-1.0, 1.0});
  panda_planning::Configuration start(7, 0.0);
  panda_planning::Configuration goal(7, 0.0);
  start[0] = -0.8;
  goal[0] = 0.8;
  panda_planning::RRTConnect planner(bounds, edge_is_free, 0.2, 3000, 0.15,
                                     seed);
  const auto result = planner.plan(start, goal);
  const std::size_t planning_validity_samples = validity_samples;
  if (result.success) {
    if (result.path.empty()) return 2;
    auto start_error = result.path.front();
    auto goal_error = result.path.back();
    for (std::size_t i = 0; i < start.size(); ++i) {
      start_error[i] -= start[i];
      goal_error[i] -= goal[i];
    }
    if (norm(start_error) > 1e-10) return 2;
    if (norm(goal_error) > 1e-10) return 3;
    for (std::size_t i = 1; i < result.path.size(); ++i) {
      if (!edge_is_free(result.path[i - 1], result.path[i])) return 4;
    }
  }
  validity_samples = planning_validity_samples;
  std::cout.precision(12);
  std::cout << (result.success ? "success" : "failed") << ','
            << result.planning_time << ','
            << (result.success ? path_length(result.path) : 0.0) << ','
            << result.path.size() << ',' << result.iterations << ','
            << validity_samples << '\n';
  return 0;
}
