#include "panda_planning/rrt_connect.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kEdgeResolution = 0.02;

double norm(const std::vector<double>& vector) {
  double squared = 0.0;
  for (double value : vector) squared += value * value;
  return std::sqrt(squared);
}

bool state_is_free(const panda_planning::Configuration& q,
                   std::size_t& validity_samples) {
  ++validity_samples;
  for (double value : q) {
    if (value < -1.0 || value > 1.0) return false;
  }
  return !(q[0] > -0.15 && q[0] < 0.15 && q[1] > -0.3 && q[1] < 0.3);
}

bool edge_is_free(const panda_planning::Configuration& start,
                  const panda_planning::Configuration& goal,
                  std::size_t& validity_samples) {
  std::vector<double> delta(start.size());
  double squared_distance = 0.0;
  for (std::size_t i = 0; i < start.size(); ++i) {
    delta[i] = goal[i] - start[i];
    squared_distance += delta[i] * delta[i];
  }
  const std::size_t steps = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(std::sqrt(squared_distance) /
                                            kEdgeResolution)));
  for (std::size_t step = 0; step <= steps; ++step) {
    const double fraction = static_cast<double>(step) / steps;
    auto q = start;
    for (std::size_t joint = 0; joint < q.size(); ++joint)
      q[joint] += fraction * delta[joint];
    if (!state_is_free(q, validity_samples)) return false;
  }
  return true;
}

std::vector<double> read_row(const std::string& line) {
  std::stringstream stream(line);
  std::vector<double> row;
  std::string value;
  while (std::getline(stream, value, ',')) row.push_back(std::stod(value));
  return row;
}

double path_length(const std::vector<panda_planning::Configuration>& path) {
  double length = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    std::vector<double> delta(path[i].size());
    for (std::size_t j = 0; j < delta.size(); ++j)
      delta[j] = path[i][j] - path[i - 1][j];
    length += norm(delta);
  }
  return length;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: rrt_connect_random_batch PAIRS.csv BASE_SEED\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "could not open pair CSV\n";
    return 2;
  }
  const std::uint64_t base_seed = std::stoull(argv[2]);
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
    panda_planning::Configuration start(row.begin(), row.begin() + 7);
    panda_planning::Configuration goal(row.begin() + 7, row.end());
    std::size_t validity_samples = 0;
    auto edge_validator = [&validity_samples](const auto& a, const auto& b) {
      return edge_is_free(a, b, validity_samples);
    };
    panda_planning::Bounds bounds(7, {-1.0, 1.0});
    panda_planning::RRTConnect planner(std::move(bounds), edge_validator, 0.2,
                                       3000, 0.15, base_seed + case_index);
    const auto result = planner.plan(start, goal);
    const auto measured_validity_samples = validity_samples;

    bool valid_path = result.success && !result.path.empty();
    if (valid_path) {
      for (std::size_t joint = 0; joint < 7; ++joint) {
        if (std::abs(result.path.front()[joint] - start[joint]) > 1e-10 ||
            std::abs(result.path.back()[joint] - goal[joint]) > 1e-10)
          valid_path = false;
      }
      for (std::size_t i = 1; valid_path && i < result.path.size(); ++i)
        valid_path = edge_is_free(result.path[i - 1], result.path[i], validity_samples);
    }
    if (result.success && !valid_path) {
      std::cerr << "C++ planner returned an invalid path on case " << case_index
                << '\n';
      return 3;
    }
    std::cout << (result.success ? "success" : "failed") << ','
              << result.planning_time << ','
              << (result.success ? path_length(result.path) : 0.0) << ','
              << result.path.size() << ',' << result.iterations << ','
              << measured_validity_samples << '\n';
    ++case_index;
  }
  return 0;
}
