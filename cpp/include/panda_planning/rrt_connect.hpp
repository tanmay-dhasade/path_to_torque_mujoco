#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace panda_planning {

using Configuration = std::vector<double>;
using Bounds = std::vector<std::pair<double, double>>;
using EdgeValidator =
    std::function<bool(const Configuration&, const Configuration&)>;

struct PlanResult {
  bool success{false};
  std::vector<Configuration> path;
  std::size_t iterations{0};
  double planning_time{0.0};
};

class RRTConnect {
 public:
  RRTConnect(Bounds bounds, EdgeValidator edge_free, double step_size = 0.2,
             std::size_t max_iterations = 3000, double goal_bias = 0.15,
             std::uint64_t seed = 0);

  PlanResult plan(const Configuration& start, const Configuration& goal);

 private:
  struct Tree;
  enum class ExtendStatus { kTrapped, kAdvanced, kReached };

  bool within_bounds(const Configuration& configuration) const;
  std::pair<ExtendStatus, std::size_t> extend(Tree& tree,
                                               const Configuration& target);
  std::pair<ExtendStatus, std::size_t> connect(Tree& tree,
                                                const Configuration& target);
  static std::vector<Configuration> join_paths(const Tree& first,
                                                std::size_t first_index,
                                                const Tree& second,
                                                std::size_t second_index,
                                                bool first_is_start_tree);

  Bounds bounds_;
  EdgeValidator edge_free_;
  double step_size_;
  std::size_t max_iterations_;
  double goal_bias_;
  std::mt19937_64 rng_;
};

}  // namespace panda_planning
