#include "panda_planning/rrt_connect.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace panda_planning {
namespace {

constexpr double kEpsilon = 1e-10;

double distance(const Configuration& lhs, const Configuration& rhs) {
  double squared = 0.0;
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    const double delta = lhs[i] - rhs[i];
    squared += delta * delta;
  }
  return std::sqrt(squared);
}

bool same_configuration(const Configuration& lhs, const Configuration& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (std::abs(lhs[i] - rhs[i]) > kEpsilon) return false;
  }
  return true;
}

}  // namespace

struct RRTConnect::Tree {
  explicit Tree(const Configuration& root) : nodes{root}, parents{no_parent} {}

  std::size_t nearest_index(const Configuration& target) const {
    std::size_t nearest = 0;
    double nearest_distance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const double candidate_distance = distance(nodes[i], target);
      if (candidate_distance < nearest_distance) {
        nearest = i;
        nearest_distance = candidate_distance;
      }
    }
    return nearest;
  }

  std::size_t add(const Configuration& configuration, std::size_t parent) {
    nodes.push_back(configuration);
    parents.push_back(parent);
    return nodes.size() - 1;
  }

  std::vector<Configuration> path_to_root(std::size_t index) const {
    std::vector<Configuration> path;
    while (index != no_parent) {
      path.push_back(nodes[index]);
      index = parents[index];
    }
    return path;
  }

  static constexpr std::size_t no_parent = std::numeric_limits<std::size_t>::max();
  std::vector<Configuration> nodes;
  std::vector<std::size_t> parents;
};

RRTConnect::RRTConnect(Bounds bounds, EdgeValidator edge_free, double step_size,
                       std::size_t max_iterations, double goal_bias,
                       std::uint64_t seed)
    : bounds_(std::move(bounds)),
      edge_free_(std::move(edge_free)),
      step_size_(step_size),
      max_iterations_(max_iterations),
      goal_bias_(goal_bias),
      rng_(seed) {
  if (bounds_.empty()) throw std::invalid_argument("bounds must not be empty");
  if (!edge_free_) throw std::invalid_argument("edge validator must be callable");
  if (!std::isfinite(step_size_) || step_size_ <= 0.0)
    throw std::invalid_argument("step size must be finite and positive");
  if (!std::isfinite(goal_bias_) || goal_bias_ < 0.0 || goal_bias_ > 1.0)
    throw std::invalid_argument("goal bias must be in [0, 1]");
  for (const auto& bound : bounds_) {
    if (!std::isfinite(bound.first) || !std::isfinite(bound.second) ||
        bound.first >= bound.second)
      throw std::invalid_argument("each bound must be a finite increasing pair");
  }
}

bool RRTConnect::within_bounds(const Configuration& configuration) const {
  if (configuration.size() != bounds_.size()) return false;
  for (std::size_t i = 0; i < bounds_.size(); ++i) {
    if (!std::isfinite(configuration[i]) || configuration[i] < bounds_[i].first ||
        configuration[i] > bounds_[i].second)
      return false;
  }
  return true;
}

PlanResult RRTConnect::plan(const Configuration& start,
                            const Configuration& goal) {
  const auto started = std::chrono::steady_clock::now();
  const auto result = [&](bool success, std::vector<Configuration> path,
                          std::size_t iterations) {
    const auto finished = std::chrono::steady_clock::now();
    return PlanResult{success, std::move(path), iterations,
                      std::chrono::duration<double>(finished - started).count()};
  };

  if (!within_bounds(start) || !within_bounds(goal))
    throw std::invalid_argument("start and goal must be finite and within bounds");
  if (!edge_free_(start, start)) return result(false, {}, 0);
  if (!edge_free_(goal, goal)) return result(false, {}, 0);
  if (same_configuration(start, goal)) return result(true, {start}, 0);
  if (edge_free_(start, goal)) return result(true, {start, goal}, 0);

  Tree start_tree(start);
  Tree goal_tree(goal);
  bool first_is_start_tree = true;
  std::bernoulli_distribution sample_goal(goal_bias_);

  for (std::size_t iteration = 1; iteration <= max_iterations_; ++iteration) {
    Configuration sample(bounds_.size());
    if (sample_goal(rng_)) {
      sample = goal_tree.nodes.front();
    } else {
      for (std::size_t joint = 0; joint < bounds_.size(); ++joint) {
        std::uniform_real_distribution<double> uniform(bounds_[joint].first,
                                                       bounds_[joint].second);
        sample[joint] = uniform(rng_);
      }
    }

    const auto extended = extend(start_tree, sample);
    if (extended.first != ExtendStatus::kTrapped) {
      const auto connected = connect(goal_tree, start_tree.nodes[extended.second]);
      if (connected.first == ExtendStatus::kReached) {
        return result(true,
                      join_paths(start_tree, extended.second, goal_tree,
                                 connected.second, first_is_start_tree),
                      iteration);
      }
    }
    std::swap(start_tree, goal_tree);
    first_is_start_tree = !first_is_start_tree;
  }
  return result(false, {}, max_iterations_);
}

std::pair<RRTConnect::ExtendStatus, std::size_t> RRTConnect::extend(
    Tree& tree, const Configuration& target) {
  const std::size_t nearest_index = tree.nearest_index(target);
  const Configuration& nearest = tree.nodes[nearest_index];
  const double separation = distance(nearest, target);
  if (separation <= kEpsilon) return {ExtendStatus::kReached, nearest_index};

  Configuration candidate(target.size());
  if (separation <= step_size_) {
    candidate = target;
  } else {
    const double scale = step_size_ / separation;
    for (std::size_t i = 0; i < target.size(); ++i)
      candidate[i] = nearest[i] + (target[i] - nearest[i]) * scale;
  }
  if (!within_bounds(candidate) || !edge_free_(nearest, candidate))
    return {ExtendStatus::kTrapped, 0};

  const std::size_t candidate_index = tree.add(candidate, nearest_index);
  return {separation <= step_size_ ? ExtendStatus::kReached
                                   : ExtendStatus::kAdvanced,
          candidate_index};
}

std::pair<RRTConnect::ExtendStatus, std::size_t> RRTConnect::connect(
    Tree& tree, const Configuration& target) {
  while (true) {
    const auto extension = extend(tree, target);
    if (extension.first != ExtendStatus::kAdvanced) return extension;
  }
}

std::vector<Configuration> RRTConnect::join_paths(
    const Tree& first, std::size_t first_index, const Tree& second,
    std::size_t second_index, bool first_is_start_tree) {
  auto first_path = first.path_to_root(first_index);
  auto second_path = second.path_to_root(second_index);
  std::reverse(first_path.begin(), first_path.end());
  std::reverse(second_path.begin(), second_path.end());
  const auto& start_path = first_is_start_tree ? first_path : second_path;
  const auto& goal_path = first_is_start_tree ? second_path : first_path;

  std::vector<Configuration> joined = start_path;
  if (!start_path.empty() && !goal_path.empty() &&
      same_configuration(start_path.back(), goal_path.back())) {
    for (std::size_t i = goal_path.size() - 1; i-- > 0;)
      joined.push_back(goal_path[i]);
  } else {
    for (auto it = goal_path.rbegin(); it != goal_path.rend(); ++it)
      joined.push_back(*it);
  }
  return joined;
}

}  // namespace panda_planning
