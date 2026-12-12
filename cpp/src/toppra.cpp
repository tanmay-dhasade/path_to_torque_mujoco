#include "panda_toppra/toppra.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace panda_toppra {
namespace {

constexpr double kEpsilon = 1e-12;
constexpr double kTolerance = 1e-10;
constexpr double kFractions[] = {0.0, 0.5, 1.0};

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;
using Point = std::pair<double, double>;

double norm(const Vector& value) {
  double sum = 0.0;
  for (double item : value) sum += item * item;
  return std::sqrt(sum);
}

Vector subtract(const Vector& lhs, const Vector& rhs) {
  Vector result(lhs.size());
  for (std::size_t i = 0; i < lhs.size(); ++i) result[i] = lhs[i] - rhs[i];
  return result;
}

Vector lerp(const Vector& lhs, const Vector& rhs, double fraction) {
  Vector result(lhs.size());
  for (std::size_t i = 0; i < lhs.size(); ++i)
    result[i] = lhs[i] + fraction * (rhs[i] - lhs[i]);
  return result;
}

double point_speed_limit(const Vector& tangent, const Vector& velocity_limits) {
  double squared_limit = std::numeric_limits<double>::infinity();
  for (std::size_t joint = 0; joint < tangent.size(); ++joint) {
    if (std::abs(tangent[joint]) > kEpsilon) {
      const double ratio = velocity_limits[joint] / std::abs(tangent[joint]);
      squared_limit = std::min(squared_limit, ratio * ratio);
    }
  }
  return squared_limit;
}

void clip_polygon(std::vector<Point>& polygon, double a, double b, double c) {
  if (polygon.empty()) return;
  std::vector<Point> output;
  for (std::size_t i = 0; i < polygon.size(); ++i) {
    const Point start = polygon[i];
    const Point end = polygon[(i + 1) % polygon.size()];
    const double start_value = a * start.first + b * start.second - c;
    const double end_value = a * end.first + b * end.second - c;
    const bool start_inside = start_value <= kTolerance;
    const bool end_inside = end_value <= kTolerance;
    if (start_inside) output.push_back(start);
    if (start_inside != end_inside) {
      const double fraction = start_value / (start_value - end_value);
      output.emplace_back(start.first + fraction * (end.first - start.first),
                          start.second + fraction * (end.second - start.second));
    }
  }
  polygon = std::move(output);
}

double maximum_previous_speed(std::size_t index, double next_cap, double ds,
                              const Matrix& first, const Matrix& second,
                              const Vector& node_limits,
                              const Vector& velocity_limits,
                              const Vector& acceleration_limits) {
  std::vector<Point> polygon{{0.0, 0.0},
                             {node_limits[index], 0.0},
                             {node_limits[index], next_cap},
                             {0.0, next_cap}};
  for (double fraction : kFractions) {
    Vector tangent(first[index].size());
    Vector curvature(first[index].size());
    for (std::size_t joint = 0; joint < tangent.size(); ++joint) {
      tangent[joint] = (1.0 - fraction) * first[index][joint] +
                       fraction * first[index + 1][joint];
      curvature[joint] = (1.0 - fraction) * second[index][joint] +
                          fraction * second[index + 1][joint];
      const double a = -tangent[joint] / (2.0 * ds) +
                       curvature[joint] * (1.0 - fraction);
      const double b = tangent[joint] / (2.0 * ds) + curvature[joint] * fraction;
      clip_polygon(polygon, a, b, acceleration_limits[joint]);
      clip_polygon(polygon, -a, -b, acceleration_limits[joint]);
    }
    const double cap = point_speed_limit(tangent, velocity_limits);
    clip_polygon(polygon, 1.0 - fraction, fraction, cap);
  }
  if (polygon.empty()) return -1.0;
  double maximum = 0.0;
  for (const auto& vertex : polygon) maximum = std::max(maximum, vertex.first);
  return maximum;
}

std::pair<double, double> constrain(double lower, double upper, double coefficient,
                                    double offset, double minimum, double maximum,
                                    bool& feasible) {
  if (std::abs(coefficient) <= kEpsilon) {
    if (offset < minimum - kTolerance || offset > maximum + kTolerance)
      feasible = false;
    return {lower, upper};
  }
  const double first = (minimum - offset) / coefficient;
  const double second = (maximum - offset) / coefficient;
  lower = std::max(lower, std::min(first, second));
  upper = std::min(upper, std::max(first, second));
  if (lower > upper + kTolerance) feasible = false;
  return {lower, std::max(lower, upper)};
}

}  // namespace

double Trajectory::duration() const { return times.back(); }

std::vector<double> Trajectory::sample(double time) const {
  if (!std::isfinite(time)) throw std::invalid_argument("sample time must be finite");
  if (time <= 0.0 || duration() == 0.0) return path.front();
  if (time >= duration()) return path.back();
  const auto upper = std::upper_bound(times.begin(), times.end(), time);
  const std::size_t index = static_cast<std::size_t>(upper - times.begin() - 1);
  const double elapsed = time - times[index];
  const double ds = path_s[index + 1] - path_s[index];
  const double start_speed = std::sqrt(squared_speeds[index]);
  const double acceleration = (squared_speeds[index + 1] - squared_speeds[index]) /
                              (2.0 * ds);
  const double position = path_s[index] + start_speed * elapsed +
                          0.5 * acceleration * elapsed * elapsed;
  const double fraction = std::clamp((position - path_s[index]) / ds, 0.0, 1.0);
  return lerp(path[index], path[index + 1], fraction);
}

TOPPRA::TOPPRA(Vector velocity_limits, Vector acceleration_limits,
               double max_path_step)
    : velocity_limits_(std::move(velocity_limits)),
      acceleration_limits_(std::move(acceleration_limits)),
      max_path_step_(max_path_step) {
  if (velocity_limits_.empty() || velocity_limits_.size() != acceleration_limits_.size())
    throw std::invalid_argument("velocity and acceleration limits must have matching dimensions");
  if (!std::isfinite(max_path_step_) || max_path_step_ <= 0.0)
    throw std::invalid_argument("max_path_step must be finite and positive");
  for (std::size_t i = 0; i < velocity_limits_.size(); ++i) {
    if (!std::isfinite(velocity_limits_[i]) || velocity_limits_[i] <= 0.0 ||
        !std::isfinite(acceleration_limits_[i]) || acceleration_limits_[i] <= 0.0)
      throw std::invalid_argument("joint limits must be finite and positive");
  }
}

Trajectory TOPPRA::parameterize(const Matrix& input_path) const {
  if (input_path.empty()) throw std::invalid_argument("path must not be empty");
  for (const auto& q : input_path) {
    if (q.size() != velocity_limits_.size())
      throw std::invalid_argument("path dimension does not match joint limits");
    for (double value : q)
      if (!std::isfinite(value)) throw std::invalid_argument("path must be finite");
  }

  Matrix path{input_path.front()};
  for (std::size_t i = 1; i < input_path.size(); ++i) {
    const double distance = norm(subtract(input_path[i], input_path[i - 1]));
    if (distance <= kEpsilon) continue;
    const std::size_t steps = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(distance / max_path_step_)));
    for (std::size_t step = 1; step <= steps; ++step)
      path.push_back(lerp(input_path[i - 1], input_path[i],
                          static_cast<double>(step) / static_cast<double>(steps)));
  }
  if (path.size() == 2) path.insert(path.begin() + 1, lerp(path[0], path[1], 0.5));

  Trajectory result;
  result.path = path;
  result.path_s.assign(path.size(), 0.0);
  for (std::size_t i = 1; i < path.size(); ++i)
    result.path_s[i] = result.path_s[i - 1] + norm(subtract(path[i], path[i - 1]));
  result.squared_speeds.assign(path.size(), 0.0);
  result.times.assign(path.size(), 0.0);
  if (path.size() == 1) return result;

  const std::size_t count = path.size();
  Vector ds(count - 1);
  Matrix tangents(count - 1, Vector(velocity_limits_.size()));
  for (std::size_t i = 0; i + 1 < count; ++i) {
    ds[i] = result.path_s[i + 1] - result.path_s[i];
    const Vector delta = subtract(path[i + 1], path[i]);
    for (std::size_t j = 0; j < delta.size(); ++j) tangents[i][j] = delta[j] / ds[i];
  }
  Matrix first(count, Vector(velocity_limits_.size(), 0.0));
  Matrix second(count, Vector(velocity_limits_.size(), 0.0));
  first.front() = tangents.front();
  first.back() = tangents.back();
  if (count > 2) {
    for (std::size_t i = 1; i + 1 < count; ++i) {
      for (std::size_t j = 0; j < velocity_limits_.size(); ++j) {
        first[i][j] = (ds[i] * tangents[i - 1][j] + ds[i - 1] * tangents[i][j]) /
                      (ds[i - 1] + ds[i]);
        second[i][j] = 2.0 * (tangents[i][j] - tangents[i - 1][j]) /
                       (ds[i - 1] + ds[i]);
      }
    }
    second.front() = second[1];
    second.back() = second[count - 2];
  }

  Vector limits(count, std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < count; ++i)
    limits[i] = point_speed_limit(first[i], velocity_limits_);
  Vector controllable = limits;
  controllable.back() = 0.0;
  for (std::size_t k = count - 1; k-- > 0;) {
    const double maximum = maximum_previous_speed(k, controllable[k + 1], ds[k],
                                                    first, second, limits,
                                                    velocity_limits_, acceleration_limits_);
    if (maximum < 0.0)
      throw std::runtime_error("TOPPRA backward pass found no feasible speed at path index " + std::to_string(k));
    controllable[k] = std::min(limits[k], maximum);
  }

  for (std::size_t k = 0; k + 1 < count; ++k) {
    double lower = 0.0;
    double upper = limits[k + 1];
    bool feasible = true;
    for (double fraction : kFractions) {
      Vector tangent(first[k].size());
      Vector curvature(first[k].size());
      for (std::size_t j = 0; j < tangent.size(); ++j) {
        tangent[j] = (1.0 - fraction) * first[k][j] + fraction * first[k + 1][j];
        curvature[j] = (1.0 - fraction) * second[k][j] + fraction * second[k + 1][j];
        const double c0 = -tangent[j] / (2.0 * ds[k]) + curvature[j] * (1.0 - fraction);
        const double c1 = tangent[j] / (2.0 * ds[k]) + curvature[j] * fraction;
        std::tie(lower, upper) = constrain(lower, upper, c1,
            c0 * result.squared_speeds[k], -acceleration_limits_[j], acceleration_limits_[j], feasible);
        if (!feasible) break;
      }
      if (!feasible) break;
      const double cap = point_speed_limit(tangent, velocity_limits_);
      std::tie(lower, upper) = constrain(lower, upper, fraction,
          (1.0 - fraction) * result.squared_speeds[k],
          -std::numeric_limits<double>::infinity(), cap, feasible);
      if (!feasible) break;
    }
    upper = std::min(upper, controllable[k + 1]);
    if (!feasible || lower > upper + kTolerance)
      throw std::runtime_error("TOPPRA forward/backward passes disagree at path index " + std::to_string(k + 1));
    result.squared_speeds[k + 1] = std::max(lower, upper);
  }

  for (std::size_t i = 0; i + 1 < count; ++i) {
    const double speed_sum = std::sqrt(result.squared_speeds[i]) +
                             std::sqrt(result.squared_speeds[i + 1]);
    if (speed_sum <= kEpsilon)
      throw std::runtime_error("TOPPRA produced zero speed across a moving interval");
    result.times[i + 1] = result.times[i] + 2.0 * ds[i] / speed_sum;
  }
  return result;
}

}  // namespace panda_toppra
