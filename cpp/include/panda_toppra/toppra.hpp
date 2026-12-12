#pragma once

#include <vector>

namespace panda_toppra {

struct Trajectory {
  std::vector<std::vector<double>> path;
  std::vector<double> path_s;
  std::vector<double> squared_speeds;
  std::vector<double> times;

  double duration() const;
  std::vector<double> sample(double time) const;
};

class TOPPRA {
 public:
  TOPPRA(std::vector<double> velocity_limits,
         std::vector<double> acceleration_limits,
         double max_path_step = 0.04);

  Trajectory parameterize(const std::vector<std::vector<double>>& path) const;

 private:
  std::vector<double> velocity_limits_;
  std::vector<double> acceleration_limits_;
  double max_path_step_;
};

}  // namespace panda_toppra
