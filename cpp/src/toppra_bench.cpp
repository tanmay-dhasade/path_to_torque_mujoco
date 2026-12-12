#include "panda_toppra/toppra.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: toppra_bench PATH.csv\n";
    return 2;
  }
  try {
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("could not open path CSV");
    std::vector<std::vector<double>> path;
    std::string line;
    while (std::getline(input, line)) {
      if (line.empty()) continue;
      std::stringstream row(line);
      std::vector<double> q;
      std::string value;
      while (std::getline(row, value, ',')) q.push_back(std::stod(value));
      path.push_back(std::move(q));
    }
    constexpr std::size_t kJoints = 7;
    panda_toppra::TOPPRA parameterizer(std::vector<double>(kJoints, 0.5),
                                       std::vector<double>(kJoints, 1.0), 0.04);
    const auto started = std::chrono::steady_clock::now();
    const auto trajectory = parameterizer.parameterize(path);
    const auto finished = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(finished - started).count();
    std::cout.precision(12);
    std::cout << trajectory.duration() << ',' << elapsed << ','
              << trajectory.path.size() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "TOPPRA C++ benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
