#include "runtime.h"
#include <algorithm>
#include <chrono>
#include <cmath>
namespace arc {
Search tune(const string &target, I repeat,
            const std::function<Invoke(const Schedule &)> &prepare,
            const Invoke &validate) {
  if (repeat < 1 || repeat > 1000000)
    throw std::invalid_argument("invalid repeat count");
  Search search;
  if (target == "loops") {
    for (I tile : {16, 32, 64})
      for (auto order : {"ijk", "ikj"})
        search.candidates.push_back({tile, order});
  } else if (target == "cpu") {
    for (I tile : {1, 16, 32, 64, 128, 256})
      search.candidates.push_back({tile, ""});
  } else if (target == "metal")
    search.candidates.push_back({0, ""});
  else
    throw std::invalid_argument("unknown tuning target");
  using namespace std::chrono;
  for (auto &candidate : search.candidates) {
    auto run = prepare(candidate);
    run();
    validate();
    vector<double> samples;
    samples.reserve(repeat);
    for (I i = 0; i < repeat; ++i) {
      auto start = steady_clock::now();
      run();
      samples.push_back(
          duration<double, std::micro>(steady_clock::now() - start).count());
    }
    validate();
    std::sort(samples.begin(), samples.end());
    double median = (samples[repeat / 2] + samples[(repeat - 1) / 2]) / 2;
    if (!std::isfinite(median) || median < 0)
      throw std::runtime_error("invalid timing");
    if (search.medians.empty() || median < search.medians[search.best])
      search.best = search.medians.size();
    search.medians.push_back(median);
  }
  return search;
}
} // namespace arc
