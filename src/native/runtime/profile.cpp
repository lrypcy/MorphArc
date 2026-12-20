#include "profile.h"
#include <algorithm>
#include <cmath>

namespace arc {
Hardware fitProfile(const ProfileSamples &p) {
  const auto count = p.fp32Flops.samplesNs.size();
  if (count < 3 || count > 101)
    throw std::invalid_argument("expected 3 to 101 timing samples");
  auto median = [count](const Probe &probe) {
    if (probe.units <= 0 || probe.samplesNs.size() != count)
      throw std::invalid_argument("inconsistent profile measurements");
    auto times = probe.samplesNs;
    std::sort(times.begin(), times.end());
    if (times.front() <= 0)
      throw std::invalid_argument("expected positive nanoseconds");
    return (double(times[(count - 1) / 2]) + double(times[count / 2])) / 2;
  };
  auto rate = [&](const Probe &probe) { return probe.units / median(probe); };
  auto slope = [&](const Probe &a, const Probe &b) {
    if (b.units <= a.units)
      throw std::invalid_argument("expected increasing probe sizes");
    double delta = median(b) - median(a);
    if (delta <= 0)
      throw std::invalid_argument(
          "non-increasing probe times, repeat measurements on an idle device");
    return delta / (b.units - a.units);
  };
  double launch = slope(p.shortChain, p.longChain);
  double nsPerByte = slope(p.smallMessage, p.largeMessage) / 2;
  double latency =
      median(p.smallMessage) / 2 - p.smallMessage.units * nsPerByte;
  if (!std::isfinite(latency) || latency < 0)
    throw std::invalid_argument("negative fitted link latency");
  // One FLOP or byte per nanosecond is one decimal GFLOP/s or GB/s.
  return {rate(p.fp32Flops),
          rate(p.fp16Flops),
          rate(p.trafficBytes),
          launch / 1000,
          1 / nsPerByte,
          latency / 1000,
          true};
}
} // namespace arc
