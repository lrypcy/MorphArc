#pragma once
#include "cost.h"

namespace arc {
struct Probe {
  I units;
  vector<I> samplesNs;
};

struct ProfileSamples {
  Probe fp32Flops, fp16Flops, trafficBytes;
  Probe shortChain, longChain;
  Probe smallMessage, largeMessage;
};

// Matmul and streaming rates include completion overhead. Message times
// are round trips. Return one-way latency and bandwidth for the cost model.
Hardware fitProfile(const ProfileSamples &);
} // namespace arc
