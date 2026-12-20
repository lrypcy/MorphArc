#pragma once
#include "decoder.h"
#include <map>

namespace arc {
struct Hardware {
  double fp32Gflops, fp16Gflops, bandwidthGBs, launchUs, linkGBs, linkUs;
  bool shared;
};
struct Workload {
  I prefix, tokens, chunk;
};
struct NodeCost {
  string name, op;
  I layer = -1;
  double flops = 0, bytes = 0, kvTraffic = 0, transfer = 0;
  double compute = 0, memory = 0, launch = 0, network = 0;
  double start = 0;
  double duration() const;
};
struct RankCost {
  I rank, weightBytes, kvBytes;
  vector<NodeCost> nodes;
};
struct PhaseCost {
  double latency = 0;
  vector<RankCost> ranks;
};
struct GenerationCost {
  PhaseCost prefill, decode;
};
PhaseCost estimate(const Source &, const Hardware &, I workers = 1);
using PriceRules = std::map<string, double>;
GenerationCost estimate(const Decoder &, const Hardware &, Workload,
                        const PriceRules &prefill = {},
                        const PriceRules &decode = {});
} // namespace arc
