#pragma once
#include "cost.h"

namespace arc {
struct StageTime {
  double compute, transfer;
};
struct Interval {
  I request, step, stage;
  bool transfer;
  double start, end;
};
struct Simulation {
  double makespan = 0;
  vector<double> first, completion;
  vector<Interval> events;
};
Simulation simulate(const vector<StageTime> &prefill,
                    const vector<StageTime> &decode, I requests, I tokens,
                    bool shared, bool trace);
struct LayoutOption {
  I tp, pp;
  vector<I> cuts;
};
vector<LayoutOption> layouts(Decoder model, I maxRanks, double rankMiB);
struct Regression {
  vector<double> center, scale, weights;
  double intercept;
};
Regression fitResidual(const vector<vector<double>> &samples, double penalty);
} // namespace arc
