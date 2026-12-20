#include "optimization.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace arc {
Simulation simulate(const vector<StageTime> &prefill,
                    const vector<StageTime> &decode, I requests, I tokens,
                    bool shared, bool trace) {
  const I stages = prefill.size();
  if (stages < 1 || stages > 1024 || requests < 1 || requests > 256 ||
      tokens < 1 || tokens > 1000000 / (requests * stages) ||
      (tokens > 1 && decode.size() != prefill.size()))
    throw std::invalid_argument("invalid or excessive simulation workload");
  for (auto phase : {&prefill, &decode})
    for (auto [compute, link] : *phase)
      if (!std::isfinite(compute + link) || compute <= 0 || link < 0)
        throw std::invalid_argument("invalid stage time");
  Simulation s;
  s.first.resize(requests);
  s.completion.resize(requests);
  // Each request advances one operation at a time. Select the earliest
  // feasible start, then the longest waiting request and lowest ID.
  vector<double> available(stages + 2);
  vector<I> cursor(requests);
  const I width = 2 * stages;
  auto resource = [&](I i) -> I {
    if (i % 2 && (i < width ? prefill : decode)[i % width / 2].transfer == 0)
      return stages + 1;
    if (shared)
      return 0;
    return i % 2 ? stages : i % width / 2;
  };
  for (I remaining = requests * tokens * width; remaining > 0; --remaining) {
    I best = -1;
    double start = std::numeric_limits<double>::infinity();
    for (I r = 0; r < requests; ++r) {
      if (cursor[r] == tokens * width)
        continue;
      double earliest =
          std::max(s.completion[r], available[resource(cursor[r])]);
      if (earliest < start ||
          (earliest == start && s.completion[r] < s.completion[best])) {
        best = r;
        start = earliest;
      }
    }
    I i = cursor[best]++, step = i / width, stage = i % width / 2;
    auto t = (step == 0 ? prefill : decode)[stage];
    bool transfer = i % 2;
    double duration = transfer ? t.transfer : t.compute;
    // Empty transfers are dependency edges only.
    if (duration > 0) {
      double end = start + duration;
      if (!std::isfinite(end))
        throw std::invalid_argument("simulation overflow");
      available[resource(i)] = s.completion[best] = end;
      s.makespan = std::max(s.makespan, end);
      if (trace)
        s.events.push_back({best, step, stage, transfer, start, end});
    }
    if (i + 1 == width)
      s.first[best] = s.completion[best];
  }
  return s;
}

vector<LayoutOption> layouts(Decoder d, I maxRanks, double rankMiB) {
  rankCount(d);
  if (maxRanks < 1 || maxRanks > 16 || !std::isfinite(rankMiB) ||
      rankMiB <= 0 || d.layers > 512)
    throw std::invalid_argument(
        "expected 1-16 ranks, at most 512 layers and a positive memory limit");
  vector<LayoutOption> result;
  for (I tp = 1; tp <= maxRanks; ++tp) {
    if ((d.kv / d.dim) % tp || d.ffn % tp || d.vocab % tp)
      continue;
    if (d.quantEnd && ((d.width / tp) % 64 || (d.ffn / tp) % 64))
      continue;
    d.tp = tp;
    for (I pp = 1; pp <= std::min(d.layers, maxRanks / tp); ++pp) {
      d.pp = pp;
      d.bounds.clear();
      for (I stage = 0; stage <= pp; ++stage)
        d.bounds.push_back(stage * d.layers / pp);
      std::set<vector<I>> options;
      vector<I> balanced(d.bounds.begin() + 1, d.bounds.end() - 1);
      options.insert(balanced);
      try {
        options.insert(place(d, vector<Device>(tp * pp, {rankMiB, 1})).cuts);
      } catch (const std::length_error &) {
        continue;
      }
      // All two-stage cuts for typical decoders. Explore adjacent moves
      // around balanced and minimax placements for larger spaces.
      if (pp == 2 && d.layers <= 128) {
        for (I i = 1; i < d.layers; ++i)
          options.insert(vector<I>{i});
      } else {
        const auto seeds = options;
        for (auto &seed : seeds)
          for (I i = 0; i < pp - 1; ++i)
            for (I delta : {-1, 1}) {
              auto cuts = seed;
              cuts[i] += delta;
              if (cuts[i] > (i ? cuts[i - 1] : 0) &&
                  cuts[i] < (i + 2 == pp ? d.layers : cuts[i + 1]))
                options.insert(cuts);
            }
      }
      for (auto &cuts : options)
        result.push_back({tp, pp, cuts});
    }
  }
  return result;
}

Regression fitResidual(const vector<vector<double>> &rows, double penalty) {
  if (rows.size() < 3 || rows.size() > 100000 || rows.front().size() < 2 ||
      rows.front().size() > 65 || !std::isfinite(penalty) || penalty <= 0)
    throw std::invalid_argument("invalid regression dimensions or penalty");
  const size_t m = rows.front().size() - 1;
  const double n = rows.size();
  Regression model{vector<double>(m), vector<double>(m), vector<double>(m), 0};
  for (auto &row : rows) {
    if (row.size() != m + 1)
      throw std::invalid_argument("inconsistent feature count");
    for (double x : row)
      if (!std::isfinite(x) || std::abs(x) > 1e9)
        throw std::invalid_argument("invalid regression sample");
    for (size_t j = 0; j < m; ++j)
      model.center[j] += row[j] / n;
    model.intercept += row[m] / n;
  }
  for (auto &row : rows)
    for (size_t j = 0; j < m; ++j) {
      double dx = row[j] - model.center[j];
      model.scale[j] += dx * dx / n;
    }
  for (auto &x : model.scale)
    x = x < 1e-16 ? 1 : std::sqrt(x);
  vector<vector<double>> a(m, vector<double>(m));
  auto &b = model.weights;
  vector<double> x(m);
  for (auto &row : rows) {
    for (size_t j = 0; j < m; ++j)
      x[j] = (row[j] - model.center[j]) / model.scale[j];
    for (size_t j = 0; j < m; ++j) {
      b[j] += x[j] * (row[m] - model.intercept);
      for (size_t k = 0; k < m; ++k)
        a[j][k] += x[j] * x[k];
    }
  }
  // Positive ridge penalty makes the normal matrix positive definite.
  for (size_t j = 0; j < m; ++j)
    a[j][j] += penalty;
  for (size_t j = 0; j < m; ++j) {
    if (!(a[j][j] > 0))
      throw std::invalid_argument("ill-conditioned regression");
    for (size_t k = j + 1; k < m; ++k) {
      double t = a[k][j] / a[j][j];
      for (size_t i = j; i < m; ++i)
        a[k][i] -= t * a[j][i];
      b[k] -= t * b[j];
    }
  }
  for (size_t j = m; j-- > 0;) {
    for (size_t k = j + 1; k < m; ++k)
      b[j] -= a[j][k] * b[k];
    b[j] /= a[j][j];
    if (!std::isfinite(b[j]))
      throw std::invalid_argument("invalid regression coefficient");
  }
  return model;
}
} // namespace arc
