#pragma once
#include "decoder.h"
#include <functional>
#include <memory>
namespace arc {
using Tensor = vector<float>;
struct Event {
  I id, start, duration;
};
struct Execution {
  Tensor output;
  vector<Event> events;
};
Execution execute(const Graph &, vector<Tensor> inputs, I workers);

struct Schedule {
  I columns;
  string order;
};
struct Search {
  vector<Schedule> candidates;
  vector<double> medians;
  size_t best = 0;
};
using Invoke = std::function<void()>;
Search tune(const string &target, I repeat,
            const std::function<Invoke(const Schedule &)> &prepare,
            const Invoke &validate);

// Transport adapters own tensor handles. The controller owns the communication
// order, peers, token ownership, and synchronization points.
enum class Exchange { Sum, Gather, Send, Receive };
struct Transport {
  virtual ~Transport() = default;
  virtual void exchange(Exchange kind, I peer, bool cpu) = 0;
  virtual void fence() = 0;
};
struct RankDevice : Transport {
  virtual void begin(I index) = 0;
  virtual void compute(const Instruction &op) = 0;
  virtual void end(I index) = 0;
};
struct RankRuntime {
  Program program;
  I tp, pp, owner;
  RankRuntime(const Decoder &, I rank);
  void forward(RankDevice &, bool greedy, bool isolated = false) const;
  void synchronize(Transport &) const;
};
void checkStartup(const vector<vector<I>> &packets, I world);
} // namespace arc
