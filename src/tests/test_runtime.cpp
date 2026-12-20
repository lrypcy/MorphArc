#include "profile.h"
#include "runtime.h"
#include <algorithm>
#include <iostream>

namespace {
using namespace arc;
void expect(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void reject(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted invalid runtime state");
}
void scheduler() {
  auto graph = assemble(R"(
    .op square %arg
      mul %t %arg %arg
    .end
    .input %x 1 3
    square %a %x
    relu %b %x
    add %out %a %b
    .return %out
  )");
  for (int workers : {1, 2, 8}) {
    auto r = execute(graph, {{-2, 0, 3}}, workers);
    expect(r.output == Tensor{4, 0, 12} && r.events.size() == 3,
           "bad parallel result");
    expect(r.events.back().id == graph.output, "early join");
    for (int i = 0; i < 2; ++i)
      expect(r.events[i].start + r.events[i].duration <= r.events.back().start,
             "dependency violation");
  }
  reject([&] { execute(graph, {{0}}, 1); });
  reject([&] { execute(graph, {{1, 2, 3}}, 0); });
}
struct Fake : RankDevice {
  vector<string> ops;
  vector<Exchange> kinds;
  vector<I> peers;
  I fences = 0, ordered = 0, active = -1;
  void begin(I i) override {
    expect(active == -1, "nested operation");
    active = i;
  }
  void end(I i) override {
    expect(active == i, "bad operation end");
    active = -1;
  }
  void compute(const Instruction &op) override { ops.push_back(op.op); }
  void fence() override { ++fences; }
  void exchange(Exchange kind, I peer, bool cpu) override {
    kinds.push_back(kind);
    peers.push_back(peer);
    ordered += cpu;
  }
};
void transport() {
  Decoder d{512, 1024, 4, 512, 256, 64,      1024, 2,
            2,   32,   2, 0,   0,   "qwen2", true, {0, 2, 4}};
  for (I rank = 0; rank < 4; ++rank) {
    RankRuntime plan(d, rank);
    Fake f;
    plan.forward(f, false);
    expect(plan.owner == 2 && f.ordered == 10 &&
               f.kinds.back() == Exchange::Gather && f.fences >= 20,
           "unordered hybrid collectives");
    plan.synchronize(f);
    expect(f.kinds.back() == Exchange::Sum && f.ordered == 11,
           "token synchronization");
    reject([&] { plan.forward(f, true); });
  }
  d.tp = 1;
  for (I rank = 0; rank < 2; ++rank) {
    Fake f;
    RankRuntime(d, rank).forward(f, false);
    expect(f.peers == vector<I>{1 - rank} &&
               f.kinds[0] == (rank ? Exchange::Receive : Exchange::Send),
           "invalid PP peer");
  }
  d.pp = 1;
  d.tp = 2;
  d.bounds = {0, 4};
  Fake f;
  RankRuntime(d, 0).forward(f, true);
  expect(f.ops.back() == "unpack_candidate" &&
             f.kinds.back() == Exchange::Gather && !f.ordered,
         "invalid greedy TP");
  d.tp = 3;
  d.width = 576;
  d.kv = 192;
  d.ffn = d.vocab = 1536;
  Fake wider;
  RankRuntime(d, 2).forward(wider, true);
  expect(wider.ordered == 10 && wider.fences == 20, "missing wide ring fences");
  vector<vector<I>> packets(2, vector<I>(33, 0));
  checkStartup(packets, 2);
  packets[1][3] = 1;
  reject([&] { checkStartup(packets, 2); });
  packets[1][0] = 1;
  reject([&] { checkStartup(packets, 2); });
  reject([&] { checkStartup({}, 2); });
}
void profile() {
  auto probe = [](I n, I ns) {
    return Probe{n, {ns + 10, ns - 10, ns - 1, ns + 1}};
  };
  ProfileSamples p{probe(1000000, 1000),  probe(1000000, 500),
                   probe(1000000, 10000), probe(10, 25000),
                   probe(110, 225000),    probe(4, 40008),
                   probe(10004, 60008)};
  auto h = fitProfile(p);
  expect(h.shared && h.fp32Gflops == 1000 && h.fp16Gflops == 2000 &&
             h.bandwidthGBs == 100 && h.launchUs == 2 && h.linkGBs == 1 &&
             h.linkUs == 20,
         "invalid hardware fit");
  auto invalid = p;
  invalid.longChain.units = p.shortChain.units;
  reject([&] { fitProfile(invalid); });
  invalid = p;
  invalid.largeMessage.samplesNs = p.smallMessage.samplesNs;
  reject([&] { fitProfile(invalid); });
  invalid = p;
  invalid.smallMessage.units = 10000;
  reject([&] { fitProfile(invalid); });
  invalid = p;
  invalid.fp16Flops.samplesNs.pop_back();
  reject([&] { fitProfile(invalid); });
  invalid = p;
  invalid.trafficBytes.samplesNs.front() = 0;
  reject([&] { fitProfile(invalid); });
}
void tuner() {
  int trials = 0, invoked = 0, validated = 0;
  auto result = tune(
      "loops", 3,
      [&](const Schedule &) {
        ++trials;
        return [&] { ++invoked; };
      },
      [&] { ++validated; });
  expect(trials == 6 && invoked == 24 && validated == 12, "invalid sampling");
  expect(result.medians[result.best] ==
             *std::min_element(result.medians.begin(), result.medians.end()),
         "invalid winner");
  reject([] { tune("unknown", 1, {}, {}); });
}
} // namespace
int main() {
  try {
    scheduler();
    transport();
    profile();
    tuner();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
