#include "cost.h"
#include "optimization.h"
#include "partition.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace arc;
void expect(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class E = std::invalid_argument, class F> void reject(F f) {
  try {
    f();
  } catch (const E &) {
    return;
  }
  throw std::runtime_error("expected invalid input to fail");
}

constexpr Hardware device{100, 200, 50, 3, 10, 2, false};

void matrix() {
  Source src{
      {{"x", {3, 5}}, {"b", {1, 5}}},
      {{"a", "add", "x", "b"}, {"y", "relu", "a"}, {"dead", "relu", "x"}},
      "y"};
  auto phase = estimate(src, device);
  auto &events = phase.ranks.at(0).nodes;
  expect(events.size() == 2 && events[0].bytes == 140 &&
             events[0].flops == 15 &&
             std::abs(events[1].start - 3.0028) < 1e-10,
         "incorrect broadcast cost");
  reject([&] { estimate(src, device, 0); });
  auto bad = device;
  bad.linkGBs = std::numeric_limits<double>::infinity();
  reject([&] { estimate(src, bad); });
  auto pieces = splitGraph(src, {1});
  expect(pieces[0].outputs == vector<string>{"a"} &&
             pieces[1].inputs.size() == 1,
         "wrong graph boundary");
  auto signature = src;
  signature.nodes.clear();
  expect(joinGraph(signature, pieces).values.back().name == "y",
         "matrix link failed");
  pieces[1].inputs.front().second = {2, 5};
  reject([&] { joinGraph(signature, pieces); });
  reject([&] { splitGraph(src, {2}); });
  auto g = verify(src);
  expect(g.values.back().offset == -1, "dead code is live");
  auto history = run(g, {"cse", "fuse", "coalesce"});
  auto &out = history.back().graph;
  expect(history[0].graph.values[g.output].op == Relu &&
             out.values[out.output].op == AddRelu,
         "incorrect fusion history");
  expect(out.coalesce && out.total == 35, "incorrect broadcast arena");
  expect(dispatch(out).find("func.call @dispatch") != string::npos,
         "missing dispatch");
  auto loop = loops(out, 4, "ikj", true);
  expect(loop.snapshots.size() == 1 && loop.total == 50,
         "incorrect debug arena");
  src.nodes = {
      {"a", "relu", "x"}, {"b2", "relu", "x"}, {"y", "mul", "a", "b2"}};
  auto parallel = estimate(src, device, 2);
  auto &fork = parallel.ranks[0].nodes;
  expect(parallel.latency < estimate(src, device).latency &&
             fork[1].start == 0 && fork[2].start == fork[0].duration(),
         "worker schedule violates data dependencies");
  auto cse = run(verify(src), {"cse"}).back().graph;
  auto &y = cse.values[cse.output];
  expect(y.a == y.b && y.offset != cse.values[y.a].offset,
         "repeated operand overwritten");
  const string table = R"([["x",[3,5]],["b",[1,5]]])";
  auto blob = bytecode(cse, table);
  expect(blob.size() == 17 + table.size() + 18 && blob[13] == 3 &&
             blob[blob.size() - 4] == 2,
         "dead register in bytecode");
  reject([&] { bytecode(cse, string((1u << 20) + 1, 'x')); });
  reject([&] { Graph{}.plan(); });
  src.nodes.push_back({"y", "relu", "x"});
  reject([&] { verify(src); });
  src.inputs[1].second = {2, 5};
  src.nodes = {{"y", "add", "x", "b"}};
  reject([&] { verify(src); });
}

void optimization() {
  Source src{{{"x", {3, 5}}, {"b", {3, 5}}},
             {{"a", "relu", "x"},
              {"c", "relu", "a"},
              {"s", "silu", "b"},
              {"y", "mul", "c", "s"}},
             "y"};
  auto g = run(verify(src), {"simplify", "fuse_rhs", "schedule"}).back().graph;
  expect(g.values[g.output].op == SiluMul &&
             g.values[g.values[g.output].b].op == Relu,
         "gated rewrite failed");
  auto p = simulate({{3, 1}, {5, 1}}, {{2, 1}, {2, 1}}, 2, 2, false, true);
  expect(p.first == vector<double>{10, 15} &&
             p.completion == vector<double>{17, 21} && p.events.size() == 16,
         "pipeline dependencies or feedback violated");
  expect(simulate({{3, 1}, {5, 1}}, {{2, 1}, {2, 1}}, 2, 2, true, false)
                 .makespan == 32,
         "shared device overlapped");
  reject([] { simulate({{1, 0}}, {}, 2, 2, false, false); });
  reject([] { simulate({{1, -1}}, {}, 1, 1, false, false); });
  auto fit = fitResidual({{1, 2}, {2, 4}, {3, 6}}, 1);
  expect(fit.intercept == 4 && fit.center[0] == 2 &&
             std::abs(fit.weights[0] / fit.scale[0] - 1.5) < 1e-9,
         "wrong residual fit");
  reject([] { fitResidual({{1, 2}, {2, 3}, {3, 4}}, 0); });
}
void decoder() {
  Decoder d{512, 1024, 4, 512, 256, 64,      1024, 2,
            2,   32,   2, 0,   0,   "qwen2", true, {0, 2, 4}};
  auto candidates = layouts(d, 4, 128);
  expect(std::any_of(candidates.begin(), candidates.end(),
                     [](auto &x) {
                       return x.tp == 2 && x.pp == 2 && x.cuts == vector<I>{2};
                     }),
         "missing hybrid layout");
  expect(layouts(d, 2, 0.001).empty(), "ignored memory budget");
  reject([&] { layouts(d, 17, 128); });
  auto priced = estimate(d, device, {2, 2, 2}, {{"qkv", 3}}, {{"qkv", 3}});
  expect(priced.decode.latency > estimate(d, device, {2, 2, 2}).decode.latency,
         "operator fit was ignored");
  for (auto family : {"qwen2", "qwen3"}) {
    d.family = family;
    vector<string> order;
    for (I rank = 0; rank < 4; ++rank) {
      auto p = lower(d, rank);
      expect(p.stage == rank / 2 && p.lane == rank % 2 && p.kvBytes == 32768,
             "invalid GQA shard");
      auto key =
          std::to_string(p.first) + (d.family == "qwen2" ? ".bias" : ".q_norm");
      expect(std::any_of(p.slices.begin(), p.slices.end(),
                         [&](auto &s) { return s.key == key; }),
             "missing family slice");
      vector<string> calls;
      for (auto &op : p.ops)
        if (op.op == "reduce" || op.op == "gather_tail")
          calls.push_back(op.op + std::to_string(op.layer));
      if (!rank)
        order = calls;
      expect(calls == order && calls.size() == 10, "collective order mismatch");
    }
    expect(place(d, vector<Device>(4, {128, 100})).cuts == vector<I>{2},
           "unbalanced placement");
    reject<std::length_error>([&] { place(d, vector<Device>(4, {1, 100})); });
  }
  reject([&] { lower(d, 4); });
  auto parts = partition(d);
  std::reverse(parts.begin(), parts.end());
  auto edges = arc::link(d, parts);
  expect(edges.size() == 40 && edges.front().from == 0 &&
             edges.back().kind == "all_gather",
         "incomplete collective plan");
  parts[1].instructions[1].op = "gather";
  reject([&] { arc::link(d, parts); });
  parts[1] = parts[0];
  reject([&] { arc::link(d, parts); });
  auto shared = device;
  shared.shared = true;
  auto hybrid = estimate(d, device, {5, 4, 5});
  expect(hybrid.prefill.ranks.size() == 4 && hybrid.decode.latency > 0 &&
             hybrid.prefill.latency <
                 estimate(d, shared, {5, 4, 5}).prefill.latency,
         "invalid shared-device scheduling");
  for (auto &r : hybrid.prefill.ranks) {
    expect(r.nodes.back().op == "token_sync" &&
               r.nodes.back().start ==
                   hybrid.prefill.ranks.front().nodes.back().start,
           "unsynchronized hybrid ranks");
  }
  reject([&] { estimate(d, device, {32, 2, 32}); });
  d.tp = 1;
  auto cost = estimate(d, device, {5, 1, 5});
  const NodeCost *send = nullptr;
  double busy = 0;
  for (auto &r : cost.prefill.ranks)
    for (auto &e : r.nodes) {
      if (e.op == "send")
        send = &e;
      if (e.op == "recv") {
        expect(send && send->transfer == 5 * 512 * 2 &&
                   send->start == e.start && e.network == send->network,
               "incorrect pipeline transfer");
        continue;
      }
      if (e.op != "token_sync" || r.rank == 1)
        busy += e.duration();
    }
  expect(send && std::abs(busy - cost.prefill.latency) < 1e-9 &&
             cost.decode.ranks.empty(),
         "double charged pipeline transfer or token sync");
  auto pipeline = partition(d);
  auto transfers = arc::link(d, pipeline);
  expect(transfers.size() == 1 && transfers[0].to == 1 &&
             transfers[0].elements == d.hidden,
         "missing pipeline boundary");
  pipeline[0].width++;
  reject([&] { arc::link(d, pipeline); });
  d.tp = d.pp = 1;
  d.bounds = {0, 4};
  d.bytes = 4;
  auto mlir = decoderMLIR(d, "decode", {2});
  expect(mlir.find("func.call @arc_ffn_relu") != string::npos &&
             mlir.find("func.call @arc_ffn(") != string::npos,
         "missing decoder edit");
  reject([&] { decoderMLIR(d, "decode", {4}); });
  d.family = "unknown";
  reject([&] { lower(d, 0); });
}
} // namespace
int main() {
  try {
    matrix();
    optimization();
    decoder();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
