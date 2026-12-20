#include "partition.h"
#include <algorithm>
#include <iostream>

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

void matrix() {
  Source src{
      {{"x", {3, 5}}, {"b", {1, 5}}},
      {{"a", "add", "x", "b"}, {"y", "relu", "a"}, {"dead", "relu", "x"}},
      "y"};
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

void decoder() {
  Decoder d{512, 1024, 4, 512, 256, 64,      1024, 2,
            2,   32,   2, 0,   0,   "qwen2", true, {0, 2, 4}};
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
  d.tp = 1;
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
    decoder();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
