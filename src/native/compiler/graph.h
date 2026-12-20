#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace arc {
using I = int64_t;
using std::string;
using std::vector;
constexpr I limit = I{1} << 28;
using Shape = std::array<I, 2>;
// Numeric ordering is the dispatch and MARC v1 ABI.
enum Op {
  Matmul,
  Add,
  Relu,
  Silu,
  Mul,
  Softmax,
  AddRelu,
  AddSilu,
  SiluMul,
  Input
};
constexpr const char *ops[] = {"matmul",   "add",      "relu",
                               "silu",     "mul",      "softmax",
                               "add_relu", "add_silu", "silu_mul"};
struct Value {
  string name;
  Shape shape;
  Op op = Input;
  I a = -1, b = -1, offset = -1;
  I size() const { return shape[0] * shape[1]; }
};
struct Graph {
  vector<Value> values;
  I output = -1, total = 0;
  bool coalesce = false;
  void plan();
  void transform(const string &pass);
};
struct Source {
  vector<std::pair<string, Shape>> inputs;
  vector<vector<string>> nodes;
  string output;
  bool coalesce = false;
};
Graph assemble(const string &text);
Graph verify(const Source &);
struct Snapshot {
  Graph graph;
  double micros;
};
vector<Snapshot> run(Graph graph, const vector<string> &passes);
string bytecode(const Graph &, const string &inputTable);
string dispatch(const Graph &);
struct Loops {
  string text;
  I total;
  vector<std::pair<string, I>> snapshots;
};
Loops loops(const Graph &, I tile, const string &order, bool capture);
} // namespace arc
