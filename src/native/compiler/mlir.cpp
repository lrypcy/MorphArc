#include "graph.h"
#include <map>
#include <set>
#include <sstream>
namespace arc {
using std::to_string;
string dispatch(const Graph &g) {
  const string sig =
      "!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64";
  std::ostringstream os;
  os << "module {\nfunc.func private @dispatch(" << sig << ")\n"
     << "func.func @run(%arena: !llvm.ptr, %trace: !llvm.ptr, %tile: i64) {\n";
  std::set<I> constants;
  I i = 0;
  for (auto &v : g.values) {
    if (v.op == Input || v.offset < 0)
      continue;
    auto &a = g.values[v.a], &b = g.values[v.b < 0 ? v.a : v.b];
    I k = (v.op == Add || v.op == AddRelu || v.op == AddSilu) ? b.size()
                                                              : a.shape[1];
    I args[] = {i++,      v.op,       a.offset,   b.offset,
                v.offset, v.shape[0], v.shape[1], k};
    for (I n : args)
      if (constants.insert(n).second)
        os << "%c" << n << " = arith.constant " << n << " : i64\n";
    os << "func.call @dispatch(%arena, %trace";
    for (I n : args)
      os << ", %c" << n;
    os << ", %tile) : (" << sig << ") -> ()\n";
  }
  return os.str() + "return\n}\n}";
}

namespace {
struct Emitter {
  const Graph &g;
  I tile;
  string order, mem;
  std::ostringstream body;
  std::set<I> constants;
  I seq = 0;
  string fresh() { return "%v" + to_string(++seq); }
  string constant(I x) {
    constants.insert(x);
    return "%c" + to_string(x);
  }
  string emit(string expr) {
    auto v = fresh();
    body << v << " = " << expr << "\n";
    return v;
  }
  string loop(string end, string start = "", I step = 1) {
    auto i = fresh();
    body << "scf.for " << i << " = " << (start.empty() ? constant(0) : start)
         << " to " << end << " step " << constant(step) << " {\n";
    return i;
  }
  string idx(string op, string x, string y) {
    return emit("arith." + op + " " + x + ", " + y + " : index");
  }
  string calc(string op, string x, string y) {
    return emit("arith." + op + " " + x + ", " + y + " : f32");
  }
  string addr(const Value &v, string i, string j) {
    auto row = idx("muli", i, constant(v.shape[1]));
    return idx("addi", constant(v.offset), idx("addi", row, j));
  }
  string read(string index) {
    return emit("memref.load %arena[" + index + "] : " + mem);
  }
  void write(string x, string index) {
    body << "memref.store " << x << ", %arena[" << index << "] : " << mem
         << "\n";
  }
  string load(const Value &v, string i, string j) {
    return read(addr(v, i, j));
  }
  void store(string x, const Value &v, string i, string j) {
    write(x, addr(v, i, j));
  }

  void matmul(const Value &out, const Value &a, const Value &b, string i,
              string n) {
    auto base = loop(n, "", tile);
    auto stop = idx("minui", idx("addi", base, constant(tile)), n);
    store("%zero", out, i, loop(stop, base));
    body << "}\n";
    string j, k;
    for (char axis : order.substr(1)) {
      if (axis == 'j')
        j = loop(stop, base);
      else
        k = loop(constant(a.shape[1]));
    }
    auto lhs = load(a, i, k), rhs = load(b, k, j);
    auto prod = calc("mulf", lhs, rhs);
    store(calc("addf", load(out, i, j), prod), out, i, j);
    body << "}\n}\n}\n";
  }
  void softmax(const Value &out, const Value &a, string i, string n) {
    string peak, sum;
    auto hi = load(a, i, constant(0));
    for (bool maximum : {true, false}) {
      auto acc = fresh(), j = fresh(), res = fresh();
      body << res << " = scf.for " << j << " = " << constant(0) << " to " << n
           << " step " << constant(1) << " iter_args(" << acc << " = "
           << (maximum ? hi : "%zero") << ") -> (f32) {\n";
      auto x = load(a, i, j);
      if (maximum) {
        x = calc("maximumf", acc, x);
        peak = res;
      } else {
        auto exp = emit("math.exp " + calc("subf", x, peak) + " : f32");
        store(exp, out, i, j);
        x = calc("addf", acc, exp);
        sum = res;
      }
      body << "scf.yield " << x << " : f32\n}\n";
    }
    auto j = loop(n);
    store(calc("divf", load(out, i, j), sum), out, i, j);
    body << "}\n";
  }
  void elementwise(const Value &out, const Value &a, const Value &b, string i,
                   string n) {
    auto j = loop(n), x = load(a, i, j);
    Op op = out.op;
    if (op == Add || op == AddRelu || op == AddSilu)
      x = calc("addf", x, load(b, b.shape[0] == 1 ? constant(0) : i, j));
    if (op == Relu || op == AddRelu)
      x = calc("maximumf", x, "%zero");
    if (op == Silu || op == AddSilu || op == SiluMul) {
      auto neg = emit("arith.negf " + x + " : f32");
      auto exp = emit("math.exp " + neg + " : f32");
      x = calc("divf", x, calc("addf", "%one", exp));
    }
    if (op == Mul || op == SiluMul)
      x = calc("mulf", x, load(b, i, j));
    store(x, out, i, j);
    body << "}\n";
  }
  Loops build(bool capture) {
    Loops result{"", g.total, {}};
    if (capture)
      for (auto &v : g.values)
        if (v.offset >= 0 && v.op != Input) {
          result.snapshots.emplace_back(v.name, result.total);
          result.total += v.size();
          if (result.total > limit)
            throw std::length_error("debug arena exceeds 1 GiB");
        }
    mem = "memref<" + to_string(result.total) + "xf32>";
    I pos = 0;
    for (auto &v : g.values) {
      if (v.offset < 0 || v.op == Input)
        continue;
      auto &a = g.values[v.a], &b = g.values[v.b < 0 ? v.a : v.b];
      auto i = loop(constant(v.shape[0])), n = constant(v.shape[1]);
      if (v.op == Matmul)
        matmul(v, a, b, i, n);
      else if (v.op == Softmax)
        softmax(v, a, i, n);
      else
        elementwise(v, a, b, i, n);
      body << "}\n";
      if (capture) {
        auto j = loop(constant(v.size()));
        auto src = idx("addi", constant(v.offset), j);
        auto dest = idx("addi", constant(result.snapshots[pos++].second), j);
        write(read(src), dest);
        body << "}\n";
      }
    }
    std::ostringstream os;
    os << "module {\nfunc.func @compute(%arena: " << mem
       << ") {\n%zero = arith.constant 0.0 : f32\n%one = arith.constant 1.0 : "
          "f32\n";
    for (auto c : constants)
      os << "%c" << c << " = arith.constant " << c << " : index\n";
    result.text = os.str() + body.str() + "return\n}\n}";
    return result;
  }
};
} // namespace
Loops loops(const Graph &g, I tile, const string &order, bool capture) {
  if (tile < 1 || tile > 4096 || (order != "ijk" && order != "ikj"))
    throw std::invalid_argument("invalid schedule");
  return Emitter{g, tile, order}.build(capture);
}
} // namespace arc
