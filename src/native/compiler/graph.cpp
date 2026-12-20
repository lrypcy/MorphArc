#include "graph.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

namespace arc {
namespace {
void check(Shape s) {
  if (s[0] <= 0 || s[1] <= 0 || s[0] > limit / s[1])
    throw std::invalid_argument("invalid matrix shape");
}
Shape infer(Op op, Shape left, Shape right) {
  if (op == Matmul) {
    if (left[1] != right[0])
      throw std::invalid_argument("matmul shape mismatch");
    Shape shape{left[0], right[1]};
    check(shape);
    return shape;
  }
  if (left == right || ((op == Add || op == AddRelu || op == AddSilu) &&
                        right == Shape{1, left[1]}))
    return left;
  throw std::invalid_argument("elementwise shape mismatch");
}
// Two ordered indices provide deterministic best fit and neighboring intervals.
class Arena {
  std::map<I, I> byOffset;
  std::set<std::pair<I, I>> bySize;
  bool merge;
  void remove(I base, I size) {
    byOffset.erase(base);
    bySize.erase({size, base});
  }

public:
  I total = 0;
  explicit Arena(bool merge) : merge(merge) {}
  void release(I base, I size) {
    if (merge) {
      auto next = byOffset.lower_bound(base);
      if (next != byOffset.end() && base + size == next->first) {
        size += next->second;
        remove(next->first, next->second);
      }
      auto it = byOffset.lower_bound(base);
      if (it != byOffset.begin()) {
        --it;
        if (it->first + it->second == base) {
          base = it->first;
          size += it->second;
          remove(base, it->second);
        }
      }
    }
    byOffset.emplace(base, size);
    bySize.emplace(size, base);
  }
  I allocate(I size) {
    auto it = bySize.lower_bound({size, 0});
    if (it == bySize.end()) {
      if (size > limit - total)
        throw std::invalid_argument("arena exceeds 1 GiB");
      total += size;
      return total - size;
    }
    auto [length, base] = *it;
    remove(base, length);
    if (length > size)
      release(base + size, length - size);
    return base;
  }
};
} // namespace

Graph verify(const Source &src) {
  Graph g;
  g.coalesce = src.coalesce;
  std::unordered_map<string, I> ids;
  auto define = [&](Value v) {
    if (!ids.emplace(v.name, g.values.size()).second)
      throw std::invalid_argument("duplicate value: " + v.name);
    g.values.push_back(std::move(v));
  };
  auto id = [&](const string &key) -> I {
    auto it = ids.find(key);
    if (it == ids.end())
      throw std::invalid_argument("undefined value: " + key);
    return it->second;
  };
  for (auto &[name, shape] : src.inputs) {
    check(shape);
    define({name, shape});
  }
  for (auto &row : src.nodes) {
    if (row.size() < 3 || row.size() > 4)
      throw std::invalid_argument("invalid instruction length");
    auto it = std::find(std::begin(ops), std::end(ops), row[1]);
    if (it == std::end(ops))
      throw std::invalid_argument("unknown opcode: " + row[1]);
    Op op = Op(it - std::begin(ops));
    bool unary = op == Relu || op == Silu || op == Softmax;
    if (row.size() != (unary ? 3 : 4))
      throw std::invalid_argument("invalid arity: " + row[0]);
    I a = id(row[2]), b = unary ? -1 : id(row[3]);
    auto shape = infer(op, g.values[a].shape, g.values[unary ? a : b].shape);
    define({row[0], shape, op, a, b});
  }
  g.output = id(src.output);
  if (g.values[g.output].op == Input)
    throw std::invalid_argument("expected computed output");
  g.plan();
  return g;
}

void Graph::plan() {
  if (output < 0 || output >= I(values.size()) || values[output].op == Input)
    throw std::invalid_argument("invalid graph output");
  vector<I> last(values.size(), -1);
  last[output] = values.size();
  for (I i = values.size(); i-- > 0;) {
    auto &v = values[i];
    if (v.a >= i || v.b >= i || v.a < -1 || v.b < -1)
      throw std::invalid_argument("invalid operand order");
    v.offset = -1;
    if (last[i] >= 0)
      for (I key : {v.a, v.b})
        if (key >= 0 && last[key] < 0)
          last[key] = i;
  }
  Arena arena(coalesce);
  for (I i = 0; i < I(values.size()); ++i) {
    Value &v = values[i];
    if (last[i] < 0 && v.op != Input)
      continue;
    v.offset = arena.allocate(v.size());
    for (I key : {v.a, v.b}) {
      if (key >= 0 && last[key] == i) {
        arena.release(values[key].offset, values[key].size());
        last[key] = -1; // An operand may occur twice in one instruction.
      }
    }
  }
  total = arena.total;
}

void Graph::transform(const string &pass) {
  if (pass == "schedule") {
    // Postorder both operand priorities. Keep the original on equal cost.
    const Graph original = *this;
    for (bool reverse : {false, true}) {
      Graph candidate;
      candidate.coalesce = original.coalesce;
      vector<I> ids(original.values.size(), -1);
      for (I i = 0; i < I(ids.size()); ++i)
        if (original.values[i].op == Input) {
          ids[i] = candidate.values.size();
          candidate.values.push_back(original.values[i]);
        }
      vector<I> stack{original.output};
      while (!stack.empty()) {
        I i = stack.back();
        if (ids[i] >= 0) {
          stack.pop_back();
          continue;
        }
        auto v = original.values[i];
        I first = v.a, second = v.b;
        if (reverse)
          std::swap(first, second);
        if (first >= 0 && ids[first] < 0) {
          stack.push_back(first);
          continue;
        }
        if (second >= 0 && ids[second] < 0) {
          stack.push_back(second);
          continue;
        }
        v.a = ids[v.a];
        if (v.b >= 0)
          v.b = ids[v.b];
        ids[i] = candidate.values.size();
        candidate.values.push_back(v);
        stack.pop_back();
      }
      candidate.output = ids[original.output];
      try {
        candidate.plan();
      } catch (const std::invalid_argument &) {
        continue;
      }
      if (candidate.total < total)
        *this = std::move(candidate);
    }
  } else if (pass == "simplify") {
    vector<I> alias(values.size());
    std::iota(alias.begin(), alias.end(), 0);
    for (I i = 0; i < I(values.size()); ++i) {
      auto &v = values[i];
      if (v.op == Input || v.offset < 0)
        continue;
      v.a = alias[v.a];
      if (v.b >= 0)
        v.b = alias[v.b];
      const auto &p = values[v.a];
      if (v.op == Relu && (p.op == Relu || p.op == AddRelu)) {
        if (i != output)
          alias[i] = v.a;
        else {
          v.op = p.op;
          v.a = p.a;
          v.b = p.b;
        }
      }
    }
  } else if (pass == "cse") {
    std::map<std::array<I, 3>, I> seen;
    vector<I> alias(values.size());
    std::iota(alias.begin(), alias.end(), 0);
    for (I i = 0; i < I(values.size()); ++i) {
      auto &v = values[i];
      if (v.op == Input || v.offset < 0)
        continue;
      v.a = alias[v.a];
      if (v.b >= 0)
        v.b = alias[v.b];
      auto [it, added] = seen.emplace(std::array<I, 3>{v.op, v.a, v.b}, i);
      if (!added && i != output)
        alias[i] = it->second;
    }
  } else if (pass == "fuse" || pass == "fuse_rhs") {
    vector<I> uses(values.size());
    for (auto &v : values)
      if (v.offset >= 0)
        for (I k : {v.a, v.b})
          if (k >= 0)
            ++uses[k];
    for (auto &v : values) {
      if (pass == "fuse_rhs") {
        if (v.offset >= 0 && v.op == Mul && uses[v.b] == 1 &&
            values[v.b].op == Silu) {
          v.op = SiluMul;
          std::swap(v.a, v.b);
          v.a = values[v.a].a;
        }
        continue;
      }
      if (v.op == Input || v.offset < 0 || uses[v.a] != 1)
        continue;
      const Value &p = values[v.a];
      if (p.op == Add && (v.op == Relu || v.op == Silu)) {
        v.op = v.op == Relu ? AddRelu : AddSilu;
        v.a = p.a;
        v.b = p.b;
      } else if (p.op == Silu && v.op == Mul) {
        v.op = SiluMul;
        v.a = p.a;
      }
    }
  } else if (pass == "coalesce")
    coalesce = true;
  else
    throw std::invalid_argument("unknown pass: " + pass);
  plan();
  for (auto &v : values)
    if (v.op != Input && v.offset >= 0) {
      if (infer(v.op, values[v.a].shape, values[v.b < 0 ? v.a : v.b].shape) !=
          v.shape)
        throw std::logic_error("rewrite changed tensor shape");
    }
}

vector<Snapshot> run(Graph g, const vector<string> &passes) {
  vector<Snapshot> results;
  results.reserve(passes.size());
  for (const auto &pass : passes) {
    auto start = std::chrono::steady_clock::now();
    g.transform(pass);
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    results.push_back({g, us});
  }
  return results;
}
} // namespace arc
