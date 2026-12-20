#include "decoder.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace arc {
namespace {
using std::to_string;
I checked(I a, I b, bool add = false) {
  I result;
  if (add ? __builtin_add_overflow(a, b, &result)
          : __builtin_mul_overflow(a, b, &result))
    throw std::invalid_argument("decoder size overflow");
  return result;
}
void validate(const Decoder &d) {
  if (d.family != "llama" && d.family != "qwen2" && d.family != "qwen3")
    throw std::invalid_argument("unsupported decoder family");
  for (I n : {d.hidden, d.ffn, d.layers, d.width, d.kv, d.dim, d.vocab, d.tp,
              d.pp, d.capacity})
    if (n <= 0 || n > INT32_MAX)
      throw std::invalid_argument("invalid decoder dimensions");
  if (d.pp > d.layers || d.bounds.size() != size_t(d.pp + 1) ||
      d.bounds.front() != 0 || d.bounds.back() != d.layers || d.width % d.kv ||
      d.kv % d.dim || (d.kv / d.dim) % d.tp || d.vocab % d.tp || d.ffn % d.tp ||
      (d.bytes != 2 && d.bytes != 4) || d.quantStart < 0 ||
      d.quantEnd < d.quantStart || d.quantEnd > d.layers)
    throw std::invalid_argument("invalid decoder partition");
  if (d.quantEnd &&
      (d.bytes != 2 || d.quantStart == d.quantEnd || d.hidden % 64 ||
       (d.width / d.tp) % 64 || (d.ffn / d.tp) % 64))
    throw std::invalid_argument("invalid INT4 projection layout");
  for (I i = 0; i < d.pp; ++i)
    if (d.bounds[i] >= d.bounds[i + 1])
      throw std::invalid_argument("invalid stage bounds");
}
I cachePerLayer(const Decoder &d) {
  return checked(checked(2 * d.bytes, d.capacity), d.kv / d.tp);
}
struct Builder {
  const Decoder &d;
  Program &p;
  void bind(string key, string src, I rows, I cols = 0, I axis = -1,
            bool quant = false) {
    I step = axis < 0 ? 0 : (axis == 0 ? rows : cols) / d.tp;
    I n = checked(rows, cols ? cols : 1) / (axis < 0 ? 1 : d.tp);
    if (quant && n % 64)
      throw std::invalid_argument("unaligned quantization group");
    I bytes = quant ? n / 2 + n / 64 * 4 : checked(n, d.bytes);
    p.weightBytes = checked(p.weightBytes, bytes, true);
    p.slices.push_back(
        {key, src, rows, cols, axis, p.lane * step, (p.lane + 1) * step});
  }
  void layer(I i) {
    string key = to_string(i) + ".", src = "model.layers." + key,
           a = src + "self_attn.", b = src + "mlp.";
    I h = d.hidden;
    bool q = i >= d.quantStart && i < d.quantEnd;
    bind(key + "norm1", src + "input_layernorm.weight", h);
    bind(key + "norm2", src + "post_attention_layernorm.weight", h);
    for (char c : string("qkv"))
      bind(key + "qkv", a + c + "_proj.weight", c == 'q' ? d.width : d.kv, h, 0,
           q);
    if (d.family == "qwen2")
      for (char c : string("qkv"))
        bind(key + "bias", a + c + "_proj.bias", c == 'q' ? d.width : d.kv, 0,
             0);
    if (d.family == "qwen3")
      for (char c : string("qk"))
        bind(key + c + "_norm", a + c + "_norm.weight", d.dim);
    bind(key + "out", a + "o_proj.weight", h, d.width, 1, q);
    bind(key + "gate_up", b + "gate_proj.weight", d.ffn, h, 0, q);
    bind(key + "gate_up", b + "up_proj.weight", d.ffn, h, 0, q);
    bind(key + "down", b + "down_proj.weight", h, d.ffn, 1, q);
  }
};
} // namespace
I rankCount(const Decoder &d) {
  validate(d);
  return checked(d.tp, d.pp);
}
Program lower(const Decoder &d, I rank) {
  if (rank < 0 || rank >= rankCount(d))
    throw std::invalid_argument("rank out of range");
  I s = rank / d.tp, t = rank % d.tp;
  Program p{rank, s, t, d.bounds[s], d.bounds[s + 1]};
  p.kvBytes = checked(cachePerLayer(d), p.end - p.first);
  Builder build{d, p};
  auto op = [&](string code, I i = -1, I arg = -1, string weight = "") {
    p.ops.push_back({code, i, arg, weight});
  };
  const string embed = "model.embed_tokens.weight";
  bool hybrid = d.tp > 1 && d.pp > 1;
  if (!s) {
    build.bind("embed", embed, d.vocab, d.hidden, 0);
    op("embed", -1, t * (d.vocab / d.tp));
    if (d.tp > 1)
      op("reduce");
  } else if (hybrid) {
    op("zero_embed");
    op("reduce");
  } else
    op("recv", -1, rank - d.tp);

  // Ring has no subgroups. Every rank must emit the same reductions in order.
  for (I i = hybrid ? 0 : p.first; i < (hybrid ? d.layers : p.end); ++i) {
    bool local = i >= p.first && i < p.end;
    if (local)
      build.layer(i);
    for (auto code : {"attention", "swiglu"}) {
      op(local ? code : "zero_partial", i);
      if (d.tp > 1)
        op("reduce", i);
      op("residual", i);
    }
  }
  if (s + 1 == d.pp) {
    build.bind("norm", "model.norm.weight", d.hidden);
    if (!d.tied || s)
      build.bind("head", d.tied ? embed : "lm_head.weight", d.vocab, d.hidden,
                 0);
    op("logits", -1, -1, d.tied && !s ? "embed" : "head");
    if (d.tp > 1 && !hybrid)
      op("gather");
  } else if (hybrid)
    op("zero_logits");
  else
    op("send", -1, rank + d.tp);
  if (hybrid)
    op("gather_tail");
  return p;
}

Placement place(const Decoder &d, const vector<Device> &devices) {
  validate(d);
  if (devices.size() != size_t(d.tp * d.pp))
    throw std::invalid_argument("expected one device per rank");
  for (auto v : devices)
    if (!std::isfinite(v.budgetMiB) || !std::isfinite(v.bandwidth) ||
        v.budgetMiB <= 0 || v.bandwidth <= 0)
      throw std::invalid_argument("invalid device profile");
  // Count actual packed slices, including quantization scales and Qwen bias.
  vector<I> prefix{0};
  for (I i = 0; i < d.layers; ++i) {
    Program costs{};
    Builder{d, costs}.layer(i);
    prefix.push_back(checked(prefix.back(),
                             checked(costs.weightBytes, cachePerLayer(d), true),
                             true));
  }
  I embed = checked(checked(d.vocab / d.tp, d.hidden), d.bytes);
  using State = std::pair<double, vector<I>>;
  std::map<I, State> dp{{0, {0, {}}}};
  for (I s = 0; s < d.pp; ++s) {
    double cap = std::numeric_limits<double>::infinity(), bw = cap;
    for (I lane = 0; lane < d.tp; ++lane) {
      auto v = devices[s * d.tp + lane];
      cap = std::min(cap, v.budgetMiB * 1048576.);
      bw = std::min(bw, v.bandwidth);
    }
    I fixed = s == 0 ? embed : 0;
    if (s == d.pp - 1) {
      fixed = checked(fixed, d.hidden * d.bytes, true);
      if (s || !d.tied)
        fixed = checked(fixed, embed, true);
    }
    std::map<I, State> next;
    for (auto &[begin, prev] : dp)
      for (I end = begin + 1; end <= d.layers - (d.pp - s - 1); ++end) {
        I bytes = checked(fixed, prefix[end] - prefix[begin], true);
        if (bytes > cap)
          break;
        double cost = std::max(prev.first, bytes / bw / 1e6);
        auto it = next.find(end);
        if (it != next.end() && cost > it->second.first)
          continue;
        State candidate{cost, prev.second};
        candidate.second.push_back(end);
        if (it == next.end() || candidate < it->second)
          next[end] = std::move(candidate);
      }
    dp = std::move(next);
  }
  if (!dp.count(d.layers))
    throw std::length_error("no contiguous placement meets device budgets");
  auto [cost, cuts] = dp.at(d.layers);
  cuts.pop_back();
  return {cost, cuts};
}

string decoderMLIR(const Decoder &d, const string &symbol,
                   const vector<I> &relu) {
  if (d.tp != 1 || d.pp != 1 || d.bytes != 4 || symbol.empty() ||
      symbol.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
          string::npos)
    throw std::invalid_argument("invalid CPU decoder configuration");
  for (I layer : relu)
    if (layer < 0 || layer >= d.layers)
      throw std::invalid_argument("invalid edited layer");
  auto p = lower(d, 0);
  std::map<string, I> offsets;
  I cursor = 0;
  for (auto &slice : p.slices) {
    offsets.emplace(slice.key, cursor);
    cursor += slice.rows * (slice.cols ? slice.cols : 1);
  }
  std::ostringstream declarations, body;
  std::set<string> declared, constants;
  body << "func.func @" << symbol
       << "(%x: !llvm.ptr, %w: !llvm.ptr, %cache: !llvm.ptr, %logits: "
          "!llvm.ptr, %token: i64, %pos: i64, %eps: f32, %theta: f32) {\n";
  auto call = [&](string name, vector<string> args) {
    string sig, values;
    for (auto arg : args) {
      if (!sig.empty()) {
        sig += ", ";
        values += ", ";
      }
      const bool constant = arg[0] >= '0' && arg[0] <= '9';
      if (constant) {
        if (constants.insert(arg).second)
          body << "%c" << arg << " = arith.constant " << arg << " : i64\n";
        arg = "c" + arg;
      }
      sig += (arg == "eps" || arg == "theta")               ? "f32"
             : (arg == "pos" || arg == "token" || constant) ? "i64"
                                                            : "!llvm.ptr";
      values += "%" + arg;
    }
    if (declared.insert(name).second)
      declarations << "func.func private @arc_" << name << "(" << sig << ")\n";
    body << "func.call @arc_" << name << "(" << values << ") : (" << sig
         << ") -> ()\n";
  };
  string h = to_string(d.hidden);
  for (auto &op : p.ops) {
    string key = to_string(op.layer) + ".";
    auto off = [&](string suffix) {
      return to_string(offsets.at(key + suffix));
    };
    auto optional = [&](string suffix) {
      return offsets.count(key + suffix) ? off(suffix) : "0";
    };
    if (op.op == "embed")
      call("embed", {"x", "w", "0", "token", h});
    if (op.op == "attention")
      call("attention_v2",
           {"x", "w", "cache", off("norm1"), off("qkv"), off("out"),
            optional("bias"), optional("q_norm"), optional("k_norm"),
            to_string(d.width), to_string(op.layer), "pos",
            to_string(d.capacity), h, to_string(d.kv), to_string(d.dim), "eps",
            "theta"});
    if (op.op == "swiglu")
      call(std::find(relu.begin(), relu.end(), op.layer) != relu.end()
               ? "ffn_relu"
               : "ffn",
           {"x", "w", off("norm2"), off("gate_up"), off("down"), h,
            to_string(d.ffn), "eps"});
    if (op.op == "logits")
      call("head",
           {"x", "w", "logits", to_string(offsets.at("norm")),
            to_string(offsets.at(op.weight)), h, to_string(d.vocab), "eps"});
  }
  return "module {\n" + declarations.str() + body.str() + "return\n}\n}";
}
} // namespace arc
