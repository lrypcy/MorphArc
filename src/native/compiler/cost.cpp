#include "cost.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace arc {
double NodeCost::duration() const {
  return std::max(compute, memory) + launch + network;
}

namespace {
void validate(const Hardware &h) {
  for (double rate : {h.fp32Gflops, h.fp16Gflops, h.bandwidthGBs, h.linkGBs})
    if (!std::isfinite(rate) || rate <= 0)
      throw std::invalid_argument("expected positive hardware rates");
  for (double latency : {h.launchUs, h.linkUs})
    if (!std::isfinite(latency) || latency < 0)
      throw std::invalid_argument("invalid hardware latency");
}
void price(NodeCost &e, const Hardware &h, I width, double launches) {
  e.compute = e.flops / (width == 2 ? h.fp16Gflops : h.fp32Gflops) / 1000;
  e.memory = e.bytes / h.bandwidthGBs / 1000;
  e.launch = h.launchUs * launches;
  if (!std::isfinite(e.duration()))
    throw std::invalid_argument("nonfinite node cost");
}
void schedule(NodeCost &e, double &clock) {
  e.start = clock;
  clock += e.duration();
  if (!std::isfinite(clock))
    throw std::invalid_argument("nonfinite schedule");
}

// A phase summarizes one or more prefill chunks, or a mean cached token.
struct Phase {
  double tokens, calls, pairs, contexts;
};
RankCost local(const Decoder &d, const Program &p, const Hardware &hw,
               const Phase &phase) {
  RankCost rank{p.rank, p.weightBytes, p.kvBytes, {}};
  const auto [n, calls, pairs, contexts] = phase;
  const double h = d.hidden, q = d.width / d.tp, k = d.kv / d.tp,
               f = d.ffn / d.tp, v = d.vocab / d.tp;
  const double b = d.bytes, world = rankCount(d);
  auto emit = [&](const string &op, I layer, double work, double bytes,
                  double launches = 1) -> NodeCost & {
    string key = layer < 0 ? op : "layers." + std::to_string(layer) + "." + op;
    rank.nodes.push_back({key, op, layer, work, bytes});
    auto &e = rank.nodes.back();
    price(e, hw, d.bytes, launches * calls);
    return e;
  };
  auto exchange = [&](const string &op, I layer, double bytes,
                      double messages) {
    auto &e = emit(op, layer, 0, 0, 0);
    e.transfer = bytes;
    e.network = messages * hw.linkUs + bytes / hw.linkGBs / 1000;
  };
  auto collective = [&](const string &op, I layer, double bytes, bool sum,
                        double count) {
    // Logical ring bytes per participant. Gather starts with one local slice.
    double steps = (world - 1) * (sum ? 2 : 1);
    exchange(op, layer, bytes * steps / (sum ? world : 1), steps * count);
  };
  for (const auto &ins : p.ops) {
    const auto &op = ins.op;
    I i = ins.layer;
    // Packed INT4 projections carry two FP16 metadata values per group.
    double w = i >= d.quantStart && i < d.quantEnd ? 0.5 + 4.0 / 64 : b;
    if (op == "embed") {
      emit(op, i, 0, 2 * n * h * b);
    } else if (op == "attention") {
      double norm = h + (d.family == "qwen3" ? 2.0 * d.dim : 0);
      double bias = d.family == "qwen2" ? q + 2 * k : 0;
      emit("qkv", i, 2 * n * h * (q + 2 * k) + 5 * n * h,
           calls * (w * h * (q + 2 * k) + b * (norm + bias)) +
               b * n * (h + q + 2 * k),
           2);
      double kv = 2 * b * k * (n + contexts);
      emit("attention", i, 4 * q * pairs + 5 * (q / d.dim) * pairs,
           2 * b * n * q + kv, 2)
          .kvTraffic = kv;
      emit("out", i, 2 * n * q * h, w * calls * q * h + b * n * (q + h));
    } else if (op == "swiglu") {
      emit("gate_up", i, 4 * n * h * f + 5 * n * h,
           2 * w * calls * h * f + b * (calls * h + n * (h + 2 * f)), 2);
      emit(op, i, 5 * n * f, 3 * b * n * f);
      emit("down", i, 2 * n * h * f, w * calls * h * f + b * n * (f + h));
    } else if (op == "residual") {
      emit(op, i, n * h, 3 * b * n * h);
    } else if (op == "logits") {
      emit(op, i, calls * (2 * h * v + 5 * h), b * calls * (h * v + 2 * h + v),
           2);
    } else if (op == "zero_embed" || op == "zero_partial") {
      emit(op, i, 0, b * n * h);
    } else if (op == "zero_logits") {
      emit(op, i, 0, b * calls * v);
    } else if (op == "send" || op == "recv") {
      exchange(op, i, n * h * b, calls);
    } else if (op == "reduce") {
      collective(op, i, n * h * b, true, calls);
    } else if (op == "gather") {
      // Intermediate chunks gather logits. The final greedy step exchanges
      // one score and token ID per lane instead.
      emit("candidate", i, v, b * v + 8, 1 / calls);
      collective(op, i, (calls - 1) * v * b + 8, false, calls);
    } else if (op == "gather_tail") {
      collective(op, i, calls * v * b, false, calls);
    } else
      throw std::invalid_argument("unpriced decoder operation: " + op);
  }
  if (d.tp == 1 || d.pp > 1) {
    if (p.rank == (d.pp - 1) * d.tp)
      emit("argmax", -1, d.vocab, b * d.vocab, 1 / calls);
    if (world > 1)
      collective("token_sync", -1, 4, true, 1);
  }
  return rank;
}

bool barrier(const NodeCost &e) {
  return e.op == "reduce" || e.op == "gather" || e.op == "gather_tail" ||
         e.op == "token_sync";
}
PhaseCost scheduleRanks(const Decoder &d, const vector<Program> &programs,
                        const Hardware &hw, Phase phase,
                        const PriceRules &rules) {
  PhaseCost result;
  auto &ranks = result.ranks;
  for (auto &p : programs)
    ranks.push_back(local(d, p, hw, phase));
  for (auto &r : ranks)
    for (auto &e : r.nodes) {
      if (auto it = rules.find(e.op); it != rules.end()) {
        const double scale = it->second;
        if (!std::isfinite(scale) || scale <= 0)
          throw std::invalid_argument("invalid instruction factor");
        e.compute *= scale;
        e.memory *= scale;
        e.launch *= scale;
        e.network *= scale;
      }
    }
  // Advance each rank to its next collective. A PP receive shares its
  // sender's interval, so a handoff is charged just once.
  vector<size_t> pos(ranks.size());
  while (true) {
    double end = result.latency;
    vector<NodeCost *> group;
    const NodeCost *send = nullptr;
    for (auto &r : ranks) {
      double clock = (d.tp == 1 || hw.shared) ? end : result.latency;
      auto &i = pos[r.rank];
      while (i < r.nodes.size()) {
        auto &e = r.nodes[i++];
        if (barrier(e)) {
          group.push_back(&e);
          break;
        }
        if (e.op == "recv") {
          if (!send || send->transfer != e.transfer)
            throw std::invalid_argument("unmatched pipeline transfer");
          e.start = send->start;
          send = nullptr;
        } else {
          schedule(e, clock);
          if (e.op == "send")
            send = &e;
        }
      }
      end = std::max(end, clock);
    }
    if (send)
      throw std::invalid_argument("missing pipeline receive");
    result.latency = end;
    if (group.empty())
      break;
    if (group.size() != ranks.size())
      throw std::invalid_argument("incomplete collective");
    for (auto e : group) {
      if (e->op != group.front()->op || e->layer != group.front()->layer ||
          e->transfer != group.front()->transfer)
        throw std::invalid_argument("inconsistent collective");
      e->start = end;
    }
    schedule(*group.front(), result.latency);
  }
  return result;
}
} // namespace

GenerationCost estimate(const Decoder &d, const Hardware &h, Workload w,
                        const PriceRules &prefill, const PriceRules &decode) {
  validate(h);
  const I world = rankCount(d);
  if (w.prefix < 1 || w.tokens < 1 || w.chunk < 1 || w.prefix > d.capacity ||
      w.tokens - 1 > d.capacity - w.prefix)
    throw std::invalid_argument(
        "workload exceeds context capacity or is empty");
  vector<Program> programs;
  for (I i = 0; i < world; ++i)
    programs.push_back(lower(d, i));
  double n = w.prefix, calls = 1 + (w.prefix - 1) / w.chunk;
  GenerationCost report;
  report.prefill = scheduleRanks(
      d, programs, h,
      {n, calls, n * (n + 1) / 2, n + w.chunk * (calls - 1) * calls / 2},
      prefill);
  if (w.tokens > 1) {
    double mean = n + w.tokens / 2.0;
    report.decode = scheduleRanks(d, programs, h, {1, 1, mean, mean}, decode);
  }
  return report;
}

PhaseCost estimate(const Source &src, const Hardware &h, I workers) {
  validate(h);
  if (workers <= 0)
    throw std::invalid_argument("expected positive worker count");
  auto g = verify(src);
  PhaseCost report;
  report.ranks.push_back({0, 0, 0, {}});
  auto &nodes = report.ranks[0].nodes;
  vector<double> ready(g.values.size()),
      free(std::min<I>(workers, g.values.size()));
  for (size_t i = 0; i < g.values.size(); ++i) {
    const auto &v = g.values[i];
    if (v.op == Input || v.offset < 0)
      continue;
    auto &a = g.values.at(v.a);
    double work = 1;
    switch (v.op) {
    case Matmul:
      work = 2.0 * a.shape[1];
      break;
    case Silu:
      work = 4;
      break;
    case AddRelu:
      work = 2;
      break;
    case AddSilu:
    case SiluMul:
    case Softmax:
      work = 5;
      break;
    default:
      break;
    }
    nodes.push_back({v.name, ops[v.op], -1, work * v.size(),
                     4.0 * (v.size() + a.size() +
                            (v.b < 0 ? 0 : g.values.at(v.b).size()))});
    auto &e = nodes.back();
    price(e, h, 4, 1);
    auto slot = std::min_element(free.begin(), free.end());
    *slot = std::max({*slot, ready[v.a], v.b < 0 ? 0 : ready[v.b]});
    schedule(e, *slot);
    ready[i] = *slot;
  }
  report.latency = ready[g.output];
  return report;
}
} // namespace arc
