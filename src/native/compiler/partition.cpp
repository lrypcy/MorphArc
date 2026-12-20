#include "partition.h"
#include <algorithm>
#include <set>
namespace arc {
vector<Segment> splitGraph(const Source &src, const vector<I> &cuts) {
  const auto g = verify(src);
  vector<Segment> segments(cuts.size() + 1);
  vector<I> owner(g.values.size(), -1);
  std::set<I> exported{g.output};
  vector<std::set<I>> imports(segments.size());
  I ordinal = 0, rank = 0;
  for (I i = 0; i < I(g.values.size()); ++i) {
    const auto &v = g.values[i];
    if (v.op == Input || v.offset < 0)
      continue;
    if (rank < I(cuts.size()) && ordinal == cuts[rank]) {
      if (!ordinal)
        throw std::invalid_argument("empty first segment");
      ++rank;
    }
    ++ordinal;
    owner[i] = rank;
    vector<string> row{v.name, ops[v.op]};
    for (I id : {v.a, v.b}) {
      if (id < 0)
        continue;
      const auto &operand = g.values[id];
      row.push_back(operand.name);
      if (owner[id] == rank)
        continue;
      if (imports[rank].insert(id).second)
        segments[rank].inputs.emplace_back(operand.name, operand.shape);
      if (owner[id] >= 0)
        exported.insert(id);
    }
    segments[rank].nodes.push_back(std::move(row));
  }
  if (rank != I(cuts.size()))
    throw std::invalid_argument("invalid live instruction cuts");
  for (auto id : exported)
    segments[owner[id]].outputs.push_back(g.values[id].name);
  return segments;
}
Graph joinGraph(Source signature, const vector<Segment> &segments) {
  if (segments.empty() || !signature.nodes.empty())
    throw std::invalid_argument("invalid graph signature");
  vector<I> cuts;
  for (const auto &part : segments) {
    if (!signature.nodes.empty())
      cuts.push_back(signature.nodes.size());
    signature.nodes.insert(signature.nodes.end(), part.nodes.begin(),
                           part.nodes.end());
  }
  if (splitGraph(signature, cuts) != segments)
    throw std::invalid_argument("incompatible graph boundaries");
  return verify(signature);
}

vector<Port> partition(const Decoder &d) {
  vector<Port> ports;
  const I world = rankCount(d);
  for (I i = 0; i < world; ++i) {
    auto p = lower(d, i);
    ports.push_back({i, p.first, p.end, d.hidden, d.bytes, std::move(p.ops)});
  }
  return ports;
}
vector<Link> link(const Decoder &d, const vector<Port> &parts) {
  if (parts.empty() || I(parts.size()) != rankCount(d))
    throw std::invalid_argument("incomplete rank set");
  std::set<I> ranks;
  vector<Link> edges;
  for (auto &part : parts) {
    if (!ranks.insert(part.rank).second)
      throw std::invalid_argument("duplicate rank");
    auto expected = lower(d, part.rank);
    if (part.first != expected.first || part.end != expected.end ||
        part.width != d.hidden || part.bytes != d.bytes ||
        part.instructions.size() != expected.ops.size())
      throw std::invalid_argument("incompatible subgraph interface");
    for (size_t i = 0; i < expected.ops.size(); ++i) {
      const auto &op = part.instructions[i], &ref = expected.ops[i];
      if (op.op != ref.op || op.layer != ref.layer ||
          op.argument != ref.argument || op.weight != ref.weight)
        throw std::invalid_argument(
            "incompatible rank program or communication order");
      if (op.op == "send")
        edges.push_back(
            {part.rank, op.argument, "hidden", d.hidden, I(i), op.layer});
      else if (op.op == "reduce")
        edges.push_back(
            {part.rank, -1, "all_reduce", d.hidden, I(i), op.layer});
      else if (op.op == "gather" || op.op == "gather_tail")
        edges.push_back(
            {part.rank, -1, "all_gather", d.vocab / d.tp, I(i), op.layer});
    }
  }
  std::stable_sort(
      edges.begin(), edges.end(),
      [](const Link &a, const Link &b) { return a.from < b.from; });
  return edges;
}
vector<Region> regions(const Decoder &d, I rank) {
  if (d.quantEnd)
    throw std::invalid_argument("INT4 resharding is unsupported");
  const bool hf = rank == -1;
  if (hf && (d.tp != 1 || d.pp != 1))
    throw std::invalid_argument("expected unsharded output");
  vector<Region> result;
  for (const auto &s : lower(d, hf ? 0 : rank).slices) {
    I h = s.axis == 0 ? s.end - s.start : s.rows;
    I w = s.axis == 1 ? s.end - s.start : std::max<I>(1, s.cols);
    result.push_back({hf ? s.source : s.key, s.source, s.rows, s.cols,
                      s.axis == 0 ? s.start : 0, s.axis == 1 ? s.start : 0, h,
                      w});
  }
  return result;
}
} // namespace arc
