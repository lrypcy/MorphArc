#include "graph.h"

namespace arc {
// MARC v1 has a little-endian header and packed nine-byte instructions.
// The caller serializes the ordered input table as JSON.
string bytecode(const Graph &g, const string &table) {
  if (table.size() > (1u << 20))
    throw std::invalid_argument("input table exceeds 1 MiB");
  vector<uint32_t> regs(g.values.size(), UINT32_MAX);
  uint32_t next = 0, count = 0;
  for (size_t i = 0; i < g.values.size(); ++i) {
    const auto &v = g.values[i];
    if (v.offset < 0)
      continue;
    if (v.op != Input && ++count > 100000)
      throw std::invalid_argument("too many MARC instructions");
    regs[i] = next++;
  }
  string blob = "MARC\x01";
  auto write = [&](uint32_t v) {
    for (int n = 0; n < 32; n += 8)
      blob.push_back(static_cast<char>((v >> n) & 255));
  };
  write(table.size());
  write(count);
  write(regs.at(g.output));
  blob += table;
  for (const auto &v : g.values) {
    if (v.offset < 0 || v.op == Input)
      continue;
    blob.push_back(static_cast<char>(v.op));
    write(regs.at(v.a));
    write(v.b < 0 ? UINT32_MAX : regs.at(v.b));
  }
  return blob;
}
} // namespace arc
