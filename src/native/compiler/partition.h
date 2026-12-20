#pragma once
#include "decoder.h"
#include <map>
namespace arc {
struct Segment {
  vector<std::pair<string, Shape>> inputs;
  vector<vector<string>> nodes;
  vector<string> outputs;
  bool operator==(const Segment &) const = default;
};
vector<Segment> splitGraph(const Source &, const vector<I> &cuts);
Graph joinGraph(Source signature, const vector<Segment> &segments);

struct Port {
  I rank, first, end, width, bytes;
  vector<Instruction> instructions;
};
struct Link {
  I from, to;
  string kind;
  I elements, instruction, layer;
};
vector<Port> partition(const Decoder &);
vector<Link> link(const Decoder &, const vector<Port> &);

// Packed tensors are concatenations of rectangular regions of source tensors.
struct Region {
  string key, source;
  I rows, cols, row, col, height, width;
};
vector<Region> regions(const Decoder &, I rank);
struct Storage {
  string path;
  I offset, bytes;
};
using Locations = std::map<string, Storage>;
void redistribute(const Decoder &src, const vector<Locations> &files,
                  const Decoder &dst, I rank, const string &header,
                  const string &path);
} // namespace arc
