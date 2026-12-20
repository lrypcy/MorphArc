#pragma once
#include "graph.h"
namespace arc {
struct Decoder {
  I hidden, ffn, layers, width, kv, dim, vocab, tp, pp, capacity, bytes;
  I quantStart, quantEnd;
  string family;
  bool tied;
  vector<I> bounds;
};
struct Slice {
  string key, source;
  I rows, cols, axis, start, end;
};
struct Instruction {
  string op;
  I layer = -1, argument = -1;
  string weight;
};
struct Program {
  I rank, stage, lane, first, end;
  I kvBytes = 0, weightBytes = 0;
  vector<Slice> slices;
  vector<Instruction> ops;
};
I rankCount(const Decoder &);
Program lower(const Decoder &, I rank);
struct Device {
  double budgetMiB, bandwidth;
};
struct Placement {
  double cost;
  vector<I> cuts;
};
Placement place(const Decoder &, const vector<Device> &);
string decoderMLIR(const Decoder &, const string &symbol,
                   const vector<I> &relu);
} // namespace arc
