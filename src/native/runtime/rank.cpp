#include "runtime.h"
namespace arc {
RankRuntime::RankRuntime(const Decoder &d, I rank)
    : program(lower(d, rank)), tp(d.tp), pp(d.pp), owner((pp - 1) * tp) {}
void RankRuntime::forward(RankDevice &device, bool greedy,
                          bool isolated) const {
  if (isolated && tp != 1)
    throw std::invalid_argument("isolated stages require a single TP lane");
  const bool ordered = tp > 2 || (tp > 1 && pp > 1);
  if (greedy && (tp == 1 || pp != 1))
    throw std::invalid_argument("greedy gather requires pure TP");
  for (I i = 0; i < I(program.ops.size()); ++i) {
    const auto &op = program.ops[i];
    const auto &code = op.op;
    device.begin(i);
    if (isolated && code == "recv")
      device.compute({"import_hidden", -1, -1, {}});
    else if (isolated && code == "send")
      device.fence();
    else if (code == "send" || code == "recv") {
      device.exchange(code == "send" ? Exchange::Send : Exchange::Receive,
                      op.argument, false);
    } else if (code == "reduce" || code == "gather" || code == "gather_tail") {
      // Wider rings can stall GPU command buffers waiting on a peer.
      // Hybrid stages must also issue their zero contributions in lockstep.
      if (greedy && code == "gather")
        device.compute({"pack_candidate", -1, -1, {}});
      if (ordered)
        device.fence();
      device.exchange(code == "reduce" ? Exchange::Sum : Exchange::Gather, -1,
                      ordered);
      if (code == "gather_tail")
        device.compute({"tail", -1, -1, {}});
      if (ordered)
        device.fence();
      if (greedy && code == "gather")
        device.compute({"unpack_candidate", -1, -1, {}});
    } else {
      if (code == "zero_logits")
        device.fence();
      device.compute(op);
    }
    device.end(i);
  }
}
void RankRuntime::synchronize(Transport &device) const {
  if (tp * pp == 1)
    return;
  bool ordered = tp > 2 || (tp > 1 && pp > 1);
  if (ordered)
    device.fence();
  device.exchange(Exchange::Sum, -1, ordered);
}
void checkStartup(const vector<vector<I>> &packets, I world) {
  if (world <= 0 || I(packets.size()) != world)
    throw std::invalid_argument("invalid startup rank count");
  string failures;
  for (I i = 0; i < world; ++i) {
    if (packets[i].size() != 33)
      throw std::invalid_argument("invalid startup packet");
    if (packets[i][0])
      failures += (failures.empty() ? "" : ", ") + std::to_string(i);
  }
  if (!failures.empty())
    throw std::invalid_argument("artifact validation failed on ranks [" +
                                failures + "]");
  for (const auto &row : packets)
    if (row != packets[0])
      throw std::invalid_argument(
          "different manifests or requests across ranks");
}
} // namespace arc
