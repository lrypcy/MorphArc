#include "cost.h"
#include "common.h"
namespace binding {
namespace {
Ref real(double v) { return own(PyFloat_FromDouble(v)); }
Ref phase(const PhaseCost &phase) {
  auto result = dict(), ranks = list();
  put(result, "latency_us", real(phase.latency));
  for (auto &rank : phase.ranks) {
    auto row = dict(), nodes = list();
    put(row, "rank", integer(rank.rank));
    put(row, "weight_bytes", integer(rank.weightBytes));
    put(row, "kv_bytes", integer(rank.kvBytes));
    for (auto &e : rank.nodes) {
      auto n = dict();
      put(n, "name", text(e.name));
      put(n, "op", text(e.op));
      put(n, "layer", integer(e.layer));
      put(n, "flops", real(e.flops));
      put(n, "bytes", real(e.bytes));
      put(n, "kv_traffic_bytes", real(e.kvTraffic));
      put(n, "transfer_bytes", real(e.transfer));
      put(n, "compute_us", real(e.compute));
      put(n, "memory_us", real(e.memory));
      put(n, "launch_us", real(e.launch));
      put(n, "network_us", real(e.network));
      put(n, "start_us", real(e.start));
      put(n, "estimated_us", real(e.duration()));
      append(nodes, n);
    }
    put(row, "nodes", nodes);
    append(ranks, row);
  }
  put(result, "ranks", ranks);
  return result;
}
} // namespace
Obj estimateCost(Obj, Obj args) {
  return protect([&] {
    auto profile = at(args, 0);
    auto value = [&](I i) {
      auto v = PyFloat_AsDouble(at(profile, i));
      if (PyErr_Occurred())
        throw PythonError{};
      return v;
    };
    Hardware h{value(0),
               value(1),
               value(2),
               value(3),
               value(4),
               value(5),
               at(profile, 6) == Py_True};
    auto result = dict();
    if (at(args, 1) == Py_True) {
      auto d = config(at(args, 2));
      Workload w{number(at(args, 3)), number(at(args, 4)), number(at(args, 5))};
      auto cost = native([&] { return estimate(d, h, w); });
      put(result, "prefill", phase(cost.prefill));
      if (w.tokens > 1)
        put(result, "decode", phase(cost.decode));
    } else {
      auto src = source(at(args, 2));
      auto workers = number(at(args, 3));
      auto cost = native([&] { return estimate(src, h, workers); });
      put(result, "matrix", phase(cost));
    }
    return result;
  });
}
} // namespace binding
