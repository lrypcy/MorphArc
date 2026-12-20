#include "cost.h"
#include "common.h"
#include "profile.h"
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
Obj fitHardware(Obj, Obj rows) {
  return protect([&] {
    check(count(rows) == 7, "expected seven hardware probes");
    auto probe = [&](I index) {
      auto row = at(rows, index);
      check(count(row) == 2 && count(at(row, 1)) <= 101,
            "invalid probe record");
      return Probe{number(at(row, 0)), numbers(at(row, 1))};
    };
    auto h = fitProfile(
        {probe(0), probe(1), probe(2), probe(3), probe(4), probe(5), probe(6)});
    return own(Py_BuildValue("(dddddd)", h.fp32Gflops, h.fp16Gflops,
                             h.bandwidthGBs, h.launchUs, h.linkGBs, h.linkUs));
  });
}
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
      auto rules = [&](I index) {
        PriceRules out;
        if (count(args) == 6)
          return out;
        auto obj = at(args, index);
        check(PyDict_Check(obj), "expected a price table");
        Py_ssize_t pos = 0;
        Obj k, v;
        while (PyDict_Next(obj, &pos, &k, &v)) {
          auto factor = PyFloat_AsDouble(v);
          if (PyErr_Occurred())
            throw PythonError{};
          out[str(k)] = factor;
        }
        return out;
      };
      auto prefill = rules(6), decode = rules(7);
      auto cost = native([&] { return estimate(d, h, w, prefill, decode); });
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
