#include "optimization.h"
#include "common.h"
namespace binding {
namespace {
double scalar(Obj v) {
  check(PyFloat_Check(v) || (PyLong_Check(v) && !PyBool_Check(v)),
        "expected real number");
  double x = PyFloat_AsDouble(v);
  if (PyErr_Occurred())
    throw PythonError{};
  return x;
}
Ref reals(const vector<double> &values) {
  auto out = list();
  for (double x : values)
    append(out, own(PyFloat_FromDouble(x)));
  return out;
}
} // namespace
Obj simulatePipeline(Obj, Obj args) {
  return protect([&] {
    auto stages = [](Obj data) {
      vector<StageTime> result;
      for (I i = 0; i < count(data); ++i) {
        auto r = at(data, i);
        check(count(r) == 2, "expected stage and transfer times");
        result.push_back({scalar(at(r, 0)), scalar(at(r, 1))});
      }
      return result;
    };
    auto a = stages(at(args, 0)), b = stages(at(args, 1));
    I requests = number(at(args, 2)), tokens = number(at(args, 3));
    check(PyBool_Check(at(args, 4)) && PyBool_Check(at(args, 5)),
          "expected boolean flags");
    bool shared = at(args, 4) == Py_True, trace = at(args, 5) == Py_True;
    auto s =
        native([&] { return simulate(a, b, requests, tokens, shared, trace); });
    auto events = list();
    for (auto &e : s.events)
      append(events, own(Py_BuildValue(
                         "(iiisdd)", int(e.request), int(e.step), int(e.stage),
                         e.transfer ? "link" : "compute", e.start, e.end)));
    return own(Py_BuildValue("(dOOO)", s.makespan, reals(s.first).get(),
                             reals(s.completion).get(), events.get()));
  });
}
Obj generateLayouts(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto n = number(at(args, 1));
    double cap = scalar(at(args, 2));
    auto options = native([&] { return layouts(d, n, cap); });
    auto out = list();
    for (auto &x : options) {
      auto cuts = list();
      for (auto i : x.cuts)
        append(cuts, integer(i));
      append(out,
             own(Py_BuildValue("(iiO)", int(x.tp), int(x.pp), cuts.get())));
    }
    return out;
  });
}
Obj fitRegression(Obj, Obj args) {
  return protect([&] {
    auto data = at(args, 0);
    check(count(data) <= 100000, "too many regression samples");
    vector<vector<double>> rows;
    for (I i = 0; i < count(data); ++i) {
      auto r = at(data, i);
      check(count(r) <= 65, "too many features");
      rows.emplace_back();
      for (I j = 0; j < count(r); ++j)
        rows.back().push_back(scalar(at(r, j)));
    }
    auto penalty = scalar(at(args, 1));
    auto m = native([&] { return fitResidual(rows, penalty); });
    return own(Py_BuildValue("(OOOd)", reals(m.center).get(),
                             reals(m.scale).get(), reals(m.weights).get(),
                             m.intercept));
  });
}
} // namespace binding
