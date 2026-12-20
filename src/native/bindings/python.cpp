// CPython stable ABI boundary. No borrowed Python objects enter the compiler.
#include "common.h"
namespace binding {
Source source(Obj args) {
  Source src;
  Obj inputs = at(args, 0), nodes = at(args, 1);
  check(PyDict_Check(inputs), "expected input dictionary");
  Py_ssize_t pos = 0;
  Obj key, val;
  while (PyDict_Next(inputs, &pos, &key, &val)) {
    check(count(val) == 2, "invalid matrix rank");
    src.inputs.emplace_back(str(key),
                            Shape{number(at(val, 0)), number(at(val, 1))});
  }
  for (I i = 0; i < count(nodes); ++i)
    src.nodes.push_back(strings(at(nodes, i)));
  src.output = str(at(args, 2));
  auto mode = str(at(args, 3));
  check(mode == "coalesce-v1" || mode == "best-fit", "unknown arena layout");
  src.coalesce = mode == "coalesce-v1";
  return src;
}

Ref instructions(const Graph &g) {
  auto rows = list();
  for (const auto &v : g.values)
    if (v.op != Input && v.offset >= 0) {
      auto row = list();
      append(row, text(v.name));
      append(row, text(ops[v.op]));
      append(row, text(g.values[v.a].name));
      if (v.b >= 0)
        append(row, text(g.values[v.b].name));
      append(rows, row);
    }
  return rows;
}
Obj graph(Obj, Obj args) {
  return protect([&] {
    auto src = source(args);
    auto passes = strings(at(args, 4));
    auto g = native([&] { return verify(src); });
    vector<Snapshot> snapshots;
    if (!passes.empty())
      snapshots = native([&] { return run(std::move(g), passes); });
    auto history = list();
    for (auto &s : snapshots) {
      auto row = own(Py_BuildValue("(OOid)", instructions(s.graph).get(),
                                   integer(s.graph.total).get(),
                                   int(s.graph.coalesce), s.micros));
      append(history, row);
    }
    auto &end = snapshots.empty() ? g : snapshots.back().graph;
    auto shapes = dict(), offsets = dict();
    for (auto &v : end.values) {
      if (v.offset < 0 && !snapshots.empty())
        continue;
      put(shapes, v.name,
          own(Py_BuildValue("(ii)", int(v.shape[0]), int(v.shape[1]))));
      if (v.offset >= 0)
        put(offsets, v.name, integer(v.offset));
    }
    return own(Py_BuildValue("(OOOOiO)", instructions(end).get(), shapes.get(),
                             offsets.get(), integer(end.total).get(),
                             int(end.coalesce), history.get()));
  });
}
Obj encode(Obj, Obj args) {
  return protect([&] {
    auto src = source(args);
    auto table = str(at(args, 4));
    auto bytes = native([&] { return bytecode(verify(src), table); });
    return own(PyBytes_FromStringAndSize(bytes.data(), bytes.size()));
  });
}
Obj codegen(Obj, Obj args) {
  return protect([&] {
    auto src = source(args);
    if (count(args) == 4)
      return text(native([&] { return dispatch(verify(src)); }));
    auto tile = number(at(args, 4));
    auto order = str(at(args, 5));
    bool capture = at(args, 6) == Py_True;
    auto result =
        native([&] { return loops(verify(src), tile, order, capture); });
    auto offsets = dict();
    for (auto &[key, offset] : result.snapshots)
      put(offsets, key, integer(offset));
    return own(Py_BuildValue("(OOO)", text(result.text).get(),
                             integer(result.total).get(), offsets.get()));
  });
}
Decoder config(Obj arg) {
  auto dims = numbers(at(arg, 0));
  check(dims.size() == 13, "invalid decoder arguments");
  check(PyBool_Check(at(arg, 2)), "expected boolean for tied embeddings");
  return {dims[0],
          dims[1],
          dims[2],
          dims[3],
          dims[4],
          dims[5],
          dims[6],
          dims[7],
          dims[8],
          dims[9],
          dims[10],
          dims[11],
          dims[12],
          str(at(arg, 1)),
          at(arg, 2) == Py_True,
          numbers(at(arg, 3))};
}
Obj lowerRank(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    I rank = number(at(args, 1));
    auto p = native([&] { return lower(d, rank); });
    auto slices = list(), ops = list();
    for (auto &s : p.slices) {
      auto shape = s.cols ? own(Py_BuildValue("(ii)", int(s.rows), int(s.cols)))
                          : own(Py_BuildValue("(i)", int(s.rows)));
      append(slices,
             own(Py_BuildValue("(ssOOii)", s.key.c_str(), s.source.c_str(),
                               shape.get(),
                               s.axis < 0 ? Py_None : integer(s.axis).get(),
                               int(s.start), int(s.end))));
    }
    for (auto &op : p.ops) {
      auto row = dict();
      put(row, "code", text(op.op));
      if (op.layer < 0) {
        if (PyDict_SetItemString(row.get(), "layer", Py_None) < 0)
          throw PythonError{};
      } else
        put(row, "layer", integer(op.layer));
      if (op.argument >= 0)
        put(row, op.op == "embed" ? "start" : "peer", integer(op.argument));
      if (!op.weight.empty())
        put(row, "weight", text(op.weight));
      append(ops, row);
    }
    return own(Py_BuildValue("(iiiiOOOO)", int(p.stage), int(p.lane),
                             int(p.first), int(p.end), slices.get(), ops.get(),
                             integer(p.kvBytes).get(),
                             integer(p.weightBytes).get()));
  });
}
Obj placeRanks(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    Obj rows = at(args, 1);
    vector<Device> devices;
    for (I i = 0; i < count(rows); ++i) {
      auto row = at(rows, i);
      devices.push_back(
          {PyFloat_AsDouble(at(row, 0)), PyFloat_AsDouble(at(row, 1))});
      if (PyErr_Occurred())
        throw PythonError{};
    }
    auto p = native([&] { return place(d, devices); });
    auto cuts = list();
    for (auto v : p.cuts)
      append(cuts, integer(v));
    return own(Py_BuildValue("(Od)", cuts.get(), p.cost));
  });
}
Obj decoder(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto symbol = str(at(args, 1));
    auto relu = numbers(at(args, 2));
    return text(native([&] { return decoderMLIR(d, symbol, relu); }));
  });
}
Obj assembly(Obj, Obj args) {
  return protect([&] {
    auto sourceText = str(at(args, 0));
    auto g = native([&] { return assemble(sourceText); });
    auto inputs = dict();
    for (const auto &v : g.values)
      if (v.op == Input)
        put(inputs, v.name,
            own(Py_BuildValue("[ii]", int(v.shape[0]), int(v.shape[1]))));
    return own(Py_BuildValue("{s:O,s:O,s:O}", "inputs", inputs.get(), "nodes",
                             instructions(g).get(), "output",
                             text(g.values[g.output].name).get()));
  });
}
PyMethodDef methods[] = {
    {"fit_profile", fitHardware, METH_O, "Fit hardware rates from timing samples."},
    {"simulate_pipeline", simulatePipeline, METH_VARARGS, "Schedule autoregressive requests."},
    {"layouts", generateLayouts, METH_VARARGS, "Generate legal TP and PP candidates."},
    {"fit_residual", fitRegression, METH_VARARGS, "Fit a regularized latency correction."},
    {"estimate", estimateCost, METH_VARARGS, "Estimate graph or decoder latency."},
    {"split_matrix",splitMatrix,METH_VARARGS,"Find live SSA boundaries."},
    {"join_matrix",joinMatrix,METH_VARARGS,"Verify and join SSA segments."},
    {"partition", partitionPlan, METH_VARARGS,
     "Partition the decoder into rank programs."},
    {"link", linkParts, METH_VARARGS,
     "Verify subgraph boundaries and link rank programs."},
    {"storage_shapes", storageShapes, METH_VARARGS,
     "Inspect fused weight dimensions."},
    {"redistribute", redistributeWeights, METH_VARARGS,
     "Stream between packed and unsharded layouts."},
    {"assemble", assembly, METH_VARARGS, "Expand verified tensor assembly."},
    {"execute", runVM, METH_VARARGS, "Run the matrix DAG on native workers."},
    {"tune", autotune, METH_VARARGS, "Benchmark kernel schedules."},
    {"rank_plan", rankPlan, METH_VARARGS, "Bind a rank program."},
    {"forward", forward, METH_VARARGS, "Run a decoder rank."},
    {"choose", choose, METH_VARARGS, "Synchronize a token."},
    {"startup", startup, METH_VARARGS, "Validate rank startup packets."},
    {"graph", graph, METH_VARARGS, "Verify and optimize ordered matrix SSA."},
    {"encode", encode, METH_VARARGS, "Emit MARC v1 register bytecode."},
    {"codegen", codegen, METH_VARARGS, "Lower to dispatch or tiled loop MLIR."},
    {"lower", lowerRank, METH_VARARGS, "Build a decoder rank program."},
    {"place", placeRanks, METH_VARARGS, "Plan contiguous stage cuts."},
    {"decoder", decoder, METH_VARARGS, "Generate native decoder MLIR."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_morpharc_core", nullptr, -1,
                      methods};
} // namespace binding
PyMODINIT_FUNC PyInit__morpharc_core() {
  return PyModule_Create(&binding::module);
}
