// CPython stable ABI boundary. No borrowed Python objects enter the compiler.
#define PY_SSIZE_T_CLEAN
#include "decoder.h"
#include <Python.h>
#include <memory>
#include <utility>
namespace {
using namespace arc;
using Obj = PyObject *;
struct PythonError {};
struct Decref {
  void operator()(Obj o) const { Py_DECREF(o); }
};
using Ref = std::unique_ptr<PyObject, Decref>;
Ref own(Obj o) {
  if (!o)
    throw PythonError{};
  return Ref(o);
}
Ref text(const string &x) {
  return own(PyUnicode_FromStringAndSize(x.data(), x.size()));
}
Ref integer(I x) { return own(PyLong_FromLongLong(x)); }
Ref list() { return own(PyList_New(0)); }
Ref dict() { return own(PyDict_New()); }
void append(const Ref &a, const Ref &x) {
  if (PyList_Append(a.get(), x.get()) < 0)
    throw PythonError{};
}
void put(const Ref &d, const string &k, const Ref &x) {
  if (PyDict_SetItem(d.get(), text(k).get(), x.get()) < 0)
    throw PythonError{};
}
void check(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}
string str(Obj o) {
  check(PyUnicode_Check(o), "expected a string");
  Py_ssize_t n;
  auto value = PyUnicode_AsUTF8AndSize(o, &n);
  if (!value)
    throw PythonError{};
  return string(value, n);
}
I number(Obj o) {
  check(PyLong_Check(o) && !PyBool_Check(o), "expected integer");
  I x = PyLong_AsLongLong(o);
  if (PyErr_Occurred()) {
    PyErr_Clear();
    throw std::invalid_argument("integer out of range");
  }
  return x;
}
I count(Obj seq) {
  check(PyList_Check(seq) || PyTuple_Check(seq), "expected a list or tuple");
  return PyList_Check(seq) ? PyList_Size(seq) : PyTuple_Size(seq);
}
Obj at(Obj seq, I i) {
  check(i >= 0 && i < count(seq), "invalid argument count");
  return PyList_Check(seq) ? PyList_GetItem(seq, i) : PyTuple_GetItem(seq, i);
}
vector<I> numbers(Obj seq) {
  vector<I> result;
  for (I i = 0; i < count(seq); ++i)
    result.push_back(number(at(seq, i)));
  return result;
}
vector<string> strings(Obj seq) {
  vector<string> result;
  result.reserve(count(seq));
  for (I i = 0; i < count(seq); ++i)
    result.push_back(str(at(seq, i)));
  return result;
}
template <class F> auto native(F fn) {
  struct Unlock {
    PyThreadState *state = PyEval_SaveThread();
    ~Unlock() { PyEval_RestoreThread(state); }
  } unlock;
  return fn();
}
template <class F> Obj protect(F fn) {
  try {
    return fn().release();
  } catch (const PythonError &) {
  } catch (const std::length_error &e) {
    PyErr_SetString(PyExc_MemoryError, e.what());
  } catch (const std::bad_alloc &) {
    PyErr_NoMemory();
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_ValueError, e.what());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "native compiler failure");
  }
  return nullptr;
}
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
PyMethodDef methods[] = {
    {"graph", graph, METH_VARARGS, "Verify and optimize ordered matrix SSA."},
    {"encode", encode, METH_VARARGS, "Emit MARC v1 register bytecode."},
    {"codegen", codegen, METH_VARARGS, "Lower to dispatch or tiled loop MLIR."},
    {"lower", lowerRank, METH_VARARGS, "Build a decoder rank program."},
    {"place", placeRanks, METH_VARARGS, "Plan contiguous stage cuts."},
    {"decoder", decoder, METH_VARARGS, "Generate native decoder MLIR."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_morpharc_core", nullptr, -1,
                      methods};
} // namespace
PyMODINIT_FUNC PyInit__morpharc_core() { return PyModule_Create(&module); }
