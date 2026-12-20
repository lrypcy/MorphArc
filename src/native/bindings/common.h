#pragma once
#define PY_SSIZE_T_CLEAN
#include "decoder.h"
#include <Python.h>
#include <memory>
#include <utility>
namespace binding {
using namespace arc;
using Obj = PyObject *;
struct PythonError {};
struct Decref {
  void operator()(Obj o) const { Py_DECREF(o); }
};
using Ref = std::unique_ptr<PyObject, Decref>;
inline Ref own(Obj o) {
  if (!o)
    throw PythonError{};
  return Ref(o);
}
inline Ref text(const string &x) {
  return own(PyUnicode_FromStringAndSize(x.data(), x.size()));
}
inline Ref integer(I x) { return own(PyLong_FromLongLong(x)); }
inline Ref list() { return own(PyList_New(0)); }
inline Ref dict() { return own(PyDict_New()); }
inline void append(const Ref &a, const Ref &x) {
  if (PyList_Append(a.get(), x.get()) < 0)
    throw PythonError{};
}
inline void put(const Ref &d, const string &k, const Ref &x) {
  if (PyDict_SetItem(d.get(), text(k).get(), x.get()) < 0)
    throw PythonError{};
}
inline void check(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}
inline string str(Obj o) {
  check(PyUnicode_Check(o), "expected a string");
  Py_ssize_t n;
  auto value = PyUnicode_AsUTF8AndSize(o, &n);
  if (!value)
    throw PythonError{};
  return string(value, n);
}
inline I number(Obj o) {
  check(PyLong_Check(o) && !PyBool_Check(o), "expected integer");
  I x = PyLong_AsLongLong(o);
  if (PyErr_Occurred()) {
    PyErr_Clear();
    throw std::invalid_argument("integer out of range");
  }
  return x;
}
inline I count(Obj seq) {
  check(PyList_Check(seq) || PyTuple_Check(seq), "expected a list or tuple");
  return PyList_Check(seq) ? PyList_Size(seq) : PyTuple_Size(seq);
}
inline Obj at(Obj seq, I i) {
  check(i >= 0 && i < count(seq), "invalid argument count");
  return PyList_Check(seq) ? PyList_GetItem(seq, i) : PyTuple_GetItem(seq, i);
}
inline vector<I> numbers(Obj seq) {
  vector<I> result;
  for (I i = 0; i < count(seq); ++i)
    result.push_back(number(at(seq, i)));
  return result;
}
inline vector<string> strings(Obj seq) {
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

Source source(Obj);
Decoder config(Obj);
Obj fitHardware(Obj, Obj);
Obj simulatePipeline(Obj, Obj);
Obj generateLayouts(Obj, Obj);
Obj fitRegression(Obj, Obj);
Obj estimateCost(Obj, Obj);
Obj runVM(Obj, Obj);
Obj autotune(Obj, Obj);
Obj rankPlan(Obj, Obj);
Obj forward(Obj, Obj);
Obj choose(Obj, Obj);
Obj startup(Obj, Obj);
Obj splitMatrix(Obj,Obj);
Obj joinMatrix(Obj,Obj);
Obj partitionPlan(Obj, Obj);
Obj linkParts(Obj, Obj);
Obj storageShapes(Obj, Obj);
Obj redistributeWeights(Obj, Obj);
} // namespace binding
