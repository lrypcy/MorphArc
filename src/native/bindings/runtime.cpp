#include "runtime.h"
#include "common.h"
#include <chrono>
#include <cstring>

namespace binding {
Obj runVM(Obj, Obj args) {
  return protect([&] {
    auto src = source(args);
    auto workers = number(at(args, 5));
    auto graph = native([&] { return verify(src); });
    auto blocks = at(args, 4);
    check(count(blocks) == I(src.inputs.size()), "invalid VM inputs");
    vector<Tensor> inputs;
    for (I i = 0; i < count(blocks); ++i) {
      char *ptr;
      Py_ssize_t size;
      if (PyBytes_AsStringAndSize(at(blocks, i), &ptr, &size) < 0)
        throw PythonError{};
      check(size == graph.values[i].size() * I(sizeof(float)),
            "invalid VM buffer");
      auto &data = inputs.emplace_back(size / sizeof(float));
      std::memcpy(data.data(), ptr, size);
    }
    auto result =
        native([&] { return execute(graph, std::move(inputs), workers); });
    auto events = list();
    for (auto &e : result.events) {
      const auto &v = graph.values[e.id];
      append(events, own(Py_BuildValue(
                         "{s:O,s:s,s:O,s:O}", "node", text(v.name).get(), "op",
                         ops[v.op], "start_ns", integer(e.start).get(),
                         "duration_ns", integer(e.duration).get())));
    }
    auto bytes = own(PyBytes_FromStringAndSize(
        reinterpret_cast<char *>(result.output.data()),
        result.output.size() * sizeof(float)));
    return own(PyTuple_Pack(2, bytes.get(), events.get()));
  });
}

Obj autotune(Obj, Obj args) {
  return protect([&] {
    auto target = str(at(args, 0));
    auto repeats = number(at(args, 1));
    auto prepare = at(args, 2), validate = at(args, 3);
    Ref callable, result;
    auto search = tune(
        target, repeats,
        [&](const Schedule &s) -> Invoke {
          callable = own(PyObject_CallFunction(prepare, "is", int(s.columns),
                                               s.order.c_str()));
          return [&] { result = own(PyObject_CallNoArgs(callable.get())); };
        },
        [&] {
          own(PyObject_CallFunctionObjArgs(validate, result.get(), nullptr));
        });
    auto rows = list();
    for (size_t i = 0; i < search.candidates.size(); ++i) {
      auto &s = search.candidates[i];
      append(rows, own(Py_BuildValue("(isd)", int(s.columns), s.order.c_str(),
                                     search.medians[i])));
    }
    return own(Py_BuildValue("(iO)", int(search.best), rows.get()));
  });
}

namespace {
constexpr const char *planName = "MorphArc.RankRuntime";
RankRuntime &plan(Obj capsule) {
  auto *p = static_cast<RankRuntime *>(PyCapsule_GetPointer(capsule, planName));
  if (!p)
    throw PythonError{};
  return *p;
}
Ref attr(Obj obj, const char *name) {
  return own(PyObject_GetAttrString(obj, name));
}
Ref keep(Obj obj) { return own(Py_NewRef(obj)); }

// The Python wheel exposes MLX tensors and Ring operations as Python objects.
// Keep the ownership and calling conventions here, outside the native
// controller.
struct MetalDevice : RankDevice {
  Obj session, tokens;
  Ref mx, dist, group, observer, ops, x, residual, normal, ordered, sum, gather,
      block;
  bool profile;
  I start = 0;
  MetalDevice(Obj s, Obj t)
      : session(s), tokens(t), mx(attr(s, "_mx")),
        dist(attr(mx.get(), "distributed")), group(attr(s, "world")),
        observer(attr(s, "observer")), ops(attr(s, "_ops")),
        profile(attr(s, "profile").get() == Py_True) {
    normal = dict();
    ordered = dict();
    put(normal, "group", group);
    put(ordered, "group", group);
    put(ordered, "stream", attr(mx.get(), "cpu"));
    sum = attr(dist.get(), "all_sum");
    gather = attr(dist.get(), "all_gather");
    block = attr(session, "_block");
  }
  void begin(I i) override {
    if (observer.get() != Py_None)
      own(PyObject_CallMethod(observer.get(), "begin", "(O)",
                              at(ops.get(), i)));
    if (profile)
      start = now();
  }
  static I now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
        .count();
  }
  void end(I i) override {
    if (observer.get() != Py_None)
      own(PyObject_CallMethod(observer.get(), "end", "(O)", x.get()));
    if (profile) {
      fence();
      own(PyObject_CallMethod(
          session, "_record", "OOOO", at(ops.get(), i), integer(start).get(),
          integer(now() - start).get(), integer(count(tokens)).get()));
    }
  }
  void fence() override {
    own(PyObject_CallMethod(mx.get(), "eval", "(O)", x.get()));
  }
  void compute(const Instruction &op) override {
    const auto &code = op.op;
    if (code == "attention" || code == "swiglu" || code == "zero_partial")
      residual = keep(x.get());
    if (code == "import_hidden")
      x = keep(tokens);
    else if (code == "residual") {
      x = own(PyNumber_Add(x.get(), residual.get()));
      residual.reset();
    } else if (code == "embed")
      x = own(PyObject_CallMethod(session, "_embed", "OO", tokens,
                                  integer(op.argument).get()));
    else if (code == "zero_embed")
      x = own(PyObject_CallMethod(session, "_zero_embed", "O",
                                  integer(count(tokens)).get()));
    else if (code == "zero_partial")
      x = own(PyObject_CallMethod(mx.get(), "zeros_like", "(O)", x.get()));
    else if (code == "zero_logits")
      x = own(PyObject_CallMethod(session, "_zero_logits", nullptr));
    else if (code == "logits")
      x = own(PyObject_CallMethod(session, "_logits", "Os", x.get(),
                                  op.weight.c_str()));
    else if (code == "attention" || code == "swiglu")
      x = own(PyObject_CallFunction(block.get(), "Osi", x.get(), code.c_str(),
                                    int(op.layer)));
    else if (code == "tail" || code == "pack_candidate" ||
             code == "unpack_candidate")
      x = own(
          PyObject_CallMethod(session, ("_" + code).c_str(), "(O)", x.get()));
    else
      throw std::invalid_argument("unsupported rank instruction");
  }
  void exchange(Exchange kind, I peer, bool cpu) override {
    Ref args, fn;
    const auto &kw = cpu ? ordered : normal;
    switch (kind) {
    case Exchange::Receive:
      fn = attr(dist.get(), "recv");
      args = own(Py_BuildValue("((OO)OO)", integer(count(tokens)).get(),
                               attr(attr(session, "m").get(), "hidden").get(),
                               attr(session, "dt").get(), integer(peer).get()));
      break;
    case Exchange::Send:
      fn = attr(dist.get(), "send");
      args = own(PyTuple_Pack(2, x.get(), integer(peer).get()));
      break;
    default:
      fn = keep(kind == Exchange::Sum ? sum.get() : gather.get());
      args = own(PyTuple_Pack(1, x.get()));
    }
    x = own(PyObject_Call(fn.get(), args.get(), kw.get()));
  }
};
} // namespace
Obj rankPlan(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto rank = number(at(args, 1));
    auto p = native([&] { return std::make_unique<RankRuntime>(d, rank); });
    auto capsule = own(PyCapsule_New(p.get(), planName, [](Obj o) {
      delete static_cast<RankRuntime *>(PyCapsule_GetPointer(o, planName));
    }));
    auto *runtime = p.release();
    return own(Py_BuildValue(
        "(OOO)", capsule.get(), integer(runtime->owner).get(),
        (runtime->tp > 1 && runtime->pp == 1) ? Py_True : Py_False));
  });
}
Obj forward(Obj, Obj args) {
  return protect([&] {
    auto &p = plan(at(args, 0));
    MetalDevice device(at(args, 1), at(args, 2));
    p.forward(device, at(args, 3) == Py_True,
              count(args) == 5 && at(args, 4) == Py_True);
    return std::move(device.x);
  });
}
Obj choose(Obj, Obj args) {
  return protect([&] {
    auto &p = plan(at(args, 0));
    MetalDevice device(at(args, 1), Py_None);
    check(p.program.rank != p.owner || at(args, 2) != Py_None,
          "missing owner logits");
    device.x = own(
        PyObject_CallMethod(device.session, "_proposal", "(O)",
                            p.program.rank == p.owner ? at(args, 2) : Py_None));
    p.synchronize(device);
    return own(PyObject_CallMethod(device.x.get(), "item", nullptr));
  });
}
Obj startup(Obj, Obj args) {
  return protect([&] {
    Obj mx = at(args, 0), world = at(args, 1), packet = at(args, 2);
    auto kw = dict();
    put(kw, "group", keep(world));
    put(kw, "stream", attr(mx, "cpu"));
    auto gather = attr(attr(mx, "distributed").get(), "all_gather");
    auto input = own(PyTuple_Pack(1, packet));
    auto gathered = own(PyObject_Call(gather.get(), input.get(), kw.get()));
    auto table =
        own(PyObject_CallMethod(gathered.get(), "reshape", "ii", -1, 33));
    auto data = own(PyObject_CallMethod(table.get(), "tolist", nullptr));
    auto rows = data.get();
    vector<vector<I>> packets;
    for (I i = 0; i < count(rows); ++i)
      packets.push_back(numbers(at(rows, i)));
    checkStartup(
        packets,
        number(own(PyObject_CallMethod(world, "size", nullptr)).get()));
    return keep(Py_None);
  });
}
} // namespace binding
