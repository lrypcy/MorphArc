#include "partition.h"
#include "common.h"
namespace binding {
namespace {
Ref rows(const vector<vector<string>> &items) {
  auto result = list();
  for (const auto &row : items) {
    auto values = list();
    for (const auto &s : row)
      append(values, text(s));
    append(result, values);
  }
  return result;
}
} // namespace
Obj splitMatrix(Obj, Obj args) {
  return protect([&] {
    auto src = source(args);
    auto cuts = numbers(at(args, 4));
    auto parts = native([&] { return splitGraph(src, cuts); });
    auto result = list();
    for (auto &part : parts) {
      auto inputs = dict(), outputs = list(), item = dict();
      for (auto &[key, shape] : part.inputs)
        put(inputs, key,
            own(Py_BuildValue("[ii]", int(shape[0]), int(shape[1]))));
      for (auto &key : part.outputs)
        append(outputs, text(key));
      put(item, "inputs", inputs);
      put(item, "nodes", rows(part.nodes));
      put(item, "outputs", outputs);
      append(result, item);
    }
    return result;
  });
}
Obj joinMatrix(Obj, Obj args) {
  return protect([&] {
    auto signature = source(args);
    auto records = at(args, 4);
    vector<Segment> parts;
    for (I i = 0; i < count(records); ++i) {
      auto record = at(records, i);
      auto seg = source(record);
      parts.push_back({std::move(seg.inputs), std::move(seg.nodes),
                       strings(at(record, 4))});
    }
    native([&] { joinGraph(signature, parts); });
    vector<vector<string>> nodes;
    for (auto &p : parts)
      nodes.insert(nodes.end(), p.nodes.begin(), p.nodes.end());
    return rows(nodes);
  });
}

Obj partitionPlan(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto parts = native([&] { return partition(d); });
    auto result = list();
    for (const auto &p : parts) {
      auto ins = list();
      for (const auto &op : p.instructions)
        append(ins, own(Py_BuildValue(
                        "[sOOs]", op.op.c_str(), integer(op.layer).get(),
                        integer(op.argument).get(), op.weight.c_str())));
      append(result, own(Py_BuildValue("[iiiiiO]", int(p.rank), int(p.first),
                                       int(p.end), int(p.width), int(p.bytes),
                                       ins.get())));
    }
    return result;
  });
}
Obj linkParts(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto parts = at(args, 1);
    vector<Port> ports;
    for (I i = 0; i < count(parts); ++i) {
      auto row = at(parts, i);
      check(count(row) == 6, "invalid port");
      Port p{number(at(row, 0)), number(at(row, 1)), number(at(row, 2)),
             number(at(row, 3)), number(at(row, 4)), {}};
      auto ins = at(row, 5);
      for (I j = 0; j < count(ins); ++j) {
        auto item = at(ins, j);
        check(count(item) == 4, "invalid instruction");
        p.instructions.push_back({str(at(item, 0)), number(at(item, 1)),
                                  number(at(item, 2)), str(at(item, 3))});
      }
      ports.push_back(std::move(p));
    }
    auto links = native([&] { return arc::link(d, ports); });
    auto result = list();
    for (auto &l : links)
      append(result,
             own(Py_BuildValue("{s:O,s:O,s:s,s:O,s:O,s:O}", "from",
                               integer(l.from).get(), "to", integer(l.to).get(),
                               "kind", l.kind.c_str(), "elements",
                               integer(l.elements).get(), "instruction",
                               integer(l.instruction).get(), "layer",
                               integer(l.layer).get())));
    return result;
  });
}
Obj storageShapes(Obj, Obj args) {
  return protect([&] {
    auto d = config(at(args, 0));
    auto rank = number(at(args, 1));
    auto pieces = native([&] { return regions(d, rank); });
    auto result = list();
    for (auto &r : pieces)
      append(result,
             own(Py_BuildValue("(sOO)", r.key.c_str(), integer(r.height).get(),
                               integer(r.cols ? r.width : 0).get())));
    return result;
  });
}
Obj redistributeWeights(Obj, Obj args) {
  return protect([&] {
    auto src = config(at(args, 0)), dst = config(at(args, 1));
    auto rank = number(at(args, 2));
    auto table = at(args, 3);
    vector<Locations> files;
    for (I i = 0; i < count(table); ++i) {
      auto parts = at(table, i);
      Locations entries;
      for (I j = 0; j < count(parts); ++j) {
        auto item = at(parts, j);
        Storage file{str(at(item, 1)), number(at(item, 2)),
                     number(at(item, 3))};
        check(entries.emplace(str(at(item, 0)), file).second,
              "duplicate storage key");
      }
      files.push_back(std::move(entries));
    }
    auto header = str(at(args, 4)), path = str(at(args, 5));
    native([&] { redistribute(src, files, dst, rank, header, path); });
    return own(Py_NewRef(Py_None));
  });
}
} // namespace binding
