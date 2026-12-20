"""Apply explicit, transactional edits to a matrix source and verify the result."""

import argparse, copy, json
from pathlib import Path
from .ir import default_dialect
from .pipeline import specialize


def edit(spec, changes, bindings=None, *, allow_signature_change=False):
    def lower(doc):
        return specialize(doc, bindings or {}, default_dialect())

    original = lower(spec)
    doc = copy.deepcopy(spec)
    nodes = doc["nodes"]
    for change in changes:
        op = change["edit"]
        name = change.get("name")
        names = [node[0] for node in nodes]
        known = set(doc["inputs"]) | set(names)
        if op == "input_shape":
            if name not in doc["inputs"]:
                raise ValueError("unknown input")
            doc["inputs"][name] = list(change["shape"])
        elif op == "planner":
            doc["planner"] = change["value"]
        elif op == "output":
            doc["output"] = name
        elif op == "insert":
            index = names.index(change["before"]) if "before" in change else len(nodes)
            nodes.insert(index, [name, change["op"], *change["args"]])
        elif op == "replace":
            index = names.index(name)
            nodes[index] = [name, change["op"], *change.get("args", nodes[index][2:])]
        elif op in ("rename", "bypass"):
            target = change["to"]
            index = names.index(name)
            if op == "rename":
                if target in known:
                    raise ValueError("duplicate value")
                nodes[index][0] = target
            else:
                if target not in nodes[index][2:]:
                    raise ValueError("bypass must select an operand")
                nodes.pop(index)
            for node in nodes:
                node[2:] = [target if x == name else x for x in node[2:]]
            if doc["output"] == name:
                doc["output"] = target
        else:
            raise ValueError(f"unknown edit {op}")
    result = lower(doc)
    if not allow_signature_change and (
        list(doc["inputs"].items()) != list(spec["inputs"].items())
        or result.output != original.output
        or result.shapes[result.output] != original.shapes[original.output]
    ):
        raise ValueError("public signature changed")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-signature-change", action="store_true")
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text())
    edited = edit(
        json.loads(args.source.read_text()),
        recipe["changes"],
        recipe.get("bindings"),
        allow_signature_change=args.allow_signature_change,
    )
    with args.output.open("x") as f:
        json.dump(edited, f, indent=2)
        f.write("\n")
