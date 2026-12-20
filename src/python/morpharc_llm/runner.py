"""Generation, profiling and teacher-forced parity checks."""

import json, time, statistics
from pathlib import Path
import numpy as np
from .compiler import digest


def open_session(folder, distributed, request):
    if (
        not distributed
        and json.loads((folder / "manifest.json").read_text()).get("target") == "cpu"
    ):
        from .native import NativeSession

        return NativeSession(folder)
    from .backend import Session as MetalSession

    return MetalSession(folder, distributed, request)


def prompt(folder, ids, text, chat=None, system=None):
    if ids is not None:
        return [int(t) for t in ids.split(",")], None
    from .tokenizer import ByteBPE

    path = Path(folder) / "tokenizer.json"
    if (
        digest(path)
        != json.loads((path.parent / "manifest.json").read_text())["files"][
            "tokenizer.json"
        ]
    ):
        raise ValueError("tokenizer integrity failure")
    codec = ByteBPE(path)
    if chat is not None:
        family = json.loads((path.parent / "manifest.json").read_text())["config"][
            "model_type"
        ]
        return codec.chat(chat, family, system), codec
    return codec.encode(text), codec


def generate(session, ids, steps, chunk):
    if (
        not ids
        or min(steps, chunk) < 1
        or len(ids) + steps - 1 > session.layout.capacity
    ):
        raise ValueError("invalid prompt, steps or context capacity")
    session.reset()
    out = []
    timings = []
    start = time.perf_counter_ns()
    for i in range(0, len(ids), chunk):
        batch = ids[i : i + chunk]
        if i + chunk < len(ids):
            session.forward(batch)
    for i in range(steps):
        if i:
            batch = [out[-1]]
        if hasattr(session, "greedy_step"):
            out.append(session.greedy_step(batch))
        else:
            out.append(session.choose(session.forward(batch)))
        now = time.perf_counter_ns()
        timings.append((now - start) / 1e6)
        if out[-1] == session.m.eos or out[-1] in session.m.extra_eos:
            break
        start = now
    return out, timings


def run(args):

    ids, codec = prompt(args.folder, args.ids, args.prompt, args.chat, args.system)
    s = open_session(
        args.folder,
        args.distributed,
        request=[
            "run",
            ids,
            args.chunk,
            args.tokens,
            args.repeat,
            args.warmup,
            bool(args.trace),
        ],
    )
    if args.repeat < 1 or args.warmup < 0:
        raise ValueError("invalid run count")
    for _ in range(args.warmup):
        generate(s, ids, args.tokens, args.chunk)
    measures = []
    for _ in range(args.repeat):
        output, times = generate(s, ids, args.tokens, args.chunk)
        measures.append(times)
    if args.trace:
        s.profile = True
        generate(s, ids, args.tokens, args.chunk)
        Path(f"{args.trace}.{s.rank}.json").write_text(
            json.dumps({"traceEvents": s.events})
        )
    if s.rank == s.output_rank:
        decode = [v for times in measures for v in times[1:]]
        print(
            json.dumps(
                dict(
                    prompt_ids=ids,
                    output_ids=output,
                    text=codec.decode(output) if codec else None,
                    warmup=args.warmup,
                    repeats=args.repeat,
                    ttft_ms=statistics.median(t[0] for t in measures),
                    median_decode_ms=statistics.median(decode) if decode else None,
                    decode_tokens_s=(
                        1000 * len(decode) / sum(decode) if decode else None
                    ),
                    rank_count=s.layout.world,
                    precision=s.layout.precision,
                    **(
                        {"samples_ms": measures}
                        if getattr(args, "samples", False)
                        else {}
                    ),
                ),
                ensure_ascii=False,
            )
        )


def verify(args):
    from .reference import Reference

    ids = [int(t) for t in args.ids.split(",")]
    s = open_session(args.folder, args.distributed, request=["verify", ids, args.chunk])
    if args.chunk < 1 or not 1 <= len(ids) <= s.layout.capacity:
        raise ValueError("invalid verification sequence")
    # Keep independent dense reference weights off worker ranks.
    outputs = []
    for start in range(0, len(ids), args.chunk):
        logits = s.forward(ids[start : start + args.chunk])
        if s.rank == s.output_rank:
            outputs.append((s.position, np.array(logits).astype("f")))
    # Reuse the cache after reset and exercise every decode offset.
    s.reset()
    for token in ids:
        logits = s.forward([token])
        if s.rank == s.output_rank:
            outputs.append((s.position, np.array(logits).astype("f")))
    if s.rank != s.output_rank:
        return
    layout = s.layout
    # The oracle no longer needs the device weights or KV cache.
    del s
    ref = Reference(args.source)
    expected = {}
    errors = []
    matches = 0
    for pos, out in outputs:
        if pos not in expected:
            expected[pos] = ref.forward(ids[:pos])
        truth = expected[pos]
        delta = out - truth
        errors.append(
            (
                float(np.max(abs(delta))),
                float(np.linalg.norm(delta) / max(np.linalg.norm(truth), 1e-9)),
            )
        )
        matches += int(out.argmax() == truth.argmax())
    limit = {"fp32": 0.001, "fp16": 0.02, "int4": 0.35}[layout.precision]
    maximum, relative = np.max(errors, axis=0)
    print(
        json.dumps(
            dict(
                layout=vars(layout),
                checks=len(errors),
                max_abs=maximum,
                max_relative_l2=relative,
                top1_matches=matches,
                limit=limit,
            )
        ),
        flush=True,
    )
    if not np.isfinite(errors).all() or relative > limit:
        raise AssertionError("logit error exceeds budget")
