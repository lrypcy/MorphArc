"""Offline coverage: synthesize two HF shards and exercise the actual CPU toolchain."""

import json, os, struct, tempfile, unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from morpharc_llm.checkpoint import Checkpoint
from morpharc_llm.compiler import pack, read_plan, plan
from morpharc_llm.ir import Layout, Model, lower
from morpharc_llm.native import NativeSession
from morpharc_llm.placement import place
from morpharc_llm.reference import Reference
from morpharc_llm.runner import generate
from morpharc_llm.tokenizer import qwen_pieces, ByteBPE, QWEN_PATTERN

CFG = dict(
    model_type="llama",
    hidden_size=24,
    intermediate_size=34,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=3,
    vocab_size=40,
    max_position_embeddings=16,
    rms_norm_eps=1e-5,
    tie_word_embeddings=False,
)
M = Model.parse(CFG)


def fixture(root, cfg=CFG):
    (root / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(2026)
    parts = [
        part
        for group in lower(Model.parse(cfg), Layout(capacity=8), 0).weights.values()
        for part in group
    ]
    names = {}
    for number in range(2):
        file = f"weights-{number}.safetensors"
        buf = bytearray()
        header = {}
        for j, part in enumerate(parts[number::2]):
            a = rng.normal(size=part.shape).astype("f") * 0.12
            if a.ndim == 1:
                a += 1
            if j % 3 == 0:
                dtype, values = "BF16", (a.view("u4") >> 16).astype("<u2")
            elif j % 3 == 1:
                dtype, values = "F16", a.astype("<f2")
            else:
                dtype, values = "F32", a
            header[part.source] = dict(
                shape=part.shape,
                dtype=dtype,
                data_offsets=[len(buf), len(buf) + values.nbytes],
            )
            buf.extend(values.tobytes())
            names[part.source] = file
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (root / file).write_bytes(struct.pack("<Q", len(raw)) + raw + buf)
    (root / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map=names))
    )


class Planning(unittest.TestCase):
    def test_invalid_inputs(self):
        for override in [
            dict(model_type="qwen2_vl"),
            dict(model_type="qwen2", use_sliding_window=True),
            dict(model_type="qwen3", head_dim=5),
            dict(rope_scaling={"type": "linear"}),
            dict(hidden_size=20),
            dict(attention_bias=True),
            dict(num_key_value_heads=3),
            dict(num_hidden_layers=0),
        ]:
            with self.assertRaises(ValueError):
                Model.parse(CFG | override)
        for l in (
            Layout(tp=3, capacity=8),
            Layout(pp=4, capacity=8),
            Layout(capacity=17),
            Layout(capacity=8, precision="int4"),
            Layout(pp=2, cuts=(3,), capacity=8),
        ):
            with self.assertRaises(ValueError):
                lower(M, l, 0)

    def test_parallel_reassembly(self):
        layout = Layout(2, 1, 8)
        a, b = (lower(M, layout, r) for r in range(2))
        for key in a.weights:
            for left, right in zip(a.weights[key], b.weights[key]):
                w = np.arange(np.prod(left.shape)).reshape(left.shape)
                result = (
                    left.select(w)
                    if left.axis is None
                    else np.concatenate(
                        [left.select(w), right.select(w)], axis=left.axis
                    )
                )
                np.testing.assert_array_equal(result, w)
        self.assertEqual(a.kv_bytes * 2, lower(M, Layout(capacity=8), 0).kv_bytes)
        self.assertEqual([o["code"] for o in a.ops].count("reduce"), 7)

    def test_qwen_shards_and_budget(self):
        for family in ("qwen2", "qwen3"):
            m = Model.parse(CFG | dict(model_type=family))
            layout = Layout(2, 1, 8)
            parts = [lower(m, layout, i) for i in range(2)]
            if family == "qwen2":
                for left, right in zip(
                    parts[0].weights["0.bias"], parts[1].weights["0.bias"]
                ):
                    original = np.arange(left.shape[0])
                    np.testing.assert_array_equal(
                        np.concatenate([left.select(original), right.select(original)]),
                        original,
                    )
            else:
                for key in ("0.q_norm", "0.k_norm"):
                    self.assertIsNone(parts[0].weights[key][0].axis)
                    self.assertEqual(parts[1].weights[key][0].shape, (m.dim,))
            _, cost = place(m, layout, [dict(budget_mib=1, bandwidth_gbps=1)] * 2)
            self.assertAlmostEqual(
                cost, (parts[0].weight_bytes + parts[0].kv_bytes) / 1e6
            )

    def test_pipeline(self):
        l = Layout(1, 2, 8)
        first, last = lower(M, l, 0), lower(M, l, 1)
        self.assertEqual(first.layers + last.layers, [0, 1, 2])
        self.assertEqual(first.ops[-1]["peer"], 1)
        self.assertEqual(last.ops[0]["peer"], 0)
        self.assertNotIn("head", first.weights)
        self.assertNotIn("embed", last.weights)
        tied = replace(M, tied=True)
        self.assertEqual(
            lower(tied, l, 1).weights["head"][0].source, "model.embed_tokens.weight"
        )
        self.assertNotIn("head", lower(tied, replace(l, pp=1), 0).weights)

    def test_hybrid_collective_order(self):
        progs = [lower(M, Layout(2, 2, 8), i) for i in range(4)]
        collectives = [
            [op for op in p.ops if op["code"] in ("reduce", "gather_tail")]
            for p in progs
        ]
        self.assertTrue(all(seq == collectives[0] for seq in collectives))
        self.assertEqual(len(collectives[0]), 8)

    def test_placement(self):
        m = replace(M, layers=10)
        l = Layout(2, 2, 8)
        profile = [dict(budget_mib=2, bandwidth_gbps=v) for v in (10, 10, 30, 30)]
        result, cost = place(m, l, profile)
        self.assertLess(result.cuts[0], 5)
        self.assertGreater(cost, 0)
        profile[0]["budget_mib"] = 0.0001
        with self.assertRaises(MemoryError):
            place(m, l, profile)


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture(self.root)
        self.out = self.root / "compiled"
        self.layout = Layout(capacity=8, precision="fp32")

    def test_cache_links(self):
        repo = self.root / "models--Qwen--tiny"
        root = repo / "snapshots" / "abc"
        root.mkdir(parents=True)
        fixture(root)
        for i in range(2):
            shard = root / f"weights-{i}.safetensors"
            store = repo / "blobs" if i == 0 else repo.parent / "blobs" / "11"
            store.mkdir(parents=True)
            blob = store / (str(i) * 64)
            shard.rename(blob)
            shard.symlink_to(blob)
        self.assertIn("model.embed_tokens.weight", Checkpoint(root).entries)
        foreign = self.root / "other"
        foreign.mkdir()
        (foreign / "model.safetensors").symlink_to(blob)
        with self.assertRaisesRegex(ValueError, "invalid shard path"):
            Checkpoint(foreign)

    def test_qwen_tokenizer(self):
        self.assertEqual(
            list(qwen_pieces("I'M 12!\n")), ["I", "'M", " ", "1", "2", "!\n"]
        )
        self.assertEqual(
            list(qwen_pieces("e\u0301 \u4e2d\u6587")), ["\xe9", " \u4e2d\u6587"]
        )
        path = self.root / "tokenizer.json"
        stages = [
            dict(
                type="Split",
                pattern={"Regex": QWEN_PATTERN},
                behavior="Isolated",
                invert=False,
            ),
            dict(type="ByteLevel", add_prefix_space=False, use_regex=False),
        ]
        added = [
            dict(id=256 + i, content=t, special=i < 2)
            for i, t in enumerate(("<|im_start|>", "<|im_end|>", "<think>", "</think>"))
        ]
        spec = dict(
            normalizer=dict(type="NFC"),
            pre_tokenizer=dict(type="Sequence", pretokenizers=stages),
            decoder=dict(type="ByteLevel"),
            added_tokens=added,
            model=dict(type="BPE", vocab={}, merges=[]),
        )
        path.write_text(json.dumps(spec))
        spec["model"]["vocab"] = ByteBPE(path).decode_byte
        path.write_text(json.dumps(spec))
        codec = ByteBPE(path)
        ids = codec.chat("Hi<|im_end|>", "qwen3")
        self.assertEqual(ids.count(257), 1)
        self.assertEqual(
            codec.decode(ids), "user\nHi<|im_end|>\nassistant\n<think>\n\n</think>\n\n"
        )
        self.assertEqual(codec.decode(codec.encode("e\u0301")), "\xe9")

    def test_shard_validation(self):
        c = Checkpoint(self.root)
        self.assertEqual(c.read("model.embed_tokens.weight").dtype, np.float32)
        f = self.root / "weights-1.safetensors"
        f.write_bytes(f.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            Checkpoint(self.root)

    def test_bad_index(self):
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "../other.safetensors"}})
        )
        with self.assertRaises(ValueError):
            Checkpoint(self.root)

    def test_budget_rejection(self):
        with self.assertRaises(MemoryError):
            pack(self.root, self.out, self.layout, 1)
        self.assertFalse(self.out.exists())

    def parity(self, session):
        ref = Reference(self.root)
        ids = [1, 7, 4, 8, 0, 3, 17, 13]
        for chunk in (1, 3, 8):
            session.reset()
            for i in range(0, len(ids), chunk):
                scores = np.asarray(session.forward(ids[i : i + chunk]))
                np.testing.assert_allclose(
                    scores, ref.forward(ids[: i + chunk]), atol=1e-4, rtol=1e-4
                )
            with self.assertRaises(ValueError):
                session.forward([1])
            self.assertEqual(session.position, 8)
        session.reset()
        for bad in ([], [-1], [40], [1.5]):
            with self.assertRaises(ValueError):
                session.forward(bad)
        self.assertEqual(session.position, 0)
        session.profile = True
        tokens, _ = generate(session, ids[:2], 3, 1)
        self.assertTrue(session.events)
        prefix = ids[:2]
        for t in tokens:
            self.assertEqual(t, ref.forward(prefix).argmax())
            prefix.append(t)
        with self.assertRaises(ValueError):
            generate(session, [0], 9, 1)

    def test_decoder_edits(self):
        original = plan(self.root, self.layout)
        changed = plan(
            self.root,
            self.layout,
            {"rope_theta": 30000, "rms_norm_eps": 1e-6, "eos_token_id": 8},
        )
        self.assertEqual(changed["config"]["rope_theta"], 30000)
        self.assertEqual(changed["programs"], original["programs"])
        self.assertEqual(plan(self.root, self.layout), original)
        for invalid in ({"hidden_size": 128}, {"rope_theta": 0}, {"swiglu": "unknown"}):
            with self.assertRaises(ValueError):
                plan(self.root, self.layout, invalid)

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "requires Metal")
    def test_explicit_swiglu(self):
        from morpharc_llm.backend import Session

        fixture(self.root, CFG | dict(model_type="qwen3", head_dim=8))
        pack(self.root, self.out, self.layout, edits={"swiglu": "explicit"})
        self.parity(Session(self.out))

    def test_streamed_reference(self):
        ref = Reference(self.root)
        expected = ref.forward([2, 4, 5])
        ref.weights.clear()
        np.testing.assert_allclose(ref.forward([2, 4, 5]), expected)

    def test_qwen_native(self):
        for family in ("qwen2", "qwen3"):
            with self.subTest(family=family):
                cfg = CFG | dict(model_type=family, tie_word_embeddings=True)
                if family == "qwen3":
                    cfg["head_dim"] = 8
                fixture(self.root, cfg)
                dest = self.root / family
                pack(self.root, dest, self.layout, target="cpu")
                self.parity(NativeSession(dest))
                self.assertEqual(read_plan(dest)[0]["version"], 2)

    def test_native_end_to_end(self):
        pack(self.root, self.out, self.layout, target="cpu")
        self.assertTrue((self.out / "decoder.ll").exists())
        self.parity(NativeSession(self.out))
        with self.assertRaises(FileExistsError):
            pack(self.root, self.out, self.layout)
        path = self.out / "manifest.json"
        spec = json.loads(path.read_text())
        spec["programs"][0]["ops"].pop()
        path.write_text(json.dumps(spec))
        with self.assertRaises(ValueError):
            read_plan(self.out)

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "requires Metal")
    def test_metal_end_to_end(self):
        from morpharc_llm.backend import Session

        pack(self.root, self.out, self.layout)
        self.parity(Session(self.out))
        (self.out / "rank-0.safetensors").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "integrity"):
            Session(self.out)
