"""Byte-level BPE for SmolLM2. Other tokenizers can supply token IDs directly."""

import json, re
from pathlib import Path


class ByteBPE:
    words = re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+"
    )

    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        model = d["model"]
        pre = d["pre_tokenizer"]
        if (
            model["type"] != "BPE"
            or d.get("normalizer")
            or d["decoder"]["type"] != "ByteLevel"
            or pre.get("type") != "Sequence"
            or [p["type"] for p in pre["pretokenizers"]] != ["Digits", "ByteLevel"]
            or not pre["pretokenizers"][0]["individual_digits"]
            or pre["pretokenizers"][1]["add_prefix_space"]
        ):
            raise ValueError("unsupported tokenizer, supply token IDs")
        self.vocab = model["vocab"]
        self.names = {v: k for k, v in self.vocab.items()}
        self.special = {t["id"] for t in d["added_tokens"] if t["special"]}
        self.order = {
            tuple(pair.split(" ") if isinstance(pair, str) else pair): i
            for i, pair in enumerate(model["merges"])
        }
        self.encode_byte = {}
        j = 256
        for i in range(256):
            if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255:
                self.encode_byte[i] = chr(i)
            else:
                self.encode_byte[i] = chr(j)
                j += 1
        self.decode_byte = {v: k for k, v in self.encode_byte.items()}

    def encode(self, text):
        ids = []
        for span in re.split(r"(\d)", text):
            for piece in self.words.findall(span):
                symbols = [self.encode_byte[b] for b in piece.encode()]
                while len(symbols) > 1:
                    candidates = zip(symbols, symbols[1:])
                    pair = min(
                        candidates, key=lambda p: self.order.get(p, float("inf"))
                    )
                    if pair not in self.order:
                        break
                    merged = []
                    i = 0
                    while i < len(symbols):
                        if tuple(symbols[i : i + 2]) == pair:
                            merged.append("".join(pair))
                            i += 2
                        else:
                            merged.append(symbols[i])
                            i += 1
                    symbols = merged
                ids.extend(self.vocab[s] for s in symbols)
        return ids

    def decode(self, ids):
        return bytes(
            self.decode_byte[c]
            for i in ids
            if i not in self.special
            for c in self.names[i]
        ).decode(errors="replace")
