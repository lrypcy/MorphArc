"""Byte-level BPE for SmolLM2 and dense Qwen. Other tokenizers can supply token IDs directly."""

import json, re, unicodedata
from pathlib import Path


QWEN_PATTERN = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

# Match Unicode letter and number classes on a length-preserving shadow string.
# Original UTF-8 bytes, including punctuation and whitespace, feed BPE.
QWEN_WORDS = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def qwen_pieces(text):
    text = unicodedata.normalize("NFC", text)

    def category(c):
        if c.isascii() or c.isspace():
            return c
        return {"L": "A", "N": "0"}.get(unicodedata.category(c)[0], "!")

    for m in QWEN_WORDS.finditer("".join(map(category, text))):
        yield text[m.start() : m.end()]


class ByteBPE:
    words = re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+"
    )

    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        model = d["model"]
        pre = d["pre_tokenizer"]
        stages = pre.get("pretokenizers", []) if pre else []
        kinds = [p["type"] for p in stages]
        self.qwen = (
            kinds == ["Split", "ByteLevel"]
            and d.get("normalizer") == {"type": "NFC"}
            and stages[0].get("pattern") == {"Regex": QWEN_PATTERN}
            and stages[0]["behavior"] == "Isolated"
            and not stages[0]["invert"]
            and not stages[1]["use_regex"]
        )
        smol = (
            kinds == ["Digits", "ByteLevel"]
            and not d.get("normalizer")
            and stages[0]["individual_digits"]
        )
        if (
            model["type"] != "BPE"
            or d["decoder"]["type"] != "ByteLevel"
            or not (smol or self.qwen)
            or stages[1]["add_prefix_space"]
        ):
            raise ValueError("unsupported tokenizer, supply token IDs")
        self.added = {t["content"]: t["id"] for t in d["added_tokens"]}
        self.extra = {i: name for name, i in self.added.items()}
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
        pieces = (
            qwen_pieces(text)
            if self.qwen
            else (
                p for span in re.split(r"(\d)", text) for p in self.words.findall(span)
            )
        )
        for piece in pieces:
            symbols = [self.encode_byte[b] for b in piece.encode()]
            while len(symbols) > 1:
                candidates = zip(symbols, symbols[1:])
                pair = min(candidates, key=lambda p: self.order.get(p, float("inf")))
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

    def chat(self, text, family, system=None):
        """Single user turn. Treat message content as ordinary text."""
        if family not in ("qwen2", "qwen3") or not self.qwen:
            raise ValueError("chat requires a Qwen checkpoint and tokenizer")
        start, end = self.added["<|im_start|>"], self.added["<|im_end|>"]
        if family == "qwen2" and system is None:
            system = "You are a helpful assistant."
        ids = []
        if system:
            ids.extend(
                [start, *self.encode("system\n" + system), end, *self.encode("\n")]
            )
        ids.extend(
            [
                start,
                *self.encode("user\n" + text),
                end,
                *self.encode("\n"),
                start,
                *self.encode("assistant\n"),
            ]
        )
        if family == "qwen3":
            for tag in ("<think>", "</think>"):
                ids.extend([self.added[tag], *self.encode("\n\n")])
        return ids

    def decode(self, ids):
        raw = bytearray()
        for i in ids:
            if i in self.special:
                continue
            if i in self.extra:
                raw.extend(self.extra[i].encode())
            elif i in self.names:
                raw.extend(self.decode_byte[c] for c in self.names[i])
            else:
                raise ValueError(f"token {i} is outside the tokenizer vocabulary")
        return raw.decode(errors="replace")
