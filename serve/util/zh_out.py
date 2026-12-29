"""Hard-coded Simplified -> Traditional (Taiwan, s2twp) conversion for Basalt output.

Applied to the visible `content` and `reasoning_content` text the server sends
clients. Tool-call names/arguments are NOT converted: they are machine-facing
JSON the client must be able to parse and dispatch.

Streaming safety: the conversion chain is four longest-match stages. Whether
a converted prefix stays final depends on the raw characters after it, because
a match can span the boundary and stages feed each other. feed() therefore
converts only up to a hold-back tail and verifies the cut against converting
everything seen so far, growing the hold if the check ever fails. Converted
prefixes are cached by raw length (the input only grows), so each byte is
converted O(1) times amortized instead of re-converting the whole history.
"""
from __future__ import annotations

import json
import os

_TABLES = None          # list of (buckets, maxlen) per stage, longest-match
_KEYCHARS = None        # set of chars that appear in any key (fast path)
_HOLD = 128


def _load():
    global _TABLES, _KEYCHARS
    if _TABLES is not None:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "s2twp_tables.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    _TABLES = []
    _KEYCHARS = set()
    for name in ("stp", "stc", "twp", "twv"):
        table = raw[name]
        buckets: dict[str, list[tuple[str, str]]] = {}
        maxlen = 1
        for k, v in table.items():
            buckets.setdefault(k[0], []).append((k, v))
            _KEYCHARS.update(k)
            if len(k) > maxlen:
                maxlen = len(k)
        for lst in buckets.values():
            lst.sort(key=lambda kv: -len(kv[0]))
        _TABLES.append((buckets, maxlen))


def _convert_stage(text: str, buckets: dict, maxlen: int) -> str:
    if not text:
        return text
    out = []
    i = 0
    n = len(text)
    while i < n:
        cand = buckets.get(text[i])
        if cand is not None:
            hit = None
            for k, v in cand:
                if len(k) <= n - i and text.startswith(k, i):
                    hit = (k, v)
                    break
            if hit is not None:
                out.append(hit[1])
                i += len(hit[0])
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def convert(text: str) -> str:
    """One-shot conversion of a complete string."""
    _load()
    if not text:
        return text
    if _KEYCHARS.isdisjoint(text):
        return text                       # no convertible char anywhere: identity
    for buckets, maxlen in _TABLES:
        text = _convert_stage(text, buckets, maxlen)
    return text


class ZhOutStream:
    """Streaming converter: feed() pieces, flush() the tail at stream end.

    `_cache` maps raw-prefix length -> converted text for every cut tried so
    far; `_best` is the longest verified-safe cut. A feed tries
    len(seen)-hold(RawChars) as the next cut (cached), verifies
    convert(seen[:cut]) is a prefix of convert(seen) (cached), and emits the
    difference. On failure the cut backs off by doubling misses are added to
    the hold and retried. flush() converts the whole input.
    """

    def __init__(self):
        _load()
        self._seen = ""
        self._cache: dict[int, str] = {0: ""}
        self._best = 0                    # longest verified-safe raw cut
        self._sent_text = ""              # emitted converted text
        self._hold = _HOLD

    def _conv(self, raw_len: int) -> str:
        got = self._cache.get(raw_len)
        if got is None:
            got = convert(self._seen[:raw_len])
            self._cache[raw_len] = got
        return got

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self._seen += text
        n = len(self._seen)
        if n <= self._hold:
            return ""
        whole = self._conv(n)
        cut = max(self._best, n - self._hold)
        while cut < n:
            prefix = self._conv(cut)
            if whole.startswith(prefix) and prefix.startswith(self._sent_text):
                self._best = cut
                emit = prefix[len(self._sent_text):]
                self._sent_text = prefix
                return emit
            self._hold *= 2
            if self._hold > 8192:
                return ""                 # pathological; flush() still converts
            cut = max(self._best, n - self._hold)
        return ""

    def flush(self) -> str:
        whole = self._conv(len(self._seen))
        emit = whole[len(self._sent_text):] if whole.startswith(self._sent_text) else whole
        self._sent_text = whole
        self._best = len(self._seen)
        return emit
