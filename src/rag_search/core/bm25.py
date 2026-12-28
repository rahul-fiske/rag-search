"""Tokenizer + a small vectorised BM25 (Okapi).  Needs only numpy."""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

from ..spec import BM25_B, BM25_K1, TOKENIZER_VERSION  # noqa: F401  (re-exported)

# A letter, digit or underscore, or a combining mark: the vowel signs of Devanagari and the other Indian scripts are marks, which
# \w leaves out, so "मुंबई" was cut into "म" and "बई".
_MARKS = "".join(chr(c) for c in range(0x300, 0x10000) if unicodedata.category(chr(c)) in ("Mn", "Mc"))
_WORD = rf"[\w{_MARKS}]+"
_TOKEN_RE = re.compile(rf"{_WORD}(?:[.\-_/:]{_WORD})*", re.UNICODE)
_JOINERS = dict.fromkeys((0x200B, 0x200C, 0x200D, 0xFEFF))     # invisible: the same word is written with and without them
_SPLIT_RE = re.compile(r"[.\-_/:]")


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens.  Compound tokens ('svm-name', '9.16.1', 'a/b')
    are kept whole *and* split into their parts so both spellings match."""
    if not text.isascii():                 # one spelling for "é" and "e" + accent (macOS file names have the second)
        text = unicodedata.normalize("NFC", text).translate(_JOINERS)
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text.lower()):
        tok = m.group(0)
        out.append(tok)
        if _SPLIT_RE.search(tok):
            out.extend(p for p in _SPLIT_RE.split(tok) if p)
    return out


def idf_of(n: int, df: int) -> float:
    """The weight of a word that *df* of *n* passages have."""
    return math.log(1.0 + (n - df + 0.5) / (df + 0.5))


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        lengths = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        self._norm = k1 * (1.0 - b + b * lengths / (self.avgdl or 1.0))
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        self._post: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, (ids, tfs) in postings.items():
            df = len(ids)
            idf = idf_of(self.n, df)
            self._post[term] = (
                np.asarray(ids, dtype=np.int64),
                np.asarray(tfs, dtype=np.float32),
                idf,
            )

    def memory_bytes(self) -> int:
        """What the postings occupy in memory: the term strings, the two arrays per term (data and Python object),
        the tuple that holds them, and the dictionary.  An estimate of the Python overhead, exact for the array data."""
        total = sys.getsizeof(self._post) + int(self._norm.nbytes)
        for term, (ids, tfs, _idf) in self._post.items():
            total += sys.getsizeof(term) + sys.getsizeof(ids) + int(ids.nbytes) + sys.getsizeof(tfs) + int(tfs.nbytes)
            total += 64 + 24                                   # the (ids, tfs, idf) tuple and the float
        return total

    def df(self, term: str) -> int:
        """How many passages have *term*."""
        entry = self._post.get(term)
        return 0 if entry is None else len(entry[0])

    def scores(self, query_tokens: list[str], idf_over: "dict[str, float] | None" = None) -> np.ndarray:
        """The score of every passage; *idf_over* gives the weight of the words when several indexes are searched as one."""
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            entry = self._post.get(term)
            if entry is None:
                continue
            ids, tfs, idf = entry
            if idf_over is not None:
                idf = idf_over.get(term, idf)
            s[ids] += idf * (tfs * (self.k1 + 1.0)) / (tfs + self._norm[ids])
        return s
