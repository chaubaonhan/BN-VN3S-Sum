"""Exact and near-duplicate detection (MinHash + LSH), numpy only.

Signatures use 32-bit CRC shingle hashes and universal hashing
h(x) = (a*x + b) mod p with p = 4294967311 (prime > 2**32) and a, b < 2**31,
so every product fits in uint64 without overflow.
"""
from __future__ import annotations

import hashlib
import zlib
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .text import syllables

_P = np.uint64(4294967311)


def exact_key(s: str) -> str:
    return hashlib.md5(" ".join(syllables(s)).encode("utf-8")).hexdigest()


class MinHasher:
    def __init__(self, num_perm: int = 128, shingle: int = 5, max_tokens: int = 2000, seed: int = 13):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, 2**31 - 1, size=num_perm).astype(np.uint64)
        self.b = rng.randint(0, 2**31 - 1, size=num_perm).astype(np.uint64)
        self.num_perm, self.k, self.max_tokens = num_perm, shingle, max_tokens

    def shingles(self, text: str) -> np.ndarray:
        toks = syllables(text)[: self.max_tokens]
        k = self.k
        if len(toks) < k:
            grams = [" ".join(toks)] if toks else [""]
        else:
            grams = {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}
        return np.fromiter((zlib.crc32(g.encode("utf-8")) for g in grams), dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        h = self.shingles(text)
        # (num_perm, n_shingles) -> min over shingles
        v = (self.a[:, None] * h[None, :] + self.b[:, None]) % _P
        return v.min(axis=1).astype(np.uint32)

    def signatures(self, texts: Iterable[str]) -> np.ndarray:
        return np.stack([self.signature(t) for t in texts]) if texts else np.zeros((0, self.num_perm), np.uint32)


def lsh_candidates(sigs: np.ndarray, bands: int, rows: int) -> Iterable[Tuple[int, int]]:
    """Yield candidate pairs (i<j) that collide in at least one band."""
    assert bands * rows <= sigs.shape[1]
    seen = set()
    for b in range(bands):
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        block = np.ascontiguousarray(sigs[:, b * rows : (b + 1) * rows])
        for i in range(block.shape[0]):
            buckets[block[i].tobytes()].append(i)
        for ids in buckets.values():
            if len(ids) < 2:
                continue
            if len(ids) > 2000:  # degenerate bucket (e.g. empty texts) -> chain only
                ids = ids[:2000]
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    p = (ids[x], ids[y])
                    if p not in seen:
                        seen.add(p)
                        yield p


def est_jaccard(sigs: np.ndarray, i: int, j: int) -> float:
    return float((sigs[i] == sigs[j]).mean())


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[max(rx, ry)] = min(rx, ry)


def near_dup_clusters(sigs: np.ndarray, threshold: float = 0.8, bands: int = 16, rows: int = 8) -> np.ndarray:
    """Cluster id (smallest member index) for each row; pairs verified on
    estimated Jaccard >= threshold."""
    uf = UnionFind(sigs.shape[0])
    for i, j in lsh_candidates(sigs, bands, rows):
        if est_jaccard(sigs, i, j) >= threshold:
            uf.union(i, j)
    return np.array([uf.find(i) for i in range(sigs.shape[0])], dtype=np.int64)


def pick_representatives(cluster: Sequence[int], order_key: Sequence) -> np.ndarray:
    """Boolean mask: keep the member with the smallest order_key per cluster."""
    best: Dict[int, int] = {}
    for i, c in enumerate(cluster):
        if c not in best or order_key[i] < order_key[best[c]]:
            best[c] = i
    keep = np.zeros(len(cluster), dtype=bool)
    keep[list(best.values())] = True
    return keep
