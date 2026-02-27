#!/usr/bin/env python3
# BMSSP: Breaking the Sorting Barrier for Directed SSSP
# Duan Mao Mao Shu Yin - STOC 2025 / arXiv:2504.17033
# Port of the AOJ-verified C++ by Suigin-PolarisAi/BMSSP

from __future__ import annotations
import heapq
import math
import random
import time
from typing import Dict, List, Set, Tuple

INF = float("inf")

Graph = Dict[int, List[Tuple[int, float]]]


class BlockHeap:
    # Min-heap with decrease-key support via a validity dict.
    # pull() returns up to M vertices and the key of the NEXT batch.

    def __init__(self, batch_size: int, upper_bound: float) -> None:
        self._M = batch_size
        self._B = upper_bound
        self._heap: List[Tuple[float, int]] = []
        self._key: Dict[int, float] = {}

    def insert(self, v: int, key: float) -> None:
        if v in self._key and self._key[v] <= key:
            return
        self._key[v] = key
        heapq.heappush(self._heap, (key, v))

    def pull(self) -> Tuple[float, List[int]]:
        out: List[int] = []
        while self._heap and len(out) < self._M:
            key, v = heapq.heappop(self._heap)
            if self._key.get(v) != key:
                continue
            del self._key[v]
            out.append(v)
        while self._heap:
            key, v = self._heap[0]
            if self._key.get(v) == key:
                return key, out
            heapq.heappop(self._heap)
        return self._B, out

    def batch_prepend(self, items: List[Tuple[int, float]]) -> None:
        for v, key in items:
            self.insert(v, key)

    def empty(self) -> bool:
        while self._heap:
            key, v = self._heap[0]
            if self._key.get(v) == key:
                return False
            heapq.heappop(self._heap)
        return True


class SSSP:

    def __init__(self, graph: Graph) -> None:
        self._G = graph
        n = max(len(graph), 4)
        logn = math.log2(n)
        self._k = max(2, int(math.ceil(logn ** (1 / 3))))
        self._t = max(self._k, int(math.floor(logn ** (2 / 3))))
        self._lmax = max(1, math.ceil(logn / self._t))
        self._dist: Dict[int, float] = {}
        self._prev: Dict[int, int] = {}
        self._tsz: Dict[int, int] = {}
        self._F: Dict[int, List[int]] = {}

    def solve(self, source: int) -> Dict[int, float]:
        self._dist = {v: INF for v in self._G}
        self._dist[source] = 0.0
        self._prev = {v: -1 for v in self._G}
        self._tsz = {v: -1 for v in self._G}
        self._F = {v: [] for v in self._G}
        self._bmssp(self._lmax, INF, [source])
        return self._dist

    def _tree_size(self, u: int) -> int:
        if self._tsz.get(u, -1) != -1:
            return self._tsz[u]
        r = 1
        for v in self._F.get(u, []):
            r += self._tree_size(v)
        self._tsz[u] = r
        return r

    # Algorithm 1: FIND_PIVOTS
    def _find_pivots(self, B: float, S: List[int]) -> Tuple[List[int], List[int]]:
        W: Set[int] = set(S)
        frontier: Set[int] = set(S)
        for v in W:
            self._prev[v] = -1

        for _ in range(self._k):
            nxt: Set[int] = set()
            for u in frontier:
                du = self._dist.get(u, INF)
                for v, w in self._G.get(u, []):
                    nd = du + w
                    if self._dist.get(v, INF) >= nd:
                        self._dist[v] = nd
                        self._prev[v] = u
                        nxt.add(v)
            W |= nxt
            if len(W) >= self._k * len(S):
                return list(S), list(W)
            frontier = nxt

        for v in W:
            self._tsz[v] = -1
            self._F[v] = []
        for v in W:
            p = self._prev.get(v, -1)
            if p != -1 and p in self._F:
                self._F[p].append(v)

        P = [u for u in S if self._tree_size(u) >= self._k and self._prev.get(u, -1) == -1]
        return P, list(W)

    # Algorithm 2: BASE_CASE
    def _base_case(self, B: float, S: List[int]) -> Tuple[float, List[int]]:
        if not S:
            return B, []
        x = S[0]
        U0: Set[int] = {x}
        heap = [(self._dist.get(x, INF), x)]
        seen: Set[int] = set()

        while heap and len(U0) < self._k + 1:
            _, u = heapq.heappop(heap)
            if u in seen:
                continue
            seen.add(u)
            U0.add(u)
            du = self._dist.get(u, INF)
            for v, w in self._G.get(u, []):
                nd = du + w
                if self._dist.get(v, INF) >= nd and nd < B:
                    self._dist[v] = nd
                    heapq.heappush(heap, (nd, v))

        if len(U0) <= self._k:
            return B, list(U0)
        Bd = max(self._dist.get(u, INF) for u in U0)
        return Bd, [u for u in U0 if self._dist.get(u, INF) < Bd]

    # Algorithm 3: BMSSP
    def _bmssp(self, l: int, B: float, S: List[int]) -> Tuple[float, List[int]]:
        if l == 0:
            return self._base_case(B, S)

        P, W = self._find_pivots(B, S)
        D = BlockHeap(2 ** ((l - 1) * self._t), B)
        Bd = INF

        for u in P:
            du = self._dist.get(u, INF)
            D.insert(u, du)
            Bd = min(Bd, du)

        U: Set[int] = set()
        limit = self._k * (2 ** (l * self._t))

        while len(U) < limit and not D.empty():
            Bi, Si = D.pull()
            if not Si:
                continue

            Bid, Ui = self._bmssp(l - 1, Bi, Si)
            U |= set(Ui)

            buf: List[Tuple[int, float]] = []
            for u in Ui:
                du = self._dist.get(u, INF)
                for v, w in self._G.get(u, []):
                    nd = du + w
                    if self._dist.get(v, INF) >= nd:
                        self._dist[v] = nd
                        if Bi <= nd < B:
                            D.insert(v, nd)
                        elif Bid <= nd < Bi:
                            buf.append((v, nd))

            for u in Si:
                du = self._dist.get(u, INF)
                if Bid <= du < Bi:
                    buf.append((u, du))

            D.batch_prepend(buf)
            Bd = Bid  # non-decreasing so assignment matches C++

        Bd = min(Bd, B)
        for u in W:
            if self._dist.get(u, INF) < Bd:
                U.add(u)

        return Bd, list(U)


def sssp_bmssp(graph: Graph, source: int) -> Dict[int, float]:
    return SSSP(graph).solve(source)


def bmssp_params(n: int) -> Tuple[int, int, int]:
    n = max(n, 4)
    logn = math.log2(n)
    k = max(2, int(math.ceil(logn ** (1 / 3))))
    t = max(k, int(math.floor(logn ** (2 / 3))))
    lmax = max(1, math.ceil(logn / t))
    return k, t, lmax


def dijkstra(graph: Graph, source: int) -> Dict[int, float]:
    dist: Dict[int, float] = {v: INF for v in graph}
    dist[source] = 0.0
    heap = [(0.0, source)]
    visited: Set[int] = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def make_graph(n: int, m: int, max_w: float = 100.0, seed: int = 0) -> Graph:
    random.seed(seed)
    g: Graph = {i: [] for i in range(n)}
    for i in range(1, n):
        p = random.randrange(i)
        g[p].append((i, random.uniform(1.0, max_w)))
    for _ in range(max(0, m - (n - 1))):
        u = random.randrange(n)
        v = random.randrange(n)
        g[u].append((v, random.uniform(1.0, max_w)))
    return g


def run_tests() -> None:
    print("=" * 56)
    print("Correctness: BMSSP vs Dijkstra")
    print("=" * 56)
    print(f"{'n':>6}  {'m':>6}  {'passed':>8}  {'avg err':>10}")
    print("-" * 40)
    all_ok = True
    for n, m, trials in [(20, 80, 100), (100, 500, 50), (500, 3000, 20)]:
        passed = 0
        errs: List[float] = []
        for seed in range(trials):
            g = make_graph(n, m, seed=seed)
            dr = dijkstra(g, 0)
            db = sssp_bmssp(g, 0)
            ok = True
            for v in g:
                a, b = dr.get(v, INF), db.get(v, INF)
                if math.isfinite(a) and math.isfinite(b):
                    e = abs(a - b)
                    errs.append(e)
                    if e > 1e-6:
                        ok = False
                elif math.isfinite(a) != math.isfinite(b):
                    ok = False
            passed += ok
            if not ok:
                all_ok = False
        avg = sum(errs) / len(errs) if errs else 0.0
        print(f"{n:>6}  {m:>6}  {passed:>4}/{trials:<3}  {avg:>10.2e}")

    print("\n" + ("ALL PASSED" if all_ok else "SOME FAILED"))

    print("\n" + "=" * 56)
    print("Benchmark: Dijkstra vs BMSSP (5-run average)")
    print("=" * 56)
    print(f"{'n':>6}  {'m':>6}  {'Dijkstra':>10}  {'BMSSP':>10}  k  t  l")
    print("-" * 52)
    for n, m in [(100, 500), (500, 3000), (1000, 7000)]:
        g = make_graph(n, m, seed=42)
        k, t, lmax = bmssp_params(n)

        t0 = time.perf_counter()
        for _ in range(5):
            dijkstra(g, 0)
        td = (time.perf_counter() - t0) / 5 * 1000

        t0 = time.perf_counter()
        for _ in range(5):
            sssp_bmssp(g, 0)
        tb = (time.perf_counter() - t0) / 5 * 1000

        print(f"{n:>6}  {m:>6}  {td:>8.1f}ms  {tb:>8.1f}ms  {k}  {t}  {lmax}")


if __name__ == "__main__":
    run_tests()
