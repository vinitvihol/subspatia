"""Pure-NumPy Hierarchical Navigable Small World (HNSW) search engine."""

from __future__ import annotations

from collections import deque
import heapq
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


def _normalize_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return a contiguous float32 matrix with unit-norm rows."""
    mat = np.asarray(vectors, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D array of shape (N, D), got {mat.shape}")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Return a contiguous float32 unit-norm vector."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return np.ascontiguousarray(v / norm, dtype=np.float32)


class SubspatiaHNSW:
    """Custom pure-NumPy HNSW index using cosine distance on L2-normalized vectors.

    Zero external vector databases, zero PyTorch. Serializes to pickle-free `.npz`
    using contiguous CSR adjacency arrays for fast loading under strict RAM caps.
    """

    def __init__(
        self,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 42,
    ) -> None:
        if M < 2:
            raise ValueError("M must be >= 2")
        self.M = int(M)
        self.M_max = int(M)
        self.M_max0 = int(2 * M)
        self.m_L = 1.0 / math.log(self.M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = int(seed)

        self.vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.entry_point: int = -1
        self.max_level: int = -1
        self._indptr: List[np.ndarray] = []
        self._indices: List[np.ndarray] = []
        self._visited_marks: np.ndarray = np.empty(0, dtype=np.uint32)
        self._visit_token: int = 0

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def _next_visit_token(self) -> int:
        self._visit_token += 1
        if self._visit_token >= 0xFFFFFFFF:
            self._visited_marks.fill(0)
            self._visit_token = 1
        return self._visit_token

    def _neighbors_csr(self, layer: int, node: int) -> np.ndarray:
        indptr = self._indptr[layer]
        start = indptr[node]
        end = indptr[node + 1]
        return self._indices[layer][start:end]

    def _select_neighbors_heuristic(
        self,
        vectors: np.ndarray,
        candidates: List[Tuple[float, int]],
        max_conn: int,
        keep_pruned: bool = True,
    ) -> List[int]:
        """HNSW Algorithm 4 diversity-aware neighbor selection."""
        if len(candidates) <= max_conn:
            return [idx for _, idx in sorted(candidates, key=lambda x: x[0])]

        ordered = sorted(candidates, key=lambda x: x[0])
        m = len(ordered)
        ordered_idx = [idx for _, idx in ordered]
        cand_vecs = vectors[ordered_idx]
        sim_mat = cand_vecs @ cand_vecs.T

        selected: List[int] = []
        discarded: List[int] = []
        max_sim = np.full(m, -2.0, dtype=np.float32)

        for pos, (dist_q, idx) in enumerate(ordered):
            # Closer to query than to any already-selected neighbor:
            # min_dist_to_sel = 1.0 - max_sim[pos] >= dist_q
            if not selected or float(1.0 - max_sim[pos]) >= dist_q:
                selected.append(idx)
                if len(selected) >= max_conn:
                    break
                if pos + 1 < m:
                    np.maximum(max_sim[pos + 1 :], sim_mat[pos, pos + 1 :], out=max_sim[pos + 1 :])
            else:
                discarded.append(idx)

        if keep_pruned and len(selected) < max_conn:
            needed = max_conn - len(selected)
            selected.extend(discarded[:needed])

        return selected

    def _search_layer_build(
        self,
        vectors: np.ndarray,
        adj_layer: List[List[int]],
        query: np.ndarray,
        entry_id: int,
        ef: int,
        visited_marks: np.ndarray,
        token: int,
    ) -> List[Tuple[float, int]]:
        """Layer beam search during index construction."""
        visited_marks[entry_id] = token
        entry_dist = float(1.0 - np.dot(vectors[entry_id], query))
        candidates: List[Tuple[float, int]] = [(entry_dist, entry_id)]
        results: List[Tuple[float, int]] = [(-entry_dist, entry_id)]

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            f_dist = -results[0][0]
            if c_dist > f_dist and len(results) >= ef:
                break

            nbrs = adj_layer[c_idx]
            if not nbrs:
                continue

            unvisited: List[int] = []
            for nb in nbrs:
                if visited_marks[nb] != token:
                    visited_marks[nb] = token
                    unvisited.append(nb)

            if not unvisited:
                continue

            dists = 1.0 - (vectors[unvisited] @ query)
            f_dist = -results[0][0]
            for nb, d_val in zip(unvisited, dists.tolist()):
                if d_val < f_dist or len(results) < ef:
                    heapq.heappush(candidates, (d_val, nb))
                    heapq.heappush(results, (-d_val, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
                    f_dist = -results[0][0]

        return [(-neg_d, idx) for neg_d, idx in results]

    def build(self, vectors: np.ndarray) -> "SubspatiaHNSW":
        """Build the multi-layer HNSW graph from vectors of shape (N, D)."""
        mat = _normalize_matrix(vectors)
        n = int(mat.shape[0])
        self.vectors = mat

        if n == 0:
            self.entry_point = -1
            self.max_level = -1
            self._indptr = []
            self._indices = []
            self._visited_marks = np.empty(0, dtype=np.uint32)
            self._visit_token = 0
            return self

        import random

        rng = random.Random(self.seed)
        levels = [int(-math.log(max(rng.random(), 1e-12)) * self.m_L) for _ in range(n)]
        max_level = max(levels)

        adj: List[List[List[int]]] = [[[] for _ in range(n)] for _ in range(max_level + 1)]
        visited_marks = np.zeros(n, dtype=np.uint32)
        token = 0

        entry_point = 0
        curr_max_level = levels[0]

        for node in range(1, n):
            node_level = levels[node]
            q = mat[node]
            curr_obj = entry_point
            curr_dist = float(1.0 - np.dot(mat[curr_obj], q))

            # Greedy descent on layers strictly above node_level
            for layer in range(curr_max_level, node_level, -1):
                changed = True
                while changed:
                    changed = False
                    nbrs = adj[layer][curr_obj]
                    if not nbrs:
                        break
                    dists = 1.0 - (mat[nbrs] @ q)
                    best_pos = int(np.argmin(dists))
                    best_dist = float(dists[best_pos])
                    if best_dist < curr_dist:
                        curr_dist = best_dist
                        curr_obj = nbrs[best_pos]
                        changed = True

            # Beam search and bidirectional linking from min(node_level, curr_max_level) -> 0
            top_layer = min(node_level, curr_max_level)
            for layer in range(top_layer, -1, -1):
                token += 1
                if token >= 0xFFFFFFFF:
                    visited_marks.fill(0)
                    token = 1

                found = self._search_layer_build(
                    mat,
                    adj[layer],
                    q,
                    curr_obj,
                    self.ef_construction,
                    visited_marks,
                    token,
                )
                max_conn = self.M_max0 if layer == 0 else self.M_max
                selected = self._select_neighbors_heuristic(
                    mat, found, max_conn=max_conn, keep_pruned=True
                )

                adj[layer][node] = selected
                for nb in selected:
                    nb_list = adj[layer][nb]
                    if node not in nb_list:
                        nb_list.append(node)
                    if len(nb_list) > max_conn:
                        nb_vec = mat[nb]
                        nb_dists = 1.0 - (mat[nb_list] @ nb_vec)
                        nb_cands = list(zip(nb_dists.tolist(), nb_list))
                        adj[layer][nb] = self._select_neighbors_heuristic(
                            mat, nb_cands, max_conn=max_conn, keep_pruned=True
                        )

                if found:
                    curr_obj = min(found, key=lambda x: x[0])[1]

            if node_level > curr_max_level:
                entry_point = node
                curr_max_level = node_level

        # Pack adjacency lists into compact contiguous int32 CSR arrays
        indptr_list: List[np.ndarray] = []
        indices_list: List[np.ndarray] = []
        for layer in range(curr_max_level + 1):
            layer_adj = adj[layer]
            indptr = np.empty(n + 1, dtype=np.int32)
            indptr[0] = 0
            flat: List[int] = []
            for i in range(n):
                flat.extend(layer_adj[i])
                indptr[i + 1] = len(flat)
            indptr_list.append(indptr)
            indices_list.append(np.asarray(flat, dtype=np.int32))

        self.entry_point = int(entry_point)
        self.max_level = int(curr_max_level)
        self._indptr = indptr_list
        self._indices = indices_list
        self._visited_marks = np.zeros(n, dtype=np.uint32)
        self._visit_token = 0
        return self

    def save(self, path: str) -> None:
        """Serialize index to a pickle-free `.npz` archive."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        n, d = self.vectors.shape if self.vectors.size else (0, 0)
        meta = np.asarray(
            [
                n,
                d,
                self.M,
                self.ef_construction,
                self.ef_search,
                self.entry_point,
                self.max_level,
            ],
            dtype=np.int64,
        )
        payload: Dict[str, np.ndarray] = {
            "vectors": self.vectors,
            "meta": meta,
        }
        for layer in range(self.max_level + 1):
            payload[f"indptr_{layer}"] = self._indptr[layer]
            payload[f"indices_{layer}"] = self._indices[layer]

        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> "SubspatiaHNSW":
        """Load a serialized `.npz` HNSW index without pickle."""
        with np.load(path, allow_pickle=False) as data:
            meta = data["meta"]
            n = int(meta[0])
            m = int(meta[2])
            ef_construction = int(meta[3])
            ef_search = int(meta[4])
            entry_point = int(meta[5])
            max_level = int(meta[6])

            idx = cls(M=m, ef_construction=ef_construction, ef_search=ef_search)
            idx.vectors = np.ascontiguousarray(data["vectors"], dtype=np.float32)
            idx.entry_point = entry_point
            idx.max_level = max_level
            idx._indptr = [
                np.ascontiguousarray(data[f"indptr_{layer}"], dtype=np.int32)
                for layer in range(max_level + 1)
            ]
            idx._indices = [
                np.ascontiguousarray(data[f"indices_{layer}"], dtype=np.int32)
                for layer in range(max_level + 1)
            ]
            idx._visited_marks = np.zeros(n, dtype=np.uint32)
            idx._visit_token = 0
            return idx

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 10,
        ef: Optional[int] = None,
        max_hops_trace: int = 64,
    ) -> Dict[str, object]:
        """Run approximate nearest neighbor search with ordered hop tracing."""
        n = len(self)
        if n == 0 or k <= 0:
            return {
                "results": [],
                "visited_hops": [],
                "hop_trace": [],
                "hops_count": 0,
                "latency_ms": 0.0,
            }

        k_eff = min(int(k), n)
        ef_eff = max(int(ef) if ef is not None else self.ef_search, k_eff)
        q = _normalize_vector(query_vec)

        vectors = self.vectors
        t0 = time.perf_counter()

        raw_hops: List[int] = []
        raw_trace: List[Dict[str, object]] = []
        seen_hops = set()

        def record_hop(node_id: int, layer: int, dist: float) -> None:
            if node_id not in seen_hops:
                seen_hops.add(node_id)
                raw_hops.append(int(node_id))
                raw_trace.append(
                    {
                        "node_idx": int(node_id),
                        "layer": int(layer),
                        "dist": round(float(dist), 4),
                    }
                )

        curr_obj = self.entry_point
        curr_dist = float(1.0 - np.dot(vectors[curr_obj], q))
        record_hop(curr_obj, self.max_level, curr_dist)

        # Phase 1: Greedy descent across upper layers (max_level -> 1)
        for layer in range(self.max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                nbrs = self._neighbors_csr(layer, curr_obj)
                if nbrs.size == 0:
                    break
                dists = 1.0 - (vectors[nbrs] @ q)
                best_pos = int(np.argmin(dists))
                best_dist = float(dists[best_pos])
                if best_dist < curr_dist:
                    curr_dist = best_dist
                    curr_obj = int(nbrs[best_pos])
                    record_hop(curr_obj, layer, curr_dist)
                    changed = True

        # Phase 2: Beam search on layer 0
        token = self._next_visit_token()
        visited_marks = self._visited_marks
        visited_marks[curr_obj] = token
        record_hop(curr_obj, 0, curr_dist)

        candidates: List[Tuple[float, int]] = [(curr_dist, curr_obj)]
        results: List[Tuple[float, int]] = [(-curr_dist, curr_obj)]

        indptr0 = self._indptr[0]
        indices0 = self._indices[0]

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            f_dist = -results[0][0]
            if c_dist > f_dist and len(results) >= ef_eff:
                break

            record_hop(c_idx, 0, c_dist)
            start = indptr0[c_idx]
            end = indptr0[c_idx + 1]
            if start == end:
                continue

            nbrs = indices0[start:end]
            unvisited_mask = visited_marks[nbrs] != token
            if not np.any(unvisited_mask):
                continue

            unvisited = nbrs[unvisited_mask]
            visited_marks[unvisited] = token

            dists = 1.0 - (vectors[unvisited] @ q)
            f_dist = -results[0][0]
            for nb, d_val in zip(unvisited.tolist(), dists.tolist()):
                if d_val < f_dist or len(results) < ef_eff:
                    heapq.heappush(candidates, (d_val, nb))
                    heapq.heappush(results, (-d_val, nb))
                    if len(results) > ef_eff:
                        heapq.heappop(results)
                    f_dist = -results[0][0]

        ordered = sorted(((-neg_d, idx) for neg_d, idx in results), key=lambda x: x[0])
        top_k = ordered[:k_eff]

        t1 = time.perf_counter()

        hops_count = len(raw_hops)
        if max_hops_trace > 0 and len(raw_hops) > max_hops_trace:
            visited_hops = raw_hops[:max_hops_trace]
            hop_trace = raw_trace[:max_hops_trace]
        else:
            visited_hops = list(raw_hops)
            hop_trace = list(raw_trace)

        if top_k:
            best_dist = float(top_k[0][0])
            best_idx = int(top_k[0][1])
            best_entry = {"node_idx": best_idx, "layer": 0, "dist": round(best_dist, 4)}
            if best_idx not in visited_hops:
                if max_hops_trace > 0 and len(visited_hops) >= max_hops_trace:
                    visited_hops[-1] = best_idx
                    hop_trace[-1] = best_entry
                else:
                    visited_hops.append(best_idx)
                    hop_trace.append(best_entry)

        return {
            "results": [
                {"index": int(idx), "score": float(1.0 - dist)} for dist, idx in top_k
            ],
            "visited_hops": visited_hops,
            "hop_trace": hop_trace,
            "hops_count": int(hops_count),
            "latency_ms": float((t1 - t0) * 1000.0),
        }

    def brute_force_search(self, query_vec: np.ndarray, k: int = 10) -> Dict[str, object]:
        """Exact cosine similarity search using NumPy matrix-vector product."""
        n = len(self)
        if n == 0 or k <= 0:
            return {"results": [], "latency_ms": 0.0}

        k_eff = min(int(k), n)
        q = _normalize_vector(query_vec)

        t0 = time.perf_counter()
        scores = self.vectors @ q
        if k_eff == n:
            top_indices = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k_eff - 1)[:k_eff]
            top_indices = part[np.argsort(-scores[part])]
        t1 = time.perf_counter()

        return {
            "results": [
                {"index": int(i), "score": float(scores[i])} for i in top_indices
            ],
            "latency_ms": float((t1 - t0) * 1000.0),
        }

    def benchmark(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
        ef: Optional[int] = None,
    ) -> Dict[str, float]:
        """Benchmark HNSW against exact brute-force search over a batch of queries."""
        queries = np.asarray(query_vecs, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        num_queries = int(queries.shape[0])
        if num_queries == 0 or len(self) == 0:
            return {
                "k": int(k),
                "num_queries": 0,
                "mean_hnsw_ms": 0.0,
                "mean_brute_force_ms": 0.0,
                "speedup": 0.0,
                "mean_hops": 0.0,
                "recall_at_k": 0.0,
            }

        k_eff = min(int(k), len(self))
        hnsw_times: List[float] = []
        bf_times: List[float] = []
        hops_counts: List[int] = []
        recalls: List[float] = []

        for q in queries:
            hnsw_res = self.search(q, k=k_eff, ef=ef)
            bf_res = self.brute_force_search(q, k=k_eff)

            hnsw_times.append(float(hnsw_res["latency_ms"]))
            bf_times.append(float(bf_res["latency_ms"]))
            hops_counts.append(int(hnsw_res["hops_count"]))

            hnsw_ids = {item["index"] for item in hnsw_res["results"]}
            bf_ids = {item["index"] for item in bf_res["results"]}
            recalls.append(len(hnsw_ids & bf_ids) / float(len(bf_ids)))

        mean_hnsw_ms = float(np.mean(hnsw_times))
        mean_bf_ms = float(np.mean(bf_times))
        speedup = mean_bf_ms / max(mean_hnsw_ms, 1e-9)

        return {
            "k": int(k_eff),
            "num_queries": num_queries,
            "mean_hnsw_ms": mean_hnsw_ms,
            "mean_brute_force_ms": mean_bf_ms,
            "speedup": speedup,
            "mean_hops": float(np.mean(hops_counts)),
            "recall_at_k": float(np.mean(recalls)),
        }

    def get_layer0_neighbors(self, index: int) -> List[int]:
        """Return direct Layer-0 HNSW graph neighbors for node `index`."""
        n = len(self)
        if n == 0 or not self._indptr:
            return []
        if index < 0 or index >= n:
            raise IndexError(f"Node index {index} out of range [0, {n - 1}]")
        nbrs = self._neighbors_csr(0, int(index))
        return [int(x) for x in nbrs.tolist()]

    def shortest_path(
        self,
        start_index: int,
        end_index: int,
        max_hops: int = 8,
    ) -> Dict[str, object]:
        """Cosine-guided shortest path across Layer-0 of the HNSW graph (BFS fallback)."""
        n = len(self)
        if n == 0 or not self._indptr:
            return {"path": [], "step_similarities": [], "hops_count": 0, "latency_ms": 0.0}
        if start_index < 0 or start_index >= n or end_index < 0 or end_index >= n:
            raise IndexError(f"Indices must be in [0, {n - 1}]")

        t0 = time.perf_counter()
        if start_index == end_index:
            return {
                "path": [int(start_index)],
                "step_similarities": [],
                "hops_count": 0,
                "latency_ms": float((time.perf_counter() - t0) * 1000.0),
            }

        indptr0 = self._indptr[0]
        indices0 = self._indices[0]
        vectors = self.vectors

        # Phase 1: Cosine-guided Dijkstra preferring high-similarity stepping stones
        dist_cost = {int(start_index): 0.0}
        parent: Dict[int, int] = {}
        hops_map: Dict[int, int] = {int(start_index): 0}
        pq: List[Tuple[float, int, int]] = [(0.0, 0, int(start_index))]
        found = False

        while pq:
            cost, hops, u = heapq.heappop(pq)
            if u == end_index:
                found = True
                break
            if cost > dist_cost.get(u, float("inf")) + 1e-12:
                continue
            if hops >= max_hops:
                continue

            start_p = int(indptr0[u])
            end_p = int(indptr0[u + 1])
            if start_p == end_p:
                continue
            nbrs = indices0[start_p:end_p]
            sims = vectors[nbrs] @ vectors[u]
            for nb, sim_val in zip(nbrs.tolist(), sims.tolist()):
                nb_i = int(nb)
                edge_cost = 1.0 - max(0.0, float(sim_val)) + 0.15
                new_cost = cost + edge_cost
                new_hops = hops + 1
                if new_cost < dist_cost.get(nb_i, float("inf")) and new_hops <= max_hops:
                    dist_cost[nb_i] = new_cost
                    parent[nb_i] = u
                    hops_map[nb_i] = new_hops
                    heapq.heappush(pq, (new_cost, new_hops, nb_i))

        # Phase 2: Unweighted BFS fallback if cosine-weighted path couldn't stay inside max_hops
        if not found:
            parent = {}
            visited = {int(start_index)}
            queue = deque([(int(start_index), 0)])
            while queue:
                u, hops = queue.popleft()
                if u == end_index:
                    found = True
                    break
                if hops >= max_hops:
                    continue
                for nb in self._neighbors_csr(0, u).tolist():
                    nb_i = int(nb)
                    if nb_i not in visited:
                        visited.add(nb_i)
                        parent[nb_i] = u
                        queue.append((nb_i, hops + 1))

        path: List[int] = []
        if found:
            curr = int(end_index)
            while curr != int(start_index):
                path.append(curr)
                curr = parent[curr]
            path.append(int(start_index))
            path.reverse()

        step_sims: List[float] = []
        for i in range(len(path) - 1):
            sim_val = float(np.dot(vectors[path[i]], vectors[path[i + 1]]))
            step_sims.append(round(sim_val, 4))

        t1 = time.perf_counter()
        return {
            "path": path,
            "step_similarities": step_sims,
            "hops_count": max(0, len(path) - 1),
            "latency_ms": float((t1 - t0) * 1000.0),
        }
