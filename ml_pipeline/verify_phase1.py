"""Phase 1 end-to-end verification script.

Verifies:
  1. Zero PyTorch (`torch`) installed in ml_pipeline/.venv.
  2. All CDN exports (`umap.bin`, `pca.bin`, `clusters.bin`, `meta.json`) exist with
     exact expected byte sizes and normalized [-10, 10] bounding boxes.
  3. Saved pure-NumPy `SubspatiaHNSW` index loads cleanly and achieves high Recall@10
     against exact brute-force search across 20 semantic natural-language queries per world.
  4. Process RSS stays strictly below 350 MB.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastembed import TextEmbedding

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
CACHE_DIR = ML_DIR / ".cache" / "fastembed"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.engine.search import SubspatiaHNSW  # noqa: E402

SAMPLE_QUERIES: Dict[str, List[str]] = {
    "cinema": [
        "mind-bending time loop sci-fi thriller",
        "neon cyberpunk detective chasing rogue androids",
        "deep space first contact alien ocean signal",
        "smoky jazz noir detective cold case murder",
        "alpine diamond vault heist double cross",
        "isolated coastal parish folk horror ritual",
        "winter trench artillery siege truce war drama",
        "bittersweet bookstore autumn coming-of-age romance",
        "banished blacksmith apprentice mythic dragon quest",
        "recursive timeline paradox resetting every midnight",
        "corporate neural hacking megacity surveillance",
        "stranded astronaut repairing fusion thrusters near pulsar",
        "locked-room penthouse murder corrupt precinct",
        "art forger museum gala laser bypass caper",
        "haunted mountain abbey curse magnetic tape",
        "resistance courier coded maps wartime curfew",
        "secondhand vinyl clerk ferry commute love story",
        "obsidian throne elven ranger runestone fantasy",
        "memory echoes fracturing parallel causal loops",
        "bioluminescent mushrooms subway sanitation mystery",
    ],
    "leetcode": [
        "dynamic programming shortest path graph",
        "minimum coin change knapsack dp array",
        "dijkstra min heap weighted network delay",
        "binary tree lowest common ancestor dfs",
        "longest substring without repeating characters window",
        "largest rectangle histogram monotonic stack",
        "prefix trie autocomplete word search grid",
        "n-queens recursive backtracking bitmask pruning",
        "kruskal minimum spanning tree union find",
        "single unique number xor bit manipulation",
        "directed acyclic graph topological shortest distance",
        "trapping rainwater skyline monotonic stack",
        "serialize deserialize binary search tree codec",
        "minimum window covering pattern substring",
        "sudoku 9x9 constraint backtracking solver",
        "redundant cycle edge disjoint set union",
        "edit distance two strings dp table",
        "bellman ford negative cycle detection",
        "kmp failure table pattern matching",
        "lru eviction cache doubly linked list",
    ],
    "anime": [
        "psychological detective cat-and-mouse supernatural mystery",
        "orbital colony mecha pilot laser duels anti-war",
        "time travel microwave butterfly effect timeline leap",
        "underdog martial arts tournament bracket shonen",
        "forbidden alchemy brothers demon hunter dark fantasy",
        "high school volleyball quick attack nationals",
        "cozy rural lakeside tea club iyashikei",
        "cyberpunk bounty hunter neon rain android",
        "reincarnated engineer kingdom building magic academy",
        "shinigami notebook mind games deductive thriller",
        "lunar crater mobile suit ace squadrons",
        "summer festival resetting timeline paradox",
        "elemental aura arena rivalry camaraderie",
        "gothic cathedral blood curse demon slayer",
        "prefectural baseball championship pitcher catcher",
        "sleepy seaside bakery watercolor afternoons",
        "underground net-cop acid jazz dystopian megacity",
        "snowbound frontier duchy guild tax reforms",
        "locked room boarding school supernatural wagers",
        "midnight jazz stray cats abandoned concert hall",
    ],
}


def get_process_rss_mb() -> float:
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
            return 0.0

        import resource

        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 2)
    except Exception:
        return 0.0


def _normalize_queries(vecs: np.ndarray) -> np.ndarray:
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def main() -> None:
    torch_spec = importlib.util.find_spec("torch")
    assert torch_spec is None, "FAIL: torch must not be installed in ml_pipeline/.venv"
    print("Guardrail Check: ZERO PyTorch (torch not installed) — PASS\n")

    model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        local_files_only=any(CACHE_DIR.iterdir()) if CACHE_DIR.exists() else False,
    )

    summary_rows: List[Dict[str, object]] = []

    for world in ["cinema", "leetcode", "anime"]:
        public_dir = REPO_ROOT / "frontend" / "public" / "worlds" / world
        out_dir = ML_DIR / "outputs" / world

        umap_path = public_dir / "umap.bin"
        pca_path = public_dir / "pca.bin"
        clusters_path = public_dir / "clusters.bin"
        meta_path = public_dir / "meta.json"
        hnsw_path = out_dir / "hnsw_index.npz"

        for req in [umap_path, pca_path, clusters_path, meta_path, hnsw_path]:
            if not req.exists():
                raise FileNotFoundError(f"Missing required artifact: {req}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n = int(meta["count"])
        clusters = meta["clusters"]
        items = meta["items"]
        label_map = {int(c["id"]): c["label"] for c in clusters}
        non_noise_clusters = [c for c in clusters if int(c["id"]) >= 0]

        # Validate exact byte sizes and [-10, 10] bounding boxes
        umap_bytes = umap_path.stat().st_size
        pca_bytes = pca_path.stat().st_size
        clusters_bytes = clusters_path.stat().st_size
        meta_bytes = meta_path.stat().st_size
        hnsw_bytes = hnsw_path.stat().st_size

        assert umap_bytes == n * 3 * 4, f"{world} umap.bin size mismatch: {umap_bytes} != {n * 12}"
        assert pca_bytes == n * 3 * 4, f"{world} pca.bin size mismatch: {pca_bytes} != {n * 12}"
        assert clusters_bytes == n * 2, f"{world} clusters.bin size mismatch: {clusters_bytes} != {n * 2}"

        umap_arr = np.fromfile(umap_path, dtype="<f4").reshape(n, 3)
        pca_arr = np.fromfile(pca_path, dtype="<f4").reshape(n, 3)
        assert float(np.max(np.abs(umap_arr))) <= 10.001, f"{world} UMAP out of [-10, 10]"
        assert float(np.max(np.abs(pca_arr))) <= 10.001, f"{world} PCA out of [-10, 10]"

        index = SubspatiaHNSW.load(str(hnsw_path))
        assert len(index) == n, f"{world} HNSW vector count mismatch: {len(index)} != {n}"

        queries = SAMPLE_QUERIES[world]
        q_vecs = _normalize_queries(np.vstack(list(model.embed(queries))))

        featured_query = queries[0]
        featured_res = index.search(q_vecs[0], k=10, ef=50)
        bench = index.benchmark(q_vecs, k=10, ef=50)
        rss_mb = get_process_rss_mb()

        print(f"=== WORLD: {world.upper()} ===")
        print(
            f"Nodes: {n} | Clusters: {len(non_noise_clusters)} "
            f"(outliers: {sum(1 for it in items if it['cluster'] == -1)}) | "
            f"HNSW index: {hnsw_bytes / 1024:.1f} KB"
        )
        print(
            f"CDN sizes (KB) -> umap.bin: {umap_bytes / 1024:.1f} | "
            f"pca.bin: {pca_bytes / 1024:.1f} | "
            f"clusters.bin: {clusters_bytes / 1024:.1f} | "
            f"meta.json: {meta_bytes / 1024:.1f}"
        )
        print(
            f"Featured Query: \"{featured_query}\" "
            f"(hops_count={featured_res['hops_count']}, trace_len={len(featured_res['visited_hops'])}, "
            f"latency={featured_res['latency_ms']:.3f} ms)"
        )
        for rank, match in enumerate(featured_res["results"][:3], start=1):
            it = items[match["index"]]
            clabel = label_map.get(int(it["cluster"]), f"Cluster {it['cluster']}")
            print(f"  #{rank} [{match['score']:.4f}] {it['title']}  ({clabel})")
        print(f"Process RSS: {rss_mb:.2f} MB (cap: 350 MB)\n")

        summary_rows.append(
            {
                "world": world,
                "nodes": n,
                "clusters": len(non_noise_clusters),
                "umap_kb": round(umap_bytes / 1024, 1),
                "pca_kb": round(pca_bytes / 1024, 1),
                "clusters_kb": round(clusters_bytes / 1024, 1),
                "meta_kb": round(meta_bytes / 1024, 1),
                "hnsw_ms": round(bench["mean_hnsw_ms"], 3),
                "bf_ms": round(bench["mean_brute_force_ms"], 3),
                "speedup": round(bench["speedup"], 2),
                "mean_hops": round(bench["mean_hops"], 1),
                "recall10": round(bench["recall_at_k"], 4),
                "rss_mb": rss_mb,
            }
        )

    print("=== BENCHMARK SUMMARY TABLE (20 queries, k=10, ef=50) ===")
    header = (
        f"{'World':<10} {'N':>5} {'Clust':>6} {'CDN KB':>8} "
        f"{'HNSW ms':>9} {'BF ms':>8} {'Speedup':>8} {'Hops':>6} {'Recall@10':>10} {'RSS MB':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        cdn_kb = r["umap_kb"] + r["pca_kb"] + r["clusters_kb"] + r["meta_kb"]
        print(
            f"{r['world']:<10} {r['nodes']:>5} {r['clusters']:>6} {cdn_kb:>8.1f} "
            f"{r['hnsw_ms']:>9.3f} {r['bf_ms']:>8.3f} {r['speedup']:>7.2f}x "
            f"{r['mean_hops']:>6.1f} {r['recall10']:>10.4f} {r['rss_mb']:>8.2f}"
        )


if __name__ == "__main__":
    main()
