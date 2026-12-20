"""Subspatia FastAPI backend — Pure-NumPy SubspatiaNet + HNSW API (Phase 5.5).

Zero PyTorch, zero fastembed, zero scikit-learn, zero umap-learn.
"""

from __future__ import annotations

import csv
import ctypes
import io
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from db import Database
from engine.neural_brain import CustomSVDTextEncoder, SubspatiaBrain, explain_match
from engine.search import SubspatiaHNSW

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("subspatia.api")

RAM_CAP_MB = 350
MAX_CUSTOM_ROWS = 2500


def _resolve_index_dir() -> Path:
    env_dir = os.getenv("INDEX_DIR")
    if env_dir:
        candidate = Path(env_dir)
        return candidate if candidate.is_absolute() else (BACKEND_DIR / candidate).resolve()

    bundled_dir = BACKEND_DIR / "indices"
    if bundled_dir.is_dir() and any(bundled_dir.glob("*/hnsw_index.npz")):
        return bundled_dir.resolve()

    docker_dir = BACKEND_DIR / "data"
    if docker_dir.is_dir() and any(docker_dir.glob("*/hnsw_index.npz")):
        return docker_dir.resolve()

    return (REPO_ROOT / "ml_pipeline" / "outputs").resolve()


def get_process_rss_mb() -> float:
    """Return the current process resident set size (RSS) in MiB."""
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
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
            return 0.0

        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/statm", "r", encoding="utf-8") as statm:
                    parts = statm.read().split()
                if len(parts) >= 2:
                    rss_pages = int(parts[1])
                    page_size = os.sysconf("SC_PAGE_SIZE")
                    return round((rss_pages * page_size) / (1024 * 1024), 2)
            except OSError:
                pass

            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)

        if sys.platform == "darwin":
            import resource

            return round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2
            )

        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    except Exception:
        return 0.0


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
    origins = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip()
    ]
    return origins or ["http://localhost:3000"]


def _parse_allowed_origin_regex() -> Optional[str]:
    raw = os.getenv("ALLOWED_ORIGIN_REGEX", "").strip()
    return raw or None


WORLD_DISPLAY_NAMES: Dict[str, str] = {
    "ai_papers": "AI & Research Papers",
    "anime": "Anime",
    "books": "Books & Philosophy",
    "cinema": "Cinema",
    "leetcode": "LeetCode & DSA",
    "games": "Video Games",
}


def _read_npz_node_count(path: Path) -> int:
    try:
        with np.load(path, allow_pickle=False) as data:
            return int(data["meta"][0])
    except Exception:
        return 0


class EngineState:
    """In-memory LRU singleton holding at most 3 worlds (HNSW + SubspatiaBrain) in RAM."""

    MAX_LOADED_WORLDS = 3

    def __init__(self) -> None:
        self.db = Database()
        self.index_dir: Path = _resolve_index_dir()
        self.indices: OrderedDict[str, SubspatiaHNSW] = OrderedDict()
        self.brains: OrderedDict[str, SubspatiaBrain | CustomSVDTextEncoder] = OrderedDict()
        self.search_meta: OrderedDict[str, Tuple[List[str], List[str]]] = OrderedDict()
        self.cluster_ids: OrderedDict[str, np.ndarray] = OrderedDict()
        self.topology_cache: OrderedDict[str, Dict[str, object]] = OrderedDict()
        self.world_node_counts: Dict[str, int] = {}
        self._lock = threading.Lock()

    def _evict_if_needed(self) -> None:
        while len(self.indices) > self.MAX_LOADED_WORLDS:
            evict_slug, _ = self.indices.popitem(last=False)
            self.brains.pop(evict_slug, None)
            self.search_meta.pop(evict_slug, None)
            self.cluster_ids.pop(evict_slug, None)
            self.topology_cache.pop(evict_slug, None)
            logger.info("Evicted LRU world '%s' to keep RSS strictly <150MB.", evict_slug)

    def register_custom_world(
        self,
        slug: str,
        index: SubspatiaHNSW,
        encoder: CustomSVDTextEncoder,
        titles_lower: Optional[List[str]] = None,
        blobs_lower: Optional[List[str]] = None,
        cluster_ids: Optional[np.ndarray] = None,
    ) -> None:
        with self._lock:
            self.indices[slug] = index
            self.brains[slug] = encoder
            if titles_lower is not None and blobs_lower is not None:
                self.search_meta[slug] = (titles_lower, blobs_lower)
                self.search_meta.move_to_end(slug)
            if cluster_ids is not None:
                self.cluster_ids[slug] = np.asarray(cluster_ids, dtype=np.int16)
                self.cluster_ids.move_to_end(slug)
            self.topology_cache.pop(slug, None)
            self.indices.move_to_end(slug)
            self.brains.move_to_end(slug)
            self.world_node_counts[slug] = len(index)
            self._evict_if_needed()

    def discover_world_paths(self) -> Dict[str, Path]:
        found: Dict[str, Path] = {}
        if not self.index_dir.is_dir():
            return found
        for npz_path in sorted(self.index_dir.glob("*/hnsw_index.npz")):
            found[npz_path.parent.name] = npz_path
        return found

    def scan_world_metadata(self) -> None:
        """Scan world metadata without eagerly loading all brains into RAM."""
        discovered = self.discover_world_paths()
        for slug, hnsw_path in discovered.items():
            self.world_node_counts[slug] = _read_npz_node_count(hnsw_path)

    def preload_worlds(self) -> None:
        """Scan all available worlds and warm only 1 default world (`cinema`)."""
        self.scan_world_metadata()
        discovered = self.discover_world_paths()
        warm_slug = "cinema" if "cinema" in discovered else next(iter(discovered), None)
        if warm_slug:
            self.get_world(warm_slug)

    def get_world(self, world: str) -> Tuple[Optional[SubspatiaHNSW], Optional[SubspatiaBrain | CustomSVDTextEncoder]]:
        with self._lock:
            if world in self.indices and world in self.brains:
                self.indices.move_to_end(world)
                self.brains.move_to_end(world)
                if world in self.search_meta:
                    self.search_meta.move_to_end(world)
                if world in self.cluster_ids:
                    self.cluster_ids.move_to_end(world)
                if world in self.topology_cache:
                    self.topology_cache.move_to_end(world)
                return self.indices[world], self.brains[world]

        hnsw_path = self.index_dir / world / "hnsw_index.npz"
        brain_path = self.index_dir / world / "subspatia_net.npz"
        titles_path = self.index_dir / world / "titles.npz"
        if hnsw_path.is_file() and brain_path.is_file():
            loaded_index = SubspatiaHNSW.load(str(hnsw_path))
            loaded_brain = SubspatiaBrain.load(str(brain_path))
            loaded_meta: Optional[Tuple[List[str], List[str]]] = None
            if titles_path.is_file():
                try:
                    with np.load(titles_path, allow_pickle=False) as tdata:
                        t_list = [str(x).lower() for x in tdata["titles"].tolist()]
                        b_list = [str(x).lower() for x in tdata["search_blobs"].tolist()]
                        loaded_meta = (t_list, b_list)
                except Exception as exc:
                    logger.warning("Failed to load titles.npz for '%s': %s", world, exc)
            with self._lock:
                self.indices[world] = loaded_index
                self.brains[world] = loaded_brain
                if loaded_meta is not None:
                    self.search_meta[world] = loaded_meta
                    self.search_meta.move_to_end(world)
                self.indices.move_to_end(world)
                self.brains.move_to_end(world)
                self.world_node_counts[world] = len(loaded_index)
                self._evict_if_needed()
                logger.info(
                    "LRU loaded world '%s' (%d nodes) | active=%s | rss=%.2f MB",
                    world,
                    len(loaded_index),
                    list(self.indices.keys()),
                    get_process_rss_mb(),
                )
            return loaded_index, loaded_brain
        return None, None

    def get_search_meta(self, world: str) -> Tuple[List[str], List[str]]:
        with self._lock:
            return self.search_meta.get(world, ([], []))

    def get_cluster_ids(self, world: str, index: SubspatiaHNSW) -> np.ndarray:
        with self._lock:
            cached = self.cluster_ids.get(world)
            if cached is not None and cached.shape[0] == len(index):
                self.cluster_ids.move_to_end(world)
                return cached

        n = len(index)
        clusters_path = REPO_ROOT / "frontend" / "public" / "worlds" / world / "clusters.bin"
        loaded: Optional[np.ndarray] = None
        if clusters_path.is_file() and clusters_path.stat().st_size == n * 2:
            try:
                loaded = np.fromfile(str(clusters_path), dtype="<i2")
            except Exception as exc:
                logger.warning("Failed reading clusters.bin for '%s': %s", world, exc)
        if loaded is None:
            k_fallback = min(10, max(3, n // 100)) if n >= 6 else max(1, n)
            loaded = _pure_numpy_cosine_kmeans(index.vectors, k=k_fallback, seed=42)

        with self._lock:
            self.cluster_ids[world] = np.asarray(loaded, dtype=np.int16)
            self.cluster_ids.move_to_end(world)
            return self.cluster_ids[world]


state = EngineState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.index_dir = _resolve_index_dir()
    state.db.connect()
    state.preload_worlds()
    logger.info(
        "Subspatia API ready (Pure-NumPy SubspatiaNet) | worlds=%s | brains=%s | db=%s | rss=%.2f MB (cap %d MB)",
        sorted(state.indices.keys()),
        sorted(state.brains.keys()),
        state.db.is_connected(),
        get_process_rss_mb(),
        RAM_CAP_MB,
    )
    yield
    state.db.close()


app = FastAPI(title="Subspatia API", version="0.5.5", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_origin_regex=_parse_allowed_origin_regex(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
        "may", "might", "must", "shall", "can", "into", "over", "under", "between",
        "through", "during", "before", "after", "above", "below", "this", "that",
        "these", "those", "it", "its", "they", "them", "their", "we", "our", "you",
        "your", "he", "him", "his", "she", "her", "who", "whom", "which", "what",
        "where", "when", "why", "how", "all", "any", "both", "each", "more", "most",
        "other", "some", "such", "no", "not", "only", "own", "same", "so", "than",
        "too", "very", "just", "about", "also", "then", "using", "based", "built",
        "build", "builds", "makes", "make", "new", "platform", "app", "tool", "system",
    }
)


def _normalize_bbox_np(coords: np.ndarray, target_range: float = 10.0) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float32)
    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    center = (mins + maxs) / 2.0
    shifted = arr - center
    half_span = max(float(np.max(np.abs(shifted))), 1e-8)
    return np.ascontiguousarray((shifted / half_span) * target_range, dtype=np.float32)


def _pure_numpy_project_3d(embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centered = embeddings - np.mean(embeddings, axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(3, vt.shape[0])
    proj = centered @ vt[:k].T
    if k < 3:
        proj = np.hstack([proj, np.zeros((embeddings.shape[0], 3 - k), dtype=np.float32)])
    pca_coords = _normalize_bbox_np(proj, target_range=10.0)

    scale = np.maximum(s_vals[:3], 1e-5)
    if scale.shape[0] < 3:
        scale = np.pad(scale, (0, 3 - scale.shape[0]), constant_values=1.0)
    whitened = proj / np.sqrt(scale)
    spread = np.sign(whitened) * np.power(np.abs(whitened) + 1e-8, 0.78)
    manifold_coords = _normalize_bbox_np(spread, target_range=10.0)
    return manifold_coords, pca_coords


def _pure_numpy_cosine_kmeans(embeddings: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n = embeddings.shape[0]
    k_eff = max(2, min(k, n))
    rng = np.random.default_rng(seed)

    centroids = np.empty((k_eff, embeddings.shape[1]), dtype=np.float32)
    centroids[0] = embeddings[int(rng.integers(0, n))]
    for c in range(1, k_eff):
        sims = embeddings @ centroids[:c].T
        dists = np.maximum(1.0 - np.max(sims, axis=1), 0.0) ** 2
        total = float(np.sum(dists))
        pick = int(rng.integers(0, n)) if total < 1e-12 else int(rng.choice(n, p=dists / total))
        centroids[c] = embeddings[pick]

    labels = np.zeros(n, dtype=np.int16)
    for _ in range(15):
        new_labels = np.argmax(embeddings @ centroids.T, axis=1).astype(np.int16)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k_eff):
            mask = labels == c
            if np.any(mask):
                mv = np.mean(embeddings[mask], axis=0)
                centroids[c] = mv / max(float(np.linalg.norm(mv)), 1e-12)

    if n >= 25:
        chosen_sims = np.sum(embeddings * centroids[labels], axis=1)
        cutoff = float(np.quantile(chosen_sims, 0.04))
        labels = np.where(chosen_sims < cutoff, np.int16(-1), labels)
    return labels


def _extract_tf_icf_labels(texts: List[str], cluster_ids: np.ndarray) -> Dict[int, str]:
    unique_ids = sorted(int(c) for c in np.unique(cluster_ids))
    cluster_counters: Dict[int, Counter[str]] = {}
    doc_freq: Counter[str] = Counter()

    for cid in unique_ids:
        if cid == -1:
            continue
        counts: Counter[str] = Counter()
        for i, txt in enumerate(texts):
            if int(cluster_ids[i]) != cid:
                continue
            tokens = {
                tok
                for tok in re.findall(r"[a-zA-Z]{3,}", txt.lower())
                if tok not in _STOPWORDS
            }
            counts.update(tokens)
        cluster_counters[cid] = counts
        doc_freq.update(counts.keys())

    num_clusters = max(len(cluster_counters), 1)
    labels: Dict[int, str] = {}
    for cid in unique_ids:
        if cid == -1:
            labels[-1] = "Outliers / Cross-Domain"
            continue
        counts = cluster_counters.get(cid, Counter())
        scored = [
            (tf * (math.log((1.0 + num_clusters) / (1.0 + doc_freq[tok])) + 1.0), tok)
            for tok, tf in counts.items()
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        top_words = [word.title() for _, word in scored[:3]]
        labels[cid] = " · ".join(top_words) if top_words else f"Cluster {cid}"
    return labels


class UploadRow(BaseModel):
    id: Optional[str] = None
    title: str = Field(..., min_length=1, max_length=240)
    description: str = Field(default="", max_length=4000)
    meta: Optional[Dict[str, Any]] = None


class UploadWorldRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    rows: Optional[List[UploadRow]] = None
    csv_text: Optional[str] = None
    title_col: str = Field(default="title", min_length=1, max_length=80)
    text_col: str = Field(default="description", min_length=1, max_length=80)


class BlendRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    index_a: int = Field(..., ge=0)
    index_b: int = Field(..., ge=0)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    k: int = Field(default=8, ge=1, le=30)


class PathRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    start_index: int = Field(..., ge=0)
    end_index: int = Field(..., ge=0)
    max_hops: int = Field(default=8, ge=1, le=16)


class ProjectRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


class SearchRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=512)
    k: int = Field(default=10, ge=1, le=50)
    ef: int = Field(default=50, ge=1, le=512)


class BenchmarkRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=512)
    k: int = Field(default=10, ge=1, le=50)
    ef: int = Field(default=50, ge=1, le=512)
    sweep: bool = False
    ef_sweep: Optional[List[int]] = None


class AnalogyRequest(BaseModel):
    world: str = Field(..., min_length=1, max_length=64)
    id_a: int = Field(..., ge=0)
    id_b: int = Field(..., ge=0)
    id_c: int = Field(..., ge=0)
    k: int = Field(default=8, ge=1, le=30)


class HopTraceEntry(BaseModel):
    node_idx: int
    layer: int
    dist: float


class SearchHit(BaseModel):
    index: int
    score: float
    matched_terms: List[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    world: str
    results: List[SearchHit]
    visited_hops: List[int]
    hops_count: int
    hnsw_latency_ms: float
    brute_force_latency_ms: float
    speedup: float
    recall_at_k: float
    oov_warning: bool = False
    excluded_terms: List[str] = Field(default_factory=list)
    hop_trace: List[HopTraceEntry] = Field(default_factory=list)


_NEG_TERM_RE = re.compile(r'(?:(?<=^)|(?<=\s))-(?:"([^"]+)"|\'([^\']+)\'|([^\s]+))')


def _parse_negative_query(raw: str) -> Tuple[str, List[str]]:
    """Split `-word` / `-"phrase"` tokens from positive query (preserves intra-word hyphens like sci-fi)."""
    neg_terms: List[str] = []
    seen: set[str] = set()

    def _collect(match: re.Match[str]) -> str:
        val = (match.group(1) or match.group(2) or match.group(3) or "").strip().lower()
        val = val.strip(".,;:!?()[]{}")
        if val and val not in seen:
            seen.add(val)
            neg_terms.append(val)
        return " "

    cleaned = _NEG_TERM_RE.sub(_collect, raw)
    positive = re.sub(r"\s+", " ", cleaned).strip()
    if not positive:
        return raw.strip(), []
    return positive, neg_terms


def _is_excluded(
    idx: int,
    titles_lower: List[str],
    blobs_lower: List[str],
    neg_terms: List[str],
) -> bool:
    if not neg_terms:
        return False
    title = titles_lower[idx] if idx < len(titles_lower) else ""
    blob = blobs_lower[idx] if idx < len(blobs_lower) else ""
    for term in neg_terms:
        if term in title or term in blob:
            return True
    return False


def _attach_matched_terms(
    hits: List[SearchHit],
    positive_query: str,
    titles_lower: List[str],
    blobs_lower: List[str],
    brain: SubspatiaBrain | CustomSVDTextEncoder,
) -> List[SearchHit]:
    vocab_map = getattr(brain, "word_vocab_map", None)
    word_idf = getattr(brain, "word_idf", None)
    for hit in hits:
        idx = hit.index
        t_txt = titles_lower[idx] if idx < len(titles_lower) else ""
        b_txt = blobs_lower[idx] if idx < len(blobs_lower) else ""
        hit.matched_terms = explain_match(
            positive_query,
            f"{t_txt} {b_txt}",
            word_vocab_map=vocab_map,
            word_idf=word_idf,
            top_n=4,
        )
    return hits


def _substring_matches(
    query: str,
    titles_lower: List[str],
    blobs_lower: List[str],
    limit: int = 10,
) -> List[Tuple[int, float]]:
    """Fast case-insensitive title/tag/alias substring & whole-word matcher."""
    q = query.strip().lower()
    if not q or not titles_lower:
        return []

    word_re = re.compile(rf"\b{re.escape(q)}\b")
    q_tokens_2 = [tok for tok in re.findall(r"[a-z0-9]+", q) if len(tok) >= 2]
    q_tokens_3 = [tok for tok in q_tokens_2 if len(tok) >= 3]
    q_len = len(q)

    scored: List[Tuple[float, int]] = []
    n_blobs = len(blobs_lower)
    for idx, t in enumerate(titles_lower):
        blob = blobs_lower[idx] if idx < n_blobs else t
        score = 0.0
        if t == q:
            score = 1.0
        elif t.startswith(q) and (q_len >= 3 or word_re.search(t)):
            score = 0.97
        elif word_re.search(t):
            score = 0.97
        elif word_re.search(blob):
            score = 0.95
        elif q_len >= 3 and q in t:
            score = 0.94
        elif len(q_tokens_2) >= 2 and all(tok in t for tok in q_tokens_2):
            score = 0.92
        elif len(q_tokens_3) >= 2 and all(tok in blob for tok in q_tokens_3):
            score = 0.88
        if score > 0.0:
            scored.append((score, idx))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [(idx, score) for score, idx in scored[:limit]]


def _merge_search_hits(
    sub_hits: List[Tuple[int, float]],
    hnsw_hits: List[Dict[str, Any]],
    k: int,
) -> List[SearchHit]:
    merged: List[SearchHit] = []
    seen: set[int] = set()
    for idx, score in sub_hits:
        if idx not in seen:
            merged.append(SearchHit(index=int(idx), score=round(float(score), 4)))
            seen.add(int(idx))
            if len(merged) >= k:
                return merged
    for h in hnsw_hits:
        idx = int(h["index"])
        if idx not in seen:
            merged.append(SearchHit(index=idx, score=round(float(h["score"]), 4)))
            seen.add(idx)
            if len(merged) >= k:
                return merged
    return merged


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "engine": "SubspatiaNet (Pure-NumPy)",
        "rss_mb": get_process_rss_mb(),
        "ram_cap_mb": RAM_CAP_MB,
        "loaded_worlds": sorted(state.indices.keys()),
        "loaded_brains": sorted(state.brains.keys()),
        "db_connected": state.db.is_connected(),
    }


@app.get("/worlds")
def list_worlds() -> Dict[str, object]:
    discovered = state.discover_world_paths()
    worlds_out: List[Dict[str, object]] = []
    for slug, path in discovered.items():
        loaded = slug in state.indices
        node_count = len(state.indices[slug]) if loaded else state.world_node_counts.get(slug, _read_npz_node_count(path))
        size_kb = round(path.stat().st_size / 1024.0, 1) if path.exists() else 0.0
        brain_path = path.parent / "subspatia_net.npz"
        brain_kb = round(brain_path.stat().st_size / 1024.0, 1) if brain_path.exists() else 0.0
        worlds_out.append(
            {
                "slug": slug,
                "name": WORLD_DISPLAY_NAMES.get(slug, slug.replace("_", " ").title()),
                "node_count": node_count,
                "loaded": loaded,
                "index_size_kb": size_kb,
                "brain_size_kb": brain_kb,
            }
        )
    worlds_out.sort(key=lambda item: str(item["name"]).lower())
    return {
        "index_dir": str(state.index_dir),
        "lru_cap": state.MAX_LOADED_WORLDS,
        "worlds": worlds_out,
    }


@app.post("/search", response_model=SearchResponse)
def semantic_search(req: SearchRequest) -> SearchResponse:
    cleaned_query = req.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    world_slug = req.world.strip().lower()
    index, brain = state.get_world(world_slug)
    if index is None or brain is None:
        raise HTTPException(
            status_code=404,
            detail=f"World '{world_slug}' or its SubspatiaNet brain not found in {state.index_dir}.",
        )

    positive_query, excluded_terms = _parse_negative_query(cleaned_query)
    v_pos, _, is_oov_pos = brain.encode_text_checked(positive_query)
    query_vec = v_pos

    if excluded_terms and not is_oov_pos:
        v_neg, _, is_oov_neg = brain.encode_text_checked(" ".join(excluded_terms))
        if not is_oov_neg:
            raw_v = v_pos - 0.45 * v_neg
            norm_v = float(np.linalg.norm(raw_v))
            if norm_v > 1e-8:
                query_vec = (raw_v / norm_v).astype(np.float32)

    titles_lower, blobs_lower = state.get_search_meta(world_slug)
    sub_fetch = min(len(index), req.k + (24 if excluded_terms else 0))
    raw_sub_hits = _substring_matches(positive_query, titles_lower, blobs_lower, limit=sub_fetch)
    sub_hits = [
        (idx, sc)
        for idx, sc in raw_sub_hits
        if not _is_excluded(idx, titles_lower, blobs_lower, excluded_terms)
    ][: req.k]

    # Truly OOV with zero title/tag/alias overlap -> honest empty response (no fake 0.93 bias match)
    if is_oov_pos and not sub_hits:
        return SearchResponse(
            query=cleaned_query,
            world=world_slug,
            results=[],
            visited_hops=[],
            hops_count=0,
            hnsw_latency_ms=0.0,
            brute_force_latency_ms=0.0,
            speedup=1.0,
            recall_at_k=0.0,
            oov_warning=True,
            excluded_terms=excluded_terms,
            hop_trace=[],
        )

    k_fetch = min(len(index), req.k + (24 if excluded_terms else 0))
    search_vec = index.vectors[int(sub_hits[0][0])] if (is_oov_pos and sub_hits) else query_vec

    hnsw_res = index.search(search_vec, k=k_fetch, ef=max(req.ef, k_fetch))
    bf_res = index.brute_force_search(search_vec, k=k_fetch)

    hnsw_hits = hnsw_res["results"]
    bf_hits = bf_res["results"]
    hnsw_ids = {int(h["index"]) for h in hnsw_hits}
    bf_ids = {int(h["index"]) for h in bf_hits}
    recall_at_k = (len(hnsw_ids & bf_ids) / float(len(bf_ids))) if bf_ids else (1.0 if is_oov_pos else 0.0)

    hnsw_ms = float(hnsw_res["latency_ms"])
    bf_ms = float(bf_res["latency_ms"])
    speedup = bf_ms / max(hnsw_ms, 1e-6)

    if excluded_terms:
        filtered_hnsw = [
            h for h in hnsw_hits
            if not _is_excluded(int(h["index"]), titles_lower, blobs_lower, excluded_terms)
        ]
        if filtered_hnsw:
            hnsw_hits = filtered_hnsw

    hops = [int(i) for i in hnsw_res["visited_hops"]]
    trace = [
        HopTraceEntry(
            node_idx=int(entry["node_idx"]),
            layer=int(entry["layer"]),
            dist=float(entry["dist"]),
        )
        for entry in hnsw_res.get("hop_trace", [])
    ]

    if sub_hits:
        top_sub_idx = int(sub_hits[0][0])
        if top_sub_idx not in hops:
            hops.append(top_sub_idx)
            sim_dist = round(max(0.0, float(1.0 - np.dot(index.vectors[top_sub_idx], search_vec))), 4)
            trace.append(HopTraceEntry(node_idx=top_sub_idx, layer=0, dist=sim_dist))
        final_results = _merge_search_hits(sub_hits, hnsw_hits, req.k)
    else:
        final_results = [
            SearchHit(index=int(h["index"]), score=round(float(h["score"]), 4))
            for h in hnsw_hits[: req.k]
        ]

    final_results = _attach_matched_terms(final_results, positive_query, titles_lower, blobs_lower, brain)

    return SearchResponse(
        query=cleaned_query,
        world=world_slug,
        results=final_results,
        visited_hops=hops,
        hops_count=len(hops),
        hnsw_latency_ms=round(hnsw_ms, 3),
        brute_force_latency_ms=round(bf_ms, 3),
        speedup=round(speedup, 2),
        recall_at_k=round(recall_at_k, 4),
        oov_warning=False,
        excluded_terms=excluded_terms,
        hop_trace=trace,
    )


@app.post("/benchmark")
def benchmark_search(req: BenchmarkRequest) -> Dict[str, object]:
    cleaned_query = req.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    world_slug = req.world.strip().lower()
    index, brain = state.get_world(world_slug)
    if index is None or brain is None:
        raise HTTPException(
            status_code=404,
            detail=f"World '{world_slug}' or its SubspatiaNet brain not found in {state.index_dir}.",
        )

    query_vec, _ = brain.encode_text(cleaned_query)
    bf_res = index.brute_force_search(query_vec, k=req.k)
    bf_ids = {int(h["index"]) for h in bf_res["results"]}
    bf_ms = float(bf_res["latency_ms"])

    if req.ef_sweep:
        ef_values = [max(1, min(512, int(v))) for v in req.ef_sweep]
    elif req.sweep:
        ef_values = [16, 32, 50, 100]
    else:
        ef_values = [req.ef]

    runs: List[Dict[str, object]] = []
    for ef_val in ef_values:
        hnsw_res = index.search(query_vec, k=req.k, ef=ef_val)
        hnsw_ids = {int(h["index"]) for h in hnsw_res["results"]}
        recall = (len(hnsw_ids & bf_ids) / float(len(bf_ids))) if bf_ids else 0.0
        hnsw_ms = float(hnsw_res["latency_ms"])
        speedup = bf_ms / max(hnsw_ms, 1e-6)
        runs.append(
            {
                "ef": ef_val,
                "hnsw_latency_ms": round(hnsw_ms, 3),
                "brute_force_latency_ms": round(bf_ms, 3),
                "speedup": round(speedup, 2),
                "recall_at_k": round(recall, 4),
                "hops_count": int(hnsw_res["hops_count"]),
            }
        )

    primary = next((r for r in runs if r["ef"] == req.ef), runs[0])
    return {
        "world": world_slug,
        "query": cleaned_query,
        "k": req.k,
        "hnsw_latency_ms": primary["hnsw_latency_ms"],
        "brute_force_latency_ms": primary["brute_force_latency_ms"],
        "speedup": primary["speedup"],
        "recall_at_k": primary["recall_at_k"],
        "hops_count": primary["hops_count"],
        "rss_mb": get_process_rss_mb(),
        "runs": runs,
    }


@app.post("/upload")
def upload_custom_world(req: UploadWorldRequest) -> Dict[str, object]:
    """Build an in-memory custom 3D vector world using pure-NumPy TF-IDF + SVD + HNSW."""
    parsed_rows: List[Tuple[str, str, str, Dict[str, Any]]] = []

    if req.rows is not None and len(req.rows) > 0:
        for i, r in enumerate(req.rows, start=1):
            title = r.title.strip()
            if not title:
                continue
            desc = r.description.strip()
            item_id = (r.id or f"row_{i:04d}").strip() or f"row_{i:04d}"
            meta = dict(r.meta or {})
            if desc and "description" not in meta:
                meta["description"] = desc
            parsed_rows.append((item_id, title, desc, meta))
    elif req.csv_text and req.csv_text.strip():
        reader = csv.DictReader(io.StringIO(req.csv_text.strip()))
        fieldnames = reader.fieldnames or []
        if req.title_col not in fieldnames:
            raise HTTPException(
                status_code=400,
                detail=f"Title column '{req.title_col}' not found in CSV headers: {fieldnames}",
            )
        if req.text_col not in fieldnames:
            raise HTTPException(
                status_code=400,
                detail=f"Description column '{req.text_col}' not found in CSV headers: {fieldnames}",
            )
        for i, row in enumerate(reader, start=1):
            title = str(row.get(req.title_col) or "").strip()
            if not title:
                continue
            desc = str(row.get(req.text_col) or "").strip()
            item_id = str(row.get("id") or f"csv_{i:04d}").strip() or f"csv_{i:04d}"
            meta = {
                col: str(val).strip()
                for col, val in row.items()
                if col not in {"id", req.title_col} and col is not None and val is not None and str(val).strip()
            }
            if desc and "description" not in meta:
                meta["description"] = desc
            parsed_rows.append((item_id, title, desc, meta))
    else:
        raise HTTPException(status_code=400, detail="Provide either 'rows' or 'csv_text'.")

    original_row_count = len(parsed_rows)
    if original_row_count < 5:
        raise HTTPException(status_code=400, detail="Custom world requires at least 5 valid rows.")
    sampled = False
    if original_row_count > MAX_CUSTOM_ROWS:
        rng = np.random.default_rng(42)
        chosen_idx = np.sort(
            rng.choice(original_row_count, size=MAX_CUSTOM_ROWS, replace=False)
        )
        parsed_rows = [parsed_rows[int(i)] for i in chosen_idx]
        sampled = True
    n = len(parsed_rows)

    texts = [f"{title}: {desc}" if desc else title for _, title, desc, _ in parsed_rows]
    encoder = CustomSVDTextEncoder(max_features=1024, dim=128)
    embeddings = encoder.fit_transform(texts)
    umap_coords, pca_coords = _pure_numpy_project_3d(embeddings)

    k_clusters = max(3, min(9, int(round(math.sqrt(n / 8.0))))) if n >= 12 else min(3, n)
    cluster_ids = _pure_numpy_cosine_kmeans(embeddings, k=k_clusters, seed=42)
    cluster_labels = _extract_tf_icf_labels(texts, cluster_ids)

    clusters_meta: List[Dict[str, object]] = []
    for cid in sorted(cluster_labels.keys()):
        mask = cluster_ids == cid
        centroid = np.mean(umap_coords[mask], axis=0)
        clusters_meta.append(
            {
                "id": int(cid),
                "label": cluster_labels[cid],
                "count": int(np.sum(mask)),
                "centroid": [round(float(x), 4) for x in centroid.tolist()],
            }
        )

    items_meta: List[Dict[str, object]] = [
        {"id": item_id, "title": title, "cluster": int(cluster_ids[i]), "meta": meta}
        for i, (item_id, title, _, meta) in enumerate(parsed_rows)
    ]

    safe_name = re.sub(r"[^a-z0-9]+", "_", req.name.lower()).strip("_")[:24] or "world"
    slug = f"custom_{safe_name}_{uuid.uuid4().hex[:6]}"

    hnsw = SubspatiaHNSW(M=12, ef_construction=48, ef_search=50)
    hnsw.build(embeddings)
    titles_lower = [title.lower() for _, title, _, _ in parsed_rows]
    blobs_lower = [
        f"{title} | {cluster_labels.get(int(cluster_ids[i]), '')} | {desc[:120]}".lower()[:220]
        for i, (_, title, desc, _) in enumerate(parsed_rows)
    ]
    state.register_custom_world(
        slug,
        hnsw,
        encoder,
        titles_lower=titles_lower,
        blobs_lower=blobs_lower,
        cluster_ids=cluster_ids,
    )

    return {
        "slug": slug,
        "name": req.name.strip(),
        "count": n,
        "original_row_count": original_row_count,
        "sampled": sampled,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "clusters": clusters_meta,
        "items": items_meta,
        "umap_coords": [round(float(v), 4) for v in umap_coords.reshape(-1).tolist()],
        "pca_coords": [round(float(v), 4) for v in pca_coords.reshape(-1).tolist()],
        "cluster_ids": [int(v) for v in cluster_ids.tolist()],
        "rss_mb": get_process_rss_mb(),
    }


@app.post("/blend")
def blend_vectors(req: BlendRequest) -> Dict[str, object]:
    """Interpolate two 128D vectors (A + B) and retrieve nearest blended concepts."""
    world_slug = req.world.strip().lower()
    index, brain = state.get_world(world_slug)
    if index is None or brain is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    n = len(index)
    if req.index_a >= n or req.index_b >= n:
        raise HTTPException(status_code=400, detail=f"Node indices must be < {n}.")

    t0 = time.perf_counter()
    alpha = float(req.alpha)
    raw_blend = (1.0 - alpha) * index.vectors[req.index_a] + alpha * index.vectors[req.index_b]
    norm = float(np.linalg.norm(raw_blend))
    if norm < 1e-12:
        blend_vec = index.vectors[req.index_a].copy()
    else:
        blend_vec = (raw_blend / norm).astype(np.float32)

    search_res = index.search(blend_vec, k=min(n, req.k + 2), ef=max(50, req.k + 10))
    filtered = [
        {"index": int(h["index"]), "score": round(float(h["score"]), 4)}
        for h in search_res["results"]
        if int(h["index"]) not in (req.index_a, req.index_b)
    ][: req.k]
    blend_coord = brain.project_embedding_3d(blend_vec)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "world": world_slug,
        "index_a": req.index_a,
        "index_b": req.index_b,
        "alpha": round(alpha, 3),
        "results": filtered,
        "blend_coord": [round(float(x), 4) for x in blend_coord.tolist()],
        "latency_ms": latency_ms,
    }


@app.post("/analogy")
def solve_analogy(req: AnalogyRequest) -> Dict[str, object]:
    """Compute 128D vector analogy: normalize(vec[A] - vec[B] + vec[C])."""
    world_slug = req.world.strip().lower()
    index, brain = state.get_world(world_slug)
    if index is None or brain is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    n = len(index)
    if req.id_a >= n or req.id_b >= n or req.id_c >= n:
        raise HTTPException(status_code=400, detail=f"Node indices must be < {n}.")

    t0 = time.perf_counter()
    raw_target = index.vectors[req.id_a] - index.vectors[req.id_b] + index.vectors[req.id_c]
    norm = float(np.linalg.norm(raw_target))
    if norm < 1e-12:
        v_target = index.vectors[req.id_c].copy()
    else:
        v_target = (raw_target / norm).astype(np.float32)

    excluded = {req.id_a, req.id_b, req.id_c}
    search_res = index.search(v_target, k=min(n, req.k + 3), ef=max(50, req.k + 12))
    filtered = [
        {"index": int(h["index"]), "score": round(float(h["score"]), 4)}
        for h in search_res["results"]
        if int(h["index"]) not in excluded
    ][: req.k]
    target_3d = brain.project_embedding_3d(v_target)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "world": world_slug,
        "id_a": req.id_a,
        "id_b": req.id_b,
        "id_c": req.id_c,
        "results": filtered,
        "target_3d": [round(float(x), 4) for x in target_3d.tolist()],
        "latency_ms": latency_ms,
    }


@app.post("/path")
def trace_semantic_path(req: PathRequest) -> Dict[str, object]:
    """Trace shortest cosine-guided path across Layer-0 HNSW edges."""
    world_slug = req.world.strip().lower()
    index, _ = state.get_world(world_slug)
    if index is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    n = len(index)
    if req.start_index >= n or req.end_index >= n:
        raise HTTPException(status_code=400, detail=f"Node indices must be < {n}.")

    res = index.shortest_path(req.start_index, req.end_index, max_hops=req.max_hops)
    return {
        "world": world_slug,
        "start_index": req.start_index,
        "end_index": req.end_index,
        "path": res["path"],
        "step_similarities": res["step_similarities"],
        "hops_count": res["hops_count"],
        "latency_ms": round(float(res["latency_ms"]), 3),
    }


@app.post("/project")
def project_thought(req: ProjectRequest) -> Dict[str, object]:
    """Embed & project an arbitrary thought into 3D without mutating the base index."""
    cleaned = req.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text must not be empty.")

    world_slug = req.world.strip().lower()
    index, brain = state.get_world(world_slug)
    if index is None or brain is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    t0 = time.perf_counter()
    emb, coord = brain.encode_text(cleaned)
    search_res = index.search(emb, k=req.k, ef=max(50, req.k + 10))
    neighbors = [
        {"index": int(h["index"]), "score": round(float(h["score"]), 4)}
        for h in search_res["results"]
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "world": world_slug,
        "text": cleaned,
        "coord": [round(float(x), 4) for x in coord.tolist()],
        "neighbors": neighbors,
        "latency_ms": latency_ms,
    }


@app.get("/neighbors/{world}/{node_index}")
def get_node_neighbors(world: str, node_index: int) -> Dict[str, object]:
    """Return direct Layer-0 HNSW graph neighbors for Graph X-Ray visualization."""
    world_slug = world.strip().lower()
    index, _ = state.get_world(world_slug)
    if index is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    n = len(index)
    if node_index < 0 or node_index >= n:
        raise HTTPException(status_code=400, detail=f"Node index must be in [0, {n - 1}].")

    return {
        "world": world_slug,
        "index": int(node_index),
        "neighbors": index.get_layer0_neighbors(node_index),
    }


@app.get("/topology/{world}")
def get_world_topology(world: str) -> Dict[str, object]:
    """Return top-25 Outlier nodes (lowest mean neighbor sim) and top-25 Bridge nodes (cross-cluster ratio)."""
    world_slug = world.strip().lower()
    index, _ = state.get_world(world_slug)
    if index is None:
        raise HTTPException(status_code=404, detail=f"World '{world_slug}' not found.")

    with state._lock:
        cached = state.topology_cache.get(world_slug)
        if cached is not None:
            state.topology_cache.move_to_end(world_slug)
            return cached

    t0 = time.perf_counter()
    n = len(index)
    if n == 0 or not index._indptr:
        result: Dict[str, object] = {
            "world": world_slug,
            "outliers": [],
            "bridges": [],
            "latency_ms": 0.0,
        }
        return result

    vecs = index.vectors
    indptr0 = index._indptr[0]
    indices0 = index._indices[0]
    cids = state.get_cluster_ids(world_slug, index)

    outlier_candidates: List[Tuple[float, int, int]] = []
    bridge_candidates: List[Tuple[float, int, int, int]] = []

    for i in range(n):
        start = int(indptr0[i])
        end = int(indptr0[i + 1])
        deg = end - start
        if deg <= 0:
            continue
        nbrs = indices0[start:end]
        mean_sim = float(np.mean(vecs[nbrs] @ vecs[i]))
        outlier_candidates.append((mean_sim, i, deg))

        nbr_cids = cids[nbrs]
        own_cid = int(cids[i])
        if own_cid >= 0:
            distinct_clusters = len({int(c) for c in nbr_cids.tolist() if int(c) >= 0})
            cross_ratio = float(np.sum((nbr_cids >= 0) & (nbr_cids != own_cid))) / float(deg)
            bridge_candidates.append((-distinct_clusters, -cross_ratio, i, deg))

    outlier_candidates.sort(key=lambda item: (item[0], item[1]))
    bridge_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    outliers = [
        {
            "index": int(idx),
            "mean_similarity": round(float(mean_sim), 4),
            "degree": int(deg),
        }
        for mean_sim, idx, deg in outlier_candidates[:25]
    ]
    bridges = [
        {
            "index": int(idx),
            "cross_cluster_ratio": round(float(-neg_ratio), 4),
            "distinct_clusters": int(-neg_distinct),
            "degree": int(deg),
        }
        for neg_distinct, neg_ratio, idx, deg in bridge_candidates[:25]
    ]

    result = {
        "world": world_slug,
        "outliers": outliers,
        "bridges": bridges,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    with state._lock:
        state.topology_cache[world_slug] = result
        state.topology_cache.move_to_end(world_slug)

    return result
