"""Generic offline world builder for Subspatia.

Example:
    python build_world.py --world cinema --csv data/cinema.csv --title-col title --text-col description

Outputs:
  - frontend/public/worlds/<world>/umap.bin      (Float32Array, shape (N, 3))
  - frontend/public/worlds/<world>/pca.bin       (Float32Array, shape (N, 3))
  - frontend/public/worlds/<world>/clusters.bin  (Int16Array, shape (N,))
  - frontend/public/worlds/<world>/meta.json
  - ml_pipeline/outputs/<world>/embeddings.npy   (L2-normalized float32)
  - ml_pipeline/outputs/<world>/umap_model.joblib
  - ml_pipeline/outputs/<world>/norm_params.json
  - ml_pipeline/outputs/<world>/hnsw_index.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import umap
from fastembed import TextEmbedding
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
CACHE_DIR = ML_DIR / ".cache" / "fastembed"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Allow importing pure-NumPy SubspatiaHNSW from backend/engine/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.engine.search import SubspatiaHNSW  # noqa: E402


def _resolve_csv_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    alt = ML_DIR / raw
    if alt.exists():
        return alt.resolve()
    raise FileNotFoundError(f"CSV file not found: {raw} (also checked {alt})")


def _normalize_embeddings(vecs: np.ndarray) -> np.ndarray:
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _load_embedding_model() -> TextEmbedding:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    has_cached = any(CACHE_DIR.iterdir())
    if has_cached:
        try:
            return TextEmbedding(
                model_name=MODEL_NAME,
                cache_dir=str(CACHE_DIR),
                local_files_only=True,
            )
        except Exception:
            pass
    return TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        local_files_only=False,
    )


def _normalize_bbox(coords: np.ndarray, target_range: float = 10.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    arr = np.asarray(coords, dtype=np.float32)
    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    center = (mins + maxs) / 2.0
    shifted = arr - center
    half_span = max(float(np.max(np.abs(shifted))), 1e-8)
    normalized = (shifted / half_span) * float(target_range)
    params = {
        "center": [round(float(x), 6) for x in center.tolist()],
        "scale": round(half_span, 6),
        "target_range": float(target_range),
    }
    return np.ascontiguousarray(normalized, dtype=np.float32), params


def _extract_cluster_labels(texts: List[str], cluster_ids: np.ndarray) -> Dict[int, str]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()

    labels: Dict[int, str] = {}
    unique_ids = sorted(int(c) for c in np.unique(cluster_ids))

    for cid in unique_ids:
        if cid == -1:
            labels[-1] = "Outliers / Cross-Genre"
            continue

        mask = cluster_ids == cid
        mean_weights = np.asarray(tfidf[mask].mean(axis=0)).ravel()
        top_order = np.argsort(-mean_weights)

        chosen: List[str] = []
        chosen_tokens: set[str] = set()
        for t_idx in top_order:
            if mean_weights[t_idx] <= 0.0:
                break
            phrase = str(terms[t_idx]).strip()
            parts = phrase.split()
            # Avoid redundant overlap (e.g., "time loop" and "time")
            if any(p in chosen_tokens for p in parts):
                continue
            chosen.append(phrase.title())
            chosen_tokens.update(parts)
            if len(chosen) >= 4:
                break

        labels[cid] = " · ".join(chosen) if chosen else f"Cluster {cid}"

    return labels


def _json_safe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if pd.isna(val):
        return None
    return str(val)


def build_world(
    world: str,
    csv_path: str,
    title_col: str = "title",
    text_col: str = "description",
    id_col: str = "id",
) -> None:
    resolved_csv = _resolve_csv_path(csv_path)
    df = pd.read_csv(resolved_csv)
    n = len(df)
    if n == 0:
        raise ValueError(f"CSV has zero rows: {resolved_csv}")

    if title_col not in df.columns:
        raise ValueError(f"Title column '{title_col}' not found in {list(df.columns)}")
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found in {list(df.columns)}")

    titles = df[title_col].fillna("").astype(str).tolist()
    descriptions = df[text_col].fillna("").astype(str).tolist()
    if id_col in df.columns:
        ids = df[id_col].fillna("").astype(str).tolist()
    else:
        ids = [f"{world}_{i:05d}" for i in range(1, n + 1)]

    combined_texts = [f"{t}: {d}" if d else t for t, d in zip(titles, descriptions)]

    print(f"[{world}] Loaded {n} rows from {resolved_csv.name}")
    print(f"[{world}] Embedding with {MODEL_NAME} (ONNX via fastembed)...")
    model = _load_embedding_model()
    raw_vecs = list(model.embed(combined_texts, batch_size=64))
    embeddings = _normalize_embeddings(np.vstack(raw_vecs))
    print(f"[{world}] Embeddings ready: shape={embeddings.shape}, dtype={embeddings.dtype}")

    print(f"[{world}] Running UMAP 3D & PCA 3D...")
    n_neighbors = min(15, max(2, n - 1))
    umap_model = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    umap_raw = umap_model.fit_transform(embeddings)
    umap_coords, umap_norm = _normalize_bbox(umap_raw, target_range=10.0)

    pca_model = PCA(n_components=3, random_state=42)
    pca_raw = pca_model.fit_transform(embeddings)
    pca_coords, pca_norm = _normalize_bbox(pca_raw, target_range=10.0)

    print(f"[{world}] Clustering with sklearn.cluster.HDBSCAN...")
    min_cluster_size = max(10, min(50, int(round(n * 0.03))))
    min_samples = max(5, min_cluster_size // 3)
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    cluster_ids = clusterer.fit_predict(umap_coords).astype(np.int16)
    cluster_labels = _extract_cluster_labels(combined_texts, cluster_ids)

    non_noise_clusters = [c for c in cluster_labels if c >= 0]
    noise_count = int(np.sum(cluster_ids == -1))
    print(
        f"[{world}] Clusters found: {len(non_noise_clusters)} "
        f"(min_cluster_size={min_cluster_size}, min_samples={min_samples}, outliers={noise_count})"
    )

    # Export CDN binary assets + meta.json
    world_public_dir = REPO_ROOT / "frontend" / "public" / "worlds" / world
    world_public_dir.mkdir(parents=True, exist_ok=True)

    np.asarray(umap_coords, dtype="<f4").tofile(world_public_dir / "umap.bin")
    np.asarray(pca_coords, dtype="<f4").tofile(world_public_dir / "pca.bin")
    np.asarray(cluster_ids, dtype="<i2").tofile(world_public_dir / "clusters.bin")

    clusters_meta: List[Dict[str, Any]] = []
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

    extra_cols = [c for c in df.columns if c not in {id_col, title_col}]
    items_meta: List[Dict[str, Any]] = []
    for i in range(n):
        row = df.iloc[i]
        meta_dict = {col: _json_safe(row[col]) for col in extra_cols}
        items_meta.append(
            {
                "id": ids[i],
                "title": titles[i],
                "cluster": int(cluster_ids[i]),
                "meta": meta_dict,
            }
        )

    meta_payload = {
        "world": world,
        "count": int(n),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "clusters": clusters_meta,
        "items": items_meta,
    }
    meta_path = world_public_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, separators=(",", ":"))

    # Save offline model & index artifacts
    out_dir = ML_DIR / "outputs" / world
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "embeddings.npy", embeddings)
    joblib.dump(
        {
            "umap_model": umap_model,
            "umap_norm": umap_norm,
            "pca_norm": pca_norm,
            "model_name": MODEL_NAME,
        },
        out_dir / "umap_model.joblib",
    )
    with (out_dir / "norm_params.json").open("w", encoding="utf-8") as f:
        json.dump({"umap": umap_norm, "pca": pca_norm}, f, indent=2)

    print(f"[{world}] Building pure-NumPy SubspatiaHNSW index (M=16, ef_construction=100, ef_search=50)...")
    hnsw = SubspatiaHNSW(M=16, ef_construction=100, ef_search=50)
    hnsw.build(embeddings)
    hnsw_path = out_dir / "hnsw_index.npz"
    hnsw.save(str(hnsw_path))

    print(f"[{world}] Exported CDN assets -> {world_public_dir}")
    print(f"[{world}] Exported artifacts  -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Subspatia 3D vector world from CSV.")
    parser.add_argument("--world", required=True, help="World slug (e.g., cinema, leetcode, anime)")
    parser.add_argument("--csv", required=True, help="Path to input CSV dataset")
    parser.add_argument("--title-col", default="title", help="Column name for item title")
    parser.add_argument("--text-col", default="description", help="Column name for text body")
    parser.add_argument("--id-col", default="id", help="Optional column name for item ID")
    args = parser.parse_args()

    build_world(
        world=args.world,
        csv_path=args.csv,
        title_col=args.title_col,
        text_col=args.text_col,
        id_col=args.id_col,
    )


if __name__ == "__main__":
    main()
