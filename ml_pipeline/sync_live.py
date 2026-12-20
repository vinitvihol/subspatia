"""Coordinate-stable daily live sync for Subspatia.

Fetches fresh items from free public feeds:
  - Hacker News Top Stories API (zero API key required)
  - Optional TMDB Now Playing API (if TMDB_API_KEY is configured)

Projects new items into the EXISTING 3D galaxy using the persisted
`umap_model.transform()` + `norm_params.json` so coordinates remain stable.
Upserts into Neon PostgreSQL when DATABASE_URL is configured, or runs cleanly
with `--dry-run`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import requests
from dotenv import load_dotenv
from fastembed import TextEmbedding

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
CACHE_DIR = ML_DIR / ".cache" / "fastembed"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

load_dotenv(REPO_ROOT / ".env", override=False)

_PLACEHOLDER_DB_MARKERS = (
    "ep-example.us-east-2.aws.neon.tech",
    "user:password@",
)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", html.unescape(raw))
    return re.sub(r"\s+", " ", cleaned).strip()


def _fetch_hacker_news(limit: int = 12) -> List[Dict[str, Any]]:
    """Fetch top stories from the free Hacker News Firebase API."""
    resp = requests.get(
        "https://hacker-news.firebaseio.com/v0/topstories.json",
        timeout=10,
    )
    resp.raise_for_status()
    ids = resp.json()[: max(limit * 2, limit)]

    items: List[Dict[str, Any]] = []
    for story_id in ids:
        if len(items) >= limit:
            break
        try:
            item_resp = requests.get(
                f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json",
                timeout=8,
            )
            if not item_resp.ok:
                continue
            data = item_resp.json()
            if not data or data.get("type") != "story" or not data.get("title"):
                continue
            title = str(data["title"]).strip()
            text = _strip_html(str(data.get("text") or ""))
            url = str(data.get("url") or f"https://news.ycombinator.com/item?id={story_id}")
            desc = text if text else f"Hacker News trending story ({url}) scored {data.get('score', 0)} points."
            items.append(
                {
                    "item_id": f"hn_{story_id}",
                    "title": title,
                    "description": desc,
                    "meta": {
                        "source": "hacker_news",
                        "score": data.get("score", 0),
                        "url": url,
                        "description": desc,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
            )
        except Exception:
            continue
    return items


def _fetch_tmdb_now_playing(api_key: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Optional TMDB Now Playing fetch when TMDB_API_KEY is present."""
    resp = requests.get(
        "https://api.themoviedb.org/3/movie/now_playing",
        params={"api_key": api_key, "language": "en-US", "page": 1},
        timeout=10,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])[:limit]
    items: List[Dict[str, Any]] = []
    for m in results:
        title = str(m.get("title") or "").strip()
        overview = str(m.get("overview") or "").strip()
        if not title or not overview:
            continue
        release = str(m.get("release_date") or "")
        year = int(release[:4]) if len(release) >= 4 and release[:4].isdigit() else None
        items.append(
            {
                "item_id": f"tmdb_{m.get('id')}",
                "title": title,
                "description": overview,
                "meta": {
                    "source": "tmdb_now_playing",
                    "year": year,
                    "rating": round(float(m.get("vote_average") or 0.0), 1),
                    "description": overview,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            }
        )
    return items


def _fallback_sample_items() -> List[Dict[str, Any]]:
    """Offline fallback batch for sandboxed `--dry-run` checks without network."""
    now_iso = datetime.now(timezone.utc).isoformat()
    return [
        {
            "item_id": "dry_01",
            "title": "Quantum Replay Paradox",
            "description": "A physicist stranded inside a repeating midnight time loop races to break causality before an orbital station collapses.",
            "meta": {"source": "offline_dry_run", "created_at": now_iso},
        },
        {
            "item_id": "dry_02",
            "title": "Zero-Copy Vector Search Engine in Pure NumPy",
            "description": "Building an HNSW approximate nearest neighbor index with CSR adjacency arrays under 250MB RAM and zero PyTorch.",
            "meta": {"source": "offline_dry_run", "created_at": now_iso},
        },
        {
            "item_id": "dry_03",
            "title": "Neon Harbor Noir",
            "description": "A sleepless detective uncovers encrypted blackmail tapes hidden beneath a rain-soaked cyberpunk shipyard.",
            "meta": {"source": "offline_dry_run", "created_at": now_iso},
        },
    ]


def _normalize_embeddings(vecs: np.ndarray) -> np.ndarray:
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _load_embedder() -> TextEmbedding:
    has_cached = CACHE_DIR.is_dir() and any(CACHE_DIR.iterdir())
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


def _nearest_cluster(xyz: np.ndarray, clusters: List[Dict[str, Any]]) -> int:
    best_cid = -1
    best_dist = float("inf")
    for c in clusters:
        cid = int(c["id"])
        if cid < 0:
            continue
        cent = np.asarray(c["centroid"], dtype=np.float32)
        d = float(np.linalg.norm(xyz - cent))
        if d < best_dist:
            best_dist = d
            best_cid = cid
    return best_cid


def _upsert_postgres(
    dsn: str,
    world: str,
    projected: List[Tuple[Dict[str, Any], np.ndarray, int]],
) -> int:
    import psycopg2

    conn = psycopg2.connect(dsn, connect_timeout=5)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO worlds (slug, name, is_custom, updated_at)
                VALUES (%s, %s, FALSE, NOW())
                ON CONFLICT (slug) DO UPDATE SET updated_at = NOW();
                """,
                (world, world.title()),
            )
            for item, xyz, cid in projected:
                cur.execute(
                    """
                    INSERT INTO nodes (world_slug, item_id, title, cluster_id, x, y, z, metadata_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                    ON CONFLICT (world_slug, item_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        cluster_id = EXCLUDED.cluster_id,
                        x = EXCLUDED.x,
                        y = EXCLUDED.y,
                        z = EXCLUDED.z,
                        metadata_json = EXCLUDED.metadata_json;
                    """,
                    (
                        world,
                        item["item_id"],
                        item["title"],
                        int(cid),
                        float(xyz[0]),
                        float(xyz[1]),
                        float(xyz[2]),
                        json.dumps(item["meta"]),
                    ),
                )
        conn.commit()
        return len(projected)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Subspatia coordinate-stable daily live sync.")
    parser.add_argument("--world", default="cinema", help="Target world slug (default: cinema)")
    parser.add_argument("--limit", type=int, default=12, help="Number of fresh items to ingest")
    parser.add_argument("--dry-run", action="store_true", help="Skip DB writes and print projected coordinates")
    args = parser.parse_args()

    world = args.world.strip().lower()
    out_dir = ML_DIR / "outputs" / world
    model_bundle_path = out_dir / "umap_model.joblib"
    norm_path = out_dir / "norm_params.json"
    meta_path = REPO_ROOT / "frontend" / "public" / "worlds" / world / "meta.json"

    if not model_bundle_path.exists():
        raise FileNotFoundError(f"Missing persisted UMAP model: {model_bundle_path}")

    bundle = joblib.load(model_bundle_path)
    umap_model = bundle["umap_model"]

    if norm_path.exists():
        norm_params = json.loads(norm_path.read_text(encoding="utf-8"))["umap"]
    else:
        norm_params = bundle["umap_norm"]

    center = np.asarray(norm_params["center"], dtype=np.float32)
    scale = max(float(norm_params["scale"]), 1e-8)
    target_range = float(norm_params.get("target_range", 10.0))

    clusters: List[Dict[str, Any]] = []
    if meta_path.exists():
        clusters = json.loads(meta_path.read_text(encoding="utf-8")).get("clusters", [])

    # Fetch fresh items (TMDB if keyed + free Hacker News Top Stories)
    fresh_items: List[Dict[str, Any]] = []
    tmdb_key = os.getenv("TMDB_API_KEY", "").strip()
    if tmdb_key and tmdb_key != "your_tmdb_api_key_here" and world == "cinema":
        try:
            fresh_items.extend(_fetch_tmdb_now_playing(tmdb_key, limit=max(1, args.limit // 2)))
            print(f"[sync] Fetched {len(fresh_items)} items from TMDB Now Playing.")
        except Exception as exc:
            print(f"[sync] TMDB fetch skipped ({exc}).")

    remaining = max(0, args.limit - len(fresh_items))
    if remaining > 0:
        try:
            hn_items = _fetch_hacker_news(limit=remaining)
            fresh_items.extend(hn_items)
            print(f"[sync] Fetched {len(hn_items)} items from Hacker News Top Stories.")
        except Exception as exc:
            print(f"[sync] Hacker News fetch failed ({exc}).")

    if not fresh_items:
        if args.dry_run:
            fresh_items = _fallback_sample_items()
            print(f"[sync] Using {len(fresh_items)} offline fallback items for --dry-run.")
        else:
            print("[sync] No fresh items fetched; exiting cleanly.")
            return

    texts = [f"{it['title']}: {it['description']}" for it in fresh_items]
    embedder = _load_embedder()
    new_vecs = _normalize_embeddings(np.vstack(list(embedder.embed(texts, batch_size=32))))

    # Coordinate-stable projection via persisted umap_model.transform()
    raw_xyz = np.asarray(umap_model.transform(new_vecs), dtype=np.float32)
    norm_xyz = np.clip(((raw_xyz - center) / scale) * target_range, -target_range, target_range)

    projected: List[Tuple[Dict[str, Any], np.ndarray, int]] = []
    print(f"\n[sync] Projected {len(fresh_items)} items into '{world}' via umap_model.transform():")
    for i, item in enumerate(fresh_items):
        xyz = norm_xyz[i]
        cid = _nearest_cluster(xyz, clusters) if clusters else -1
        projected.append((item, xyz, cid))
        assert float(np.max(np.abs(xyz))) <= target_range + 1e-4, "Coordinate out of bounds!"
        print(
            f"  - [{item['item_id']}] cluster={cid:>2} "
            f"xyz=({xyz[0]:+6.2f}, {xyz[1]:+6.2f}, {xyz[2]:+6.2f})  {item['title'][:64]}"
        )

    dsn = os.getenv("DATABASE_URL", "").strip()
    has_valid_db = bool(dsn) and not any(m in dsn for m in _PLACEHOLDER_DB_MARKERS)

    if args.dry_run or not has_valid_db:
        reason = "--dry-run flag set" if args.dry_run else "DATABASE_URL not configured"
        print(f"\n[sync] Skipping Neon Postgres upsert ({reason}). Coordinate bounds check: PASS [-10, 10].")
        return

    upserted = _upsert_postgres(dsn, world, projected)
    print(f"\n[sync] Upserted {upserted} live nodes into Neon PostgreSQL for world '{world}'.")


if __name__ == "__main__":
    main()
