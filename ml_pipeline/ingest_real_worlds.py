"""Subspatia Phase 7 — Real, Wide Dataset Ingestor (2,500–4,000 real items/world).

Checks `ml_pipeline/raw_data/<world>.csv` first; otherwise fetches real data from
free public APIs / HuggingFace Parquet datasets / GitHub JSON with polite rate limits,
enriches descriptions + search_tags with creators, tags, and acronyms/aliases (e.g.
"Grand Theft Auto V" -> "GTA"), deduplicates, and writes standardized CSVs to
`ml_pipeline/datasets/<world>.csv`.

Usage:
    python ml_pipeline/ingest_real_worlds.py
    python ml_pipeline/ingest_real_worlds.py --worlds games,cinema --train
"""

from __future__ import annotations

import argparse
import ast
import html
import io
import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests

ML_DIR = Path(__file__).resolve().parent
RAW_DIR = ML_DIR / "raw_data"
OUT_DIR = ML_DIR / "datasets"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Subspatia/1.0 (https://github.com/subspatia; research-vector-explorer)"
}

WORLD_LABEL_COL: Dict[str, str] = {
    "ai_papers": "topic",
    "anime": "genre",
    "books": "genre",
    "cinema": "genre",
    "games": "genre",
    "leetcode": "topic",
}

_HTML_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_text(raw: Any, max_len: int = 1200) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = html.unescape(str(raw))
    s = _HTML_RE.sub(" ", s)
    s = _CTRL_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0]
    return s


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _extract_year(val: Any) -> Optional[int]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    m = re.search(r"(19\d{2}|20\d{2})", str(val))
    return int(m.group(1)) if m else None


def _parse_listish(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        out = []
        for x in val:
            if isinstance(x, dict) and "name" in x:
                out.append(str(x["name"]).strip())
            elif x is not None:
                out.append(str(x).strip())
        return [x for x in out if x]
    if isinstance(val, dict):
        return [str(k).strip() for k in val.keys() if str(k).strip()]
    if hasattr(val, "tolist"):
        return _parse_listish(val.tolist())
    if isinstance(val, float) and pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "[]", "{}"}:
        return []
    if s.startswith("[") or s.startswith("{"):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(s)
                return _parse_listish(parsed)
            except Exception:
                continue
    return [p.strip() for p in re.split(r"[,;|]", s) if p.strip()]


def _req_with_retry(
    method: str,
    url: str,
    retries: int = 4,
    timeout: int = 45,
    backoff: float = 2.0,
    **kwargs: Any,
) -> requests.Response:
    headers = dict(HEADERS)
    headers.update(kwargs.pop("headers", {}) or {})
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = backoff * attempt
                print(f"  [retry {attempt}/{retries}] HTTP {resp.status_code} on {url[:80]}... sleeping {wait:.1f}s")
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                wait = backoff * attempt
                print(f"  [retry {attempt}/{retries}] {type(exc).__name__}: {exc} | sleeping {wait:.1f}s")
                time.sleep(wait)
    raise RuntimeError(f"Failed {method} {url} after {retries} retries: {last_err}")


def _fetch_hf_parquet_urls(dataset_id: str) -> List[str]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    data = _req_with_retry("GET", url, timeout=30).json()
    files = data.get("parquet_files", [])
    train_urls = [f["url"] for f in files if f.get("split") == "train" and f.get("url")]
    return train_urls or [f["url"] for f in files if f.get("url")]


def _download_parquet_df(url: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
    resp = _req_with_retry("GET", url, timeout=180, retries=3)
    buf = io.BytesIO(resp.content)
    return pd.read_parquet(buf, columns=columns)


def _finalize_df(
    df: pd.DataFrame,
    world: str,
    target_max: int,
    priority_col: Optional[str] = None,
) -> pd.DataFrame:
    out = df.copy()
    out["title"] = out["title"].fillna("").astype(str).map(lambda x: _clean_text(x, 220))
    out["description"] = out["description"].fillna("").astype(str).map(lambda x: _clean_text(x, 1200))
    out["search_tags"] = out["search_tags"].fillna("").astype(str).map(lambda x: _clean_text(x, 400))
    label_col = WORLD_LABEL_COL[world]
    out[label_col] = out[label_col].fillna("General").astype(str).map(lambda x: _clean_text(x, 60) or "General")

    out = out[(out["title"].str.len() >= 2) & (out["description"].str.len() >= 20)]
    if priority_col and priority_col in out.columns:
        out = out.sort_values(priority_col, ascending=False, na_position="last")
    out["_norm_t"] = out["title"].map(_norm_title)
    out = out[out["_norm_t"].str.len() >= 2].drop_duplicates(subset=["_norm_t"], keep="first")
    out = out.drop(columns=["_norm_t"])
    if len(out) > target_max:
        out = out.head(target_max)
    out = out.reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 1. AI & Research Papers (arXiv Atom API)
# ---------------------------------------------------------------------------
ARXIV_CAT_MAP = {
    "cs.LG": "Machine Learning",
    "cs.CL": "Natural Language Processing",
    "cs.CV": "Computer Vision",
    "cs.AI": "Artificial Intelligence",
    "cs.RO": "Robotics",
    "cs.NE": "Neural & Evolutionary",
}

AI_ACRONYMS: List[Tuple[str, str]] = [
    ("large language model", "LLM LLMs"),
    ("language model", "LLM NLP"),
    ("natural language", "NLP"),
    ("computer vision", "CV"),
    ("reinforcement learning", "RL"),
    ("generative adversarial", "GAN"),
    ("vision transformer", "ViT"),
    ("retrieval-augmented", "RAG"),
    ("retrieval augmented", "RAG"),
    ("graph neural", "GNN"),
    ("mixture of experts", "MoE"),
    ("convolutional neural", "CNN"),
    ("recurrent neural", "RNN"),
    ("low-rank adaptation", "LoRA"),
    ("diffusion model", "Diffusion"),
    ("chain-of-thought", "CoT"),
    ("transformer", "Attention Transformer"),
]


def _ai_aliases(text: str, topic: str) -> str:
    low = text.lower()
    tags: List[str] = [topic]
    for phrase, alias in AI_ACRONYMS:
        if phrase in low:
            tags.append(alias)
    if topic == "Natural Language Processing":
        tags.append("NLP")
    elif topic == "Computer Vision":
        tags.append("CV")
    elif topic == "Machine Learning":
        tags.append("ML")
    elif topic == "Artificial Intelligence":
        tags.append("AI")
    return " ".join(dict.fromkeys(tags))


def ingest_ai_papers(target_max: int) -> pd.DataFrame:
    print("\n[ai_papers] Fetching from arXiv Atom API...")
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    per_cat = max(480, (target_max // len(ARXIV_CAT_MAP)) + 100)
    rows: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, (cat, label) in enumerate(ARXIV_CAT_MAP.items()):
        if idx > 0:
            time.sleep(3.1)
        url = (
            f"https://export.arxiv.org/api/query?search_query=cat:{cat}"
            f"&start=0&max_results={per_cat}&sortBy=submittedDate&sortOrder=descending"
        )
        print(f"  -> {cat} ({label}), max_results={per_cat}")
        resp = _req_with_retry("GET", url, timeout=60, retries=4, backoff=3.5)
        root = ET.fromstring(resp.content)
        count_cat = 0
        for entry in root.findall("atom:entry", ns):
            raw_id = (entry.findtext("atom:id", "", ns) or "").strip()
            paper_id = raw_id.rsplit("/", 1)[-1]
            if not paper_id or paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)
            title = _clean_text(entry.findtext("atom:title", "", ns), 220)
            summary = _clean_text(entry.findtext("atom:summary", "", ns), 750)
            published = entry.findtext("atom:published", "", ns)
            year = _extract_year(published) or 2025
            authors = [
                _clean_text(a.findtext("atom:name", "", ns), 60)
                for a in entry.findall("atom:author", ns)[:4]
            ]
            authors = [a for a in authors if a]
            author_str = ", ".join(authors)
            aliases = _ai_aliases(f"{title} {summary}", label)
            desc = f"{summary} Topic: {label}. Authors: {author_str}. Tags: {aliases}."
            rows.append(
                {
                    "id": f"arxiv_{paper_id}",
                    "title": title,
                    "description": desc,
                    "topic": label,
                    "year": year,
                    "authors": author_str,
                    "search_tags": f"{aliases} {author_str}",
                }
            )
            count_cat += 1
        print(f"     parsed {count_cat} entries")

    df = pd.DataFrame(rows)
    return _finalize_df(df, "ai_papers", target_max)


# ---------------------------------------------------------------------------
# 2. Anime (AniList GraphQL API, fallback to Jikan v4)
# ---------------------------------------------------------------------------
ANIME_ACRONYMS: List[Tuple[str, str]] = [
    ("attack on titan", "AoT SnK Shingeki no Kyojin"),
    ("shingeki no kyojin", "AoT Attack on Titan"),
    ("fullmetal alchemist", "FMA FMAB"),
    ("jujutsu kaisen", "JJK"),
    ("my hero academia", "MHA BNHA Boku no Hero"),
    ("hunter x hunter", "HxH"),
    ("sword art online", "SAO"),
    ("neon genesis evangelion", "NGE EVA Evangelion"),
    ("jojo's bizarre adventure", "JJBA JoJo"),
    ("dragon ball z", "DBZ"),
    ("demon slayer", "Kimetsu no Yaiba KnY"),
    ("one punch man", "OPM"),
    ("death note", "DN"),
    ("code geass", "CG"),
    ("steins;gate", "Steins Gate SG"),
    ("tokyo ghoul", "TG"),
    ("chainsaw man", "CSM"),
    ("mob psycho", "MP100"),
    ("re:zero", "ReZero Re Zero"),
    ("fate/zero", "Fate"),
    ("fate/stay", "Fate"),
    ("frieren", "Sousou no Frieren"),
]


def _anime_aliases(title_all: str) -> str:
    low = title_all.lower()
    out: List[str] = []
    for phrase, alias in ANIME_ACRONYMS:
        if phrase in low:
            out.append(alias)
    return " ".join(out)


def _ingest_anime_anilist(target_max: int) -> pd.DataFrame:
    query = """
    query ($page: Int, $perPage: Int) {
      Page(page: $page, perPage: $perPage) {
        pageInfo { hasNextPage }
        media(type: ANIME, sort: POPULARITY_DESC, isAdult: false) {
          id
          title { english romaji }
          synonyms
          description(asHtml: false)
          genres
          tags { name rank }
          studios(isMain: true) { nodes { name } }
          seasonYear
          averageScore
          popularity
        }
      }
    }
    """
    rows: List[Dict[str, Any]] = []
    per_page = 50
    max_pages = (target_max // per_page) + 12

    for page in range(1, max_pages + 1):
        resp = _req_with_retry(
            "POST",
            "https://graphql.anilist.co",
            json={"query": query, "variables": {"page": page, "perPage": per_page}},
            timeout=30,
            retries=4,
            backoff=3.0,
        )
        payload = resp.json()
        page_data = payload.get("data", {}).get("Page", {})
        media_list = page_data.get("media", []) or []
        if not media_list:
            break
        for m in media_list:
            t_obj = m.get("title") or {}
            english = _clean_text(t_obj.get("english"), 180)
            romaji = _clean_text(t_obj.get("romaji"), 180)
            title = english or romaji
            if not title:
                continue
            genres = [str(g).strip() for g in (m.get("genres") or []) if str(g).strip()]
            if not genres:
                continue
            primary_genre = genres[0]
            synonyms = [str(s).strip() for s in (m.get("synonyms") or [])[:4] if str(s).strip()]
            tags = [
                str(t.get("name", "")).strip()
                for t in sorted(m.get("tags") or [], key=lambda x: -(x.get("rank") or 0))[:6]
                if t.get("name")
            ]
            studios = [
                str(s.get("name", "")).strip()
                for s in ((m.get("studios") or {}).get("nodes") or [])[:2]
                if s.get("name")
            ]
            studio_str = ", ".join(studios)
            raw_desc = _clean_text(m.get("description"), 650)
            if len(raw_desc) < 20:
                continue
            all_titles = " ".join(filter(None, [english, romaji] + synonyms))
            aliases = _anime_aliases(all_titles)
            search_tags = _clean_text(
                " ".join(filter(None, [romaji if romaji != title else "", " ".join(synonyms), aliases, " ".join(genres), " ".join(tags), studio_str])),
                380,
            )
            desc = (
                f"{raw_desc} Also known as: {romaji}. Genres: {', '.join(genres)}. "
                f"Tags: {', '.join(tags)}. Studio: {studio_str}. {aliases}"
            )
            score = round(float(m["averageScore"]) / 10.0, 2) if m.get("averageScore") else None
            rows.append(
                {
                    "id": f"anilist_{m['id']}",
                    "title": title,
                    "description": desc,
                    "genre": primary_genre,
                    "year": m.get("seasonYear"),
                    "score": score,
                    "studio": studio_str,
                    "search_tags": search_tags,
                    "_pop": int(m.get("popularity") or 0),
                }
            )
        if page % 10 == 0 or len(rows) >= target_max + 200:
            print(f"  -> AniList page {page}: collected {len(rows)} rows")
        if len(rows) >= target_max + 250 or not page_data.get("pageInfo", {}).get("hasNextPage"):
            break
        time.sleep(0.8)

    df = pd.DataFrame(rows)
    out = _finalize_df(df, "anime", target_max, priority_col="_pop")
    return out.drop(columns=["_pop"], errors="ignore")


def ingest_anime(target_max: int) -> pd.DataFrame:
    print("\n[anime] Fetching from AniList GraphQL API...")
    try:
        return _ingest_anime_anilist(target_max)
    except Exception as exc:
        print(f"  [fallback] AniList failed ({exc}); falling back to Jikan v4...")
        rows: List[Dict[str, Any]] = []
        max_pages = (target_max // 25) + 15
        for page in range(1, max_pages + 1):
            resp = _req_with_retry(
                "GET",
                f"https://api.jikan.moe/v4/top/anime?page={page}&limit=25",
                timeout=30,
                retries=4,
                backoff=2.0,
            )
            items = resp.json().get("data") or []
            if not items:
                break
            for item in items:
                title = _clean_text(item.get("title_english") or item.get("title"), 180)
                romaji = _clean_text(item.get("title"), 180)
                genres = [g["name"] for g in (item.get("genres") or []) if g.get("name")]
                if not title or not genres:
                    continue
                synopsis = _clean_text(item.get("synopsis"), 650)
                if len(synopsis) < 20:
                    continue
                studios = [s["name"] for s in (item.get("studios") or []) if s.get("name")]
                studio_str = ", ".join(studios[:2])
                aliases = _anime_aliases(f"{title} {romaji}")
                search_tags = f"{romaji} {aliases} {' '.join(genres)} {studio_str}".strip()
                rows.append(
                    {
                        "id": f"mal_{item.get('mal_id')}",
                        "title": title,
                        "description": f"{synopsis} Genres: {', '.join(genres)}. Studio: {studio_str}. {aliases}",
                        "genre": genres[0],
                        "year": item.get("year"),
                        "score": item.get("score"),
                        "studio": studio_str,
                        "search_tags": search_tags,
                        "_pop": int(item.get("members") or 0),
                    }
                )
            if page % 15 == 0:
                print(f"  -> Jikan page {page}: collected {len(rows)} rows")
            if len(rows) >= target_max + 200:
                break
            time.sleep(0.9)
        df = pd.DataFrame(rows)
        out = _finalize_df(df, "anime", target_max, priority_col="_pop")
        return out.drop(columns=["_pop"], errors="ignore")


# ---------------------------------------------------------------------------
# 3. Books & Philosophy (Open Library Search API)
# ---------------------------------------------------------------------------
BOOK_SUBJECTS: List[Tuple[str, str]] = [
    ("philosophy", "Philosophy"),
    ("science_fiction", "Science Fiction"),
    ("fantasy", "Fantasy"),
    ("history", "History"),
    ("psychology", "Psychology"),
    ("mystery", "Mystery & Thriller"),
    ("biography", "Biography"),
    ("classic_literature", "Classics"),
    ("economics", "Economics"),
    ("popular_science", "Science"),
]

BOOK_ALIASES: List[Tuple[str, str]] = [
    ("lord of the rings", "LOTR Tolkien"),
    ("harry potter", "HP"),
    ("game of thrones", "ASOIAF GoT"),
    ("song of ice and fire", "ASOIAF GoT"),
    ("hitchhiker's guide", "HHGTTG Sci-Fi"),
    ("dune", "Sci-Fi"),
    ("meditations", "Stoicism Stoic Marcus Aurelius"),
    ("letters from a stoic", "Stoicism Seneca"),
    ("enchiridion", "Stoicism Epictetus"),
    ("beyond good and evil", "Nietzsche"),
    ("1984", "Orwell Dystopian"),
]


def _book_aliases(title: str, genre: str) -> str:
    low = title.lower()
    tags = [genre]
    if genre == "Science Fiction":
        tags.append("Sci-Fi SciFi")
    for phrase, alias in BOOK_ALIASES:
        if phrase in low:
            tags.append(alias)
    return " ".join(dict.fromkeys(tags))


def ingest_books(target_max: int) -> pd.DataFrame:
    print("\n[books] Fetching from Open Library Search API...")
    rows: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()
    limit_per_subj = max(360, (target_max // len(BOOK_SUBJECTS)) + 140)

    for subj, label in BOOK_SUBJECTS:
        print(f"  -> subject={subj} ({label}), limit={limit_per_subj}")
        fetched = 0
        for offset in (0, 200):
            batch_lim = min(250, limit_per_subj - offset)
            if batch_lim <= 0:
                break
            url = (
                f"https://openlibrary.org/search.json?subject={subj}&sort=editions"
                f"&limit={batch_lim}&offset={offset}"
                f"&fields=key,title,author_name,first_publish_year,subject,ratings_average,first_sentence,edition_count"
            )
            resp = _req_with_retry("GET", url, timeout=45, retries=3, backoff=2.5)
            docs = resp.json().get("docs") or []
            for d in docs:
                title = _clean_text(d.get("title"), 180)
                if not title or len(title) < 2:
                    continue
                nt = _norm_title(title)
                if nt in seen_titles:
                    continue
                authors = [str(a).strip() for a in (d.get("author_name") or [])[:2] if str(a).strip()]
                if not authors:
                    continue
                author_str = ", ".join(authors)
                subjects = [
                    str(s).strip()
                    for s in (d.get("subject") or [])
                    if isinstance(s, str) and 2 <= len(s) <= 40
                ][:8]
                first_sent = d.get("first_sentence")
                if isinstance(first_sent, list):
                    first_sent = first_sent[0] if first_sent else ""
                elif isinstance(first_sent, dict):
                    first_sent = first_sent.get("value", "")
                sent_str = _clean_text(first_sent, 320)
                if not sent_str and len(subjects) < 2:
                    continue
                seen_titles.add(nt)
                aliases = _book_aliases(f"{title} {author_str}", label)
                subj_str = ", ".join(subjects)
                desc_parts = [f"{title} by {author_str}."]
                if sent_str:
                    desc_parts.append(sent_str)
                desc_parts.append(f"Genre: {label}.")
                if subj_str:
                    desc_parts.append(f"Themes: {subj_str}.")
                desc_parts.append(f"Tags: {aliases}.")
                rating = round(float(d["ratings_average"]), 2) if d.get("ratings_average") else None
                rows.append(
                    {
                        "id": f"ol_{str(d.get('key', '')).rsplit('/', 1)[-1]}",
                        "title": title,
                        "description": " ".join(desc_parts),
                        "genre": label,
                        "year": d.get("first_publish_year"),
                        "rating": rating,
                        "author": author_str,
                        "search_tags": f"{aliases} {author_str} {subj_str}",
                        "_ed": int(d.get("edition_count") or 0),
                    }
                )
                fetched += 1
            time.sleep(0.6)
        print(f"     added {fetched} unique books")

    df = pd.DataFrame(rows)
    out = _finalize_df(df, "books", target_max, priority_col="_ed")
    return out.drop(columns=["_ed"], errors="ignore")


# ---------------------------------------------------------------------------
# 4. Cinema (HuggingFace AiresPucrs/tmdb-5000-movies Parquet)
# ---------------------------------------------------------------------------
CINEMA_ALIASES: List[Tuple[str, str]] = [
    ("lord of the rings", "LOTR Tolkien"),
    ("spider-man", "Spiderman MCU Marvel"),
    ("avengers", "MCU Marvel"),
    ("iron man", "MCU Marvel"),
    ("captain america", "MCU Marvel"),
    ("guardians of the galaxy", "MCU Marvel"),
    ("star wars", "StarWars Sci-Fi"),
    ("dark knight", "Batman DC Christopher Nolan"),
    ("batman", "DC"),
    ("superman", "DC"),
    ("harry potter", "HP"),
    ("matrix", "Sci-Fi"),
    ("inception", "Christopher Nolan Sci-Fi mind-bending dream"),
    ("interstellar", "Christopher Nolan Sci-Fi space time"),
]


def _cinema_aliases(title: str, genres: List[str], director: str) -> str:
    low = f"{title} {director}".lower()
    tags = list(genres)
    if "Science Fiction" in genres:
        tags.append("Sci-Fi SciFi")
    for phrase, alias in CINEMA_ALIASES:
        if phrase in low:
            tags.append(alias)
    return " ".join(dict.fromkeys(tags))


def ingest_cinema(target_max: int) -> pd.DataFrame:
    print("\n[cinema] Fetching AiresPucrs/tmdb-5000-movies Parquet from HuggingFace...")
    urls = _fetch_hf_parquet_urls("AiresPucrs/tmdb-5000-movies")
    frames = [_download_parquet_df(u) for u in urls]
    raw = pd.concat(frames, ignore_index=True)
    print(f"  -> Loaded {len(raw)} raw TMDB rows | columns={list(raw.columns)}")

    if "vote_count" in raw.columns:
        raw["vote_count"] = pd.to_numeric(raw["vote_count"], errors="coerce").fillna(0)
        raw = raw[raw["vote_count"] >= 15]
    if "popularity" in raw.columns:
        raw["_score"] = pd.to_numeric(raw["popularity"], errors="coerce").fillna(0) + (
            pd.to_numeric(raw.get("vote_count", 0), errors="coerce").fillna(0) * 0.01
        )
    else:
        raw["_score"] = 0.0

    raw = raw.sort_values("_score", ascending=False)
    rows: List[Dict[str, Any]] = []
    for _, r in raw.iterrows():
        title = _clean_text(r.get("title"), 180)
        overview = _clean_text(r.get("overview"), 650)
        genres = _parse_listish(r.get("genres"))
        if not title or len(overview) < 20 or not genres:
            continue
        tagline = _clean_text(r.get("tagline"), 180)
        keywords = _parse_listish(r.get("keywords"))[:8]
        # Extract director from crew if present
        director = ""
        crew_raw = r.get("crew")
        if crew_raw is not None:
            try:
                crew_obj = json.loads(crew_raw) if isinstance(crew_raw, str) else crew_raw
                if hasattr(crew_obj, "tolist"):
                    crew_obj = crew_obj.tolist()
                if isinstance(crew_obj, list):
                    for member in crew_obj:
                        if isinstance(member, dict) and str(member.get("job", "")).lower() == "director":
                            director = str(member.get("name", "")).strip()
                            break
            except Exception:
                pass
        cast_names: List[str] = []
        cast_raw = r.get("cast")
        if cast_raw is not None:
            try:
                cast_obj = json.loads(cast_raw) if isinstance(cast_raw, str) else cast_raw
                if hasattr(cast_obj, "tolist"):
                    cast_obj = cast_obj.tolist()
                if isinstance(cast_obj, list):
                    for member in cast_obj[:4]:
                        if isinstance(member, dict) and member.get("name"):
                            cast_names.append(str(member["name"]).strip())
            except Exception:
                pass

        aliases = _cinema_aliases(title, genres, director)
        desc_parts = [overview]
        if tagline:
            desc_parts.append(tagline)
        desc_parts.append(f"Genres: {', '.join(genres)}.")
        if keywords:
            desc_parts.append(f"Keywords: {', '.join(keywords)}.")
        if director:
            desc_parts.append(f"Director: {director}.")
        if cast_names:
            desc_parts.append(f"Cast: {', '.join(cast_names)}.")
        desc_parts.append(f"Tags: {aliases}.")

        rating = None
        if "vote_average" in r and pd.notna(r["vote_average"]):
            rating = round(float(r["vote_average"]), 2)
        rows.append(
            {
                "id": f"tmdb_{r.get('id', len(rows) + 1)}",
                "title": title,
                "description": " ".join(desc_parts),
                "genre": genres[0],
                "year": _extract_year(r.get("release_date")),
                "rating": rating,
                "director": director,
                "search_tags": _clean_text(f"{aliases} {director} {' '.join(cast_names)} {' '.join(keywords)}", 380),
                "_score": float(r["_score"]),
            }
        )

    df = pd.DataFrame(rows)
    out = _finalize_df(df, "cinema", target_max, priority_col="_score")
    return out.drop(columns=["_score"], errors="ignore")


# ---------------------------------------------------------------------------
# 5. Video Games (HuggingFace FronkonGames/steam-games-dataset Parquet)
# ---------------------------------------------------------------------------
GAME_ACRONYMS: List[Tuple[str, str]] = [
    ("grand theft auto v", "GTA GTA5 GTAV Grand Theft Auto Rockstar open world crime Los Santos"),
    ("grand theft auto iv", "GTA GTA4 GTAIV Grand Theft Auto Rockstar open world crime"),
    ("grand theft auto", "GTA Rockstar open world crime"),
    ("red dead redemption 2", "RDR RDR2 Rockstar western open world"),
    ("red dead redemption", "RDR Rockstar western open world"),
    ("counter-strike", "CS CSGO CS2 Valve FPS tactical shooter"),
    ("baldur's gate 3", "BG3 CRPG DnD Larian RPG"),
    ("baldur's gate", "BG CRPG RPG"),
    ("elder scrolls", "TES Skyrim Oblivion Morrowind Bethesda RPG open world"),
    ("call of duty", "COD FPS shooter"),
    ("left 4 dead", "L4D L4D2 Valve co-op zombie FPS"),
    ("team fortress", "TF2 Valve FPS hero shooter"),
    ("final fantasy", "FF JRPG RPG"),
    ("metal gear solid", "MGS stealth Kojima"),
    ("dark souls", "DS soulslike FromSoftware RPG"),
    ("elden ring", "soulslike FromSoftware open world RPG"),
    ("sekiro", "soulslike FromSoftware samurai action"),
    ("bloodborne", "soulslike FromSoftware"),
    ("playerunknown's battlegrounds", "PUBG battle royale FPS"),
    ("cyberpunk 2077", "CP2077 CDPR RPG sci-fi open world"),
    ("witcher 3", "TW3 CDPR RPG open world fantasy"),
    ("defense of the ancients", "Dota Dota2 MOBA"),
    ("dota 2", "Dota MOBA"),
    ("rocket league", "RL"),
    ("path of exile", "PoE ARPG"),
    ("world of warcraft", "WoW MMORPG"),
    ("grand strategy", "4X strategy"),
    ("halo", "FPS sci-fi"),
    ("doom", "FPS shooter"),
    ("half-life", "HL HL2 Valve FPS"),
    ("portal", "Valve puzzle"),
    ("stardew valley", "cozy farming sim"),
]

GAME_GENRE_BUCKETS = {
    "Action",
    "Adventure",
    "RPG",
    "Strategy",
    "Simulation",
    "Indie",
    "Sports",
    "Racing",
    "Casual",
    "Massively Multiplayer",
}


def _game_aliases(title: str, genres: List[str], tags: List[str], dev: str) -> str:
    low = f"{title} {' '.join(genres)} {' '.join(tags)} {dev}".lower()
    out: List[str] = list(genres)
    for phrase, alias in GAME_ACRONYMS:
        if phrase in low:
            out.append(alias)
    if "role-playing" in low or "rpg" in low:
        out.append("RPG")
    if "first-person shooter" in low or "fps" in low:
        out.append("FPS")
    if "real-time strategy" in low or "rts" in low:
        out.append("RTS")
    if "massively multiplayer" in low or "mmorpg" in low:
        out.append("MMO MMORPG")
    return " ".join(dict.fromkeys(out))


def _pick_game_genre(genres: List[str], tags: List[str]) -> str:
    # Prefer informative genre over generic "Indie" / "Free to Play"
    for g in genres:
        if g in {"RPG", "Strategy", "Simulation", "Racing", "Sports", "Adventure", "Action"}:
            return g
    for g in genres:
        if g in GAME_GENRE_BUCKETS:
            return g
    if any("rpg" in t.lower() for t in tags):
        return "RPG"
    if any("strategy" in t.lower() for t in tags):
        return "Strategy"
    return genres[0] if genres else "Action"


def ingest_games(target_max: int) -> pd.DataFrame:
    print("\n[games] Fetching FronkonGames/steam-games-dataset Parquet from HuggingFace...")
    urls = _fetch_hf_parquet_urls("FronkonGames/steam-games-dataset")
    needed_cols = [
        "AppID",
        "Name",
        "Release date",
        "About the game",
        "Genres",
        "Tags",
        "Developers",
        "Publishers",
        "Positive",
        "Negative",
    ]
    # Read first shard (or all shards if small) keeping only selected columns
    frames = []
    for u in urls:
        try:
            df_part = _download_parquet_df(u, columns=needed_cols)
        except Exception:
            df_part = _download_parquet_df(u)
        frames.append(df_part)
        if sum(len(f) for f in frames) >= 60000:
            break
    raw = pd.concat(frames, ignore_index=True)
    print(f"  -> Loaded {len(raw)} raw Steam rows")

    col_map = {c.lower(): c for c in raw.columns}
    def get_col(name: str) -> str:
        return col_map.get(name.lower(), name)

    c_id = get_col("AppID")
    c_name = get_col("Name")
    c_date = get_col("Release date")
    c_about = get_col("About the game")
    c_genres = get_col("Genres")
    c_tags = get_col("Tags")
    c_dev = get_col("Developers")
    c_pub = get_col("Publishers")
    c_pos = get_col("Positive")
    c_neg = get_col("Negative")

    pos = pd.to_numeric(raw[c_pos], errors="coerce").fillna(0)
    neg = pd.to_numeric(raw[c_neg], errors="coerce").fillna(0)
    raw["_reviews"] = pos + neg
    raw["_pos_ratio"] = (pos / (pos + neg + 1.0)) * 10.0

    # Keep popular real games with descriptions & genres
    raw = raw[raw[c_name].notna() & raw[c_about].notna() & raw[c_genres].notna()]
    raw = raw.sort_values("_reviews", ascending=False).head(max(target_max * 2, 7000))

    rows: List[Dict[str, Any]] = []
    for _, r in raw.iterrows():
        title = _clean_text(r.get(c_name), 180)
        about = _clean_text(r.get(c_about), 600)
        genres = _parse_listish(r.get(c_genres))
        tags = _parse_listish(r.get(c_tags))[:10]
        devs = _parse_listish(r.get(c_dev))[:2]
        pubs = _parse_listish(r.get(c_pub))[:1]
        if not title or len(about) < 25 or not genres:
            continue
        dev_str = ", ".join(devs)
        pub_str = ", ".join(pubs)
        primary_genre = _pick_game_genre(genres, tags)
        aliases = _game_aliases(title, genres, tags, dev_str)
        search_tags = _clean_text(f"{aliases} {' '.join(tags[:6])} {dev_str} {pub_str}", 380)
        desc = (
            f"{about} Genres: {', '.join(genres)}. Tags: {', '.join(tags[:8])}. "
            f"Developer: {dev_str}. Aliases: {aliases}."
        )
        rows.append(
            {
                "id": f"steam_{r.get(c_id)}",
                "title": title,
                "description": desc,
                "genre": primary_genre,
                "year": _extract_year(r.get(c_date)),
                "rating": round(float(r["_pos_ratio"]), 2),
                "developer": dev_str,
                "search_tags": search_tags,
                "_reviews": float(r["_reviews"]),
            }
        )

    df = pd.DataFrame(rows)
    out = _finalize_df(df, "games", target_max, priority_col="_reviews")
    return out.drop(columns=["_reviews"], errors="ignore")


# ---------------------------------------------------------------------------
# 6. LeetCode & DSA (neenza/leetcode-problems merged_problems.json)
# ---------------------------------------------------------------------------
CORE_LC_TOPICS = {
    "Dynamic Programming",
    "Array",
    "String",
    "Hash Table",
    "Math",
    "Depth-First Search",
    "Breadth-First Search",
    "Tree",
    "Binary Search",
    "Greedy",
    "Two Pointers",
    "Graph",
    "Sorting",
    "Backtracking",
    "Stack",
    "Heap (Priority Queue)",
    "Linked List",
    "Sliding Window",
    "Bit Manipulation",
    "Union Find",
}

LC_ACRONYMS: Dict[str, str] = {
    "Dynamic Programming": "DP memoization tabulation",
    "Breadth-First Search": "BFS queue level order",
    "Depth-First Search": "DFS recursion",
    "Binary Search Tree": "BST",
    "Binary Search": "BS",
    "Union Find": "DSU Disjoint Set",
    "Topological Sort": "DAG Kahn",
    "Linked List": "LL",
    "Sliding Window": "two pointers subarray",
    "Two Pointers": "2 pointers",
    "Heap (Priority Queue)": "PQ min-heap max-heap",
    "Hash Table": "HashMap dictionary",
}


def _pick_lc_topic(topics: List[str]) -> str:
    # Pick the most specific high-signal DSA topic instead of defaulting everything to "Array"
    priority = [
        "Dynamic Programming",
        "Graph",
        "Union Find",
        "Sliding Window",
        "Backtracking",
        "Heap (Priority Queue)",
        "Breadth-First Search",
        "Depth-First Search",
        "Binary Search",
        "Two Pointers",
        "Linked List",
        "Stack",
        "Tree",
        "Bit Manipulation",
        "Greedy",
        "Sorting",
        "Hash Table",
        "Math",
        "String",
        "Array",
    ]
    topic_set = set(topics)
    for t in priority:
        if t in topic_set:
            return t
    return topics[0] if topics else "Array"


def _lc_aliases(title: str, topics: List[str]) -> str:
    tags = list(topics)
    low = title.lower()
    for t in topics:
        if t in LC_ACRONYMS:
            tags.append(LC_ACRONYMS[t])
    if "lru" in low:
        tags.append("LRU cache Least Recently Used")
    if "lca" in low or "lowest common ancestor" in low:
        tags.append("LCA")
    if "shortest path" in low or "dijkstra" in low:
        tags.append("Dijkstra BFS DAG")
    return " ".join(dict.fromkeys(tags))


def ingest_leetcode(target_max: int) -> pd.DataFrame:
    print("\n[leetcode] Fetching neenza/leetcode-problems merged_problems.json...")
    url = "https://raw.githubusercontent.com/neenza/leetcode-problems/master/merged_problems.json"
    resp = _req_with_retry("GET", url, timeout=90, retries=3)
    raw = resp.json()
    questions = raw.get("questions", raw) if isinstance(raw, dict) else raw
    print(f"  -> Loaded {len(questions)} raw LeetCode problems")

    rows: List[Dict[str, Any]] = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        title = _clean_text(q.get("title"), 180)
        desc_raw = _clean_text(q.get("description"), 700)
        topics = [str(t).strip() for t in (q.get("topics") or []) if str(t).strip()]
        diff = _clean_text(q.get("difficulty") or "Medium", 20)
        if not title or len(desc_raw) < 20 or not topics:
            continue
        fid = str(q.get("frontend_id") or q.get("problem_id") or len(rows) + 1)
        primary_topic = _pick_lc_topic(topics)
        aliases = _lc_aliases(title, topics)
        full_desc = f"{desc_raw} Difficulty: {diff}. Topics: {', '.join(topics)}. Tags: {aliases}."
        rows.append(
            {
                "id": f"lc_{fid}",
                "title": title,
                "description": full_desc,
                "difficulty": diff,
                "topic": primary_topic,
                "search_tags": _clean_text(f"{fid} {diff} {aliases}", 360),
                "_fid": int(fid) if fid.isdigit() else 999999,
            }
        )

    df = pd.DataFrame(rows).sort_values("_fid", ascending=True)
    out = _finalize_df(df, "leetcode", target_max)
    return out.drop(columns=["_fid"], errors="ignore")


INGESTORS: Dict[str, Callable[[int], pd.DataFrame]] = {
    "ai_papers": ingest_ai_papers,
    "anime": ingest_anime,
    "books": ingest_books,
    "cinema": ingest_cinema,
    "games": ingest_games,
    "leetcode": ingest_leetcode,
}


def _ingest_from_raw_csv(world: str, raw_csv: Path, target_max: int) -> pd.DataFrame:
    print(f"\n[{world}] Loading local raw CSV: {raw_csv}")
    df = pd.read_csv(raw_csv)
    label_col = WORLD_LABEL_COL[world]
    if "search_tags" not in df.columns:
        df["search_tags"] = df.get(label_col, "")
    if "id" not in df.columns:
        df["id"] = [f"{world}_{i:05d}" for i in range(1, len(df) + 1)]
    return _finalize_df(df, world, target_max)


def _spot_check(world: str, df: pd.DataFrame) -> None:
    checks: Dict[str, List[str]] = {
        "games": ["Grand Theft Auto V", "Elden Ring"],
        "cinema": ["Inception", "Interstellar"],
        "leetcode": ["Two Sum"],
    }
    for term in checks.get(world, []):
        hit = df[df["title"].str.contains(term, case=False, na=False)]
        if len(hit) > 0:
            row = hit.iloc[0]
            print(f"  [spot-check OK] '{row['title']}' | tags='{str(row['search_tags'])[:90]}'")
        else:
            print(f"  [spot-check WARN] '{term}' not found in {world}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real, wide datasets (2.5K-4K rows/world).")
    parser.add_argument("--worlds", default="all", help="Comma-separated worlds or 'all'")
    parser.add_argument("--target-min", type=int, default=2500)
    parser.add_argument("--target-max", type=int, default=3400)
    parser.add_argument("--train", action="store_true", help="Run train_brain.py after ingesting each world")
    args = parser.parse_args()

    selected = list(INGESTORS.keys()) if args.worlds.strip().lower() == "all" else [
        w.strip().lower() for w in args.worlds.split(",") if w.strip()
    ]

    summary: List[Tuple[str, int, str]] = []
    for world in selected:
        if world not in INGESTORS:
            raise ValueError(f"Unknown world: {world}. Choices: {list(INGESTORS.keys())}")
        raw_csv = RAW_DIR / f"{world}.csv"
        if raw_csv.is_file():
            df = _ingest_from_raw_csv(world, raw_csv, args.target_max)
            source = "raw_csv"
        else:
            df = INGESTORS[world](args.target_max)
            source = "public_api"

        out_path = OUT_DIR / f"{world}.csv"
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"  -> Saved {len(df)} rows to {out_path}")
        _spot_check(world, df)
        if len(df) < args.target_min:
            print(f"  [WARN] {world} has {len(df)} rows (< target_min {args.target_min})")
        summary.append((world, len(df), source))

        if args.train:
            label_col = WORLD_LABEL_COL[world]
            cmd = [
                sys.executable,
                str(ML_DIR / "train_brain.py"),
                "--world",
                world,
                "--csv",
                str(out_path),
                "--title-col",
                "title",
                "--text-col",
                "description",
                "--label-col",
                label_col,
            ]
            subprocess.run(cmd, check=True)

    print("\n=== INGESTION SUMMARY ===")
    for world, count, src in summary:
        print(f"  {world:<12} | {count:>5} rows | source={src}")


if __name__ == "__main__":
    main()
