"""Pure-NumPy runtime for SubspatiaNet (zero PyTorch, zero scikit-learn, zero fastembed)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

_WORD_RE = re.compile(r"(?u)\b\w\w+\b")
_WS_RE = re.compile(r"\s\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SQRT_2_OVER_PI = 0.7978845608028654  # sqrt(2 / pi)

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "that", "this", "these", "those", "it", "its",
    "not", "no", "into", "about", "over", "after", "before", "under", "between",
    "out", "up", "down", "so", "than", "too", "very", "just", "more", "most", "some",
    "such", "also", "then", "when", "where", "which", "who", "whom", "what", "how",
    "all", "any", "both", "each", "few", "many", "other", "their", "there", "they",
    "them", "his", "her", "our", "your", "you", "we", "he", "she", "via", "using",
    "use", "used", "tags", "genre", "genres", "topic", "author", "authors", "aliases",
})


def explain_match(
    query_text: str,
    node_text: str,
    word_vocab_map: Optional[Dict[str, int]] = None,
    word_idf: Optional[np.ndarray] = None,
    top_n: int = 4,
) -> List[str]:
    """Extract top 3-4 overlapping / distinctive tokens explaining why a node matched."""
    if top_n <= 0 or not node_text:
        return []

    def _idf_weight(tok: str, base: float) -> float:
        if word_vocab_map is not None and word_idf is not None:
            col = word_vocab_map.get(tok)
            if col is not None and col < word_idf.shape[0]:
                return base * float(word_idf[col])
        return base

    q_tokens = [
        t for t in _TOKEN_RE.findall(query_text.lower())
        if len(t) >= 2 and t not in STOPWORDS
    ]
    n_tokens_raw = [
        t for t in _TOKEN_RE.findall(node_text.lower())
        if len(t) >= 2 and t not in STOPWORDS
    ]
    if not n_tokens_raw:
        return []

    n_unique = list(dict.fromkeys(n_tokens_raw))
    q_unique = list(dict.fromkeys(q_tokens))

    scored: List[Tuple[float, str]] = []
    chosen: set[str] = set()

    # Pass 1: exact token overlaps weighted by IDF
    n_set = set(n_unique)
    for qt in q_unique:
        if qt in n_set and qt not in chosen:
            scored.append((_idf_weight(qt, 2.0), qt))
            chosen.add(qt)

    # Pass 2: 4+-char prefix/stem overlaps (e.g. "multi" / "transform" / "quest")
    for qt in q_unique:
        if len(qt) < 4 or qt in chosen:
            continue
        q_pref = qt[:4]
        for nt in n_unique:
            if nt in chosen or len(nt) < 4:
                continue
            if nt.startswith(q_pref) or qt.startswith(nt[:4]):
                scored.append((_idf_weight(nt, 1.15), nt))
                chosen.add(nt)
                break

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    results = [tok for _, tok in scored[:top_n]]

    # Pass 3: backfill up to min(3, top_n) with highest-IDF distinctive node tokens
    target_fill = min(3, top_n)
    if len(results) < target_fill:
        fallback_scored: List[Tuple[float, str]] = []
        for nt in n_unique:
            if nt in chosen or nt.isdigit() or len(nt) < 3:
                continue
            fallback_scored.append((_idf_weight(nt, 1.0), nt))
        fallback_scored.sort(key=lambda pair: (-pair[0], pair[1]))
        for _, tok in fallback_scored:
            results.append(tok)
            if len(results) >= target_fill:
                break

    return results[:top_n]


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    """Exact match to PyTorch `nn.GELU(approximate='tanh')`."""
    return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * (x * x * x))))


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Exact match to PyTorch `nn.LayerNorm` (biased variance over last dim)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.maximum(norms, eps)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _extract_word_ngrams(text: str) -> Counter[str]:
    """Match scikit-learn `TfidfVectorizer(ngram_range=(1,2), token_pattern=r'(?u)\\b\\w\\w+\\b')`."""
    tokens = _WORD_RE.findall(text.lower())
    counts: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        counts[f"{tokens[i]} {tokens[i + 1]}"] += 1
    return counts


def _extract_char_wb_ngrams(text: str) -> Counter[str]:
    """Match scikit-learn `TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5))`."""
    normalized = _WS_RE.sub(" ", text.lower())
    counts: Counter[str] = Counter()
    for word in normalized.split():
        padded = f" {word} "
        w_len = len(padded)
        if w_len < 3:
            continue
        for n in (3, 4, 5):
            if n > w_len:
                continue
            for i in range(w_len - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def vectorize_hybrid_tfidf(
    texts: List[str],
    word_vocab_map: Dict[str, int],
    word_idf: np.ndarray,
    char_vocab_map: Dict[str, int],
    char_idf: np.ndarray,
) -> np.ndarray:
    """Compute exact L2([L2(word_tfidf), L2(char_wb_tfidf)]) feature matrix."""
    n_docs = len(texts)
    w_dim = int(word_idf.shape[0])
    c_dim = int(char_idf.shape[0])
    out = np.zeros((n_docs, w_dim + c_dim), dtype=np.float32)

    for row_idx, raw_text in enumerate(texts):
        text = raw_text or ""

        # Word (1,2)-gram sublinear TF-IDF
        w_counts = _extract_word_ngrams(text)
        if w_dim > 0 and w_counts:
            w_vec = np.zeros(w_dim, dtype=np.float32)
            for term, cnt in w_counts.items():
                col = word_vocab_map.get(term)
                if col is not None:
                    w_vec[col] = (1.0 + math.log(cnt)) * float(word_idf[col])
            w_norm = float(np.linalg.norm(w_vec))
            if w_norm > 0.0:
                out[row_idx, :w_dim] = w_vec / w_norm

        # Char_wb (3,5)-gram sublinear TF-IDF
        c_counts = _extract_char_wb_ngrams(text)
        if c_dim > 0 and c_counts:
            c_vec = np.zeros(c_dim, dtype=np.float32)
            for term, cnt in c_counts.items():
                col = char_vocab_map.get(term)
                if col is not None:
                    c_vec[col] = (1.0 + math.log(cnt)) * float(char_idf[col])
            c_norm = float(np.linalg.norm(c_vec))
            if c_norm > 0.0:
                out[row_idx, w_dim:] = c_vec / c_norm

        total_norm = float(np.linalg.norm(out[row_idx]))
        if total_norm > 1e-12:
            out[row_idx] /= total_norm

    return out


class SubspatiaBrain:
    """Pure-NumPy inference runtime for a trained SubspatiaNet `.npz` checkpoint."""

    def __init__(
        self,
        word_vocab: List[str],
        word_idf: np.ndarray,
        char_vocab: List[str],
        char_idf: np.ndarray,
        fc1_w: np.ndarray,
        fc1_b: np.ndarray,
        ln1_w: np.ndarray,
        ln1_b: np.ndarray,
        fc2_w: np.ndarray,
        fc2_b: np.ndarray,
        ln2_w: np.ndarray,
        ln2_b: np.ndarray,
        m_fc1_w: np.ndarray,
        m_fc1_b: np.ndarray,
        m_fc2_w: np.ndarray,
        m_fc2_b: np.ndarray,
        coord_center: np.ndarray,
        coord_scale: float,
        target_range: float = 10.0,
    ) -> None:
        self.word_vocab_map: Dict[str, int] = {tok: i for i, tok in enumerate(word_vocab)}
        self.word_idf = np.ascontiguousarray(word_idf, dtype=np.float32)
        self.char_vocab_map: Dict[str, int] = {tok: i for i, tok in enumerate(char_vocab)}
        self.char_idf = np.ascontiguousarray(char_idf, dtype=np.float32)

        # Store transposed weights for direct `x @ W.T + b`
        self.fc1_wt = np.ascontiguousarray(fc1_w.T, dtype=np.float32)
        self.fc1_b = np.ascontiguousarray(fc1_b, dtype=np.float32)
        self.ln1_w = np.ascontiguousarray(ln1_w, dtype=np.float32)
        self.ln1_b = np.ascontiguousarray(ln1_b, dtype=np.float32)
        self.fc2_wt = np.ascontiguousarray(fc2_w.T, dtype=np.float32)
        self.fc2_b = np.ascontiguousarray(fc2_b, dtype=np.float32)
        self.ln2_w = np.ascontiguousarray(ln2_w, dtype=np.float32)
        self.ln2_b = np.ascontiguousarray(ln2_b, dtype=np.float32)

        self.m_fc1_wt = np.ascontiguousarray(m_fc1_w.T, dtype=np.float32)
        self.m_fc1_b = np.ascontiguousarray(m_fc1_b, dtype=np.float32)
        self.m_fc2_wt = np.ascontiguousarray(m_fc2_w.T, dtype=np.float32)
        self.m_fc2_b = np.ascontiguousarray(m_fc2_b, dtype=np.float32)

        self.coord_center = np.ascontiguousarray(coord_center, dtype=np.float32)
        self.coord_scale = max(float(coord_scale), 1e-8)
        self.target_range = float(target_range)

    @classmethod
    def load(cls, npz_path: str) -> "SubspatiaBrain":
        """Load pickle-free `subspatia_net.npz` weights & TF-IDF vocabularies."""
        with np.load(npz_path, allow_pickle=False) as data:
            word_vocab = [str(x) for x in data["word_vocab"].tolist()]
            char_vocab = [str(x) for x in data["char_vocab"].tolist()]
            return cls(
                word_vocab=word_vocab,
                word_idf=data["word_idf"],
                char_vocab=char_vocab,
                char_idf=data["char_idf"],
                fc1_w=data["fc1_w"],
                fc1_b=data["fc1_b"],
                ln1_w=data["ln1_w"],
                ln1_b=data["ln1_b"],
                fc2_w=data["fc2_w"],
                fc2_b=data["fc2_b"],
                ln2_w=data["ln2_w"],
                ln2_b=data["ln2_b"],
                m_fc1_w=data["m_fc1_w"],
                m_fc1_b=data["m_fc1_b"],
                m_fc2_w=data["m_fc2_w"],
                m_fc2_b=data["m_fc2_b"],
                coord_center=data["coord_center"],
                coord_scale=float(data["coord_scale"][0]),
                target_range=float(data["target_range"][0]),
            )

    def forward_features(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run pure-NumPy forward pass on pre-vectorized float32 matrix (B, D)."""
        mat = np.asarray(x, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)

        # Encoder: Linear -> LayerNorm -> GELU -> Linear -> LayerNorm -> L2Norm
        h1 = mat @ self.fc1_wt + self.fc1_b
        h1 = _layer_norm(h1, self.ln1_w, self.ln1_b)
        h1 = _gelu_tanh(h1)

        h2 = h1 @ self.fc2_wt + self.fc2_b
        h2 = _layer_norm(h2, self.ln2_w, self.ln2_b)
        emb_128 = _l2_normalize_rows(h2)

        # 3D Manifold Head: Linear(128, 64) -> GELU -> Linear(64, 3)
        m1 = _gelu_tanh(emb_128 @ self.m_fc1_wt + self.m_fc1_b)
        raw_3d = m1 @ self.m_fc2_wt + self.m_fc2_b
        norm_3d = np.clip(
            ((raw_3d - self.coord_center) / self.coord_scale) * self.target_range,
            -self.target_range,
            self.target_range,
        )
        return emb_128, np.ascontiguousarray(norm_3d, dtype=np.float32)

    def encode_batch(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        x = vectorize_hybrid_tfidf(
            texts,
            self.word_vocab_map,
            self.word_idf,
            self.char_vocab_map,
            self.char_idf,
        )
        return self.forward_features(x)

    def encode_text(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        """Encode a single text query into (128D L2-normalized embedding, 3D coordinate)."""
        emb, coords = self.encode_batch([query])
        return emb[0], coords[0]

    def encode_text_checked(self, query: str) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Encode text and detect OOV (zero vocabulary overlap) before LayerNorm/bias."""
        x = vectorize_hybrid_tfidf(
            [query],
            self.word_vocab_map,
            self.word_idf,
            self.char_vocab_map,
            self.char_idf,
        )
        if float(np.linalg.norm(x[0])) < 1e-8:
            emb_dim = int(self.fc2_wt.shape[1])
            return (
                np.zeros(emb_dim, dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                True,
            )
        emb, coords = self.forward_features(x)
        return emb[0], coords[0], False

    def project_embedding_3d(self, emb: np.ndarray) -> np.ndarray:
        """Project any L2-normalized 128D embedding through the trained 3D Manifold Head."""
        vec = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        m1 = _gelu_tanh(vec @ self.m_fc1_wt + self.m_fc1_b)
        raw_3d = m1 @ self.m_fc2_wt + self.m_fc2_b
        norm_3d = np.clip(
            ((raw_3d - self.coord_center) / self.coord_scale) * self.target_range,
            -self.target_range,
            self.target_range,
        )
        return np.ascontiguousarray(norm_3d[0], dtype=np.float32)


class CustomSVDTextEncoder:
    """Lightweight pure-NumPy TF-IDF + SVD encoder for ad-hoc `/upload` CSV worlds.

    Keeps `backend/` 100% free of PyTorch, scikit-learn, and fastembed.
    """

    def __init__(self, max_features: int = 1024, dim: int = 128) -> None:
        self.max_features = int(max_features)
        self.dim = int(dim)
        self.word_vocab_map: Dict[str, int] = {}
        self.word_idf: np.ndarray = np.empty(0, dtype=np.float32)
        self.char_vocab_map: Dict[str, int] = {}
        self.char_idf: np.ndarray = np.empty(0, dtype=np.float32)
        self.proj_v: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.mean_vec: np.ndarray = np.empty(0, dtype=np.float32)

    def _fit_channel(
        self,
        doc_counters: List[Counter[str]],
        cap: int,
    ) -> Tuple[Dict[str, int], np.ndarray]:
        n_docs = len(doc_counters)
        df: Counter[str] = Counter()
        tf_total: Counter[str] = Counter()
        for cnt in doc_counters:
            df.update(cnt.keys())
            tf_total.update(cnt)

        top_terms = [
            term for term, _ in sorted(tf_total.items(), key=lambda p: (-p[1], p[0]))[:cap]
        ]
        vocab_map = {term: i for i, term in enumerate(top_terms)}
        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in top_terms],
            dtype=np.float32,
        )
        return vocab_map, idf

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        half = max(64, self.max_features // 2)
        w_docs = [_extract_word_ngrams(t or "") for t in texts]
        c_docs = [_extract_char_wb_ngrams(t or "") for t in texts]

        self.word_vocab_map, self.word_idf = self._fit_channel(w_docs, half)
        self.char_vocab_map, self.char_idf = self._fit_channel(c_docs, half)

        x = vectorize_hybrid_tfidf(
            texts,
            self.word_vocab_map,
            self.word_idf,
            self.char_vocab_map,
            self.char_idf,
        )
        self.mean_vec = np.mean(x, axis=0, keepdims=True).astype(np.float32)
        centered = x - self.mean_vec

        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        d_eff = min(self.dim, vt.shape[0])
        self.proj_v = np.ascontiguousarray(vt[:d_eff].T, dtype=np.float32)
        emb = centered @ self.proj_v
        return _l2_normalize_rows(emb)

    def encode_text(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        x = vectorize_hybrid_tfidf(
            [query],
            self.word_vocab_map,
            self.word_idf,
            self.char_vocab_map,
            self.char_idf,
        )
        emb = _l2_normalize_rows((x - self.mean_vec) @ self.proj_v)[0]
        coords = emb[:3] * 10.0 if emb.shape[0] >= 3 else np.zeros(3, dtype=np.float32)
        return emb, np.ascontiguousarray(coords, dtype=np.float32)

    def encode_text_checked(self, query: str) -> Tuple[np.ndarray, np.ndarray, bool]:
        x = vectorize_hybrid_tfidf(
            [query],
            self.word_vocab_map,
            self.word_idf,
            self.char_vocab_map,
            self.char_idf,
        )
        if float(np.linalg.norm(x[0])) < 1e-8:
            emb_dim = int(self.proj_v.shape[1]) if self.proj_v.ndim == 2 else self.dim
            return (
                np.zeros(emb_dim, dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                True,
            )
        emb = _l2_normalize_rows((x - self.mean_vec) @ self.proj_v)[0]
        coords = emb[:3] * 10.0 if emb.shape[0] >= 3 else np.zeros(3, dtype=np.float32)
        return emb, np.ascontiguousarray(coords, dtype=np.float32), False

    def project_embedding_3d(self, emb: np.ndarray) -> np.ndarray:
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        if vec.shape[0] >= 3:
            return np.ascontiguousarray(np.clip(vec[:3] * 10.0, -10.0, 10.0), dtype=np.float32)
        return np.zeros(3, dtype=np.float32)
