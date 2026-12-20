"""SubspatiaNet — 100% from-scratch multi-task neural embedding trainer.

Trains a custom PyTorch encoder + 3D manifold head + denoising reconstruction head
strictly on the Train split (zero leakage: 70% Train / 15% Val / 15% Test), runs
anti-overfit discipline (AdamW, CosineAnnealingLR, Dropout, gradient clipping,
Early Stopping), evaluates a held-out Test ablation (Raw TF-IDF vs SubspatiaNet),
verifies <1e-5 numerical parity against the pure-NumPy runtime `SubspatiaBrain`,
and exports `.npz` weights, 128D HNSW index, 3D `.bin` coordinates, and
`training_report.json`.

Usage:
    python train_brain.py --world cinema --csv data/cinema.csv --title-col title --text-col description --label-col genre
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.engine.neural_brain import SubspatiaBrain  # noqa: E402
from backend.engine.search import SubspatiaHNSW  # noqa: E402


def _seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_csv_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    alt = ML_DIR / raw
    if alt.exists():
        return alt.resolve()
    raise FileNotFoundError(f"CSV not found: {raw} (also checked {alt})")


def _normalize_bbox(coords: np.ndarray, target_range: float = 10.0) -> Tuple[np.ndarray, np.ndarray, float]:
    arr = np.asarray(coords, dtype=np.float32)
    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    center = (mins + maxs) / 2.0
    shifted = arr - center
    half_span = max(float(np.max(np.abs(shifted))), 1e-8)
    normalized = np.clip((shifted / half_span) * float(target_range), -target_range, target_range)
    return (
        np.ascontiguousarray(normalized, dtype=np.float32),
        np.ascontiguousarray(center, dtype=np.float32),
        half_span,
    )


def _transform_hybrid_tfidf(
    texts: List[str],
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
) -> np.ndarray:
    w_mat = word_vec.transform(texts).toarray().astype(np.float32, copy=False)
    c_mat = char_vec.transform(texts).toarray().astype(np.float32, copy=False)
    combined = np.hstack([w_mat, c_mat]).astype(np.float32, copy=False)
    norms = np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(combined / norms, dtype=np.float32)


class SubspatiaNet(nn.Module):
    """Multi-task neural embedding + 3D manifold + denoising autoencoder."""

    def __init__(self, input_dim: int, emb_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        # Encoder
        self.fc1 = nn.Linear(input_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.act = nn.GELU(approximate="tanh")
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, emb_dim)
        self.ln2 = nn.LayerNorm(emb_dim)

        # 3D Manifold Head
        self.m_fc1 = nn.Linear(emb_dim, 64)
        self.m_fc2 = nn.Linear(64, 3)

        # Denoising Reconstruction Head
        self.r_fc = nn.Linear(emb_dim, input_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fc1(x)
        h = self.ln1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.ln2(h)
        emb = F.normalize(h, p=2, dim=-1, eps=1e-12)

        m = self.act(self.m_fc1(emb))
        coords_3d = self.m_fc2(m)
        return emb, coords_3d

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb, coords_3d = self.encode(x)
        recon = self.r_fc(emb)
        return emb, coords_3d, recon


def _supcon_loss(emb: torch.Tensor, labels: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Supervised Contrastive / InfoNCE loss using valid class labels (>= 0) as positives."""
    bsz = emb.shape[0]
    if bsz <= 1:
        return emb.new_tensor(0.0)

    sim = (emb @ emb.T) / tau
    self_mask = torch.eye(bsz, dtype=torch.bool, device=emb.device)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    # Positive pairs: same class id (>= 0), excluding self
    valid_label = labels >= 0
    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = same_label & (~self_mask) & valid_label.unsqueeze(1) & valid_label.unsqueeze(0)

    # Denominator sums over all non-self items in the batch (including outlier hard negatives)
    exp_sim = torch.exp(sim) * (~self_mask).float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

    pos_counts = pos_mask.float().sum(dim=1)
    has_pos = pos_counts > 0
    if not torch.any(has_pos):
        return emb.new_tensor(0.0)

    mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[has_pos] / pos_counts[has_pos]
    return -mean_log_prob_pos.mean()


def _manifold_loss(emb: torch.Tensor, coords_3d: torch.Tensor) -> torch.Tensor:
    """Scale-invariant pairwise cosine-to-Euclidean 3D distance preservation loss."""
    bsz = emb.shape[0]
    if bsz <= 2:
        return emb.new_tensor(0.0)

    eye = torch.eye(bsz, dtype=torch.bool, device=emb.device)
    # Cosine distance in embedding space (detached so manifold head aligns to encoder)
    d_emb = torch.clamp(1.0 - (emb.detach() @ emb.detach().T), min=0.0)
    d_3d = torch.cdist(coords_3d, coords_3d, p=2)

    d_emb_valid = d_emb[~eye]
    d_3d_valid = d_3d[~eye]

    d_emb_norm = d_emb_valid / (d_emb_valid.mean() + 1e-6)
    d_3d_norm = d_3d_valid / (d_3d_valid.mean() + 1e-6)

    dist_mse = F.mse_loss(d_3d_norm, d_emb_norm)
    center_reg = 0.01 * coords_3d.pow(2).mean()
    return dist_mse + center_reg


def _batch_loss(
    model: SubspatiaNet,
    xb: torch.Tensor,
    yb: torch.Tensor,
    mask_input: bool = False,
) -> Tuple[torch.Tensor, float, float, float]:
    if mask_input:
        keep_mask = (torch.rand_like(xb) > 0.15).float()
        x_in = xb * keep_mask
    else:
        x_in = xb

    emb, coords_3d, recon = model(x_in)
    l_con = _supcon_loss(emb, yb, tau=0.07)
    l_man = _manifold_loss(emb, coords_3d)
    # Sum-per-sample MSE reconstruction loss (meaningful scale alongside InfoNCE)
    l_rec = ((recon - xb) ** 2).sum(dim=-1).mean()
    total = l_con + 0.5 * l_man + 0.2 * l_rec
    return total, float(l_con.item()), float(l_man.item()), float(l_rec.item())


@torch.no_grad()
def _eval_dataset_loss(
    model: SubspatiaNet,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int = 64,
) -> float:
    """Evaluate average multi-task loss with fixed deterministic batch sizing."""
    model.eval()
    n = x_tensor.shape[0]
    total_loss = 0.0
    total_count = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        if end - start < 4:
            continue
        loss, _, _, _ = _batch_loss(model, x_tensor[start:end], y_tensor[start:end], mask_input=False)
        total_loss += float(loss.item()) * (end - start)
        total_count += end - start
    return total_loss / max(total_count, 1)


def _retrieval_metrics(
    query_vecs: np.ndarray,
    query_labels: np.ndarray,
    gallery_vecs: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 10,
) -> Tuple[float, float]:
    """Compute Recall@K (fraction of top-K sharing label) and MRR@K against Train gallery."""
    valid_q = query_labels >= 0
    if not np.any(valid_q):
        return 0.0, 0.0

    q_v = query_vecs[valid_q]
    q_l = query_labels[valid_q]
    sims = q_v @ gallery_vecs.T

    recalls: List[float] = []
    mrrs: List[float] = []
    k_eff = min(k, gallery_vecs.shape[0])

    for i in range(q_v.shape[0]):
        top_idx = np.argsort(-sims[i])[:k_eff]
        hits = (gallery_labels[top_idx] == q_l[i])
        recalls.append(float(np.mean(hits)))
        hit_pos = np.where(hits)[0]
        mrrs.append(1.0 / float(hit_pos[0] + 1) if hit_pos.size > 0 else 0.0)

    return float(np.mean(recalls)), float(np.mean(mrrs))


def _neighborhood_preservation_3d(high_vecs: np.ndarray, coords_3d: np.ndarray, k: int = 10) -> float:
    """Overlap@K between cosine high-D neighbors and Euclidean 3D neighbors."""
    n = high_vecs.shape[0]
    if n <= k + 1:
        return 1.0
    k_eff = min(k, n - 1)

    sim_hd = high_vecs @ high_vecs.T
    np.fill_diagonal(sim_hd, -np.inf)

    diff = coords_3d[:, None, :] - coords_3d[None, :, :]
    dist_3d = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dist_3d, np.inf)

    overlaps: List[float] = []
    for i in range(n):
        hd_nn = set(np.argsort(-sim_hd[i])[:k_eff].tolist())
        d3_nn = set(np.argsort(dist_3d[i])[:k_eff].tolist())
        overlaps.append(len(hd_nn & d3_nn) / float(k_eff))
    return float(np.mean(overlaps))


def _extract_cluster_labels(texts: List[str], cluster_ids: np.ndarray) -> Dict[int, str]:
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=4000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf = vec.fit_transform(texts)
    terms = vec.get_feature_names_out()

    labels: Dict[int, str] = {}
    for cid in sorted(int(c) for c in np.unique(cluster_ids)):
        if cid == -1:
            labels[-1] = "Outliers / Cross-Genre"
            continue
        mask = cluster_ids == cid
        weights = np.asarray(tfidf[mask].mean(axis=0)).ravel()
        order = np.argsort(-weights)
        chosen: List[str] = []
        used_tokens: set[str] = set()
        for t_idx in order:
            if weights[t_idx] <= 0.0:
                break
            phrase = str(terms[t_idx]).strip()
            parts = phrase.split()
            if any(p in used_tokens for p in parts):
                continue
            chosen.append(phrase.title())
            used_tokens.update(parts)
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


def train_world_brain(
    world: str,
    csv_path: str,
    title_col: str,
    text_col: str,
    label_col: str,
    id_col: str = "id",
    max_epochs: int = 80,
    patience: int = 10,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_csv = _resolve_csv_path(csv_path)
    df = pd.read_csv(resolved_csv)
    n = len(df)
    titles = df[title_col].fillna("").astype(str).tolist()
    descriptions = df[text_col].fillna("").astype(str).tolist()
    raw_labels = df[label_col].fillna("Unknown").astype(str).tolist()
    ids = (
        df[id_col].fillna("").astype(str).tolist()
        if id_col in df.columns
        else [f"{world}_{i:05d}" for i in range(1, n + 1)]
    )
    texts = [f"{t}: {d}" if d else t for t, d in zip(titles, descriptions)]

    # Default larger batch size for 1,500+ row worlds for faster, stronger InfoNCE
    if n >= 1500 and batch_size == 64:
        batch_size = 128

    # Group rare labels (<10 samples) for safe 70/15/15 stratification & assign them class_id = -1
    counts = pd.Series(raw_labels).value_counts()
    main_labels = sorted(lbl for lbl, cnt in counts.items() if cnt >= 10)
    label_to_id = {lbl: idx for idx, lbl in enumerate(main_labels)}
    class_ids = np.array([label_to_id.get(lbl, -1) for lbl in raw_labels], dtype=np.int64)
    strat_labels = np.array([lbl if lbl in label_to_id else "__rare__" for lbl in raw_labels])

    indices = np.arange(n)
    strat_vc = pd.Series(strat_labels).value_counts()
    use_strat1 = strat_labels if int(strat_vc.min()) >= 7 else None
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=use_strat1
    )
    temp_strat = strat_labels[temp_idx]
    temp_vc = pd.Series(temp_strat).value_counts()
    use_strat2 = temp_strat if int(temp_vc.min()) >= 2 else None
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=use_strat2
    )

    train_texts = [texts[i] for i in train_idx]
    print(
        f"\n=== TRAINING SubspatiaNet: {world.upper()} ===\n"
        f"Rows: {n} | Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)} | "
        f"Main classes: {len(main_labels)} | Rare outliers: {int(np.sum(class_ids == -1))} | Device: {device}"
    )

    # Zero-leakage: Fit hybrid Word (1,2) + Char_wb (3,5) TF-IDF ONLY on Train split
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=2048,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
        norm="l2",
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=2048,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    word_vec.fit(train_texts)
    char_vec.fit(train_texts)

    x_train_np = _transform_hybrid_tfidf(train_texts, word_vec, char_vec)
    x_val_np = _transform_hybrid_tfidf([texts[i] for i in val_idx], word_vec, char_vec)
    x_test_np = _transform_hybrid_tfidf([texts[i] for i in test_idx], word_vec, char_vec)
    x_all_np = _transform_hybrid_tfidf(texts, word_vec, char_vec)

    y_train_np = class_ids[train_idx]
    y_val_np = class_ids[val_idx]
    y_test_np = class_ids[test_idx]

    input_dim = int(x_train_np.shape[1])
    print(
        f"[{world}] Hybrid TF-IDF dim={input_dim} "
        f"(word={len(word_vec.vocabulary_)}, char_wb={len(char_vec.vocabulary_)})"
    )

    x_train_t = torch.from_numpy(x_train_np).to(device)
    y_train_t = torch.from_numpy(y_train_np).to(device)
    x_val_t = torch.from_numpy(x_val_np).to(device)
    y_val_t = torch.from_numpy(y_val_np).to(device)
    x_test_t = torch.from_numpy(x_test_np).to(device)

    model = SubspatiaNet(input_dim=input_dim, emb_dim=128, dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-4)

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_train_loss = 0.0
    best_val_recall = 0.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(x_train_t.shape[0], device=device)
        for start in range(0, x_train_t.shape[0], batch_size):
            b_idx = perm[start : start + batch_size]
            if b_idx.shape[0] < 4:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = _batch_loss(model, x_train_t[b_idx], y_train_t[b_idx], mask_input=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        # Matched eval-mode loss on train & val for honest generalization gap
        tr_loss = _eval_dataset_loss(model, x_train_t, y_train_t, batch_size=batch_size)
        va_loss = _eval_dataset_loss(model, x_val_t, y_val_t, batch_size=batch_size)

        with torch.no_grad():
            tr_emb, _ = model.encode(x_train_t)
            va_emb, _ = model.encode(x_val_t)
            va_recall, _ = _retrieval_metrics(
                va_emb.cpu().numpy(), y_val_np, tr_emb.cpu().numpy(), y_train_np, k=10
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "val_recall_at_10": round(va_recall, 4),
            }
        )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_val_recall = va_recall
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{world}] Early stopping at epoch {epoch} (best_epoch={best_epoch}, val_loss={best_val_loss:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()

    gap = best_val_loss - best_train_loss
    if best_val_recall < 0.70:
        verdict = "UNDERFIT"
    elif gap > 0.35:
        verdict = "SLIGHT_OVERFIT"
    else:
        verdict = "HEALTHY_FIT"

    # Held-out Test Set Ablation: Raw TF-IDF Baseline vs Trained SubspatiaNet
    with torch.no_grad():
        tr_emb_t, _ = model.encode(x_train_t)
        te_emb_t, te_3d_t = model.encode(x_test_t)
        all_emb_t, all_3d_t = model.encode(torch.from_numpy(x_all_np).to(device))

    tr_emb_np = tr_emb_t.cpu().numpy()
    te_emb_np = te_emb_t.cpu().numpy()
    te_3d_np = te_3d_t.cpu().numpy()
    all_emb_np = all_emb_t.cpu().numpy().astype(np.float32)
    all_3d_raw = all_3d_t.cpu().numpy().astype(np.float32)

    # Raw TF-IDF baseline metrics on held-out Test split
    tfidf_recall, tfidf_mrr = _retrieval_metrics(x_test_np, y_test_np, x_train_np, y_train_np, k=10)
    valid_te = y_test_np >= 0
    tfidf_sil = float(silhouette_score(x_test_np[valid_te], y_test_np[valid_te], metric="cosine"))
    tfidf_pca3 = PCA(n_components=3, random_state=seed).fit(x_train_np)
    te_tfidf_3d = tfidf_pca3.transform(x_test_np)
    tfidf_np3d = _neighborhood_preservation_3d(x_test_np, te_tfidf_3d, k=10)

    # Trained SubspatiaNet metrics on held-out Test split
    net_recall, net_mrr = _retrieval_metrics(te_emb_np, y_test_np, tr_emb_np, y_train_np, k=10)
    net_sil = float(silhouette_score(te_emb_np[valid_te], y_test_np[valid_te], metric="cosine"))
    net_np3d = _neighborhood_preservation_3d(te_emb_np, te_3d_np, k=10)

    # Normalize full-world 3D neural manifold coordinates & 128D PCA coordinates to [-10, 10]
    neural3d_coords, coord_center, coord_scale = _normalize_bbox(all_3d_raw, target_range=10.0)
    pca_all_raw = PCA(n_components=3, random_state=seed).fit_transform(all_emb_np)
    pca_coords, _, _ = _normalize_bbox(pca_all_raw, target_range=10.0)

    # Export pickle-free pure-NumPy model weights & vocabularies to backend/indices/<world>/subspatia_net.npz
    word_terms = [t for t, _ in sorted(word_vec.vocabulary_.items(), key=lambda p: p[1])]
    char_terms = [t for t, _ in sorted(char_vec.vocabulary_.items(), key=lambda p: p[1])]

    backend_world_dir = REPO_ROOT / "backend" / "indices" / world
    backend_world_dir.mkdir(parents=True, exist_ok=True)
    brain_path = backend_world_dir / "subspatia_net.npz"

    np.savez(
        brain_path,
        word_vocab=np.asarray(word_terms, dtype=str),
        word_idf=np.asarray(word_vec.idf_, dtype=np.float32),
        char_vocab=np.asarray(char_terms, dtype=str),
        char_idf=np.asarray(char_vec.idf_, dtype=np.float32),
        fc1_w=model.fc1.weight.detach().cpu().numpy().astype(np.float32),
        fc1_b=model.fc1.bias.detach().cpu().numpy().astype(np.float32),
        ln1_w=model.ln1.weight.detach().cpu().numpy().astype(np.float32),
        ln1_b=model.ln1.bias.detach().cpu().numpy().astype(np.float32),
        fc2_w=model.fc2.weight.detach().cpu().numpy().astype(np.float32),
        fc2_b=model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        ln2_w=model.ln2.weight.detach().cpu().numpy().astype(np.float32),
        ln2_b=model.ln2.bias.detach().cpu().numpy().astype(np.float32),
        m_fc1_w=model.m_fc1.weight.detach().cpu().numpy().astype(np.float32),
        m_fc1_b=model.m_fc1.bias.detach().cpu().numpy().astype(np.float32),
        m_fc2_w=model.m_fc2.weight.detach().cpu().numpy().astype(np.float32),
        m_fc2_b=model.m_fc2.bias.detach().cpu().numpy().astype(np.float32),
        coord_center=coord_center,
        coord_scale=np.asarray([coord_scale], dtype=np.float32),
        target_range=np.asarray([10.0], dtype=np.float32),
    )

    # Verify strict numerical parity (<1e-5) between PyTorch eval() and Pure-NumPy SubspatiaBrain
    brain = SubspatiaBrain.load(str(brain_path))
    parity_count = min(20, len(test_idx))
    max_emb_diff = 0.0
    max_coord_diff = 0.0
    for j in range(parity_count):
        gi = int(test_idx[j])
        np_emb, np_coord = brain.encode_text(texts[gi])
        emb_diff = float(np.max(np.abs(np_emb - all_emb_np[gi])))
        coord_diff = float(np.max(np.abs(np_coord - neural3d_coords[gi])))
        max_emb_diff = max(max_emb_diff, emb_diff)
        max_coord_diff = max(max_coord_diff, coord_diff)

    max_parity_diff = max(max_emb_diff, max_coord_diff)
    print(
        f"[{world}] Parity check (20 Test items): max_emb_diff={max_emb_diff:.2e}, "
        f"max_coord_diff={max_coord_diff:.2e}"
    )
    assert max_parity_diff < 1e-5, f"Parity check failed: {max_parity_diff} >= 1e-5"

    # Build and save 128D HNSW index
    hnsw = SubspatiaHNSW(M=16, ef_construction=100, ef_search=50)
    hnsw.build(all_emb_np)
    hnsw_backend_path = backend_world_dir / "hnsw_index.npz"
    hnsw.save(str(hnsw_backend_path))

    # Export compact titles + lowercase search blobs for <1ms OOV/alias/substring search in backend
    search_tags_col = (
        df["search_tags"].fillna("").astype(str).tolist()
        if "search_tags" in df.columns
        else [""] * n
    )
    search_blobs = np.asarray(
        [
            f"{titles[i]} | {search_tags_col[i]} | {raw_labels[i]}".lower()[:220]
            for i in range(n)
        ],
        dtype=str,
    )
    titles_backend_path = backend_world_dir / "titles.npz"
    np.savez_compressed(
        titles_backend_path,
        titles=np.asarray(titles, dtype=str),
        search_blobs=search_blobs,
    )

    # Benchmark HNSW vs Brute-Force on 20 held-out test queries
    bench_q_idx = test_idx[: min(20, len(test_idx))]
    hnsw_bench = hnsw.benchmark(all_emb_np[bench_q_idx], k=10, ef=50)

    ml_out_dir = ML_DIR / "outputs" / world
    ml_out_dir.mkdir(parents=True, exist_ok=True)
    hnsw.save(str(ml_out_dir / "hnsw_index.npz"))
    np.save(ml_out_dir / "embeddings.npy", all_emb_np)

    # Cluster 3D neural manifold coordinates with HDBSCAN + TF-IDF auto-labels
    min_cluster_size = max(15, min(90, int(round(n * 0.025))))
    min_samples = max(5, min_cluster_size // 3)
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    cluster_ids = clusterer.fit_predict(neural3d_coords).astype(np.int16)
    cluster_labels = _extract_cluster_labels(texts, cluster_ids)

    public_dir = REPO_ROOT / "frontend" / "public" / "worlds" / world
    public_dir.mkdir(parents=True, exist_ok=True)

    np.asarray(neural3d_coords, dtype="<f4").tofile(public_dir / "umap.bin")
    np.asarray(neural3d_coords, dtype="<f4").tofile(public_dir / "neural3d.bin")
    np.asarray(pca_coords, dtype="<f4").tofile(public_dir / "pca.bin")
    np.asarray(cluster_ids, dtype="<i2").tofile(public_dir / "clusters.bin")

    clusters_meta = []
    for cid in sorted(cluster_labels.keys()):
        mask = cluster_ids == cid
        centroid = np.mean(neural3d_coords[mask], axis=0)
        clusters_meta.append(
            {
                "id": int(cid),
                "label": cluster_labels[cid],
                "count": int(np.sum(mask)),
                "centroid": [round(float(x), 4) for x in centroid.tolist()],
            }
        )

    extra_cols = [c for c in df.columns if c not in {id_col, title_col, "search_tags"}]
    items_meta = []
    for i in range(n):
        row = df.iloc[i]
        meta_dict: Dict[str, Any] = {}
        for col in extra_cols:
            val = _json_safe(row[col])
            if col == text_col and isinstance(val, str) and len(val) > 320:
                val = val[:317].rsplit(" ", 1)[0] + "..."
            meta_dict[col] = val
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
        "encoder": "SubspatiaNet-128D (from scratch)",
        "clusters": clusters_meta,
        "items": items_meta,
    }
    with (public_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, separators=(",", ":"))

    report: Dict[str, Any] = {
        "world": world,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(n),
        "vocab_size": {
            "word_vocab": int(len(word_vec.vocabulary_)),
            "char_vocab": int(len(char_vec.vocabulary_)),
            "total_dim": int(input_dim),
        },
        "architecture": f"Linear({input_dim},256)->LN->GELU->Drop(0.3)->Linear(256,128)->LN->L2 + 3D Head + Recon",
        "split": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "classes": int(len(main_labels)),
            "outliers": int(np.sum(class_ids == -1)),
        },
        "training": {
            "best_epoch": int(best_epoch),
            "total_epochs": int(len(history)),
            "train_loss": round(best_train_loss, 4),
            "val_loss": round(best_val_loss, 4),
            "generalization_gap": round(gap, 4),
            "val_recall_at_10": round(best_val_recall, 4),
            "fit_verdict": verdict,
        },
        "ablation_test": {
            "tfidf_baseline": {
                "recall_at_10": round(tfidf_recall, 4),
                "mrr_at_10": round(tfidf_mrr, 4),
                "silhouette": round(tfidf_sil, 4),
                "neighborhood_preservation_3d": round(tfidf_np3d, 4),
            },
            "subspatia_net": {
                "recall_at_10": round(net_recall, 4),
                "mrr_at_10": round(net_mrr, 4),
                "silhouette": round(net_sil, 4),
                "neighborhood_preservation_3d": round(net_np3d, 4),
            },
        },
        "parity": {
            "max_emb_abs_diff": max_emb_diff,
            "max_coord_abs_diff": max_coord_diff,
            "max_abs_diff": max_parity_diff,
            "passed": bool(max_parity_diff < 1e-5),
        },
        "artifact_sizes_kb": {
            "subspatia_net_npz": round(brain_path.stat().st_size / 1024.0, 1),
            "hnsw_index_npz": round(hnsw_backend_path.stat().st_size / 1024.0, 1),
            "titles_npz": round(titles_backend_path.stat().st_size / 1024.0, 1),
        },
        "hnsw_benchmark": {
            "queries": int(len(bench_q_idx)),
            "k": 10,
            "ef": 50,
            "hnsw_latency_ms": round(float(hnsw_bench["mean_hnsw_ms"]), 3),
            "brute_force_latency_ms": round(float(hnsw_bench["mean_brute_force_ms"]), 3),
            "speedup": round(float(hnsw_bench["speedup"]), 2),
            "recall_at_10": round(float(hnsw_bench["recall_at_k"]), 4),
            "mean_hops": round(float(hnsw_bench["mean_hops"]), 1),
        },
        "history": history,
    }

    with (public_dir / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with (ml_out_dir / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[{world}] Verdict={verdict} | rows={n} | vocab={input_dim} | best_epoch={best_epoch} | "
        f"train_loss={best_train_loss:.4f} | val_loss={best_val_loss:.4f} | gap={gap:.4f}\n"
        f"[{world}] Test Recall@10: TF-IDF={tfidf_recall:.4f} -> SubspatiaNet={net_recall:.4f} | "
        f"MRR@10: {tfidf_mrr:.4f} -> {net_mrr:.4f} | "
        f"Silhouette: {tfidf_sil:.4f} -> {net_sil:.4f} | "
        f"3D NP@10: {tfidf_np3d:.4f} -> {net_np3d:.4f}\n"
        f"[{world}] HNSW Bench (ef=50): {hnsw_bench['mean_hnsw_ms']:.3f}ms vs BF {hnsw_bench['mean_brute_force_ms']:.3f}ms "
        f"({hnsw_bench['speedup']:.2f}x) | Recall@10={hnsw_bench['recall_at_k']:.4f} | hops={hnsw_bench['mean_hops']:.1f}\n"
        f"[{world}] Exported brain={report['artifact_sizes_kb']['subspatia_net_npz']} KB, "
        f"hnsw={report['artifact_sizes_kb']['hnsw_index_npz']} KB, "
        f"titles={report['artifact_sizes_kb']['titles_npz']} KB"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SubspatiaNet from scratch for a world.")
    parser.add_argument("--world", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--title-col", default="title")
    parser.add_argument("--text-col", default="description")
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_world_brain(
        world=args.world,
        csv_path=args.csv,
        title_col=args.title_col,
        text_col=args.text_col,
        label_col=args.label_col,
        id_col=args.id_col,
        max_epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
