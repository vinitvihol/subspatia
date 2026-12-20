<div align="center">

# SUBSPATIA

**Interactive 3D Vector Space & Custom Pure-NumPy HNSW Semantic Search Engine**

Built on a strict **$0/month** production stack — zero PyTorch, zero external vector databases, `<350 MB` RAM, and 60 FPS GPU-instanced WebGL.

[![Next.js 15](https://img.shields.io/badge/Next.js-15-04060D?style=flat-square&logo=nextdotjs&logoColor=00E5FF)](https://nextjs.org/)
[![React Three Fiber](https://img.shields.io/badge/React_Three_Fiber-v9-04060D?style=flat-square&logo=threedotjs&logoColor=00E5FF)](https://docs.pmnd.rs/react-three-fiber)
[![FastAPI](https://img.shields.io/badge/FastAPI-ONNX-04060D?style=flat-square&logo=fastapi&logoColor=00E5FF)](https://fastapi.tiangolo.com/)
[![Pure NumPy HNSW](https://img.shields.io/badge/HNSW-Pure_NumPy-04060D?style=flat-square&logo=numpy&logoColor=FF2A4B)](backend/engine/search.py)
[![Neon Postgres](https://img.shields.io/badge/Neon-PostgreSQL-04060D?style=flat-square&logo=postgresql&logoColor=2563EB)](https://neon.tech/)
[![Infra Cost](https://img.shields.io/badge/Cost-$0%2Fmonth-04060D?style=flat-square&color=FF2A4B)](#production-deployment-3-steps-0month)

**[Live Demo → `https://subspatia.vercel.app`](https://subspatia.vercel.app)** · **[Architecture](frontend/src/components/architecture/ArchitectureDocs.tsx)** · **[Benchmarks](frontend/src/components/benchmarks/BenchmarkLab.tsx)**

---

> **[ 45-Second Demo Video / GIF Placeholder — `/explore` UMAP ⇄ PCA Morph + Neon Red 3D HNSW Laser Hop Trace ]**
>
> *Drop your recorded `.gif` or MP4 preview here (`docs/demo.gif`) before publishing.*

</div>

---

## Why Subspatia?

Most semantic search demos hide embeddings behind a black-box API and a flat list of cards. **Subspatia** turns latent space into a navigable 60 FPS universe where you can literally *watch* the HNSW graph jump across semantic clusters in real time:

- **Single `InstancedMesh` WebGL Universe:** All nodes render in **one GPU draw call** with Unreal Bloom (`mipmapBlur`), zero-GC `useFrame` UMAP ⇄ PCA morphing, hover raycasting, and damped camera glides.
- **Custom Pure-NumPy HNSW (`SubspatiaHNSW`):** Hand-implemented Malkov & Yashunin multi-layer graph (`M=16`, `ef_construction=100`, `ef_search=50`) with Algorithm 4 diversity pruning and pickle-free contiguous CSR `.npz` serialization.
- **Animated Neon Red 3D Laser Hops:** Every `POST /search` returns the ordered `visited_hops` traversal trace rendered as a progressive glowing `CatmullRomCurve3` + `TubeGeometry` laser path ending at the #1 match.
- **Coordinate-Stable Living Data:** Daily GitHub Actions ingest live items and project them via persisted **`umap_model.transform()`** — zero galaxy scrambling — paired with a Time-Travel Slider on `/explore`.
- **Custom CSV Studio (`POST /upload`):** Drag-and-drop any CSV (up to 1,500 rows) to embed on-the-fly with ONNX `fastembed`, project with pure-NumPy SVD/PCA, cluster with cosine K-Means++, and launch a live searchable 3D world.

---

## $0/Month Hybrid Architecture

```mermaid
flowchart LR
    ML["Offline ML Pipeline / GitHub Actions<br/>fastembed · UMAP 3D · HDBSCAN · TF-IDF"] -->|"Float32Array .bin + meta.json"| CDN["Vercel CDN<br/>(frontend/public/worlds/*)"]
    ML -->|"umap_model.transform() (Daily Cron)"| DB[("Neon Serverless<br/>PostgreSQL")]
    CDN -->|"<1s binary stream"| UI["Next.js 15 + R3F WebGL<br/>Single InstancedMesh (60 FPS)"]
    UI -->|"POST /search · /benchmark · /upload"| API["FastAPI + ONNX fastembed<br/>Pure-NumPy HNSW (<350 MB RSS)"]
    API -.->|"optional live sync"| DB
```

```text
  [ GitHub Actions (02:00 UTC) ] ──▶ umap_model.transform() ──▶ [ Neon PostgreSQL ]
                                                                          │
  [ Offline ML (ml_pipeline/) ] ──▶ .bin Float32Array ──▶ [ Vercel CDN ] ─┤
                                                                          ▼
  [ Browser (Next.js 15 / R3F) ] ◀── 60 FPS InstancedMesh ── [ /explore ]
               │
               └── POST /search (visited_hops + telemetry) ──▶ [ FastAPI + ONNX + HNSW ]
                                                                (Railway/Render Free Tier)
```

---

## Verified Benchmarks & Memory Footprint

Measured directly against the production FastAPI backend (`backend/indices/`, `BAAI/bge-small-en-v1.5` ONNX quantized, zero `torch`, zero `umap-learn`):

| World | Nodes (`N`) | Clusters | CDN Payload (`.bin` + `meta.json`) | HNSW Index (`.npz`) | `Recall@10` (`ef=50`) | Steady-State RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cinema` | 512 | 9 | `221.0 KB` | `841.9 KB` | **`1.0000`** | `225–231 MB` / `350 MB` |
| `leetcode` | 510 | 11 | `191.7 KB` | `838.6 KB` | **`1.0000`** | *(all 3 worlds + ONNX)* |
| `anime` | 520 | 10 | `221.4 KB` | `855.0 KB` | **`1.0000`** | **119+ MB headroom** |

`ef_search` sweep on `cinema` (`k=10`, `"mind-bending time loop sci-fi thriller"`):

| `ef_search` | HNSW Latency | Brute-Force BLAS | Hops Traversed | `Recall@10` |
| ---: | ---: | ---: | ---: | ---: |
| `16` | `0.551 ms` | `0.199 ms` | `17` | `1.0000` |
| `32` | `0.987 ms` | `0.199 ms` | `33` | `1.0000` |
| `50` | `1.025 ms` | `0.199 ms` | `51` | `1.0000` |
| `100` | `2.792 ms` | `0.199 ms` | `100` | `1.0000` |

> *Note:* At `N ≈ 512`, C-accelerated BLAS dot products outperform Python-loop graph traversal. HNSW crosses over and pulls ahead asymptotically at `N ≥ 5,000–10,000+` vectors as linear scans scale $O(N)$ while graph hops stay $O(\log N)$.

---

## 5-Route Experience

| Route | Purpose |
| :--- | :--- |
| **`/`** | Scroll-driven 420vh editorial showcase with GLSL liquid wave shader, 360° orbiting galaxy, 450 data sparks, and Hyperspace warp CTA |
| **`/explore`** | 60 FPS WebGL universe (`InstancedMesh`), UMAP ⇄ PCA morph, `Ctrl+K` HNSW search + Neon Red 3D laser hops, Time-Travel slider, and Engine Telemetry HUD |
| **`/worlds`** | 3D cylinder carousel with Flashlight Mode + **Custom CSV Studio** (`POST /upload`, max 1,500 rows) |
| **`/benchmarks`** | Live `ef_search` sweep lab, asymptotic `500 → 50K` scaling curve, and real-time backend query tester |
| **`/architecture`** | Interactive technical whitepaper covering HNSW internals, UMAP/HDBSCAN math, `transform()` sync, and the `$0/mo` cloud split |

Global shortcuts: **`Ctrl+K` / `Cmd+K`** (Command Palette on showcase routes; live semantic search on `/explore`), **`R`** (reset camera), **`Esc`** (clear laser & selection).

---

## Quick Start (Local Development)

### 1. Backend API (`<350 MB` ONNX + Pure NumPy)
```bash
python -m venv backend/.venv
backend/.venv/Scripts/activate        # or: source backend/.venv/bin/activate
pip install -r backend/requirements.txt
uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000
```
Health check: `http://localhost:8000/health` (automatically loads bundled `backend/indices/{cinema,leetcode,anime}/hnsw_index.npz`).

### 2. Frontend (Next.js 15 + React Three Fiber)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` (or jump straight to `http://localhost:3000/explore`).

### 3. Offline ML Pipeline (Rebuild or Add Custom 10K+ Worlds)
```bash
python -m venv ml_pipeline/.venv
ml_pipeline/.venv/Scripts/activate    # or: source ml_pipeline/.venv/bin/activate
pip install -r ml_pipeline/requirements.txt

# Generate starter CSVs & build a world
python ml_pipeline/seed_datasets.py
python ml_pipeline/build_world.py --world cinema --csv ml_pipeline/data/cinema.csv --title-col title --text-col description

# Test coordinate-stable live sync without DB writes
python ml_pipeline/sync_live.py --dry-run --world cinema --limit 5
```

---

## Production Deployment (3 Steps, $0/Month)

1. **Database — Neon Serverless PostgreSQL (Free Tier)**
   - Create a project at [neon.tech](https://neon.tech) and run [`backend/schema.sql`](backend/schema.sql) in the SQL Editor.
   - Save the connection string as `DATABASE_URL` (also add it as a GitHub Actions secret for `.github/workflows/sync_live.yml`).
2. **Backend — Railway or Render (Free Tier Docker)**
   - **Render:** Connect the repo and deploy via the included [`render.yaml`](render.yaml) Blueprint (uses `backend/Dockerfile`, single Uvicorn worker, `/health` check).
   - **Railway:** Create a service with root directory `backend/` (auto-detects [`backend/railway.json`](backend/railway.json) and `backend/Dockerfile`).
   - Set `ALLOWED_ORIGINS=https://your-app.vercel.app` and optional `DATABASE_URL`.
3. **Frontend — Vercel (Free Tier)**
   - Import the repo with **Root Directory: `frontend`**.
   - Set `NEXT_PUBLIC_API_URL=https://your-backend-url` and deploy.

---

## Engineering Guardrails

- **Zero PyTorch / Zero `umap-learn` in `backend/`** (strict `<350 MB` runtime RSS ceiling).
- **Single `InstancedMesh` rule** on `/explore` (no per-node React `<mesh>` elements).
- **Visual tokens:** Void `#04060D`, Electric Cyan `#00E5FF`, Cobalt `#2563EB`, Neon Red `#FF2A4B` (strictly for HNSW laser hops, active focus, outliers, and CTA glow).
- **Typography:** `Space Grotesk` · `Outfit` · `JetBrains Mono`.
