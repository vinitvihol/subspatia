# Subspatia — Agent & Engineering Guardrails

Subspatia is an interactive 3D vector space & custom HNSW semantic search engine built on a strict **$0/month** stack.

## Non-Negotiable Architecture Guardrails

- **Frontend (`frontend/`)**
  - Stack: Next.js (App Router, TypeScript, Tailwind CSS), `@react-three/fiber`, `@react-three/drei`, `@react-three/postprocessing`, `framer-motion`.
  - **Single `InstancedMesh` 60 FPS Rule:** All 10,000+ nodes MUST render inside a single Three.js `InstancedMesh`. Never mount individual React `<mesh>` elements per node.
  - **CDN `.bin` Loading:** Pre-computed `Float32Array` 3D coordinates are served statically from `frontend/public/worlds/*.bin` via Vercel CDN for sub-second load times.
- **Backend (`backend/`)**
  - Stack: FastAPI, Uvicorn, NumPy, `fastembed` (`BAAI/bge-small-en-v1.5`, 384D ONNX), `psycopg2-binary`, Pydantic, `python-dotenv`.
  - **Zero PyTorch Rule:** `torch` is strictly forbidden anywhere in `backend/`.
  - **RAM Cap:** Total runtime RSS MUST remain **<350MB** (Railway / Render free tier limit is 512MB).
- **Offline ML Pipeline (`ml_pipeline/`)**
  - Runs locally and via GitHub Actions (`fastembed`, `umap-learn`, `hdbscan`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`, `requests`, `psycopg2-binary`).
  - Daily live sync MUST use persisted `umap_model.transform()` to preserve coordinate stability across updates.
- **Database**
  - Neon PostgreSQL (serverless free tier).

## Visual Identity & Typography

- **Palette:**
  - Void: `#04060D`
  - Electric Cyan: `#00E5FF`
  - Cobalt: `#2563EB`
  - Neon Red: `#FF2A4B` *(strictly reserved for HNSW search laser hops, active focus, outliers, and CTA glow)*
- **Surfaces (Liquid Glass):**
  - `background: rgba(8, 12, 24, 0.55)`
  - `backdrop-filter: blur(16px)`
  - `border: 1px solid rgba(255, 255, 255, 0.08)`
- **Typography:**
  - Display / Headings: `Space Grotesk`
  - Body / UI: `Outfit`
  - Telemetry / Metrics / Code: `JetBrains Mono`

## Route Map (5 Routes)

| Route | Purpose |
| :--- | :--- |
| `/` | Editorial shader landing page |
| `/explore` | 60 FPS 3D universe (`InstancedMesh`, HNSW hop lasers) |
| `/worlds` | 3D cylinder carousel + CSV studio |
| `/benchmarks` | Live HNSW vs Brute-Force benchmark lab |
| `/architecture` | Interactive technical whitepaper |

## Roadmap (Phase 0 → Phase 5)

- **Phase 0 — Foundation & Repo Setup:** Monorepo skeleton, `AGENTS.md`, `.gitignore`, `.env.example`, Python requirements, slim Dockerfile, minimal `/health` FastAPI app, toolchain verification.
- **Phase 1 — Offline ML Pipeline & Worlds Export:** Data ingestion, `fastembed` 384D ONNX embeddings, `umap-learn` 3D reduction (persisted for `.transform()`), `hdbscan` clustering, `.bin` `Float32Array` + metadata export to `frontend/public/worlds/` and Neon PostgreSQL seeding.
- **Phase 2 — Custom HNSW Engine & Backend API:** Pure-NumPy HNSW index in `backend/engine/` with hop-trace instrumentation, brute-force baseline, FastAPI search/neighbors/benchmark/world endpoints verified `<350MB` RSS and zero `torch`.
- **Phase 3 — Frontend Foundation & 60 FPS 3D Universe:** Next.js App Router scaffold, Liquid Glass design tokens & fonts, `/explore` single-`InstancedMesh` renderer loading CDN `.bin` coordinates, interactive search + Neon Red HNSW laser-hop visualization.
- **Phase 4 — Full 5-Route Experience:** Editorial shader landing (`/`), 3D cylinder carousel + CSV studio (`/worlds`), live HNSW vs Brute-Force benchmark lab (`/benchmarks`), interactive technical whitepaper (`/architecture`).
- **Phase 5 — Live Sync, Hardening & $0 Deployment:** GitHub Actions daily sync using `umap_model.transform()`, memory/FPS verification, backend container deploy (Railway/Render free tier), frontend Vercel deploy.
