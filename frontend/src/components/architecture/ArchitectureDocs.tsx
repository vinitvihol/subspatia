"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Brain,
  Compass,
  Cpu,
  Database,
  GitBranch,
} from "lucide-react";
import { WarpedGrid } from "@/components/chrome/WarpedGrid";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Offline PyTorch Training",
    sub: "SubspatiaNet · 70/15/15 Split",
    accent: "#93C5FD",
  },
  {
    step: "02",
    title: "Pure-NumPy .npz Brain",
    sub: "<150 MB RSS · Zero PyTorch",
    accent: "#FF2A4B",
  },
  {
    step: "03",
    title: "60 FPS R3F Universe",
    sub: "Vercel CDN .bin · 1 InstancedMesh",
    accent: "#00E5FF",
  },
  {
    step: "04",
    title: "Daily Live Sync",
    sub: "umap.transform() · Neon PG",
    accent: "#34D399",
  },
];

const SECTIONS = [
  {
    index: "01",
    icon: Brain,
    accent: "#FF2A4B",
    title: "SubspatiaNet — Multi-Task Contrastive & 3D Manifold Net",
    summary:
      "Instead of wrapping a black-box pre-trained model, Subspatia trains a custom neural network from scratch per world with strict zero-leakage 70/15/15 splits.",
    bullets: [
      "Hybrid Word (1,2)-gram + Char_wb (3,5)-gram TF-IDF (4096D) fitted strictly on Train, fed through Linear → LayerNorm → GELU → Dropout(0.3) → Linear → LayerNorm → L2Norm (128D).",
      "Multi-task loss combines Supervised Contrastive InfoNCE (τ=0.07), scale-invariant 3D Manifold distance preservation, and 15%-masked denoising MSE reconstruction.",
      "Verified <1e-5 numerical parity between PyTorch eval() and the pickle-free pure-NumPy SubspatiaBrain runtime (Silhouette jumped 0.19 → 0.96 on held-out Test splits).",
    ],
    code: `L_total = L_contrastive(τ=0.07) + 0.5 · L_manifold_3d + 0.2 · L_recon_mse
PyTorch ↔ Pure-NumPy Parity: max_abs_diff = 1.91e-06 (< 1e-5 PASS)`,
  },
  {
    index: "02",
    icon: Cpu,
    accent: "#00E5FF",
    title: "Custom Pure-NumPy HNSW Graph & CSR Serialization",
    summary:
      "Subspatia implements Malkov & Yashunin's Hierarchical Navigable Small World index directly in NumPy with zero external vector databases.",
    bullets: [
      "Multi-layer skip-list graph (M=16, ef_construction=100, ef_search=50) with diversity-aware Algorithm 4 neighbor pruning and cosine-guided Dijkstra shortest-path traversal.",
      "Contiguous int32 CSR arrays (indptr_L, indices_L) packed into pickle-free .npz archives (~330 KB per 512 nodes).",
      "Ordered hop tracing feeds the progressive Neon Red 3D laser path, while Layer-0 adjacency powers Graph X-Ray edges.",
    ],
    code: `distances = 1.0 - (vectors[unvisited] @ query)   # L2 cosine
visited_hops = dedup_ordered(upper_descent + beam_layer0)
# Layer-0 BFS/Dijkstra powers POST /path & GET /neighbors`,
  },
  {
    index: "03",
    icon: GitBranch,
    accent: "#93C5FD",
    title: "Coordinate-Stable Live Sync (umap.transform)",
    summary:
      "Refitting a projection every night scrambles the entire starfield. Subspatia persists fitted models and scaling parameters to keep galaxies anchored over time.",
    bullets: [
      "Daily GitHub Actions cron (0 2 * * *) runs ml_pipeline/sync_live.py using zero-cost public feeds (Hacker News Top Stories + optional TMDB Now Playing).",
      "New items project via persisted umap_model.transform() using the original center and half-span scale factors, clipped cleanly to [-10, 10]³.",
      "Records land in Neon PostgreSQL with created_at timestamps driving the Time-Travel Slider (All Time ↔ Last 7d) on /explore.",
    ],
    code: `raw_xyz  = umap_model.transform(new_embeddings)
norm_xyz = np.clip(((raw_xyz - center) / scale) * 10.0, -10.0, 10.0)`,
  },
  {
    index: "04",
    icon: Database,
    accent: "#34D399",
    title: "The $0/Month Hybrid Architecture (LRU <150 MB RSS)",
    summary:
      "Six curated worlds plus custom CSV uploads run sustainably on free tiers through strict memory boundaries and static binary CDN streaming.",
    bullets: [
      "Vercel CDN serves compact Float32Array .bin coordinates (<10 KB each) and meta.json so the 60 FPS WebGL canvas paints before the API even wakes up.",
      "FastAPI backend uses an on-demand OrderedDict LRU cache (max 3 worlds in RAM simultaneously) keeping steady-state RSS ~40–85 MB on 512 MB free-tier hosts.",
      "Offline PyTorch training runs locally or in GitHub Actions; production backend contains ZERO torch, ZERO fastembed, and ZERO umap-learn.",
    ],
    code: `Backend Stack: FastAPI + Uvicorn (--workers 1) + NumPy + psycopg2
LRU Cache Cap: 3 worlds active  |  RSS: ~74 MB / 150 MB Target`,
  },
];

export function ArchitectureDocs() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-[#04060D] pt-24 pb-24 px-6">
      <WarpedGrid />

      <div className="relative z-10 mx-auto max-w-5xl">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4 }}
          className="mb-10"
        >
          <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#00E5FF]">
            Technical Whitepaper
          </div>
          <h1 className="mt-2 font-display text-4xl sm:text-6xl font-bold tracking-tight text-white">
            System Architecture
          </h1>
          <p className="mt-3 max-w-2xl text-sm sm:text-base text-slate-300/85 leading-relaxed">
            How Subspatia trains its own neural embedding brain from scratch,
            searches via pure-NumPy HNSW, and streams 6 interactive 3D worlds
            on a strict $0/month stack.
          </p>
        </motion.div>

        {/* Visual Pipeline Flow Diagram — always immediately visible on mount */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.08 }}
          className="liquid-glass mb-10 rounded-3xl p-6"
        >
          <div className="mb-5 font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400">
            End-to-End Pipeline Flow
          </div>
          <div className="grid gap-3 md:grid-cols-4 md:items-stretch">
            {PIPELINE_STEPS.map((item, idx) => (
              <div key={item.step} className="relative flex flex-col">
                <div
                  className="h-full rounded-2xl border bg-[#060914]/90 p-4"
                  style={{ borderColor: `${item.accent}55` }}
                >
                  <div
                    className="font-mono text-[10px] tracking-[0.16em]"
                    style={{ color: item.accent }}
                  >
                    STAGE {item.step}
                  </div>
                  <div className="mt-1.5 font-display text-sm font-semibold text-white">
                    {item.title}
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-slate-400">
                    {item.sub}
                  </div>
                </div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="hidden md:block absolute -right-2.5 top-1/2 z-10 h-4 w-4 -translate-y-1/2 text-[#00E5FF]" />
                )}
              </div>
            ))}
          </div>
        </motion.div>

        {/* Technical Section Cards — mount stagger (never trapped at opacity: 0) */}
        <div className="space-y-6">
          {SECTIONS.map((sec, idx) => (
            <motion.article
              key={sec.index}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, delay: 0.14 + idx * 0.07 }}
              className="liquid-glass rounded-3xl p-6 sm:p-8"
            >
              <div className="flex items-center gap-3">
                <span
                  className="inline-flex h-9 w-9 items-center justify-center rounded-xl border"
                  style={{
                    borderColor: `${sec.accent}55`,
                    backgroundColor: `${sec.accent}1A`,
                  }}
                >
                  <sec.icon className="h-4 w-4" style={{ color: sec.accent }} />
                </span>
                <span
                  className="font-mono text-xs uppercase tracking-[0.2em]"
                  style={{ color: sec.accent }}
                >
                  Section {sec.index}
                </span>
              </div>

              <h2 className="mt-4 font-display text-2xl sm:text-3xl font-bold text-white">
                {sec.title}
              </h2>
              <p className="mt-2.5 text-sm sm:text-base text-slate-300/85 leading-relaxed">
                {sec.summary}
              </p>

              <ul className="mt-5 space-y-2.5 text-sm text-slate-200/85">
                {sec.bullets.map((b) => (
                  <li key={b} className="flex items-start gap-2.5">
                    <span
                      className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: sec.accent }}
                    />
                    <span>{b}</span>
                  </li>
                ))}
              </ul>

              <pre className="mt-5 overflow-x-auto rounded-2xl border border-white/10 bg-[#04060D]/85 p-4 font-mono text-xs text-[#00E5FF]">
                <code>{sec.code}</code>
              </pre>
            </motion.article>
          ))}
        </div>

        {/* Action CTAs */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.45 }}
          className="mt-10 flex flex-wrap items-center gap-4"
        >
          <Link
            href="/explore"
            className="inline-flex items-center gap-2 rounded-full border border-[#FF2A4B]/65 bg-[#FF2A4B]/20 px-6 py-3 font-display text-sm font-semibold text-white shadow-[0_0_28px_rgba(255,42,75,0.35)] hover:bg-[#FF2A4B]/32 transition-all"
          >
            <Compass className="h-4 w-4 text-[#FF2A4B]" />
            Launch 3D Explorer
            <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            href="/benchmarks"
            className="liquid-glass inline-flex items-center gap-2 rounded-full px-6 py-3 font-display text-sm font-semibold text-[#00E5FF] hover:border-[#00E5FF]/50 transition-all"
          >
            <Activity className="h-4 w-4" />
            Inspect Live Benchmarks
          </Link>
        </motion.div>
      </div>
    </main>
  );
}
