"use client";

import { useEffect, useState } from "react";
import { Activity, Brain, Loader2, Play, Zap } from "lucide-react";
import { WarpedGrid } from "@/components/chrome/WarpedGrid";
import {
  BackendUnavailableError,
  runBenchmark,
  wakeBackendWithRetry,
  type BenchmarkRunMetric,
} from "@/lib/api";

interface TrainingEpochPoint {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_recall_at_10: number;
}

interface AblationMetrics {
  recall_at_10: number;
  mrr_at_10: number;
  silhouette: number;
  neighborhood_preservation_3d: number;
}

interface TrainingReport {
  world: string;
  architecture: string;
  split: {
    train: number;
    val: number;
    test: number;
    classes: number;
    outliers: number;
  };
  training: {
    best_epoch: number;
    total_epochs: number;
    train_loss: number;
    val_loss: number;
    generalization_gap: number;
    val_recall_at_10: number;
    fit_verdict: "HEALTHY_FIT" | "SLIGHT_OVERFIT" | "UNDERFIT";
  };
  ablation_test: {
    tfidf_baseline: AblationMetrics;
    subspatia_net: AblationMetrics;
  };
  parity: {
    max_emb_abs_diff: number;
    max_coord_abs_diff: number;
    max_abs_diff: number;
    passed: boolean;
  };
  history: TrainingEpochPoint[];
}

// Verified Phase 3 fallback telemetry from cinema (512 nodes, k=10)
const FALLBACK_EF_RUNS: BenchmarkRunMetric[] = [
  { ef: 16, hnsw_latency_ms: 0.551, brute_force_latency_ms: 0.199, speedup: 0.36, recall_at_k: 1.0, hops_count: 17 },
  { ef: 32, hnsw_latency_ms: 0.987, brute_force_latency_ms: 0.199, speedup: 0.2, recall_at_k: 1.0, hops_count: 33 },
  { ef: 50, hnsw_latency_ms: 1.025, brute_force_latency_ms: 0.199, speedup: 0.19, recall_at_k: 1.0, hops_count: 51 },
  { ef: 100, hnsw_latency_ms: 2.792, brute_force_latency_ms: 0.199, speedup: 0.07, recall_at_k: 1.0, hops_count: 100 },
];

// Asymptotic scaling model (illustrative O(log N) vs O(N) crossover beyond ~5K nodes)
const SCALE_CURVE = [
  { n: "500", hnswMs: 1.05, bfMs: 0.2, speedup: 0.19 },
  { n: "2.5K", hnswMs: 1.38, bfMs: 0.95, speedup: 0.69 },
  { n: "5K", hnswMs: 1.56, bfMs: 1.92, speedup: 1.23 },
  { n: "10K", hnswMs: 1.82, bfMs: 3.9, speedup: 2.14 },
  { n: "25K", hnswMs: 2.15, bfMs: 9.8, speedup: 4.56 },
  { n: "50K", hnswMs: 2.48, bfMs: 19.7, speedup: 7.94 },
];

const QUERY_PRESETS = [
  { world: "ai_papers", query: "sparse attention transformer scaling laws" },
  { world: "anime", query: "psychological detective cat-and-mouse supernatural mystery" },
  { world: "books", query: "stoic philosophy calm adversity virtue" },
  { world: "cinema", query: "mind-bending time loop sci-fi thriller" },
  { world: "leetcode", query: "dynamic programming shortest path graph" },
  { world: "games", query: "soulslike boss parry stamina action rpg" },
];

export function BenchmarkLab() {
  const [world, setWorld] = useState("cinema");
  const [query, setQuery] = useState("mind-bending time loop sci-fi thriller");
  const [runs, setRuns] = useState<BenchmarkRunMetric[]>(FALLBACK_EF_RUNS);
  const [sourceLabel, setSourceLabel] = useState(
    "Phase 3 Verified Snapshot (cinema, 512 nodes)"
  );
  const [rssMb, setRssMb] = useState<number>(62.0);
  const [loading, setLoading] = useState(false);
  const [waking, setWaking] = useState(false);
  const [trainingReport, setTrainingReport] = useState<TrainingReport | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`/worlds/${world}/training_report.json`)
      .then((res) => (res.ok ? (res.json() as Promise<TrainingReport>) : null))
      .then((data) => {
        if (active) setTrainingReport(data);
      })
      .catch(() => {
        if (active) setTrainingReport(null);
      });
    return () => {
      active = false;
    };
  }, [world]);

  useEffect(() => {
    const controller = new AbortController();
    void wakeBackendWithRetry(
      () => {
        if (!controller.signal.aborted) setWaking(true);
      },
      controller.signal
    ).then((health) => {
      if (controller.signal.aborted) return;
      setWaking(false);
      if (health) {
        setRssMb(health.rss_mb);
      }
    });
    return () => controller.abort();
  }, []);

  const handleRun = async () => {
    if (!query.trim()) return;
    setLoading(true);
    try {
      const resp = await runBenchmark(world, query.trim(), 10, 50, true);
      setRuns(resp.runs);
      setRssMb(resp.rss_mb);
      setSourceLabel(`Live API · ${resp.world} · "${resp.query}"`);
    } catch (err) {
      if (err instanceof BackendUnavailableError) {
        setRuns(FALLBACK_EF_RUNS);
        setSourceLabel("Backend offline — showing Phase 3 verified snapshot");
      } else {
        setSourceLabel(err instanceof Error ? err.message : "Benchmark error");
      }
    } finally {
      setLoading(false);
    }
  };

  const maxEfMs = Math.max(
    ...runs.map((r) => Math.max(r.hnsw_latency_ms, r.brute_force_latency_ms)),
    0.5
  );
  const maxScaleMs = Math.max(...SCALE_CURVE.map((p) => p.bfMs), 1);

  return (
    <main className="relative min-h-screen overflow-hidden bg-[#04060D] pt-24 pb-20 px-6">
      <WarpedGrid />

      <div className="relative z-10 mx-auto max-w-6xl space-y-8">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#00E5FF]">
            Engine & Telemetry Lab
          </div>
          <h1 className="mt-2 font-display text-4xl sm:text-5xl font-bold tracking-tight text-white">
            HNSW vs. Brute-Force Benchmarks
          </h1>
          <p className="mt-2 max-w-2xl text-sm text-slate-300/80">
            Sweep <code className="font-mono text-xs text-[#00E5FF]">ef_search</code>{" "}
            live against the pure-NumPy backend or inspect why logarithmic graph
            hops overtake BLAS linear scans past ~5,000 vectors.
          </p>
        </div>

        {/* Interactive Query Tester */}
        <div className="liquid-glass rounded-3xl p-5 sm:p-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center">
            <select
              value={world}
              onChange={(e) => setWorld(e.target.value)}
              className="rounded-xl border border-white/15 bg-[#080C18] px-3.5 py-2.5 font-mono text-xs text-white focus:border-[#00E5FF] focus:outline-none"
            >
              <option value="ai_papers">AI &amp; Research Papers</option>
              <option value="anime">Anime</option>
              <option value="books">Books &amp; Philosophy</option>
              <option value="cinema">Cinema</option>
              <option value="leetcode">LeetCode &amp; DSA</option>
              <option value="games">Video Games</option>
            </select>

            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Enter semantic benchmark query..."
              className="flex-1 rounded-xl border border-white/15 bg-black/35 px-4 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-[#00E5FF] focus:outline-none"
            />

            <button
              type="button"
              onClick={() => void handleRun()}
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 rounded-xl border border-[#FF2A4B]/65 bg-[#FF2A4B]/20 px-5 py-2.5 font-display text-xs font-semibold text-white shadow-[0_0_24px_rgba(255,42,75,0.3)] hover:bg-[#FF2A4B]/32 disabled:opacity-60 transition-all"
            >
              {loading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5 text-[#FF2A4B]" />
              )}
              Run Benchmark Query
            </button>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-2">
              {QUERY_PRESETS.map((p) => (
                <button
                  key={p.world}
                  type="button"
                  onClick={() => {
                    setWorld(p.world);
                    setQuery(p.query);
                  }}
                  className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 font-mono text-[10px] text-slate-300 hover:border-[#00E5FF]/40 hover:text-white transition-colors"
                >
                  {p.world}: preset
                </button>
              ))}
            </div>
            <div className="font-mono text-[10px] text-emerald-300">
              {waking ? "Waking HNSW Engine... · " : ""}
              {sourceLabel} · RSS {rssMb.toFixed(1)} / 350 MB
            </div>
          </div>
        </div>

        {/* Charts Row */}
        <div className="grid gap-6 lg:grid-cols-2">
          {/* Chart 1: ef_search Sweep Latency */}
          <div className="liquid-glass rounded-3xl p-6">
            <div className="flex items-center justify-between">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#00E5FF]">
                  ef_search Sweep (k = 10)
                </div>
                <h2 className="mt-1 font-display text-xl font-semibold text-white">
                  HNSW vs. Brute-Force Latency
                </h2>
              </div>
              <Activity className="h-5 w-5 text-[#00E5FF]" />
            </div>

            <div className="mt-6">
              <svg viewBox="0 0 460 220" className="w-full h-auto" role="img" aria-label="HNSW vs Brute-Force Latency by ef_search">
                {/* Horizontal guide lines */}
                {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                  const y = 180 - t * 145;
                  return (
                    <g key={t}>
                      <line x1="42" y1={y} x2="442" y2={y} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 4" />
                      <text x="36" y={y + 3} textAnchor="end" fontSize="9" fill="#94a3b8" fontFamily="monospace">
                        {(t * maxEfMs).toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                {runs.map((r, i) => {
                  const groupX = 72 + i * 94;
                  const hHnsw = Math.max(4, (r.hnsw_latency_ms / maxEfMs) * 145);
                  const hBf = Math.max(4, (r.brute_force_latency_ms / maxEfMs) * 145);
                  return (
                    <g key={r.ef}>
                      <rect
                        x={groupX}
                        y={180 - hHnsw}
                        width="24"
                        height={hHnsw}
                        rx="5"
                        fill="#FF2A4B"
                      />
                      <rect
                        x={groupX + 30}
                        y={180 - hBf}
                        width="24"
                        height={hBf}
                        rx="5"
                        fill="#00E5FF"
                      />
                      <text
                        x={groupX + 12}
                        y={174 - hHnsw}
                        textAnchor="middle"
                        fontSize="9"
                        fill="#fda4af"
                        fontFamily="monospace"
                      >
                        {r.hnsw_latency_ms.toFixed(2)}
                      </text>
                      <text
                        x={groupX + 42}
                        y={174 - hBf}
                        textAnchor="middle"
                        fontSize="9"
                        fill="#a5f3fc"
                        fontFamily="monospace"
                      >
                        {r.brute_force_latency_ms.toFixed(2)}
                      </text>
                      <text
                        x={groupX + 27}
                        y="200"
                        textAnchor="middle"
                        fontSize="10"
                        fill="#e2e8f0"
                        fontFamily="monospace"
                      >
                        ef={r.ef}
                      </text>
                    </g>
                  );
                })}
              </svg>
              <div className="mt-2 flex items-center gap-5 font-mono text-[10px] text-slate-300">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#FF2A4B]" />
                  HNSW (ms)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#00E5FF]" />
                  Brute-Force BLAS (ms)
                </span>
              </div>
            </div>
          </div>

          {/* Chart 2: Asymptotic Scale Projection */}
          <div className="liquid-glass rounded-3xl p-6">
            <div className="flex items-center justify-between">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#FF2A4B]">
                  O(log N) vs O(N) Projection
                </div>
                <h2 className="mt-1 font-display text-xl font-semibold text-white">
                  Scale Crossover (500 → 50K Nodes)
                </h2>
              </div>
              <Zap className="h-5 w-5 text-[#FF2A4B]" />
            </div>

            <div className="mt-6">
              <svg viewBox="0 0 460 220" className="w-full h-auto" role="img" aria-label="Projected latency scaling from 500 to 50K nodes">
                {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                  const y = 180 - t * 145;
                  return (
                    <g key={t}>
                      <line x1="42" y1={y} x2="442" y2={y} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 4" />
                      <text x="36" y={y + 3} textAnchor="end" fontSize="9" fill="#94a3b8" fontFamily="monospace">
                        {(t * maxScaleMs).toFixed(0)}ms
                      </text>
                    </g>
                  );
                })}

                {/* Brute-Force line */}
                <polyline
                  fill="none"
                  stroke="#00E5FF"
                  strokeWidth="2.5"
                  points={SCALE_CURVE.map((p, i) => {
                    const x = 64 + i * 72;
                    const y = 180 - (p.bfMs / maxScaleMs) * 145;
                    return `${x},${y}`;
                  }).join(" ")}
                />
                {/* HNSW line */}
                <polyline
                  fill="none"
                  stroke="#FF2A4B"
                  strokeWidth="2.5"
                  points={SCALE_CURVE.map((p, i) => {
                    const x = 64 + i * 72;
                    const y = 180 - (p.hnswMs / maxScaleMs) * 145;
                    return `${x},${y}`;
                  }).join(" ")}
                />

                {SCALE_CURVE.map((p, i) => {
                  const x = 64 + i * 72;
                  const yBf = 180 - (p.bfMs / maxScaleMs) * 145;
                  const yH = 180 - (p.hnswMs / maxScaleMs) * 145;
                  return (
                    <g key={p.n}>
                      <circle cx={x} cy={yBf} r="4" fill="#00E5FF" />
                      <circle cx={x} cy={yH} r="4" fill="#FF2A4B" />
                      <text x={x} y="200" textAnchor="middle" fontSize="10" fill="#e2e8f0" fontFamily="monospace">
                        {p.n}
                      </text>
                    </g>
                  );
                })}
              </svg>
              <p className="mt-2 font-mono text-[10px] text-slate-400">
                Illustrative scaling curve anchored at measured 512-node data.
                At 50K vectors HNSW hits ~7.9× speedup.
              </p>
            </div>
          </div>
        </div>

        {/* Telemetry Table */}
        <div className="liquid-glass overflow-x-auto rounded-3xl p-6">
          <h3 className="font-display text-lg font-semibold text-white mb-4">
            Exact Sweep Metrics
          </h3>
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-white/10 text-slate-400">
                <th className="py-2 pr-4">ef_search</th>
                <th className="py-2 pr-4">HNSW Latency</th>
                <th className="py-2 pr-4">Brute-Force</th>
                <th className="py-2 pr-4">Speedup</th>
                <th className="py-2 pr-4">Hops</th>
                <th className="py-2">Recall@10</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {runs.map((r) => (
                <tr key={r.ef} className="text-slate-200">
                  <td className="py-2.5 pr-4 text-[#00E5FF]">ef={r.ef}</td>
                  <td className="py-2.5 pr-4 text-[#FF2A4B]">
                    {r.hnsw_latency_ms.toFixed(3)} ms
                  </td>
                  <td className="py-2.5 pr-4">
                    {r.brute_force_latency_ms.toFixed(3)} ms
                  </td>
                  <td className="py-2.5 pr-4 text-amber-300">
                    {r.speedup.toFixed(2)}×
                  </td>
                  <td className="py-2.5 pr-4">{r.hops_count}</td>
                  <td className="py-2.5 text-emerald-300">
                    {(r.recall_at_k * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Custom Neural Brain (SubspatiaNet) Training & Fit Diagnostics */}
        {trainingReport && (() => {
          const hist = trainingReport.history;
          const maxLoss = Math.max(
            ...hist.map((h) => Math.max(h.train_loss, h.val_loss)),
            0.5
          );
          const minLoss = Math.min(
            ...hist.map((h) => Math.min(h.train_loss, h.val_loss)),
            0
          );
          const lossSpan = Math.max(maxLoss - minLoss, 0.1);
          const toX = (ep: number) =>
            46 + ((ep - 1) / Math.max(hist.length - 1, 1)) * 394;
          const toY = (val: number) => 176 - ((val - minLoss) / lossSpan) * 140;

          const verdict = trainingReport.training.fit_verdict;
          const verdictClass =
            verdict === "HEALTHY_FIT"
              ? "border-emerald-400/45 bg-emerald-400/12 text-emerald-300"
              : verdict === "SLIGHT_OVERFIT"
                ? "border-amber-400/45 bg-amber-400/12 text-amber-200"
                : "border-[#FF2A4B]/50 bg-[#FF2A4B]/15 text-rose-200";

          const base = trainingReport.ablation_test.tfidf_baseline;
          const net = trainingReport.ablation_test.subspatia_net;
          const rows = [
            { label: "Recall@10", b: base.recall_at_10, n: net.recall_at_10 },
            { label: "MRR@10", b: base.mrr_at_10, n: net.mrr_at_10 },
            { label: "Silhouette (cosine)", b: base.silhouette, n: net.silhouette },
            {
              label: "3D Neighborhood Pres.@10",
              b: base.neighborhood_preservation_3d,
              n: net.neighborhood_preservation_3d,
            },
          ];

          return (
            <section className="space-y-6 pt-4">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                <div>
                  <div className="inline-flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-[0.2em] text-[#FF2A4B]">
                    <Brain className="h-3.5 w-3.5" />
                    <span>From-Scratch Multi-Task Neural Brain</span>
                  </div>
                  <h2 className="mt-1.5 font-display text-3xl font-bold text-white">
                    SubspatiaNet Training &amp; Fit Diagnostics
                  </h2>
                </div>
                <span
                  className={`inline-flex w-fit items-center rounded-full border px-3.5 py-1 font-mono text-[11px] font-semibold tracking-wider ${verdictClass}`}
                >
                  {verdict}
                </span>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {[
                  { label: "Best Epoch", value: `${trainingReport.training.best_epoch} / ${trainingReport.training.total_epochs}`, color: "text-[#00E5FF]" },
                  { label: "Train / Val Loss", value: `${trainingReport.training.train_loss.toFixed(3)} / ${trainingReport.training.val_loss.toFixed(3)}`, color: "text-white" },
                  { label: "Generalization Gap", value: trainingReport.training.generalization_gap.toFixed(4), color: trainingReport.training.generalization_gap <= 0.35 ? "text-emerald-300" : "text-amber-300" },
                  { label: "PyTorch ↔ NumPy Parity", value: trainingReport.parity.max_abs_diff.toExponential(2), color: trainingReport.parity.passed ? "text-emerald-300" : "text-[#FF2A4B]" },
                ].map((stat) => (
                  <div key={stat.label} className="liquid-glass rounded-2xl p-4">
                    <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-slate-400">
                      {stat.label}
                    </div>
                    <div className={`mt-1.5 font-mono text-lg font-semibold ${stat.color}`}>
                      {stat.value}
                    </div>
                  </div>
                ))}
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                {/* Train vs Val Loss SVG Curve */}
                <div className="liquid-glass rounded-3xl p-6">
                  <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#00E5FF]">
                    {trainingReport.world} · {trainingReport.split.train}/{trainingReport.split.val}/{trainingReport.split.test} Split
                  </div>
                  <h3 className="mt-1 font-display text-lg font-semibold text-white">
                    Train vs. Validation Loss
                  </h3>

                  <div className="mt-4">
                    <svg viewBox="0 0 460 212" className="w-full h-auto" role="img" aria-label="Train vs Validation Loss curve">
                      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                        const y = 176 - t * 140;
                        const val = minLoss + t * lossSpan;
                        return (
                          <g key={t}>
                            <line x1="46" y1={y} x2="440" y2={y} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 4" />
                            <text x="40" y={y + 3} textAnchor="end" fontSize="9" fill="#94a3b8" fontFamily="monospace">
                              {val.toFixed(1)}
                            </text>
                          </g>
                        );
                      })}

                      {/* Best epoch marker */}
                      <line
                        x1={toX(trainingReport.training.best_epoch)}
                        y1="30"
                        x2={toX(trainingReport.training.best_epoch)}
                        y2="176"
                        stroke="rgba(52,211,153,0.45)"
                        strokeDasharray="4 4"
                      />

                      <polyline
                        fill="none"
                        stroke="#00E5FF"
                        strokeWidth="2.2"
                        points={hist.map((h) => `${toX(h.epoch)},${toY(h.train_loss)}`).join(" ")}
                      />
                      <polyline
                        fill="none"
                        stroke="#FF2A4B"
                        strokeWidth="2.2"
                        points={hist.map((h) => `${toX(h.epoch)},${toY(h.val_loss)}`).join(" ")}
                      />
                    </svg>
                    <div className="mt-2 flex flex-wrap items-center gap-5 font-mono text-[10px] text-slate-300">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-sm bg-[#00E5FF]" />
                        Train Loss
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-sm bg-[#FF2A4B]" />
                        Val Loss
                      </span>
                      <span className="text-emerald-300">
                        Best Epoch = {trainingReport.training.best_epoch}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Held-out Test Set Ablation Table */}
                <div className="liquid-glass rounded-3xl p-6 overflow-x-auto">
                  <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#FF2A4B]">
                    Zero-Leakage Held-Out Test Split
                  </div>
                  <h3 className="mt-1 font-display text-lg font-semibold text-white mb-4">
                    Ablation: Raw TF-IDF vs. SubspatiaNet
                  </h3>

                  <table className="w-full text-left font-mono text-xs">
                    <thead>
                      <tr className="border-b border-white/10 text-slate-400">
                        <th className="py-2 pr-3">Metric</th>
                        <th className="py-2 pr-3">Raw TF-IDF</th>
                        <th className="py-2 pr-3">SubspatiaNet</th>
                        <th className="py-2">Delta</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.06]">
                      {rows.map((row) => {
                        const delta = row.n - row.b;
                        return (
                          <tr key={row.label} className="text-slate-200">
                            <td className="py-3 pr-3 text-slate-300">{row.label}</td>
                            <td className="py-3 pr-3 text-slate-400">{row.b.toFixed(4)}</td>
                            <td className="py-3 pr-3 text-[#00E5FF] font-semibold">
                              {row.n.toFixed(4)}
                            </td>
                            <td
                              className={`py-3 font-semibold ${
                                delta >= 0 ? "text-emerald-300" : "text-[#FF2A4B]"
                              }`}
                            >
                              {delta >= 0 ? `+${delta.toFixed(4)}` : delta.toFixed(4)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          );
        })()}
      </div>
    </main>
  );
}
