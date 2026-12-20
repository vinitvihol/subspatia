"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowRight,
  Cpu,
  GitBranch,
  Layers,
  Orbit,
  Search,
  Sparkles,
  Upload,
} from "lucide-react";
import { ClipReveal, LetterBlurReveal } from "./RevealText";

const LiquidWaveCanvas = dynamic(() => import("./LiquidWaveCanvas"), {
  ssr: false,
});

const MILESTONES = [
  { id: "hero", label: "Origin" },
  { id: "engine", label: "Engine" },
  { id: "math", label: "Math" },
  { id: "living", label: "Living Data" },
] as const;

function LaunchPillCTA({
  label,
  onClick,
  disabled,
}: {
  label: string;
  onClick: () => void;
  disabled: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="group inline-flex items-center gap-3 rounded-full bg-white px-6 py-3 font-display text-sm font-semibold tracking-wide text-[#04060D] shadow-[0_12px_40px_rgba(255,255,255,0.14)] transition-all duration-300 hover:scale-[1.04] hover:shadow-[0_0_32px_rgba(255,42,75,0.45)] disabled:opacity-75"
    >
      <span>{label}</span>
      <span className="flex h-6 w-6 items-center justify-center rounded-full border border-[#04060D]/40 bg-transparent transition-all duration-300 group-hover:border-[#FF2A4B] group-hover:bg-[#FF2A4B]">
        <ArrowRight className="h-3.5 w-3.5 text-[#04060D] transition-all duration-300 group-hover:translate-x-0.5 group-hover:text-white" />
      </span>
    </button>
  );
}

export function LandingShowcase() {
  const router = useRouter();
  const scrollRef = useRef(0);
  const [activeSlide, setActiveSlide] = useState(0);
  const [warping, setWarping] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      const maxScroll = Math.max(
        document.documentElement.scrollHeight - window.innerHeight,
        1
      );
      const progress = Math.max(0, Math.min(1, window.scrollY / maxScroll));
      scrollRef.current = progress;
      const slide = Math.min(3, Math.floor(progress * 3.99));
      setActiveSlide(slide);
    };

    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const handleLaunchExplorer = useCallback(() => {
    if (warping) return;
    setWarping(true);
    window.setTimeout(() => {
      router.push("/explore");
    }, 620);
  }, [warping, router]);

  const scrollToMilestone = (id: string) => {
    const el = document.getElementById(id);
    el?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="relative min-h-[420vh] bg-[#04060D] text-white overflow-x-clip">
      {/* Fixed WebGL Liquid Wave Shader + 360° Galaxy Orbit + 450 Data Sparks */}
      <div className="fixed inset-0 z-0">
        <LiquidWaveCanvas scrollRef={scrollRef} warping={warping} />
      </div>

      {/* Hyperspace tunnel streak overlay on Launch */}
      {warping && (
        <motion.div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-50"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.45, ease: "easeIn" }}
          style={{
            background:
              "radial-gradient(circle at center, rgba(255,42,75,0.22) 0%, rgba(0,229,255,0.12) 32%, rgba(4,6,13,0.92) 78%)",
          }}
        />
      )}

      {/* Fixed 5-line architectural coordinate grid */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-10 mx-auto max-w-7xl px-6"
      >
        <div className="grid h-full w-full grid-cols-4">
          <div className="border-l border-white/[0.08]" />
          <div className="border-l border-white/[0.08]" />
          <div className="border-l border-white/[0.08]" />
          <div className="border-l border-r border-white/[0.08]" />
        </div>
      </div>

      {/* Fixed right-edge 4-dash vertical progress bar */}
      <nav
        aria-label="Section progress"
        className="fixed right-4 sm:right-6 top-1/2 z-30 -translate-y-1/2 flex flex-col items-end gap-3"
      >
        {MILESTONES.map((m, idx) => {
          const active = activeSlide === idx;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => scrollToMilestone(m.id)}
              className="group flex items-center gap-2 focus:outline-none"
            >
              <span
                className={`hidden sm:inline font-mono text-[9px] uppercase tracking-[0.18em] transition-all ${
                  active
                    ? "text-[#00E5FF] opacity-100"
                    : "text-slate-400 opacity-0 group-hover:opacity-100"
                }`}
              >
                {m.label}
              </span>
              <span
                className={`block h-[2px] rounded-full transition-all duration-300 ${
                  active
                    ? idx === 3
                      ? "w-7 bg-[#FF2A4B] shadow-[0_0_12px_rgba(255,42,75,0.9)]"
                      : "w-7 bg-[#00E5FF] shadow-[0_0_12px_rgba(0,229,255,0.9)]"
                    : "w-3 bg-white/30 group-hover:w-5 group-hover:bg-white/70"
                }`}
              />
            </button>
          );
        })}
      </nav>

      {/* Scroll Milestones */}
      <div className="relative z-20 mx-auto max-w-7xl px-6">
        {/* SLIDE 1: HERO */}
        <section
          id="hero"
          className="flex min-h-[105vh] flex-col justify-center pt-20 pb-16"
        >
          <div className="liquid-glass mb-6 inline-flex w-fit items-center gap-2 rounded-full px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-[0.2em] text-[#00E5FF]">
            <Orbit className="h-3.5 w-3.5" />
            <span>3D Vector Space · SubspatiaNet + Pure-NumPy HNSW</span>
          </div>

          <h1 className="font-display text-[clamp(3.2rem,10.5vw,9.2rem)] font-bold leading-[0.9] tracking-[-0.03em] text-white">
            <LetterBlurReveal text="SUBSPATIA" immediate />
          </h1>

          <div className="mt-10 grid gap-8 md:grid-cols-2 max-w-4xl items-end">
            <ClipReveal immediate delay={0.28}>
              <p className="text-sm sm:text-base text-slate-200/90 leading-relaxed">
                Map any dataset into a navigable 3D galaxy of meaning. Powered
                by a custom-trained neural network (
                <code className="font-mono text-xs text-[#00E5FF]">
                  SubspatiaNet
                </code>
                ) and a pure-NumPy HNSW search engine.
              </p>
            </ClipReveal>

            <ClipReveal immediate delay={0.38}>
              <div className="flex flex-col items-start gap-5">
                <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-slate-300/75 leading-relaxed">
                  $0/Month Stack · Zero PyTorch · ~74 MB RSS · 60 FPS Instanced
                  WebGL
                </p>
                <LaunchPillCTA
                  label={warping ? "Engaging Warp..." : "Launch Explorer"}
                  onClick={handleLaunchExplorer}
                  disabled={warping}
                />
              </div>
            </ClipReveal>
          </div>

          {/* 4-Pill "Try It Live" Instant Action Strip */}
          <ClipReveal immediate delay={0.48} className="mt-8">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="mr-1 font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400">
                Try It Live:
              </span>
              {[
                {
                  href: "/explore?world=cinema&demo=search",
                  label: "Search by Meaning",
                  icon: Search,
                  accent: "hover:border-[#FF2A4B]/60 hover:text-white",
                },
                {
                  href: "/explore?world=cinema&demo=blend",
                  label: "Blend 2 Concepts",
                  icon: Sparkles,
                  accent: "hover:border-[#00E5FF]/60 hover:text-white",
                },
                {
                  href: "/explore?world=leetcode&demo=path",
                  label: "Trace Semantic Path",
                  icon: GitBranch,
                  accent: "hover:border-amber-400/60 hover:text-white",
                },
                {
                  href: "/worlds?studio=1",
                  label: "Upload Your Own CSV",
                  icon: Upload,
                  accent: "hover:border-[#93C5FD]/60 hover:text-white",
                },
              ].map((pill) => (
                <Link
                  key={pill.href}
                  href={pill.href}
                  className={`liquid-glass inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 font-mono text-[11px] text-slate-200 transition-all ${pill.accent}`}
                >
                  <pill.icon className="h-3.5 w-3.5 text-[#00E5FF]" />
                  <span>{pill.label}</span>
                </Link>
              ))}
            </div>
          </ClipReveal>
        </section>

        {/* SLIDE 2: THE ENGINE */}
        <section
          id="engine"
          className="flex min-h-[105vh] flex-col justify-center py-20"
        >
          <span className="mb-3 font-mono text-[11px] uppercase tracking-[0.22em] text-[#00E5FF]">
            01 / The Engine
          </span>
          <h2 className="font-display text-4xl sm:text-6xl font-bold tracking-tight text-white max-w-4xl">
            <LetterBlurReveal text="Graph Search in Neon" />
          </h2>

          <div className="mt-10 grid gap-6 md:grid-cols-3">
            {[
              {
                icon: Cpu,
                stat: "Pure NumPy",
                title: "Zero Vector DB Lock-In",
                desc: "Hand-crafted Hierarchical Navigable Small World (M=16, ef=50) serialized into pickle-free CSR .npz archives.",
              },
              {
                icon: Sparkles,
                stat: "1.00 Recall@10",
                title: "Hop-Traced Lasers",
                desc: "Every semantic query returns exact ordered node traversal hops rendered as progressive Neon Red 3D laser paths.",
              },
              {
                icon: Layers,
                stat: "74 MB RSS",
                title: "Strict Free-Tier Cap",
                desc: "Runs our pure-NumPy SubspatiaNet encoder and all 3 HNSW worlds under 75 MB RAM — zero PyTorch, zero ONNX runtime.",
              },
            ].map((card, i) => (
              <ClipReveal key={card.title} delay={i * 0.1}>
                <div className="liquid-glass h-full rounded-2xl p-6">
                  <card.icon className="h-5 w-5 text-[#00E5FF]" />
                  <div className="mt-4 font-mono text-xs uppercase tracking-[0.16em] text-[#FF2A4B]">
                    {card.stat}
                  </div>
                  <h3 className="mt-2 font-display text-xl font-semibold text-white">
                    {card.title}
                  </h3>
                  <p className="mt-2 text-sm text-slate-300/80 leading-relaxed">
                    {card.desc}
                  </p>
                </div>
              </ClipReveal>
            ))}
          </div>
        </section>

        {/* SLIDE 3: THE MATH */}
        <section
          id="math"
          className="flex min-h-[105vh] flex-col justify-center py-20"
        >
          <span className="mb-3 font-mono text-[11px] uppercase tracking-[0.22em] text-[#93C5FD]">
            02 / The Math
          </span>
          <h2 className="font-display text-4xl sm:text-6xl font-bold tracking-tight text-white max-w-4xl">
            <LetterBlurReveal text="384D Manifolds to 3D" />
          </h2>

          <div className="mt-10 grid gap-6 md:grid-cols-2">
            <ClipReveal>
              <div className="liquid-glass rounded-2xl p-7 h-full">
                <div className="font-mono text-[11px] text-[#00E5FF] uppercase tracking-[0.18em]">
                  UMAP ⇄ PCA Dual Projection
                </div>
                <p className="mt-3 text-sm sm:text-base text-slate-200/85 leading-relaxed">
                  Local neighborhoods preserve semantic clusters via cosine UMAP
                  3D while PCA 3D exposes global variance axes. Toggle seamlessly
                  inside WebGL with zero GC churn.
                </p>
                <div className="mt-5 font-mono text-xs text-slate-300 border-t border-white/10 pt-4">
                  p_norm = ((p − center) / half_span) × 10.0 ∈ [-10, 10]³
                </div>
              </div>
            </ClipReveal>

            <ClipReveal delay={0.12}>
              <div className="liquid-glass rounded-2xl p-7 h-full">
                <div className="font-mono text-[11px] text-[#FF2A4B] uppercase tracking-[0.18em]">
                  HDBSCAN + TF-IDF Auto-Labels
                </div>
                <p className="mt-3 text-sm sm:text-base text-slate-200/85 leading-relaxed">
                  Density clustering isolates organic topics and flags true
                  cross-domain outliers as -1. Sublinear TF-IDF bigrams name
                  each galaxy automatically without an LLM call.
                </p>
                <div className="mt-5 font-mono text-xs text-slate-300 border-t border-white/10 pt-4">
                  CDN payload: Float32Array (N×3) + Int16Array (N) ≈ 13 KB / 500
                  nodes
                </div>
              </div>
            </ClipReveal>
          </div>
        </section>

        {/* SLIDE 4: LIVING DATA */}
        <section
          id="living"
          className="flex min-h-[105vh] flex-col justify-center py-20"
        >
          <span className="mb-3 font-mono text-[11px] uppercase tracking-[0.22em] text-[#FF2A4B]">
            03 / Living Data
          </span>
          <h2 className="font-display text-4xl sm:text-6xl font-bold tracking-tight text-white max-w-4xl">
            <LetterBlurReveal text="Stable Worlds That Grow" />
          </h2>

          <div className="mt-8 grid gap-8 md:grid-cols-2 max-w-4xl items-end">
            <ClipReveal>
              <p className="text-sm sm:text-base text-slate-200/85 leading-relaxed">
                Daily GitHub Actions ingest live stories and project them into
                the existing galaxy via persisted{" "}
                <code className="font-mono text-xs text-[#FF2A4B]">
                  umap_model.transform()
                </code>
                —zero scrambling. Or drop any custom CSV in the studio to spin
                up a brand-new interactive universe on demand.
              </p>
            </ClipReveal>

            <ClipReveal delay={0.12}>
              <div className="flex flex-col items-start gap-4">
                <LaunchPillCTA
                  label={warping ? "Engaging Warp..." : "Launch Explorer"}
                  onClick={handleLaunchExplorer}
                  disabled={warping}
                />
                <div className="flex flex-wrap gap-3 font-mono text-[11px] text-slate-300">
                  <Link
                    href="/worlds"
                    className="underline-offset-4 hover:text-[#00E5FF] hover:underline"
                  >
                    /worlds →
                  </Link>
                  <Link
                    href="/benchmarks"
                    className="underline-offset-4 hover:text-[#00E5FF] hover:underline"
                  >
                    /benchmarks →
                  </Link>
                  <Link
                    href="/architecture"
                    className="underline-offset-4 hover:text-[#00E5FF] hover:underline"
                  >
                    /architecture →
                  </Link>
                </div>
              </div>
            </ClipReveal>
          </div>
        </section>
      </div>
    </div>
  );
}
