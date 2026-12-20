"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Layers,
  Plus,
  Sparkles,
} from "lucide-react";
import {
  listCustomWorlds,
  type WorldMeta,
} from "@/lib/worldLoader";
import { CsvUploadModal } from "./CsvUploadModal";

interface WorldCardData {
  slug: string;
  title: string;
  subtitle: string;
  accent: string;
  nodeCount: number;
  clusterCount: number;
  topClusters: string[];
  isCustom?: boolean;
}

// Strict alphabetical order (A -> Z)
const DEFAULT_CARDS: WorldCardData[] = [
  {
    slug: "ai_papers",
    title: "AI & Research Papers",
    subtitle: "Transformers, Diffusion, RL, GNNs, Vector Retrieval & Alignment",
    accent: "#00E5FF",
    nodeCount: 518,
    clusterCount: 9,
    topClusters: ["Attention", "Diffusion", "Vector Search"],
  },
  {
    slug: "anime",
    title: "Anime",
    subtitle: "Mecha, Psychological Mystery, Shonen, Cyberpunk & Isekai",
    accent: "#A78BFA",
    nodeCount: 520,
    clusterCount: 9,
    topClusters: ["Mecha", "Mystery", "Time Travel"],
  },
  {
    slug: "books",
    title: "Books & Philosophy",
    subtitle: "Existentialism, Stoicism, Speculative Fiction & Systems Thinking",
    accent: "#F59E0B",
    nodeCount: 518,
    clusterCount: 9,
    topClusters: ["Philosophy", "Stoicism", "Economics"],
  },
  {
    slug: "cinema",
    title: "Cinema",
    subtitle: "Time-Loop Sci-Fi, Neo-Noir, Heists, Folk Horror & War Epics",
    accent: "#38BDF8",
    nodeCount: 512,
    clusterCount: 9,
    topClusters: ["Sci-Fi Thriller", "Cyberpunk", "Noir"],
  },
  {
    slug: "leetcode",
    title: "LeetCode & DSA",
    subtitle: "Dynamic Programming, Shortest Path Graphs, Trees & Bitmasks",
    accent: "#2563EB",
    nodeCount: 510,
    clusterCount: 10,
    topClusters: ["Dynamic Prog", "Shortest Path", "Trees"],
  },
  {
    slug: "games",
    title: "Video Games",
    subtitle: "Soulslike RPGs, Grand Strategy 4X, Metroidvania & Immersive Sims",
    accent: "#FF2A4B",
    nodeCount: 518,
    clusterCount: 9,
    topClusters: ["Soulslike", "Strategy 4X", "Roguelike"],
  },
];

function shortClusterPill(label: string): string {
  const first = label.split("·")[0]?.trim() || label;
  return first.length > 16 ? `${first.slice(0, 15)}…` : first;
}

function circularDelta(idx: number, active: number, total: number): number {
  let d = idx - active;
  if (d > total / 2) d -= total;
  if (d < -total / 2) d += total;
  return d;
}

export function WorldsGallery() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [cards, setCards] = useState<WorldCardData[]>(DEFAULT_CARDS);
  const [activeIdx, setActiveIdx] = useState(0);
  const [modalOpen, setModalOpen] = useState(false);
  const [spotlight, setSpotlight] = useState({ x: 50, y: 50 });
  const dragStartXRef = useRef<number | null>(null);

  useEffect(() => {
    if (searchParams.get("studio") === "1") {
      setModalOpen(true);
    }
  }, [searchParams]);

  useEffect(() => {
    let active = true;
    const loadMetadata = async () => {
      const updated = await Promise.all(
        DEFAULT_CARDS.map(async (card) => {
          try {
            const res = await fetch(`/worlds/${card.slug}/meta.json`);
            if (!res.ok) return card;
            const meta = (await res.json()) as WorldMeta;
            const nonNoise = meta.clusters
              .filter((c) => c.id >= 0)
              .sort((a, b) => b.count - a.count);
            return {
              ...card,
              nodeCount: meta.count,
              clusterCount: nonNoise.length,
              topClusters:
                nonNoise.length > 0
                  ? nonNoise.slice(0, 3).map((c) => shortClusterPill(c.label))
                  : card.topClusters,
            };
          } catch {
            return card;
          }
        })
      );

      const custom = listCustomWorlds().map<WorldCardData>((w) => ({
        slug: w.id,
        title: w.label,
        subtitle: "Session Custom CSV Vector World",
        accent: "#FF2A4B",
        nodeCount: 0,
        clusterCount: 0,
        topClusters: ["Custom CSV"],
        isCustom: true,
      }));

      const combined = [...updated, ...custom].sort((a, b) =>
        a.title.localeCompare(b.title)
      );

      if (active) {
        setCards(combined);
      }
    };
    void loadMetadata();
    return () => {
      active = false;
    };
  }, []);

  const rotate = (dir: number) => {
    setActiveIdx((prev) => (prev + dir + cards.length) % cards.length);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (modalOpen) return;
      if (e.key === "ArrowLeft") rotate(-1);
      if (e.key === "ArrowRight") rotate(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const count = cards.length;

  return (
    <main
      className="relative min-h-screen overflow-hidden bg-[#04060D] pt-24 pb-20 px-6"
      onPointerMove={(e) => {
        setSpotlight({
          x: (e.clientX / window.innerWidth) * 100,
          y: (e.clientY / window.innerHeight) * 100,
        });
      }}
    >
      {/* Subtle Flashlight radial glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 transition-opacity duration-300"
        style={{
          background: `radial-gradient(520px circle at ${spotlight.x}% ${spotlight.y}%, rgba(0, 229, 255, 0.085), rgba(4, 6, 13, 0) 68%)`,
        }}
      />

      <div className="relative z-10 mx-auto max-w-6xl">
        <div className="flex flex-col gap-6 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#00E5FF]">
              {count} Alphabetical Latent Universes (A → Z)
            </div>
            <h1 className="mt-2 font-display text-4xl sm:text-5xl font-bold tracking-tight text-white">
              Choose a Vector World
            </h1>
            <p className="mt-2 max-w-xl text-sm text-slate-300/80">
              Spin or drag the 3D carousel to inspect curated SubspatiaNet
              worlds, or upload any CSV to build your own live HNSW universe.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setModalOpen(true)}
            className="group inline-flex w-fit items-center gap-2 rounded-full border border-[#FF2A4B]/60 bg-[#FF2A4B]/18 px-5 py-2.5 font-display text-sm font-semibold text-white shadow-[0_0_26px_rgba(255,42,75,0.34)] hover:bg-[#FF2A4B]/30 transition-all"
          >
            <Plus className="h-4 w-4 text-[#FF2A4B]" />
            Upload Custom CSV
          </button>
        </div>

        {/* True 3D Depth Carousel with Angled Left & Right Neighbor Cards */}
        <div
          className="relative mt-14 flex h-[390px] items-center justify-center select-none"
          style={{ perspective: "1300px" }}
          onPointerDown={(e) => {
            dragStartXRef.current = e.clientX;
          }}
          onPointerUp={(e) => {
            if (dragStartXRef.current === null) return;
            const dx = e.clientX - dragStartXRef.current;
            dragStartXRef.current = null;
            if (dx > 50) rotate(-1);
            else if (dx < -50) rotate(1);
          }}
        >
          {cards.map((card, i) => {
            const d = circularDelta(i, activeIdx, count);
            const absD = Math.abs(d);
            const isFront = d === 0;
            const hidden = absD > 2;

            const tx = d * 290;
            const tz = isFront ? 40 : absD === 1 ? -140 : -290;
            const ry = d * -32;
            const scale = isFront ? 1 : absD === 1 ? 0.86 : 0.72;
            const opacity = isFront ? 1 : absD === 1 ? 0.62 : hidden ? 0 : 0.28;

            return (
              <button
                key={card.slug}
                type="button"
                onClick={() => {
                  if (isFront) {
                    router.push(`/explore?world=${encodeURIComponent(card.slug)}`);
                  } else {
                    setActiveIdx(i);
                  }
                }}
                style={{
                  transform: `translateX(${tx}px) translateZ(${tz}px) rotateY(${ry}deg) scale(${scale})`,
                  opacity,
                  zIndex: 30 - absD * 10,
                  pointerEvents: hidden ? "none" : "auto",
                  borderColor: isFront
                    ? `${card.accent}77`
                    : "rgba(255,255,255,0.1)",
                  boxShadow: isFront
                    ? `0 0 56px -10px ${card.accent}66, inset 0 1px 0 rgba(255,255,255,0.2)`
                    : `0 18px 40px -20px rgba(0,0,0,0.85)`,
                }}
                className="liquid-glass group absolute h-[340px] w-[300px] sm:w-[350px] flex flex-col justify-between rounded-3xl p-6 text-left transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
              >
                {/* Accent corner glow */}
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute -top-12 -right-12 h-36 w-36 rounded-full opacity-25 blur-2xl"
                  style={{ backgroundColor: card.accent }}
                />

                <div className="relative z-10">
                  <div className="flex items-center justify-between">
                    <span
                      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.14em]"
                      style={{
                        color: card.accent,
                        backgroundColor: `${card.accent}1A`,
                        border: `1px solid ${card.accent}44`,
                      }}
                    >
                      <Sparkles className="h-3 w-3" />
                      {card.isCustom ? "Custom CSV" : "SubspatiaNet"}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {String(i + 1).padStart(2, "0")} / {String(count).padStart(2, "0")}
                    </span>
                  </div>

                  <h2 className="mt-5 font-display text-2xl sm:text-3xl font-bold leading-tight text-white">
                    {card.title}
                  </h2>
                  <p className="mt-2 text-xs leading-relaxed text-slate-300/80">
                    {card.subtitle}
                  </p>

                  {/* Top 3 Cluster Pills */}
                  <div className="mt-4 flex flex-wrap gap-1.5">
                    {card.topClusters.slice(0, 3).map((pill) => (
                      <span
                        key={pill}
                        className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[9px] text-slate-200"
                      >
                        {pill}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="relative z-10 border-t border-white/10 pt-3.5">
                  <div className="flex items-center justify-between font-mono text-[11px] text-slate-300">
                    <span className="inline-flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5" style={{ color: card.accent }} />
                      {card.nodeCount > 0 ? `${card.nodeCount} nodes` : "Session"}
                    </span>
                    <span className="text-slate-400">
                      {card.clusterCount > 0 ? `${card.clusterCount} clusters` : "Custom"}
                    </span>
                  </div>

                  <div className="mt-3 flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-slate-400">
                      128D HNSW
                    </span>
                    <span
                      className="inline-flex items-center gap-1 font-display text-xs font-semibold transition-transform group-hover:translate-x-1"
                      style={{ color: card.accent }}
                    >
                      {isFront ? "Enter Universe" : "Focus"}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        {/* Carousel controls */}
        <div className="mt-2 flex items-center justify-center gap-4">
          <button
            type="button"
            onClick={() => rotate(-1)}
            aria-label="Previous world"
            className="liquid-glass rounded-full p-2.5 text-slate-200 hover:border-[#00E5FF]/50 hover:text-white transition-colors"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <div className="flex items-center gap-2">
            {cards.map((c, i) => (
              <button
                key={c.slug}
                type="button"
                onClick={() => setActiveIdx(i)}
                aria-label={`Focus ${c.title}`}
                className={`h-1.5 rounded-full transition-all ${
                  i === activeIdx
                    ? "w-7 bg-[#00E5FF] shadow-[0_0_10px_rgba(0,229,255,0.8)]"
                    : "w-2 bg-white/25 hover:bg-white/50"
                }`}
              />
            ))}
          </div>
          <button
            type="button"
            onClick={() => rotate(1)}
            aria-label="Next world"
            className="liquid-glass rounded-full p-2.5 text-slate-200 hover:border-[#00E5FF]/50 hover:text-white transition-colors"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        {/* Alphabetical Quick-Jump Grid (3 cols x 2 rows) */}
        <div className="mt-12 grid gap-4 md:grid-cols-3">
          {cards.map((card) => (
            <button
              key={`grid-${card.slug}`}
              type="button"
              onClick={() =>
                router.push(`/explore?world=${encodeURIComponent(card.slug)}`)
              }
              className="liquid-glass group rounded-2xl p-5 text-left transition-all hover:-translate-y-0.5"
              style={{ borderColor: "rgba(255,255,255,0.08)" }}
            >
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 font-display text-base font-semibold text-white">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{
                      backgroundColor: card.accent,
                      boxShadow: `0 0 10px ${card.accent}`,
                    }}
                  />
                  {card.title}
                </span>
                <ArrowRight className="h-4 w-4 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:text-[#00E5FF]" />
              </div>
              <p className="mt-1.5 text-xs text-slate-400">{card.subtitle}</p>
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                {card.topClusters.slice(0, 3).map((pill) => (
                  <span
                    key={`${card.slug}-${pill}`}
                    className="rounded-full bg-white/[0.04] px-2 py-0.5 font-mono text-[9px] text-slate-300"
                  >
                    {pill}
                  </span>
                ))}
              </div>
            </button>
          ))}
        </div>
      </div>

      <CsvUploadModal
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        onWorldCreated={(slug) => {
          setModalOpen(false);
          router.push(`/explore?world=${encodeURIComponent(slug)}`);
        }}
      />
    </main>
  );
}
