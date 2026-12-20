"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  GitBranch,
  Loader2,
  Plus,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import type { LoadedWorld } from "@/lib/worldLoader";
import type {
  AnalogyResponse,
  BlendResponse,
  PathResponse,
  ProjectResponse,
} from "@/lib/api";

export type DockMode = "search" | "blend" | "path" | "project" | null;

export const CURATED_SEARCH_QUERY: Record<string, string> = {
  ai_papers: "sparse attention transformer scaling laws",
  anime: "psychological detective supernatural mystery",
  books: "stoic philosophy calm adversity virtue",
  cinema: "mind-bending time loop sci-fi thriller",
  leetcode: "dynamic programming shortest path graph",
  games: "soulslike boss parry stamina action rpg",
};

const SAMPLE_THOUGHT_PITCH: Record<string, string> = {
  ai_papers: "Quantized sparse attention kernel accelerating long-context retrieval inside HNSW graphs",
  anime: "An orbital mecha pilot uncovering a supernatural locked-room mystery aboard a colony",
  books: "A Stoic memoir exploring existential freedom amid shifting imperial trade networks",
  cinema: "A rogue detective trapped in a neon cyberpunk time loop solving a heist in zero gravity",
  leetcode: "Find the shortest path in a weighted DAG using memoized dynamic programming states",
  games: "A cozy subterranean Metroidvania with tactical roguelike card duels and boss parries",
};

interface GuidedDockProps {
  world: LoadedWorld;
  activeMode: DockMode;
  onSelectMode: (mode: DockMode) => void;
  // Blend state
  blendA: number;
  blendB: number;
  blendAlpha: number;
  blendResult: BlendResponse | null;
  blendLoading: boolean;
  onBlendChange: (a: number, b: number, alpha: number) => void;
  onRunBlend: () => void;
  // Analogy state (inside Blend drawer)
  blendSubTab: "blend" | "analogy";
  onBlendSubTabChange: (tab: "blend" | "analogy") => void;
  analogyA: number;
  analogyB: number;
  analogyC: number;
  analogyResult: AnalogyResponse | null;
  analogyLoading: boolean;
  onAnalogyChange: (a: number, b: number, c: number) => void;
  onRunAnalogy: () => void;
  // Path state
  pathStart: number;
  pathEnd: number;
  pathResult: PathResponse | null;
  pathLoading: boolean;
  onPathChange: (start: number, end: number) => void;
  onRunPath: () => void;
  // Project state
  projectText: string;
  projectResult: ProjectResponse | null;
  projectLoading: boolean;
  onProjectTextChange: (txt: string) => void;
  onRunProject: () => void;
  // Shared
  dockError: string | null;
  onFocusNodeIndex: (index: number) => void;
}

export function GuidedDock({
  world,
  activeMode,
  onSelectMode,
  blendA,
  blendB,
  blendAlpha,
  blendResult,
  blendLoading,
  onBlendChange,
  onRunBlend,
  blendSubTab,
  onBlendSubTabChange,
  analogyA,
  analogyB,
  analogyC,
  analogyResult,
  analogyLoading,
  onAnalogyChange,
  onRunAnalogy,
  pathStart,
  pathEnd,
  pathResult,
  pathLoading,
  onPathChange,
  onRunPath,
  projectText,
  projectResult,
  projectLoading,
  onProjectTextChange,
  onRunProject,
  dockError,
  onFocusNodeIndex,
}: GuidedDockProps) {
  // Limit dropdown options to keep DOM ultra-snappy on 10K+ worlds
  const [selectLimit] = useState(120);
  const selectableItems = world.meta.items.slice(0, selectLimit);

  const tabs: Array<{ id: Exclude<DockMode, null>; label: string; tip: string; icon: typeof Search; color: string }> = [
    { id: "search", label: "Laser Search", tip: "Fire Neon Red HNSW search", icon: Search, color: "#FF2A4B" },
    { id: "blend", label: "Blend A+B", tip: "Mix two concepts in 128D", icon: Sparkles, color: "#00E5FF" },
    { id: "path", label: "Semantic Path", tip: "Step across HNSW graph hops", icon: GitBranch, color: "#F59E0B" },
    { id: "project", label: "Drop Star", tip: "Project your idea into 3D", icon: Plus, color: "#F59E0B" },
  ];

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-30 hidden md:flex flex-col items-center gap-2.5 px-4">
      {/* Compact Drawer above the Dock for Blend / Path / Project */}
      <AnimatePresence>
        {(activeMode === "blend" || activeMode === "path" || activeMode === "project") && (
          <motion.div
            key={activeMode}
            initial={{ opacity: 0, y: 12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }}
            transition={{ duration: 0.18 }}
            className="liquid-glass pointer-events-auto w-full max-w-md rounded-2xl p-4"
          >
            <div className="mb-3 flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#00E5FF]">
                {activeMode === "blend"
                  ? "Concept Blend (128D Vector Math)"
                  : activeMode === "path"
                    ? "Degrees of Meaning (Layer-0 HNSW)"
                    : "Project a Thought (+ Drop Gold Star)"}
              </span>
              <button
                type="button"
                onClick={() => onSelectMode(null)}
                aria-label="Close lab drawer"
                className="rounded-md p-1 text-slate-400 hover:bg-white/10 hover:text-white transition-colors"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {activeMode === "blend" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-black/30 p-1">
                  <button
                    type="button"
                    onClick={() => onBlendSubTabChange("blend")}
                    className={`rounded-lg py-1.5 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                      blendSubTab === "blend"
                        ? "bg-[#00E5FF]/20 text-[#00E5FF] border border-[#00E5FF]/40"
                        : "text-slate-400 hover:text-white border border-transparent"
                    }`}
                  >
                    Blend (A + B)
                  </button>
                  <button
                    type="button"
                    onClick={() => onBlendSubTabChange("analogy")}
                    className={`rounded-lg py-1.5 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                      blendSubTab === "analogy"
                        ? "bg-[#00E5FF]/20 text-[#00E5FF] border border-[#00E5FF]/40"
                        : "text-slate-400 hover:text-white border border-transparent"
                    }`}
                  >
                    Analogy (A - B + C)
                  </button>
                </div>

                {blendSubTab === "blend" ? (
                  <>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="mb-1 block font-mono text-[9px] uppercase text-slate-400">
                      Node A
                    </label>
                    <select
                      value={blendA}
                      onChange={(e) =>
                        onBlendChange(Number(e.target.value), blendB, blendAlpha)
                      }
                      className="w-full rounded-lg border border-white/15 bg-[#080C18] px-2 py-1.5 text-[11px] text-white focus:border-[#00E5FF] focus:outline-none"
                    >
                      {selectableItems.map((it, i) => (
                        <option key={it.id} value={i}>
                          {it.title}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[9px] uppercase text-slate-400">
                      Node B
                    </label>
                    <select
                      value={blendB}
                      onChange={(e) =>
                        onBlendChange(blendA, Number(e.target.value), blendAlpha)
                      }
                      className="w-full rounded-lg border border-white/15 bg-[#080C18] px-2 py-1.5 text-[11px] text-white focus:border-[#00E5FF] focus:outline-none"
                    >
                      {selectableItems.map((it, i) => (
                        <option key={it.id} value={i}>
                          {it.title}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between font-mono text-[10px]">
                    <span className="text-slate-400">A ({Math.round((1 - blendAlpha) * 100)}%)</span>
                    <span className="text-[#00E5FF]">α = {blendAlpha.toFixed(2)}</span>
                    <span className="text-slate-400">B ({Math.round(blendAlpha * 100)}%)</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={blendAlpha}
                    onChange={(e) =>
                      onBlendChange(blendA, blendB, Number(e.target.value))
                    }
                    className="w-full accent-[#00E5FF] cursor-pointer"
                  />
                </div>

                <button
                  type="button"
                  onClick={onRunBlend}
                  disabled={blendLoading}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-[#00E5FF]/50 bg-[#00E5FF]/15 py-2 font-display text-xs font-semibold text-white hover:bg-[#00E5FF]/25 disabled:opacity-50 transition-colors"
                >
                  {blendLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5 text-[#00E5FF]" />}
                  Compute Vector Blend
                </button>

                {blendResult && (
                  <div className="border-t border-white/10 pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between font-mono text-[9px] text-slate-400">
                      <span>TOP BLENDED MATCHES</span>
                      <span>{blendResult.latency_ms.toFixed(2)} ms</span>
                    </div>
                    <div className="max-h-28 space-y-1 overflow-y-auto glass-scroll">
                      {blendResult.results.slice(0, 5).map((hit, rank) => (
                        <button
                          key={hit.index}
                          type="button"
                          onClick={() => onFocusNodeIndex(hit.index)}
                          className="flex w-full items-center justify-between rounded-lg px-2 py-1 text-left text-[11px] text-slate-200 hover:bg-white/[0.08] transition-colors"
                        >
                          <span className="truncate">
                            <span className="mr-1.5 font-mono text-[9px] text-[#00E5FF]">
                              #{rank + 1}
                            </span>
                            {world.meta.items[hit.index]?.title}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-slate-400">
                            {hit.score.toFixed(3)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                  </>
                ) : (
                  <>
                    <div className="grid grid-cols-3 gap-2">
                      <div>
                        <label className="mb-1 block font-mono text-[9px] uppercase text-rose-300">
                          Star A
                        </label>
                        <select
                          value={analogyA}
                          onChange={(e) =>
                            onAnalogyChange(Number(e.target.value), analogyB, analogyC)
                          }
                          className="w-full rounded-lg border border-white/15 bg-[#080C18] px-1.5 py-1.5 text-[10px] text-white focus:border-[#00E5FF] focus:outline-none"
                        >
                          {selectableItems.map((it, i) => (
                            <option key={it.id} value={i}>
                              {it.title}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block font-mono text-[9px] uppercase text-rose-300">
                          − Star B
                        </label>
                        <select
                          value={analogyB}
                          onChange={(e) =>
                            onAnalogyChange(analogyA, Number(e.target.value), analogyC)
                          }
                          className="w-full rounded-lg border border-white/15 bg-[#080C18] px-1.5 py-1.5 text-[10px] text-white focus:border-[#00E5FF] focus:outline-none"
                        >
                          {selectableItems.map((it, i) => (
                            <option key={it.id} value={i}>
                              {it.title}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block font-mono text-[9px] uppercase text-[#00E5FF]">
                          + Star C
                        </label>
                        <select
                          value={analogyC}
                          onChange={(e) =>
                            onAnalogyChange(analogyA, analogyB, Number(e.target.value))
                          }
                          className="w-full rounded-lg border border-white/15 bg-[#080C18] px-1.5 py-1.5 text-[10px] text-white focus:border-[#00E5FF] focus:outline-none"
                        >
                          {selectableItems.map((it, i) => (
                            <option key={it.id} value={i}>
                              {it.title}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={onRunAnalogy}
                      disabled={analogyLoading}
                      className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-[#00E5FF]/50 bg-[#00E5FF]/15 py-2 font-display text-xs font-semibold text-white hover:bg-[#00E5FF]/25 disabled:opacity-50 transition-colors"
                    >
                      {analogyLoading ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5 text-[#00E5FF]" />
                      )}
                      Solve A − B + C
                    </button>

                    {analogyResult && (
                      <div className="border-t border-white/10 pt-2.5">
                        <div className="mb-1.5 flex items-center justify-between font-mono text-[9px] text-slate-400">
                          <span>ANALOGY MATCHES (A → B, C → ?)</span>
                          <span>{analogyResult.latency_ms.toFixed(2)} ms</span>
                        </div>
                        <div className="max-h-28 space-y-1 overflow-y-auto glass-scroll">
                          {analogyResult.results.slice(0, 5).map((hit, rank) => (
                            <button
                              key={hit.index}
                              type="button"
                              onClick={() => onFocusNodeIndex(hit.index)}
                              className="flex w-full items-center justify-between rounded-lg px-2 py-1 text-left text-[11px] text-slate-200 hover:bg-white/[0.08] transition-colors"
                            >
                              <span className="truncate">
                                <span className="mr-1.5 font-mono text-[9px] text-[#00E5FF]">
                                  #{rank + 1}
                                </span>
                                {world.meta.items[hit.index]?.title}
                              </span>
                              <span className="shrink-0 font-mono text-[10px] text-slate-400">
                                {hit.score.toFixed(3)}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {activeMode === "path" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="mb-1 block font-mono text-[9px] uppercase text-slate-400">
                      Start
                    </label>
                    <select
                      value={pathStart}
                      onChange={(e) =>
                        onPathChange(Number(e.target.value), pathEnd)
                      }
                      className="w-full rounded-lg border border-white/15 bg-[#080C18] px-2 py-1.5 text-[11px] text-white focus:border-amber-400 focus:outline-none"
                    >
                      {selectableItems.map((it, i) => (
                        <option key={it.id} value={i}>
                          {it.title}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[9px] uppercase text-slate-400">
                      End
                    </label>
                    <select
                      value={pathEnd}
                      onChange={(e) =>
                        onPathChange(pathStart, Number(e.target.value))
                      }
                      className="w-full rounded-lg border border-white/15 bg-[#080C18] px-2 py-1.5 text-[11px] text-white focus:border-amber-400 focus:outline-none"
                    >
                      {selectableItems.map((it, i) => (
                        <option key={it.id} value={i}>
                          {it.title}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={onRunPath}
                  disabled={pathLoading}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-amber-400/50 bg-amber-400/15 py-2 font-display text-xs font-semibold text-white hover:bg-amber-400/25 disabled:opacity-50 transition-colors"
                >
                  {pathLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <GitBranch className="h-3.5 w-3.5 text-amber-300" />}
                  Trace HNSW Stepping Path
                </button>

                {pathResult && (
                  <div className="border-t border-white/10 pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between font-mono text-[9px] text-slate-400">
                      <span>{pathResult.hops_count} HOPS TRAVERSED</span>
                      <span>{pathResult.latency_ms.toFixed(2)} ms</span>
                    </div>
                    {pathResult.path.length === 0 ? (
                      <div className="font-mono text-[10px] text-rose-300">
                        No path found within hop limit.
                      </div>
                    ) : (
                      <div className="max-h-32 space-y-1 overflow-y-auto glass-scroll">
                        {pathResult.path.map((nodeIdx, step) => (
                          <button
                            key={`${nodeIdx}-${step}`}
                            type="button"
                            onClick={() => onFocusNodeIndex(nodeIdx)}
                            className="flex w-full items-center justify-between rounded-lg px-2 py-1 text-left text-[11px] text-slate-200 hover:bg-white/[0.08] transition-colors"
                          >
                            <span className="truncate">
                              <span className="mr-1.5 font-mono text-[9px] text-amber-300">
                                {step}
                              </span>
                              {world.meta.items[nodeIdx]?.title}
                            </span>
                            {step > 0 && (
                              <span className="shrink-0 font-mono text-[9px] text-[#00E5FF]">
                                cos {pathResult.step_similarities[step - 1]?.toFixed(2)}
                              </span>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {activeMode === "project" && (
              <div className="space-y-3">
                <textarea
                  rows={2}
                  value={projectText}
                  onChange={(e) => onProjectTextChange(e.target.value)}
                  placeholder="Describe a new movie pitch, problem, or idea..."
                  className="w-full resize-none rounded-xl border border-white/15 bg-black/35 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
                />
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      onProjectTextChange(
                        SAMPLE_THOUGHT_PITCH[world.id] ?? SAMPLE_THOUGHT_PITCH.cinema
                      )
                    }
                    className="font-mono text-[10px] text-amber-300 hover:underline"
                  >
                    Fill sample pitch
                  </button>
                  <button
                    type="button"
                    onClick={onRunProject}
                    disabled={projectLoading || !projectText.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-amber-400/55 bg-amber-400/18 px-3.5 py-1.5 font-display text-xs font-semibold text-white hover:bg-amber-400/30 disabled:opacity-45 transition-colors"
                  >
                    {projectLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5 text-amber-300" />}
                    Drop Gold Star
                  </button>
                </div>

                {projectResult && (
                  <div className="border-t border-white/10 pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between font-mono text-[9px] text-slate-400">
                      <span>
                        ({projectResult.coord.map((v) => v.toFixed(1)).join(", ")})
                      </span>
                      <span>{projectResult.latency_ms.toFixed(2)} ms</span>
                    </div>
                    <div className="max-h-28 space-y-1 overflow-y-auto glass-scroll">
                      {projectResult.neighbors.map((hit, rank) => (
                        <button
                          key={hit.index}
                          type="button"
                          onClick={() => onFocusNodeIndex(hit.index)}
                          className="flex w-full items-center justify-between rounded-lg px-2 py-1 text-left text-[11px] text-slate-200 hover:bg-white/[0.08] transition-colors"
                        >
                          <span className="truncate">
                            <span className="mr-1.5 font-mono text-[9px] text-amber-300">
                              #{rank + 1}
                            </span>
                            {world.meta.items[hit.index]?.title}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-slate-400">
                            {hit.score.toFixed(3)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {dockError && (
              <div className="mt-2.5 rounded-lg border border-[#FF2A4B]/40 bg-[#FF2A4B]/12 px-2.5 py-1.5 font-mono text-[10px] text-rose-200">
                {dockError}
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Bottom-Center Dock Pill Bar */}
      <div className="liquid-glass pointer-events-auto inline-flex items-center gap-1 rounded-full p-1">
        {tabs.map((tab) => {
          const isActive = activeMode === tab.id;
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              type="button"
              title={tab.tip}
              onClick={() => onSelectMode(isActive ? null : tab.id)}
              className={`group relative inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 font-mono text-[10px] font-medium transition-all ${
                isActive
                  ? "bg-white/[0.12] text-white border border-white/25"
                  : "text-slate-300/85 hover:text-white border border-transparent hover:bg-white/[0.05]"
              }`}
              style={isActive ? { boxShadow: `0 0 16px -2px ${tab.color}66` } : undefined}
            >
              <Icon className="h-3 w-3" style={{ color: tab.color }} />
              <span>{tab.label}</span>
              <span className="pointer-events-none absolute -top-9 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-lg border border-white/15 bg-[#04060D]/92 px-2.5 py-1 font-mono text-[9px] text-slate-200 opacity-0 shadow-lg transition-opacity duration-150 group-hover:opacity-100">
                {tab.tip}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
