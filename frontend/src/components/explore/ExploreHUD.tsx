"use client";

import { useEffect, useState, type RefObject } from "react";
import {
  Activity,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Code2,
  Compass,
  Globe,
  HelpCircle,
  Link2,
  Loader2,
  Network,
  Pause,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Tag,
  X,
} from "lucide-react";
import type { HopTraceEntry, TopologyResponse } from "@/lib/api";
import { DevConsoleDrawer, type DevConsoleEntry } from "./DevConsoleDrawer";
import {
  getClusterColorHex,
  type LoadedWorld,
  type ProjectionMode,
  type WorldId,
  type WorldOption,
} from "@/lib/worldLoader";

export interface SearchPreviewItem {
  index: number;
  title: string;
  clusterLabel: string;
  clusterColor: string;
}

export interface SearchTelemetry {
  hnswLatencyMs: number;
  bruteForceLatencyMs: number;
  speedup: number;
  recallAtK: number;
  hopsCount: number;
}

interface ExploreHUDProps {
  world: LoadedWorld;
  worldOptions: readonly WorldOption[];
  activeWorldId: WorldId;
  loadingWorld: WorldId | null;
  projection: ProjectionMode;
  cameraPos: [number, number, number];
  searchQuery: string;
  searchInputRef: RefObject<HTMLInputElement | null>;
  searchMatches: SearchPreviewItem[];
  matchedCount: number | null;
  activeCluster: number | null;
  backendStatus: "checking" | "waking" | "online" | "offline";
  isSearching: boolean;
  hasActiveSearch: boolean;
  searchTelemetry: SearchTelemetry | null;
  searchModeNote: string | null;
  excludedTerms?: string[];
  hopTrace?: HopTraceEntry[] | null;
  scrubHopIndex?: number | null;
  isHopPlaying?: boolean;
  onScrubHop?: (idx: number) => void;
  onToggleHopPlay?: () => void;
  onStepHop?: (delta: number) => void;
  timeWindowDays: number;
  recentCount: number;
  showLabels: boolean;
  graphXRay: boolean;
  topologyMode?: boolean;
  topologyLoading?: boolean;
  topologyData?: TopologyResponse | null;
  onToggleTopology?: () => void;
  // Hybrid metadata filters
  filterClusters?: Set<number>;
  yearBounds?: [number, number] | null;
  filterYearRange?: [number, number] | null;
  activeFilterCount?: number;
  filteredNodeCount?: number | null;
  onToggleFilterCluster?: (cid: number) => void;
  onYearRangeChange?: (range: [number, number]) => void;
  onClearFilters?: () => void;
  // Live Dev Console
  devConsoleOpen?: boolean;
  lastApiCall?: DevConsoleEntry | null;
  onOpenDevConsole?: () => void;
  onCloseDevConsole?: () => void;
  onToggleLabels: () => void;
  onToggleGraphXRay: () => void;
  onCopyLink: () => void;
  copiedLink: boolean;
  onTimeWindowChange: (days: number) => void;
  onSelectWorld: (id: WorldId) => void;
  onToggleProjection: (mode: ProjectionMode) => void;
  onSearchChange: (q: string) => void;
  onSelectSearchMatch: (index: number) => void;
  onTriggerSemanticSearch: () => void;
  onClearSemanticSearch: () => void;
  onSelectCluster: (clusterId: number | null) => void;
  onResetCamera: () => void;
}

export function ExploreHUD({
  world,
  worldOptions,
  activeWorldId,
  loadingWorld,
  projection,
  cameraPos,
  searchQuery,
  searchInputRef,
  searchMatches,
  matchedCount,
  activeCluster,
  backendStatus,
  isSearching,
  hasActiveSearch,
  searchTelemetry,
  searchModeNote,
  excludedTerms = [],
  hopTrace = null,
  scrubHopIndex = null,
  isHopPlaying = false,
  onScrubHop,
  onToggleHopPlay,
  onStepHop,
  timeWindowDays,
  recentCount,
  showLabels,
  graphXRay,
  topologyMode = false,
  topologyLoading = false,
  topologyData = null,
  onToggleTopology,
  filterClusters,
  yearBounds = null,
  filterYearRange = null,
  activeFilterCount = 0,
  filteredNodeCount = null,
  onToggleFilterCluster,
  onYearRangeChange,
  onClearFilters,
  devConsoleOpen = false,
  lastApiCall = null,
  onOpenDevConsole,
  onCloseDevConsole,
  onToggleLabels,
  onToggleGraphXRay,
  onCopyLink,
  copiedLink,
  onTimeWindowChange,
  onSelectWorld,
  onToggleProjection,
  onSearchChange,
  onSelectSearchMatch,
  onTriggerSemanticSearch,
  onClearSemanticSearch,
  onSelectCluster,
  onResetCamera,
}: ExploreHUDProps) {
  const [searchFocused, setSearchFocused] = useState(false);
  const [telemetryOpen, setTelemetryOpen] = useState(false);
  const [legendOpen, setLegendOpen] = useState(false);
  const [worldMenuOpen, setWorldMenuOpen] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);

  // Open telemetry on desktop & show Quick Start Guide once per session (hydration-safe)
  useEffect(() => {
    if (typeof window === "undefined") return;
    if (window.innerWidth >= 768) {
      setTelemetryOpen(true);
    }
    try {
      const dismissed = window.sessionStorage.getItem("subspatia_guide_dismissed");
      if (!dismissed) {
        setGuideOpen(true);
      }
    } catch {
      // ignore storage failures
    }
  }, []);

  const dismissGuide = () => {
    setGuideOpen(false);
    try {
      window.sessionStorage.setItem("subspatia_guide_dismissed", "1");
    } catch {
      // ignore
    }
  };

  const activeWorldOption = worldOptions.find((w) => w.id === activeWorldId);

  const nonNoiseClusters = world.meta.clusters.filter((c) => c.id >= 0);
  const showDropdown =
    searchFocused && searchQuery.trim().length > 0 && !isSearching;

  return (
    <div className="pointer-events-none fixed inset-0 z-20 pt-[4.25rem] px-4 sm:px-5 pb-4 flex flex-col justify-between">
      {/* Top Row: World Switcher | Ctrl+K Semantic Search | Projection + Status + Coords */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        {/* Top-Left: World Selector Dropdown + Hybrid Metadata Filters Popover */}
        <div className="relative pointer-events-auto self-start flex items-start gap-2">
          <div className="relative">
          <button
            type="button"
            onClick={() => {
              setWorldMenuOpen((v) => !v);
              setFiltersOpen(false);
            }}
            className="liquid-glass inline-flex items-center gap-2 rounded-full px-3.5 py-2 text-xs font-medium text-white hover:border-[#00E5FF]/50 transition-all"
          >
            {loadingWorld ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#00E5FF]" />
            ) : (
              <Globe className="h-3.5 w-3.5 text-[#00E5FF]" />
            )}
            <span className="max-w-[165px] truncate">
              {activeWorldOption?.label ?? activeWorldId}
            </span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-slate-400 transition-transform ${
                worldMenuOpen ? "rotate-180" : ""
              }`}
            />
          </button>

          {worldMenuOpen && (
            <div className="liquid-glass mt-2 w-64 overflow-hidden rounded-2xl p-1.5 z-50">
              <div className="px-2.5 py-1 font-mono text-[9px] uppercase tracking-[0.16em] text-slate-400">
                Select Vector World ({worldOptions.length})
              </div>
              <div className="max-h-72 overflow-y-auto glass-scroll space-y-0.5">
                {worldOptions.map((opt) => {
                  const isActive = opt.id === activeWorldId;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => {
                        setWorldMenuOpen(false);
                        onSelectWorld(opt.id);
                      }}
                      className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left transition-colors ${
                        isActive
                          ? "bg-[#00E5FF]/15 text-[#00E5FF] border border-[#00E5FF]/35"
                          : "text-slate-200 hover:bg-white/[0.07] border border-transparent"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium">{opt.label}</div>
                        <div className="truncate font-mono text-[9px] text-slate-400">
                          {opt.tagline}
                        </div>
                      </div>
                      {isActive && <Check className="h-3.5 w-3.5 shrink-0 text-[#00E5FF]" />}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setFiltersOpen((v) => !v);
                setWorldMenuOpen(false);
              }}
              className={`liquid-glass inline-flex items-center gap-1.5 rounded-full px-3 py-2 font-mono text-[10px] font-medium transition-all ${
                activeFilterCount > 0 || filtersOpen
                  ? "border-[#00E5FF]/50 text-[#00E5FF]"
                  : "text-slate-200 hover:border-[#00E5FF]/40"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Filters</span>
              {activeFilterCount > 0 && (
                <span className="rounded-full bg-[#00E5FF]/20 px-1.5 py-0.2 text-[9px] text-[#00E5FF] font-semibold">
                  {activeFilterCount}
                </span>
              )}
            </button>

            {filtersOpen && (
              <div className="liquid-glass absolute left-0 sm:left-0 mt-2 w-72 rounded-2xl p-3.5 z-50 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#00E5FF]">
                    Hybrid Filters
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                      {filteredNodeCount !== null ? filteredNodeCount : world.count} / {world.count}
                    </span>
                    {activeFilterCount > 0 && (
                      <button
                        type="button"
                        onClick={() => onClearFilters?.()}
                        className="font-mono text-[9px] uppercase text-[#FF2A4B] hover:underline"
                      >
                        Clear Filters
                      </button>
                    )}
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 font-mono text-[9px] uppercase tracking-wider text-slate-400">
                    Clusters (Multi-Select)
                  </div>
                  <div className="flex max-h-36 flex-wrap gap-1.5 overflow-y-auto glass-scroll">
                    {world.meta.clusters.map((c) => {
                      const active = filterClusters?.has(c.id) ?? false;
                      const color = getClusterColorHex(c.id);
                      const shortName = c.label.split("·")[0]?.trim() || `C${c.id}`;
                      return (
                        <button
                          key={c.id}
                          type="button"
                          onClick={() => onToggleFilterCluster?.(c.id)}
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                            active
                              ? "border-[#00E5FF]/55 bg-[#00E5FF]/15 text-white"
                              : "border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.09]"
                          }`}
                        >
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{ backgroundColor: color }}
                          />
                          <span className="truncate max-w-[110px]">{shortName}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {yearBounds && filterYearRange && (
                  <div className="border-t border-white/[0.08] pt-2.5 space-y-2">
                    <div className="flex items-center justify-between font-mono text-[9px] uppercase tracking-wider">
                      <span className="text-slate-400">Year Range</span>
                      <span className="text-[#00E5FF] tabular-nums">
                        {filterYearRange[0]} — {filterYearRange[1]}
                      </span>
                    </div>
                    <div className="space-y-1">
                      <label className="flex items-center justify-between font-mono text-[9px] text-slate-400">
                        <span>Min</span>
                        <input
                          type="range"
                          min={yearBounds[0]}
                          max={yearBounds[1]}
                          value={filterYearRange[0]}
                          onChange={(e) => {
                            const nextMin = Math.min(Number(e.target.value), filterYearRange[1]);
                            onYearRangeChange?.([nextMin, filterYearRange[1]]);
                          }}
                          className="w-44 accent-[#00E5FF] cursor-pointer"
                        />
                      </label>
                      <label className="flex items-center justify-between font-mono text-[9px] text-slate-400">
                        <span>Max</span>
                        <input
                          type="range"
                          min={yearBounds[0]}
                          max={yearBounds[1]}
                          value={filterYearRange[1]}
                          onChange={(e) => {
                            const nextMax = Math.max(Number(e.target.value), filterYearRange[0]);
                            onYearRangeChange?.([filterYearRange[0], nextMax]);
                          }}
                          className="w-44 accent-[#00E5FF] cursor-pointer"
                        />
                      </label>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Top-Center: Floating Ctrl+K Semantic Search Bar */}
        <div className="relative pointer-events-auto w-full max-w-md lg:mx-auto">
          <div
            className={`liquid-glass flex items-center gap-2 rounded-full px-3.5 py-2 transition-all ${
              hasActiveSearch
                ? "border-[#FF2A4B]/55 shadow-[0_0_24px_rgba(255,42,75,0.24)]"
                : searchFocused
                  ? "border-[#00E5FF]/50 shadow-[0_0_24px_rgba(0,229,255,0.18)]"
                  : ""
            }`}
          >
            {isSearching ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#FF2A4B]" />
            ) : (
              <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            )}
            <input
              ref={searchInputRef}
              type="text"
              value={searchQuery}
              onFocus={() => setSearchFocused(true)}
              onBlur={() => {
                window.setTimeout(() => setSearchFocused(false), 140);
              }}
              onChange={(e) => onSearchChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && searchQuery.trim().length > 0) {
                  e.preventDefault();
                  onTriggerSemanticSearch();
                  setSearchFocused(false);
                  searchInputRef.current?.blur();
                } else if (e.key === "Escape") {
                  onClearSemanticSearch();
                  searchInputRef.current?.blur();
                }
              }}
              placeholder={`Semantic search ${activeWorldId}... (use -word to exclude)`}
              className="w-full bg-transparent text-xs text-white placeholder:text-slate-400/75 focus:outline-none"
            />
            {matchedCount !== null && !hasActiveSearch && (
              <span className="shrink-0 rounded-full bg-[#00E5FF]/15 px-2 py-0.5 font-mono text-[10px] text-[#00E5FF]">
                {matchedCount}
              </span>
            )}
            {searchQuery || hasActiveSearch ? (
              <button
                type="button"
                aria-label="Clear search"
                onClick={onClearSemanticSearch}
                className="text-slate-400 hover:text-white transition-colors"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            ) : (
              <kbd className="hidden sm:inline-flex shrink-0 items-center rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
                Ctrl+K
              </kbd>
            )}
          </div>

          {/* Active search / fallback status pills */}
          <div className="mt-2 flex flex-wrap items-center justify-center gap-2">
            {hasActiveSearch && (
              <button
                type="button"
                onClick={onClearSemanticSearch}
                className="liquid-glass inline-flex items-center gap-1.5 rounded-full border-[#FF2A4B]/50 bg-[#FF2A4B]/15 px-3 py-1 font-mono text-[10px] text-white hover:bg-[#FF2A4B]/28 transition-colors"
              >
                <Sparkles className="h-3 w-3 text-[#FF2A4B]" />
                <span>Clear Search</span>
                <kbd className="rounded border border-white/20 bg-black/25 px-1 text-[9px] text-slate-200">
                  Esc
                </kbd>
              </button>
            )}

            {excludedTerms.map((term) => (
              <span
                key={term}
                className="liquid-glass inline-flex items-center gap-1 rounded-full border-[#FF2A4B]/45 bg-[#FF2A4B]/15 px-2.5 py-0.5 font-mono text-[10px] text-rose-200"
              >
                -{term}
              </span>
            ))}

            {searchModeNote && (
              <div className="liquid-glass rounded-full border-amber-400/35 px-3 py-1 font-mono text-[10px] text-amber-200/90">
                {searchModeNote}
              </div>
            )}
          </div>

          {showDropdown && (
            <div className="liquid-glass mt-2 overflow-hidden rounded-2xl p-1.5">
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  onTriggerSemanticSearch();
                  setSearchFocused(false);
                }}
                className="mb-1 flex w-full items-center justify-between gap-2 rounded-xl border border-[#FF2A4B]/30 bg-[#FF2A4B]/10 px-3 py-2 text-left hover:bg-[#FF2A4B]/20 transition-colors"
              >
                <span className="inline-flex min-w-0 items-center gap-2 text-xs text-white">
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-[#FF2A4B]" />
                  <span className="truncate">
                    Run HNSW search: &ldquo;{searchQuery.trim()}&rdquo;
                  </span>
                </span>
                <kbd className="shrink-0 rounded border border-white/20 bg-black/25 px-1.5 py-0.5 font-mono text-[9px] text-slate-200">
                  Enter ↵
                </kbd>
              </button>

              {searchMatches.length === 0 ? (
                <div className="px-3 py-2 text-center font-mono text-[10px] text-slate-400">
                  No exact local title hits — press Enter for vector search
                </div>
              ) : (
                <ul className="max-h-48 overflow-y-auto glass-scroll">
                  {searchMatches.map((m) => (
                    <li key={m.index}>
                      <button
                        type="button"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => {
                          onSelectSearchMatch(m.index);
                          setSearchFocused(false);
                        }}
                        className="flex w-full items-center justify-between gap-3 rounded-xl px-3 py-1.5 text-left hover:bg-white/[0.08] transition-colors"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            className="h-2 w-2 shrink-0 rounded-full"
                            style={{
                              backgroundColor: m.clusterColor,
                              boxShadow: `0 0 8px ${m.clusterColor}`,
                            }}
                          />
                          <span className="truncate text-xs text-white">
                            {m.title}
                          </span>
                        </div>
                        <span className="hidden sm:inline truncate max-w-[140px] font-mono text-[9px] text-slate-400">
                          {m.clusterLabel}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <div className="mt-1 border-t border-white/[0.06] px-3 py-1 font-mono text-[9px] uppercase tracking-wider text-slate-400/80">
                Enter ↵ HNSW Semantic Search · Local Title Preview
              </div>
            </div>
          )}
        </div>

        {/* Top-Right: UMAP | PCA toggle + Backend Status + Camera (X,Y,Z) */}
        <div className="pointer-events-auto flex flex-wrap items-center gap-2 lg:flex-col lg:items-end">
          <div className="flex items-center gap-2">
            <div className="liquid-glass inline-flex items-center rounded-full p-1">
              {(["umap", "pca"] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onToggleProjection(mode)}
                  className={`rounded-full px-3 py-1 font-mono text-[10px] font-semibold uppercase tracking-wider transition-all ${
                    projection === mode
                      ? "bg-[#2563EB]/30 text-white border border-[#00E5FF]/45 shadow-[0_0_12px_rgba(0,229,255,0.2)]"
                      : "text-slate-400 hover:text-white border border-transparent"
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>

            <div
              className={`liquid-glass inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 font-mono text-[10px] ${
                backendStatus === "online"
                  ? "text-emerald-300/95"
                  : backendStatus === "waking"
                    ? "text-[#00E5FF]"
                    : backendStatus === "offline"
                      ? "text-amber-200/90"
                      : "text-slate-300/80"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendStatus === "online"
                    ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]"
                    : backendStatus === "waking"
                      ? "bg-[#00E5FF] animate-pulse shadow-[0_0_8px_rgba(0,229,255,0.9)]"
                      : backendStatus === "offline"
                        ? "bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.8)]"
                        : "bg-slate-400 animate-pulse"
                }`}
              />
              <span>
                {backendStatus === "online"
                  ? "HNSW Live"
                  : backendStatus === "waking"
                    ? "Waking HNSW Engine..."
                    : backendStatus === "offline"
                      ? "Local Mode"
                      : "Checking..."}
              </span>
            </div>
          </div>

          <div className="hidden sm:flex items-center gap-1.5">
            <button
              type="button"
              onClick={onToggleLabels}
              className={`liquid-glass inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-mono text-[10px] transition-colors ${
                showLabels
                  ? "border-[#00E5FF]/45 text-[#00E5FF]"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Tag className="h-3 w-3" />
              <span>Labels</span>
            </button>
            <button
              type="button"
              onClick={onToggleGraphXRay}
              className={`liquid-glass inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-mono text-[10px] transition-colors ${
                graphXRay
                  ? "border-[#00E5FF]/45 text-[#00E5FF]"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Network className="h-3 w-3" />
              <span>Graph Edges</span>
            </button>
            <button
              type="button"
              onClick={() => onToggleTopology?.()}
              className={`liquid-glass inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-mono text-[10px] transition-colors ${
                topologyMode
                  ? "border-[#A855F7]/65 bg-[#A855F7]/15 text-[#E9D5FF] shadow-[0_0_16px_rgba(168,85,247,0.28)]"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              {topologyLoading ? (
                <Loader2 className="h-3 w-3 animate-spin text-[#A855F7]" />
              ) : (
                <Compass className="h-3 w-3 text-[#FACC15]" />
              )}
              <span>Topology</span>
            </button>
            <button
              type="button"
              onClick={onCopyLink}
              aria-label="Copy shareable link"
              className="liquid-glass inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-mono text-[10px] text-slate-300 hover:border-[#00E5FF]/40 hover:text-white transition-colors"
            >
              {copiedLink ? (
                <Check className="h-3 w-3 text-emerald-300" />
              ) : (
                <Link2 className="h-3 w-3" />
              )}
              <span>{copiedLink ? "Copied" : "Copy Link"}</span>
            </button>
            <button
              type="button"
              onClick={() => setGuideOpen((v) => !v)}
              aria-label="Toggle quick start guide"
              className={`liquid-glass inline-flex items-center justify-center rounded-full p-1.5 transition-colors ${
                guideOpen
                  ? "border-[#00E5FF]/50 text-[#00E5FF]"
                  : "text-slate-300 hover:border-[#00E5FF]/40 hover:text-white"
              }`}
            >
              <HelpCircle className="h-3.5 w-3.5" />
            </button>
          </div>

          {guideOpen && (
            <div className="liquid-glass hidden sm:block w-72 rounded-2xl p-3.5 text-left">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#00E5FF]">
                  Quick Start Guide
                </span>
                <button
                  type="button"
                  onClick={dismissGuide}
                  aria-label="Dismiss guide"
                  className="rounded p-0.5 text-slate-400 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <ul className="mt-2.5 space-y-2 text-[11px] leading-relaxed text-slate-200/90">
                <li>
                  <strong className="text-white">1. Search by Meaning:</strong> Type any
                  concept above or click <span className="text-[#FF2A4B]">Laser Search</span>{" "}
                  to watch Neon Red HNSW hops.
                </li>
                <li>
                  <strong className="text-white">2. Vector Math Lab:</strong> Use{" "}
                  <span className="text-[#00E5FF]">Blend A+B</span>,{" "}
                  <span className="text-amber-300">Semantic Path</span>, or{" "}
                  <span className="text-amber-300">Drop Star</span> in the bottom dock.
                </li>
                <li>
                  <strong className="text-white">3. Inspect &amp; Morph:</strong> Click any
                  star, toggle <span className="text-[#00E5FF]">Graph Edges</span>, or morph
                  UMAP ⇄ PCA.
                </li>
              </ul>
              <button
                type="button"
                onClick={dismissGuide}
                className="mt-3 w-full rounded-lg border border-white/15 bg-white/[0.06] py-1 font-mono text-[10px] text-slate-200 hover:bg-white/[0.12] transition-colors"
              >
                Got it
              </button>
            </div>
          )}

          {topologyMode && (
            <div className="liquid-glass hidden sm:block w-72 rounded-2xl border border-[#A855F7]/35 p-3 text-left">
              <div className="font-mono text-[10px] text-slate-200 flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#A855F7] shadow-[0_0_8px_#A855F7]" />
                <span className="text-purple-200">Outliers</span>
                <span className="text-slate-500">·</span>
                <span className="h-2 w-2 rounded-full bg-[#FACC15] shadow-[0_0_8px_#FACC15]" />
                <span className="text-amber-200">Cross-Cluster Bridges</span>
              </div>
              {topologyData && (
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <div>
                    <div className="mb-1 font-mono text-[9px] uppercase text-purple-300/80">
                      Top Outliers
                    </div>
                    <div className="space-y-1">
                      {topologyData.outliers.slice(0, 3).map((o) => (
                        <button
                          key={`o-${o.index}`}
                          type="button"
                          onClick={() => onSelectSearchMatch(o.index)}
                          className="block w-full truncate rounded-md border border-purple-400/20 bg-purple-500/10 px-1.5 py-0.5 text-left font-mono text-[9px] text-purple-100 hover:bg-purple-500/20 transition-colors"
                        >
                          {world.meta.items[o.index]?.title}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div className="mb-1 font-mono text-[9px] uppercase text-amber-300/80">
                      Top Bridges
                    </div>
                    <div className="space-y-1">
                      {topologyData.bridges.slice(0, 3).map((b) => (
                        <button
                          key={`b-${b.index}`}
                          type="button"
                          onClick={() => onSelectSearchMatch(b.index)}
                          className="block w-full truncate rounded-md border border-amber-400/20 bg-amber-500/10 px-1.5 py-0.5 text-left font-mono text-[9px] text-amber-100 hover:bg-amber-500/20 transition-colors"
                        >
                          {world.meta.items[b.index]?.title}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="liquid-glass hidden sm:block rounded-full px-3 py-1 font-mono text-[10px] text-slate-300/90 tabular-nums">
            CAM ({cameraPos[0].toFixed(1)}, {cameraPos[1].toFixed(1)},{" "}
            {cameraPos[2].toFixed(1)})
          </div>
        </div>
      </div>

      {/* Bottom Row: Reset + Cluster Legend | Collapsible Telemetry HUD */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        {/* Bottom-Left: Reset [R] + Compact Cluster Legend */}
        <div className="pointer-events-auto flex flex-col items-start gap-2">
          {legendOpen && (
            <div className="liquid-glass max-h-52 w-72 overflow-y-auto glass-scroll rounded-2xl p-2.5">
              <div className="mb-1.5 flex items-center justify-between px-1">
                <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-slate-400">
                  Clusters ({nonNoiseClusters.length})
                </span>
                {activeCluster !== null && (
                  <button
                    type="button"
                    onClick={() => onSelectCluster(null)}
                    className="font-mono text-[10px] text-[#00E5FF] hover:underline"
                  >
                    Show All
                  </button>
                )}
              </div>
              <div className="space-y-0.5">
                {world.meta.clusters.map((cluster) => {
                  const color = getClusterColorHex(cluster.id);
                  const isActive = activeCluster === cluster.id;
                  return (
                    <button
                      key={cluster.id}
                      type="button"
                      onClick={() =>
                        onSelectCluster(isActive ? null : cluster.id)
                      }
                      className={`flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[11px] transition-colors ${
                        isActive
                          ? "bg-white/[0.1] text-white"
                          : "text-slate-300/85 hover:bg-white/[0.06]"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{
                            backgroundColor: color,
                            boxShadow: `0 0 8px ${color}`,
                          }}
                        />
                        <span className="truncate">{cluster.label}</span>
                      </span>
                      <span className="shrink-0 font-mono text-[10px] text-slate-400">
                        {cluster.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onResetCamera}
              className="liquid-glass inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 font-mono text-[11px] text-slate-200 hover:border-[#00E5FF]/40 hover:text-white transition-colors"
            >
              <RotateCcw className="h-3 w-3 text-[#00E5FF]" />
              <span>Reset</span>
              <kbd className="ml-0.5 rounded border border-white/15 bg-white/[0.06] px-1 text-[9px] text-slate-300">
                R
              </kbd>
            </button>

            <button
              type="button"
              onClick={() => setLegendOpen((v) => !v)}
              className="liquid-glass inline-flex items-center gap-2 rounded-full px-3 py-1.5 font-mono text-[11px] text-slate-200 hover:border-[#00E5FF]/40 transition-colors"
            >
              <span className="text-[#00E5FF]">{world.count}</span>
              <span className="text-slate-400">nodes</span>
              <span className="h-1 w-1 rounded-full bg-white/25" />
              <span>{nonNoiseClusters.length} clusters</span>
              {legendOpen ? (
                <ChevronDown className="h-3 w-3 text-slate-400" />
              ) : (
                <ChevronUp className="h-3 w-3 text-slate-400" />
              )}
            </button>
          </div>

          {/* Compact Time-Travel Slider: All Time <-> Last 7 Days */}
          <div className="liquid-glass inline-flex items-center gap-3 rounded-full px-3.5 py-1.5 font-mono text-[10px]">
            <span className={timeWindowDays === 0 ? "text-white" : "text-slate-400"}>
              All Time
            </span>
            <input
              type="range"
              min={0}
              max={7}
              step={1}
              value={timeWindowDays}
              onChange={(e) => onTimeWindowChange(Number(e.target.value))}
              aria-label="Time travel window"
              className="w-24 accent-[#FF2A4B] cursor-pointer"
            />
            <span className={timeWindowDays > 0 ? "text-[#FF2A4B]" : "text-slate-400"}>
              {timeWindowDays === 0 ? "Last 7d" : `${timeWindowDays}d · ${recentCount} new`}
            </span>
          </div>
        </div>

        {/* Bottom-Right: Collapsible Engine Telemetry HUD */}
        <div className="liquid-glass pointer-events-auto self-end w-64 rounded-2xl overflow-hidden">
          <div className="flex w-full items-center justify-between px-3 py-2">
            <button
              type="button"
              onClick={() => setTelemetryOpen((v) => !v)}
              className="flex flex-1 items-center gap-2 text-left hover:text-white transition-colors"
            >
              <Activity className="h-3.5 w-3.5 text-[#00E5FF]" />
              <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-slate-200">
                Telemetry
              </span>
              {telemetryOpen ? (
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              ) : (
                <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
              )}
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onOpenDevConsole?.();
              }}
              className="inline-flex items-center gap-1 rounded-full border border-[#00E5FF]/35 bg-[#00E5FF]/10 px-2 py-0.5 font-mono text-[9px] font-semibold text-[#00E5FF] hover:bg-[#00E5FF]/20 transition-colors"
              aria-label="Open Live API Console"
            >
              <Code2 className="h-2.5 w-2.5" />
              <span>&lt;/&gt; API</span>
            </button>
          </div>

          {telemetryOpen && (
            <div className="border-t border-white/[0.08] px-3.5 py-2.5 space-y-1.5 font-mono text-[11px]">
              <div className="flex items-center justify-between">
                <span className="text-slate-400">World</span>
                <span className="text-white uppercase">{world.id}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Nodes</span>
                <span className="text-[#00E5FF] tabular-nums">{world.count}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Clusters</span>
                <span className="text-white tabular-nums">
                  {nonNoiseClusters.length}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Projection</span>
                <span className="text-white">{projection.toUpperCase()} 3D</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">CDN Load</span>
                <span className="text-emerald-300 tabular-nums">
                  {world.loadTimeMs.toFixed(1)} ms
                </span>
              </div>

              <div className="my-1.5 border-t border-white/[0.06] pt-1.5 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">HNSW Latency</span>
                  <span
                    className={`tabular-nums ${
                      searchTelemetry ? "text-[#00E5FF]" : "text-slate-500"
                    }`}
                  >
                    {searchTelemetry
                      ? `${searchTelemetry.hnswLatencyMs.toFixed(3)} ms`
                      : "—"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Brute Force</span>
                  <span
                    className={`tabular-nums ${
                      searchTelemetry ? "text-slate-200" : "text-slate-500"
                    }`}
                  >
                    {searchTelemetry
                      ? `${searchTelemetry.bruteForceLatencyMs.toFixed(3)} ms`
                      : "—"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Speedup</span>
                  <span
                    className={`tabular-nums ${
                      searchTelemetry ? "text-amber-300" : "text-slate-500"
                    }`}
                  >
                    {searchTelemetry
                      ? `${searchTelemetry.speedup.toFixed(2)}x`
                      : "—"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Recall@10</span>
                  <span
                    className={`tabular-nums ${
                      searchTelemetry ? "text-emerald-300" : "text-slate-500"
                    }`}
                  >
                    {searchTelemetry
                      ? `${(searchTelemetry.recallAtK * 100).toFixed(1)}%`
                      : "—"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Hops Traversed</span>
                  <span
                    className={`tabular-nums ${
                      searchTelemetry ? "text-[#FF2A4B]" : "text-slate-500"
                    }`}
                  >
                    {searchTelemetry ? searchTelemetry.hopsCount : "—"}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Interactive HNSW Step-by-Step Debugger (Playback Scrubber) */}
      {hasActiveSearch && hopTrace && hopTrace.length > 0 && (() => {
        const activeIdx =
          scrubHopIndex === null
            ? hopTrace.length - 1
            : Math.min(hopTrace.length - 1, Math.max(0, scrubHopIndex));
        const activeHop = hopTrace[activeIdx];
        let minDist = activeHop.dist;
        for (let i = 0; i <= activeIdx; i++) {
          if (hopTrace[i].dist < minDist) minDist = hopTrace[i].dist;
        }
        const bestCos = Math.max(0, 1 - minDist);
        return (
          <div className="pointer-events-auto fixed inset-x-0 bottom-4 md:bottom-[4.25rem] z-30 flex justify-center px-4">
            <div className="liquid-glass flex flex-wrap sm:flex-nowrap items-center gap-2.5 rounded-full border-[#FF2A4B]/35 px-3.5 py-2 shadow-[0_0_24px_rgba(255,42,75,0.18)]">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => onStepHop?.(-1)}
                  aria-label="Step back one HNSW hop"
                  className="rounded-full p-1 text-slate-300 hover:bg-white/10 hover:text-white transition-colors"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onToggleHopPlay?.()}
                  aria-label={isHopPlaying ? "Pause HNSW playback" : "Play HNSW playback"}
                  className="rounded-full border border-[#FF2A4B]/50 bg-[#FF2A4B]/20 p-1.5 text-white hover:bg-[#FF2A4B]/35 transition-colors"
                >
                  {isHopPlaying ? (
                    <Pause className="h-3 w-3" />
                  ) : (
                    <Play className="h-3 w-3" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => onStepHop?.(1)}
                  aria-label="Step forward one HNSW hop"
                  className="rounded-full p-1 text-slate-300 hover:bg-white/10 hover:text-white transition-colors"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>

              <input
                type="range"
                min={0}
                max={Math.max(0, hopTrace.length - 1)}
                value={activeIdx}
                onChange={(e) => onScrubHop?.(Number(e.target.value))}
                aria-label="Scrub HNSW search hop"
                className="w-28 sm:w-40 accent-[#FF2A4B] cursor-pointer"
              />

              <span className="font-mono text-[10px] text-white tabular-nums whitespace-nowrap">
                Hop {activeIdx + 1} / {hopTrace.length}
              </span>

              <span className="rounded-full border border-[#00E5FF]/35 bg-[#00E5FF]/12 px-2 py-0.5 font-mono text-[10px] text-[#00E5FF] whitespace-nowrap">
                L{activeHop.layer}
              </span>

              <span className="hidden sm:inline font-mono text-[10px] text-slate-300 tabular-nums whitespace-nowrap">
                Best Cos: <strong className="text-emerald-300">{bestCos.toFixed(4)}</strong>
              </span>
            </div>
          </div>
        );
      })()}
      <DevConsoleDrawer
        open={devConsoleOpen}
        entry={lastApiCall}
        onClose={() => onCloseDevConsole?.()}
      />
    </div>
  );
}
