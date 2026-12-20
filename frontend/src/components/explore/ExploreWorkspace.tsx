"use client";

import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import {
  getClusterColorHex,
  listCustomWorlds,
  loadWorld,
  WORLD_OPTIONS,
  type LoadedWorld,
  type ProjectionMode,
  type WorldId,
  type WorldOption,
} from "@/lib/worldLoader";
import {
  API_BASE_URL,
  BackendUnavailableError,
  blendConcepts,
  fetchNodeNeighbors,
  fetchTopology,
  projectThought,
  semanticSearch,
  solveAnalogy,
  traceSemanticPath,
  wakeBackendWithRetry,
  type AnalogyResponse,
  type BlendResponse,
  type HopTraceEntry,
  type PathResponse,
  type ProjectResponse,
  type TopologyResponse,
} from "@/lib/api";
import type { DevConsoleEntry } from "./DevConsoleDrawer";
import {
  CURATED_SEARCH_QUERY,
  GuidedDock,
  type DockMode,
} from "./GuidedDock";
import {
  DEFAULT_CAMERA_POSITION,
  DEFAULT_CAMERA_TARGET,
  type CameraGoal,
  type HoverPayload,
} from "./UniverseCanvas";
import {
  ExploreHUD,
  type SearchPreviewItem,
  type SearchTelemetry,
} from "./ExploreHUD";
import { NodeInspectorCard } from "./NodeInspectorCard";

const UniverseCanvas = dynamic(() => import("./UniverseCanvas"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center bg-[#04060D]">
      <div className="liquid-glass inline-flex items-center gap-2.5 rounded-full px-4 py-2 font-mono text-xs text-[#00E5FF]">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        <span>Initializing WebGL Universe...</span>
      </div>
    </div>
  ),
});

function computeFocusCameraGoal(
  coords: [number, number, number],
  distance: number,
  nonce: number
): CameraGoal {
  const [x, y, z] = coords;
  const len = Math.hypot(x, y, z);
  const dx = len > 0.25 ? x / len : 0.3;
  const dy = len > 0.25 ? y / len : 0.25;
  const dz = len > 0.25 ? z / len : 1.0;

  return {
    target: [x, y, z],
    position: [
      x + dx * distance,
      y + dy * distance + 1.1,
      z + dz * distance,
    ],
    nonce,
  };
}

export function ExploreWorkspace() {
  const searchParams = useSearchParams();
  const initialWorldParam = searchParams.get("world") || "cinema";
  const initialModeParam =
    searchParams.get("mode") === "pca" ? "pca" : "umap";
  const initialDemoParam = searchParams.get("demo") as DockMode;

  const [worldOptions, setWorldOptions] = useState<readonly WorldOption[]>(WORLD_OPTIONS);
  const [activeWorldId, setActiveWorldId] = useState<WorldId>(initialWorldParam);
  const [world, setWorld] = useState<LoadedWorld | null>(null);
  const [loadingWorld, setLoadingWorld] = useState<WorldId | null>(initialWorldParam);
  const [error, setError] = useState<string | null>(null);

  const [projection, setProjection] = useState<ProjectionMode>(initialModeParam);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [hoverInfo, setHoverInfo] = useState<HoverPayload | null>(null);
  const [activeCluster, setActiveCluster] = useState<number | null>(null);
  const [timeWindowDays, setTimeWindowDays] = useState(0);
  const [showLabels, setShowLabels] = useState(true);
  const [graphXRay, setGraphXRay] = useState(false);
  const [graphXRayNeighbors, setGraphXRayNeighbors] = useState<number[] | null>(null);
  // Topology mode state
  const [topologyMode, setTopologyMode] = useState(false);
  const [topologyData, setTopologyData] = useState<TopologyResponse | null>(null);
  const [topologyLoading, setTopologyLoading] = useState(false);
  // Hybrid metadata filter state
  const [filterClusters, setFilterClusters] = useState<Set<number>>(() => new Set());
  const [filterYearRange, setFilterYearRange] = useState<[number, number] | null>(null);
  // Live Developer Console state
  const [devConsoleOpen, setDevConsoleOpen] = useState(false);
  const [lastApiCall, setLastApiCall] = useState<DevConsoleEntry | null>(null);
  const [copiedLink, setCopiedLink] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [cameraPos, setCameraPos] = useState<[number, number, number]>(
    DEFAULT_CAMERA_POSITION
  );
  const [cameraGoal, setCameraGoal] = useState<CameraGoal | null>(null);

  // Guided Showcase Dock & Vector-Math Lab state
  const [dockMode, setDockMode] = useState<DockMode>(null);
  const [dockError, setDockError] = useState<string | null>(null);
  const [blendA, setBlendA] = useState(0);
  const [blendB, setBlendB] = useState(12);
  const [blendAlpha, setBlendAlpha] = useState(0.5);
  const [blendResult, setBlendResult] = useState<BlendResponse | null>(null);
  const [blendLoading, setBlendLoading] = useState(false);
  const [blendSubTab, setBlendSubTab] = useState<"blend" | "analogy">("blend");
  const [analogyA, setAnalogyA] = useState(0);
  const [analogyB, setAnalogyB] = useState(12);
  const [analogyC, setAnalogyC] = useState(24);
  const [analogyResult, setAnalogyResult] = useState<AnalogyResponse | null>(null);
  const [analogyLoading, setAnalogyLoading] = useState(false);
  const [pathStart, setPathStart] = useState(0);
  const [pathEnd, setPathEnd] = useState(24);
  const [pathResult, setPathResult] = useState<PathResponse | null>(null);
  const [pathNonce, setPathNonce] = useState(0);
  const [pathLoading, setPathLoading] = useState(false);
  const [projectText, setProjectText] = useState("");
  const [projectResult, setProjectResult] = useState<ProjectResponse | null>(null);
  const [projectLoading, setProjectLoading] = useState(false);
  const demoTriggeredRef = useRef(false);

  // Live HNSW semantic search state
  const [backendStatus, setBackendStatus] = useState<
    "checking" | "waking" | "online" | "offline"
  >("checking");
  const [isSearching, setIsSearching] = useState(false);
  const [searchVisitedHops, setSearchVisitedHops] = useState<number[] | null>(
    null
  );
  const [searchTopIndices, setSearchTopIndices] = useState<Set<number> | null>(
    null
  );
  const [searchScores, setSearchScores] = useState<Map<number, number>>(
    () => new Map()
  );
  const [searchMatchedTerms, setSearchMatchedTerms] = useState<Map<number, string[]>>(
    () => new Map()
  );
  const [excludedTerms, setExcludedTerms] = useState<string[]>([]);
  const [searchHopTrace, setSearchHopTrace] = useState<HopTraceEntry[] | null>(null);
  const [scrubHopIndex, setScrubHopIndex] = useState<number | null>(null);
  const [isHopPlaying, setIsHopPlaying] = useState(false);
  const [searchTelemetry, setSearchTelemetry] =
    useState<SearchTelemetry | null>(null);
  const [searchModeNote, setSearchModeNote] = useState<string | null>(null);
  const [searchNonce, setSearchNonce] = useState(0);

  const goalNonceRef = useRef(0);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const searchAbortRef = useRef<AbortController | null>(null);

  const clearSemanticState = useCallback(() => {
    searchAbortRef.current?.abort();
    searchAbortRef.current = null;
    setIsSearching(false);
    setSearchVisitedHops(null);
    setSearchTopIndices(null);
    setSearchScores(new Map());
    setSearchMatchedTerms(new Map());
    setExcludedTerms([]);
    setSearchHopTrace(null);
    setScrubHopIndex(null);
    setIsHopPlaying(false);
    setSearchTelemetry(null);
    setSearchModeNote(null);
  }, []);

  const clearVectorMathOverlays = useCallback(() => {
    setBlendResult(null);
    setAnalogyResult(null);
    setPathResult(null);
    setProjectResult(null);
    setDockError(null);
    setDockMode(null);
  }, []);

  const handleClearSemanticSearch = useCallback(() => {
    clearSemanticState();
    clearVectorMathOverlays();
    setSearchQuery("");
    setSelectedIndex(null);
  }, [clearSemanticState, clearVectorMathOverlays]);

  const handleSelectWorld = useCallback(
    async (id: WorldId) => {
      clearSemanticState();
      clearVectorMathOverlays();
      setGraphXRayNeighbors(null);
      setTopologyMode(false);
      setTopologyData(null);
      setFilterClusters(new Set());
      setFilterYearRange(null);
      setLoadingWorld(id);
      setError(null);
      try {
        const loaded = await loadWorld(id);
        setActiveWorldId(id);
        setWorld(loaded);
        setSelectedIndex(null);
        setHoverInfo(null);
        setActiveCluster(null);
        setSearchQuery("");
        // Pick two default nodes from distinct clusters for Blend & Path labs
        const idxA = 0;
        const firstCluster = loaded.clusters[0];
        let idxB = Math.min(12, Math.max(0, loaded.count - 1));
        for (let i = 1; i < loaded.count; i++) {
          if (loaded.clusters[i] !== firstCluster && loaded.clusters[i] >= 0) {
            idxB = i;
            break;
          }
        }
        setBlendA(idxA);
        setBlendB(idxB);
        setPathStart(idxA);
        setPathEnd(idxB);
        // Pick a smart 3rd node from a distinct cluster for Analogy (A - B + C)
        const cB = loaded.clusters[idxB];
        let idxC = Math.min(24, Math.max(0, loaded.count - 1));
        for (let i = 1; i < loaded.count; i++) {
          if (
            loaded.clusters[i] !== firstCluster &&
            loaded.clusters[i] !== cB &&
            loaded.clusters[i] >= 0
          ) {
            idxC = i;
            break;
          }
        }
        setAnalogyA(idxA);
        setAnalogyB(idxB);
        setAnalogyC(idxC);
        goalNonceRef.current += 1;
        setCameraGoal({
          position: DEFAULT_CAMERA_POSITION,
          target: DEFAULT_CAMERA_TARGET,
          nonce: goalNonceRef.current,
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load world");
      } finally {
        setLoadingWorld(null);
      }
    },
    [clearSemanticState, clearVectorMathOverlays]
  );

  // Sync ?world=<slug>&mode=<umap|pca> to URL for instant shareable links
  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    url.searchParams.set("world", activeWorldId);
    url.searchParams.set("mode", projection);
    window.history.replaceState({}, "", url.toString());
  }, [activeWorldId, projection]);

  const handleCopyLink = useCallback(() => {
    if (typeof window === "undefined") return;
    void navigator.clipboard?.writeText(window.location.href).then(() => {
      setCopiedLink(true);
      window.setTimeout(() => setCopiedLink(false), 1800);
    });
  }, []);

  // Graph X-Ray: fetch real Layer-0 HNSW edges for the selected node
  useEffect(() => {
    if (!graphXRay || selectedIndex === null || !world) {
      setGraphXRayNeighbors(null);
      return;
    }
    let active = true;
    void fetchNodeNeighbors(world.id, selectedIndex).then((res) => {
      if (active) {
        setGraphXRayNeighbors(res ? res.neighbors : null);
      }
    });
    return () => {
      active = false;
    };
  }, [graphXRay, selectedIndex, world]);

  useEffect(() => {
    const custom = listCustomWorlds();
    setWorldOptions([...WORLD_OPTIONS, ...custom]);
    void handleSelectWorld(initialWorldParam);
  }, [handleSelectWorld, initialWorldParam]);

  useEffect(() => {
    const controller = new AbortController();
    void wakeBackendWithRetry(() => {
      if (!controller.signal.aborted) {
        setBackendStatus("waking");
      }
    }, controller.signal).then((health) => {
      if (!controller.signal.aborted) {
        setBackendStatus(health ? "online" : "offline");
      }
    });
    return () => controller.abort();
  }, []);

  const handleResetCamera = useCallback(() => {
    goalNonceRef.current += 1;
    setCameraGoal({
      position: DEFAULT_CAMERA_POSITION,
      target: DEFAULT_CAMERA_TARGET,
      nonce: goalNonceRef.current,
    });
  }, []);

  const handleSelectNode = useCallback(
    (index: number, coords: [number, number, number]) => {
      setSelectedIndex(index);
      goalNonceRef.current += 1;
      setCameraGoal(computeFocusCameraGoal(coords, 6.2, goalNonceRef.current));
    },
    []
  );

  const handleFocusCoords = useCallback((coords: [number, number, number]) => {
    goalNonceRef.current += 1;
    setCameraGoal(computeFocusCameraGoal(coords, 6.2, goalNonceRef.current));
  }, []);

  const handleSelectCluster = useCallback(
    (clusterId: number | null) => {
      setActiveCluster(clusterId);
      if (clusterId === null || !world) return;
      const cluster = world.clusterMap.get(clusterId);
      if (!cluster) return;
      goalNonceRef.current += 1;
      setCameraGoal(
        computeFocusCameraGoal(cluster.centroid, 12.0, goalNonceRef.current)
      );
    },
    [world]
  );

  // Compute numeric year bounds dynamically from loaded world metadata
  const yearBounds = useMemo<[number, number] | null>(() => {
    if (!world) return null;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < world.meta.items.length; i++) {
      const yVal = world.meta.items[i].meta.year;
      const y = typeof yVal === "number" ? Math.round(yVal) : Number.NaN;
      if (!Number.isNaN(y) && y >= 1800 && y <= 2100) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    return minY < Infinity && maxY > minY ? [minY, maxY] : null;
  }, [world]);

  const effectiveYearRange = filterYearRange ?? yearBounds;

  const isYearFiltered =
    yearBounds !== null &&
    filterYearRange !== null &&
    (filterYearRange[0] > yearBounds[0] || filterYearRange[1] < yearBounds[1]);

  const activeFilterCount =
    filterClusters.size + (isYearFiltered ? 1 : 0);

  const metadataFilterIndices = useMemo<Set<number> | null>(() => {
    if (!world || activeFilterCount === 0) return null;
    const set = new Set<number>();
    for (let i = 0; i < world.meta.items.length; i++) {
      const it = world.meta.items[i];
      if (filterClusters.size > 0 && !filterClusters.has(it.cluster)) {
        continue;
      }
      if (isYearFiltered && filterYearRange) {
        const yVal = it.meta.year;
        const y = typeof yVal === "number" ? Math.round(yVal) : Number.NaN;
        if (Number.isNaN(y) || y < filterYearRange[0] || y > filterYearRange[1]) {
          continue;
        }
      }
      set.add(i);
    }
    return set;
  }, [world, activeFilterCount, filterClusters, isYearFiltered, filterYearRange]);

  const handleToggleFilterCluster = useCallback((cid: number) => {
    setFilterClusters((prev) => {
      const next = new Set(prev);
      if (next.has(cid)) {
        next.delete(cid);
      } else {
        next.add(cid);
      }
      return next;
    });
  }, []);

  const handleClearFilters = useCallback(() => {
    setFilterClusters(new Set());
    setFilterYearRange(null);
  }, []);

  const recordApiCall = useCallback(
    (
      endpoint: string,
      method: "GET" | "POST",
      requestBody: Record<string, unknown> | null,
      responseBody: unknown,
      latencyMs?: number
    ) => {
      setLastApiCall({
        endpoint,
        method,
        url: `${API_BASE_URL}${endpoint}`,
        requestBody,
        responseBody,
        timestamp: new Date().toLocaleTimeString(),
        latencyMs,
      });
    },
    []
  );

  const handleToggleTopology = useCallback(async () => {
    if (!world) return;
    if (topologyMode) {
      setTopologyMode(false);
      return;
    }
    setTopologyMode(true);
    if (topologyData && topologyData.world === world.id) {
      return;
    }
    setTopologyLoading(true);
    try {
      const resp = await fetchTopology(world.id);
      setTopologyData(resp);
      setBackendStatus("online");
      recordApiCall(`/topology/${world.id}`, "GET", null, resp, resp.latency_ms);
    } catch (err) {
      setTopologyMode(false);
      setSearchModeNote(
        err instanceof BackendUnavailableError
          ? "Backend offline — start FastAPI for Topology mode"
          : err instanceof Error
            ? err.message
            : "Topology unavailable"
      );
    } finally {
      setTopologyLoading(false);
    }
  }, [world, topologyMode, topologyData, recordApiCall]);

  const outlierIndices = useMemo<Set<number> | null>(() => {
    if (!topologyData) return null;
    return new Set(topologyData.outliers.map((o) => o.index));
  }, [topologyData]);

  const bridgeIndices = useMemo<Set<number> | null>(() => {
    if (!topologyData) return null;
    return new Set(topologyData.bridges.map((b) => b.index));
  }, [topologyData]);

  // Local title & metadata search filter (preview while typing + offline fallback)
  const { matchedIndices, searchPreview } = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!world || !q) {
      return {
        matchedIndices: null as Set<number> | null,
        searchPreview: [] as SearchPreviewItem[],
      };
    }

    const hits = new Set<number>();
    const preview: SearchPreviewItem[] = [];

    for (let i = 0; i < world.meta.items.length; i++) {
      if (metadataFilterIndices && !metadataFilterIndices.has(i)) continue;
      const it = world.meta.items[i];
      const titleMatch = it.title.toLowerCase().includes(q);
      const genre =
        typeof it.meta.genre === "string"
          ? it.meta.genre.toLowerCase().includes(q)
          : false;
      const topic =
        typeof it.meta.topic === "string"
          ? it.meta.topic.toLowerCase().includes(q)
          : false;

      if (titleMatch || genre || topic) {
        hits.add(i);
        if (preview.length < 6) {
          const cluster = world.clusterMap.get(it.cluster);
          preview.push({
            index: i,
            title: it.title,
            clusterLabel: cluster?.label ?? `Cluster ${it.cluster}`,
            clusterColor: getClusterColorHex(it.cluster),
          });
        }
      }
    }

    return { matchedIndices: hits, searchPreview: preview };
  }, [world, searchQuery, metadataFilterIndices]);

  const handleTriggerSemanticSearch = useCallback(async (overrideQuery?: string) => {
    const q = (overrideQuery ?? searchQuery).trim();
    if (!world || !q) return;
    if (overrideQuery !== undefined) {
      setSearchQuery(overrideQuery);
    }

    // Clear any active Blend / Analogy / Path / Drop Star overlays so modes never collide
    setBlendResult(null);
    setAnalogyResult(null);
    setPathResult(null);
    setProjectResult(null);
    setDockError(null);
    setDockMode(overrideQuery !== undefined ? "search" : null);

    searchAbortRef.current?.abort();
    const controller = new AbortController();
    searchAbortRef.current = controller;

    setIsSearching(true);
    setSearchModeNote(null);
    setIsHopPlaying(false);
    setScrubHopIndex(null);

    try {
      const resp = await semanticSearch(world.id, q, 10, 50, {
        signal: controller.signal,
        timeoutMs: 8000,
      });
      if (controller.signal.aborted) return;

      setBackendStatus("online");
      setExcludedTerms(resp.excluded_terms ?? []);
      recordApiCall(
        "/search",
        "POST",
        { world: world.id, query: q, k: 10, ef: 50 },
        resp,
        resp.hnsw_latency_ms
      );

      if (resp.oov_warning || resp.results.length === 0) {
        setSearchVisitedHops(null);
        setSearchTopIndices(null);
        setSearchScores(new Map());
        setSearchMatchedTerms(new Map());
        setSearchHopTrace(null);
        setScrubHopIndex(null);
        setSearchTelemetry(null);
        setSelectedIndex(null);
        setSearchModeNote("No matching concepts found in this world");
        return;
      }

      const topSet = new Set<number>();
      const scoreMap = new Map<number, number>();
      const termsMap = new Map<number, string[]>();
      const filteredHits = metadataFilterIndices
        ? resp.results.filter((h) => metadataFilterIndices.has(h.index))
        : resp.results;
      const displayHits = filteredHits.length > 0 ? filteredHits : resp.results;
      if (metadataFilterIndices && filteredHits.length === 0) {
        setSearchModeNote("0 results match active filters — showing unfiltered hits");
      }
      for (const hit of displayHits) {
        topSet.add(hit.index);
        scoreMap.set(hit.index, hit.score);
        if (hit.matched_terms && hit.matched_terms.length > 0) {
          termsMap.set(hit.index, hit.matched_terms);
        }
      }

      setSearchVisitedHops(resp.visited_hops);
      setSearchTopIndices(topSet);
      setSearchScores(scoreMap);
      setSearchMatchedTerms(termsMap);
      setSearchHopTrace(resp.hop_trace ?? null);
      setScrubHopIndex(null);
      setIsHopPlaying(false);
      setSearchTelemetry({
        hnswLatencyMs: resp.hnsw_latency_ms,
        bruteForceLatencyMs: resp.brute_force_latency_ms,
        speedup: resp.speedup,
        recallAtK: resp.recall_at_k,
        hopsCount: resp.hops_count,
      });
      setSearchNonce((n) => n + 1);
      setActiveCluster(null);

      if (displayHits.length > 0) {
        const bestIdx = displayHits[0].index;
        const coordsArr =
          projection === "umap" ? world.umapCoords : world.pcaCoords;
        const i3 = bestIdx * 3;
        handleSelectNode(bestIdx, [
          coordsArr[i3],
          coordsArr[i3 + 1],
          coordsArr[i3 + 2],
        ]);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (err instanceof BackendUnavailableError) {
        setBackendStatus("offline");
        setSearchVisitedHops(null);
        setSearchTopIndices(null);
        setSearchScores(new Map());
        setSearchTelemetry(null);
        setSearchModeNote("Backend offline — showing local title filter");
        if (searchPreview.length > 0) {
          const fallbackIdx = searchPreview[0].index;
          const coordsArr =
            projection === "umap" ? world.umapCoords : world.pcaCoords;
          const i3 = fallbackIdx * 3;
          handleSelectNode(fallbackIdx, [
            coordsArr[i3],
            coordsArr[i3 + 1],
            coordsArr[i3 + 2],
          ]);
        }
      } else {
        setSearchModeNote(
          err instanceof Error ? err.message : "Semantic search unavailable"
        );
      }
    } finally {
      if (searchAbortRef.current === controller) {
        searchAbortRef.current = null;
        setIsSearching(false);
      }
    }
  }, [world, searchQuery, projection, handleSelectNode, searchPreview, metadataFilterIndices, recordApiCall]);

  const handleRunBlend = useCallback(
    async (a = blendA, b = blendB, alpha = blendAlpha) => {
      if (!world) return;
      setBlendLoading(true);
      setDockError(null);
      try {
        const resp = await blendConcepts(world.id, a, b, alpha, 8);
        setBlendResult(resp);
        setAnalogyResult(null);
        setPathResult(null);
        setProjectResult(null);
        setBackendStatus("online");
        recordApiCall(
          "/blend",
          "POST",
          { world: world.id, index_a: a, index_b: b, alpha, k: 8 },
          resp,
          resp.latency_ms
        );
        goalNonceRef.current += 1;
        setCameraGoal(computeFocusCameraGoal(resp.blend_coord, 10.5, goalNonceRef.current));
      } catch (err) {
        setDockError(
          err instanceof BackendUnavailableError
            ? "Backend offline — start FastAPI to run vector blends."
            : err instanceof Error
              ? err.message
              : "Blend failed"
        );
      } finally {
        setBlendLoading(false);
      }
    },
    [world, blendA, blendB, blendAlpha, recordApiCall]
  );

  const handleRunAnalogy = useCallback(
    async (a = analogyA, b = analogyB, c = analogyC) => {
      if (!world) return;
      setAnalogyLoading(true);
      setDockError(null);
      try {
        const resp = await solveAnalogy(world.id, a, b, c, 8);
        setAnalogyResult(resp);
        setBlendResult(null);
        setPathResult(null);
        setProjectResult(null);
        setBackendStatus("online");
        recordApiCall(
          "/analogy",
          "POST",
          { world: world.id, id_a: a, id_b: b, id_c: c, k: 8 },
          resp,
          resp.latency_ms
        );
        goalNonceRef.current += 1;
        setCameraGoal(computeFocusCameraGoal(resp.target_3d, 11.5, goalNonceRef.current));
      } catch (err) {
        setDockError(
          err instanceof BackendUnavailableError
            ? "Backend offline — start FastAPI to solve vector analogies."
            : err instanceof Error
              ? err.message
              : "Analogy failed"
        );
      } finally {
        setAnalogyLoading(false);
      }
    },
    [world, analogyA, analogyB, analogyC, recordApiCall]
  );

  // HNSW playback auto-step timer
  useEffect(() => {
    if (!isHopPlaying || !searchHopTrace || searchHopTrace.length <= 1) return;
    const timer = window.setInterval(() => {
      setScrubHopIndex((prev) => {
        const curr = prev === null ? 0 : prev;
        if (curr >= searchHopTrace.length - 1) {
          setIsHopPlaying(false);
          return searchHopTrace.length - 1;
        }
        return curr + 1;
      });
    }, 130);
    return () => window.clearInterval(timer);
  }, [isHopPlaying, searchHopTrace]);

  const handleToggleHopPlay = useCallback(() => {
    if (!searchHopTrace || searchHopTrace.length <= 1) return;
    if (isHopPlaying) {
      setIsHopPlaying(false);
      return;
    }
    const maxIdx = searchHopTrace.length - 1;
    setScrubHopIndex((prev) => (prev === null || prev >= maxIdx ? 0 : prev));
    setIsHopPlaying(true);
  }, [isHopPlaying, searchHopTrace]);

  const handleStepHop = useCallback(
    (delta: number) => {
      if (!searchHopTrace || searchHopTrace.length === 0) return;
      setIsHopPlaying(false);
      const maxIdx = searchHopTrace.length - 1;
      setScrubHopIndex((prev) => {
        const curr = prev === null ? maxIdx : prev;
        return Math.min(maxIdx, Math.max(0, curr + delta));
      });
    },
    [searchHopTrace]
  );

  const handleRunPath = useCallback(
    async (start = pathStart, end = pathEnd) => {
      if (!world) return;
      setPathLoading(true);
      setDockError(null);
      try {
        const resp = await traceSemanticPath(world.id, start, end, 8);
        setPathResult(resp);
        setPathNonce((n) => n + 1);
        setBlendResult(null);
        setAnalogyResult(null);
        setProjectResult(null);
        setBackendStatus("online");
        recordApiCall(
          "/path",
          "POST",
          { world: world.id, start_index: start, end_index: end, max_hops: 8 },
          resp,
          resp.latency_ms
        );
        if (resp.path.length > 0) {
          const mid = resp.path[Math.floor(resp.path.length / 2)];
          const coordsArr = projection === "umap" ? world.umapCoords : world.pcaCoords;
          const i3 = mid * 3;
          goalNonceRef.current += 1;
          setCameraGoal(
            computeFocusCameraGoal(
              [coordsArr[i3], coordsArr[i3 + 1], coordsArr[i3 + 2]],
              14.0,
              goalNonceRef.current
            )
          );
        }
      } catch (err) {
        setDockError(
          err instanceof BackendUnavailableError
            ? "Backend offline — start FastAPI to trace paths."
            : err instanceof Error
              ? err.message
              : "Path trace failed"
        );
      } finally {
        setPathLoading(false);
      }
    },
    [world, pathStart, pathEnd, projection, recordApiCall]
  );

  const handleRunProject = useCallback(async () => {
    if (!world || !projectText.trim()) return;
    setProjectLoading(true);
    setDockError(null);
    try {
      const resp = await projectThought(world.id, projectText.trim(), 5);
      setProjectResult(resp);
      setBlendResult(null);
      setAnalogyResult(null);
      setPathResult(null);
      setBackendStatus("online");
      recordApiCall(
        "/project",
        "POST",
        { world: world.id, text: projectText.trim(), k: 5 },
        resp,
        resp.latency_ms
      );
      goalNonceRef.current += 1;
      setCameraGoal(computeFocusCameraGoal(resp.coord, 8.5, goalNonceRef.current));
    } catch (err) {
      setDockError(
        err instanceof BackendUnavailableError
          ? "Backend offline — start FastAPI to project custom thoughts."
          : err instanceof Error
            ? err.message
            : "Projection failed"
      );
    } finally {
      setProjectLoading(false);
    }
  }, [world, projectText, recordApiCall]);

  const handleSelectDockMode = useCallback(
    (mode: DockMode) => {
      setDockError(null);
      if (mode === "search" && world) {
        setDockMode("search");
        const q = CURATED_SEARCH_QUERY[world.id] ?? CURATED_SEARCH_QUERY.cinema;
        void handleTriggerSemanticSearch(q);
        return;
      }
      setDockMode(mode);
      if (mode === "blend" && world && !blendResult) {
        void handleRunBlend(blendA, blendB, blendAlpha);
      } else if (mode === "path" && world && !pathResult) {
        void handleRunPath(pathStart, pathEnd);
      }
    },
    [
      world,
      blendResult,
      pathResult,
      blendA,
      blendB,
      blendAlpha,
      pathStart,
      pathEnd,
      handleTriggerSemanticSearch,
      handleRunBlend,
      handleRunPath,
    ]
  );

  // Auto-trigger ?demo=search|blend|path|project once initial world finishes loading
  useEffect(() => {
    if (!world || !initialDemoParam || demoTriggeredRef.current) return;
    demoTriggeredRef.current = true;
    handleSelectDockMode(initialDemoParam);
  }, [world, initialDemoParam, handleSelectDockMode]);

  // Global keyboard shortcuts: Ctrl/Cmd+K focuses search, R resets camera, Escape clears laser & selection
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTyping =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.isContentEditable;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputRef.current?.focus();
        searchInputRef.current?.select();
        return;
      }

      if (!isTyping && e.key.toLowerCase() === "r") {
        e.preventDefault();
        handleResetCamera();
        return;
      }

      if (e.key === "Escape") {
        handleClearSemanticSearch();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleResetCamera, handleClearSemanticSearch]);

  const handleSelectSearchMatch = useCallback(
    (index: number) => {
      if (!world) return;
      clearVectorMathOverlays();
      const coordsArr =
        projection === "umap" ? world.umapCoords : world.pcaCoords;
      const i3 = index * 3;
      handleSelectNode(index, [
        coordsArr[i3],
        coordsArr[i3 + 1],
        coordsArr[i3 + 2],
      ]);
    },
    [world, projection, handleSelectNode, clearVectorMathOverlays]
  );

  const hoveredItem =
    world && hoverInfo && hoverInfo.index < world.meta.items.length
      ? world.meta.items[hoverInfo.index]
      : null;

  const hoveredCluster =
    world && hoveredItem ? world.clusterMap.get(hoveredItem.cluster) : undefined;

  // Compute recent (<72h or within slider window) nodes for Time-Travel Slider
  const recentIndices = useMemo(() => {
    if (!world || timeWindowDays === 0) return null;
    const nowMs = Date.now();
    const cutoffMs = timeWindowDays * 24 * 60 * 60 * 1000;
    const hits = new Set<number>();
    let hasTimestamps = false;

    for (let i = 0; i < world.meta.items.length; i++) {
      const ts = world.meta.items[i].meta.created_at;
      if (typeof ts === "string") {
        const parsed = Date.parse(ts);
        if (!Number.isNaN(parsed)) {
          hasTimestamps = true;
          if (nowMs - parsed <= cutoffMs) {
            hits.add(i);
          }
        }
      }
    }

    // For static starter worlds without created_at timestamps, highlight the newest cohort deterministically
    if (!hasTimestamps) {
      const fraction = Math.max(0.02, Math.min(0.14, (8 - timeWindowDays) * 0.018));
      const cohortCount = Math.max(4, Math.round(world.count * fraction));
      for (let i = world.count - cohortCount; i < world.count; i++) {
        if (i >= 0) hits.add(i);
      }
    }
    return hits;
  }, [world, timeWindowDays]);

  const selectedSimilarityScore =
    selectedIndex !== null ? (searchScores.get(selectedIndex) ?? null) : null;
  const selectedMatchedTerms =
    selectedIndex !== null ? (searchMatchedTerms.get(selectedIndex) ?? []) : [];

  const hasActiveSearch = searchTopIndices !== null || searchVisitedHops !== null;

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#04060D]">
      {world ? (
        <UniverseCanvas
          world={world}
          projection={projection}
          selectedIndex={selectedIndex}
          hoveredIndex={hoverInfo?.index ?? null}
          activeCluster={activeCluster}
          matchedIndices={matchedIndices}
          searchTopIndices={searchTopIndices}
          searchVisitedHops={searchVisitedHops}
          searchNonce={searchNonce}
          scrubHopIndex={scrubHopIndex}
          recentIndices={recentIndices}
          timeFilterActive={timeWindowDays > 0}
          topologyMode={topologyMode}
          outlierIndices={outlierIndices}
          bridgeIndices={bridgeIndices}
          metadataFilterIndices={metadataFilterIndices}
          showLabels={showLabels}
          blendResult={blendResult}
          analogyResult={analogyResult}
          pathResult={pathResult}
          pathNonce={pathNonce}
          projectResult={projectResult}
          graphXRayNeighbors={graphXRay ? graphXRayNeighbors : null}
          cameraGoal={cameraGoal}
          onSelectNode={handleSelectNode}
          onHoverNode={setHoverInfo}
          onCameraUpdate={setCameraPos}
          onClearSelection={() => setSelectedIndex(null)}
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center bg-[#04060D]">
          {error ? (
            <div className="liquid-glass rounded-2xl border-[#FF2A4B]/40 px-5 py-4 text-center">
              <p className="font-display text-sm font-semibold text-[#FF2A4B]">
                World Load Failed
              </p>
              <p className="mt-1 font-mono text-xs text-slate-300">{error}</p>
            </div>
          ) : (
            <div className="liquid-glass inline-flex items-center gap-2.5 rounded-full px-4 py-2 font-mono text-xs text-[#00E5FF]">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>Streaming Binary World ({activeWorldId})...</span>
            </div>
          )}
        </div>
      )}

      {world && (
        <>
          <ExploreHUD
            world={world}
            worldOptions={worldOptions}
            activeWorldId={activeWorldId}
            loadingWorld={loadingWorld}
            projection={projection}
            cameraPos={cameraPos}
            searchQuery={searchQuery}
            searchInputRef={searchInputRef}
            searchMatches={searchPreview}
            matchedCount={matchedIndices ? matchedIndices.size : null}
            activeCluster={activeCluster}
            backendStatus={backendStatus}
            isSearching={isSearching}
            hasActiveSearch={hasActiveSearch}
            searchTelemetry={searchTelemetry}
            searchModeNote={searchModeNote}
            excludedTerms={excludedTerms}
            hopTrace={searchHopTrace}
            scrubHopIndex={scrubHopIndex}
            isHopPlaying={isHopPlaying}
            onScrubHop={(idx) => {
              setIsHopPlaying(false);
              setScrubHopIndex(idx);
            }}
            onToggleHopPlay={handleToggleHopPlay}
            onStepHop={handleStepHop}
            timeWindowDays={timeWindowDays}
            recentCount={recentIndices?.size ?? 0}
            showLabels={showLabels}
            graphXRay={graphXRay}
            topologyMode={topologyMode}
            topologyLoading={topologyLoading}
            topologyData={topologyData}
            onToggleTopology={() => void handleToggleTopology()}
            filterClusters={filterClusters}
            yearBounds={yearBounds}
            filterYearRange={effectiveYearRange}
            activeFilterCount={activeFilterCount}
            filteredNodeCount={metadataFilterIndices ? metadataFilterIndices.size : world.count}
            onToggleFilterCluster={handleToggleFilterCluster}
            onYearRangeChange={setFilterYearRange}
            onClearFilters={handleClearFilters}
            devConsoleOpen={devConsoleOpen}
            lastApiCall={lastApiCall}
            onOpenDevConsole={() => setDevConsoleOpen(true)}
            onCloseDevConsole={() => setDevConsoleOpen(false)}
            onToggleLabels={() => setShowLabels((v) => !v)}
            onToggleGraphXRay={() => setGraphXRay((v) => !v)}
            onCopyLink={handleCopyLink}
            copiedLink={copiedLink}
            onTimeWindowChange={setTimeWindowDays}
            onSelectWorld={(id) => void handleSelectWorld(id)}
            onToggleProjection={setProjection}
            onSearchChange={(q) => {
              setSearchQuery(q);
              if (!q.trim()) {
                clearSemanticState();
              }
            }}
            onSelectSearchMatch={handleSelectSearchMatch}
            onTriggerSemanticSearch={() => void handleTriggerSemanticSearch()}
            onClearSemanticSearch={handleClearSemanticSearch}
            onSelectCluster={handleSelectCluster}
            onResetCamera={handleResetCamera}
          />

          <NodeInspectorCard
            world={world}
            selectedIndex={selectedIndex}
            projection={projection}
            similarityScore={selectedSimilarityScore}
            matchedTerms={selectedMatchedTerms}
            onClose={() => setSelectedIndex(null)}
            onFocus={handleFocusCoords}
          />

          <GuidedDock
            world={world}
            activeMode={dockMode}
            onSelectMode={handleSelectDockMode}
            blendA={blendA}
            blendB={blendB}
            blendAlpha={blendAlpha}
            blendResult={blendResult}
            blendLoading={blendLoading}
            onBlendChange={(a, b, alpha) => {
              setBlendA(a);
              setBlendB(b);
              setBlendAlpha(alpha);
            }}
            onRunBlend={() => void handleRunBlend()}
            blendSubTab={blendSubTab}
            onBlendSubTabChange={(tab) => {
              setBlendSubTab(tab);
              if (tab === "analogy") {
                setBlendResult(null);
              } else {
                setAnalogyResult(null);
              }
            }}
            analogyA={analogyA}
            analogyB={analogyB}
            analogyC={analogyC}
            analogyResult={analogyResult}
            analogyLoading={analogyLoading}
            onAnalogyChange={(a, b, c) => {
              setAnalogyA(a);
              setAnalogyB(b);
              setAnalogyC(c);
            }}
            onRunAnalogy={() => void handleRunAnalogy()}
            pathStart={pathStart}
            pathEnd={pathEnd}
            pathResult={pathResult}
            pathLoading={pathLoading}
            onPathChange={(s, e) => {
              setPathStart(s);
              setPathEnd(e);
            }}
            onRunPath={() => void handleRunPath()}
            projectText={projectText}
            projectResult={projectResult}
            projectLoading={projectLoading}
            onProjectTextChange={setProjectText}
            onRunProject={() => void handleRunProject()}
            dockError={dockError}
            onFocusNodeIndex={handleSelectSearchMatch}
          />
        </>
      )}

      {/* Lightweight floating hover tooltip */}
      {hoverInfo && hoveredItem && (
        <div
          className="liquid-glass pointer-events-none fixed z-50 max-w-[240px] rounded-xl px-3 py-2"
          style={{
            left: Math.min(
              hoverInfo.x + 14,
              typeof window !== "undefined"
                ? window.innerWidth - 260
                : hoverInfo.x + 14
            ),
            top: Math.max(hoverInfo.y - 12, 64),
          }}
        >
          <div className="flex items-center gap-2">
            <span
              className="h-2 w-2 shrink-0 rounded-full"
              style={{
                backgroundColor: getClusterColorHex(hoveredItem.cluster),
                boxShadow: `0 0 8px ${getClusterColorHex(hoveredItem.cluster)}`,
              }}
            />
            <span className="truncate font-display text-xs font-semibold text-white">
              {hoveredItem.title}
            </span>
          </div>
          <p className="mt-0.5 truncate pl-4 font-mono text-[9px] text-slate-300/80">
            {hoveredCluster?.label ?? `Cluster ${hoveredItem.cluster}`}
          </p>
        </div>
      )}
    </main>
  );
}
