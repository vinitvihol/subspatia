export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export interface SearchResultHit {
  index: number;
  score: number;
  matched_terms?: string[];
}

export interface HopTraceEntry {
  node_idx: number;
  layer: number;
  dist: number;
}

export interface SemanticSearchResponse {
  query: string;
  world: string;
  results: SearchResultHit[];
  visited_hops: number[];
  hops_count: number;
  hnsw_latency_ms: number;
  brute_force_latency_ms: number;
  speedup: number;
  recall_at_k: number;
  oov_warning?: boolean;
  excluded_terms?: string[];
  hop_trace?: HopTraceEntry[];
}

export interface AnalogyResponse {
  world: string;
  id_a: number;
  id_b: number;
  id_c: number;
  results: SearchResultHit[];
  target_3d: [number, number, number];
  latency_ms: number;
}

export interface TopologyOutlier {
  index: number;
  mean_similarity: number;
  degree: number;
}

export interface TopologyBridge {
  index: number;
  cross_cluster_ratio: number;
  distinct_clusters: number;
  degree: number;
}

export interface TopologyResponse {
  world: string;
  outliers: TopologyOutlier[];
  bridges: TopologyBridge[];
  latency_ms: number;
}

export interface BackendHealthResponse {
  status: string;
  rss_mb: number;
  ram_cap_mb: number;
  loaded_worlds: string[];
  db_connected: boolean;
}

export class BackendUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BackendUnavailableError";
  }
}

function createCombinedSignal(
  timeoutMs: number,
  externalSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void; timedOut: () => boolean } {
  const controller = new AbortController();
  let didTimeout = false;

  const timer = window.setTimeout(() => {
    didTimeout = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    timedOut: () => didTimeout,
    cleanup: () => {
      window.clearTimeout(timer);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    },
  };
}

export async function semanticSearch(
  world: string,
  query: string,
  k = 10,
  ef = 50,
  options?: { signal?: AbortSignal; timeoutMs?: number }
): Promise<SemanticSearchResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(
    options?.timeoutMs ?? 8000,
    options?.signal
  );

  try {
    const res = await fetch(`${API_BASE_URL}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ world, query, k, ef }),
      signal,
    });

    if (!res.ok) {
      if (res.status >= 500) {
        throw new BackendUnavailableError(`Backend error (HTTP ${res.status})`);
      }
      const detail = await res.text().catch(() => "");
      throw new Error(detail || `Search failed (HTTP ${res.status})`);
    }

    return (await res.json()) as SemanticSearchResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      if (timedOut()) {
        throw new BackendUnavailableError("Backend request timed out");
      }
      throw err;
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export interface BenchmarkRunMetric {
  ef: number;
  hnsw_latency_ms: number;
  brute_force_latency_ms: number;
  speedup: number;
  recall_at_k: number;
  hops_count: number;
}

export interface BenchmarkResponse {
  world: string;
  query: string;
  k: number;
  hnsw_latency_ms: number;
  brute_force_latency_ms: number;
  speedup: number;
  recall_at_k: number;
  hops_count: number;
  rss_mb: number;
  runs: BenchmarkRunMetric[];
}

export interface CustomWorldUploadPayload {
  name: string;
  rows?: Array<{
    id?: string;
    title: string;
    description: string;
    meta?: Record<string, string | number | boolean | null>;
  }>;
  csv_text?: string;
  title_col?: string;
  text_col?: string;
}

export interface UploadedWorldResponse {
  slug: string;
  name: string;
  count: number;
  original_row_count?: number;
  sampled?: boolean;
  updated_at: string;
  clusters: Array<{
    id: number;
    label: string;
    count: number;
    centroid: [number, number, number];
  }>;
  items: Array<{
    id: string;
    title: string;
    cluster: number;
    meta: Record<string, string | number | boolean | null>;
  }>;
  umap_coords: number[];
  pca_coords: number[];
  cluster_ids: number[];
  rss_mb: number;
}

export async function runBenchmark(
  world: string,
  query: string,
  k = 10,
  ef = 50,
  sweep = true,
  timeoutMs = 12000
): Promise<BenchmarkResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/benchmark`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ world, query, k, ef, sweep }),
      signal,
    });
    if (!res.ok) {
      if (res.status >= 500) {
        throw new BackendUnavailableError(`Backend error (HTTP ${res.status})`);
      }
      const detail = await res.text().catch(() => "");
      throw new Error(detail || `Benchmark failed (HTTP ${res.status})`);
    }
    return (await res.json()) as BenchmarkResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Benchmark request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function uploadCustomWorld(
  payload: CustomWorldUploadPayload,
  timeoutMs = 60000
): Promise<UploadedWorldResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/upload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      if (res.status >= 500) {
        throw new BackendUnavailableError(`Backend error (HTTP ${res.status})`);
      }
      throw new Error(detail || `Upload failed (HTTP ${res.status})`);
    }
    return (await res.json()) as UploadedWorldResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Upload timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function checkBackendHealth(
  timeoutMs = 3000
): Promise<BackendHealthResponse | null> {
  const { signal, cleanup } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal,
      cache: "no-store",
    });
    if (!res.ok) {
      return null;
    }
    return (await res.json()) as BackendHealthResponse;
  } catch {
    return null;
  } finally {
    cleanup();
  }
}

/**
 * Free-tier cold-start friendly health probe:
 * checks quickly (3.5s); if unavailable, signals `onWaking`, waits 4s,
 * and retries once with a longer 15s timeout while the 3D UI stays live.
 */
export async function wakeBackendWithRetry(
  onWaking?: () => void,
  signal?: AbortSignal
): Promise<BackendHealthResponse | null> {
  const first = await checkBackendHealth(3500);
  if (first || signal?.aborted) {
    return first;
  }

  onWaking?.();
  await new Promise<void>((resolve) => {
    const timer = window.setTimeout(resolve, 4000);
    signal?.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true }
    );
  });

  if (signal?.aborted) {
    return null;
  }

  return checkBackendHealth(15000);
}

export interface BlendResponse {
  world: string;
  index_a: number;
  index_b: number;
  alpha: number;
  results: SearchResultHit[];
  blend_coord: [number, number, number];
  latency_ms: number;
}

export interface PathResponse {
  world: string;
  start_index: number;
  end_index: number;
  path: number[];
  step_similarities: number[];
  hops_count: number;
  latency_ms: number;
}

export interface ProjectResponse {
  world: string;
  text: string;
  coord: [number, number, number];
  neighbors: SearchResultHit[];
  latency_ms: number;
}

export interface NodeNeighborsResponse {
  world: string;
  index: number;
  neighbors: number[];
}

export async function blendConcepts(
  world: string,
  indexA: number,
  indexB: number,
  alpha = 0.5,
  k = 8,
  timeoutMs = 8000
): Promise<BlendResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        world,
        index_a: indexA,
        index_b: indexB,
        alpha,
        k,
      }),
      signal,
    });
    if (!res.ok) {
      throw new BackendUnavailableError(`Blend failed (HTTP ${res.status})`);
    }
    return (await res.json()) as BlendResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Blend request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function traceSemanticPath(
  world: string,
  startIndex: number,
  endIndex: number,
  maxHops = 8,
  timeoutMs = 8000
): Promise<PathResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/path`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        world,
        start_index: startIndex,
        end_index: endIndex,
        max_hops: maxHops,
      }),
      signal,
    });
    if (!res.ok) {
      throw new BackendUnavailableError(`Path failed (HTTP ${res.status})`);
    }
    return (await res.json()) as PathResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Path request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function projectThought(
  world: string,
  text: string,
  k = 5,
  timeoutMs = 8000
): Promise<ProjectResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/project`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ world, text, k }),
      signal,
    });
    if (!res.ok) {
      throw new BackendUnavailableError(`Project failed (HTTP ${res.status})`);
    }
    return (await res.json()) as ProjectResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Project request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function solveAnalogy(
  world: string,
  idA: number,
  idB: number,
  idC: number,
  k = 8,
  timeoutMs = 8000
): Promise<AnalogyResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}/analogy`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        world,
        id_a: idA,
        id_b: idB,
        id_c: idC,
        k,
      }),
      signal,
    });
    if (!res.ok) {
      throw new BackendUnavailableError(`Analogy failed (HTTP ${res.status})`);
    }
    return (await res.json()) as AnalogyResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Analogy request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function fetchTopology(
  world: string,
  timeoutMs = 8000
): Promise<TopologyResponse> {
  const { signal, cleanup, timedOut } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(
      `${API_BASE_URL}/topology/${encodeURIComponent(world)}`,
      { method: "GET", signal, cache: "no-store" }
    );
    if (!res.ok) {
      throw new BackendUnavailableError(`Topology failed (HTTP ${res.status})`);
    }
    return (await res.json()) as TopologyResponse;
  } catch (err) {
    if (err instanceof BackendUnavailableError) throw err;
    if (err instanceof DOMException && err.name === "AbortError" && timedOut()) {
      throw new BackendUnavailableError("Topology request timed out");
    }
    throw new BackendUnavailableError(
      err instanceof Error ? err.message : "Backend unreachable"
    );
  } finally {
    cleanup();
  }
}

export async function fetchNodeNeighbors(
  world: string,
  nodeIndex: number,
  timeoutMs = 5000
): Promise<NodeNeighborsResponse | null> {
  const { signal, cleanup } = createCombinedSignal(timeoutMs);
  try {
    const res = await fetch(
      `${API_BASE_URL}/neighbors/${encodeURIComponent(world)}/${nodeIndex}`,
      { method: "GET", signal, cache: "no-store" }
    );
    if (!res.ok) return null;
    return (await res.json()) as NodeNeighborsResponse;
  } catch {
    return null;
  } finally {
    cleanup();
  }
}
