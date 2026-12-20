import type { UploadedWorldResponse } from "./api";

export type WorldId = string;
export type BuiltInWorldId = "cinema" | "leetcode" | "anime";
export type ProjectionMode = "umap" | "pca";

export interface WorldOption {
  id: WorldId;
  label: string;
  tagline: string;
  isCustom?: boolean;
}

export const WORLD_OPTIONS: readonly WorldOption[] = [
  { id: "ai_papers", label: "AI & Research Papers", tagline: "ML & Systems Literature" },
  { id: "anime", label: "Anime", tagline: "Series Embeddings" },
  { id: "books", label: "Books & Philosophy", tagline: "Literature & Thought" },
  { id: "cinema", label: "Cinema", tagline: "Film Semantics" },
  { id: "leetcode", label: "LeetCode & DSA", tagline: "Algorithm Topology" },
  { id: "games", label: "Video Games", tagline: "Design & Genre Atlas" },
] as const;

export const CLUSTER_PALETTE: readonly string[] = [
  "#00E5FF",
  "#2563EB",
  "#93C5FD",
  "#818CF8",
  "#F59E0B",
  "#38BDF8",
  "#A78BFA",
  "#2DD4BF",
  "#60A5FA",
  "#C084FC",
  "#FBBF24",
] as const;

export const OUTLIER_COLOR = "#FF2A4B";

export function getClusterColorHex(clusterId: number): string {
  if (clusterId < 0) {
    return OUTLIER_COLOR;
  }
  return CLUSTER_PALETTE[clusterId % CLUSTER_PALETTE.length];
}

export interface WorldCluster {
  id: number;
  label: string;
  count: number;
  centroid: [number, number, number];
}

export interface WorldItem {
  id: string;
  title: string;
  cluster: number;
  meta: Record<string, string | number | boolean | null>;
}

export interface WorldMeta {
  world: string;
  name?: string;
  count: number;
  updated_at: string;
  clusters: WorldCluster[];
  items: WorldItem[];
}

export interface LoadedWorld {
  id: WorldId;
  label?: string;
  isCustom?: boolean;
  count: number;
  umapCoords: Float32Array;
  pcaCoords: Float32Array;
  clusters: Int16Array;
  meta: WorldMeta;
  clusterMap: Map<number, WorldCluster>;
  loadTimeMs: number;
}

/**
 * Deterministic intra-cluster radial dispersion:
 * blends 0.76 * neural3d + 0.24 * pca and adds deterministic Fibonacci-sphere
 * jitter around each node so tight SubspatiaNet clusters open into lush,
 * easily clickable 3D constellations while keeping clusters distinctly separated.
 */
function disperseConstellationCoords(
  neural3d: Float32Array,
  pca: Float32Array,
  clusters: Int16Array
): Float32Array {
  const count = clusters.length;
  const blended = new Float32Array(count * 3);

  const sums = new Map<number, { x: number; y: number; z: number; n: number }>();
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const bx = 0.76 * neural3d[i3] + 0.24 * pca[i3];
    const by = 0.76 * neural3d[i3 + 1] + 0.24 * pca[i3 + 1];
    const bz = 0.76 * neural3d[i3 + 2] + 0.24 * pca[i3 + 2];
    blended[i3] = bx;
    blended[i3 + 1] = by;
    blended[i3 + 2] = bz;

    const cid = clusters[i];
    const entry = sums.get(cid) ?? { x: 0, y: 0, z: 0, n: 0 };
    entry.x += bx;
    entry.y += by;
    entry.z += bz;
    entry.n += 1;
    sums.set(cid, entry);
  }

  const out = new Float32Array(count * 3);
  const GOLDEN_ANGLE = 2.399963229728653;

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const cid = clusters[i];
    const cent = sums.get(cid)!;
    const cx = cent.x / cent.n;
    const cy = cent.y / cent.n;
    const cz = cent.z / cent.n;

    // Push cluster centroids gently outward so constellations breathe cleanly
    const rx = cx * 1.15;
    const ry = cy * 1.15;
    const rz = cz * 1.15;

    // Deterministic per-node spherical offset using golden angle + fast hash
    const h = Math.abs(Math.sin((i + 1) * 12.9898 + (cid + 2) * 78.233) * 43758.5453);
    const frac = h - Math.floor(h);
    const radius = 0.55 + Math.pow(frac, 0.7) * 1.35;
    const zUnit = 1.0 - 2.0 * ((i * 0.61803398875) % 1);
    const rXY = Math.sqrt(Math.max(0.0, 1.0 - zUnit * zUnit));
    const theta = i * GOLDEN_ANGLE;

    const ox = (blended[i3] - cx) * 0.55 + Math.cos(theta) * rXY * radius;
    const oy = (blended[i3 + 1] - cy) * 0.55 + Math.sin(theta) * rXY * radius;
    const oz = (blended[i3 + 2] - cz) * 0.55 + zUnit * radius;

    out[i3] = rx + ox;
    out[i3 + 1] = ry + oy;
    out[i3 + 2] = rz + oz;
  }

  // Re-normalize isotropically into [-10.0, 10.0]
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    if (out[i3] < minX) minX = out[i3];
    if (out[i3] > maxX) maxX = out[i3];
    if (out[i3 + 1] < minY) minY = out[i3 + 1];
    if (out[i3 + 1] > maxY) maxY = out[i3 + 1];
    if (out[i3 + 2] < minZ) minZ = out[i3 + 2];
    if (out[i3 + 2] > maxZ) maxZ = out[i3 + 2];
  }

  const cX = (minX + maxX) * 0.5;
  const cY = (minY + maxY) * 0.5;
  const cZ = (minZ + maxZ) * 0.5;
  let halfSpan = 1e-6;
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    halfSpan = Math.max(
      halfSpan,
      Math.abs(out[i3] - cX),
      Math.abs(out[i3 + 1] - cY),
      Math.abs(out[i3 + 2] - cZ)
    );
  }
  const scale = 10.0 / halfSpan;
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    out[i3] = (out[i3] - cX) * scale;
    out[i3 + 1] = (out[i3 + 1] - cY) * scale;
    out[i3 + 2] = (out[i3 + 2] - cZ) * scale;
  }

  return out;
}

const CUSTOM_STORAGE_KEY = "subspatia_custom_worlds_v1";

const worldCache = new Map<WorldId, LoadedWorld>();
const inflightCache = new Map<WorldId, Promise<LoadedWorld>>();

function buildLoadedWorldFromUpload(payload: UploadedWorldResponse): LoadedWorld {
  const clusterMap = new Map<number, WorldCluster>();
  for (const c of payload.clusters) {
    clusterMap.set(c.id, c);
  }
  return {
    id: payload.slug,
    label: payload.name,
    isCustom: true,
    count: payload.count,
    umapCoords: new Float32Array(payload.umap_coords),
    pcaCoords: new Float32Array(payload.pca_coords),
    clusters: new Int16Array(payload.cluster_ids),
    meta: {
      world: payload.slug,
      name: payload.name,
      count: payload.count,
      updated_at: payload.updated_at,
      clusters: payload.clusters,
      items: payload.items,
    },
    clusterMap,
    loadTimeMs: 0.4,
  };
}

function hydrateCustomWorldsFromSession(): void {
  if (typeof window === "undefined") return;
  try {
    const raw = window.sessionStorage.getItem(CUSTOM_STORAGE_KEY);
    if (!raw) return;
    const list = JSON.parse(raw) as UploadedWorldResponse[];
    if (!Array.isArray(list)) return;
    for (const entry of list) {
      if (entry?.slug && !worldCache.has(entry.slug)) {
        worldCache.set(entry.slug, buildLoadedWorldFromUpload(entry));
      }
    }
  } catch {
    // Ignore storage parse/quota failures cleanly
  }
}

export function registerCustomWorld(payload: UploadedWorldResponse): LoadedWorld {
  const loaded = buildLoadedWorldFromUpload(payload);
  worldCache.set(payload.slug, loaded);

  if (typeof window !== "undefined") {
    try {
      const raw = window.sessionStorage.getItem(CUSTOM_STORAGE_KEY);
      const existing = raw ? (JSON.parse(raw) as UploadedWorldResponse[]) : [];
      const filtered = Array.isArray(existing)
        ? existing.filter((e) => e.slug !== payload.slug)
        : [];
      const next = [payload, ...filtered].slice(0, 3);
      window.sessionStorage.setItem(CUSTOM_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Non-fatal if sessionStorage quota is exceeded
    }
  }

  return loaded;
}

export function listCustomWorlds(): WorldOption[] {
  hydrateCustomWorldsFromSession();
  const custom: WorldOption[] = [];
  for (const [id, world] of worldCache.entries()) {
    if (world.isCustom) {
      custom.push({
        id,
        label: world.label || id,
        tagline: "Custom CSV World",
        isCustom: true,
      });
    }
  }
  return custom;
}

export function getCachedWorld(world: WorldId): LoadedWorld | undefined {
  hydrateCustomWorldsFromSession();
  return worldCache.get(world);
}

export async function loadWorld(world: WorldId): Promise<LoadedWorld> {
  hydrateCustomWorldsFromSession();
  const cached = worldCache.get(world);
  if (cached) {
    return cached;
  }

  const inflight = inflightCache.get(world);
  if (inflight) {
    return inflight;
  }

  const promise = (async (): Promise<LoadedWorld> => {
    const base = `/worlds/${world}`;
    const fetchStart = performance.now();

    const [umapRes, pcaRes, clustersRes, metaRes] = await Promise.all([
      fetch(`${base}/umap.bin`),
      fetch(`${base}/pca.bin`),
      fetch(`${base}/clusters.bin`),
      fetch(`${base}/meta.json`),
    ]);

    if (!umapRes.ok || !pcaRes.ok || !clustersRes.ok || !metaRes.ok) {
      throw new Error(
        `Failed to load world "${world}" (status: umap=${umapRes.status}, pca=${pcaRes.status}, clusters=${clustersRes.status}, meta=${metaRes.status})`
      );
    }

    const [umapBuf, pcaBuf, clustersBuf, meta] = await Promise.all([
      umapRes.arrayBuffer(),
      pcaRes.arrayBuffer(),
      clustersRes.arrayBuffer(),
      metaRes.json() as Promise<WorldMeta>,
    ]);
    const fetchDurationMs = Math.round((performance.now() - fetchStart) * 10) / 10;

    const rawUmapCoords = new Float32Array(umapBuf);
    const pcaCoords = new Float32Array(pcaBuf);
    const clusters = new Int16Array(clustersBuf);

    if (rawUmapCoords.length !== meta.count * 3) {
      throw new Error(
        `World "${world}" umap.bin length mismatch: expected ${meta.count * 3}, got ${rawUmapCoords.length}`
      );
    }
    if (pcaCoords.length !== meta.count * 3) {
      throw new Error(
        `World "${world}" pca.bin length mismatch: expected ${meta.count * 3}, got ${pcaCoords.length}`
      );
    }
    if (clusters.length !== meta.count) {
      throw new Error(
        `World "${world}" clusters.bin length mismatch: expected ${meta.count}, got ${clusters.length}`
      );
    }

    const umapCoords = disperseConstellationCoords(rawUmapCoords, pcaCoords, clusters);

    const clusterMap = new Map<number, WorldCluster>();
    for (const c of meta.clusters) {
      clusterMap.set(c.id, c);
    }

    const loaded: LoadedWorld = {
      id: world,
      label: meta.name,
      count: meta.count,
      umapCoords,
      pcaCoords,
      clusters,
      meta,
      clusterMap,
      loadTimeMs: fetchDurationMs,
    };

    worldCache.set(world, loaded);
    return loaded;
  })().finally(() => {
    inflightCache.delete(world);
  });

  inflightCache.set(world, promise);
  return promise;
}
