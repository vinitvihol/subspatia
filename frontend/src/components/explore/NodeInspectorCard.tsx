"use client";

import { motion, AnimatePresence } from "framer-motion";
import { Crosshair, Sparkles, X } from "lucide-react";
import {
  getClusterColorHex,
  type LoadedWorld,
  type ProjectionMode,
} from "@/lib/worldLoader";

interface NodeInspectorCardProps {
  world: LoadedWorld;
  selectedIndex: number | null;
  projection: ProjectionMode;
  similarityScore?: number | null;
  matchedTerms?: string[];
  onClose: () => void;
  onFocus: (coords: [number, number, number]) => void;
}

function formatMetaValue(val: string | number | boolean | null): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    return Number.isInteger(val) ? String(val) : val.toFixed(1);
  }
  return String(val);
}

export function NodeInspectorCard({
  world,
  selectedIndex,
  projection,
  similarityScore = null,
  matchedTerms = [],
  onClose,
  onFocus,
}: NodeInspectorCardProps) {
  const item =
    selectedIndex !== null && selectedIndex < world.meta.items.length
      ? world.meta.items[selectedIndex]
      : null;

  const coordsArr =
    projection === "umap" ? world.umapCoords : world.pcaCoords;

  const coords: [number, number, number] =
    selectedIndex !== null
      ? [
          coordsArr[selectedIndex * 3],
          coordsArr[selectedIndex * 3 + 1],
          coordsArr[selectedIndex * 3 + 2],
        ]
      : [0, 0, 0];

  const cluster = item ? world.clusterMap.get(item.cluster) : undefined;
  const clusterColor = item ? getClusterColorHex(item.cluster) : "#00E5FF";

  const description =
    item && typeof item.meta.description === "string"
      ? item.meta.description
      : null;

  const metaEntries = item
    ? Object.entries(item.meta).filter(
        ([key, val]) => key !== "description" && val !== null && val !== ""
      )
    : [];

  const scorePct =
    similarityScore !== null
      ? Math.max(0, Math.min(100, similarityScore * 100))
      : 0;

  return (
    <AnimatePresence>
      {item && (
        <motion.aside
          key={`${world.id}-${item.id}`}
          initial={{ opacity: 0, y: 14, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 10, scale: 0.98 }}
          transition={{ duration: 0.2, ease: "easeOut" }}
          className="liquid-glass pointer-events-auto fixed left-4 right-4 bottom-24 sm:left-auto sm:right-5 sm:top-36 sm:bottom-auto z-30 w-auto sm:w-[340px] rounded-2xl p-4"
        >
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="mb-1.5 flex items-center gap-2">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{
                    backgroundColor: clusterColor,
                    boxShadow: `0 0 10px ${clusterColor}`,
                  }}
                />
                <span className="truncate font-mono text-[10px] uppercase tracking-[0.14em] text-slate-300/90">
                  {cluster?.label ?? `Cluster ${item.cluster}`}
                </span>
              </div>
              <h2 className="font-display text-lg font-semibold leading-snug text-white">
                {item.title}
              </h2>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close inspector"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-white/[0.08] hover:text-white transition-colors"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {similarityScore !== null && (
            <div className="mt-3 rounded-xl border border-[#FF2A4B]/30 bg-[#FF2A4B]/[0.08] p-2.5">
              <div className="flex items-center justify-between font-mono text-[10px]">
                <span className="inline-flex items-center gap-1.5 uppercase tracking-[0.12em] text-slate-200">
                  <Sparkles className="h-3 w-3 text-[#FF2A4B]" />
                  Cosine Similarity
                </span>
                <span className="text-xs font-semibold text-[#00E5FF] tabular-nums">
                  {similarityScore.toFixed(4)}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{
                    width: `${scorePct.toFixed(1)}%`,
                    background:
                      "linear-gradient(90deg, #FF2A4B 0%, #00E5FF 100%)",
                  }}
                />
              </div>
            </div>
          )}

          {matchedTerms.length > 0 && (
            <div className="mt-2.5">
              <div className="mb-1.5 font-mono text-[9px] uppercase tracking-[0.16em] text-slate-400">
                Why It Matched
              </div>
              <div className="flex flex-wrap gap-1.5">
                {matchedTerms.slice(0, 4).map((term) => (
                  <span
                    key={term}
                    className="rounded-full border border-[#00E5FF]/40 bg-[#00E5FF]/12 px-2.5 py-0.5 font-mono text-[10px] text-[#00E5FF] shadow-[0_0_12px_rgba(0,229,255,0.2)]"
                  >
                    {term}
                  </span>
                ))}
              </div>
            </div>
          )}

          {description && (
            <p className="mt-3 max-h-28 overflow-y-auto glass-scroll pr-1 text-xs leading-relaxed text-slate-300/85">
              {description}
            </p>
          )}

          {metaEntries.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] text-slate-300">
                ID: {item.id}
              </span>
              {metaEntries.map(([key, value]) => (
                <span
                  key={key}
                  className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] text-slate-200"
                >
                  <span className="text-slate-400 uppercase mr-1">
                    {key.replaceAll("_", " ")}:
                  </span>
                  {formatMetaValue(value)}
                </span>
              ))}
            </div>
          )}

          <div className="mt-4 flex items-center justify-between border-t border-white/[0.08] pt-3">
            <div className="font-mono text-[11px] text-[#00E5FF]">
              {projection.toUpperCase()} ({coords[0].toFixed(2)},{" "}
              {coords[1].toFixed(2)}, {coords[2].toFixed(2)})
            </div>

            <button
              type="button"
              onClick={() => onFocus(coords)}
              className="inline-flex items-center gap-1 rounded-lg border border-[#FF2A4B]/45 bg-[#FF2A4B]/12 px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-white hover:bg-[#FF2A4B]/25 transition-colors"
            >
              <Crosshair className="h-3 w-3 text-[#FF2A4B]" />
              Focus
            </button>
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
