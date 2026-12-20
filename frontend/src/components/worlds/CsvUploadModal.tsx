"use client";

import { useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  FileSpreadsheet,
  Loader2,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  BackendUnavailableError,
  uploadCustomWorld,
} from "@/lib/api";
import { registerCustomWorld } from "@/lib/worldLoader";

interface CsvUploadModalProps {
  open: boolean;
  onClose: () => void;
  onWorldCreated: (slug: string) => void;
}

const MAX_CUSTOM_ROWS = 2500;

const SAMPLE_STARTUPS_CSV = `id,name,pitch,sector,stage
st_01,Helios Compute,Zero-carbon modular GPU inference pods powered by geothermal waste heat for sovereign AI clusters.,AI Infra,Series A
st_02,PulseGrid,Autonomous microgrid load-balancing firmware coordinating residential batteries and solar inverters in real time.,ClimateTech,Seed
st_03,TraceMesh,Deterministic replay debugger for distributed Rust and Go microservices with zero-copy eBPF capture.,DevTools,Series A
st_04,VeritasBio,Generative protein stability screening engine accelerating enzyme folding simulations for industrial catalysis.,BioTech,Series B
st_05,QuantaPay,Instant cross-border stablecoin treasury settlement rails with automated FX hedging for CFO teams.,FinTech,Series A
st_06,CortexCAD,Browser-native parametric CAD copilot compiling natural language constraints into CNC-ready STEP geometry.,Hardware,Seed
st_07,RelayOps,Self-healing Kubernetes incident runbook automation correlating Prometheus anomalies with git diffs.,DevTools,Seed
st_08,BioLoom,Programmable mycelium acoustic panels replacing petroleum foam insulation inside commercial architecture.,ClimateTech,Series A
st_09,VectorVault,Edge-first quantized HNSW embedded vector index compiled to WebAssembly for local-first desktop apps.,AI Infra,Seed
st_10,AegisBank,Real-time graph fraud detection intercepting synthetic identity ring transfers under twelve milliseconds.,FinTech,Series B
st_11,OrbitSight,Hyperspectral micro-satellite constellation mapping methane leaks and crop hydration stress every six hours.,SpaceTech,Series A
st_12,SynapseLab,Single-cell spatial transcriptomics foundation model predicting tumor microenvironment drug response.,BioTech,Series B
st_13,KubeGuard,Continuous container supply-chain attestation validating SLSA provenance and signed SBOM artifacts.,Security,Series A
st_14,LumenWeld,Computer-vision robotic TIG welding arms adapting arc current dynamically for aerospace aluminum joints.,Robotics,Series A
st_15,CarbonLedger,Automated Scope 3 emissions accounting ingesting supplier ERP invoices and maritime freight manifests.,ClimateTech,Seed
st_16,PromptDiff,Versioned LLM evaluation harness tracking regression drift, latency budgets, and hallucination slices.,AI Infra,Seed
st_17,ClearMargin,Dynamic working-capital forecasting dashboard unifying SaaS billing events with bank cash-flow feeds.,FinTech,Seed
st_18,PhotonLink,Free-space optical laser mesh terminals delivering multi-gigabit backhaul between rural hospital towers.,SpaceTech,Seed
st_19,EchoVoice,Low-latency on-device multilingual speech translation for emergency paramedics without cellular coverage.,AI Infra,Seed
st_20,DexterArm,Bimanual tendon-driven warehouse picking robot trained in physics simulation for deformable parcel handling.,Robotics,Series A
st_21,ZeroLeak,Automated secrets-rotation proxy injecting ephemeral OAuth and database tokens into CI/CD pipelines.,Security,Seed
st_22,AquaSense,Autonomous sonar buoys monitoring offshore desalination brine plumes and coastal reef oxygen levels.,ClimateTech,Seed
st_23,HelixCrop,CRISPR drought-tolerance trait discovery platform shortening staple wheat breeding cycles by four years.,BioTech,Series A
st_24,LedgerFlow,Programmable escrow smart workflows automating milestone payouts for global construction subcontractors.,FinTech,Seed`;

/** Lightweight RFC-4180 CSV parser handling quoted commas and newlines. */
function parseCsv(text: string): { headers: string[]; rows: string[][] } {
  const result: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = text[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field.trim());
      field = "";
    } else if (ch === "\n" || (ch === "\r" && next === "\n")) {
      if (ch === "\r") i++;
      row.push(field.trim());
      if (row.some((cell) => cell.length > 0)) {
        result.push(row);
      }
      row = [];
      field = "";
    } else if (ch === "\r") {
      row.push(field.trim());
      if (row.some((cell) => cell.length > 0)) {
        result.push(row);
      }
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }

  row.push(field.trim());
  if (row.some((cell) => cell.length > 0)) {
    result.push(row);
  }

  if (result.length === 0) return { headers: [], rows: [] };
  const [headers, ...rows] = result;
  return { headers, rows };
}

export function CsvUploadModal({
  open,
  onClose,
  onWorldCreated,
}: CsvUploadModalProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [worldName, setWorldName] = useState("");
  const [headers, setHeaders] = useState<string[]>([]);
  const [rows, setRows] = useState<string[][]>([]);
  const [titleCol, setTitleCol] = useState("");
  const [textCol, setTextCol] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadCsvContent = (content: string, suggestedName: string) => {
    const parsed = parseCsv(content);
    if (parsed.headers.length < 2 || parsed.rows.length === 0) {
      setError("CSV needs at least 2 columns and 5 data rows.");
      return;
    }
    setError(null);
    setHeaders(parsed.headers);
    setRows(parsed.rows);
    setWorldName((prev) => prev || suggestedName);

    const lower = parsed.headers.map((h) => h.toLowerCase());
    const tGuess =
      parsed.headers[
        Math.max(
          0,
          lower.findIndex((h) => /title|name|headline|label/.test(h))
        )
      ];
    const dIdx = lower.findIndex((h) =>
      /desc|pitch|summary|text|body|overview|bio/.test(h)
    );
    const dGuess =
      dIdx >= 0
        ? parsed.headers[dIdx]
        : parsed.headers.find((h) => h !== tGuess) || parsed.headers[0];

    setTitleCol(tGuess);
    setTextCol(dGuess);
  };

  const handleFile = (file: File) => {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please upload a .csv file.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      const baseName = file.name.replace(/\.csv$/i, "").replace(/[_-]+/g, " ");
      loadCsvContent(text, baseName);
    };
    reader.onerror = () => setError("Could not read file.");
    reader.readAsText(file);
  };

  const handleSubmit = async () => {
    if (rows.length < 5) {
      setError("Need at least 5 rows to build clusters and an HNSW graph.");
      return;
    }
    const tIdx = headers.indexOf(titleCol);
    const dIdx = headers.indexOf(textCol);
    if (tIdx < 0 || dIdx < 0) {
      setError("Select valid Title and Description columns.");
      return;
    }

    const mappedRows = rows
      .map((r, idx) => {
        const meta: Record<string, string | number | boolean | null> = {};
        headers.forEach((h, cIdx) => {
          if (cIdx !== tIdx && h.toLowerCase() !== "id" && r[cIdx]) {
            meta[h] = r[cIdx];
          }
        });
        return {
          id:
            headers.indexOf("id") >= 0 && r[headers.indexOf("id")]
              ? r[headers.indexOf("id")]
              : `csv_${idx + 1}`,
          title: (r[tIdx] || "").trim().slice(0, 240),
          description: (r[dIdx] || "").trim().slice(0, 4000),
          meta,
        };
      })
      .filter((r) => r.title.length > 0);

    setSubmitting(true);
    setError(null);
    try {
      const payload = await uploadCustomWorld({
        name: worldName.trim() || "Custom World",
        rows: mappedRows,
      });
      registerCustomWorld(payload);
      onWorldCreated(payload.slug);
    } catch (err) {
      if (err instanceof BackendUnavailableError) {
        setError(
          "FastAPI backend is offline. Start `uvicorn main:app --app-dir backend --port 8000` to embed custom CSVs."
        );
      } else {
        setError(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const previewRows = rows.slice(0, 3);
  const tIdx = headers.indexOf(titleCol);
  const dIdx = headers.indexOf(textCol);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#04060D]/80 backdrop-blur-md p-4"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 10 }}
            transition={{ duration: 0.22 }}
            className="liquid-glass relative w-full max-w-2xl rounded-3xl p-6 max-h-[90vh] overflow-y-auto glass-scroll"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#00E5FF]">
                  Custom CSV Studio · Auto-Samples &gt;2,500 Rows
                </div>
                <h2 className="mt-1 font-display text-2xl font-bold text-white">
                  Build Your Own 3D World
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white transition-colors"
                aria-label="Close CSV studio"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Drop zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files[0];
                if (f) handleFile(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed px-6 py-8 text-center transition-all ${
                dragOver
                  ? "border-[#00E5FF] bg-[#00E5FF]/10"
                  : "border-white/20 bg-white/[0.02] hover:border-[#00E5FF]/55 hover:bg-white/[0.04]"
              }`}
            >
              <Upload className="h-6 w-6 text-[#00E5FF]" />
              <p className="mt-2.5 text-sm font-medium text-white">
                Drop a CSV file here, or click to browse
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-400">
                Embedded with pure-NumPy TF-IDF + SVD/PCA + Cosine K-Means +
                HNSW
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                }}
              />
            </div>

            <div className="mt-3 flex items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => loadCsvContent(SAMPLE_STARTUPS_CSV, "Tech Startups")}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#00E5FF]/35 bg-[#00E5FF]/10 px-3 py-1.5 font-mono text-[10px] uppercase tracking-wider text-[#00E5FF] hover:bg-[#00E5FF]/20 transition-colors"
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Load Sample Startups CSV (24 rows)
              </button>
              {rows.length > 0 && (
                <span className="font-mono text-[11px] text-emerald-300">
                  {rows.length} rows parsed
                </span>
              )}
            </div>

            {headers.length > 0 && (
              <div className="mt-5 space-y-4">
                <div className="grid gap-3 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                      World Name
                    </label>
                    <input
                      type="text"
                      value={worldName}
                      onChange={(e) => setWorldName(e.target.value)}
                      placeholder="My Dataset"
                      className="w-full rounded-xl border border-white/15 bg-black/35 px-3 py-2 text-xs text-white focus:border-[#00E5FF] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                      Title Column
                    </label>
                    <select
                      value={titleCol}
                      onChange={(e) => setTitleCol(e.target.value)}
                      className="w-full rounded-xl border border-white/15 bg-[#080C18] px-3 py-2 text-xs text-white focus:border-[#00E5FF] focus:outline-none"
                    >
                      {headers.map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                      Description Column
                    </label>
                    <select
                      value={textCol}
                      onChange={(e) => setTextCol(e.target.value)}
                      className="w-full rounded-xl border border-white/15 bg-[#080C18] px-3 py-2 text-xs text-white focus:border-[#00E5FF] focus:outline-none"
                    >
                      {headers.map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* 3-row mapped preview */}
                <div className="overflow-hidden rounded-xl border border-white/10 bg-black/25">
                  <div className="border-b border-white/10 px-3 py-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    Mapped Preview (First 3 Rows)
                  </div>
                  <div className="divide-y divide-white/[0.06]">
                    {previewRows.map((r, i) => (
                      <div key={i} className="px-3 py-2 text-xs">
                        <div className="font-display font-semibold text-white">
                          {tIdx >= 0 ? r[tIdx] : "—"}
                        </div>
                        <div className="mt-0.5 truncate text-slate-400">
                          {dIdx >= 0 ? r[dIdx] : "—"}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {rows.length > MAX_CUSTOM_ROWS && (
              <div className="mt-4 rounded-xl border border-amber-400/40 bg-amber-500/10 px-3.5 py-2.5 font-mono text-xs text-amber-200">
                Large CSV detected ({rows.length.toLocaleString()} rows) — will
                automatically sample 2,500 rows for 60 FPS rendering.
              </div>
            )}

            {error && (
              <div className="mt-4 rounded-xl border border-[#FF2A4B]/45 bg-[#FF2A4B]/12 px-3.5 py-2.5 font-mono text-xs text-rose-200">
                {error}
              </div>
            )}

            <div className="mt-6 flex items-center justify-end gap-3">
              <button
                type="button"
                onClick={onClose}
                className="rounded-full border border-white/15 px-4 py-2 text-xs text-slate-300 hover:bg-white/10 transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={rows.length < 5 || submitting}
                onClick={() => void handleSubmit()}
                className="inline-flex items-center gap-2 rounded-full border border-[#FF2A4B]/70 bg-[#FF2A4B]/20 px-5 py-2 font-display text-xs font-semibold text-white shadow-[0_0_24px_rgba(255,42,75,0.35)] hover:bg-[#FF2A4B]/35 disabled:opacity-45 transition-all"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Embedding & Indexing...
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3.5 w-3.5 text-[#FF2A4B]" />
                    Build & Launch World
                  </>
                )}
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
