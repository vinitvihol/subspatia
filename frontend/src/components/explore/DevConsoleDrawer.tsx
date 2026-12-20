"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Check, Code2, Copy, X } from "lucide-react";

export interface DevConsoleEntry {
  endpoint: string;
  method: "GET" | "POST";
  url: string;
  requestBody: Record<string, unknown> | null;
  responseBody: unknown;
  timestamp: string;
  latencyMs?: number;
}

interface DevConsoleDrawerProps {
  open: boolean;
  entry: DevConsoleEntry | null;
  onClose: () => void;
}

type SnippetTab = "curl" | "python" | "json";

const MAX_JSON_CHARS = 8000;

function buildCurl(entry: DevConsoleEntry): string {
  if (entry.method === "GET") {
    return `curl -s "${entry.url}"`;
  }
  const body = JSON.stringify(entry.requestBody ?? {});
  return `curl -s -X POST "${entry.url}" \\\n  -H "Content-Type: application/json" \\\n  -d '${body}'`;
}

function buildPython(entry: DevConsoleEntry): string {
  if (entry.method === "GET") {
    return `import requests\n\nresp = requests.get("${entry.url}", timeout=10)\nresp.raise_for_status()\nprint(resp.json())`;
  }
  const payload = JSON.stringify(entry.requestBody ?? {}, null, 2)
    .replace(/\btrue\b/g, "True")
    .replace(/\bfalse\b/g, "False")
    .replace(/\bnull\b/g, "None");
  return `import requests\n\npayload = ${payload}\nresp = requests.post("${entry.url}", json=payload, timeout=10)\nresp.raise_for_status()\nprint(resp.json())`;
}

function buildJson(entry: DevConsoleEntry): string {
  try {
    const raw = JSON.stringify(entry.responseBody, null, 2);
    if (raw.length <= MAX_JSON_CHARS) return raw;
    return `${raw.slice(0, MAX_JSON_CHARS)}\n\n... (truncated for readability — ${raw.length.toLocaleString()} total chars)`;
  } catch {
    return String(entry.responseBody ?? "");
  }
}

export function DevConsoleDrawer({
  open,
  entry,
  onClose,
}: DevConsoleDrawerProps) {
  const [tab, setTab] = useState<SnippetTab>("curl");
  const [copied, setCopied] = useState(false);

  const snippet = entry
    ? tab === "curl"
      ? buildCurl(entry)
      : tab === "python"
        ? buildPython(entry)
        : buildJson(entry)
    : "";

  const handleCopy = () => {
    if (!snippet) return;
    void navigator.clipboard?.writeText(snippet).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    });
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.aside
          initial={{ opacity: 0, x: 28 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: 28 }}
          transition={{ duration: 0.2, ease: "easeOut" }}
          className="liquid-glass pointer-events-auto fixed right-4 bottom-4 top-[4.5rem] z-40 flex w-[calc(100vw-2rem)] max-w-[420px] flex-col overflow-hidden rounded-2xl border border-[#00E5FF]/30 shadow-[0_0_40px_rgba(4,6,13,0.85)]"
        >
          <div className="flex items-center justify-between border-b border-white/[0.08] px-4 py-3">
            <div className="min-w-0">
              <div className="inline-flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.16em] text-[#00E5FF]">
                <Code2 className="h-3.5 w-3.5" />
                <span>Live API Console</span>
              </div>
              {entry && (
                <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-slate-300">
                  <span className="rounded bg-[#2563EB]/30 px-1.5 py-0.5 text-[#93C5FD]">
                    {entry.method}
                  </span>
                  <span className="truncate text-white">{entry.endpoint}</span>
                  {entry.latencyMs !== undefined && (
                    <span className="shrink-0 text-emerald-300">
                      {entry.latencyMs.toFixed(2)} ms
                    </span>
                  )}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close API console"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-white/[0.08] hover:text-white transition-colors"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {!entry ? (
            <div className="flex flex-1 flex-col items-center justify-center px-6 text-center">
              <Code2 className="h-8 w-8 text-slate-500" />
              <p className="mt-3 font-display text-sm font-medium text-white">
                No API calls captured yet
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-400">
                Run a Semantic Search, Blend, Analogy, Path, Drop Star, or Topology check to inspect live cURL, Python, and JSON payloads.
              </p>
            </div>
          ) : (
            <>
              <div className="flex items-center justify-between gap-2 border-b border-white/[0.08] px-4 py-2">
                <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-black/30 p-0.5">
                  {(["curl", "python", "json"] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      onClick={() => {
                        setTab(t);
                        setCopied(false);
                      }}
                      className={`rounded-md px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                        tab === t
                          ? "bg-[#00E5FF]/20 text-[#00E5FF] border border-[#00E5FF]/40"
                          : "text-slate-400 hover:text-white border border-transparent"
                      }`}
                    >
                      {t === "curl" ? "cURL" : t === "python" ? "Python" : "JSON"}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.05] px-2.5 py-1 font-mono text-[10px] text-slate-200 hover:border-[#00E5FF]/45 hover:text-white transition-colors"
                >
                  {copied ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-300" />
                      <span className="text-emerald-300">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3 text-[#00E5FF]" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>

              <pre className="flex-1 overflow-auto glass-scroll bg-[#04060D]/75 p-4 font-mono text-[11px] leading-relaxed text-slate-200 whitespace-pre-wrap break-words">
                {snippet}
              </pre>

              <div className="border-t border-white/[0.08] px-4 py-2 font-mono text-[9px] text-slate-400 flex items-center justify-between">
                <span>Captured {entry.timestamp}</span>
                <span>Zero-Torch Pure-NumPy API</span>
              </div>
            </>
          )}
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
