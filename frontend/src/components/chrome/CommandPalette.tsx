"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  Compass,
  Cpu,
  Globe,
  Orbit,
  Search,
  Sparkles,
  Upload,
} from "lucide-react";

interface PaletteItem {
  id: string;
  label: string;
  hint: string;
  group: "Routes" | "Worlds" | "Studio";
  href: string;
  keywords: string;
  icon: typeof Orbit;
}

const PALETTE_ITEMS: readonly PaletteItem[] = [
  {
    id: "route-home",
    label: "Origin — Landing Page",
    hint: "/",
    group: "Routes",
    href: "/",
    keywords: "home landing shader hero start",
    icon: Orbit,
  },
  {
    id: "route-explore",
    label: "3D Vector Universe",
    hint: "/explore",
    group: "Routes",
    href: "/explore",
    keywords: "explore 3d universe webgl starfield search",
    icon: Compass,
  },
  {
    id: "route-worlds",
    label: "Worlds Gallery & CSV Studio",
    hint: "/worlds",
    group: "Routes",
    href: "/worlds",
    keywords: "worlds gallery carousel datasets",
    icon: Globe,
  },
  {
    id: "route-benchmarks",
    label: "Benchmarks & Telemetry Lab",
    hint: "/benchmarks",
    group: "Routes",
    href: "/benchmarks",
    keywords: "benchmarks latency recall speedup hnsw brute force",
    icon: Activity,
  },
  {
    id: "route-architecture",
    label: "System Architecture Whitepaper",
    hint: "/architecture",
    group: "Routes",
    href: "/architecture",
    keywords: "architecture docs whitepaper math umap hdbscan",
    icon: Cpu,
  },
  {
    id: "world-ai-papers",
    label: "Launch AI & Research Papers",
    hint: "ai_papers",
    group: "Worlds",
    href: "/explore?world=ai_papers",
    keywords: "ai papers transformers diffusion rl gnn vector retrieval",
    icon: Sparkles,
  },
  {
    id: "world-anime",
    label: "Launch Anime World",
    hint: "anime",
    group: "Worlds",
    href: "/explore?world=anime",
    keywords: "anime mecha psychological shonen isekai",
    icon: Sparkles,
  },
  {
    id: "world-books",
    label: "Launch Books & Philosophy",
    hint: "books",
    group: "Worlds",
    href: "/explore?world=books",
    keywords: "books philosophy stoicism existentialism economics",
    icon: Sparkles,
  },
  {
    id: "world-cinema",
    label: "Launch Cinema World",
    hint: "cinema",
    group: "Worlds",
    href: "/explore?world=cinema",
    keywords: "cinema movies films scifi noir heist",
    icon: Sparkles,
  },
  {
    id: "world-leetcode",
    label: "Launch LeetCode & DSA World",
    hint: "leetcode",
    group: "Worlds",
    href: "/explore?world=leetcode",
    keywords: "leetcode dsa algorithms dynamic programming graphs",
    icon: Sparkles,
  },
  {
    id: "world-games",
    label: "Launch Video Games World",
    hint: "games",
    group: "Worlds",
    href: "/explore?world=games",
    keywords: "games video soulslike strategy roguelike metroidvania",
    icon: Sparkles,
  },
  {
    id: "action-csv-studio",
    label: "Open Custom CSV Studio",
    hint: "Upload",
    group: "Studio",
    href: "/worlds?studio=1",
    keywords: "csv upload custom world studio import",
    icon: Upload,
  },
] as const;

export function CommandPalette() {
  const pathname = usePathname();
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const onExplore = pathname === "/explore" || pathname.startsWith("/explore/");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return PALETTE_ITEMS;
    return PALETTE_ITEMS.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.hint.toLowerCase().includes(q) ||
        item.keywords.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q)
    );
  }, [query]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query, open]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        // Keep /explore Ctrl+K strictly bound to the in-canvas semantic search bar
        if (onExplore) return;
        e.preventDefault();
        setOpen((prev) => !prev);
        return;
      }

      if (!open) return;

      if (e.key === "Escape") {
        e.preventDefault();
        setOpen(false);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIndex((prev) =>
          filtered.length > 0 ? (prev + 1) % filtered.length : 0
        );
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIndex((prev) =>
          filtered.length > 0 ? (prev - 1 + filtered.length) % filtered.length : 0
        );
      } else if (e.key === "Enter" && filtered[activeIndex]) {
        e.preventDefault();
        const target = filtered[activeIndex];
        setOpen(false);
        setQuery("");
        router.push(target.href);
      }
    };

    const onExternalOpen = () => {
      if (!onExplore) setOpen(true);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("subspatia:open-palette", onExternalOpen);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("subspatia:open-palette", onExternalOpen);
    };
  }, [onExplore, open, filtered, activeIndex, router]);

  useEffect(() => {
    if (open) {
      window.setTimeout(() => inputRef.current?.focus(), 20);
    } else {
      setQuery("");
    }
  }, [open]);

  useEffect(() => {
    if (onExplore && open) {
      setOpen(false);
    }
  }, [onExplore, open]);

  if (onExplore) return null;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          onClick={() => setOpen(false)}
          className="fixed inset-0 z-[9980] flex items-start justify-center bg-[#04060D]/75 backdrop-blur-md px-4 pt-[14vh]"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: -8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: -6 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="liquid-glass w-full max-w-lg overflow-hidden rounded-3xl border-white/15"
            role="dialog"
            aria-modal="true"
            aria-label="Global command palette"
          >
            <div className="flex items-center gap-3 border-b border-white/10 px-4 py-3.5">
              <Search className="h-4 w-4 shrink-0 text-[#00E5FF]" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Jump to route, vector world, or CSV Studio..."
                className="w-full bg-transparent text-sm text-white placeholder:text-slate-400 focus:outline-none"
              />
              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                Esc
              </kbd>
            </div>

            <div className="max-h-80 overflow-y-auto glass-scroll p-2">
              {filtered.length === 0 ? (
                <div className="py-8 text-center font-mono text-xs text-slate-400">
                  No matching commands
                </div>
              ) : (
                <ul className="space-y-0.5">
                  {filtered.map((item, idx) => {
                    const isActive = idx === activeIndex;
                    const Icon = item.icon;
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          onMouseEnter={() => setActiveIndex(idx)}
                          onClick={() => {
                            setOpen(false);
                            setQuery("");
                            router.push(item.href);
                          }}
                          className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${
                            isActive
                              ? "bg-[#00E5FF]/15 text-white border border-[#00E5FF]/35"
                              : "text-slate-300 border border-transparent hover:bg-white/[0.06]"
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-2.5">
                            <Icon
                              className={`h-4 w-4 shrink-0 ${
                                isActive ? "text-[#00E5FF]" : "text-slate-400"
                              }`}
                            />
                            <span className="truncate text-sm font-medium">
                              {item.label}
                            </span>
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-slate-400">
                            {item.hint}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            <div className="flex items-center justify-between border-t border-white/[0.08] px-4 py-2 font-mono text-[10px] text-slate-400">
              <span>↑↓ Navigate · ↵ Open</span>
              <span>Ctrl+K Palette</span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
