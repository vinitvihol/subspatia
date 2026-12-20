"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowRight, Menu, Search, X } from "lucide-react";

const NAV_LINKS = [
  { href: "/explore", label: "Explore" },
  { href: "/worlds", label: "Worlds" },
  { href: "/benchmarks", label: "Benchmarks" },
  { href: "/architecture", label: "Architecture" },
] as const;

export function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  const onExplore = pathname === "/explore" || pathname.startsWith("/explore/");

  useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  return (
    <header className="fixed inset-x-0 top-0 z-40 px-4 sm:px-6 pt-1.5 pointer-events-none">
      <nav className="liquid-glass pointer-events-auto mx-auto flex h-11 w-full max-w-7xl items-center justify-between rounded-full px-3 sm:px-4">
        <Link
          href="/"
          className="flex items-center gap-2.5 group focus:outline-none"
        >
          <span className="relative flex h-2.5 w-2.5">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#00E5FF] opacity-60 motion-reduce:hidden" />
            <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-[#00E5FF] shadow-[0_0_12px_rgba(0,229,255,0.9)]" />
          </span>
          <span className="font-display text-sm font-bold tracking-[0.22em] text-white group-hover:text-[#00E5FF] transition-colors">
            SUBSPATIA
          </span>
        </Link>

        <div className="hidden md:flex items-center gap-1 rounded-full bg-white/[0.03] p-1 border border-white/[0.05]">
          {NAV_LINKS.map((link) => {
            const isActive =
              pathname === link.href || pathname.startsWith(`${link.href}/`);
            return (
              <Link
                key={link.href}
                href={link.href}
                className={`px-3 py-1 rounded-full text-xs font-medium tracking-wide transition-all ${
                  isActive
                    ? "bg-[#00E5FF]/15 text-[#00E5FF] border border-[#00E5FF]/35 shadow-[0_0_16px_rgba(0,229,255,0.18)]"
                    : "text-slate-300/80 hover:text-white border border-transparent"
                }`}
              >
                {link.label}
              </Link>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          {!onExplore && (
            <button
              type="button"
              onClick={() =>
                window.dispatchEvent(new Event("subspatia:open-palette"))
              }
              aria-label="Open command palette"
              className="hidden lg:inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 font-mono text-[10px] text-slate-300 hover:border-[#00E5FF]/40 hover:text-white transition-colors"
            >
              <Search className="h-3 w-3 text-[#00E5FF]" />
              <span>Ctrl+K</span>
            </button>
          )}

          <Link
            href="/explore"
            className="hidden sm:inline-flex group items-center gap-1.5 rounded-full border border-[#FF2A4B]/55 bg-[#FF2A4B]/15 px-3.5 py-1.5 text-xs font-medium text-white shadow-[0_0_20px_rgba(255,42,75,0.32)] hover:bg-[#FF2A4B]/28 hover:border-[#FF2A4B] hover:shadow-[0_0_26px_rgba(255,42,75,0.55)] transition-all"
          >
            <span>Launch 3D App</span>
            <ArrowRight className="h-3.5 w-3.5 text-[#FF2A4B] transition-transform group-hover:translate-x-0.5" />
          </Link>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            className="inline-flex md:hidden items-center justify-center rounded-full border border-white/10 bg-white/[0.04] p-1.5 text-slate-200 hover:text-white transition-colors"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </nav>

      {/* Mobile Dropdown Menu */}
      {mobileOpen && (
        <div className="liquid-glass pointer-events-auto mx-auto mt-2 max-w-7xl rounded-2xl p-2 md:hidden">
          <div className="flex flex-col gap-1">
            {NAV_LINKS.map((link) => {
              const isActive =
                pathname === link.href || pathname.startsWith(`${link.href}/`);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={`rounded-xl px-3.5 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-[#00E5FF]/15 text-[#00E5FF]"
                      : "text-slate-200 hover:bg-white/[0.06]"
                  }`}
                >
                  {link.label}
                </Link>
              );
            })}
            <Link
              href="/explore"
              className="mt-1 inline-flex items-center justify-center gap-2 rounded-xl border border-[#FF2A4B]/55 bg-[#FF2A4B]/18 px-3.5 py-2.5 text-sm font-semibold text-white"
            >
              <span>Launch 3D App</span>
              <ArrowRight className="h-4 w-4 text-[#FF2A4B]" />
            </Link>
          </div>
        </div>
      )}
    </header>
  );
}
