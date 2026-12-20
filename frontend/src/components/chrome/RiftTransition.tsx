"use client";

import { useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { AnimatePresence, motion } from "framer-motion";

const RIFT_ROUTES = ["/worlds", "/benchmarks", "/architecture"];

function isRiftRoute(path: string): boolean {
  return RIFT_ROUTES.some((r) => path === r || path.startsWith(`${r}/`));
}

export function RiftTransition() {
  const pathname = usePathname();
  const prevPathRef = useRef<string | null>(null);
  const [riftKey, setRiftKey] = useState<number | null>(null);

  useEffect(() => {
    const prev = prevPathRef.current;
    prevPathRef.current = pathname;

    if (prev === null || prev === pathname) return;
    if (!isRiftRoute(pathname) && !isRiftRoute(prev)) return;

    const id = Date.now();
    setRiftKey(id);
    const timer = window.setTimeout(() => {
      setRiftKey((curr) => (curr === id ? null : curr));
    }, 340);

    return () => window.clearTimeout(timer);
  }, [pathname]);

  return (
    <AnimatePresence>
      {riftKey !== null && (
        <motion.div
          key={riftKey}
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-[9990] overflow-hidden"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
        >
          {/* Upper dark glass shutter */}
          <motion.div
            className="absolute inset-x-0 top-0 h-1/2 bg-[#04060D]/90 backdrop-blur-md"
            initial={{ y: "-100%" }}
            animate={{ y: ["-100%", "0%", "-100%"] }}
            transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
          />
          {/* Lower dark glass shutter */}
          <motion.div
            className="absolute inset-x-0 bottom-0 h-1/2 bg-[#04060D]/90 backdrop-blur-md"
            initial={{ y: "100%" }}
            animate={{ y: ["100%", "0%", "100%"] }}
            transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
          />
          {/* Neon Red horizontal rift laser line */}
          <motion.div
            className="absolute inset-x-0 top-1/2 h-[2px] -translate-y-1/2 bg-gradient-to-r from-transparent via-[#FF2A4B] to-transparent shadow-[0_0_24px_rgba(255,42,75,0.95)]"
            initial={{ scaleX: 0, opacity: 0 }}
            animate={{ scaleX: [0, 1, 1.05], opacity: [0, 1, 0] }}
            transition={{ duration: 0.32, ease: "easeOut" }}
          />
        </motion.div>
      )}
    </AnimatePresence>
  );
}
