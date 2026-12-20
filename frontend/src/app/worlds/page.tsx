import type { Metadata } from "next";
import { Suspense } from "react";
import { Loader2 } from "lucide-react";
import { WorldsGallery } from "@/components/worlds/WorldsGallery";

export const metadata: Metadata = {
  title: "Worlds & CSV Studio — Subspatia",
  description:
    "Browse curated 3D vector universes or upload a custom CSV dataset.",
};

export default function WorldsPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-[#04060D]">
          <div className="liquid-glass inline-flex items-center gap-2 rounded-full px-4 py-2 font-mono text-xs text-[#00E5FF]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>Loading Worlds...</span>
          </div>
        </div>
      }
    >
      <WorldsGallery />
    </Suspense>
  );
}
