import type { Metadata } from "next";
import { Suspense } from "react";
import { Loader2 } from "lucide-react";
import { ExploreWorkspace } from "@/components/explore/ExploreWorkspace";

export const metadata: Metadata = {
  title: "Explore 3D Vector Universe — Subspatia",
  description:
    "Interactive 60 FPS WebGL vector space explorer with UMAP/PCA particle morphing and HNSW search lasers.",
};

export default function ExplorePage() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-[#04060D]">
          <div className="liquid-glass inline-flex items-center gap-2.5 rounded-full px-4 py-2 font-mono text-xs text-[#00E5FF]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>Loading Universe...</span>
          </div>
        </div>
      }
    >
      <ExploreWorkspace />
    </Suspense>
  );
}
