import type { Metadata } from "next";
import { ArchitectureDocs } from "@/components/architecture/ArchitectureDocs";

export const metadata: Metadata = {
  title: "Architecture — Subspatia",
  description:
    "Interactive technical whitepaper covering Subspatia's HNSW engine, UMAP pipeline, and $0/month stack.",
};

export default function ArchitecturePage() {
  return <ArchitectureDocs />;
}
