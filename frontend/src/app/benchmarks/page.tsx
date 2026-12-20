import type { Metadata } from "next";
import { BenchmarkLab } from "@/components/benchmarks/BenchmarkLab";

export const metadata: Metadata = {
  title: "Benchmarks — Subspatia",
  description:
    "Live HNSW vs Brute-Force latency, Recall@10, and asymptotic scaling telemetry.",
};

export default function BenchmarksPage() {
  return <BenchmarkLab />;
}
