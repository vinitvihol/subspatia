import type { Metadata } from "next";
import { Navbar } from "@/components/Navbar";
import { CustomCursor } from "@/components/chrome/CustomCursor";
import { RiftTransition } from "@/components/chrome/RiftTransition";
import { CommandPalette } from "@/components/chrome/CommandPalette";
import "./globals.css";

export const metadata: Metadata = {
  title: "Subspatia — 3D Vector Space & Custom HNSW Search",
  description:
    "Explore semantic vector worlds in 60 FPS WebGL with a pure-NumPy HNSW search engine, hop-traced Neon Red lasers, and a strict $0/month stack.",
  openGraph: {
    title: "Subspatia — 3D Vector Space & Custom HNSW Search",
    description:
      "Interactive 60 FPS 3D vector universe powered by ONNX fastembed, pure-NumPy HNSW, and binary CDN coordinate streaming.",
    url: "https://subspatia.vercel.app",
    siteName: "Subspatia",
    type: "website",
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
    title: "Subspatia — 3D Vector Space & Custom HNSW Search",
    description:
      "60 FPS WebGL vector universe & custom pure-NumPy HNSW search engine on a $0/month stack.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="preconnect"
          href="https://fonts.gstatic.com"
          crossOrigin="anonymous"
        />
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Outfit:wght@300;400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap"
        />
      </head>
      <body className="min-h-screen bg-[#04060D] text-[#E6EDF7] font-sans antialiased selection:bg-[#00E5FF]/25 selection:text-white">
        <Navbar />
        <CommandPalette />
        <RiftTransition />
        <CustomCursor />
        {children}
      </body>
    </html>
  );
}
