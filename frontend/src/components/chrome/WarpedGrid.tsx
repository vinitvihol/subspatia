"use client";

import { useEffect, useRef } from "react";

export function WarpedGrid() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);
    let rafId = 0;

    const pointer = { x: -9999, y: -9999, tx: -9999, ty: -9999 };
    const spacing = 56;
    const radius = 185;
    const strength = 22;

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const onMove = (e: PointerEvent) => {
      pointer.tx = e.clientX;
      pointer.ty = e.clientY;
    };

    const onLeave = () => {
      pointer.tx = -9999;
      pointer.ty = -9999;
    };

    const warpPoint = (gx: number, gy: number): [number, number] => {
      const dx = gx - pointer.x;
      const dy = gy - pointer.y;
      const distSq = dx * dx + dy * dy;
      if (distSq > radius * radius || distSq < 0.01) {
        return [gx, gy];
      }
      const dist = Math.sqrt(distSq);
      const falloff = 1 - dist / radius;
      const push = falloff * falloff * strength;
      return [gx + (dx / dist) * push, gy + (dy / dist) * push];
    };

    const draw = () => {
      pointer.x += (pointer.tx - pointer.x) * 0.14;
      pointer.y += (pointer.ty - pointer.y) * 0.14;

      ctx.clearRect(0, 0, width, height);

      const cols = Math.ceil(width / spacing) + 1;
      const rows = Math.ceil(height / spacing) + 1;

      ctx.strokeStyle = "rgba(255, 255, 255, 0.055)";
      ctx.lineWidth = 1;

      // Vertical warped grid lines
      for (let c = 0; c <= cols; c++) {
        const bx = c * spacing;
        ctx.beginPath();
        for (let r = 0; r <= rows; r++) {
          const [wx, wy] = warpPoint(bx, r * spacing);
          if (r === 0) ctx.moveTo(wx, wy);
          else ctx.lineTo(wx, wy);
        }
        ctx.stroke();
      }

      // Horizontal warped grid lines
      for (let r = 0; r <= rows; r++) {
        const by = r * spacing;
        ctx.beginPath();
        for (let c = 0; c <= cols; c++) {
          const [wx, wy] = warpPoint(c * spacing, by);
          if (c === 0) ctx.moveTo(wx, wy);
          else ctx.lineTo(wx, wy);
        }
        ctx.stroke();
      }

      // Subtle coordinate dots at intersections
      for (let c = 0; c <= cols; c++) {
        const bx = c * spacing;
        for (let r = 0; r <= rows; r++) {
          const by = r * spacing;
          const dx = bx - pointer.x;
          const dy = by - pointer.y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          const near = dist < radius ? 1 - dist / radius : 0;
          const [wx, wy] = warpPoint(bx, by);
          ctx.fillStyle =
            near > 0.08
              ? `rgba(0, 229, 255, ${(0.12 + near * 0.45).toFixed(3)})`
              : "rgba(255, 255, 255, 0.12)";
          ctx.fillRect(wx - 1, wy - 1, 2, 2);
        }
      }

      rafId = window.requestAnimationFrame(draw);
    };

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("pointerleave", onLeave);
    rafId = window.requestAnimationFrame(draw);

    return () => {
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerleave", onLeave);
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 h-full w-full"
    />
  );
}
