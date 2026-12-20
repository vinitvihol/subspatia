"use client";

import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { getClusterColorHex, type LoadedWorld } from "@/lib/worldLoader";
import type {
  AnalogyResponse,
  BlendResponse,
  PathResponse,
  ProjectResponse,
} from "@/lib/api";

function getCoord(coords: Float32Array, index: number): THREE.Vector3 {
  const i3 = index * 3;
  return new THREE.Vector3(coords[i3], coords[i3 + 1], coords[i3 + 2]);
}

function shortenLabel(raw: string): string {
  const parts = raw
    .split("·")
    .map((s) => s.trim())
    .filter(Boolean);
  return parts.slice(0, 2).join(" · ").toUpperCase();
}

function drawRoundedPill(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function createLabelPillTexture(
  label: string,
  color: string
): { texture: THREE.CanvasTexture; aspect: number } {
  const dpr = 2;
  const fontSize = 18;
  const padX = 16;
  const dotRadius = 5;
  const dotGap = 10;
  const height = 40;
  const fontSpec = `600 ${fontSize}px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace`;

  const measureCanvas = document.createElement("canvas");
  const measureCtx = measureCanvas.getContext("2d");
  if (measureCtx) {
    measureCtx.font = fontSpec;
  }
  const textWidth = Math.ceil(measureCtx?.measureText(label).width ?? label.length * 11);
  const width = padX * 2 + dotRadius * 2 + dotGap + textWidth;

  const canvas = document.createElement("canvas");
  canvas.width = width * dpr;
  canvas.height = height * dpr;

  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.scale(dpr, dpr);

    // Translucent dark rounded pill with crisp 1px border
    drawRoundedPill(ctx, 1, 1, width - 2, height - 2, height / 2);
    ctx.fillStyle = "rgba(8, 12, 24, 0.78)";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx.stroke();

    // Glowing cluster dot
    const dotCx = padX + dotRadius;
    const dotCy = height / 2;
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(dotCx, dotCy, dotRadius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();

    // Crisp uppercase monospace text
    ctx.font = fontSpec;
    ctx.fillStyle = "#E2E8F0";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText(label, dotCx + dotRadius + dotGap, height / 2 + 0.5);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;

  return { texture, aspect: width / height };
}

/* 1. Floating 3D Cluster Constellation Labels (Pure WebGL Sprites — zero React 19 <Html> root crash) */
export function ClusterConstellationLabels({
  world,
  coords,
  visible,
}: {
  world: LoadedWorld;
  coords: Float32Array;
  visible: boolean;
}) {
  // Build CanvasTextures once per world (reused smoothly across UMAP <-> PCA morphs)
  const labelTextures = useMemo(() => {
    const map = new Map<number, { texture: THREE.CanvasTexture; aspect: number }>();
    for (const c of world.meta.clusters) {
      if (c.id < 0) continue;
      map.set(
        c.id,
        createLabelPillTexture(shortenLabel(c.label), getClusterColorHex(c.id))
      );
    }
    return map;
  }, [world]);

  // Dispose every CanvasTexture when switching worlds or unmounting
  useEffect(() => {
    return () => {
      labelTextures.forEach(({ texture }) => texture.dispose());
    };
  }, [labelTextures]);

  const centroids = useMemo(() => {
    const sums = new Map<number, { x: number; y: number; z: number; count: number }>();
    for (let i = 0; i < world.count; i++) {
      const cid = world.clusters[i];
      if (cid < 0) continue;
      const i3 = i * 3;
      const entry = sums.get(cid) ?? { x: 0, y: 0, z: 0, count: 0 };
      entry.x += coords[i3];
      entry.y += coords[i3 + 1];
      entry.z += coords[i3 + 2];
      entry.count += 1;
      sums.set(cid, entry);
    }

    return world.meta.clusters
      .filter((c) => c.id >= 0 && sums.has(c.id) && labelTextures.has(c.id))
      .map((c) => {
        const s = sums.get(c.id)!;
        const tex = labelTextures.get(c.id)!;
        return {
          id: c.id,
          texture: tex.texture,
          aspect: tex.aspect,
          position: [
            s.x / s.count,
            s.y / s.count + 0.85,
            s.z / s.count,
          ] as [number, number, number],
        };
      });
  }, [world, coords, labelTextures]);

  const spriteRefs = useRef<Array<THREE.Sprite | null>>([]);
  const materialRefs = useRef<Array<THREE.SpriteMaterial | null>>([]);
  const tmpVec = useMemo(() => new THREE.Vector3(), []);

  useFrame(({ camera }) => {
    if (!visible) return;
    for (let i = 0; i < centroids.length; i++) {
      const sprite = spriteRefs.current[i];
      const mat = materialRefs.current[i];
      if (!sprite || !mat) continue;
      const c = centroids[i];
      const d = camera.position.distanceTo(
        tmpVec.set(c.position[0], c.position[1], c.position[2])
      );
      const h = THREE.MathUtils.clamp(d * 0.032, 0.3, 0.9);
      sprite.scale.set(h * c.aspect, h, 1);
      const opacity =
        d < 6 ? THREE.MathUtils.smoothstep(d, 2.8, 6.0) * 0.95 : 0.95;
      mat.opacity = opacity;
      sprite.visible = opacity > 0.02;
    }
  });

  if (!visible) return null;

  const spriteHeight = 0.72;

  return (
    <group>
      {centroids.map((c, idx) => (
        <sprite
          key={`${world.id}-${c.id}`}
          ref={(el) => {
            spriteRefs.current[idx] = el;
          }}
          position={c.position}
          scale={[spriteHeight * c.aspect, spriteHeight, 1]}
          raycast={() => null}
          renderOrder={5}
        >
          <spriteMaterial
            ref={(el) => {
              materialRefs.current[idx] = el;
            }}
            map={c.texture}
            transparent
            depthWrite={false}
          />
        </sprite>
      ))}
    </group>
  );
}

/* 2. Concept Blend (A + B -> Top Result) Electric Cyan Vector Triangle */
export function BlendTriangleOverlay({
  blend,
  coords,
}: {
  blend: BlendResponse;
  coords: Float32Array;
}) {
  const cyanHDR = useMemo(() => new THREE.Color("#00E5FF").multiplyScalar(2.8), []);
  const orbHDR = useMemo(() => new THREE.Color("#7DF9FF").multiplyScalar(3.4), []);
  const orbRef = useRef<THREE.Mesh>(null);

  const { edgeGeos, midpoint } = useMemo(() => {
    const maxNode = Math.floor(coords.length / 3);
    if (
      blend.index_a >= maxNode ||
      blend.index_b >= maxNode ||
      blend.results.length === 0 ||
      blend.results[0].index >= maxNode
    ) {
      return { edgeGeos: [] as THREE.TubeGeometry[], midpoint: null as THREE.Vector3 | null };
    }

    const pA = getCoord(coords, blend.index_a);
    const pB = getCoord(coords, blend.index_b);
    const pR = getCoord(coords, blend.results[0].index);
    const mid = new THREE.Vector3(...blend.blend_coord);

    const mkTube = (u: THREE.Vector3, v: THREE.Vector3, r: number) =>
      new THREE.TubeGeometry(new THREE.LineCurve3(u, v), 8, r, 6, false);

    return {
      edgeGeos: [mkTube(pA, pB, 0.04), mkTube(pA, pR, 0.032), mkTube(pB, pR, 0.032)],
      midpoint: mid,
    };
  }, [blend, coords]);

  useEffect(() => {
    return () => {
      edgeGeos.forEach((g) => g.dispose());
    };
  }, [edgeGeos]);

  useFrame((state) => {
    if (!orbRef.current) return;
    const s = 1.0 + Math.sin(state.clock.elapsedTime * 4.5) * 0.18;
    orbRef.current.scale.setScalar(s);
  });

  if (edgeGeos.length === 0 || !midpoint) return null;

  return (
    <group>
      {edgeGeos.map((g, i) => (
        <mesh key={i} geometry={g} frustumCulled={false}>
          <meshBasicMaterial
            color={cyanHDR}
            toneMapped={false}
            transparent
            opacity={0.92}
            depthWrite={false}
          />
        </mesh>
      ))}
      <mesh ref={orbRef} position={midpoint}>
        <octahedronGeometry args={[0.24, 0]} />
        <meshBasicMaterial color={orbHDR} toneMapped={false} />
      </mesh>
    </group>
  );
}

/* 3. Semantic Path ("Degrees of Meaning") Progressive Amber/Cyan Stepping Path */
export function SemanticPathOverlay({
  pathData,
  coords,
  nonce,
}: {
  pathData: PathResponse;
  coords: Float32Array;
  nonce: number;
}) {
  const amberHDR = useMemo(() => new THREE.Color("#F59E0B").multiplyScalar(3.0), []);
  const cyanHDR = useMemo(() => new THREE.Color("#00E5FF").multiplyScalar(3.2), []);
  const elapsedRef = useRef(0);
  const wpRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const points = useMemo(() => {
    const maxNode = Math.floor(coords.length / 3);
    return pathData.path
      .filter((idx) => idx >= 0 && idx < maxNode)
      .map((idx) => getCoord(coords, idx));
  }, [pathData, coords]);

  const tubeGeo = useMemo(() => {
    if (points.length < 2) return null;
    const curve = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.1);
    const geo = new THREE.TubeGeometry(curve, Math.max(points.length * 16, 48), 0.048, 6, false);
    geo.setDrawRange(0, 0);
    return geo;
  }, [points]);

  useEffect(() => {
    elapsedRef.current = 0;
    if (tubeGeo) {
      tubeGeo.setDrawRange(0, 0);
    }
    return () => {
      tubeGeo?.dispose();
    };
  }, [tubeGeo, nonce]);

  useFrame((_, rawDelta) => {
    if (!tubeGeo) return;
    elapsedRef.current = Math.min(elapsedRef.current + Math.min(rawDelta, 0.05), 1.1);
    const eased = 1 - Math.pow(1 - elapsedRef.current / 1.1, 3);
    const total = tubeGeo.index ? tubeGeo.index.count : 0;
    if (total > 0) {
      const aligned = Math.floor(eased * total);
      tubeGeo.setDrawRange(0, aligned - (aligned % 3));
    }

    const wp = wpRef.current;
    if (wp && points.length > 0) {
      for (let i = 0; i < points.length; i++) {
        const thresh = points.length > 1 ? i / (points.length - 1) : 0;
        dummy.position.copy(points[i]);
        dummy.scale.setScalar(eased >= thresh ? (i === 0 || i === points.length - 1 ? 1.6 : 1.15) : 0);
        dummy.updateMatrix();
        wp.setMatrixAt(i, dummy.matrix);
      }
      wp.instanceMatrix.needsUpdate = true;
    }
  });

  if (!tubeGeo || points.length < 2) return null;

  return (
    <group>
      <mesh geometry={tubeGeo} frustumCulled={false}>
        <meshBasicMaterial
          color={amberHDR}
          toneMapped={false}
          transparent
          opacity={0.95}
          depthWrite={false}
        />
      </mesh>
      <instancedMesh
        ref={wpRef}
        key={`sp-${points.length}-${nonce}`}
        args={[undefined, undefined, points.length]}
        frustumCulled={false}
      >
        <octahedronGeometry args={[0.16, 0]} />
        <meshBasicMaterial color={cyanHDR} toneMapped={false} />
      </instancedMesh>
    </group>
  );
}

/* 4. Projected Thought (+ Drop Star) Pulsing Gold Star + Neighbor Tethers */
export function ProjectedThoughtOverlay({
  projected,
  coords,
}: {
  projected: ProjectResponse;
  coords: Float32Array;
}) {
  const starRef = useRef<THREE.Mesh>(null);
  const goldHDR = useMemo(() => new THREE.Color("#F59E0B").multiplyScalar(3.6), []);
  const tetherHDR = useMemo(() => new THREE.Color("#FBBF24").multiplyScalar(2.0), []);

  const origin = useMemo(
    () => new THREE.Vector3(...projected.coord),
    [projected.coord]
  );

  const lineGeo = useMemo(() => {
    const maxNode = Math.floor(coords.length / 3);
    const verts: number[] = [];
    for (const hit of projected.neighbors) {
      if (hit.index < 0 || hit.index >= maxNode) continue;
      const nb = getCoord(coords, hit.index);
      verts.push(origin.x, origin.y, origin.z, nb.x, nb.y, nb.z);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    return geo;
  }, [projected, coords, origin]);

  useEffect(() => {
    return () => lineGeo.dispose();
  }, [lineGeo]);

  useFrame((state) => {
    if (!starRef.current) return;
    const t = state.clock.elapsedTime;
    starRef.current.rotation.y = t * 1.4;
    starRef.current.rotation.x = t * 0.7;
    starRef.current.scale.setScalar(1.0 + Math.sin(t * 5.0) * 0.18);
  });

  return (
    <group>
      <mesh ref={starRef} position={origin}>
        <octahedronGeometry args={[0.32, 0]} />
        <meshBasicMaterial color={goldHDR} toneMapped={false} />
      </mesh>
      <lineSegments geometry={lineGeo}>
        <lineBasicMaterial
          color={tetherHDR}
          transparent
          opacity={0.78}
          toneMapped={false}
          depthWrite={false}
        />
      </lineSegments>
    </group>
  );
}

/* 5. HNSW Graph X-Ray — Real Layer-0 Edges for Selected Node */
export function GraphXRayOverlay({
  nodeIndex,
  neighbors,
  coords,
}: {
  nodeIndex: number;
  neighbors: number[];
  coords: Float32Array;
}) {
  const edgeHDR = useMemo(() => new THREE.Color("#00E5FF").multiplyScalar(1.8), []);

  const lineGeo = useMemo(() => {
    const maxNode = Math.floor(coords.length / 3);
    if (nodeIndex < 0 || nodeIndex >= maxNode) return null;
    const src = getCoord(coords, nodeIndex);
    const verts: number[] = [];
    for (const nbIdx of neighbors) {
      if (nbIdx < 0 || nbIdx >= maxNode) continue;
      const dst = getCoord(coords, nbIdx);
      verts.push(src.x, src.y, src.z, dst.x, dst.y, dst.z);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    return geo;
  }, [nodeIndex, neighbors, coords]);

  useEffect(() => {
    return () => {
      lineGeo?.dispose();
    };
  }, [lineGeo]);

  if (!lineGeo) return null;

  return (
    <lineSegments geometry={lineGeo}>
      <lineBasicMaterial
        color={edgeHDR}
        transparent
        opacity={0.62}
        toneMapped={false}
        depthWrite={false}
      />
    </lineSegments>
  );
}

function buildArrowGeometry(start: THREE.Vector3, end: THREE.Vector3) {
  const dir = new THREE.Vector3().subVectors(end, start);
  const len = dir.length();
  if (len < 0.05) return null;
  const unit = dir.clone().normalize();
  const coneHeight = Math.min(0.45, len * 0.25);
  const shaftEnd = end.clone().addScaledVector(unit, -coneHeight * 0.8);
  const curve = new THREE.LineCurve3(start, shaftEnd);
  const tube = new THREE.TubeGeometry(curve, 12, 0.036, 8, false);
  const conePos = end.clone().addScaledVector(unit, -coneHeight * 0.5);
  const quat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    unit
  );
  return { tube, conePos, quat, coneHeight };
}

/* 6. 128D Vector Analogy (A -> B in muted rose, C -> Result in Electric Cyan) */
export function AnalogyArrowsOverlay({
  analogy,
  coords,
}: {
  analogy: AnalogyResponse;
  coords: Float32Array;
}) {
  const roseHDR = useMemo(() => new THREE.Color("#FB7185").multiplyScalar(1.9), []);
  const cyanHDR = useMemo(() => new THREE.Color("#00E5FF").multiplyScalar(3.0), []);
  const orbRef = useRef<THREE.Mesh>(null);

  const arrows = useMemo(() => {
    const maxNode = Math.floor(coords.length / 3);
    if (
      analogy.id_a >= maxNode ||
      analogy.id_b >= maxNode ||
      analogy.id_c >= maxNode
    ) {
      return null;
    }
    const pA = getCoord(coords, analogy.id_a);
    const pB = getCoord(coords, analogy.id_b);
    const pC = getCoord(coords, analogy.id_c);
    const topIdx = analogy.results[0]?.index;
    const pRes =
      topIdx !== undefined && topIdx < maxNode
        ? getCoord(coords, topIdx)
        : new THREE.Vector3(...analogy.target_3d);

    return {
      ab: buildArrowGeometry(pA, pB),
      cr: buildArrowGeometry(pC, pRes),
      pA,
      pB,
      pC,
      pRes,
    };
  }, [analogy, coords]);

  useEffect(() => {
    return () => {
      arrows?.ab?.tube.dispose();
      arrows?.cr?.tube.dispose();
    };
  }, [arrows]);

  useFrame((state) => {
    if (!orbRef.current) return;
    orbRef.current.scale.setScalar(1.0 + Math.sin(state.clock.elapsedTime * 5.2) * 0.22);
  });

  if (!arrows) return null;

  return (
    <group>
      {/* A -> B vector (muted rose) */}
      {arrows.ab && (
        <>
          <mesh geometry={arrows.ab.tube}>
            <meshBasicMaterial
              color={roseHDR}
              transparent
              opacity={0.78}
              toneMapped={false}
              depthWrite={false}
            />
          </mesh>
          <mesh position={arrows.ab.conePos} quaternion={arrows.ab.quat}>
            <coneGeometry args={[0.14, arrows.ab.coneHeight, 12]} />
            <meshBasicMaterial color={roseHDR} toneMapped={false} />
          </mesh>
        </>
      )}

      {/* C -> Result vector (Electric Cyan) */}
      {arrows.cr && (
        <>
          <mesh geometry={arrows.cr.tube}>
            <meshBasicMaterial
              color={cyanHDR}
              transparent
              opacity={0.94}
              toneMapped={false}
              depthWrite={false}
            />
          </mesh>
          <mesh position={arrows.cr.conePos} quaternion={arrows.cr.quat}>
            <coneGeometry args={[0.16, arrows.cr.coneHeight, 12]} />
            <meshBasicMaterial color={cyanHDR} toneMapped={false} />
          </mesh>
        </>
      )}

      {/* Endpoints + pulsing target orb */}
      <mesh position={arrows.pA}>
        <sphereGeometry args={[0.16, 12, 12]} />
        <meshBasicMaterial color={roseHDR} toneMapped={false} />
      </mesh>
      <mesh position={arrows.pB}>
        <sphereGeometry args={[0.15, 12, 12]} />
        <meshBasicMaterial color={roseHDR} toneMapped={false} />
      </mesh>
      <mesh position={arrows.pC}>
        <sphereGeometry args={[0.16, 12, 12]} />
        <meshBasicMaterial color={cyanHDR} toneMapped={false} />
      </mesh>
      <mesh ref={orbRef} position={arrows.pRes}>
        <sphereGeometry args={[0.24, 16, 16]} />
        <meshBasicMaterial color={cyanHDR} toneMapped={false} />
      </mesh>
    </group>
  );
}
