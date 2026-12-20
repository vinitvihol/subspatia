"use client";

import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

interface SearchLaserProps {
  visitedHops: number[];
  coords: Float32Array;
  searchNonce: number;
  scrubHopIndex?: number | null;
}

const ANIMATION_DURATION_SEC = 1.05;

export function SearchLaser({
  visitedHops,
  coords,
  searchNonce,
  scrubHopIndex = null,
}: SearchLaserProps) {
  const tubeMeshRef = useRef<THREE.Mesh>(null);
  const sparkRef = useRef<THREE.Mesh>(null);
  const waypointsRef = useRef<THREE.InstancedMesh>(null);
  const elapsedRef = useRef(0);
  const progressRef = useRef(0);
  const totalIndicesRef = useRef(0);

  const dummy = useMemo(() => new THREE.Object3D(), []);
  const neonRedHDR = useMemo(
    () => new THREE.Color("#FF2A4B").multiplyScalar(3.2),
    []
  );
  const sparkHDR = useMemo(
    () => new THREE.Color("#FF9AAA").multiplyScalar(4.0),
    []
  );

  // Extract valid deduplicated sequential 3D points matching active UMAP/PCA coords
  const hopPoints = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    const maxNode = Math.floor(coords.length / 3);
    for (let i = 0; i < visitedHops.length; i++) {
      const idx = visitedHops[i];
      if (idx < 0 || idx >= maxNode) continue;
      const i3 = idx * 3;
      const pt = new THREE.Vector3(coords[i3], coords[i3 + 1], coords[i3 + 2]);
      if (pts.length === 0 || pts[pts.length - 1].distanceToSquared(pt) > 1e-6) {
        pts.push(pt);
      }
    }
    return pts;
  }, [visitedHops, coords]);

  const { curve, geometry } = useMemo(() => {
    if (hopPoints.length < 2) {
      return { curve: null, geometry: null };
    }
    const c = new THREE.CatmullRomCurve3(hopPoints, false, "catmullrom", 0.15);
    const tubularSegments = Math.min(Math.max(hopPoints.length * 8, 64), 480);
    const geo = new THREE.TubeGeometry(c, tubularSegments, 0.036, 6, false);
    geo.setDrawRange(0, 0);
    return { curve: c, geometry: geo };
  }, [hopPoints]);

  // Reset animation progress whenever a new search fires
  useEffect(() => {
    elapsedRef.current = 0;
    progressRef.current = 0;
    if (geometry) {
      totalIndicesRef.current = geometry.index ? geometry.index.count : 0;
      geometry.setDrawRange(0, 0);
    }
  }, [geometry, searchNonce]);

  // Dispose TubeGeometry on unmount or when regenerated
  useEffect(() => {
    return () => {
      geometry?.dispose();
    };
  }, [geometry]);

  // Position waypoint diamonds cleanly
  useEffect(() => {
    const wp = waypointsRef.current;
    if (!wp || hopPoints.length === 0) return;
    for (let i = 0; i < hopPoints.length; i++) {
      dummy.position.copy(hopPoints[i]);
      dummy.scale.setScalar(0);
      dummy.updateMatrix();
      wp.setMatrixAt(i, dummy.matrix);
    }
    wp.instanceMatrix.needsUpdate = true;
  }, [hopPoints, dummy, searchNonce]);

  useFrame((state, rawDelta) => {
    if (!curve || !geometry) return;

    const delta = Math.min(rawDelta, 0.05);
    let eased: number;
    let isAnimating: boolean;

    if (scrubHopIndex !== null && hopPoints.length > 1) {
      const targetProgress = Math.min(
        1,
        Math.max(0, scrubHopIndex / (hopPoints.length - 1))
      );
      const alpha = 1 - Math.exp(-delta * 14);
      progressRef.current += (targetProgress - progressRef.current) * alpha;
      if (Math.abs(targetProgress - progressRef.current) < 0.002) {
        progressRef.current = targetProgress;
      }
      eased = progressRef.current;
      isAnimating = Math.abs(targetProgress - eased) > 0.005;
    } else {
      elapsedRef.current = Math.min(
        elapsedRef.current + delta,
        ANIMATION_DURATION_SEC
      );
      const tRaw = elapsedRef.current / ANIMATION_DURATION_SEC;
      // Cubic ease-out for crisp initial strike and smooth lock-on at top-1 match
      eased = 1 - Math.pow(1 - tRaw, 3);
      progressRef.current = eased;
      isAnimating = tRaw < 1.0;
    }

    const totalIdx = totalIndicesRef.current;
    if (totalIdx > 0) {
      // TubeGeometry uses 6 radial segments * 6 indices per tubular ring -> align to triangle triplets
      const rawDraw = Math.floor(eased * totalIdx);
      const aligned = rawDraw - (rawDraw % 3);
      geometry.setDrawRange(0, aligned);
    }

    const spark = sparkRef.current;
    if (spark) {
      const head = curve.getPointAt(eased);
      spark.position.copy(head);
      const pulse = isAnimating
        ? 1.1 + Math.sin(state.clock.elapsedTime * 18) * 0.25
        : 0.9 + Math.sin(state.clock.elapsedTime * 5) * 0.2;
      spark.scale.setScalar(pulse);
    }

    const wp = waypointsRef.current;
    if (wp && hopPoints.length > 1) {
      const count = hopPoints.length;
      let dirty = false;
      for (let i = 0; i < count; i++) {
        const threshold = i / (count - 1);
        const targetScale =
          eased >= threshold
            ? i === count - 1
              ? 1.45
              : 0.85
            : 0.0;
        dummy.position.copy(hopPoints[i]);
        dummy.scale.setScalar(targetScale);
        dummy.updateMatrix();
        wp.setMatrixAt(i, dummy.matrix);
        dirty = true;
      }
      if (dirty) {
        wp.instanceMatrix.needsUpdate = true;
      }
    }
  });

  if (!curve || !geometry || hopPoints.length < 2) {
    return null;
  }

  return (
    <group>
      {/* Animated Neon Red HNSW laser hop path */}
      <mesh ref={tubeMeshRef} geometry={geometry} frustumCulled={false}>
        <meshBasicMaterial
          color={neonRedHDR}
          toneMapped={false}
          transparent
          opacity={0.95}
          depthWrite={false}
        />
      </mesh>

      {/* Traveling spark / lock-on head */}
      <mesh ref={sparkRef} frustumCulled={false}>
        <sphereGeometry args={[0.16, 12, 12]} />
        <meshBasicMaterial color={sparkHDR} toneMapped={false} />
      </mesh>

      {/* Single compact InstancedMesh of visited hop waypoint markers */}
      <instancedMesh
        ref={waypointsRef}
        key={`wp-${hopPoints.length}-${searchNonce}`}
        args={[undefined, undefined, hopPoints.length]}
        frustumCulled={false}
      >
        <octahedronGeometry args={[0.09, 0]} />
        <meshBasicMaterial color={neonRedHDR} toneMapped={false} />
      </instancedMesh>
    </group>
  );
}
