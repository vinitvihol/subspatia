"use client";

import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { EffectComposer, Bloom } from "@react-three/postprocessing";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  getClusterColorHex,
  type LoadedWorld,
  type ProjectionMode,
} from "@/lib/worldLoader";
import { SearchLaser } from "./SearchLaser";
import {
  AnalogyArrowsOverlay,
  BlendTriangleOverlay,
  ClusterConstellationLabels,
  GraphXRayOverlay,
  ProjectedThoughtOverlay,
  SemanticPathOverlay,
} from "./VectorMathOverlays";
import type {
  AnalogyResponse,
  BlendResponse,
  PathResponse,
  ProjectResponse,
} from "@/lib/api";

export interface HoverPayload {
  index: number;
  x: number;
  y: number;
}

export interface CameraGoal {
  position: [number, number, number];
  target: [number, number, number];
  nonce: number;
}

export const DEFAULT_CAMERA_POSITION: [number, number, number] = [0, 4, 24];
export const DEFAULT_CAMERA_TARGET: [number, number, number] = [0, 0, 0];

interface StarfieldMeshProps {
  world: LoadedWorld;
  projection: ProjectionMode;
  selectedIndex: number | null;
  hoveredIndex: number | null;
  activeCluster: number | null;
  matchedIndices: Set<number> | null;
  searchTopIndices: Set<number> | null;
  recentIndices: Set<number> | null;
  timeFilterActive: boolean;
  topologyMode?: boolean;
  outlierIndices?: Set<number> | null;
  bridgeIndices?: Set<number> | null;
  metadataFilterIndices?: Set<number> | null;
  onSelectNode: (index: number, coords: [number, number, number]) => void;
  onHoverNode: (payload: HoverPayload | null) => void;
}

function StarfieldMesh({
  world,
  projection,
  selectedIndex,
  hoveredIndex,
  activeCluster,
  matchedIndices,
  searchTopIndices,
  recentIndices,
  timeFilterActive,
  topologyMode = false,
  outlierIndices = null,
  bridgeIndices = null,
  metadataFilterIndices = null,
  onSelectNode,
  onHoverNode,
}: StarfieldMeshProps) {
  const { gl } = useThree();
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const haloRef = useRef<THREE.Mesh>(null);
  const pulseRingsRef = useRef<THREE.InstancedMesh>(null);

  // Reusable scratch objects to prevent per-frame GC allocations
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const scratchColor = useMemo(() => new THREE.Color(), []);
  const baseColors = useMemo(() => {
    const arr = new Array<THREE.Color>(world.count);
    for (let i = 0; i < world.count; i++) {
      arr[i] = new THREE.Color(getClusterColorHex(world.clusters[i]));
    }
    return arr;
  }, [world]);

  const highlightNeonRed = useMemo(() => new THREE.Color("#FF2A4B"), []);
  const highlightCyan = useMemo(() => new THREE.Color("#00E5FF"), []);
  const highlightCyanWhite = useMemo(() => new THREE.Color("#D8FCFF"), []);
  const highlightPurple = useMemo(() => new THREE.Color("#A855F7"), []);
  const highlightGold = useMemo(() => new THREE.Color("#FACC15"), []);

  const currentPositionsRef = useRef<Float32Array>(new Float32Array(0));
  const currentScalesRef = useRef<Float32Array>(new Float32Array(0));
  const initializedWorldRef = useRef<string | null>(null);
  const needsMatrixUploadRef = useRef<boolean>(true);
  const needsColorUploadRef = useRef<boolean>(true);
  const reducedMotionRef = useRef<boolean>(false);

  useEffect(() => {
    reducedMotionRef.current = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
  }, []);

  const targetCoords =
    projection === "umap" ? world.umapCoords : world.pcaCoords;

  // Initialize buffers once per world load
  useEffect(() => {
    const initial =
      projection === "umap" ? world.umapCoords : world.pcaCoords;
    currentPositionsRef.current = new Float32Array(initial);
    const scales = new Float32Array(world.count);
    scales.fill(1.0);
    currentScalesRef.current = scales;
    initializedWorldRef.current = world.id;
    needsMatrixUploadRef.current = true;
    needsColorUploadRef.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [world]);

  const recentArray = useMemo(
    () => (recentIndices ? Array.from(recentIndices) : []),
    [recentIndices]
  );

  const topologyPulseArray = useMemo(() => {
    if (!topologyMode) return [];
    const merged = new Set<number>();
    outlierIndices?.forEach((i) => merged.add(i));
    bridgeIndices?.forEach((i) => merged.add(i));
    return Array.from(merged);
  }, [topologyMode, outlierIndices, bridgeIndices]);

  // Mark transforms & colors dirty when interactive state changes
  useEffect(() => {
    needsMatrixUploadRef.current = true;
  }, [
    projection,
    selectedIndex,
    hoveredIndex,
    activeCluster,
    matchedIndices,
    searchTopIndices,
    timeFilterActive,
    recentIndices,
    topologyMode,
    outlierIndices,
    bridgeIndices,
    metadataFilterIndices,
  ]);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const hasSemanticFilter = searchTopIndices !== null;
    const hasLocalFilter = !hasSemanticFilter && matchedIndices !== null;
    const hasClusterFilter = activeCluster !== null;
    const hasMetaFilter = metadataFilterIndices !== null;
    const hasTimeFilter = timeFilterActive && recentIndices !== null;
    const hasTopologyHighlight =
      topologyMode && (outlierIndices !== null || bridgeIndices !== null);
    const hasAnyFilter =
      hasSemanticFilter ||
      hasLocalFilter ||
      hasClusterFilter ||
      hasMetaFilter ||
      hasTimeFilter;

    for (let i = 0; i < world.count; i++) {
      if (i === selectedIndex) {
        scratchColor.copy(highlightNeonRed).multiplyScalar(3.0);
      } else if (i === hoveredIndex) {
        scratchColor.copy(highlightCyanWhite).multiplyScalar(2.35);
      } else if (hasTopologyHighlight) {
        if (outlierIndices?.has(i)) {
          scratchColor.copy(highlightPurple).multiplyScalar(2.7);
        } else if (bridgeIndices?.has(i)) {
          scratchColor.copy(highlightGold).multiplyScalar(2.6);
        } else {
          scratchColor.copy(baseColors[i]).multiplyScalar(0.14);
        }
      } else if (hasSemanticFilter) {
        const passesMeta = !hasMetaFilter || metadataFilterIndices.has(i);
        if (searchTopIndices.has(i) && passesMeta) {
          scratchColor.copy(highlightCyan).multiplyScalar(2.35);
        } else {
          scratchColor.copy(baseColors[i]).multiplyScalar(0.15);
        }
      } else if (hasTimeFilter) {
        const passesMeta = !hasMetaFilter || metadataFilterIndices.has(i);
        if (recentIndices.has(i) && passesMeta) {
          scratchColor.copy(highlightNeonRed).multiplyScalar(2.35);
        } else {
          scratchColor.copy(baseColors[i]).multiplyScalar(0.16);
        }
      } else {
        const isMatch =
          (!hasLocalFilter || matchedIndices.has(i)) &&
          (!hasClusterFilter || world.clusters[i] === activeCluster) &&
          (!hasMetaFilter || metadataFilterIndices.has(i));

        scratchColor.copy(baseColors[i]);
        if (hasAnyFilter) {
          scratchColor.multiplyScalar(isMatch ? 2.15 : 0.15);
        } else {
          scratchColor.multiplyScalar(world.clusters[i] < 0 ? 2.2 : 1.35);
        }
      }
      mesh.setColorAt(i, scratchColor);
    }

    if (mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
    needsColorUploadRef.current = false;
  }, [
    world,
    baseColors,
    selectedIndex,
    hoveredIndex,
    activeCluster,
    matchedIndices,
    searchTopIndices,
    recentIndices,
    timeFilterActive,
    topologyMode,
    outlierIndices,
    bridgeIndices,
    metadataFilterIndices,
    scratchColor,
    highlightNeonRed,
    highlightCyan,
    highlightCyanWhite,
    highlightPurple,
    highlightGold,
  ]);

  useEffect(() => {
    const canvas = gl.domElement;
    canvas.style.cursor = "crosshair";
    return () => {
      canvas.style.cursor = "auto";
    };
  }, [gl]);

  useFrame((state, rawDelta) => {
    const mesh = meshRef.current;
    if (!mesh || initializedWorldRef.current !== world.id) return;

    const positions = currentPositionsRef.current;
    const scales = currentScalesRef.current;
    if (positions.length !== world.count * 3) return;

    const delta = Math.min(rawDelta, 0.05);
    const morphAlpha = 1 - Math.exp(-delta * 5.5);
    const scaleAlpha = 1 - Math.exp(-delta * 9.0);

    const hasSemanticFilter = searchTopIndices !== null;
    const hasLocalFilter = !hasSemanticFilter && matchedIndices !== null;
    const hasClusterFilter = activeCluster !== null;
    const hasMetaFilter = metadataFilterIndices !== null;
    const hasTimeFilter = timeFilterActive && recentIndices !== null;
    const hasTopologyHighlight =
      topologyMode && (outlierIndices !== null || bridgeIndices !== null);
    const hasAnyFilter =
      hasSemanticFilter ||
      hasLocalFilter ||
      hasClusterFilter ||
      hasMetaFilter ||
      hasTimeFilter;

    let maxPosDelta = 0;
    let maxScaleDelta = 0;

    if (needsMatrixUploadRef.current || needsColorUploadRef.current) {
      for (let i = 0; i < world.count; i++) {
        const i3 = i * 3;
        const tx = targetCoords[i3];
        const ty = targetCoords[i3 + 1];
        const tz = targetCoords[i3 + 2];

        const cx = positions[i3];
        const cy = positions[i3 + 1];
        const cz = positions[i3 + 2];

        const dx = tx - cx;
        const dy = ty - cy;
        const dz = tz - cz;

        const nx = cx + dx * morphAlpha;
        const ny = cy + dy * morphAlpha;
        const nz = cz + dz * morphAlpha;

        positions[i3] = nx;
        positions[i3 + 1] = ny;
        positions[i3 + 2] = nz;

        const dAbs = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
        if (dAbs > maxPosDelta) maxPosDelta = dAbs;

        let targetScale = 1.0;
        if (i === selectedIndex) {
          targetScale = 2.2;
        } else if (i === hoveredIndex) {
          targetScale = 1.65;
        } else if (hasTopologyHighlight) {
          targetScale =
            outlierIndices?.has(i) || bridgeIndices?.has(i) ? 1.85 : 0.42;
        } else if (hasSemanticFilter) {
          const passesMeta = !hasMetaFilter || metadataFilterIndices.has(i);
          targetScale = searchTopIndices.has(i) && passesMeta ? 1.65 : 0.42;
        } else if (hasTimeFilter) {
          const passesMeta = !hasMetaFilter || metadataFilterIndices.has(i);
          targetScale = recentIndices.has(i) && passesMeta ? 1.65 : 0.42;
        } else if (hasAnyFilter) {
          const isMatch =
            (!hasLocalFilter || matchedIndices.has(i)) &&
            (!hasClusterFilter || world.clusters[i] === activeCluster) &&
            (!hasMetaFilter || metadataFilterIndices.has(i));
          targetScale = isMatch ? 1.55 : 0.42;
        }

        const cs = scales[i];
        const ds = targetScale - cs;
        const ns = cs + ds * scaleAlpha;
        scales[i] = ns;

        const sAbs = Math.abs(ds);
        if (sAbs > maxScaleDelta) maxScaleDelta = sAbs;

        dummy.position.set(nx, ny, nz);
        dummy.scale.setScalar(ns);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      }

      mesh.instanceMatrix.needsUpdate = true;
      if (maxPosDelta < 0.001 && maxScaleDelta < 0.002) {
        needsMatrixUploadRef.current = false;
      }
    }

    const halo = haloRef.current;
    if (halo && selectedIndex !== null && selectedIndex < world.count) {
      const i3 = selectedIndex * 3;
      halo.visible = true;
      halo.position.set(positions[i3], positions[i3 + 1], positions[i3 + 2]);
      halo.lookAt(state.camera.position);
      const pulseAmp = reducedMotionRef.current ? 0.02 : 0.14;
      const pulse = 1.0 + Math.sin(state.clock.elapsedTime * 4.2) * pulseAmp;
      halo.scale.setScalar(pulse);
    } else if (halo) {
      halo.visible = false;
    }

    // Subtle pulsing scale updates ONLY for the <=50 Topology outlier/bridge nodes (zero full-array upload)
    if (hasTopologyHighlight && topologyPulseArray.length > 0 && !reducedMotionRef.current) {
      const t = state.clock.elapsedTime;
      for (let k = 0; k < topologyPulseArray.length; k++) {
        const nodeIdx = topologyPulseArray[k];
        if (nodeIdx >= world.count || nodeIdx === selectedIndex || nodeIdx === hoveredIndex) {
          continue;
        }
        const i3 = nodeIdx * 3;
        dummy.position.set(positions[i3], positions[i3 + 1], positions[i3 + 2]);
        const s = 1.75 + Math.sin(t * 4.2 + k * 0.5) * 0.25;
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        mesh.setMatrixAt(nodeIdx, dummy.matrix);
      }
      mesh.instanceMatrix.needsUpdate = true;
    }

    // Subtle pulsing rings on recent (<72h) nodes during Time-Travel mode
    const pr = pulseRingsRef.current;
    if (pr && timeFilterActive && recentArray.length > 0) {
      const t = state.clock.elapsedTime;
      const ringAmp = reducedMotionRef.current ? 0.03 : 0.25;
      for (let idx = 0; idx < recentArray.length; idx++) {
        const nodeIdx = recentArray[idx];
        const i3 = nodeIdx * 3;
        dummy.position.set(positions[i3], positions[i3 + 1], positions[i3 + 2]);
        dummy.lookAt(state.camera.position);
        const s = 0.85 + Math.sin(t * 3.6 + idx * 0.7) * ringAmp;
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        pr.setMatrixAt(idx, dummy.matrix);
      }
      pr.instanceMatrix.needsUpdate = true;
    }
  });

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    if (e.instanceId === undefined) return;
    gl.domElement.style.cursor = "pointer";
    onHoverNode({
      index: e.instanceId,
      x: e.clientX,
      y: e.clientY,
    });
  };

  const handlePointerOut = () => {
    gl.domElement.style.cursor = "crosshair";
    onHoverNode(null);
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.delta > 5 || e.instanceId === undefined) return;
    const i3 = e.instanceId * 3;
    onSelectNode(e.instanceId, [
      targetCoords[i3],
      targetCoords[i3 + 1],
      targetCoords[i3 + 2],
    ]);
  };

  return (
    <group>
      {/* Strict Single InstancedMesh rule: all nodes render in ONE draw call */}
      <instancedMesh
        ref={meshRef}
        key={world.id}
        args={[undefined, undefined, world.count]}
        frustumCulled={false}
        onPointerMove={handlePointerMove}
        onPointerOut={handlePointerOut}
        onClick={handleClick}
      >
        <sphereGeometry args={[0.14, 12, 12]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>

      {/* Single lightweight focus reticle for the active selected node */}
      <mesh ref={haloRef} visible={false}>
        <ringGeometry args={[0.42, 0.5, 32]} />
        <meshBasicMaterial
          color="#FF2A4B"
          transparent
          opacity={0.9}
          side={THREE.DoubleSide}
          toneMapped={false}
          depthWrite={false}
        />
      </mesh>

      {/* Single compact InstancedMesh of pulsing rings for recent (<72h) nodes */}
      {timeFilterActive && recentArray.length > 0 && (
        <instancedMesh
          ref={pulseRingsRef}
          key={`recent-${world.id}-${recentArray.length}`}
          args={[undefined, undefined, recentArray.length]}
          frustumCulled={false}
        >
          <ringGeometry args={[0.3, 0.37, 24]} />
          <meshBasicMaterial
            color="#00E5FF"
            transparent
            opacity={0.78}
            side={THREE.DoubleSide}
            toneMapped={false}
            depthWrite={false}
          />
        </instancedMesh>
      )}
    </group>
  );
}

function AmbientDust() {
  const dustGeo = useMemo(() => {
    const count = 400;
    const pos = new Float32Array(count * 3);
    let s = 1337;
    const rand = () => {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };
    for (let i = 0; i < count; i++) {
      const r = 18 + rand() * 34;
      const u = rand() * 2 - 1;
      const theta = rand() * Math.PI * 2;
      const rxy = Math.sqrt(Math.max(0, 1 - u * u));
      pos[i * 3] = Math.cos(theta) * rxy * r;
      pos[i * 3 + 1] = u * r;
      pos[i * 3 + 2] = Math.sin(theta) * rxy * r;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    return geo;
  }, []);

  useEffect(() => {
    return () => dustGeo.dispose();
  }, [dustGeo]);

  return (
    <points geometry={dustGeo} raycast={() => null}>
      <pointsMaterial
        color="#93C5FD"
        size={0.14}
        sizeAttenuation
        transparent
        opacity={0.28}
        depthWrite={false}
      />
    </points>
  );
}

function SpatialReference() {
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -10.5, 0]}>
        <ringGeometry args={[10.4, 10.46, 96]} />
        <meshBasicMaterial
          color="#00E5FF"
          transparent
          opacity={0.1}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -10.5, 0]}>
        <ringGeometry args={[5.2, 5.24, 64]} />
        <meshBasicMaterial
          color="#2563EB"
          transparent
          opacity={0.1}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

interface CameraControllerProps {
  goal: CameraGoal | null;
  onCameraUpdate: (pos: [number, number, number]) => void;
}

function CameraController({ goal, onCameraUpdate }: CameraControllerProps) {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();
  const activeGoalRef = useRef<{
    pos: THREE.Vector3;
    target: THREE.Vector3;
  } | null>(null);
  const lastEmitRef = useRef<number>(0);

  useEffect(() => {
    if (!goal) return;
    activeGoalRef.current = {
      pos: new THREE.Vector3(...goal.position),
      target: new THREE.Vector3(...goal.target),
    };
  }, [goal]);

  useFrame((state, rawDelta) => {
    const controls = controlsRef.current;
    const active = activeGoalRef.current;
    if (active && controls) {
      const alpha = 1 - Math.exp(-Math.min(rawDelta, 0.05) * 4.8);
      camera.position.lerp(active.pos, alpha);
      controls.target.lerp(active.target, alpha);
      controls.update();

      if (
        camera.position.distanceTo(active.pos) < 0.04 &&
        controls.target.distanceTo(active.target) < 0.04
      ) {
        camera.position.copy(active.pos);
        controls.target.copy(active.target);
        controls.update();
        activeGoalRef.current = null;
      }
    }

    const now = state.clock.elapsedTime;
    if (now - lastEmitRef.current > 0.08) {
      lastEmitRef.current = now;
      onCameraUpdate([camera.position.x, camera.position.y, camera.position.z]);
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.05}
      rotateSpeed={0.65}
      zoomSpeed={0.9}
      minDistance={2.5}
      maxDistance={65}
      onStart={() => {
        activeGoalRef.current = null;
      }}
    />
  );
}

export interface UniverseCanvasProps {
  world: LoadedWorld;
  projection: ProjectionMode;
  selectedIndex: number | null;
  hoveredIndex: number | null;
  activeCluster: number | null;
  matchedIndices: Set<number> | null;
  searchTopIndices: Set<number> | null;
  searchVisitedHops: number[] | null;
  searchNonce: number;
  scrubHopIndex?: number | null;
  recentIndices: Set<number> | null;
  timeFilterActive: boolean;
  topologyMode?: boolean;
  outlierIndices?: Set<number> | null;
  bridgeIndices?: Set<number> | null;
  metadataFilterIndices?: Set<number> | null;
  showLabels: boolean;
  blendResult: BlendResponse | null;
  analogyResult?: AnalogyResponse | null;
  pathResult: PathResponse | null;
  pathNonce: number;
  projectResult: ProjectResponse | null;
  graphXRayNeighbors: number[] | null;
  cameraGoal: CameraGoal | null;
  onSelectNode: (index: number, coords: [number, number, number]) => void;
  onHoverNode: (payload: HoverPayload | null) => void;
  onCameraUpdate: (pos: [number, number, number]) => void;
  onClearSelection: () => void;
}

export default function UniverseCanvas({
  world,
  projection,
  selectedIndex,
  hoveredIndex,
  activeCluster,
  matchedIndices,
  searchTopIndices,
  searchVisitedHops,
  searchNonce,
  scrubHopIndex = null,
  recentIndices,
  timeFilterActive,
  topologyMode = false,
  outlierIndices = null,
  bridgeIndices = null,
  metadataFilterIndices = null,
  showLabels,
  blendResult,
  analogyResult = null,
  pathResult,
  pathNonce,
  projectResult,
  graphXRayNeighbors,
  cameraGoal,
  onSelectNode,
  onHoverNode,
  onCameraUpdate,
  onClearSelection,
}: UniverseCanvasProps) {
  const activeCoords =
    projection === "umap" ? world.umapCoords : world.pcaCoords;

  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: DEFAULT_CAMERA_POSITION, fov: 50, near: 0.1, far: 200 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      onPointerMissed={() => onClearSelection()}
      className="h-full w-full"
    >
      <color attach="background" args={["#04060D"]} />
      <AmbientDust />
      <SpatialReference />
      <StarfieldMesh
        world={world}
        projection={projection}
        selectedIndex={selectedIndex}
        hoveredIndex={hoveredIndex}
        activeCluster={activeCluster}
        matchedIndices={matchedIndices}
        searchTopIndices={searchTopIndices}
        recentIndices={recentIndices}
        timeFilterActive={timeFilterActive}
        topologyMode={topologyMode}
        outlierIndices={outlierIndices}
        bridgeIndices={bridgeIndices}
        metadataFilterIndices={metadataFilterIndices}
        onSelectNode={onSelectNode}
        onHoverNode={onHoverNode}
      />
      {searchVisitedHops && searchVisitedHops.length >= 2 && (
        <SearchLaser
          visitedHops={searchVisitedHops}
          coords={activeCoords}
          searchNonce={searchNonce}
          scrubHopIndex={scrubHopIndex}
        />
      )}
      <ClusterConstellationLabels
        world={world}
        coords={activeCoords}
        visible={showLabels}
      />
      {blendResult && (
        <BlendTriangleOverlay blend={blendResult} coords={activeCoords} />
      )}
      {analogyResult && (
        <AnalogyArrowsOverlay analogy={analogyResult} coords={activeCoords} />
      )}
      {pathResult && pathResult.path.length >= 2 && (
        <SemanticPathOverlay
          pathData={pathResult}
          coords={activeCoords}
          nonce={pathNonce}
        />
      )}
      {projectResult && (
        <ProjectedThoughtOverlay projected={projectResult} coords={activeCoords} />
      )}
      {selectedIndex !== null && graphXRayNeighbors && graphXRayNeighbors.length > 0 && (
        <GraphXRayOverlay
          nodeIndex={selectedIndex}
          neighbors={graphXRayNeighbors}
          coords={activeCoords}
        />
      )}
      <CameraController goal={cameraGoal} onCameraUpdate={onCameraUpdate} />
      <EffectComposer multisampling={0}>
        <Bloom mipmapBlur luminanceThreshold={0.2} intensity={0.85} />
      </EffectComposer>
    </Canvas>
  );
}
