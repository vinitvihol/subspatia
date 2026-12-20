"use client";

import { useEffect, useMemo, useRef, type MutableRefObject } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";

const VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision mediump float;
  varying vec2 vUv;

  uniform float uTime;
  uniform float uScroll;
  uniform float uWarp;
  uniform vec2 uMouse;

  void main() {
    vec2 uv = vUv - 0.5;
    float t = uTime * 0.08;
    float scrollDeform = uScroll * 5.0;

    // 3-layer sine-warped topographical liquid waves
    vec2 p = uv * vec2(3.6, 2.4) + uMouse * 0.25;
    float w1 = sin(p.x * 2.2 + t * 2.1 + scrollDeform * 0.45) * cos(p.y * 1.9 - t * 1.5);
    float w2 = sin((p.x + p.y) * 3.1 - t * 2.8 + w1 * 1.35 + scrollDeform * 0.35);
    float w3 = cos(length(p * (1.0 + uWarp * 0.6)) * 5.2 - t * 3.4 + w2 * 1.2 + scrollDeform * 0.5);

    float wave = (w1 * 0.45 + w2 * 0.35 + w3 * 0.20) * 0.5 + 0.5;
    float contour = smoothstep(0.46, 0.52, abs(fract(wave * (4.0 + scrollDeform * 0.35)) - 0.5) * 2.0);
    float ridge = smoothstep(0.68, 0.98, wave);

    // Palette shift: Deep Obsidian Blue (scroll 0.0) -> Neon Red / Crimson (scroll 1.0)
    vec3 voidBg = vec3(0.0157, 0.0235, 0.0510);   // #04060D
    vec3 cobalt = vec3(0.145, 0.388, 0.922);      // #2563EB
    vec3 cyan   = vec3(0.0, 0.898, 1.0);          // #00E5FF
    vec3 neonRed = vec3(1.0, 0.165, 0.294);       // #FF2A4B

    float blend = clamp(uScroll, 0.0, 1.0);
    vec3 primaryTint = mix(cobalt, neonRed * 0.72, smoothstep(0.18, 0.92, blend));
    vec3 accentTint = mix(cyan, neonRed, smoothstep(0.28, 0.88, blend));

    float vignette = 1.0 - smoothstep(0.18, 0.92, length(uv * vec2(1.15, 1.0)));

    vec3 col = voidBg;
    col += primaryTint * ridge * (0.24 + uWarp * 0.28) * vignette;
    col += accentTint * (1.0 - contour) * 0.075 * vignette;
    col += neonRed * uWarp * 0.22 * (1.0 - vignette * 0.55);

    // Hyperspace radial flash center
    float core = smoothstep(0.35, 0.0, length(uv)) * uWarp;
    col += mix(cyan, neonRed, 0.5) * core * 0.45;

    gl_FragColor = vec4(col, 1.0);
  }
`;

function seededRand(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

interface SceneProps {
  scrollRef: MutableRefObject<number>;
  warping: boolean;
}

function WavePlane({ scrollRef, warping }: SceneProps) {
  const matRef = useRef<THREE.ShaderMaterial>(null);
  const { viewport } = useThree();
  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uScroll: { value: 0 },
      uWarp: { value: 0 },
      uMouse: { value: new THREE.Vector2(0, 0) },
    }),
    []
  );
  const smoothScrollRef = useRef(0);
  const warpRef = useRef(0);
  const reducedMotionRef = useRef(false);

  useEffect(() => {
    reducedMotionRef.current = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
  }, []);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    smoothScrollRef.current += (scrollRef.current - smoothScrollRef.current) * 0.06;
    warpRef.current += ((warping ? 1 : 0) - warpRef.current) * Math.min(1, dt * 6.5);

    if (matRef.current) {
      const timeScale = reducedMotionRef.current ? 0.15 : 1.0;
      matRef.current.uniforms.uTime.value = state.clock.elapsedTime * timeScale;
      matRef.current.uniforms.uScroll.value = smoothScrollRef.current;
      matRef.current.uniforms.uWarp.value = warpRef.current;
      matRef.current.uniforms.uMouse.value.lerp(state.pointer, 0.04);
    }
  });

  // Oversize slightly to guarantee zero edge gaps even as camera FOV widens on warp
  const scaleW = Math.max(viewport.width * 3.2, 62);
  const scaleH = Math.max(viewport.height * 3.2, 38);

  return (
    <mesh position={[0, 0, -14]}>
      <planeGeometry args={[scaleW, scaleH, 1, 1]} />
      <shaderMaterial
        ref={matRef}
        vertexShader={VERTEX_SHADER}
        fragmentShader={FRAGMENT_SHADER}
        uniforms={uniforms}
        depthWrite={false}
      />
    </mesh>
  );
}

const GALAXY_COUNT = 650;

function OrbitGalaxy({ scrollRef, warping }: SceneProps) {
  const groupRef = useRef<THREE.Group>(null);
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const currentScrollRef = useRef(0);
  const warpRef = useRef(0);

  const dummy = useMemo(() => new THREE.Object3D(), []);
  const { positions, colors, scales } = useMemo(() => {
    const rand = seededRand(4207);
    const pos = new Float32Array(GALAXY_COUNT * 3);
    const cols: THREE.Color[] = [];
    const sc = new Float32Array(GALAXY_COUNT);

    const palette = [
      new THREE.Color("#00E5FF"),
      new THREE.Color("#2563EB"),
      new THREE.Color("#93C5FD"),
      new THREE.Color("#818CF8"),
      new THREE.Color("#FF2A4B"),
    ];

    for (let i = 0; i < GALAXY_COUNT; i++) {
      const arm = i % 5;
      const t = rand();
      const radius = 1.6 + Math.pow(t, 0.78) * 9.5;
      const angle = (arm / 5) * Math.PI * 2 + radius * 0.48 + (rand() - 0.5) * 0.65;
      const y = (rand() - 0.5) * (1.2 + radius * 0.28);

      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = Math.sin(angle) * radius;

      const isAccent = rand() < 0.14;
      const color = isAccent ? palette[4] : palette[arm % 4];
      cols.push(color.clone().multiplyScalar(isAccent ? 1.7 : 1.15));
      sc[i] = 0.55 + rand() * 1.15;
    }

    return { positions: pos, colors: cols, scales: sc };
  }, []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    for (let i = 0; i < GALAXY_COUNT; i++) {
      dummy.position.set(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
      dummy.scale.setScalar(scales[i]);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, colors[i]);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [dummy, positions, colors, scales]);

  useFrame((state, rawDelta) => {
    const group = groupRef.current;
    if (!group) return;

    const dt = Math.min(rawDelta, 0.05);
    currentScrollRef.current += (scrollRef.current - currentScrollRef.current) * 0.025;
    warpRef.current += ((warping ? 1 : 0) - warpRef.current) * Math.min(1, dt * 6.0);

    const targetRotY = currentScrollRef.current * Math.PI * 2 + state.clock.elapsedTime * 0.04;
    const targetRotX = 0.28 + state.pointer.y * 0.14 + (currentScrollRef.current - 0.5) * 0.22;
    const targetRotZ = -state.pointer.x * 0.12;

    group.rotation.y = targetRotY + warpRef.current * 0.8;
    group.rotation.x += (targetRotX - group.rotation.x) * 0.05;
    group.rotation.z += (targetRotZ - group.rotation.z) * 0.05;

    const scale = 1.0 + warpRef.current * 1.65;
    group.scale.setScalar(scale);
    group.position.z = -1.5 + warpRef.current * 12.0;
  });

  return (
    <group ref={groupRef}>
      <instancedMesh
        ref={meshRef}
        args={[undefined, undefined, GALAXY_COUNT]}
        frustumCulled={false}
      >
        <sphereGeometry args={[0.075, 8, 8]} />
        <meshBasicMaterial toneMapped={false} transparent opacity={0.85} />
      </instancedMesh>
    </group>
  );
}

const SPARK_COUNT = 450;

function DataSparks({ scrollRef, warping }: SceneProps) {
  const pointsRef = useRef<THREE.Points>(null);
  const lastScrollRef = useRef(0);
  const velRef = useRef(0);
  const warpRef = useRef(0);
  const reducedMotionRef = useRef(false);

  useEffect(() => {
    reducedMotionRef.current = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
  }, []);

  const { geometry, speeds } = useMemo(() => {
    const rand = seededRand(9012);
    const pos = new Float32Array(SPARK_COUNT * 3);
    const col = new Float32Array(SPARK_COUNT * 3);
    const spd = new Float32Array(SPARK_COUNT);

    const blue = new THREE.Color("#00E5FF");
    const cobalt = new THREE.Color("#2563EB");
    const red = new THREE.Color("#FF2A4B");

    for (let i = 0; i < SPARK_COUNT; i++) {
      pos[i * 3] = (rand() - 0.5) * 28;
      pos[i * 3 + 1] = (rand() - 0.5) * 18;
      pos[i * 3 + 2] = (rand() - 0.5) * 28;
      spd[i] = 0.6 + rand() * 1.8;

      const isRed = rand() < 0.3; // 70% Electric Blue, 30% Neon Red
      const c = isRed ? red : rand() < 0.55 ? blue : cobalt;
      col[i * 3] = c.r;
      col[i * 3 + 1] = c.g;
      col[i * 3 + 2] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return { geometry: geo, speeds: spd };
  }, []);

  useEffect(() => {
    return () => geometry.dispose();
  }, [geometry]);

  useFrame((_, rawDelta) => {
    const pts = pointsRef.current;
    if (!pts) return;

    const dt = Math.min(rawDelta, 0.05);
    const deltaScroll = Math.abs(scrollRef.current - lastScrollRef.current);
    lastScrollRef.current = scrollRef.current;
    velRef.current = Math.max(velRef.current * 0.9, deltaScroll * 90);
    warpRef.current += ((warping ? 1 : 0) - warpRef.current) * Math.min(1, dt * 6.5);

    const motionFactor = reducedMotionRef.current ? 0.15 : 1.0;
    const speedBoost = (1.0 + velRef.current * 3.5 + warpRef.current * 24.0) * motionFactor;
    const attr = geometry.attributes.position as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;

    for (let i = 0; i < SPARK_COUNT; i++) {
      const i3 = i * 3;
      arr[i3 + 2] += dt * speeds[i] * speedBoost;
      if (arr[i3 + 2] > 14.5) {
        arr[i3 + 2] = -14.5;
      }
    }
    attr.needsUpdate = true;
  });

  return (
    <points ref={pointsRef} geometry={geometry}>
      <pointsMaterial
        vertexColors
        size={0.11}
        sizeAttenuation
        transparent
        opacity={0.78}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </points>
  );
}

function WarpCameraRig({ warping }: { warping: boolean }) {
  const { camera } = useThree();
  const fovRef = useRef(52);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const targetFov = warping ? 88 : 52;
    fovRef.current += (targetFov - fovRef.current) * Math.min(1, dt * 6.5);
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = fovRef.current;
      camera.updateProjectionMatrix();
    }
  });

  return null;
}

export interface LiquidWaveCanvasProps {
  scrollRef: MutableRefObject<number>;
  warping: boolean;
}

export default function LiquidWaveCanvas({
  scrollRef,
  warping,
}: LiquidWaveCanvasProps) {
  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: [0, 0, 14], fov: 52, near: 0.1, far: 120 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      className="h-full w-full"
    >
      <color attach="background" args={["#04060D"]} />
      <WavePlane scrollRef={scrollRef} warping={warping} />
      <OrbitGalaxy scrollRef={scrollRef} warping={warping} />
      <DataSparks scrollRef={scrollRef} warping={warping} />
      <WarpCameraRig warping={warping} />
    </Canvas>
  );
}
