"use client";

import { Environment, Lightformer, PerformanceMonitor, useGLTF } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { EffectComposer, N8AO, SMAA, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import { Suspense, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import raw from "@/data/story.json";
import type { StoryData } from "@/lib/types";
import { StoryWorld } from "@/lib/world";

const DATA = raw as unknown as StoryData;
const MODELS = { allegro: "/models/allegro.glb", shadow: "/models/shadow.glb" };

function geometries(nodes: Record<string, THREE.Object3D>) {
  const out: Record<string, THREE.BufferGeometry> = {};
  for (const node of Object.values(nodes)) {
    const mesh = node as THREE.Mesh;
    if (mesh.isMesh) out[mesh.name] = mesh.geometry;
  }
  return out;
}

function World({ onReady }: { onReady: () => void }) {
  const allegro = useGLTF(MODELS.allegro);
  const shadow = useGLTF(MODELS.shadow);
  const gl = useThree((s) => s.gl);
  const world = useMemo(
    () => new StoryWorld(DATA, { allegro: geometries(allegro.nodes), shadow: geometries(shadow.nodes) }, gl.capabilities.getMaxAnisotropy()),
    [allegro, shadow, gl],
  );
  useEffect(() => () => world.dispose(), [world]);
  useEffect(() => onReady(), [onReady]);
  useFrame((state) => {
    const now = performance.now();
    world.update(state.camera as THREE.PerspectiveCamera, state.size.width, state.size.height, now, now / 1000);
  });
  return <primitive object={world.root} />;
}

/** A photographic studio: a soft key light with shadows, two rims, a pool of light on the backdrop, softboxes for reflections. */
function Studio() {
  const backdrop = useMemo(() => {
    const t = new THREE.Object3D();
    t.position.set(0.15, 0.25, -3.0);
    return t;
  }, []);
  return (
    <>
      <color attach="background" args={["#1a1d22"]} />
      <fog attach="fog" args={["#1a1d22", 4, 11]} />
      <hemisphereLight args={["#d6dde8", "#1b1d21", 0.55]} />
      <directionalLight
        position={[-1.1, 2.5, 1.6]}
        intensity={3.4}
        color="#fff3e6"
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0002}
        shadow-normalBias={0.02}
      >
        <orthographicCamera attach="shadow-camera" args={[-1.1, 1.1, 1.1, -1.1, 0.1, 7]} />
      </directionalLight>
      <directionalLight position={[1.8, 1.4, -2.0]} intensity={3.2} color="#d8e4ff" />
      <directionalLight position={[-2.2, 1.0, -1.6]} intensity={1.8} color="#ffffff" />
      <primitive object={backdrop} />
      <spotLight position={[0.2, 2.6, 0.6]} target={backdrop} angle={0.5} penumbra={1} intensity={55} distance={0} decay={2} color="#e9eef6" />
      <Environment resolution={256} frames={1} environmentIntensity={1.15}>
        <Lightformer form="rect" intensity={3.2} color="#ffffff" position={[0, 3, 1.5]} rotation-x={Math.PI / 2} scale={[5, 2, 1]} />
        <Lightformer form="rect" intensity={1.8} color="#dfe8ff" position={[-3.5, 1.2, 0]} rotation-y={Math.PI / 2} scale={[4, 1, 1]} />
        <Lightformer form="rect" intensity={1.4} color="#fff0e0" position={[3.5, 1.2, 0.5]} rotation-y={-Math.PI / 2} scale={[4, 1, 1]} />
        <Lightformer form="rect" intensity={1.0} color="#ffffff" position={[0, 1.5, -3]} scale={[6, 1.2, 1]} />
      </Environment>
    </>
  );
}

export default function SceneCanvas({ onReady }: { onReady: () => void }) {
  const [dpr, setDpr] = useState<number | [number, number]>([1, 1.75]);
  const [effects, setEffects] = useState(true);
  return (
    <Canvas
      flat
      shadows="percentage"
      dpr={dpr}
      gl={{ antialias: false, powerPreference: "high-performance", stencil: false }}
      camera={{ fov: 30, near: 0.02, far: 40, position: [0, 0.3, 1.1] }}
      onCreated={({ gl }) => {
        gl.localClippingEnabled = true;
      }}
    >
      <PerformanceMonitor
        onDecline={() => { setDpr(1); setEffects(false); }}
        onIncline={() => setDpr([1, 1.75])}
        flipflops={3}
        onFallback={() => { setDpr(1); setEffects(false); }}
      />
      <Studio />
      <Suspense fallback={null}>
        <World onReady={onReady} />
      </Suspense>
      <EffectComposer multisampling={0} enableNormalPass={false}>
        {effects ? <N8AO aoRadius={0.05} distanceFalloff={0.5} intensity={2.4} quality="medium" halfRes /> : <></>}
        <SMAA />
        <ToneMapping mode={ToneMappingMode.AGX} />
        <Vignette offset={0.32} darkness={0.5} />
      </EffectComposer>
    </Canvas>
  );
}

useGLTF.preload(MODELS.allegro);
useGLTF.preload(MODELS.shadow);
