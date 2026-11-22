"use client";

import { Environment, PerformanceMonitor, useGLTF, useTexture } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Bloom, BrightnessContrast, EffectComposer, HueSaturation, N8AO, Noise, SMAA, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import { Suspense, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { Film } from "@/lib/film/engine";
import { INTRO_SECONDS, shownTime, story } from "@/lib/film/store";
import type { FilmData } from "@/lib/film/types";

/** Hand meshes with texture coordinates, and their surface textures baked in Blender (scripts: see README). */
const MODELS = { ability: "/film/hd/ability.glb", xhand: "/film/hd/xhand.glb", allegro: "/film/hd/allegro.glb" };
const SURFACES = ["/film/hd/ability_orm.webp", "/film/hd/xhand_orm.webp", "/film/hd/allegro_orm.webp"];

function geometries(nodes: Record<string, THREE.Object3D>) {
  const out: Record<string, THREE.BufferGeometry> = {};
  for (const node of Object.values(nodes)) {
    const mesh = node as THREE.Mesh;
    if (mesh.isMesh) out[mesh.name] = mesh.geometry;
  }
  return out;
}

function World({ data, onReady }: { data: FilmData; onReady: () => void }) {
  const a = useGLTF(MODELS.ability), x = useGLTF(MODELS.xhand), g = useGLTF(MODELS.allegro);
  const orm = useTexture(SURFACES);
  const { gl, scene, camera } = useThree();
  const film = useMemo(() => {
    for (const t of orm) {
      t.flipY = false;                       // glTF texture layout
      t.colorSpace = THREE.NoColorSpace;     // data, not colour
      t.anisotropy = Math.min(4, gl.capabilities.getMaxAnisotropy());
      t.needsUpdate = true;
    }
    return new Film(data, { ability: geometries(a.nodes), xhand: geometries(x.nodes), allegro: geometries(g.nodes) }, gl.capabilities.getMaxAnisotropy(),
      { ability: orm[0], xhand: orm[1], allegro: orm[2] });
  }, [data, a, x, g, orm, gl]);
  useEffect(() => () => film.dispose(), [film]);
  useEffect(() => {
    film.prepare();
    gl.compile(scene, camera);   // every shader now, not the first time a scene shows it
    onReady();
  }, [film, gl, scene, camera, onReady]);
  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.1);
    // the opening plays once by itself; after that the scroll position drives everything, eased
    if (!story.introDone) {
      story.intro = Math.min(1, story.intro + dt / INTRO_SECONDS);
      if (story.intro >= 1) story.introDone = true;
    }
    story.t += (story.target - story.t) * (story.reduced ? 1 : 1 - Math.exp(-dt / 0.22));
    if (Math.abs(story.target - story.t) < 1e-4) story.t = story.target;
    film.update(shownTime(), state.clock.elapsedTime, state.camera as THREE.PerspectiveCamera, state.scene, state.size.height, state.viewport.dpr);
  });
  return <primitive object={film.scene} />;
}

/** Lab lighting: one soft key with shadows, a cool rim and a warm rim; the lab photograph gives reflections and backdrop. */
function Lights() {
  return (
    <>
      <directionalLight position={[-1.0, 2.2, 1.6]} intensity={2.6} color="#fff3e6" castShadow shadow-mapSize={[1024, 1024]} shadow-bias={-0.0002} shadow-normalBias={0.02} shadow-radius={3}>
        <orthographicCamera attach="shadow-camera" args={[-0.8, 0.8, 0.8, -0.8, 0.1, 6]} />
      </directionalLight>
      <directionalLight position={[1.6, 1.0, -1.8]} intensity={2.4} color="#cfdcff" />
      <directionalLight position={[-1.8, 0.6, -1.2]} intensity={1.2} color="#ffe6cc" />
      <hemisphereLight args={["#dfe6f2", "#1a1c20", 0.35]} />
    </>
  );
}

/** Stops drawing while something covers the whole view (the outro film), and starts again when it goes. */
function Loop({ paused }: { paused: boolean }) {
  const setFrameloop = useThree((s) => s.setFrameloop);
  useEffect(() => { setFrameloop(paused ? "never" : "always"); }, [paused, setFrameloop]);
  return null;
}

/** onLost: the browser took the GPU context away (driver reset, too many contexts); the page remounts the canvas. */
export default function FilmCanvas({ data, onReady, onLost, paused = false }: { data: FilmData; onReady: () => void; onLost: () => void; paused?: boolean }) {
  const [dpr, setDpr] = useState<number | [number, number]>([1, 1.5]);
  const [ao, setAo] = useState(true);
  return (
    <Canvas
      flat
      shadows="percentage"
      dpr={dpr}
      gl={{ antialias: false, powerPreference: "high-performance", stencil: false }}
      camera={{ fov: 30, near: 0.01, far: 60, position: [0, 0.03, 0.8] }}
      onCreated={({ gl }) => {
        gl.localClippingEnabled = true;
        gl.domElement.addEventListener("webglcontextlost", (e) => { e.preventDefault(); onLost(); }, { once: true });
      }}
    >
      <Loop paused={paused} />
      <PerformanceMonitor onDecline={() => { setDpr(1); setAo(false); }} onFallback={() => { setDpr(1); setAo(false); }} flipflops={3} />
      <color attach="background" args={["#05070a"]} />
      <Lights />
      <Suspense fallback={null}>
        <Environment files="/hdri/lab_2k.hdr" background backgroundBlurriness={0.1} environmentRotation={[0, 1.73, 0]} />
        <World data={data} onReady={onReady} />
      </Suspense>
      <EffectComposer multisampling={0} enableNormalPass={false}>
        {ao ? <N8AO aoRadius={0.04} distanceFalloff={0.4} intensity={2.0} quality="medium" halfRes /> : <></>}
        <Bloom mipmapBlur intensity={0.75} luminanceThreshold={0.9} luminanceSmoothing={0.2} />
        <ToneMapping mode={ToneMappingMode.AGX} />
        {/* AgX keeps highlights soft but runs flat: a touch of contrast and colour back */}
        <BrightnessContrast contrast={0.08} />
        <HueSaturation saturation={0.07} />
        <Vignette offset={0.28} darkness={0.62} />
        <SMAA />
        <Noise premultiply opacity={0.08} />
      </EffectComposer>
    </Canvas>
  );
}

useGLTF.preload(MODELS.ability);
useGLTF.preload(MODELS.xhand);
useGLTF.preload(MODELS.allegro);
useTexture.preload(SURFACES);
