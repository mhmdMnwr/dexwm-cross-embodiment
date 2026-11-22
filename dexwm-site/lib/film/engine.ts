import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { dom } from "../dom";
import { clamp, lerp, ss } from "../math";
import type { Body } from "../types";
import { breadboardTextures, goalGeometry } from "../world";
import type { FilmData, FilmHand, FilmRun } from "./types";

/* =========================================================================================
   Story timeline, in story seconds. The page maps its scroll position to t (the first scene
   plays by itself on load). Every frame is a pure function of t, so scrolling back rewinds.
   ========================================================================================= */
export const SCENES = [
  { id: "sim", dur: 12 },      // the simulator and the task: a hand pushes a box onto its goal (recorded SAPIEN run), two captions
  { id: "arrive", dur: 5 },    // the two training hands fly in, names
  { id: "touch", dur: 7 },     // they point, reach, and touch fingertips: the touch lights them up
  { id: "space", dur: 6 },     // the lab falls away into an empty 3D space
  { id: "points", dur: 6 },    // each hand burns into the 50 points the model sees
  { id: "train", dur: 13 },    // the points form the graph network; it trains on real pushes
  { id: "test", dur: 17 },     // the trained model plans: imagined futures, the best one, executed
  { id: "meet", dur: 9 },      // a new hand is introduced, then becomes points like the others
  { id: "unseen", dur: 19 },   // the same model drives the new hand to the goal
  { id: "close", dur: 4 },     // the three hands gather in the lab; the page then plays the outro film (rendered in Blender) from this frame
] as const;
export const STARTS = SCENES.reduce<number[]>((a, s, i) => (a.push(i ? a[i - 1] + SCENES[i - 1].dur : 0), a), []);
export const TOTAL = STARTS[STARTS.length - 1] + SCENES[SCENES.length - 1].dur;
export const sceneIndex = (t: number) => {
  let i = 0;
  for (let k = 0; k < STARTS.length; k++) if (t >= STARTS[k]) i = k;
  return i;
};

const easeOutExpo = (x: number) => (x >= 1 ? 1 : 1 - Math.pow(2, -10 * x));
const easeInOut = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const easeOut = (x: number) => 1 - Math.pow(1 - x, 3);
const hash = (i: number) => { const s = Math.sin(i * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
const DEG = Math.PI / 180;

const SIM = new THREE.Matrix4().makeRotationX(-Math.PI / 2);   // simulator (z up) -> world (y up)
const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const X = V(1, 0, 0), Y = V(0, 1, 0);
const T1 = new THREE.Vector3(), T2 = new THREE.Vector3(), T3 = new THREE.Vector3(), T4 = new THREE.Vector3(), T5 = new THREE.Vector3(), T6 = new THREE.Vector3();
const Q1 = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), E1 = new THREE.Euler();
const M2 = new THREE.Matrix4(), M3 = new THREE.Matrix4(), MA = new THREE.Matrix4(), MB = new THREE.Matrix4();
const FP0 = new THREE.Vector3(), FP1 = new THREE.Vector3(), FQ0 = new THREE.Quaternion(), FQ1 = new THREE.Quaternion(), FS = new THREE.Vector3();
const ONE = V(1, 1, 1);

/** Finger closure per finger (index, middle, ring, little, thumb) through the synergy. */
const OPEN = [0.06, 0.06, 0.06, 0.06, 0.06];
/** Relaxed, for the opening: the XHand's thumb rests under the palm instead of hanging straight down. */
const RELAX: Record<"A" | "X", number[]> = { A: OPEN, X: [0.06, 0.06, 0.06, 0.06, 0.75] };
/** Pointing: index straight, other fingers closed, thumb tucked under them. */
const POINT: Record<"A" | "X", number[]> = { A: [0.0, 0.85, 0.85, 0.85, 0.8], X: [0.0, 0.85, 0.85, 0.85, 0.9] };

function pose7(p: number[], out: THREE.Matrix4) {
  Q1.set(p[3], p[4], p[5], p[6]).normalize();
  return out.compose(T6.set(p[0] / 1e4, p[1] / 1e4, p[2] / 1e4), Q1, ONE);
}

const pa = new THREE.Vector3(), pb = new THREE.Vector3(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), sv = new THREE.Vector3();
function lerpMatrix(A: THREE.Matrix4, B: THREE.Matrix4, w: number, out: THREE.Matrix4) {
  A.decompose(pa, qa, sv); B.decompose(pb, qb, sv);
  return out.compose(pa.lerp(pb, w), qa.slerp(qb, w), ONE);
}

/* =========================================================================================
   Camera: one continuous path. A scene can ease in from where the previous one left off.
   ========================================================================================= */
interface Cam { pos: THREE.Vector3; tgt: THREE.Vector3; fov: number }
const look = (pos: THREE.Vector3, tgt: THREE.Vector3, fov = 30): Cam => ({ pos, tgt, fov });
const orbit = (tgt: THREE.Vector3, az: number, r: number, y: number, fov = 30): Cam =>
  look(V(tgt.x + r * Math.sin(az), y, tgt.z + r * Math.cos(az)), tgt, fov);
const CAMERAS: { blend: number; at: (o: number, f: number) => Cam }[] = [
  // the simulator: a slow move around the table while the box is pushed onto the goal
  { blend: 0, at: (o) => look(V(-0.36, 0.5, 0.8).lerp(V(0.16, 0.42, 0.72), o), V(0.05, 0.05, -0.03), 32) },
  { blend: 0, at: (o) => look(V(0, 0.035, lerp(0.8, 0.66, o)), V(0, 0, 0)) },
  { blend: 0, at: (o) => look(V(0, lerp(0.035, 0.02, o), lerp(0.66, 0.5, o)), V(0, 0, 0)) },
  // the pull-back keeps pace with the hands opening out (they finish at 2.6 of the scene's 6 story seconds)
  { blend: 0, at: (o, f) => orbit(V(0, 0, 0), lerp(0, 50, o) * DEG, lerp(0.5004, 0.8, easeInOut(clamp((f * 6) / 2.6))), lerp(0.02, 0.14, o)) },
  { blend: 0, at: (o) => orbit(V(0, 0.02 * o, -0.04 * o), lerp(50, 3.18, o) * DEG, lerp(0.8, 0.9014, o), lerp(0.14, 0.24, o)) },
  { blend: 2.0, at: (o) => look(V(0.04, 0.27, 1.0).lerp(V(-0.05, 0.2, 0.9), o), V(0, 0.03, -0.04), 34) },
  { blend: 2.6, at: (o) => look(V(0.16, 0.46, 0.54).lerp(V(0.06, 0.4, 0.48), o), V(0.03, 0, -0.025), 32) },
  { blend: 2.6, at: (o) => look(V(0, 0.045, lerp(0.84, 0.76, o)), V(0, 0.01, 0)) },
  { blend: 2.4, at: (o) => look(V(-0.3, 0.55, 0.69).lerp(V(-0.2, 0.5, 0.64), o), V(0.03, 0.045, -0.03), 32) },
  // settles by 3.4 s and holds: the outro film starts on this exact view
  { blend: 2.8, at: (_o, f) => { const s = easeInOut(clamp((f * 4) / 3.4)); return look(V(0, lerp(0.07, 0.05, s), lerp(0.9, 1.0, s)), V(0, 0, 0)); } },
];
function cameraAt(i: number, tau: number): Cam {
  const f = clamp(tau / SCENES[i].dur);
  const c = CAMERAS[i].at(easeInOut(f), f);
  const b = CAMERAS[i].blend;
  if (i === 0 || b <= 0 || tau >= b) return c;
  const p = CAMERAS[i - 1].at(1, 1), k = easeInOut(tau / b);
  return { pos: p.pos.lerp(c.pos, k), tgt: p.tgt.lerp(c.tgt, k), fov: lerp(p.fov, c.fov, k) };
}

/* =========================================================================================
   Hand materials: physically based, plus a dissolve (surface burns away top-down with a glowing
   edge) and a light front that spreads from a point, both injected into three's own shaders.
   ========================================================================================= */
interface FX {
  uDissolve: { value: number }; uScan: { value: number }; uScanOn: { value: number }; uScanO: { value: THREE.Vector3 };
  uLow: { value: number }; uHigh: { value: number }; uEdge: { value: THREE.Color };
}
const fxUniforms = (): FX => ({
  uDissolve: { value: 0 }, uScan: { value: 0 }, uScanOn: { value: 0 }, uScanO: { value: new THREE.Vector3() },
  uLow: { value: -0.1 }, uHigh: { value: 0.1 }, uEdge: { value: new THREE.Color("#7fa4ff") },
});
const FX_VERT_HEAD = "varying vec3 vFxW;\nvarying vec3 vFxO;";
const FX_VERT_BODY = "vFxO = transformed;\nvFxW = (modelMatrix * vec4(transformed, 1.0)).xyz;";
const FX_FRAG_HEAD = /* glsl */ `
varying vec3 vFxW;
varying vec3 vFxO;
uniform float uDissolve;
uniform float uScan;
uniform float uScanOn;
uniform vec3 uScanO;
uniform float uLow;
uniform float uHigh;
uniform vec3 uEdge;
float fxHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float fxNoise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(fxHash(i), fxHash(i + vec3(1.0, 0.0, 0.0)), f.x), mix(fxHash(i + vec3(0.0, 1.0, 0.0)), fxHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
             mix(mix(fxHash(i + vec3(0.0, 0.0, 1.0)), fxHash(i + vec3(1.0, 0.0, 1.0)), f.x), mix(fxHash(i + vec3(0.0, 1.0, 1.0)), fxHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}`;
// a surface patch goes when uDissolve passes (k + 0.04) / 1.08; k mixes noise with height (fingertips first)
const FX_DISCARD = /* glsl */ `
float fxGap = 1.0;
if (uDissolve > 0.0) {
  float fxN = 0.6 * fxNoise(vFxO * 150.0) + 0.4 * fxNoise(vFxO * 430.0);
  float fxH = clamp((vFxW.y - uLow) / max(1e-4, uHigh - uLow), 0.0, 1.0);
  fxGap = (0.25 * fxN + 0.75 * (1.0 - fxH)) - (uDissolve * 1.08 - 0.04);
  if (fxGap < 0.0) discard;
}`;
// the light front: a bright shell of radius uScan around uScanO, with fine rings in its wake
const FX_GLOW = /* glsl */ `
if (uDissolve > 0.0) totalEmissiveRadiance += uEdge * (1.0 - smoothstep(0.0, 0.035, fxGap)) * 5.0;
if (uScanOn > 0.0) {
  float fxR = length(vFxW - uScanO);
  float fxD = fxR - uScan;
  float fxBand = exp(-fxD * fxD / 2.0e-5);
  float fxWake = smoothstep(-0.1, 0.0, fxD) * step(fxD, 0.0);
  float fxS = fxR * 280.0;
  float fxLine = 1.0 - min(abs(fract(fxS - 0.5) - 0.5) / max(fwidth(fxS), 1e-4), 1.0);
  totalEmissiveRadiance += uEdge * uScanOn * (fxBand * 3.5 + fxWake * (0.1 + 0.9 * fxLine));
}`;

function fxMaterial(params: THREE.MeshPhysicalMaterialParameters, fx: FX) {
  const m = new THREE.MeshPhysicalMaterial(params);
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, fx);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", `#include <common>\n${FX_VERT_HEAD}`)
      .replace("#include <project_vertex>", `#include <project_vertex>\n${FX_VERT_BODY}`);
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>\n${FX_FRAG_HEAD}`)
      .replace("#include <clipping_planes_fragment>", `#include <clipping_planes_fragment>\n${FX_DISCARD}`)
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>\n${FX_GLOW}`);
  };
  m.customProgramCacheKey = () => "film-fx";
  return m;
}
/** Shadow pass with the same dissolve, so shadows burn away with the surface. */
function fxDepth(fx: FX) {
  const m = new THREE.MeshDepthMaterial();
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, fx);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", `#include <common>\n${FX_VERT_HEAD}`)
      .replace("#include <project_vertex>", `#include <project_vertex>\n${FX_VERT_BODY}`);
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>\n${FX_FRAG_HEAD}`)
      .replace("#include <clipping_planes_fragment>", `#include <clipping_planes_fragment>\n${FX_DISCARD}`);
  };
  m.customProgramCacheKey = () => "film-fx-depth";
  return m;
}

/* =========================================================================================
   A hand: flat link frames posed either by forward kinematics or by recorded simulator poses
   ========================================================================================= */
interface RigJoint { axis: THREE.Vector3; lo: number; hi: number; finger: number; q0: number; k: number }
interface Tip { b: number; p: THREE.Vector3 }

class Rig {
  root = new THREE.Group();
  frames: THREE.Group[] = [];
  meshes: THREE.Mesh[] = [];
  world: THREE.Matrix4[];
  a: THREE.Matrix4[];
  b: THREE.Matrix4[];
  fx = fxUniforms();
  depth: THREE.MeshDepthMaterial;
  mats: THREE.MeshPhysicalMaterial[];
  pts: { b: number; p: THREE.Vector3 }[];
  dust: { b: number; p: THREE.Vector3; k: number; r: number }[];
  palm: THREE.Vector3;
  basis: THREE.Matrix4;
  /** what the current scene asks for: opacity, and dissolve (0 whole .. 1 gone) */
  want = 0;
  melt = 0;
  private local: THREE.Matrix4[] = [];
  private joints: (RigJoint | null)[] = [];
  private parent: number[] = [];
  private index = new Map<string, number>();
  private M = new THREE.Matrix4();
  private R = new THREE.Matrix4();
  private P = new THREE.Matrix4();

  /** orm: texture baked in Blender for this hand (R = ambient occlusion, G = roughness pattern). */
  constructor(h: FilmHand, geoms: Record<string, THREE.BufferGeometry>, params: Record<string, THREE.MeshPhysicalMaterialParameters>, orm?: THREE.Texture) {
    const mats: Record<string, THREE.MeshPhysicalMaterial> = {};
    for (const [k, p] of Object.entries(params)) mats[k] = fxMaterial(orm ? { ...p, aoMap: orm, aoMapIntensity: 0.9, roughnessMap: orm } : p, this.fx);
    this.mats = Object.values(mats);
    this.depth = fxDepth(this.fx);
    h.bodies.forEach((b: Body, i) => {
      this.index.set(b.name, i);
      this.parent.push(b.parent);
      this.local.push(new THREE.Matrix4().compose(V(b.pos[0], b.pos[1], b.pos[2]),
        new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]).normalize(), ONE));
      this.joints.push(b.joint ? { axis: V(b.joint.axis[0], b.joint.axis[1], b.joint.axis[2]).normalize(), lo: b.joint.range[0],
        hi: b.joint.range[1], finger: b.joint.finger, q0: b.joint.q0, k: b.joint.k } : null);
      const f = new THREE.Group();
      f.matrixAutoUpdate = false;
      for (const g of b.geoms) {
        const geo = geoms[g.mesh] ?? geoms[THREE.PropertyBinding.sanitizeNodeName(g.mesh)];
        if (!geo) continue;
        const m = new THREE.Mesh(geo, mats[g.mat] ?? this.mats[0]);
        m.position.set(g.pos[0], g.pos[1], g.pos[2]);
        m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
        m.updateMatrix();
        m.castShadow = m.receiveShadow = true;
        m.customDepthMaterial = this.depth;
        f.add(m);
        this.meshes.push(m);
      }
      this.frames.push(f);
      this.root.add(f);
    });
    const n = h.bodies.length;
    this.world = Array.from({ length: n }, () => new THREE.Matrix4());
    this.a = Array.from({ length: n }, () => new THREE.Matrix4());
    this.b = Array.from({ length: n }, () => new THREE.Matrix4());
    this.pts = h.points.map((p) => ({ b: p[0], p: V(p[1], p[2], p[3]) }));
    this.dust = h.dust.map((p, i) => ({ b: p[0], p: V(p[1], p[2], p[3]), k: p[4], r: hash(i + 7 * n) }));
    this.palm = V(h.palm[0], h.palm[1], h.palm[2]);
    const F = h.frame;   // rows of [b n d]
    this.basis = new THREE.Matrix4().makeBasis(V(F[0][0], F[1][0], F[2][0]), V(F[0][1], F[1][1], F[2][1]), V(F[0][2], F[1][2], F[2][2]));
  }

  /** Orientation that points the fingers along d with the thumb side towards b. */
  orient(d: THREE.Vector3, b: THREE.Vector3, out: THREE.Quaternion) {
    const dn = T3.copy(d).normalize(), n = T4.crossVectors(dn, b).normalize(), bb = T5.crossVectors(n, dn);
    this.M.makeBasis(bb, n, dn).multiply(this.R.copy(this.basis).transpose());
    return out.setFromRotationMatrix(this.M);
  }

  /** Palm centre at c, orientation q, fingers curled by the synergy. */
  pose(c: THREE.Vector3, q: THREE.Quaternion, curls: ArrayLike<number>, out = this.a, pre?: THREE.Matrix4) {
    this.P.makeRotationFromQuaternion(q);
    const p = T6.copy(this.palm).applyMatrix4(this.P);
    this.P.setPosition(c.x - p.x, c.y - p.y, c.z - p.z);
    if (pre) this.P.premultiply(pre);
    for (let i = 0; i < this.local.length; i++) {
      this.M.copy(this.local[i]);
      const j = this.joints[i];
      if (j) this.M.multiply(this.R.makeRotationAxis(j.axis, clamp(j.q0 + j.k * (j.finger >= 0 ? curls[j.finger] : 0), j.lo, j.hi)));
      out[i].multiplyMatrices(this.parent[i] < 0 ? this.P : out[this.parent[i]], this.M);
    }
    return out;
  }

  playback(run: FilmRun, u: number, out: THREE.Matrix4[]) {
    const F = run.frames.length, i = clamp(Math.floor(u), 0, F - 1), j = Math.min(F - 1, i + 1), w = clamp(u - i, 0, 1);
    for (const m of out) m.identity();
    run.links.forEach((name, k) => {
      const idx = this.index.get(name);
      if (idx === undefined) return;
      pose7(run.frames[i].links[k], MA);
      pose7(run.frames[j].links[k], MB);
      lerpMatrix(MA, MB, w, out[idx]).premultiply(SIM);
    });
    return out;
  }

  /** Blend two poses of the whole hand: the palm moves rigidly, every link interpolates relative to it. */
  blend(a: THREE.Matrix4[], b: THREE.Matrix4[], k: number, out: THREE.Matrix4[]) {
    const root = lerpMatrix(a[0], b[0], k, this.P);
    const ia = MA.copy(a[0]).invert(), ib = MB.copy(b[0]).invert();
    for (let n = out.length - 1; n >= 0; n--) {
      M2.multiplyMatrices(ia, a[n]);
      M3.multiplyMatrices(ib, b[n]);
      out[n].multiplyMatrices(root, lerpMatrix(M2, M3, k, M2));
    }
    return out;
  }

  apply(w: THREE.Matrix4[]) {
    w.forEach((m, i) => { this.world[i].copy(m); this.frames[i].matrix.copy(m); this.frames[i].matrixWorldNeedsUpdate = true; });
  }

  point(i: number, out: THREE.Vector3) { const p = this.pts[i]; return out.copy(p.p).applyMatrix4(this.world[p.b]); }
  pointIn(mats: THREE.Matrix4[], i: number, out: THREE.Vector3) { const p = this.pts[i]; return out.copy(p.p).applyMatrix4(mats[p.b]); }
  grain(i: number, out: THREE.Vector3) { const g = this.dust[i]; return out.copy(g.p).applyMatrix4(this.world[g.b]); }

  /** The surface point of a link that reaches furthest along dir in the given pose (kept in link coordinates). */
  extreme(body: string, mats: THREE.Matrix4[], dir: THREE.Vector3): Tip {
    const b = this.index.get(body) ?? -1, out = V(0, 0, 0), l = V(0, 0, 0), w = V(0, 0, 0);
    let best = -Infinity;
    if (b >= 0) {
      for (const child of this.frames[b].children) {
        const m = child as THREE.Mesh;
        if (!m.isMesh) continue;
        const pos = m.geometry.attributes.position;
        for (let i = 0; i < pos.count; i++) {
          l.fromBufferAttribute(pos, i).applyMatrix4(m.matrix);
          const s = w.copy(l).applyMatrix4(mats[b]).dot(dir);
          if (s > best) { best = s; out.copy(l); }
        }
      }
      return { b, p: out };
    }
    // fallback: the training point furthest along dir
    let k = 0;
    this.pts.forEach((p, i) => { const s = w.copy(p.p).applyMatrix4(mats[p.b]).dot(dir); if (s > best) { best = s; k = i; } });
    return { b: this.pts[k].b, p: this.pts[k].p.clone() };
  }
  tipOf(mats: THREE.Matrix4[], tip: Tip, out: THREE.Vector3) { return out.copy(tip.p).applyMatrix4(mats[tip.b]); }

  /** Height span of the hand right now (the dissolve runs from its top to its bottom). */
  range() {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < this.pts.length; i++) { const y = this.point(i, T1).y; if (y < lo) lo = y; if (y > hi) hi = y; }
    this.fx.uLow.value = lo - 0.012;
    this.fx.uHigh.value = hi + 0.012;
  }

  commit() {
    const o = this.want, m = this.melt;
    this.root.visible = o > 0.003 && m < 0.999;
    if (!this.root.visible) return;
    this.fx.uDissolve.value = m;
    const t = o < 0.999;
    for (const mat of this.mats) {
      if (mat.transparent !== t) { mat.transparent = t; mat.needsUpdate = true; }
      mat.opacity = o;
      mat.depthWrite = o > 0.6;
    }
    this.root.updateMatrixWorld(true);
  }
}

/* =========================================================================================
   Glowing grains (dissolve dust, messages, predictions): round soft points sized in world units
   ========================================================================================= */
class Grains {
  geo = new THREE.BufferGeometry();
  pos: Float32Array;
  alpha: Float32Array;
  mat: THREE.ShaderMaterial;
  obj: THREE.Points;
  constructor(public n: number, color: string, size: number, ring = false) {
    this.pos = new Float32Array(n * 3);
    this.alpha = new Float32Array(n);
    this.geo.setAttribute("position", new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute("aAlpha", new THREE.BufferAttribute(this.alpha, 1).setUsage(THREE.DynamicDrawUsage));
    this.mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uColor: { value: new THREE.Color(color) }, uSize: { value: size }, uScale: { value: 800 }, uOpacity: { value: 1 }, uRing: { value: ring ? 1 : 0 } },
      vertexShader: `uniform float uSize; uniform float uScale; attribute float aAlpha; varying float vA;
        void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;
        gl_PointSize = uSize * uScale / max(0.01, -mv.z); vA = aAlpha; }`,
      fragmentShader: `uniform vec3 uColor; uniform float uOpacity; uniform float uRing; varying float vA;
        void main(){ float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard;
        float a = mix(smoothstep(0.5, 0.05, d), smoothstep(0.5, 0.45, d) * smoothstep(0.33, 0.39, d), uRing);
        gl_FragColor = vec4(uColor * (1.0 + 1.5 * a * (1.0 - uRing)), a * vA * uOpacity); }`,
    });
    this.obj = new THREE.Points(this.geo, this.mat);
    this.obj.frustumCulled = false;
  }
  commit(count = this.n) {
    this.geo.setDrawRange(0, count);
    this.geo.attributes.position.needsUpdate = true;
    this.geo.attributes.aAlpha.needsUpdate = true;
  }
}

/* =========================================================================================
   Lines with a real width (WebGL draws plain lines 1 px wide): instanced quads, updated in place
   ========================================================================================= */
class FatLines {
  geo = new LineSegmentsGeometry();
  mat: LineMaterial;
  obj: LineSegments2;
  /** 6 floats per segment (start xyz, end xyz); colours use the same layout */
  pos: Float32Array;
  col: Float32Array | null = null;
  private posBuf: THREE.InterleavedBuffer;
  private colBuf: THREE.InterleavedBuffer | null = null;
  constructor(cap: number, width: number, color: string, opts: { colors?: boolean; additive?: boolean } = {}) {
    this.geo.setPositions(new Float32Array(cap * 6));
    this.posBuf = (this.geo.attributes.instanceStart as THREE.InterleavedBufferAttribute).data;
    this.posBuf.setUsage(THREE.DynamicDrawUsage);
    this.pos = this.posBuf.array as Float32Array;
    if (opts.colors) {
      this.geo.setColors(new Float32Array(cap * 6));
      this.colBuf = (this.geo.attributes.instanceColorStart as THREE.InterleavedBufferAttribute).data;
      this.colBuf.setUsage(THREE.DynamicDrawUsage);
      this.col = this.colBuf.array as Float32Array;
    }
    this.mat = new LineMaterial({ color: new THREE.Color(color), linewidth: width, vertexColors: !!opts.colors, transparent: true, depthWrite: false,
      blending: opts.additive === false ? THREE.NormalBlending : THREE.AdditiveBlending });
    this.obj = new LineSegments2(this.geo, this.mat);
    this.obj.frustumCulled = false;
    this.geo.instanceCount = 0;
  }
  /** upload what was written and draw n segments */
  commit(n: number) {
    this.geo.instanceCount = n;
    this.posBuf.needsUpdate = true;
    if (this.colBuf) this.colBuf.needsUpdate = true;
  }
  /** draw the first n segments of what is already uploaded */
  count(n: number) { this.geo.instanceCount = n; }
  dispose() { this.geo.dispose(); this.mat.dispose(); }
}

/** A wide, soft pool of light (for the floor under the hands). */
function poolTexture() {
  const s = 256, cv = document.createElement("canvas");
  cv.width = cv.height = s;
  const g = cv.getContext("2d")!;
  const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  gr.addColorStop(0, "rgba(255,255,255,0.85)"); gr.addColorStop(0.35, "rgba(255,255,255,0.45)");
  gr.addColorStop(0.7, "rgba(255,255,255,0.12)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, s, s);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Soft, tileable mottling for the box (colour in sRGB, roughness as data), so it reads as a real matte object. */
function surfaceNoise(S: number): [THREE.Texture, THREE.Texture] {
  const v = new Float32Array(S * S);
  for (const [cells, amp] of [[6, 0.5], [24, 0.3], [96, 0.2]] as const) {
    const grid = Array.from({ length: cells * cells }, (_, i) => hash(i * 7.13 + cells * 31.7));
    const at = (i: number, j: number) => grid[(j % cells) * cells + (i % cells)];
    for (let y = 0; y < S; y++) {
      const fy = (y / S) * cells, iy = Math.floor(fy), ty = fy - iy, sy = ty * ty * (3 - 2 * ty);
      for (let x = 0; x < S; x++) {
        const fx = (x / S) * cells, ix = Math.floor(fx), tx = fx - ix, sx = tx * tx * (3 - 2 * tx);
        v[y * S + x] += amp * lerp(lerp(at(ix, iy), at(ix + 1, iy), sx), lerp(at(ix, iy + 1), at(ix + 1, iy + 1), sx), sy);
      }
    }
  }
  const cv = document.createElement("canvas");
  cv.width = cv.height = S;
  const g = cv.getContext("2d")!;
  const img = g.createImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    const k = 234 + Math.round(21 * v[i]);
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = k;
    img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cv);
  map.colorSpace = THREE.SRGBColorSpace;
  return [map, new THREE.CanvasTexture(cv)];
}

function glowTexture(ring: boolean) {
  const s = 256, cv = document.createElement("canvas");
  cv.width = cv.height = s;
  const g = cv.getContext("2d")!;
  if (ring) {
    g.strokeStyle = "#ffffff"; g.lineWidth = 5; g.shadowColor = "#ffffff"; g.shadowBlur = 16;
    g.beginPath(); g.arc(s / 2, s / 2, s * 0.38, 0, Math.PI * 2); g.stroke();
  } else {
    const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.12, "rgba(225,235,255,0.95)");
    gr.addColorStop(0.4, "rgba(140,170,255,0.28)"); gr.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = gr; g.fillRect(0, 0, s, s);
  }
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/* =========================================================================================
   The story
   ========================================================================================= */
type Run = FilmRun & { schedule: { t0: number; fan: number; exec: number; c: number }[]; span: number };
interface RunState { frame: number; cycle: number; fan: number; exec: number; pre: boolean }
type Key = "A" | "X";

const GOAL = new THREE.Color("#f2f5f8"), GOAL_DONE = new THREE.Color("#a9f0c2");
const FAN = new THREE.Color("#ffb04a"), FAN_BEST = new THREE.Color("#fff1d6");

export class Film {
  scene = new THREE.Group();
  private sim = new THREE.Group();
  private A: Rig;
  private Xh: Rig;
  private G: Rig;
  private tips: Record<Key, Tip>;
  private dust: { A: Grains; X: Grains; G: Grains };
  private handPts: THREE.InstancedMesh;
  private boxPts: THREE.InstancedMesh;
  private pred: Grains;
  private edges: FatLines;
  private cross: FatLines;
  private pulses: Grains;
  private loss: FatLines;
  private lossBase: THREE.Line;
  private lossHead: THREE.Mesh;
  private lossPts: THREE.Vector3[];
  private lossVals: number[];
  private lmin: number;
  private lmax: number;
  private grid: THREE.Mesh;
  private gridMat: THREE.ShaderMaterial;
  private sweep: THREE.DirectionalLight;
  private flash: THREE.Sprite;
  private ring: THREE.Sprite;
  private plate: THREE.Mesh;
  private plateMats: THREE.MeshStandardMaterial[];
  private box: THREE.Mesh;
  private boxMat: THREE.MeshPhysicalMaterial;
  private ghost: THREE.Mesh;
  private ghostMat: THREE.MeshPhysicalMaterial;
  private ghostEdges: FatLines;
  private fanLines: FatLines;
  private fat: FatLines[] = [];
  private motes: Grains;
  private moteSeed: Float32Array;
  private pool: THREE.Mesh;
  private poolMat: THREE.MeshBasicMaterial;
  private corners: THREE.Vector3[] = [];
  private goal: THREE.Mesh;
  private goalMat: THREE.MeshBasicMaterial;
  private goalPulse: THREE.Mesh;
  private goalPulseMat: THREE.MeshBasicMaterial;
  private runs: { ability: Run; allegro: Run };
  private train: { A: THREE.Vector3[][][]; X: THREE.Vector3[][][]; AB: THREE.Vector3[][][]; XB: THREE.Vector3[][][] };
  private nodes: THREE.Vector3[][] = [Array.from({ length: 150 }, () => V(0, 0, 0)), Array.from({ length: 150 }, () => V(0, 0, 0))];
  private disposables: { dispose(): void }[] = [];
  private M = new THREE.Matrix4();
  private v = new THREE.Vector3();
  private q = new THREE.Quaternion();
  private s = new THREE.Vector3(1, 1, 1);
  private curls = new Float32Array(5);
  private edgeCap = 2600;
  /** where the names sit when the three hands stand in a row (below the lowest hand) */
  private restBase = -0.15;
  /** real-time vertical-axis rotation angle (rad) for the final showcase loop */

  constructor(data: FilmData, geoms: { ability: Record<string, THREE.BufferGeometry>; xhand: Record<string, THREE.BufferGeometry>; allegro: Record<string, THREE.BufferGeometry> }, maxAniso: number,
    orm?: { ability: THREE.Texture; xhand: THREE.Texture; allegro: THREE.Texture }) {
    this.sim.matrixAutoUpdate = false;
    this.sim.matrix.copy(SIM);
    this.scene.add(this.sim);

    // ---- hands
    this.A = new Rig(data.hands.ability, geoms.ability, {
      shell: { color: "#2b2e33", roughness: 0.4, metalness: 0.08, clearcoat: 0.55, clearcoatRoughness: 0.3 },
      dark: { color: "#1b1c1f", roughness: 0.55, metalness: 0.2 },
      rubber: { color: "#131416", roughness: 0.85, sheen: 0.6, sheenRoughness: 0.6, sheenColor: "#5a5f69" },
    }, orm?.ability);
    this.Xh = new Rig(data.hands.xhand, geoms.xhand, {
      shell: { color: "#ebe9e4", roughness: 0.36, clearcoat: 0.35, clearcoatRoughness: 0.3 },
      dark: { color: "#2a2c30", roughness: 0.5, metalness: 0.3 },
      rubber: { color: "#1a1b1d", roughness: 0.8, sheen: 0.6, sheenRoughness: 0.6, sheenColor: "#5a5f69" },
    }, orm?.xhand);
    this.G = new Rig(data.allegro, geoms.allegro, {
      black: { color: "#2c2e33", metalness: 0.55, roughness: 0.4, clearcoat: 0.1 },
      white: { color: "#e6e4df", roughness: 0.8, sheen: 0.45, sheenRoughness: 0.5, sheenColor: "#ffffff" },
    }, orm?.allegro);
    for (const r of [this.A, this.Xh, this.G]) { this.scene.add(r.root); this.disposables.push(...r.mats, r.depth); }
    // the exact fingertip of each pointing index finger, so the two tips meet without overlap
    const tip = (rig: Rig, key: Key, body: string) => rig.extreme(body, rig.pose(V(0, 0, 0), rig.orient(X, Y, Q1), POINT[key], rig.b), X);
    this.tips = { A: tip(this.A, "A", "index_L2"), X: tip(this.Xh, "X", "right_hand_index_rota_tip") };
    let rb = Infinity;
    for (const r of [this.A, this.Xh, this.G]) {
      const m = r.pose(V(0, 0, 0), r.orient(Y, X, Q1), OPEN, r.b);
      for (let k = 0; k < r.pts.length; k++) rb = Math.min(rb, r.pointIn(m, k, T1).y);
    }
    this.restBase = rb - 0.05;

    // ---- light that glides across the hands as they arrive; the spark where the fingertips meet
    this.sweep = new THREE.DirectionalLight("#fff1e0", 0);
    this.scene.add(this.sweep, this.sweep.target);
    const spark = (ring: boolean, color: THREE.Color) => {
      const map = glowTexture(ring);
      const m = new THREE.SpriteMaterial({ map, color, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, transparent: true });
      const s = new THREE.Sprite(m);
      s.renderOrder = 10;
      s.visible = false;
      this.scene.add(s);
      this.disposables.push(map, m);
      return s;
    };
    this.flash = spark(false, new THREE.Color(2.6, 2.8, 3.4));
    this.ring = spark(true, new THREE.Color(0.9, 1.1, 1.7));

    // ---- points
    this.dust = { A: new Grains(this.A.dust.length, "#9db8ff", 0.0016), X: new Grains(this.Xh.dust.length, "#9db8ff", 0.0016), G: new Grains(this.G.dust.length, "#9db8ff", 0.0016) };
    this.pred = new Grains(200, "#f4f7ff", 0.0095, true);   // rings: where the model thinks each box point goes
    this.pulses = new Grains(900, "#ffffff", 0.0032);
    for (const g of [this.dust.A, this.dust.X, this.dust.G, this.pred, this.pulses]) { this.scene.add(g.obj); this.disposables.push(g.geo, g.mat); }
    const sphere = new THREE.SphereGeometry(1, 16, 12);
    this.handPts = new THREE.InstancedMesh(sphere, new THREE.MeshStandardMaterial({ color: "#a8c0ff", emissive: "#4467e0", emissiveIntensity: 1.6, roughness: 0.3 }), 150);
    this.boxPts = new THREE.InstancedMesh(sphere, new THREE.MeshStandardMaterial({ color: "#ffc46b", emissive: "#c26f10", emissiveIntensity: 1.4, roughness: 0.35 }), 200);
    const zero = new THREE.Matrix4().makeScale(0, 0, 0);
    for (const m of [this.handPts, this.boxPts]) {
      for (let i = 0; i < m.count; i++) m.setMatrixAt(i, zero);
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      m.frustumCulled = false;
      this.scene.add(m);
      this.disposables.push(m.material as THREE.Material);
    }
    this.disposables.push(sphere);

    // ---- the network, drawn with real line widths so the graph reads on every screen
    const fat = (cap: number, width: number, color: string, opts?: { colors?: boolean; additive?: boolean }, parent: THREE.Object3D = this.scene) => {
      const l = new FatLines(cap, width, color, opts);
      parent.add(l.obj);
      this.fat.push(l);
      this.disposables.push(l);
      return l;
    };
    this.edges = fat(this.edgeCap, 1.3, "#6f8fe8");
    this.cross = fat(this.edgeCap, 2.0, "#ffb54d");

    // ---- validation loss, drawn as training goes (log scale), above the two graphs
    this.lossVals = data.loss;
    this.lmin = Math.log10(Math.min(...data.loss));
    this.lmax = Math.log10(Math.max(...data.loss));
    const N = data.loss.length;
    this.lossPts = data.loss.map((v, i) => V(-0.1 + (0.2 * i) / (N - 1), 0.172 + (0.062 * (Math.log10(v) - this.lmin)) / (this.lmax - this.lmin), -0.1));
    this.loss = fat(N - 1, 2.2, "#d6e4ff");
    for (let k = 0; k < N - 1; k++) {
      const a = this.lossPts[k], b = this.lossPts[k + 1];
      this.loss.pos.set([a.x, a.y, a.z, b.x, b.y, b.z], k * 6);
    }
    this.loss.commit(0);
    const bg = new THREE.BufferGeometry().setFromPoints([V(-0.105, 0.166, -0.1), V(0.105, 0.166, -0.1)]);
    this.lossBase = new THREE.Line(bg, new THREE.LineBasicMaterial({ color: "#7f8da6", transparent: true, opacity: 0, depthWrite: false }));
    const hg = new THREE.SphereGeometry(0.0022, 12, 8);
    this.lossHead = new THREE.Mesh(hg, new THREE.MeshBasicMaterial({ color: "#f4f8ff", transparent: true, opacity: 0, depthWrite: false }));
    for (const o of [this.lossBase, this.lossHead]) { o.frustumCulled = false; this.scene.add(o); }
    this.disposables.push(bg, hg, this.lossBase.material as THREE.Material, this.lossHead.material as THREE.Material);

    // ---- abstract 3D space: a floor grid that fades with distance, with the two world axes
    this.gridMat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { uOpacity: { value: 0 }, uRadius: { value: 1.5 }, uColor: { value: new THREE.Color("#7d8fb0") } },
      vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `uniform float uOpacity; uniform float uRadius; uniform vec3 uColor; varying vec3 vW;
        float grid(vec2 p, float s){ vec2 q = p / s; vec2 g = abs(fract(q - 0.5) - 0.5) / fwidth(q); return 1.0 - min(min(g.x, g.y), 1.0); }
        float axis(float c){ return 1.0 - min(abs(c) / (1.6 * fwidth(c)), 1.0); }
        void main(){
          float fade = 1.0 - smoothstep(0.25 * uRadius, uRadius, length(vW.xz));
          float a = 0.16 * grid(vW.xz, 0.05) + 0.42 * grid(vW.xz, 0.25);
          float ax = axis(vW.z), az = axis(vW.x);
          vec3 c = mix(uColor, vec3(0.86, 0.38, 0.4), ax);
          c = mix(c, vec3(0.42, 0.6, 0.98), az * (1.0 - ax));
          a = max(a, 0.75 * max(ax, az));
          gl_FragColor = vec4(c, a * fade * uOpacity);
        }`,
    });
    this.grid = new THREE.Mesh(new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2), this.gridMat);
    this.grid.position.y = -0.17;
    this.grid.renderOrder = -1;
    this.scene.add(this.grid);
    this.disposables.push(this.grid.geometry, this.gridMat);

    // ---- bench, box, the model's imagined futures, goal (simulator frame)
    const bb = breadboardTextures(maxAniso, false);   // no ruler numbers: the only words on screen are hand names
    const top = new THREE.MeshStandardMaterial({ map: bb.map, bumpMap: bb.bump, bumpScale: 1.2, roughness: 0.46, metalness: 0.7, envMapIntensity: 0.6 });
    const side = new THREE.MeshStandardMaterial({ color: "#1d1f23", roughness: 0.36, metalness: 0.8 });
    this.plateMats = [top, side];
    this.plate = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.7, 0.025), [side, side, side, side, top, side]);
    this.plate.position.z = -0.0125;
    this.plate.receiveShadow = this.plate.castShadow = true;
    this.sim.add(this.plate);
    this.disposables.push(bb.map, bb.bump, top, side, this.plate.geometry);
    const [hx, hy, hz] = data.half;
    const [boxMap, boxRough] = surfaceNoise(512);
    this.boxMat = new THREE.MeshPhysicalMaterial({ color: "#e2ddd2", roughness: 0.74, map: boxMap, roughnessMap: boxRough, transparent: true });
    this.disposables.push(boxMap, boxRough);
    this.box = new THREE.Mesh(new RoundedBoxGeometry(2 * hx, 2 * hy, 2 * hz, 4, 0.004), this.boxMat);
    this.box.castShadow = this.box.receiveShadow = true;
    const gbox = new THREE.BoxGeometry(2 * hx, 2 * hy, 2 * hz);
    this.ghostMat = new THREE.MeshPhysicalMaterial({ color: "#f0a640", emissive: "#a35d05", emissiveIntensity: 0.9, transparent: true, opacity: 0, depthWrite: false, roughness: 0.3 });
    this.ghost = new THREE.Mesh(gbox, this.ghostMat);
    for (const a of [-1, 1]) for (const b of [-1, 1]) {
      this.corners.push(V(-hx, a * hy, b * hz), V(hx, a * hy, b * hz));
      this.corners.push(V(a * hx, -hy, b * hz), V(a * hx, hy, b * hz));
      this.corners.push(V(a * hx, b * hy, -hz), V(a * hx, b * hy, hz));
    }
    this.ghostEdges = fat(12, 2.2, "#ffd08a", { additive: false }, this.sim);
    this.corners.forEach((c, j) => this.ghostEdges.pos.set([c.x, c.y, c.z], j * 3));
    this.ghostEdges.commit(12);
    this.fanLines = fat(40 * 12, 1.4, "#ffffff", { colors: true }, this.sim);
    this.goalMat = new THREE.MeshBasicMaterial({ color: GOAL.clone(), transparent: true, opacity: 0 });
    this.goal = new THREE.Mesh(goalGeometry(hx, hy), this.goalMat);
    this.goalPulseMat = new THREE.MeshBasicMaterial({ color: GOAL_DONE.clone(), transparent: true, opacity: 0, depthWrite: false });
    this.goalPulse = new THREE.Mesh(this.goal.geometry, this.goalPulseMat);
    for (const o of [this.box, this.ghost, this.ghostEdges.obj, this.fanLines.obj, this.goal, this.goalPulse]) { o.matrixAutoUpdate = false; this.sim.add(o); }
    this.disposables.push(this.box.geometry, this.boxMat, gbox, this.ghostMat, this.goal.geometry, this.goalMat, this.goalPulseMat);

    // ---- dust in the lab air: slow motes catching the light, only where the lab is visible
    this.motes = new Grains(360, "#fff2df", 0.0011);
    this.moteSeed = new Float32Array(360 * 4).map((_, i) => hash(i * 3.17 + 101));
    this.scene.add(this.motes.obj);
    this.disposables.push(this.motes.geo, this.motes.mat);
    // ---- a soft pool of light on the floor grid under the hands
    const poolTex = poolTexture();
    this.poolMat = new THREE.MeshBasicMaterial({ map: poolTex, color: new THREE.Color(0.32, 0.42, 0.7), transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false });
    this.pool = new THREE.Mesh(new THREE.CircleGeometry(0.6, 48).rotateX(-Math.PI / 2), this.poolMat);
    this.pool.position.y = -0.1695;
    this.pool.renderOrder = -1;
    this.pool.visible = false;
    this.scene.add(this.pool);
    this.disposables.push(poolTex, this.poolMat, this.pool.geometry);

    // ---- recorded planner runs on a timeline: imagine the futures, pick one, act
    const schedule = (r: FilmRun): Run => {
      let t0 = 0;
      const sch = r.cycles.map((c, k) => {
        const s = { t0, fan: k < 2 ? 1.7 : 1.0, exec: Math.max(0.45, (c.end - c.start) * 0.05), c: k };
        t0 += s.fan + s.exec;
        return s;
      });
      return { ...r, schedule: sch, span: t0 };
    };
    this.runs = { ability: schedule(data.runs.ability), allegro: schedule(data.runs.allegro) };

    // ---- training pushes as points (simulator mm -> world)
    const conv = (pushes: { hand: number[][]; box: number[][] }[], off: THREE.Vector3) => {
      const H: THREE.Vector3[][][] = [], B: THREE.Vector3[][][] = [];
      for (const p of pushes) {
        // centre each push on the middle of the box's path
        const c0 = p.box[0], c1 = p.box[p.box.length - 1];
        let cx = 0, cy = 0;
        for (let i = 0; i < c0.length; i += 3) { cx += c0[i] + c1[i]; cy += c0[i + 1] + c1[i + 1]; }
        cx /= (2 * c0.length) / 3; cy /= (2 * c0.length) / 3;
        const w = (a: number[]) => { const out: THREE.Vector3[] = []; for (let i = 0; i < a.length; i += 3) out.push(V((a[i] - cx) / 1000 + off.x, a[i + 2] / 1000 + off.y, -(a[i + 1] - cy) / 1000 + off.z)); return out; };
        H.push(p.hand.map(w));
        B.push(p.box.map(w));
      }
      return [H, B];
    };
    const [AH, AB] = conv(data.train.ability, V(-0.23, -0.07, 0));
    const [XH, XB] = conv(data.train.xhand, V(0.23, -0.07, 0));
    this.train = { A: AH, X: XH, AB, XB };
  }

  /* -------------------------------------------------------------------------------- poses */
  private mix(a: number[], b: number[], k: number) { for (let f = 0; f < 5; f++) this.curls[f] = lerp(a[f], b[f], k); return this.curls; }
  /** A slow float, so a resting hand is never frozen. */
  private float(now: number, phase: number) { return 0.0025 * Math.sin(now * 1.15 + phase * 1.3); }
  /** One finger-by-finger wave: the new hand says hello. */
  private hello(t: number) {
    const g = ss(4.2, 4.6, t) * (1 - ss(6.0, 6.5, t));
    for (let f = 0; f < 5; f++) {
      const x = clamp((t - 4.4 - 0.1 * f) / 1.6);
      this.curls[f] = 0.06 + g * 0.5 * (0.5 - 0.5 * Math.cos(2 * Math.PI * x));
    }
    return this.curls;
  }
  /** Ability Hand on the left, XHand on the right: fingers towards each other, backs turned up to the camera. */
  private reachPose(key: Key) {
    const n = V(0, 0.75, 0.66).normalize(), d = key === "A" ? V(1, 0, 0) : V(-1, 0, 0);
    return { c: V(key === "A" ? -0.17 : 0.17, -0.005, 0), d, b: new THREE.Vector3().crossVectors(n, d) };
  }
  /** The reach: fingers go from open to pointing, then the hand slides so its index tip meets the other's at the origin. */
  private touchPlace(rig: Rig, key: Key, fingers: number, reach: number, out: { c: THREE.Vector3; q: THREE.Quaternion }) {
    const r = this.reachPose(key), sgn = key === "A" ? -1 : 1;
    rig.orient(r.d, r.b, out.q);
    const curls = this.mix(RELAX[key], POINT[key], fingers);
    const tip0 = rig.tipOf(rig.pose(r.c, out.q, curls, rig.b), this.tips[key], T1);
    out.c.copy(r.c).add(T2.set(sgn * 0.0004, 0, 0).sub(tip0).multiplyScalar(reach));
    return curls;
  }
  /** The new hand: flies in, turns to show itself, waves. */
  private meetPlace(tau: number, now: number) {
    const k = easeOutExpo(clamp((tau - 1.4) / 3.0));
    const yaw = lerp(-0.35, 0.55, easeInOut(ss(4.0, 7.4, tau))) + (1 - k) * 1.2;
    const q = this.G.orient(Y, X, new THREE.Quaternion()).premultiply(Q2.setFromEuler(E1.set(0, yaw, (1 - k) * 0.5)));
    const c = V(0.95, -0.12, -0.5).lerp(V(0, -0.03, 0), k);
    c.y += this.float(now, 0.5) * k;
    return { c, q, k };
  }

  private setBox(m: THREE.Object3D, p: number[]) { pose7(p, m.matrix); m.matrixWorldNeedsUpdate = true; }

  private inst(m: THREE.InstancedMesh, i: number, p: THREE.Vector3, s: number) {
    this.M.compose(p, this.q.identity(), this.s.set(s, s, s));
    m.setMatrixAt(i, this.M);
  }

  private showGrid(o: number, radius: number) {
    this.grid.visible = this.pool.visible = o > 0.003;
    this.poolMat.opacity = 0.3 * o;
    this.gridMat.uniforms.uOpacity.value = o;
    this.gridMat.uniforms.uRadius.value = radius;
  }

  /* ---------------------------------------------------------------------------------- frame */
  /** t: story time (from scroll); now: wall-clock seconds, for idle motion only. */
  update(t: number, now: number, camera: THREE.PerspectiveCamera, scene3: THREE.Scene, viewH: number, dpr: number) {
    const i = sceneIndex(t), tau = t - STARTS[i];
    for (const r of [this.A, this.Xh, this.G]) { r.want = 0; r.melt = 0; r.fx.uScanOn.value = 0; }
    for (const g of [this.dust.A, this.dust.X, this.dust.G, this.pulses, this.pred]) g.obj.visible = false;
    this.handPts.visible = this.boxPts.visible = false;
    this.edges.obj.visible = this.cross.obj.visible = false;
    this.loss.obj.visible = this.lossBase.visible = this.lossHead.visible = false;
    this.grid.visible = false;
    this.sweep.intensity = 0;
    this.flash.visible = this.ring.visible = false;
    this.plate.visible = this.box.visible = this.ghost.visible = this.ghostEdges.obj.visible = this.fanLines.obj.visible = this.goal.visible = this.goalPulse.visible = false;
    let bg = 0.6, blur = 0.1, envI = 1, fade = 0, shake = 0, breath = 1;
    let labelY: number | null = null;
    let labelX: Record<"A" | "X" | "G", number> | null = null;
    const tags = { A: 0, X: 0, G: 0 };
    const caps = [0, 0];   // the intro's two captions: the simulator, the task

    switch (SCENES[i].id) {
      case "sim": {
        // the simulator (SAPIEN physics): a table, a box, its goal and a robot hand, all still; a ghost of the box shows
        // where the task wants it (the hand's motion is left for the planning scenes)
        const r = this.runs.ability, show = ss(0.3, 1.6, tau);
        bg = 0.06; blur = 0.6; envI = 0.85;
        this.showGrid(0.7 * show, 1.5);
        this.bench(show);
        this.A.apply(this.A.playback(r, 0, this.A.a));
        this.A.want = ss(1.0, 2.0, tau);
        this.showStill(r.frames[0].box, r.goal, show);
        // the box's way to the goal, drawn as its outline gliding there (twice), during the task caption
        const g = ss(5.8, 6.4, tau) * (1 - ss(10.4, 11.0, tau));
        if (g > 0.003) {
          const k = easeInOut(clamp((((tau - 6.0) % 2.4) + 2.4) % 2.4 / 1.8));
          pose7(r.frames[0].box, MA).decompose(FP0, FQ0, FS);
          pose7(r.goal, MB).decompose(FP1, FQ1, FS);
          this.M.compose(FP0.lerp(FP1, k), FQ0.slerp(FQ1, k), ONE);
          for (const o of [this.ghost, this.ghostEdges.obj]) { o.matrix.copy(this.M); o.matrixWorldNeedsUpdate = true; }
          const fadeEnds = Math.min(ss(0, 0.15, k), 1 - ss(0.9, 1, k) * 0.6);
          this.ghostMat.opacity = 0.3 * g * fadeEnds;
          this.ghostEdges.mat.opacity = g * fadeEnds;
          this.ghost.visible = this.ghostEdges.obj.visible = true;
        }
        fade = Math.max(1 - ss(0, 0.8, tau), ss(10.9, 11.9, tau));
        caps[0] = ss(1.2, 1.9, tau) * (1 - ss(4.9, 5.5, tau));
        caps[1] = ss(5.6, 6.3, tau) * (1 - ss(10.5, 11.1, tau));
        break;
      }
      case "arrive": {
        // out of the dark, from either side, turning as they come
        const k = easeOutExpo(clamp((tau - 0.3) / 3.6));
        for (const [rig, key, sgn] of [[this.A, "A", -1], [this.Xh, "X", 1]] as const) {
          const r = this.reachPose(key);
          const q = rig.orient(r.d, r.b, Q1).premultiply(Q2.setFromEuler(E1.set(0, (1 - k) * sgn * 1.1, (1 - k) * -sgn * 0.5)));
          const ctr = V(sgn * 0.95, -0.12, -0.45).lerp(r.c, k);
          ctr.y += this.float(now, sgn) * k;
          rig.apply(rig.pose(ctr, q, this.mix(RELAX[key], RELAX[key], 0)));
          rig.want = 1;
        }
        bg = 0.6 * ss(0.4, 3.0, tau);
        fade = 1 - ss(0, 0.7, tau);
        const sw = lerp(-1.25, 1.25, ss(0.6, 4.6, tau));
        this.sweep.position.set(2 * Math.sin(sw), 0.7, 2 * Math.cos(sw));
        this.sweep.intensity = 2.4 * ss(0.6, 1.6, tau) * (1 - ss(3.6, 4.8, tau));
        tags.A = tags.X = ss(2.8, 3.6, tau);
        break;
      }
      case "touch": {
        // index fingers point, the hands reach, the last centimetre is slow; at the touch a light spreads over both hands
        const fingers = ss(0, 1.4, tau);
        const reach = 0.85 * easeInOut(clamp((tau - 1.4) / 2.0)) + 0.15 * easeInOut(clamp((tau - 3.2) / 1.4));
        const hit = tau - 4.6;
        const pl = { c: new THREE.Vector3(), q: new THREE.Quaternion() };
        for (const [rig, key, sgn] of [[this.A, "A", -1], [this.Xh, "X", 1]] as const) {
          const curls = this.touchPlace(rig, key, fingers, reach, pl);
          pl.c.y += this.float(now, sgn) * (1 - reach);
          rig.apply(rig.pose(pl.c, pl.q, curls));
          rig.want = 1;
          rig.fx.uScanO.value.set(0, 0, 0);
          rig.fx.uScan.value = 0.34 * easeOut(clamp(hit / 1.8));
          rig.fx.uScanOn.value = hit > 0 ? ss(0, 0.06, hit) * (1 - ss(1.6, 2.3, hit)) : 0;
        }
        if (hit > 0) {
          const fl = ss(0, 0.05, hit) * Math.exp(-hit / 0.4);
          this.flash.visible = fl > 0.003;
          this.flash.scale.setScalar(0.03 + 0.05 * fl);
          (this.flash.material as THREE.SpriteMaterial).opacity = fl;
          const rr = clamp(hit / 1.3);
          this.ring.visible = rr < 1;
          this.ring.scale.setScalar(0.01 + 0.22 * easeOut(rr));
          (this.ring.material as THREE.SpriteMaterial).opacity = 0.6 * (1 - rr);
          shake = 0.0016 * Math.exp(-hit / 0.22) * Math.sin(hit * 90);
          this.showGrid(ss(0.6, 2.0, hit), lerp(0.1, 1.5, easeInOut(ss(0.6, 2.4, hit))));
        }
        const g = hit > 0 ? ss(0.3, 1.9, hit) : 0;
        bg = lerp(0.6, 0.05, g); blur = lerp(0.1, 0.6, g); envI = lerp(1, 0.75, g);
        tags.A = tags.X = 1 - ss(0.4, 1.2, tau);
        break;
      }
      case "space": {
        // in the empty space the hands let go and turn to face us
        const k = easeInOut(ss(0, 2.6, tau));
        const pl = { c: new THREE.Vector3(), q: new THREE.Quaternion() };
        for (const [rig, key, x] of [[this.A, "A", -0.17], [this.Xh, "X", 0.17]] as const) {
          this.touchPlace(rig, key, 1, 1, pl);
          const q = pl.q.slerp(rig.orient(Y, X, Q2), k);
          rig.apply(rig.pose(pl.c.lerp(V(x, 0, 0), k), q, this.mix(POINT[key], OPEN, k)));
          rig.want = 1;
        }
        bg = 0.05; blur = 0.6; envI = 0.75;
        this.showGrid(1, 1.5);
        break;
      }
      case "points": {
        // each surface burns away from the fingertips down; its grains stream into the 50 points
        bg = 0.05; blur = 0.6; envI = 0.75;
        this.showGrid(1, 1.5);
        const T0 = 0.3, TD = 3.0;
        for (const [rig, g, x, base] of [[this.A, this.dust.A, -0.17, 0], [this.Xh, this.dust.X, 0.17, 50]] as const) {
          rig.apply(rig.pose(V(x, 0, 0), rig.orient(Y, X, Q1), this.mix(OPEN, OPEN, 0)));
          rig.range();
          rig.want = 1;
          rig.melt = clamp((tau - T0) / TD);
          this.grains(rig, g, tau, T0, TD, false);
          this.growPoints(rig, base, tau, T0, TD);
        }
        this.handPts.count = 100; this.handPts.visible = true; this.handPts.instanceMatrix.needsUpdate = true;
        break;
      }
      case "train":
        bg = 0.035; blur = 0.6; envI = 0.75;
        this.showGrid(lerp(1, 0.4, ss(0, 2.4, tau)), 1.5);
        this.trainScene(tau, now);
        break;
      case "test": {
        // the trained model at work: imagine where each candidate push would take the box, pick the best, act
        const r = this.runs.ability, W0 = 2.4, W1 = 15.6;
        bg = lerp(0.035, 0.3, ss(0.2, 2.6, tau)); blur = lerp(0.6, 0.45, ss(0.2, 2.6, tau)); envI = lerp(0.75, 1, ss(0, 2, tau));
        this.showGrid(0.4 * (1 - ss(0, 1.2, tau)), 1.5);
        this.bench(ss(0.1, 1.5, tau));
        const u = this.runAt(r, (tau - W0) * (r.span / (W1 - W0)));
        this.A.apply(this.A.playback(r, u.frame, this.A.a));
        this.A.range();
        this.A.want = 1;
        this.A.melt = 1 - ss(0.3, 1.9, tau);
        this.showRun(r, u, ss(0.2, 1.4, tau), tau - W1);
        break;
      }
      case "meet": {
        // the tested hand and its bench leave; a new hand arrives, shows itself, waves, then becomes points like the others
        const rA = this.runs.ability;
        if (tau < 1.6) {
          this.A.apply(this.A.playback(rA, rA.frames.length - 1, this.A.a));
          this.A.range();
          this.A.want = 1;
          this.A.melt = ss(0, 1.3, tau);
          this.showStill(rA.frames[rA.frames.length - 1].box, rA.goal, 1 - ss(0.2, 1.4, tau), 1);
        }
        this.bench(1 - ss(0.2, 1.6, tau));
        const g = ss(0.5, 2.5, tau);
        bg = lerp(0.3, 0.6, g); blur = lerp(0.45, 0.1, g);
        const pl = this.meetPlace(tau, now);
        if (pl.k > 0.0005) {
          this.G.apply(this.G.pose(pl.c, pl.q, this.hello(tau)));
          this.G.range();
          this.G.want = 1;
          const T0 = 6.3, TD = 1.5;
          this.G.melt = clamp((tau - T0) / TD);
          this.grains(this.G, this.dust.G, tau, T0, TD, false);
          for (let k = 0; k < 100; k++) this.inst(this.handPts, k, T1.set(0, -10, 0), 0);
          this.growPoints(this.G, 100, tau, T0, TD);
          this.handPts.count = 150; this.handPts.visible = tau > T0; this.handPts.instanceMatrix.needsUpdate = true;
        }
        tags.G = ss(3.4, 4.2, tau) * (1 - ss(6.0, 6.6, tau));
        break;
      }
      case "unseen": {
        // its points travel to the bench and re-form the hand; the same model, never trained on it, plans and pushes
        const rg = this.runs.allegro, W0 = 6.0, W1 = 17.4;
        const g = ss(0, 2.0, tau);
        bg = lerp(0.6, 0.3, g); blur = lerp(0.1, 0.45, g);
        this.bench(ss(0.2, 1.8, tau));
        const u = this.runAt(rg, (tau - W0) * (rg.span / (W1 - W0)));
        const pl = this.meetPlace(SCENES.find((sc) => sc.id === "meet")!.dur, now);
        const from = this.G.pose(pl.c, pl.q, this.mix(OPEN, OPEN, 0), this.G.b);
        const to = this.G.playback(rg, u.frame, this.G.a);
        const travel = easeInOut(ss(0.3, 2.3, tau)), pts = 1 - ss(4.6, 5.6, tau);
        for (let k = 0; k < 100; k++) this.inst(this.handPts, k, T1.set(0, -10, 0), 0);
        for (let k = 0; k < 50; k++) this.inst(this.handPts, 100 + k, this.G.pointIn(from, k, T1).lerp(this.G.pointIn(to, k, T2), travel), 0.0036 * pts);
        this.handPts.count = 150; this.handPts.visible = pts > 0.01; this.handPts.instanceMatrix.needsUpdate = true;
        this.G.apply(to);
        this.G.range();
        const T0 = 3.6, TD = 2.2;
        this.G.want = 1;
        this.G.melt = 1 - clamp((tau - T0) / TD);
        this.grains(this.G, this.dust.G, tau, T0, TD, true);
        this.showRun(rg, u, ss(0.4, 1.6, tau), tau - W1);
        break;
      }
      case "close": {
        // the three hands gather in the lab, palms to us, and hold still: the outro film starts on exactly this frame
        const rg = this.runs.allegro, k = easeInOut(ss(0, 2.8, tau));
        const g = ss(0, 2.8, tau);
        bg = lerp(0.3, 0.6, g); blur = lerp(0.45, 0.1, g);
        breath = 1 - ss(2.4, 3.4, tau);
        this.bench(1 - ss(0, 1.6, tau));
        if (tau < 1.6) this.showStill(rg.frames[rg.frames.length - 1].box, rg.goal, 1 - ss(0, 1.4, tau), 1);
        this.G.playback(rg, rg.frames.length - 1, this.G.a);
        this.G.pose(V(0, 0, 0), this.G.orient(Y, X, Q1), OPEN, this.G.b);
        this.G.apply(this.G.blend(this.G.a, this.G.b, k, this.G.a));
        this.G.want = 1;
        for (const [rig, x] of [[this.A, -0.25], [this.Xh, 0.25]] as const) {
          rig.apply(rig.pose(V(x, 0, 0), rig.orient(Y, X, Q1), OPEN));
          rig.range();
          rig.want = 1;
          rig.melt = 1 - ss(0.9, 3.0, tau);
        }
        tags.A = tags.X = tags.G = ss(2.6, 3.4, tau);
        labelY = this.restBase;
        labelX = { A: -0.25, X: 0.25, G: 0 };
        break;
      }
    }

    // camera (kept framed on narrow screens by widening the view)
    const c = cameraAt(i, tau);
    camera.position.copy(c.pos);
    // a camera held rather than mounted: a slow breath of a millimetre or two
    camera.position.x += breath * (0.0012 * Math.sin(now * 0.37) + 0.0006 * Math.sin(now * 0.91 + 1.3));
    camera.position.y += breath * (0.0009 * Math.sin(now * 0.29 + 0.7) + 0.0005 * Math.sin(now * 0.83 + 2.1));
    camera.position.x += shake;
    camera.position.y += shake * 0.6;
    camera.lookAt(c.tgt);
    const fit = Math.min(1.8, Math.max(1, 16 / 9 / Math.max(0.3, camera.aspect)));
    const fov = (2 * Math.atan(Math.tan((c.fov * Math.PI) / 360) * fit) * 180) / Math.PI;
    if (Math.abs(camera.fov - fov) > 1e-4) { camera.fov = fov; camera.updateProjectionMatrix(); }
    const scale = (viewH / (2 * Math.tan((camera.fov * Math.PI) / 360))) * dpr;
    for (const gr of [this.dust.A, this.dust.X, this.dust.G, this.pulses, this.pred, this.motes]) gr.mat.uniforms.uScale.value = scale;
    for (const l of this.fat) l.mat.resolution.set(viewH * camera.aspect, viewH);
    this.airborne(bg, now);

    for (const r of [this.A, this.Xh, this.G]) r.commit();
    scene3.backgroundIntensity = bg;
    scene3.backgroundBlurriness = blur;
    scene3.environmentIntensity = envI * 1.12;   // makes up for the light the baked occlusion now takes away
    const f = dom.fade as HTMLElement | null;
    if (f) f.style.opacity = fade.toFixed(3);
    caps.forEach((o, k) => { const el = dom[`cap-${k}`] as HTMLElement | null; if (el) el.style.opacity = o.toFixed(3); });
    // names sit on one line, just under the lowest of the named hands
    const named = [["name-ability", "A", this.A, tags.A], ["name-xhand", "X", this.Xh, tags.X], ["name-allegro", "G", this.G, tags.G]] as const;
    let base = Infinity;
    for (const [, , rig, o] of named) if (o > 0.005 && rig.want > 0.01 && rig.melt < 0.98) base = Math.min(base, this.lowest(rig));
    for (const [key, id, rig, o] of named) this.tag(key, rig, o, camera, labelY ?? base - 0.03, labelX?.[id]);
  }

  /* ----------------------------------------------------------------- surface <-> points */
  /** Grains leave the surface where (and when) it burns away and fly to their point; reverse: points re-form the surface. */
  private grains(rig: Rig, g: Grains, tau: number, t0: number, T: number, reverse: boolean) {
    const FL = 1.25, lo = rig.fx.uLow.value, span = Math.max(1e-4, rig.fx.uHigh.value - lo);
    let any = false;
    for (let i = 0; i < rig.dust.length; i++) {
      const d = rig.dust[i];
      rig.grain(i, T1);
      const h = clamp((T1.y - lo) / span);
      const v = (0.25 * d.r + 0.75 * (1 - h) + 0.04) / 1.08;     // dissolve level where this bit of surface goes
      let e: number, a: number;
      if (!reverse) {
        const s = t0 + T * v, p = clamp((tau - s) / FL);
        e = easeInOut(p); a = ss(s - 0.05, s + 0.1, tau) * (1 - ss(0.8, 1, p));
      } else {
        const s = t0 + T * (1 - v) - FL, p = clamp((tau - s) / FL);
        e = 1 - easeInOut(p); a = ss(s - 0.05, s + 0.15, tau) * (1 - ss(0.85, 1, p));
      }
      rig.point(d.k, T2);
      const sw = Math.sin(Math.PI * e) * 0.012;
      g.pos[3 * i] = lerp(T1.x, T2.x, e) + sw * Math.sin(d.r * 40 + e * 6);
      g.pos[3 * i + 1] = lerp(T1.y, T2.y, e) + sw * Math.cos(d.r * 30 + e * 5);
      g.pos[3 * i + 2] = lerp(T1.z, T2.z, e) + sw * Math.sin(d.r * 25 - e * 4);
      g.alpha[i] = a * 0.9;
      if (a > 0.01) any = true;
    }
    g.obj.visible = any;
    g.commit();
  }

  /** The 50 points light up as their grains arrive (top first), with a small flash. */
  private growPoints(rig: Rig, base: number, tau: number, t0: number, T: number) {
    const lo = rig.fx.uLow.value, span = Math.max(1e-4, rig.fx.uHigh.value - lo);
    for (let k = 0; k < 50; k++) {
      rig.point(k, T1);
      const h = clamp((T1.y - lo) / span);
      const arr = t0 + (T * (0.125 + 0.75 * (1 - h) + 0.04)) / 1.08 + 1.0;
      const flash = Math.exp(-Math.pow((tau - arr - 0.1) / 0.22, 2));
      this.inst(this.handPts, base + k, T1, 0.0036 * ss(arr - 0.7, arr + 0.15, tau) * (1 + 0.45 * flash));
    }
  }

  /* ------------------------------------------------------------------------ training scene */
  private trainScene(tau: number, now: number) {
    const morph = easeInOut(ss(0.2, 2.2, tau));
    // the recorded pushes play in a loop: hand points push box points
    const play = Math.max(0, tau - 4.0) * 13, perPush = 30, total = perPush * this.train.A.length;
    const pf = play % total, pk = Math.floor(pf / perPush), pu = pf - pk * perPush;
    const frameOf = (H: THREE.Vector3[][][], j: number, out: THREE.Vector3) => {
      const push = H[pk], next = H[(pk + 1) % H.length];
      if (pu <= 25) { const a = Math.floor(pu), b = Math.min(25, a + 1); return out.copy(push[a][j]).lerp(push[b][j], pu - a); }
      return out.copy(push[25][j]).lerp(next[0][j], easeInOut((pu - 25) / 5));
    };
    // as the loss falls, the model's predicted box points (rings) settle onto the real ones (amber)
    const lp = ss(4.0, 11.6, tau), learn = this.learnAt(lp);
    const predOn = ss(4.4, 5.4, tau) * (1 - ss(12.2, 13, tau));
    let np = 0;
    for (const [side, rig, H, B, x] of [[0, this.A, this.train.A, this.train.AB, -0.17], [1, this.Xh, this.train.X, this.train.XB, 0.17]] as const) {
      const N = this.nodes[side];
      rig.apply(rig.pose(V(x, 0, 0), rig.orient(Y, X, Q1), this.mix(OPEN, OPEN, 0)));
      for (let k = 0; k < 50; k++) {
        const w = N[100 + k];
        rig.point(k, w).lerp(frameOf(H, k, T2), morph);
        this.inst(this.handPts, side * 50 + k, w, 0.0036);
      }
      for (let k = 0; k < 100; k++) {
        const w = frameOf(B, k, N[k]);
        this.inst(this.boxPts, side * 100 + k, w, 0.0033 * ss(1.2, 2.4, tau));
        if (predOn > 0.001) {
          const off = 1 - learn, sg = side ? 1 : -1;
          const nx = 0.6 * Math.sin(tau * 1.3 + k * 1.7) + 0.4 * Math.sin(tau * 0.7 + k * 4.1);
          const ny = 0.6 * Math.cos(tau * 1.1 + k * 2.3) + 0.4 * Math.sin(tau * 0.9 + k * 3.3);
          const nz = 0.6 * Math.sin(tau * 1.7 + k * 5.1) + 0.4 * Math.cos(tau * 0.5 + k * 1.9);
          this.pred.pos[3 * np] = w.x + off * (0.03 * sg + 0.02 * nx);
          this.pred.pos[3 * np + 1] = w.y + off * (0.015 + 0.012 * ny);
          this.pred.pos[3 * np + 2] = w.z + off * (-0.02 + 0.02 * nz);
          this.pred.alpha[np] = 0.8 * predOn;
          np++;
        }
      }
    }
    this.handPts.count = 100; this.handPts.visible = true; this.handPts.instanceMatrix.needsUpdate = true;
    this.boxPts.count = 200; this.boxPts.visible = true; this.boxPts.instanceMatrix.needsUpdate = true;
    this.pred.obj.visible = np > 0;
    this.pred.commit(np);

    // the graph: points closer than 4 cm are linked (hand-box links in amber); messages keep running along them
    const eo = ss(2.4, 3.6, tau) * (1 - ss(12.2, 13, tau));
    if (eo > 0.01) {
      const ep = this.edges.pos, cp = this.cross.pos;
      let ne = 0, nc = 0;
      const crossList: [THREE.Vector3, THREE.Vector3][] = [];
      for (const N of this.nodes) {
        for (let a = 0; a < N.length; a++) for (let b = a + 1; b < N.length; b++) {
          if (N[a].distanceToSquared(N[b]) > 0.0016) continue;
          if ((a < 100) !== (b < 100)) {
            if (nc < this.edgeCap) { cp.set([N[a].x, N[a].y, N[a].z, N[b].x, N[b].y, N[b].z], nc * 6); nc++; crossList.push([N[b], N[a]]); }
          } else if (ne < this.edgeCap) { ep.set([N[a].x, N[a].y, N[a].z, N[b].x, N[b].y, N[b].z], ne * 6); ne++; }
        }
      }
      this.edges.commit(ne);
      this.cross.commit(nc);
      this.edges.obj.visible = this.cross.obj.visible = true;
      this.edges.mat.opacity = 0.24 * eo;
      this.cross.mat.opacity = 0.8 * eo;
      const flow = ss(3.0, 4.0, tau) * (1 - ss(12.2, 13, tau));
      const busy = 1 + 2 * ss(4, 11.6, tau);          // more messages as training goes on
      let nq = 0;
      if (flow > 0 && crossList.length) {
        for (let k = 0; k < Math.min(this.pulses.n, Math.round(crossList.length * busy)); k++) {
          const [from, to] = crossList[k % crossList.length];
          const ph = (now * 1.1 + hash(k)) % 1;
          T1.copy(from).lerp(to, ph);
          this.pulses.pos.set([T1.x, T1.y, T1.z], nq * 3);
          this.pulses.alpha[nq] = flow * Math.sin(Math.PI * ph);
          nq++;
        }
        for (let k = 0; k < ne && nq < this.pulses.n; k += Math.max(2, Math.round(6 / busy))) {
          const ph = (now * 0.8 + hash(k + 99)) % 1;
          T1.set(ep[k * 6], ep[k * 6 + 1], ep[k * 6 + 2]).lerp(T2.set(ep[k * 6 + 3], ep[k * 6 + 4], ep[k * 6 + 5]), ph);
          this.pulses.pos.set([T1.x, T1.y, T1.z], nq * 3);
          this.pulses.alpha[nq] = 0.5 * flow * Math.sin(Math.PI * ph);
          nq++;
        }
      }
      this.pulses.obj.visible = nq > 0;
      this.pulses.commit(nq);
    }

    // the validation loss, drawn as it falls
    const lo = ss(3.8, 4.4, tau) * (1 - ss(12.2, 13, tau));
    if (lo > 0.003) {
      const n = this.lossPts.length, fi = lp * (n - 1), i0 = Math.floor(fi), i1 = Math.min(n - 1, i0 + 1);
      this.loss.count(Math.max(1, i0 + 1));
      this.lossHead.position.copy(this.lossPts[i0]).lerp(this.lossPts[i1], fi - i0);
      this.loss.mat.opacity = 0.85 * lo;
      (this.lossBase.material as THREE.LineBasicMaterial).opacity = 0.3 * lo;
      (this.lossHead.material as THREE.MeshBasicMaterial).opacity = lo;
      this.loss.obj.visible = this.lossBase.visible = this.lossHead.visible = true;
    }
  }

  private learnAt(lp: number) {
    const n = this.lossVals.length, fi = lp * (n - 1), i0 = Math.floor(fi), i1 = Math.min(n - 1, i0 + 1);
    const v = Math.log10(lerp(this.lossVals[i0], this.lossVals[i1], fi - i0));
    return clamp(1 - (v - this.lmin) / (this.lmax - this.lmin));
  }

  /* ------------------------------------------------------------- testing: plan, then act */
  private runAt(r: Run, rt: number): RunState {
    const pre = rt < 0;
    rt = clamp(rt, 0, r.span);
    let s = r.schedule[0];
    for (const c of r.schedule) if (rt >= c.t0) s = c;
    const cyc = r.cycles[s.c], local = rt - s.t0;
    if (local < s.fan) return { frame: cyc.start, cycle: s.c, fan: local / s.fan, exec: 0, pre };
    const e = clamp((local - s.fan) / s.exec);
    return { frame: cyc.start + (cyc.end - cyc.start) * easeInOut(e), cycle: s.c, fan: 1, exec: Math.max(e, 1e-4), pre };
  }

  private bench(o: number) {
    this.plate.visible = o > 0.01;
    this.plate.position.z = -0.0125 - 0.06 * (1 - o);
    for (const m of this.plateMats) {
      const t = o < 0.999;
      if (m.transparent !== t) { m.transparent = t; m.needsUpdate = true; }
      m.opacity = o;
    }
  }

  private showStill(box: number[], goal: number[], o: number, done = 0) {
    this.box.visible = true; this.setBox(this.box, box); this.boxMat.opacity = o;
    this.goal.visible = true; this.setBox(this.goal, goal); this.goal.matrix.elements[14] += 0.0004;
    this.goalMat.color.copy(GOAL).lerp(GOAL_DONE, done); this.goalMat.opacity = 0.9 * o;
  }

  private showRun(r: Run, u: RunState, o: number, doneT: number) {
    const fr = r.frames[Math.round(u.frame)], cyc = r.cycles[u.cycle];
    this.showStill(fr.box, r.goal, o, doneT > 0 ? ss(0, 0.5, doneT) : 0);
    // the task is done: the goal lights up and sends out a ring
    if (doneT > 0) {
      const x = clamp(doneT / 1.4);
      if (x < 1) {
        this.goalPulse.visible = true;
        this.setBox(this.goalPulse, r.goal);
        this.goalPulse.matrix.multiply(this.M.makeScale(1 + 0.45 * x, 1 + 0.45 * x, 1));
        this.goalPulse.matrix.elements[14] += 0.0006;
        this.goalPulseMat.opacity = 0.9 * (1 - x) * o;
      }
    }
    if (u.pre) return;
    const ghost = (pose: number[], fill: number, edge: number) => {
      this.setBox(this.ghost, pose); this.setBox(this.ghostEdges.obj, pose);
      this.ghostMat.opacity = fill * o;
      this.ghostEdges.mat.opacity = edge * o;
      this.ghost.visible = this.ghostEdges.obj.visible = fill + edge > 0.003;
    };
    if (u.exec === 0) {
      // imagined futures: from where the box is now, each candidate push carries it somewhere; brighter = nearer the goal
      pose7(r.frames[cyc.start].box, MA).decompose(FP0, FQ0, FS);
      const cmin = Math.min(...cyc.costs);
      let bestK = 0;
      cyc.costs.forEach((c, k) => { if (c < cyc.costs[bestK]) bestK = k; });
      const keep = ss(0.0, 0.08, u.fan) * (1 - ss(0.62, 0.92, u.fan));
      const pos = this.fanLines.pos, col = this.fanLines.col!;
      cyc.cands.forEach((p, k) => {
        const e = easeInOut(clamp((u.fan - 0.04 - 0.005 * k) / 0.34));
        pose7(p, MB).decompose(FP1, FQ1, FS);
        this.M.compose(FP1.lerp(FP0, 1 - e), FQ1.slerp(FQ0, 1 - e), ONE);
        const s = Math.exp(-(cyc.costs[k] - cmin) / 0.035), b = (0.22 + 0.78 * s) * keep * o;
        const tint = k === bestK ? FAN_BEST : FAN;
        for (let j = 0; j < 24; j++) {
          T1.copy(this.corners[j]).applyMatrix4(this.M);
          const at = (k * 24 + j) * 3;
          pos[at] = T1.x; pos[at + 1] = T1.y; pos[at + 2] = T1.z;
          col[at] = tint.r * b; col[at + 1] = tint.g * b; col[at + 2] = tint.b * b;
        }
      });
      this.fanLines.commit(cyc.cands.length * 12);
      this.fanLines.obj.visible = keep > 0.003;
      const best = ss(0.45, 0.8, u.fan);
      ghost(cyc.best, 0.38 * best, best);
    } else {
      // the chosen future stays in view while the real box moves into it
      const left = 1 - ss(0.55, 1, u.exec);
      ghost(cyc.best, 0.38 * left, left);
    }
  }

  /* -------------------------------------------------------------------------------- labels */
  private lowest(rig: Rig) {
    let lo = Infinity;
    for (let k = 0; k < rig.pts.length; k++) lo = Math.min(lo, rig.point(k, T1).y);
    return lo;
  }
  /** A name centred under its hand, at height y (optionally pinned to a fixed x anchor). */
  private tag(key: string, rig: Rig, o: number, camera: THREE.Camera, y: number, anchorX?: number) {
    const el = dom[key] as HTMLElement | null;
    if (!el) return;
    if (o < 0.005 || rig.want < 0.01 || rig.melt > 0.98) { el.style.setProperty("--o", "0"); return; }
    if (anchorX !== undefined) {
      this.v.set(anchorX, y, 0).project(camera);
    } else {
      let cx = 0, cz = 0;
      for (let k = 0; k < rig.pts.length; k++) { rig.point(k, T1); cx += T1.x; cz += T1.z; }
      this.v.set(cx / rig.pts.length, y, cz / rig.pts.length).project(camera);
    }
    el.style.setProperty("--x", `${((this.v.x * 0.5 + 0.5) * 100).toFixed(2)}%`);
    el.style.setProperty("--y", `${((-this.v.y * 0.5 + 0.5) * 100).toFixed(2)}%`);
    el.style.setProperty("--o", o.toFixed(3));
  }

  /** Dust motes drifting in the lab air; they fade with the lab itself (none in the empty 3D space). */
  private airborne(bg: number, now: number) {
    const ma = 0.85 * clamp((bg - 0.12) / 0.45);
    this.motes.obj.visible = ma > 0.01;
    if (!this.motes.obj.visible) return;
    const s = this.moteSeed, p = this.motes.pos;
    for (let k = 0; k < this.motes.n; k++) {
      const a = s[4 * k], b = s[4 * k + 1], c = s[4 * k + 2], d = s[4 * k + 3];
      const rise = (b + now * 0.004 * (0.5 + c)) % 1;               // a slow updraft, wrapping top to bottom
      p[3 * k] = -0.75 + 1.5 * a + 0.03 * Math.sin(now * (0.11 + 0.1 * b) + 6.3 * c);
      p[3 * k + 1] = -0.3 + 0.7 * rise + 0.02 * Math.sin(now * (0.13 + 0.08 * d) + 6.3 * a);
      p[3 * k + 2] = -0.65 + 1.0 * c + 0.03 * Math.cos(now * (0.09 + 0.1 * a) + 6.3 * d);
      this.motes.alpha[k] = ma * (0.25 + 0.75 * d) * (0.6 + 0.4 * Math.sin(now * (0.8 + 1.5 * a) + 6.3 * b)) * Math.sin(Math.PI * rise);
    }
    this.motes.commit();
  }

  /** Make every part visible once, so the renderer can compile all shaders while the page loads (no hitch mid-scroll). */
  prepare() {
    for (const r of [this.A, this.Xh, this.G]) r.root.visible = true;
    for (const o of [this.handPts, this.boxPts, this.edges.obj, this.cross.obj, this.loss.obj, this.lossBase, this.lossHead, this.grid, this.pool, this.flash, this.ring,
      this.plate, this.box, this.ghost, this.ghostEdges.obj, this.fanLines.obj, this.goal, this.goalPulse]) o.visible = true;
    for (const g of [this.dust.A, this.dust.X, this.dust.G, this.pulses, this.pred, this.motes]) g.obj.visible = true;
  }

  dispose() {
    this.disposables.forEach((d) => d.dispose());
    [this.handPts, this.boxPts].forEach((m) => m.dispose());
  }
}
