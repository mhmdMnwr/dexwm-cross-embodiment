import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { dom, setText } from "./dom";
import { clamp, lerp, ss } from "./math";
import { enter, local, story } from "./scroll";
import type { HandData, HandName, History, StoryData } from "./types";

/* ------------------------------------------------------------------------------------------
   Layout constants (simulator frame: metres, z up). Chapter 0 is the cover, 1-7 the sections.
   ------------------------------------------------------------------------------------------ */
const LAST = 7;
const LANES = [0.29, 0.29, 0.29, 0.29, 0.29, 0.19, 0.23, 0.23];
const SIGN: Record<HandName, number> = { allegro: -1, shadow: 1 };
const HERO: Record<HandName, [number, number, number, number]> = {
  allegro: [-0.13, 0, 0.215, 18],
  shadow: [0.13, 0, 0.215, -18],
};
const TABLE = { w: 1.5, d: 0.84, t: 0.025 };
const HANDS: HandName[] = ["allegro", "shadow"];
const Z = new THREE.Vector3(0, 0, 1);
const ONE = new THREE.Vector3(1, 1, 1);

/** Simulator (z up) to three.js (y up). */
const S = (x: number, y: number, z: number) => new THREE.Vector3(x, z, -y);

/* ------------------------------------------------------------------------------------------
   Recorded tracks
   ------------------------------------------------------------------------------------------ */
interface Track {
  F: number;
  stride: number;
  a: Float32Array;
}

/** A recorded run of the hand: palm pose + finger closures per frame, and a constant contact shift. */
interface Run {
  seq: Track;
  shift: THREE.Vector3;
}
const runOf = (seq: number[][], shift: number[]): Run => ({
  seq: decodeTrack(seq, true),
  shift: new THREE.Vector3(shift[0] / 1e4, shift[1] / 1e4, shift[2] / 1e4),
});

/** Make a material translucent or opaque; three bakes opacity handling into the shader, so recompile on change. */
function setOpacity(m: THREE.Material, o: number) {
  const t = o < 0.999;
  if (m.transparent !== t) { m.transparent = t; m.needsUpdate = true; }
  m.opacity = o;
  m.depthWrite = o > 0.5;
}

function decodeTrack(frames: number[][], withCurls: boolean): Track {
  const stride = withCurls ? 12 : 7;
  const F = frames.length;
  const a = new Float32Array(F * stride);
  for (let f = 0; f < F; f++) {
    const p = frames[f];
    const o = f * stride;
    a[o] = p[0] / 1e4;
    a[o + 1] = p[1] / 1e4;
    a[o + 2] = p[2] / 1e4;
    let [x, y, z, w] = [p[3], p[4], p[5], p[6]];
    const n = Math.hypot(x, y, z, w) || 1;
    x /= n; y /= n; z /= n; w /= n;
    if (f > 0) {
      const q = o - stride;
      if (a[q + 3] * x + a[q + 4] * y + a[q + 5] * z + a[q + 6] * w < 0) { x = -x; y = -y; z = -z; w = -w; }
    }
    a[o + 3] = x; a[o + 4] = y; a[o + 5] = z; a[o + 6] = w;
    if (withCurls) for (let c = 0; c < 5; c++) a[o + 7 + c] = p[7 + c] / 100;
  }
  return { F, stride, a };
}

class Pose {
  p = new THREE.Vector3();
  q = new THREE.Quaternion();
  copy(o: Pose) { this.p.copy(o.p); this.q.copy(o.q); return this; }
}

const qa = new THREE.Quaternion();
const qb = new THREE.Quaternion();
function sampleTrack(t: Track, u: number, pose: Pose, curls?: Float32Array) {
  u = clamp(u, 0, t.F - 1);
  const i = Math.floor(u), j = Math.min(t.F - 1, i + 1), k = u - i;
  const A = i * t.stride, B = j * t.stride, a = t.a;
  pose.p.set(lerp(a[A], a[B], k), lerp(a[A + 1], a[B + 1], k), lerp(a[A + 2], a[B + 2], k));
  qa.set(a[A + 3], a[A + 4], a[A + 5], a[A + 6]);
  qb.set(a[B + 3], a[B + 4], a[B + 5], a[B + 6]);
  pose.q.slerpQuaternions(qa, qb, k);
  if (curls && t.stride === 12) for (let c = 0; c < 5; c++) curls[c] = lerp(a[A + 7 + c], a[B + 7 + c], k);
  return pose;
}
const samePose = (a: Pose, b: Pose) => a.p.distanceTo(b.p) < 0.002 && Math.abs(a.q.dot(b.q)) > 0.9995;

/* ------------------------------------------------------------------------------------------
   Hand rig: the MJCF kinematic tree, posed by a palm pose and five finger closures
   ------------------------------------------------------------------------------------------ */
class HandState {
  p = new THREE.Vector3();
  q = new THREE.Quaternion();
  c = new Float32Array(5);
}
function blendState(A: HandState, B: HandState, w: number, lift: number, out: HandState) {
  out.p.lerpVectors(A.p, B.p, w);
  out.p.z += lift * Math.sin(Math.PI * w);
  out.q.slerpQuaternions(A.q, B.q, w);
  for (let c = 0; c < 5; c++) out.c[c] = lerp(A.c[c], B.c[c], w);
  return out;
}

interface RigJoint { frame: THREE.Object3D; axis: THREE.Vector3; lo: number; hi: number; finger: number; q0: number; k: number }

class HandRig {
  root = new THREE.Group();
  frames: THREE.Object3D[] = [];
  joints: RigJoint[] = [];
  points: { body: number; p: THREE.Vector3 }[];
  alignP: THREE.Vector3;
  alignQ: THREE.Quaternion;
  heroP: THREE.Vector3;
  heroQ: THREE.Quaternion;
  train: { run: Run; box: Track; contact: number }[];
  fresh: { run: Run; box: Track; pred: Track; gap: number[] };
  mpc: { run: Run; box: Track; pred: Track; goal: Pose };
  private base = new Pose();
  private tmp = new THREE.Vector3();

  constructor(public name: HandName, d: HandData, geoms: Record<string, THREE.BufferGeometry>, mats: Record<string, THREE.Material>) {
    this.root.scale.setScalar(d.scale);
    d.bodies.forEach((b) => {
      const body = new THREE.Group();
      body.position.fromArray(b.pos);
      body.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);
      const frame = new THREE.Group();
      body.add(frame);
      (b.parent < 0 ? this.root : this.frames[b.parent]).add(body);
      this.frames.push(frame);
      for (const g of b.geoms) {
        const geo = geoms[g.mesh] ?? geoms[THREE.PropertyBinding.sanitizeNodeName(g.mesh)];
        if (!geo) continue;
        const mesh = new THREE.Mesh(geo, mats[g.mat] ?? mats.black);
        mesh.position.fromArray(g.pos);
        mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        frame.add(mesh);
      }
      if (b.joint) {
        this.joints.push({ frame, axis: new THREE.Vector3().fromArray(b.joint.axis), lo: b.joint.range[0], hi: b.joint.range[1],
          finger: b.joint.finger, q0: b.joint.q0, k: b.joint.k });
      }
    });
    this.points = d.points.map((p) => ({ body: p[0], p: new THREE.Vector3(p[1], p[2], p[3]) }));
    this.alignP = new THREE.Vector3().fromArray(d.align.pos);
    this.alignQ = new THREE.Quaternion().fromArray(d.align.quat);
    this.heroP = new THREE.Vector3().fromArray(d.hero.pos);
    this.heroQ = new THREE.Quaternion().fromArray(d.hero.quat);
    this.train = d.train.map((t) => ({ run: runOf(t.seq, t.shift), box: decodeTrack(t.box, false), contact: t.contact }));
    this.fresh = { run: runOf(d.fresh.seq, d.fresh.shift), box: decodeTrack(d.fresh.box, false), pred: decodeTrack(d.fresh.pred, false), gap: d.fresh.gap };
    const goal = new Pose();
    sampleTrack(decodeTrack([d.mpc.goal], false), 0, goal);
    this.mpc = { run: runOf(d.mpc.seq, d.mpc.shift), box: decodeTrack(d.mpc.box, false), pred: decodeTrack(d.mpc.pred, false), goal };
  }

  /** A recorded frame: the original hand's palm pose and finger closure carried over to this hand. */
  tableState(r: Run, u: number, lane: number, out: HandState) {
    sampleTrack(r.seq, u, this.base, out.c);
    out.q.copy(this.base.q).multiply(this.alignQ);
    out.p.copy(this.alignP).applyQuaternion(this.base.q).add(this.base.p).add(r.shift);
    out.p.x += lane;
    return out;
  }

  heroState(curls: ArrayLike<number>, rise: number, spin: number, out: HandState) {
    const h = HERO[this.name];
    qa.setFromAxisAngle(Z, ((h[3] + spin) * Math.PI) / 180);
    out.q.copy(qa).multiply(this.heroQ);
    out.p.copy(this.heroP).applyQuaternion(qa).add(this.tmp.set(h[0], h[1], h[2] + rise));
    for (let c = 0; c < 5; c++) out.c[c] = curls[c];
    return out;
  }

  apply(s: HandState) {
    this.root.position.copy(s.p);
    this.root.quaternion.copy(s.q);
    for (const j of this.joints) {
      const c = j.finger >= 0 ? s.c[j.finger] : 0;
      j.frame.quaternion.setFromAxisAngle(j.axis, clamp(j.q0 + j.k * c, j.lo, j.hi));
    }
  }
}

/* ------------------------------------------------------------------------------------------
   Studio props
   ------------------------------------------------------------------------------------------ */
export function breadboardTextures(maxAniso: number, labels = true) {
  const W = 2048, H = Math.round((W * TABLE.d) / TABLE.w), px = W / TABLE.w;
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d")!;
  const b = document.createElement("canvas"); b.width = W; b.height = H;
  const gb = b.getContext("2d")!;
  g.fillStyle = "#1b1d21"; g.fillRect(0, 0, W, H);
  for (let y = 0; y < H; y += 2) { g.fillStyle = `rgba(255,255,255,${(((y * 7919) % 97) / 97) * 0.012})`; g.fillRect(0, y, W, 1); }
  gb.fillStyle = "#ffffff"; gb.fillRect(0, 0, W, H);
  const pitch = 0.025 * px, r = 0.0033 * px;
  for (let x = 0.025 * px; x < W - 0.02 * px; x += pitch) {
    for (let y = 0.025 * px; y < H - 0.02 * px; y += pitch) {
      const grd = g.createRadialGradient(x - r * 0.25, y - r * 0.25, r * 0.15, x, y, r * 1.3);
      grd.addColorStop(0, "#050506"); grd.addColorStop(0.72, "#0b0c0e"); grd.addColorStop(1, "rgba(120,126,136,0.35)");
      g.fillStyle = grd; g.beginPath(); g.arc(x, y, r * 1.3, 0, Math.PI * 2); g.fill();
      gb.fillStyle = "#000000"; gb.beginPath(); gb.arc(x, y, r, 0, Math.PI * 2); gb.fill();
    }
  }
  g.strokeStyle = "rgba(150,156,166,0.28)"; g.lineWidth = 2;
  g.strokeRect(0.008 * px, 0.008 * px, W - 0.016 * px, H - 0.016 * px);
  g.fillStyle = "rgba(170,176,186,0.55)"; g.font = "500 14px Helvetica, Arial, sans-serif"; g.textAlign = "center";
  for (let mm = 0; mm <= 1500; mm += 10) {
    const x = (mm / 1000) * px, long = mm % 100 === 0, mid = mm % 50 === 0, h = long ? 20 : mid ? 12 : 6;
    g.fillRect(x - 1, H - 0.008 * px - h, 2, h);
    if (labels && long && mm > 0 && mm < 1500) g.fillText(String(mm), x, H - 0.008 * px - 26);
  }
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  const bump = new THREE.CanvasTexture(b);
  [map, bump].forEach((t) => { t.anisotropy = Math.min(8, maxAniso); });
  return { map, bump };
}

/** Photographic cyclorama: a floor that curves up into the back wall. */
function coveGeometry(floorY: number) {
  const R = 1.5, zc = -1.6, half = 9, profile: [number, number][] = [[6, floorY], [zc, floorY]];
  for (let k = 1; k <= 24; k++) {
    const phi = (k / 24) * (Math.PI / 2);
    profile.push([zc - R * Math.sin(phi), floorY + R - R * Math.cos(phi)]);
  }
  profile.push([zc - R, floorY + 7]);
  const pos: number[] = [], idx: number[] = [];
  profile.forEach(([z, y]) => pos.push(-half, y, z, half, y, z));
  for (let k = 0; k < profile.length - 1; k++) {
    const a = 2 * k, b = a + 1, c = a + 2, d = a + 3;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

export function goalGeometry(hx: number, hy: number) {
  const w = 0.0022, pos: number[] = [], idx: number[] = [];
  const bar = (x: number, y: number, sx: number, sy: number) => {
    const o = pos.length / 3;
    pos.push(x - sx / 2, y - sy / 2, 0, x + sx / 2, y - sy / 2, 0, x + sx / 2, y + sy / 2, 0, x - sx / 2, y + sy / 2, 0);
    idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
  };
  bar(0, hy, 2 * hx + w, w); bar(0, -hy, 2 * hx + w, w); bar(hx, 0, w, 2 * hy - w); bar(-hx, 0, w, 2 * hy - w);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  return geo;
}

/* ------------------------------------------------------------------------------------------
   The world
   ------------------------------------------------------------------------------------------ */
interface Graph { nodes: THREE.Vector3[]; hop: number[]; frontier: [number, number][][]; reached: number[] }

export class StoryWorld {
  root = new THREE.Group();
  private sim = new THREE.Group();
  private rigs: Record<HandName, HandRig>;
  private canon: THREE.Vector3[];
  private half: number[];
  private scanPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 10);
  private plate: THREE.Mesh;
  private plateMats: THREE.MeshStandardMaterial[];
  private boxes = {} as Record<HandName, { real: THREE.Mesh; ghost: THREE.Mesh; edges: THREE.LineSegments; goal: THREE.Mesh; mat: THREE.MeshPhysicalMaterial }>;
  private ghostMat: THREE.MeshPhysicalMaterial;
  private ghostEdgeMat: THREE.LineBasicMaterial;
  private goalMat: THREE.MeshBasicMaterial;
  private handPts: THREE.InstancedMesh;
  private boxPts: THREE.InstancedMesh;
  private jointDots: THREE.InstancedMesh;
  private jointHalo: THREE.InstancedMesh;
  private edgeMat: THREE.MeshBasicMaterial;
  private crossMat: THREE.MeshBasicMaterial;
  private pulseMat: THREE.MeshBasicMaterial;
  private graphMeshes = {} as Record<HandName, { inner: THREE.InstancedMesh; cross: THREE.InstancedMesh; pulses: THREE.InstancedMesh }>;
  private graphs = {} as Record<HandName, Graph>;
  private states = {} as Record<HandName, { a: HandState; b: HandState; out: HandState; s1: HandState; s2: HandState }>;
  private boxPose = {} as Record<HandName, Pose>;
  private goalPose = {} as Record<HandName, Pose>;
  private disposables: { dispose(): void }[] = [];
  private keys: { pos: number[]; tgt: number[]; fov: number }[] = [];
  private born = -1;
  private intro = { rise: 0, spin: 0 };
  private M = new THREE.Matrix4();
  private V = new THREE.Vector3();
  private V2 = new THREE.Vector3();
  private SC = new THREE.Vector3();
  private IQ = new THREE.Quaternion();
  private curls = new Float32Array(5);
  private hist: History;
  private handMats: THREE.Material[] = [];
  private centroid = { allegro: new THREE.Vector3(), shadow: new THREE.Vector3() } as Record<HandName, THREE.Vector3>;

  constructor(data: StoryData, geoms: Record<HandName, Record<string, THREE.BufferGeometry>>, maxAniso: number) {
    this.sim.rotation.x = -Math.PI / 2;
    this.root.add(this.sim);
    this.half = data.half;
    this.hist = data.numbers.history;
    this.canon = [];
    for (let i = 0; i < data.canon.length; i += 3) this.canon.push(new THREE.Vector3(data.canon[i] / 1e5, data.canon[i + 1] / 1e5, data.canon[i + 2] / 1e5));

    // ---- studio: cyclorama and optical breadboard
    const cove = new THREE.Mesh(coveGeometry(-TABLE.t), new THREE.MeshStandardMaterial({ color: "#3a3e46", roughness: 0.93, metalness: 0 }));
    cove.receiveShadow = true;
    this.root.add(cove);
    const bb = breadboardTextures(maxAniso);
    const top = new THREE.MeshStandardMaterial({ map: bb.map, bumpMap: bb.bump, bumpScale: 1.2, roughness: 0.46, metalness: 0.7, envMapIntensity: 0.55 });
    const side = new THREE.MeshStandardMaterial({ color: "#1d1f23", roughness: 0.36, metalness: 0.8, envMapIntensity: 0.7 });
    this.plateMats = [top, side];
    this.plate = new THREE.Mesh(new THREE.BoxGeometry(TABLE.w, TABLE.d, TABLE.t), [side, side, side, side, top, side]);
    this.plate.position.z = -TABLE.t / 2;
    this.plate.castShadow = this.plate.receiveShadow = true;
    this.sim.add(this.plate);
    this.disposables.push(cove.geometry, cove.material as THREE.Material, bb.map, bb.bump, top, side, this.plate.geometry);

    // ---- hands: physically based materials, all clipped by the scan plane
    const clip = { clippingPlanes: [this.scanPlane], clipShadows: true };
    const mats: Record<HandName, Record<string, THREE.Material>> = {
      allegro: {
        black: new THREE.MeshPhysicalMaterial({ color: "#34373e", metalness: 0.55, roughness: 0.4, clearcoat: 0.1, ...clip }),
        white: new THREE.MeshPhysicalMaterial({ color: "#e6e4df", metalness: 0, roughness: 0.82, sheen: 0.35, sheenRoughness: 0.8, ...clip }),
      },
      shadow: {
        black: new THREE.MeshPhysicalMaterial({ color: "#2a2c31", metalness: 0.05, roughness: 0.46, clearcoat: 0.45, clearcoatRoughness: 0.35, ...clip }),
        metallic: new THREE.MeshStandardMaterial({ color: "#c6cad0", metalness: 1, roughness: 0.3, ...clip }),
        gray: new THREE.MeshStandardMaterial({ color: "#9a9ea6", metalness: 0.9, roughness: 0.38, ...clip }),
      },
    };
    HANDS.forEach((h) => Object.values(mats[h]).forEach((m) => { this.disposables.push(m); this.handMats.push(m); }));
    this.rigs = {
      allegro: new HandRig("allegro", data.hands.allegro, geoms.allegro, mats.allegro),
      shadow: new HandRig("shadow", data.hands.shadow, geoms.shadow, mats.shadow),
    };
    HANDS.forEach((h) => {
      this.sim.add(this.rigs[h].root);
      this.states[h] = { a: new HandState(), b: new HandState(), out: new HandState(), s1: new HandState(), s2: new HandState() };
      this.boxPose[h] = new Pose();
      this.goalPose[h] = new Pose().copy(this.rigs[h].mpc.goal);
      this.goalPose[h].p.x += SIGN[h] * LANES[6];
    });

    // ---- boxes: the real box, the model's prediction, the goal outline
    const [hx, hy, hz] = this.half;
    const boxGeo = new RoundedBoxGeometry(2 * hx, 2 * hy, 2 * hz, 4, 0.004);
    const ghostGeo = new THREE.BoxGeometry(2 * hx, 2 * hy, 2 * hz);
    const edgesGeo = new THREE.EdgesGeometry(ghostGeo);
    const goalGeo = goalGeometry(hx, hy);
    this.ghostMat = new THREE.MeshPhysicalMaterial({ color: "#e0a24c", emissive: "#6b3f08", emissiveIntensity: 0.6, roughness: 0.3, transparent: true, opacity: 0.3, depthWrite: false });
    this.ghostEdgeMat = new THREE.LineBasicMaterial({ color: "#f0b864", transparent: true, opacity: 0.9 });
    this.goalMat = new THREE.MeshBasicMaterial({ color: "#eef1f5", transparent: true, opacity: 0 });
    this.disposables.push(boxGeo, ghostGeo, edgesGeo, goalGeo, this.ghostMat, this.ghostEdgeMat, this.goalMat);
    HANDS.forEach((h) => {
      const mat = new THREE.MeshPhysicalMaterial({ color: "#d7d2c7", roughness: 0.72, metalness: 0, transparent: true, ...clip });
      const real = new THREE.Mesh(boxGeo, mat);
      real.castShadow = real.receiveShadow = true;
      const ghost = new THREE.Mesh(ghostGeo, this.ghostMat);
      ghost.renderOrder = 2;
      const edges = new THREE.LineSegments(edgesGeo, this.ghostEdgeMat);
      edges.renderOrder = 3;
      const goal = new THREE.Mesh(goalGeo, this.goalMat);
      [real, ghost, edges, goal].forEach((o) => { o.matrixAutoUpdate = false; this.sim.add(o); });
      this.boxes[h] = { real, ghost, edges, goal, mat };
      this.disposables.push(mat);
      this.setMatrix(goal, this.goalPose[h], 0.0004);
    });

    // ---- points, joints
    const sphere = new THREE.SphereGeometry(1, 16, 12);
    this.handPts = new THREE.InstancedMesh(sphere, new THREE.MeshStandardMaterial({ color: "#a9c0f2", emissive: "#2f4f9a", emissiveIntensity: 0.55, roughness: 0.35, metalness: 0.1 }), 100);
    this.boxPts = new THREE.InstancedMesh(sphere, new THREE.MeshStandardMaterial({ color: "#ffffff", emissive: "#5a3708", emissiveIntensity: 0.5, roughness: 0.4 }), 200);
    this.jointDots = new THREE.InstancedMesh(sphere, new THREE.MeshBasicMaterial({ color: "#b9cdf7", transparent: true, opacity: 0, depthTest: false }), 40);
    this.jointHalo = new THREE.InstancedMesh(sphere, new THREE.MeshBasicMaterial({ color: "#7f9fe0", transparent: true, opacity: 0, depthTest: false, depthWrite: false }), 40);
    this.jointDots.renderOrder = 11; this.jointHalo.renderOrder = 10;
    [this.handPts, this.boxPts, this.jointDots, this.jointHalo].forEach((m) => {
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      m.frustumCulled = false;
      this.root.add(m);
      this.disposables.push(m.material as THREE.Material);
    });
    this.handPts.castShadow = this.boxPts.castShadow = true;
    for (let i = 0; i < 200; i++) this.boxPts.setColorAt(i, new THREE.Color("#f0b45a"));
    this.disposables.push(sphere);

    // ---- graph materials (meshes are built once the hands are posed)
    this.edgeMat = new THREE.MeshBasicMaterial({ color: "#8ea7de", transparent: true, opacity: 0, depthWrite: false });
    this.crossMat = new THREE.MeshBasicMaterial({ color: "#f0b45a", transparent: true, opacity: 0, depthWrite: false });
    this.pulseMat = new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0 });
    this.disposables.push(this.edgeMat, this.crossMat, this.pulseMat);
    HANDS.forEach((h) => this.buildGraph(h, sphere));

    // ---- camera keys per section (simulator coordinates)
    const g = this.graphs.allegro.nodes[0] ? this.contactCentre("allegro") : new THREE.Vector3(-0.3, 0, 0.03);
    this.keys = [
      { pos: [0.02, -1.02, 0.31], tgt: [0, 0, 0.2], fov: 30 },
      { pos: [0.08, -0.94, 0.36], tgt: [0, 0, 0.21], fov: 30 },
      { pos: [-0.2, -0.86, 0.5], tgt: [0, 0, 0.19], fov: 30 },
      { pos: [g.x + 0.2, g.y - 0.44, 0.27], tgt: [g.x + 0.01, g.y, 0.07], fov: 34 },
      { pos: [-0.02, -1.62, 1.1], tgt: [-0.04, 0.0, 0.03], fov: 32 },
      { pos: [0.16, -1.52, 0.96], tgt: [0.06, 0.03, 0.03], fov: 32 },
      { pos: [-0.1, -1.06, 0.8], tgt: [0.06, 0.03, 0.03], fov: 32 },
      { pos: [0, -1.55, 1.25], tgt: [0.02, 0.03, 0.0], fov: 30 },
    ];
  }

  /* ---------------------------------------------------------------------------------------- */
  private setMatrix(o: THREE.Object3D, pose: Pose, zLift = 0) {
    this.V.copy(pose.p); this.V.z += zLift;
    o.matrix.compose(this.V, pose.q, ONE);
    o.matrixWorldNeedsUpdate = true;
  }

  private setInst(m: THREE.InstancedMesh, i: number, p: THREE.Vector3, s: number) {
    this.SC.set(s, s, s);
    this.M.compose(p, this.IQ, this.SC);
    m.setMatrixAt(i, this.M);
  }

  /** World positions of a hand's 50 points (call after apply + updateMatrixWorld). */
  private handPoint(h: HandName, i: number, out: THREE.Vector3) {
    const r = this.rigs[h], pt = r.points[i];
    return out.copy(pt.p).applyMatrix4(r.frames[pt.body].matrixWorld);
  }

  private boxPoint(pose: Pose, i: number, out: THREE.Vector3) {
    out.copy(this.canon[i]).applyQuaternion(pose.q).add(pose.p);   // simulator frame
    return out.set(out.x, out.z, -out.y);                          // world frame
  }

  private contactState(h: HandName, out: HandState) {
    const r = this.rigs[h], t = r.train[0];
    return r.tableState(t.run, t.contact, SIGN[h] * LANES[3], out);
  }

  private contactBox(h: HandName, out: Pose) {
    const t = this.rigs[h].train[0];
    sampleTrack(t.box, t.contact, out);
    out.p.x += SIGN[h] * LANES[3];
    return out;
  }

  private contactCentre(h: HandName) {
    const p = this.contactBox(h, new Pose()).p;
    return new THREE.Vector3(p.x, p.y, p.z);
  }

  /** The contact graph at the first touch of the hand's first training push. */
  private buildGraph(h: HandName, sphere: THREE.SphereGeometry) {
    const r = this.rigs[h];
    r.apply(this.contactState(h, new HandState()));
    this.root.updateMatrixWorld(true);
    const box = this.contactBox(h, new Pose());
    const nodes: THREE.Vector3[] = [];
    for (let i = 0; i < this.canon.length; i++) nodes.push(this.boxPoint(box, i, new THREE.Vector3()));
    for (let i = 0; i < r.points.length; i++) nodes.push(this.handPoint(h, i, new THREE.Vector3()));
    const nb = this.canon.length, edges: [number, number][] = [], adj: number[][] = nodes.map(() => []);
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      if (nodes[i].distanceToSquared(nodes[j]) < 0.04 * 0.04) { edges.push([i, j]); adj[i].push(j); adj[j].push(i); }
    }
    const hop = nodes.map((_, i) => (i >= nb ? 0 : Infinity));
    const q: number[] = [];
    for (let i = nb; i < nodes.length; i++) q.push(i);
    for (let k = 0; k < q.length; k++) for (const j of adj[q[k]]) if (hop[j] === Infinity) { hop[j] = hop[q[k]] + 1; q.push(j); }
    const frontier = [1, 2, 3].map((k) => {
      const out: [number, number][] = [];
      edges.forEach(([i, j]) => {
        if (hop[i] === k - 1 && hop[j] === k) out.push([i, j]);
        else if (hop[j] === k - 1 && hop[i] === k) out.push([j, i]);
      });
      return out;
    });
    const reached = [0, 1, 2, 3].map((k) => hop.slice(0, nb).filter((v) => v <= k).length);
    this.graphs[h] = { nodes, hop, frontier, reached };

    const cyl = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true);
    this.disposables.push(cyl);
    const make = (list: [number, number][], mat: THREE.Material, radius: number) => {
      const m = new THREE.InstancedMesh(cyl, mat, Math.max(1, list.length));
      const d = new THREE.Vector3(), mid = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), q = new THREE.Quaternion();
      list.forEach(([i, j], k) => {
        d.subVectors(nodes[j], nodes[i]);
        const len = d.length();
        mid.addVectors(nodes[i], nodes[j]).multiplyScalar(0.5);
        q.setFromUnitVectors(up, d.normalize());
        this.M.compose(mid, q, this.SC.set(radius, len, radius));
        m.setMatrixAt(k, this.M);
      });
      m.count = list.length; m.frustumCulled = false; m.visible = false;
      this.root.add(m);
      return m;
    };
    const inner = edges.filter(([i, j]) => (i < nb) === (j < nb));
    const cross = edges.filter(([i, j]) => (i < nb) !== (j < nb));
    const pulses = new THREE.InstancedMesh(sphere, this.pulseMat, Math.max(1, ...frontier.map((f) => f.length)));
    pulses.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    pulses.frustumCulled = false; pulses.visible = false;
    this.root.add(pulses);
    this.graphMeshes[h] = { inner: make(inner, this.edgeMat, 0.00035), cross: make(cross, this.crossMat, 0.0006), pulses };
  }

  /* ---------------------------- the story, as world state ------------------------------- */
  private pair(P: number): [number, number, number] {
    for (let i = 1; i <= LAST; i++) {
      const w = enter(P, i);
      if (w > 0 && w < 1) return [i - 1, i, w];
    }
    const i = clamp(Math.floor(P + 0.5), 0, LAST);
    return [i, i, 0];
  }

  private montage(r: HandRig, t: number) {
    const n = r.train.length, span = 1 / n;
    const k = Math.min(n - 1, Math.floor(t / span)), u = clamp((t - k * span) / span);
    const push = r.train[k], from = k === 0 ? push.contact : 0, end = k === n - 1 ? 1 : 0.84;
    return { push, u: ss(0, end, u) * (push.run.seq.F - 1 - from) + from, swap: k < n - 1 ? ss(0.84, 1, u) : 0, next: r.train[Math.min(n - 1, k + 1)] };
  }

  private idleCurls(time: number, out: Float32Array) {
    for (let f = 0; f < 5; f++) out[f] = story.reduce ? 0.12 : 0.1 + 0.22 * (0.5 - 0.5 * Math.cos(2 * Math.PI * (time * 0.14 - 0.13 * f)));
    return out;
  }

  private countCurls(t: number, out: Float32Array) {
    for (let f = 0; f < 5; f++) {
      const close = clamp((t - 0.07 * f) / 0.15), open = clamp((t - 0.5 - 0.07 * f) / 0.15);
      out[f] = 0.05 + 0.8 * (0.5 - 0.5 * Math.cos(Math.PI * (close - open)));
    }
    return out;
  }

  private handState(h: HandName, i: number, P: number, time: number, out: HandState): HandState {
    const r = this.rigs[h], st = this.states[h], lane = (k: number) => SIGN[h] * LANES[k];
    switch (i) {
      case 0: return r.heroState(this.idleCurls(time, this.curls), this.intro.rise, this.intro.spin, out);
      case 1: return r.heroState(this.countCurls(local(P, 1), this.curls), this.intro.rise, this.intro.spin, out);
      case 2: {
        const w = ss(0.62, 1, local(P, 2));
        const A = r.heroState(this.countCurls(0, this.curls), this.intro.rise, this.intro.spin, w > 0 ? st.s1 : out);
        if (w <= 0) return A;
        return blendState(A, r.tableState(r.train[0].run, r.train[0].contact, lane(3), st.s2), w, 0.05, out);
      }
      case 3: return r.tableState(r.train[0].run, r.train[0].contact, lane(3), out);
      case 4: {
        const m = this.montage(r, local(P, 4));
        if (m.swap <= 0) return r.tableState(m.push.run, m.u, lane(4), out);
        return blendState(r.tableState(m.push.run, m.push.run.seq.F - 1, lane(4), st.s1), r.tableState(m.next.run, 0, lane(4), st.s2), m.swap, 0.08, out);
      }
      case 5: return r.tableState(r.fresh.run, local(P, 5) * (r.fresh.run.seq.F - 1), lane(5), out);
      case 6: return r.tableState(r.mpc.run, local(P, 6) * (r.mpc.run.seq.F - 1), lane(6), out);
      default: return r.tableState(r.mpc.run, r.mpc.run.seq.F - 1, lane(7), out);
    }
  }

  private boxState(h: HandName, i: number, P: number, out: Pose): number {
    const r = this.rigs[h], lane = SIGN[h] * LANES[clamp(i, 0, LAST)];
    const put = (t: Track, u: number) => { sampleTrack(t, u, out); out.p.x += lane; };
    switch (i) {
      case 0: case 1: case 2: case 3: put(r.train[0].box, r.train[0].contact); return 1;
      case 4: {
        const m = this.montage(r, local(P, 4));
        if (m.swap <= 0) { put(m.push.box, m.u); return 1; }
        if (m.swap < 0.5) { put(m.push.box, m.push.box.F - 1); return 1 - 2 * m.swap; }
        put(m.next.box, 0); return 2 * m.swap - 1;
      }
      case 5: put(r.fresh.box, local(P, 5) * (r.fresh.box.F - 1)); return 1;
      case 6: put(r.mpc.box, local(P, 6) * (r.mpc.box.F - 1)); return 1;
      default: put(r.mpc.box, r.mpc.box.F - 1); return 1;
    }
  }

  private predState(h: HandName, i: number, P: number, out: Pose): boolean {
    const r = this.rigs[h], lane = SIGN[h] * LANES[clamp(i, 0, LAST)];
    if (i === 5) sampleTrack(r.fresh.pred, local(P, 5) * (r.fresh.pred.F - 1), out);
    else if (i === 6) sampleTrack(r.mpc.pred, local(P, 6) * (r.mpc.pred.F - 1), out);
    else if (i >= 7) sampleTrack(r.mpc.pred, r.mpc.pred.F - 1, out);
    else return false;
    out.p.x += lane;
    return true;
  }

  /**
   * The scan keeps the solid part above h while points appear below it. Afterwards the hands stay as a faint
   * ghost behind their points, and the training section brings them back to solid.
   */
  private phase(P: number) {
    if (P < 1.59) return { h: -10, scan: false, solid: 1, pts: 0 };
    if (P < 2.5) {
      const l = local(P, 2), k = ss(0.04, 0.54, l);
      if (k < 1) return { h: lerp(-0.004, 0.37, k), scan: true, solid: 1, pts: 1 };
      return { h: -10, scan: false, solid: 0.1 * ss(0.56, 0.68, l), pts: 1 };
    }
    if (P < 3.59) return { h: -10, scan: false, solid: 0.1, pts: 1 };
    if (P < 4.5) { const f = ss(0, 0.16, local(P, 4)); return { h: -10, scan: false, solid: lerp(0.1, 1, f), pts: 1 - f }; }
    return { h: -10, scan: false, solid: 1, pts: 0 };
  }

  /* ----------------------------------- camera ------------------------------------------- */
  private cam(P: number, camera: THREE.PerspectiveCamera, W: number, H: number) {
    const phone = W < 820 || W / H < 1;
    const i = clamp(Math.floor(P), 0, LAST), j = Math.min(LAST, i + 1), t = ss(0.32, 0.68, P - i);
    const key = (n: number, pos: THREE.Vector3, tgt: THREE.Vector3) => {
      const k = this.keys[n];
      tgt.copy(S(k.tgt[0], k.tgt[1], k.tgt[2]));
      pos.copy(S(k.pos[0], k.pos[1], k.pos[2]));
      let fov = k.fov, ox = 0.19, oy = 0;
      if (phone) {
        pos.sub(tgt).multiplyScalar(W / H < 0.75 ? (n >= 4 ? 2.05 : 1.75) : 1.3).add(tgt);
        fov += 6; ox = 0; oy = 0.17;
      }
      return { fov, ox, oy };
    };
    const pa = new THREE.Vector3(), ta = new THREE.Vector3(), pb = new THREE.Vector3(), tb = new THREE.Vector3();
    const a = key(i, pa, ta), b = key(j, pb, tb);
    camera.position.lerpVectors(pa, pb, t);
    camera.lookAt(ta.lerp(tb, t));
    camera.fov = lerp(a.fov, b.fov, t);
    camera.aspect = W / H;
    camera.setViewOffset(W, H, -lerp(a.ox, b.ox, t) * W, lerp(a.oy, b.oy, t) * H, W, H);
    camera.updateProjectionMatrix();
  }

  /* ------------------------------------ frame ------------------------------------------- */
  update(camera: THREE.PerspectiveCamera, W: number, H: number, now: number, time: number) {
    const P = story.smooth;
    if (this.born < 0) this.born = now;
    const k = story.reduce ? 1 : ss(0, 1, (now - this.born) / 1800);
    this.intro.rise = -0.05 * (1 - k);
    this.intro.spin = -22 * (1 - k);

    const [ci, cj, w] = this.pair(P);
    const ph = this.phase(P);
    this.scanPlane.constant = -ph.h;
    const vis = (y: number) => (ph.scan ? ss(0, 0.014, ph.h - y) : ph.pts);
    for (const m of this.handMats) setOpacity(m, ph.solid);

    // the bench rises into the studio when the hands turn into points
    const bench = ss(1.42, 1.9, P);
    this.plate.visible = bench > 0.005;
    this.plate.position.z = -TABLE.t / 2 - 0.08 * (1 - bench);
    this.plateMats.forEach((m) => setOpacity(m, bench));

    const gl = local(P, 3), level = gl < 0.24 ? 0 : Math.min(3, 1 + Math.floor((gl - 0.24) / 0.22));
    const inGraph = ci === 3 || cj === 3;
    const jo = enter(P, 1) * (1 - enter(P, 2));
    const go = enter(P, 3) * (1 - enter(P, 4));
    let predOpacity = 0;
    let jointIndex = 0;
    const pa = new Pose(), pb = new Pose(), V = this.V;

    HANDS.forEach((h, hi) => {
      const r = this.rigs[h], st = this.states[h];
      // hand
      this.handState(h, ci, P, time, st.a);
      if (cj !== ci) { this.handState(h, cj, P, time, st.b); blendState(st.a, st.b, w, 0.06, st.out); }
      else { st.out.p.copy(st.a.p); st.out.q.copy(st.a.q); st.out.c.set(st.a.c); }
      r.apply(st.out);

      // real box: cross-fades when the next section starts from a different box
      let o = this.boxState(h, ci, P, pa);
      if (cj !== ci) {
        const o2 = this.boxState(h, cj, P, pb);
        if (samePose(pa, pb)) { o = lerp(o, o2, w); pa.copy(pb); }
        else if (w >= 0.5) { o = o2 * (2 * w - 1); pa.copy(pb); }
        else o = o * (1 - 2 * w);
      }
      o *= bench;
      this.boxPose[h].copy(pa);
      const bx = this.boxes[h];
      this.setMatrix(bx.real, pa);
      bx.mat.opacity = o * ph.solid;
      bx.mat.depthWrite = o * ph.solid > 0.5;
      bx.real.visible = o * ph.solid > 0.01;

      // the model's prediction
      let has = this.predState(h, ci, P, pa), po = has ? 1 : 0;
      if (cj !== ci) {
        const has2 = this.predState(h, cj, P, pb);
        if (has && has2) { if (!samePose(pa, pb)) { po = Math.abs(1 - 2 * w); if (w >= 0.5) pa.copy(pb); } }
        else if (has2) { pa.copy(pb); has = true; po = ss(0.5, 1, w); }
        else if (has) po = 1 - ss(0, 0.5, w);
      }
      if (has) { this.setMatrix(bx.ghost, pa); this.setMatrix(bx.edges, pa); }
      bx.ghost.visible = bx.edges.visible = has && po > 0.02;
      predOpacity = has ? po : 0;
      bx.goal.visible = enter(P, 6) > 0.01;

      // points, revealed by the scan
      this.root.updateMatrixWorld(true);
      const cen = this.centroid[h].set(0, 0, 0);
      for (let i = 0; i < r.points.length; i++) {
        this.handPoint(h, i, V);
        cen.add(V);
        this.setInst(this.handPts, hi * 50 + i, V, 0.0034 * vis(V.y));
      }
      cen.multiplyScalar(1 / r.points.length);
      const g = this.graphs[h];
      for (let i = 0; i < 100; i++) {
        this.boxPoint(this.boxPose[h], i, V);
        this.setInst(this.boxPts, hi * 100 + i, V, 0.0027 * vis(V.y) * o);
        this.boxPts.setColorAt(hi * 100 + i, inGraph && g.hop[i] > level ? DIM : AMBER);
      }

      // joints the controller can move
      r.joints.forEach((j, n) => {
        j.frame.getWorldPosition(V);
        const pulse = story.reduce ? 0.5 : 0.5 + 0.5 * Math.sin(time * 2.6 + n * 0.6);
        this.setInst(this.jointDots, jointIndex, V, jo > 0.01 ? 0.0036 : 0);
        this.setInst(this.jointHalo, jointIndex, V, jo > 0.01 ? 0.0065 + 0.0025 * pulse : 0);
        jointIndex++;
      });

      // contact graph and message passing
      const gm = this.graphMeshes[h];
      gm.inner.visible = gm.cross.visible = go > 0.01;
      gm.pulses.visible = go > 0.01 && level > 0;
      if (gm.pulses.visible) {
        const fr = g.frontier[level - 1], ph = clamp((gl - 0.24 - 0.22 * (level - 1)) / 0.22), s = ss(0, 0.15, ph) * (1 - ss(0.85, 1, ph));
        fr.forEach(([a, b], n) => { V.lerpVectors(g.nodes[a], g.nodes[b], ph); this.setInst(gm.pulses, n, V, 0.0016 * s); });
        gm.pulses.count = fr.length;
        gm.pulses.instanceMatrix.needsUpdate = true;
      }
    });
    this.handPts.instanceMatrix.needsUpdate = true;
    this.boxPts.instanceMatrix.needsUpdate = true;
    if (this.boxPts.instanceColor) this.boxPts.instanceColor.needsUpdate = true;
    this.jointDots.instanceMatrix.needsUpdate = true;
    this.jointHalo.instanceMatrix.needsUpdate = true;
    (this.jointDots.material as THREE.MeshBasicMaterial).opacity = jo;
    (this.jointHalo.material as THREE.MeshBasicMaterial).opacity = 0.22 * jo;
    const grow = ss(0, 0.2, gl);
    this.edgeMat.opacity = 0.3 * go * grow;
    this.crossMat.opacity = 0.95 * go * grow;
    this.pulseMat.opacity = go;
    this.ghostMat.opacity = 0.3 * predOpacity;
    this.ghostEdgeMat.opacity = 0.9 * predOpacity;
    this.goalMat.opacity = 0.9 * enter(P, 6);

    this.cam(P, camera, W, H);
    camera.updateMatrixWorld();
    this.overlays(P, ci, cj, w, level, camera, W, H);
  }

  /* ---------------------------- DOM: labels and readouts -------------------------------- */
  private tag(key: string, world: THREE.Vector3, o: number, camera: THREE.Camera, W: number, H: number) {
    const el = dom[key] as HTMLElement | null;
    if (!el) return;
    const p = this.V2.copy(world).project(camera);
    const x = clamp((p.x * 0.5 + 0.5) * W, 80, W - 80), y = clamp((-p.y * 0.5 + 0.5) * H, 110, H - 120);
    el.style.setProperty("--x", `${x.toFixed(1)}px`);
    el.style.setProperty("--y", `${y.toFixed(1)}px`);
    el.style.setProperty("--o", (p.z < 1 ? o : 0).toFixed(3));
  }

  private overlays(P: number, ci: number, cj: number, w: number, level: number, camera: THREE.Camera, W: number, H: number) {
    const above = (h: HandName, dz: number) => this.centroid[h].clone().add(this.SC.set(0, dz, 0));
    const heroTop = (h: HandName) => { const x = HERO[h]; return S(x[0], x[1], x[2] + 0.17); };
    const hero = 1 - enter(P, 2);
    const t1 = enter(P, 1) * (1 - enter(P, 2));
    const t2 = enter(P, 2) * ss(0.4, 0.52, local(P, 2)) * (1 - ss(0.6, 0.68, local(P, 2)));
    const tName = (1 - enter(P, 1)) * hero;
    HANDS.forEach((h) => {
      this.tag(`name-${h}`, heroTop(h), tName, camera, W, H);
      this.tag(`dof-${h}`, heroTop(h), t1, camera, W, H);
      this.tag(`pts-${h}`, heroTop(h), t2, camera, W, H);
      this.tag(`lane-${h}`, above(h, 0.11), enter(P, 4), camera, W, H);
    });

    if (ci === 3 || cj === 3) {
      setText("g-pass", level === 0 ? "Building edges (radius 4 cm)" : `Message-passing step ${level} of 3`);
      setText("g-allegro", `${this.graphs.allegro.reached[level]} / 100`);
      setText("g-shadow", `${this.graphs.shadow.reached[level]} / 100`);
    }
    if (ci === 4 || cj === 4) this.playhead(local(P, 4));
    if (ci === 4 || ci === 5 || cj === 5) {
      const s = Math.round(local(P, 5) * 25);
      setText("p-step", `Step ${s} of 25`);
      setText("p-allegro", `${this.rigs.allegro.fresh.gap[s].toFixed(1)} cm`);
      setText("p-shadow", `${this.rigs.shadow.fresh.gap[s].toFixed(1)} cm`);
    }
    if (ci >= 6 || cj === 6) {
      HANDS.forEach((h) => {
        const b = this.boxPose[h].p, g = this.goalPose[h].p;
        setText(`m-${h}`, `${(100 * Math.hypot(b.x - g.x, b.y - g.y)).toFixed(1)} cm`);
      });
    }
  }

  /** Loss-chart marker and readout, following the scroll through the training section. */
  private playhead(t: number) {
    const H = this.hist, n = H.epoch.length, ep = Math.round(1 + t * (n - 1)), v = H.val[ep - 1];
    const svg = dom.chart as SVGSVGElement | null;
    if (svg) {
      const d = svg.dataset, l = Number(d.l), r = Number(d.r), top = Number(d.t), bot = Number(d.b);
      const x = l + ((ep - 1) / (n - 1)) * (r - l), y = top + ((-3 - Math.log10(v)) / 3) * (bot - top);
      dom["ph-line"]?.setAttribute("x1", x.toFixed(1));
      dom["ph-line"]?.setAttribute("x2", x.toFixed(1));
      dom["ph-dot"]?.setAttribute("cx", x.toFixed(1));
      dom["ph-dot"]?.setAttribute("cy", y.toFixed(1));
    }
    setText("e-epoch", `${ep} / ${n}`);
    setText("e-val", `${sci(v)} m²`);
  }

  dispose() {
    this.disposables.forEach((d) => d.dispose());
    Object.values(this.graphMeshes).forEach((g) => { g.inner.dispose(); g.cross.dispose(); g.pulses.dispose(); });
    [this.handPts, this.boxPts, this.jointDots, this.jointHalo].forEach((m) => m.dispose());
  }
}

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
export function sci(v: number) {
  const e = Math.floor(Math.log10(v)), m = v / 10 ** e;
  return `${m.toFixed(1)} × 10${e < 0 ? "⁻" : ""}${String(Math.abs(e)).replace(/\d/g, (c) => SUP[Number(c)])}`;
}

const AMBER = new THREE.Color("#f0b45a");
const DIM = new THREE.Color("#5d5648");
