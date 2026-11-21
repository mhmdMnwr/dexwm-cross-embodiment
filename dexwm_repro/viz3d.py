"""Interactive 3D viewer: real hand meshes + box replayed from SAPIEN link poses (self-contained HTML).

Meshes are simplified once (vertex clustering) and embedded; each frame stores only a 4x4 pose
per link, so files stay small. Open the .html in any browser: drag to orbit, scroll to zoom.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from embodiments.hand_fk import HandFK


def cluster_decimate(verts: np.ndarray, faces: np.ndarray, cell: float) -> tuple:
    """Dependency-free mesh simplification: merge vertices that fall in the same `cell`-sized voxel."""
    keys = np.floor(verts / cell).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    new_v = np.zeros((counts.shape[0], 3))
    np.add.at(new_v, inv, verts)
    new_v /= counts[:, None]
    f = inv[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)  # drop duplicates, keep winding
    return new_v.astype(np.float32), f[np.sort(keep)].astype(np.int32)


def hand_mesh_payload(hand_fk: HandFK, cell: float = 0.0015) -> Dict[str, dict]:
    """Simplified per-link meshes in each link's local frame."""
    out = {}
    for lname, items in hand_fk.link_meshes.items():
        merged = trimesh.util.concatenate([m for m, _ in items]) if len(items) > 1 else items[0][0]
        v, f = cluster_decimate(np.asarray(merged.vertices), np.asarray(merged.faces), cell)
        if len(f) == 0:
            continue
        out[lname] = {"v": np.round(v, 5).reshape(-1).tolist(), "f": f.reshape(-1).tolist()}
    return out


class EpisodeRecorder:
    """Records link poses, box pose and particles after every physics step of a DexPushBox env."""

    def __init__(self, uenv, label: str):
        self.uenv = uenv
        self.label = label
        self.link_names = [n for n in uenv.hand_fk.link_meshes if n in uenv._link_map]
        self.frames: List[dict] = []
        self.capture()

    def capture(self) -> None:
        u = self.uenv
        poses = {
            n: np.round(u._link_map[n].pose.to_transformation_matrix()[0].cpu().numpy(), 5).reshape(-1).tolist()
            for n in self.link_names
        }
        box = np.round(u.box.pose.to_transformation_matrix()[0].cpu().numpy(), 5).reshape(-1).tolist()
        self.frames.append(
            {
                "links": poses,
                "box": box,
                "hp": np.round(u.get_sim_hand_particles_np(), 4).reshape(-1).tolist(),
                "op": np.round(u.get_sim_object_particles_np(), 4).reshape(-1).tolist(),
            }
        )

    def wrap_env_step(self) -> None:
        """Monkey-patch env.step_actuated_qpos so every executed step is recorded."""
        orig = self.uenv.step_actuated_qpos
        self._orig_step = orig

        def stepped(q):
            out = orig(q)
            self.capture()
            return out

        self.uenv.step_actuated_qpos = stepped

    def stop(self) -> None:
        """Un-hook from the env so a later recorder does not also feed this one."""
        if getattr(self, "_orig_step", None) is not None:
            self.uenv.step_actuated_qpos = self._orig_step
            self._orig_step = None

    def episode(self, hand_name: str, notes: Optional[str] = None, show_goal: bool = True) -> dict:
        self.stop()
        u = self.uenv
        return {
            "label": self.label,
            "hand": hand_name,
            "notes": notes or "",
            "meshes": hand_name,
            "box_half": list(u.box_half_size),
            "goal": np.round(u.goal_box.pose.to_transformation_matrix()[0].cpu().numpy(), 5).reshape(-1).tolist()
            if show_goal else None,
            "frames": self.frames,
        }


def fit_rigid_pose(canonical: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Kabsch: 4x4 pose T with T @ canonical ~= pts (exact for the rigid-only world model)."""
    ca, pa = canonical.mean(0), pts.mean(0)
    H = (canonical - ca).T @ (pts - pa)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pa - R @ ca
    return T


def save_episode(ep: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(ep, separators=(",", ":")))


def build_viewer_from_dir(folder: Path, out_path: Optional[Path] = None, title: str = "World-model MPC: 3D replay") -> Path:
    """Combine every *_episode.json in `folder` (written by eval_mpc.py) into one viewer."""
    folder = Path(folder)
    eps = [json.loads(p.read_text()) for p in sorted(folder.glob("*_episode.json"))]
    if not eps:
        raise FileNotFoundError(f"No *_episode.json in {folder}")
    order = {"mpc": 0, "random": 1, "noop": 2}
    eps.sort(key=lambda e: (e["hand"], order.get(e.get("policy", ""), 9)))
    meshes = {h: hand_mesh_payload(HandFK(h)) for h in sorted({e["hand"] for e in eps})}
    return write_viewer_html(eps, meshes, out_path or folder / "viewer_3d.html", title)


def notebook_iframe(html_path: Path, height: int = 640):
    """Show a viewer inside a Jupyter / VS Code notebook output (self-contained iframe)."""
    import html as _html
    import warnings
    from IPython.display import HTML

    warnings.filterwarnings("ignore", message="Consider using IPython.display.IFrame")

    src = _html.escape(Path(html_path).read_text(), quote=True)
    return HTML(f'<iframe srcdoc="{src}" style="width:100%;height:{height}px;border:0;border-radius:10px"></iframe>')


def write_viewer_html(episodes: List[dict], meshes_by_hand: Dict[str, dict], out_path: Path, title: str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"episodes": episodes, "meshes": meshes_by_hand}, separators=(",", ":"))
    html = _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", data)
    out_path.write_text(html)
    return out_path


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f4f5f7;--panel:#ffffffe6;--ink:#1d2330;--muted:#5b6475;--accent:#2f6fde;--line:#d5d9e0}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#14171c;--panel:#1d2128e6;--ink:#e7eaf0;--muted:#9aa3b2;--accent:#6ea0ff;--line:#2e3440}}
:root[data-theme="dark"]{--bg:#14171c;--panel:#1d2128e6;--ink:#e7eaf0;--muted:#9aa3b2;--accent:#6ea0ff;--line:#2e3440}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif;overflow:hidden}
#view{position:fixed;inset:0}
#ui{position:fixed;left:16px;right:16px;bottom:16px;max-width:760px;margin:0 auto;background:var(--panel);
border:1px solid var(--line);border-radius:12px;padding:12px 14px;display:grid;gap:8px;backdrop-filter:blur(6px)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
select{max-width:min(320px,100%)}
select,button{font:inherit;color:var(--ink);background:transparent;border:1px solid var(--line);border-radius:8px;padding:5px 10px;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;min-width:74px}
input[type=range]{flex:1;min-width:140px;accent-color:var(--accent)}
label{color:var(--muted);display:flex;gap:5px;align-items:center;cursor:pointer}
#hdr{position:fixed;top:16px;left:16px;right:16px;max-width:760px;pointer-events:none}
#hdr h1{font-size:16px;margin:0 0 2px}#hdr p{margin:0;color:var(--muted);font-size:13px}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
#step{font-variant-numeric:tabular-nums;color:var(--muted);min-width:90px;text-align:right}
#legend{display:flex;flex-wrap:wrap;align-items:center;gap:2px 0}
</style></head><body>
<div id="view"></div>
<div id="hdr"><h1 id="t"></h1><p id="n"></p>
<p id="legend"></p></div>
<div id="ui">
 <div class="row"><select id="ep"></select>
  <button id="play" class="primary">Pause</button>
  <input id="slider" type="range" min="0" value="0">
  <span id="step"></span></div>
 <div class="row">
  <label><input type="checkbox" id="parts">particles (what the model sees)</label>
  <label><input type="checkbox" id="mesh" checked>meshes</label>
  <label id="realwrap"><input type="checkbox" id="real" checked>real physics (outline)</label>
  <label>speed <select id="speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></label>
  <button id="reset">Reset camera</button></div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const DATA = __DATA__;
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.shadowMap.enabled = true;
document.getElementById('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x14171c : 0xf4f5f7);
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
camera.up.set(0,0,1);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
function resetCam(){ camera.position.set(0.42,-0.48,0.38); controls.target.set(0,0,0.04); controls.update(); }
resetCam();
scene.add(new THREE.HemisphereLight(0xffffff, dark?0x30343c:0xb9bec8, 0.75));
const sun = new THREE.DirectionalLight(0xffffff, 0.8); sun.position.set(0.4,-0.3,1.0);
sun.castShadow = true; sun.shadow.mapSize.set(2048,2048);
Object.assign(sun.shadow.camera,{left:-0.4,right:0.4,top:0.4,bottom:-0.4,near:0.1,far:3});
scene.add(sun);
const table = new THREE.Mesh(new THREE.PlaneGeometry(1.2,1.2), new THREE.MeshStandardMaterial({color: dark?0x262b33:0xe3e6ea, roughness:0.95}));
table.receiveShadow = true; scene.add(table);
const grid = new THREE.GridHelper(1.2, 24, dark?0x3a404b:0xc6cbd3, dark?0x2f3540:0xd3d7dd);
grid.rotation.x = Math.PI/2; grid.position.z = 0.0005; scene.add(grid);

function mat4(a){ const m = new THREE.Matrix4(); m.set(...a); return m; }  // row-major input
const handMat = new THREE.MeshStandardMaterial({color:0x9aa4b2, metalness:0.35, roughness:0.45, flatShading:true});
let root = null, linkObjs = {}, boxObj, goalObj, realObj, hp, op, ep, frame = 0, playing = true, acc = 0;

function buildEpisode(i){
  if (root) scene.remove(root);
  root = new THREE.Group(); scene.add(root); linkObjs = {};
  ep = DATA.episodes[i];
  const meshes = DATA.meshes[ep.meshes];
  for (const name in ep.frames[0].links){
    const m = meshes[name]; if (!m) continue;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(m.v, 3));
    g.setIndex(m.f); g.computeVertexNormals();
    const o = new THREE.Mesh(g, handMat); o.castShadow = true; o.matrixAutoUpdate = false;
    root.add(o); linkObjs[name] = o;
  }
  const [hx,hy,hz] = ep.box_half;
  boxObj = new THREE.Mesh(new THREE.BoxGeometry(2*hx,2*hy,2*hz), new THREE.MeshStandardMaterial({color:0xd9473b, roughness:0.6}));
  boxObj.castShadow = true; boxObj.matrixAutoUpdate = false; root.add(boxObj);
  const hasReal = !!ep.frames[0].real;
  realObj = new THREE.Group(); realObj.matrixAutoUpdate = false;
  const rg = new THREE.BoxGeometry(2*hx,2*hy,2*hz);
  realObj.add(new THREE.LineSegments(new THREE.EdgesGeometry(rg), new THREE.LineBasicMaterial({color: dark?0xe7eaf0:0x1d2330})));
  realObj.add(new THREE.Mesh(rg, new THREE.MeshBasicMaterial({color: dark?0xe7eaf0:0x1d2330, transparent:true, opacity:0.10, depthWrite:false})));
  if (hasReal) root.add(realObj);
  document.getElementById('realwrap').style.display = hasReal ? '' : 'none';
  const K = (c,t) => `<span class="key" style="background:${c}"></span>${t}`;
  document.getElementById('legend').innerHTML =
    K('#9aa4b2','hand') + (hasReal ? K('#d9473b','box as the MODEL predicts it') + K('transparent;border:1.5px solid currentColor','box in real physics') : K('#d9473b','box'))
    + (ep.goal ? K('#3cbf63','goal') : '') + ' &nbsp;· drag to orbit, scroll to zoom, right-drag to pan';
  goalObj = new THREE.Mesh(new THREE.BoxGeometry(2*hx,2*hy,2*hz), new THREE.MeshStandardMaterial({color:0x3cbf63, transparent:true, opacity:0.35, depthWrite:false}));
  goalObj.matrixAutoUpdate = false; if (ep.goal) { goalObj.matrix.copy(mat4(ep.goal)); root.add(goalObj); }
  const mkPts = (n,c,s) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(n*3),3));
    return new THREE.Points(g, new THREE.PointsMaterial({color:c, size:s, sizeAttenuation:true, depthTest:false})); };
  hp = mkPts(ep.frames[0].hp.length/3, 0x2f6fde, 0.008); op = mkPts(ep.frames[0].op.length/3, 0xff8a3d, 0.006);
  hp.renderOrder = op.renderOrder = 2; root.add(hp); root.add(op);
  document.getElementById('t').textContent = ep.label;
  document.getElementById('n').textContent = ep.notes;
  slider.max = ep.frames.length - 1; frame = 0; applyVis(); show(0);
}
function show(k){
  const f = ep.frames[k];
  for (const n in linkObjs) linkObjs[n].matrix.copy(mat4(f.links[n]));
  boxObj.matrix.copy(mat4(f.box));
  if (f.real) realObj.matrix.copy(mat4(f.real));
  hp.geometry.attributes.position.array.set(f.hp); hp.geometry.attributes.position.needsUpdate = true;
  op.geometry.attributes.position.array.set(f.op); op.geometry.attributes.position.needsUpdate = true;
  slider.value = k; document.getElementById('step').textContent = `step ${k} / ${ep.frames.length-1}` + (f.err != null ? ` · model vs real ${f.err.toFixed(1)} cm` : '');
}
function applyVis(){
  const p = document.getElementById('parts').checked, m = document.getElementById('mesh').checked;
  hp.visible = op.visible = p; for (const n in linkObjs) linkObjs[n].visible = m; boxObj.visible = m;
  realObj.visible = document.getElementById('real').checked;
}
const sel = document.getElementById('ep'), slider = document.getElementById('slider'), playBtn = document.getElementById('play');
DATA.episodes.forEach((e,i)=>{ const o=document.createElement('option'); o.value=i; o.textContent=e.label; sel.appendChild(o); });
sel.onchange = () => buildEpisode(+sel.value);
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; };
slider.oninput = () => { frame = +slider.value; show(frame); };
document.getElementById('parts').onchange = applyVis; document.getElementById('real').onchange = applyVis; document.getElementById('mesh').onchange = applyVis;
document.getElementById('reset').onclick = resetCam;
function resize(){ renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
const Q = new URLSearchParams(location.search);
if (Q.has('parts')) document.getElementById('parts').checked = true;
const ep0 = Math.min(+(Q.get('ep') || 0), DATA.episodes.length - 1); sel.value = ep0;
buildEpisode(ep0);
if (Q.has('frame')) { playing = false; playBtn.textContent = 'Play'; frame = Math.min(+Q.get('frame'), ep.frames.length - 1); show(frame); }
let last = performance.now();
renderer.setAnimationLoop(t => {
  const dt = (t-last)/1000; last = t;
  if (playing){ acc += dt * 12 * (+document.getElementById('speed').value);
    while (acc >= 1){ acc -= 1; frame = (frame + 1) % ep.frames.length; show(frame); } }
  controls.update(); renderer.render(scene, camera);
});
</script></body></html>
"""


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build a 3D viewer from eval_mpc.py episode files")
    ap.add_argument("--dir", default="outputs/compare")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print("Wrote", build_viewer_from_dir(Path(a.dir), Path(a.out) if a.out else None))
