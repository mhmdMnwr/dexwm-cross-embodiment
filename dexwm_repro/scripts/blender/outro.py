"""DexWM outro: a short comedy for the three hands, rendered in Cycles and played at the end of the web page.

The page's last scene gathers the three hands in the lab (Ability Hand, Allegro Hand, XHand, palms to us). This
film starts on exactly that frame (same camera, poses, lab and light), so the page can cross-fade into it.

Run headless; it writes PNG frames (encode them with ffmpeg, see the site README):
  blender -b --factory-startup -P outro.py -- --out DIR [--frames A:B[:STEP]] [--res W H] [--samples N]
                                               [--engine CYCLES|EEVEE|WORKBENCH] [--save FILE.blend] [--probe]
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Matrix, Quaternion, Vector

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = "/home/mnwr/Desktop/3CS_ISI/robotics/presentation/dexwm_repro/scripts/blender"
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUB = os.path.join(ROOT, "dexwm-site", "public")
BLUR_HDR = os.path.join(ROOT, "dexwm_repro", "outputs", "blender", "lab_2k_blur.hdr")

FPS = 30
# the page's camera is 30 degrees tall and widens on narrow screens; the film is rendered a little wider than that
# (--overscan, default 1.125) so the page can crop it to match the 3D view on any screen from 16:10 to 2:1
C = Matrix.Rotation(math.radians(90), 4, "X")          # page / glTF (y up) -> Blender (z up)
CI = C.inverted()

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
ap.add_argument("--frames", default="")
ap.add_argument("--res", nargs=2, type=int, default=[1920, 1080])
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--engine", default="CYCLES")
ap.add_argument("--save", default="")
ap.add_argument("--probe", action="store_true")
ap.add_argument("--overscan", type=float, default=1.125)
ap.add_argument("--look", default="")
ap.add_argument("--check", default="")
ap.add_argument("--sweep", action="store_true")
ARGS = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
OVERSCAN = ARGS.overscan

film = json.load(open(os.path.join(PUB, "film", "film.json")))
V = Vector
X, Y, Z = V((1, 0, 0)), V((0, 1, 0)), V((0, 0, 1))


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ss(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ scene
def material(name, spec, orm):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*spec["color"], 1)
    bsdf.inputs["Metallic"].default_value = spec["metal"]
    bsdf.inputs["Coat Weight"].default_value = spec["coat"]
    bsdf.inputs["Coat Roughness"].default_value = 0.3
    if spec.get("sheen"):
        bsdf.inputs["Sheen Weight"].default_value = spec["sheen"]
        bsdf.inputs["Sheen Roughness"].default_value = 0.6
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = spec["rough"]
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], mul.inputs[0])             # baked roughness pattern (path tracing does the occlusion)
    nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


# the page's materials (lib/film/engine.ts), in linear colour
SPECS = {
    "ability": {
        "shell": dict(color=(0.024, 0.027, 0.032), rough=0.4, metal=0.08, coat=0.55),
        "dark": dict(color=(0.011, 0.012, 0.014), rough=0.55, metal=0.2, coat=0.0),
        "rubber": dict(color=(0.006, 0.007, 0.008), rough=0.85, metal=0.0, coat=0.0, sheen=0.6)},
    "allegro": {
        "black": dict(color=(0.025, 0.027, 0.032), rough=0.4, metal=0.55, coat=0.1),
        "white": dict(color=(0.79, 0.77, 0.74), rough=0.8, metal=0.0, coat=0.0, sheen=0.45)},
    "xhand": {
        "shell": dict(color=(0.83, 0.81, 0.77), rough=0.36, metal=0.0, coat=0.35),
        "dark": dict(color=(0.023, 0.025, 0.03), rough=0.5, metal=0.3, coat=0.0),
        "rubber": dict(color=(0.010, 0.011, 0.012), rough=0.8, metal=0.0, coat=0.0, sheen=0.6)},
}


class Hand:
    """One hand: link frames posed by forward kinematics (finger synergy, as on the page), meshes keyed per frame."""

    def __init__(self, key, data, col):
        self.key, self.h = key, data
        self.palm = V(data["palm"])
        self.basis = Matrix(data["frame"])               # columns: thumb side, back normal, finger direction
        self.parent = [b["parent"] for b in data["bodies"]]
        self.local = [Matrix.Translation(V(b["pos"])) @ Quaternion(b["quat"]).to_matrix().to_4x4() for b in data["bodies"]]
        self.joints = []
        for b in data["bodies"]:
            j = b.get("joint")
            self.joints.append(None if not j else dict(axis=V(j["axis"]).normalized(), lo=j["range"][0], hi=j["range"][1],
                                                       finger=j["finger"], q0=j["q0"], k=j["k"]))
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(PUB, "film", "hd", f"{key}.glb"))
        new = list(set(bpy.data.objects) - before)
        for o in new:
            o.parent = None
        meshes = {o.name: o for o in new if o.type == "MESH"}
        for o in new:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        orm = bpy.data.images.load(os.path.join(PUB, "film", "hd", f"{key}_orm.webp"), check_existing=True)
        orm.colorspace_settings.name = "Non-Color"
        mats = {k: material(f"{key} {k}", v, orm) for k, v in SPECS[key].items()}
        self.parts = []                                   # (object, body index, geom matrix)
        used = set()
        for bi, b in enumerate(data["bodies"]):
            for g in b["geoms"]:
                src = meshes.get(g["mesh"]) or next((o for n, o in meshes.items() if n.replace(".", "") == g["mesh"].replace(".", "")), None)
                if src is None:
                    print("missing mesh", key, g["mesh"])
                    continue
                obj = src if id(src) not in used else src.copy()   # repeated parts (the Allegro's fingers) share one mesh
                if obj is not src:
                    col.objects.link(obj)
                used.add(id(src))
                for c in list(obj.users_collection):
                    if c is not col:
                        c.objects.unlink(obj)
                if obj.name not in col.objects:
                    col.objects.link(obj)
                obj.data.materials.clear()
                obj.data.materials.append(mats.get(g["mat"], next(iter(mats.values()))))
                obj.rotation_mode = "QUATERNION"
                obj.scale = (1, 1, 1)
                obj.name = f"{key}:{b['name']}"
                G = Matrix.Translation(V(g["pos"])) @ Quaternion(g["quat"]).to_matrix().to_4x4()
                self.parts.append((obj, bi, G))
        for o in meshes.values():
            if id(o) not in used:
                bpy.data.objects.remove(o, do_unlink=True)

    def orient(self, d, b):
        """Orientation that points the fingers along d with the thumb side towards b (same as the page)."""
        d = d.normalized()
        n = d.cross(b).normalized()
        bb = n.cross(d)
        T = Matrix((bb, n, d)).transposed()
        return (T @ self.basis.transposed()).to_quaternion()

    def pose(self, c, q, curls, extra=None):
        """Link frames (page coordinates) with the palm centre at c, orientation q, fingers curled by the synergy."""
        R = q.to_matrix().to_4x4()
        P = Matrix.Translation(c - R @ self.palm) @ R
        out = []
        for i, L in enumerate(self.local):
            j = self.joints[i]
            if j:
                a = j["q0"] + j["k"] * (curls[j["finger"]] if j["finger"] >= 0 else 0.0)
                if extra and i in extra:
                    a += extra[i]
                L = L @ Matrix.Rotation(clamp(a, j["lo"], j["hi"]), 4, j["axis"])
            out.append((out[self.parent[i]] if self.parent[i] >= 0 else P) @ L)
        return out

    def body(self, name):
        return next(i for i, b in enumerate(self.h["bodies"]) if b["name"] == name)

    def verts(self, W, bodies=None):
        """World (page) positions of every mesh vertex in pose W, optionally only for some bodies."""
        out = []
        for obj, bi, G in self.parts:
            if bodies is not None and bi not in bodies:
                continue
            M = W[bi] @ G @ CI
            out.extend(M @ v.co for v in obj.data.vertices)
        return out


def build_world(scene):
    """Lab light: the same photograph as the page (rotated the same way) lights and reflects; the camera sees a blurred copy."""
    world = bpy.data.worlds.new("DexWM lab")
    world.use_nodes = True
    wt = world.node_tree
    for n in list(wt.nodes):
        wt.nodes.remove(n)
    coord = wt.nodes.new("ShaderNodeTexCoord")
    mapping = wt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0, 0, math.radians(-99))
    env = wt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(PUB, "hdri", "lab_2k.hdr"), check_existing=True)
    soft = wt.nodes.new("ShaderNodeTexEnvironment")
    soft.image = bpy.data.images.load(BLUR_HDR, check_existing=True)
    bg = wt.nodes.new("ShaderNodeBackground")
    bg.name = "light"
    bg.inputs["Strength"].default_value = 1.12
    bg_cam = wt.nodes.new("ShaderNodeBackground")
    bg_cam.name = "backdrop"
    bg_cam.inputs["Strength"].default_value = 0.6
    path = wt.nodes.new("ShaderNodeLightPath")
    mix = wt.nodes.new("ShaderNodeMixShader")
    wo = wt.nodes.new("ShaderNodeOutputWorld")
    wt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    wt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    wt.links.new(coord.outputs["Generated"], soft.inputs["Vector"])        # the page rotates only the lighting, not the backdrop
    wt.links.new(env.outputs["Color"], bg.inputs["Color"])
    wt.links.new(soft.outputs["Color"], bg_cam.inputs["Color"])
    wt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    wt.links.new(bg.outputs["Background"], mix.inputs[1])
    wt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    wt.links.new(mix.outputs["Shader"], wo.inputs["Surface"])
    scene.world = world


def sun(name, pos, strength, color, angle_deg, col):
    """A directional light like the page's: shining from pos (page coordinates) towards the origin."""
    L = bpy.data.lights.new(name, "SUN")
    L.energy = strength
    L.color = color
    L.angle = math.radians(angle_deg)
    o = bpy.data.objects.new(name, L)
    col.objects.link(o)
    d = (C @ V((0, 0, 0)) - C @ V(pos)).normalized()
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("-Z", "Y")
    o.location = C @ V(pos)
    return o


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("DexWM outro")
    scene.collection.children.link(col)
    hands = {k: Hand(k, film["allegro"] if k == "allegro" else film["hands"][k], col) for k in ("ability", "allegro", "xhand")}
    build_world(scene)
    # the page's three directional lights (FilmCanvas.tsx); the photograph does the rest
    sun("key", (-1.0, 2.2, 1.6), 2.6, srgb("#fff3e6"), 6, col)
    sun("rim cool", (1.6, 1.0, -1.8), 2.4, srgb("#cfdcff"), 10, col)
    sun("rim warm", (-1.8, 0.6, -1.2), 1.2, srgb("#ffe6cc"), 10, col)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    col.objects.link(cam)
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 24.0
    cam.data.lens = 12.0 / (OVERSCAN * math.tan(math.radians(15)))
    cam.data.clip_start = 0.01
    cam.rotation_mode = "QUATERNION"
    scene.camera = cam
    return scene, col, hands, cam




# ----------------------------------------------------------------------------------------- choreography
# Page coordinates: x to the right, y up, z towards the camera, metres. At rest every palm faces the camera.
# Finger closure per finger (index, middle, ring, little, thumb), through the same synergy as the page.
OPEN = [0.06] * 5
FLAT = [-0.06, -0.06, -0.06, -0.06, 0.0]            # straight fingers, for a high five
WIGGLE = [0.32, 0.38, 0.34, 0.3, 0.2]
SAD = [0.32, 0.36, 0.4, 0.44, 0.3]
FIST = [1.0, 1.0, 1.0, 1.0, 0.9]
THUMB = [1.0, 1.0, 1.0, 1.0, -0.1]                  # thumbs up
TENSE = [0.3, 0.3, 0.3, 0.3, 0.25]
POP = [-0.1, -0.1, -0.1, -0.1, -0.1]                # fingers flung open
DIZZY = [0.22, 0.25, 0.22, 0.25, 0.15]


def e_lin(u):
    return u


def e_io(u):
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def e_out(u):
    return 1 - (1 - u) ** 3


def e_in(u):
    return u ** 3


def e_snap(u):
    return 1 - (1 - u) ** 5


def e_back(u, s=1.6):
    u -= 1
    return 1 + (s + 1) * u ** 3 + s * u ** 2


def blend(a, b, u):
    if isinstance(a, Quaternion):
        return a.slerp(b, u)
    if isinstance(a, Vector):
        return a.lerp(b, u)
    return [x + (y - x) * u for x, y in zip(a, b)]


class Track:
    """Values at key times: each segment eases into its end key; a value holds until the next segment starts."""

    def __init__(self, v0):
        self.keys = [(0.0, v0, e_lin)]

    def to(self, t0, t1, v, ease):
        tl, vl, _ = self.keys[-1]
        assert t0 >= tl - 1e-9, f"segment at {t0} starts before the previous one ends ({tl})"
        if t0 > tl:
            self.keys.append((t0, vl, e_lin))
        self.keys.append((t1, v, ease))

    def at(self, t):
        ks = self.keys
        if t <= ks[0][0]:
            return ks[0][1]
        for (t0, v0, _), (t1, v1, e) in zip(ks, ks[1:]):
            if t < t1:
                return blend(v0, v1, e((t - t0) / (t1 - t0)))
        return ks[-1][1]


class Actor:
    """A hand's performance: palm centre, orientation and finger closure over time, plus procedural layers."""

    def __init__(self, hand, home, phase):
        self.hand, self.home, self.phase = hand, V(home), phase
        self.rest = hand.orient(Y, X)
        self.c, self.q, self.k = Track(V(home)), Track(self.rest.copy()), Track(list(OPEN))
        self.add_c, self.add_q = [], []

    def turn(self, yaw=0.0, pitch=0.0, roll=0.0, base=None):
        """Rest orientation turned about the world axes: roll (in the picture), then pitch (tilt back < 0), then yaw (+ turns the palm right)."""
        q = base if base is not None else self.rest
        return Quaternion(Y, math.radians(yaw)) @ Quaternion(X, math.radians(pitch)) @ Quaternion(Z, math.radians(roll)) @ q

    def dirs(self, d, b, yaw=0.0, pitch=0.0, roll=0.0):
        """Fingers along d, thumb side towards b (then turned like turn())."""
        return self.turn(yaw, pitch, roll, self.hand.orient(V(d), V(b)))

    def go(self, t0, t1, c=None, q=None, k=None, e=e_io, qe=e_io, ke=None):
        if c is not None:
            self.c.to(t0, t1, V(c), e)
        if q is not None:
            self.q.to(t0, t1, q, qe)
        if k is not None:
            self.k.to(t0, t1, list(k), ke or e)

    def at(self, t):
        c, q, k = self.c.at(t).copy(), self.q.at(t).copy(), self.k.at(t)
        for f in self.add_c:
            c += f(t)
        for f in self.add_q:
            q = f(t) @ q
        c.y += 0.0018 * math.sin(2 * math.pi * t / 5.3 + self.phase) * ss(1.0, 1.8, t)    # a slow float
        return c, q, k


def bump(t0, vec, width):
    """Pushed by vec at t0: out and back, peaking after `width` seconds."""
    v = V(vec)

    def f(t):
        x = (t - t0) / width
        return v * (x * math.exp(1 - x)) if x > 0 else V((0, 0, 0))
    return f


def spin(t0, turns, dur):
    """Spun like a top at t0: whole turns about the vertical, slowing to a stop, wobbling more as it slows."""
    total = 2 * math.pi * turns

    def f(t):
        u = clamp((t - t0) / dur)
        if u <= 0:
            return Quaternion()
        ang = total * (1 - (1 - u) ** 2.4)
        tilt = math.radians(15) * math.sin(math.pi * u) * u
        prec = 0.6 - 0.3 * ang
        return Quaternion(V((math.cos(prec), 0, math.sin(prec))), tilt) @ Quaternion(Y, ang)
    return f


def wobble(t0, deg, freq, decay):
    """Dizzy: a fading wobble in the picture plane and towards the camera."""
    def f(t):
        x = t - t0
        if x <= 0:
            return Quaternion()
        env = (1 - math.exp(-x / 0.08)) * math.exp(-x / decay)
        a = math.radians(deg) * env * math.sin(2 * math.pi * freq * x)
        b = math.radians(deg * 0.6) * env * math.sin(2 * math.pi * freq * x + 1.7)
        return Quaternion(Z, a) @ Quaternion(X, b)
    return f


def sway(t0, amp, freq, decay):
    def f(t):
        x = t - t0
        if x <= 0:
            return V((0, 0, 0))
        env = (1 - math.exp(-x / 0.1)) * math.exp(-x / decay)
        return V((amp * env * math.sin(2 * math.pi * freq * x), 0, amp * env * math.cos(2 * math.pi * freq * x) - amp * env))
    return f


def tremble(t0, t1, amp, freq):
    def f(t):
        e = ss(t0, t0 + 0.1, t) * (1 - ss(t1 - 0.1, t1, t))
        return V((amp * e * math.sin(2 * math.pi * freq * t), 0.6 * amp * e * math.sin(2 * math.pi * freq * 1.3 * t + 1), 0))
    return f


# palm-side surface, from the palm centre (measured on the meshes with --probe); knuckles of a fist along the fingers
PALM = {"ability": 0.043, "allegro": 0.057, "xhand": 0.034}
FIST_REACH = {"ability": 0.033, "allegro": 0.073, "xhand": 0.088}
GAP = 0.003
DUR = 13.5
# (time, where, flash size, camera shake): the high five, the Allegro's slap, the fist bump
HITS = [(3.00, (0.0, 0.08, 0.20), 1.0, 0.0016), (8.70, (-0.112, 0.06, 0.03), 1.35, 0.0026), (10.05, (0.101, 0.045, 0.03), 0.4, 0.0005)]


def choreograph(hands):
    A = Actor(hands["ability"], (-0.25, 0, 0), 0.0)
    G = Actor(hands["allegro"], (0, 0, 0), 2.1)
    Xh = Actor(hands["xhand"], (0.25, 0, 0), 4.2)
    thumbs = ((-0.55, 0, 0.83), (0, 1, 0))

    # 1 (1.0 s) the Ability Hand and the XHand notice each other; the Allegro looks from one to the other
    A.go(1.00, 1.45, c=(-0.25, 0.012, 0.01), q=A.turn(55))
    Xh.go(1.00, 1.45, c=(0.25, 0.012, 0.01), q=Xh.turn(-55))
    for h in (A, Xh):
        h.go(1.40, 1.58, k=WIGGLE)
        h.go(1.58, 1.80, k=OPEN)
    G.go(1.25, 1.55, q=G.turn(-32))
    G.go(1.68, 1.98, q=G.turn(30))
    # 2 (2.0 s) "up top": they rise, palms flat. The Allegro thinks it is for it
    A.go(2.00, 2.40, c=(-0.27, 0.06, 0.12), q=A.turn(85), k=FLAT)
    Xh.go(2.00, 2.40, c=(0.27, 0.06, 0.12), q=Xh.turn(-85), k=FLAT)
    G.go(2.10, 2.50, c=(-0.01, 0.075, 0.02), q=G.turn(-25, pitch=-10, roll=12), k=FLAT, e=e_back)
    # 3 wind up (outwards and forwards, clear of the Allegro), then the slap right in front of it (3.0 s)
    A.go(2.40, 2.72, c=(-0.30, 0.075, 0.19), q=A.turn(98))
    Xh.go(2.40, 2.72, c=(0.30, 0.075, 0.19), q=Xh.turn(-98))
    A.go(2.72, 3.00, c=(-PALM["ability"] - GAP + 0.0025, 0.065, 0.20), q=A.turn(90), e=e_in)
    Xh.go(2.72, 3.00, c=(PALM["xhand"] + GAP - 0.0025, 0.065, 0.20), q=Xh.turn(-90), e=e_in)
    A.add_c.append(bump(3.00, (-0.007, 0.002, 0), 0.07))
    Xh.add_c.append(bump(3.00, (0.007, 0.002, 0), 0.07))
    # they hold it a moment and go back, pleased with themselves
    A.go(3.30, 3.55, c=(-0.21, 0.04, 0.18), q=A.turn(60), k=OPEN)
    Xh.go(3.30, 3.55, c=(0.23, 0.04, 0.18), q=Xh.turn(-60), k=OPEN)
    A.go(3.55, 3.80, c=(-0.25, 0.01, 0.03), q=A.turn(40))
    Xh.go(3.55, 3.80, c=(0.25, 0.01, 0.03), q=Xh.turn(-40))
    A.go(3.85, 4.25, c=(-0.25, 0, 0), q=A.turn(0))
    Xh.go(3.85, 4.25, c=(0.25, 0, 0), q=Xh.turn(0))
    # 4 the Allegro is left hanging: it holds the pose, a finger twitches, then it sinks
    G.go(3.65, 3.77, k=[0.18, 0.2, 0.18, 0.2, 0.1])
    G.go(3.77, 3.92, k=FLAT)
    G.go(4.55, 5.25, c=(0, -0.012, 0), q=G.turn(0, pitch=14), k=SAD)
    # 5 (5.3 s) it counts its fingers: one, two, three... four
    G.go(5.30, 5.55, c=(0, 0, 0.03), q=G.turn(0), k=[1, 1, 1, 1, 1])
    G.go(5.62, 5.74, k=[0, 1, 1, 1, 1], ke=e_snap)
    G.go(5.86, 5.98, k=[0, 0, 1, 1, 1], ke=e_snap)
    G.go(6.10, 6.22, k=[0, 0, 0, 1, 1], ke=e_snap)
    G.go(6.34, 6.46, k=[0, 0, 0, 1, 0.06], ke=e_snap)
    G.go(6.58, 6.82, q=G.turn(0, roll=14))
    G.go(6.82, 7.02, q=G.turn(0, roll=-8))
    G.go(7.05, 7.25, q=G.turn(-35))            # looks at the Ability Hand (five)
    G.go(7.30, 7.50, q=G.turn(35))             # and at the XHand (five)
    G.go(7.55, 7.90, c=(0, -0.015, 0), q=G.turn(0, pitch=16), k=SAD)
    # 6 (7.4 s) the other two feel bad and offer it a high five
    A.go(7.40, 7.70, c=(-0.235, 0.01, 0.01), q=A.turn(60))
    Xh.go(7.40, 7.70, c=(0.235, 0.01, 0.01), q=Xh.turn(-60))
    A.go(7.95, 8.30, c=(-0.155, 0.045, 0.03), q=A.turn(90), k=FLAT)
    Xh.go(7.95, 8.30, c=(0.175, 0.08, 0.03), q=Xh.turn(-90), k=FLAT)
    G.go(8.00, 8.32, c=(0, 0.03, 0.01), q=G.turn(0), k=FLAT, e=e_back)
    # 7 (8.7 s) it hits the Ability Hand far too hard: the Ability Hand spins like a top
    G.go(8.36, 8.56, c=(0.02, 0.035, 0.03), q=G.turn(-90))
    G.go(8.56, 8.70, c=(-0.155 + PALM["ability"] + PALM["allegro"] + GAP - 0.0015, 0.045, 0.03), e=e_in)
    G.add_c.append(bump(8.70, (0.006, 0, 0), 0.06))
    A.add_q.append(spin(8.70, 5, 2.4))
    A.go(8.70, 9.30, c=(-0.30, 0.03, 0.03), e=e_out)
    A.go(8.70, 9.10, k=POP, e=e_out)
    A.go(8.90, 11.00, q=A.turn(0))
    A.go(10.40, 11.10, k=DIZZY)
    A.add_q.append(wobble(11.10, 11, 1.6, 0.55))
    A.add_c.append(sway(11.10, 0.004, 0.9, 0.8))
    A.go(11.20, 11.80, c=(-0.25, 0.0, 0.02))
    # 8 (9.0 s) the XHand thinks twice and offers a fist bump instead; they blow it up
    Xh.go(8.74, 8.92, c=(0.2, 0.085, 0.025), k=TENSE, e=e_out)
    Xh.go(9.00, 9.35, c=(0.19, 0.04, 0.03), q=Xh.dirs((-1, 0, 0), (0, 1, 0)), k=FIST)
    Xh.add_c.append(tremble(9.35, 9.95, 0.0009, 11))
    G.go(8.78, 9.12, c=(0.0, 0.035, 0.03))
    G.go(8.78, 8.95, q=G.turn(0), qe=e_in)
    G.go(8.95, 9.12, q=G.turn(90), qe=e_out)
    G.go(9.18, 9.40, q=G.turn(90, roll=12))
    G.go(9.42, 9.60, c=(-0.035, 0.035, 0.03), k=FIST)
    G.go(9.52, 9.76, q=G.dirs((1, 0, 0), (0, 1, 0)))
    G.go(9.76, 10.05, c=(0.19 - FIST_REACH["xhand"] - FIST_REACH["allegro"] - GAP + 0.002, 0.04, 0.03))
    G.add_c.append(bump(10.05, (-0.003, 0, 0), 0.05))
    G.go(10.06, 10.30, c=(-0.05, 0.06, 0.05), q=G.turn(-15, roll=28), e=e_out)
    Xh.go(10.06, 10.30, c=(0.27, 0.06, 0.05), q=Xh.turn(15, roll=-28), e=e_out)
    G.go(10.15, 10.36, k=POP, e=e_snap)
    Xh.go(10.15, 10.36, k=POP, e=e_snap)
    # 9 (10.6 s) back in line, thumbs up; the Ability Hand, still dizzy, joins in a beat late
    G.go(10.60, 11.10, c=(0, 0, 0), q=G.turn(0), k=OPEN)
    Xh.go(10.60, 11.10, c=(0.25, 0, 0), q=Xh.turn(0), k=OPEN)
    G.go(11.30, 11.65, c=(0, 0.0, 0.03), q=G.dirs(*thumbs), k=THUMB, e=e_back)
    Xh.go(11.40, 11.75, c=(0.25, 0.0, 0.03), q=Xh.dirs(*thumbs), k=THUMB, e=e_back)
    A.go(12.15, 12.55, c=(-0.25, 0.0, 0.03), q=A.dirs(*thumbs, roll=-8), k=THUMB, e=e_back)
    A.go(12.65, 12.95, q=A.dirs(*thumbs, roll=-30))
    return {"ability": A, "allegro": G, "xhand": Xh}


def camera_at(t):
    pos = V((0.0, 0.05, 1.0))
    for th, _, _, amp in HITS:
        x = t - th
        if x > 0:
            e = amp * math.exp(-x / 0.16)
            pos += V((e * math.sin(2 * math.pi * 15 * x), 0.7 * e * math.sin(2 * math.pi * 19 * x + 1.1), 0))
    return pos, V((0.0, 0.0, 0.0))


# ------------------------------------------------------------------------------------------------ flashes
def glow_material(name, ring):
    """Additive soft glow on a camera-facing square: a spot (flash) or a thin ring. Intensity = object colour alpha."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    N = nt.nodes.new
    L = nt.links.new
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    com = N("ShaderNodeCombineXYZ")
    ln = N("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    L(tc.outputs["Object"], sep.inputs[0])
    L(sep.outputs["X"], com.inputs["X"])
    L(sep.outputs["Y"], com.inputs["Y"])
    L(com.outputs[0], ln.inputs[0])
    r = ln.outputs["Value"]

    def op(kind, a, b=None):
        n = N("ShaderNodeMath")
        n.operation = kind
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    if ring:
        f = op("EXPONENT", op("MULTIPLY", op("POWER", op("DIVIDE", op("SUBTRACT", r, 0.78), 0.07), 2.0), -1.0))
    else:
        f = op("POWER", op("MAXIMUM", op("SUBTRACT", 1.0, r), 0.0), 2.5)
    info = N("ShaderNodeObjectInfo")
    strength = op("MULTIPLY", op("MULTIPLY", f, info.outputs["Alpha"]), 40.0)
    em = N("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.78, 0.86, 1.0, 1)
    L(strength, em.inputs["Strength"])
    tr = N("ShaderNodeBsdfTransparent")
    add = N("ShaderNodeAddShader")
    L(tr.outputs[0], add.inputs[0])
    L(em.outputs[0], add.inputs[1])
    o = N("ShaderNodeOutputMaterial")
    L(add.outputs[0], o.inputs["Surface"])
    return m


def build_flashes(col):
    items = []
    flash_m, ring_m = glow_material("flash", False), glow_material("ring", True)
    for i, (th, where, size, _) in enumerate(HITS):
        objs = []
        for kind, mat in (("flash", flash_m), ("ring", ring_m)):
            me = bpy.data.meshes.new(f"{kind}{i}")
            me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
            o = bpy.data.objects.new(f"{kind}{i}", me)
            col.objects.link(o)
            o.data.materials.append(mat)
            o.visible_shadow = False
            o.rotation_mode = "QUATERNION"
            objs.append(o)
        lamp = bpy.data.lights.new(f"flash light {i}", "POINT")
        lamp.shadow_soft_size = 0.01
        lamp.color = (0.8, 0.87, 1.0)
        lo = bpy.data.objects.new(f"flash light {i}", lamp)
        col.objects.link(lo)
        lo.location = C @ V(where)
        items.append((th, V(where), size, objs[0], objs[1], lamp))
    return items


def flash_state(t, th, size):
    """Spot: a white flash that dies in a tenth of a second; ring: a faint shock ring opening around it."""
    x = t - th
    if x < 0:
        return 0.0, 0.0, 0.0, 0.0
    spot = ss(0.0, 0.025, x) * math.exp(-x / 0.09) * size
    rr = clamp(x / 0.35)
    ring = (1 - rr) ** 3 * size * 0.12
    return spot, 0.015 + 0.025 * size * spot, ring, 0.01 + 0.07 * size * e_out(rr)


# --------------------------------------------------------------------------------------------- baking
def bake_object(obj, path, frames, values, interp="LINEAR"):
    """Write one property's keys straight into the object's action (fast; Blender 4.4+ layered actions)."""
    from bpy_extras import anim_utils
    ad = obj.animation_data or obj.animation_data_create()
    if ad.action is None:
        act = bpy.data.actions.new(obj.name)
        ad.action = act
        if ad.action_slot is None:
            ad.action_slot = act.slots.new(id_type=obj.id_type if hasattr(obj, "id_type") else "OBJECT", name=obj.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)
    n = len(values[0])
    for i in range(n):
        fc = cb.fcurves.new(path, index=i)
        kp = fc.keyframe_points
        kp.add(len(frames))
        kp.foreach_set("co", [x for f, v in zip(frames, values) for x in (f, v[i])])
        for p in kp:
            p.interpolation = interp
        fc.update()


def animate(scene, hands, cam, flashes):
    actors = choreograph(hands)
    N = int(round(DUR * FPS))
    frames = list(range(1, N + 1))
    track = {}
    cam_loc, cam_rot = [], []
    prev = {}
    for f in frames:
        t = (f - 1) / FPS
        for key, a in actors.items():
            c, q, k = a.at(t)
            W = a.hand.pose(c, q, k)
            for obj, bi, G in a.hand.parts:
                M = C @ W[bi] @ G @ CI
                loc, rot, _ = M.decompose()
                p = prev.get(obj.name)
                if p is not None and p.dot(rot) < 0:
                    rot = -rot                                  # keep the quaternion on one side (no flips mid-spin)
                prev[obj.name] = rot
                track.setdefault(obj.name, (obj, [], []))
                track[obj.name][1].append(tuple(loc))
                track[obj.name][2].append(tuple(rot))
        pos, tgt = camera_at(t)
        P, T = C @ pos, C @ tgt
        cam_loc.append(tuple(P))
        cam_rot.append(tuple((T - P).to_track_quat("-Z", "Y")))
    for obj, locs, rots in track.values():
        bake_object(obj, "location", frames, locs)
        bake_object(obj, "rotation_quaternion", frames, rots)
    bake_object(cam, "location", frames, cam_loc)
    bake_object(cam, "rotation_quaternion", frames, cam_rot)
    camP = C @ V((0.0, 0.05, 1.0))
    for th, where, size, fo, ro, lamp in flashes:
        P = C @ where
        face = (camP - P).to_track_quat("Z", "Y")
        for o in (fo, ro):
            o.location = P
            o.rotation_quaternion = face
        sf, sc, rr, rs = [], [], [], []
        energy = []
        for f in frames:
            spot, spot_size, ring, ring_size = flash_state((f - 1) / FPS, th, size)
            sf.append((0.0, 0.0, 0.0, spot))
            sc.append((spot_size,) * 3)
            rr.append((0.0, 0.0, 0.0, ring))
            rs.append((ring_size,) * 3)
            energy.append((spot * 4.0,))
        bake_object(fo, "color", frames, sf)
        bake_object(fo, "scale", frames, sc)
        bake_object(ro, "color", frames, rr)
        bake_object(ro, "scale", frames, rs)
        lad = lamp.animation_data_create()
        for f, e in zip(frames, energy):
            lamp.energy = e[0]
            lamp.keyframe_insert("energy", frame=f)
    scene.frame_start, scene.frame_end = 1, N
    scene.render.fps = FPS
    return N


# ---------------------------------------------------------------------------------------------- render
def setup_render(scene):
    scene.render.resolution_x, scene.render.resolution_y = ARGS.res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    looks = [i.identifier for i in scene.view_settings.bl_rna.properties["look"].enum_items]
    if ARGS.look:
        scene.view_settings.look = next((l for l in looks if ARGS.look.lower() in l.lower()), "None")
    scene.render.engine = {"EEVEE": "BLENDER_EEVEE", "WORKBENCH": "BLENDER_WORKBENCH"}.get(ARGS.engine, ARGS.engine)
    if ARGS.engine == "WORKBENCH":
        scene.render.engine = "BLENDER_WORKBENCH"
        for o in scene.objects:
            if o.name.startswith(("flash", "ring")):
                o.hide_render = True
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = True
    if ARGS.engine == "CYCLES":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        scene.cycles.device = "GPU"
        scene.cycles.samples = ARGS.samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.03
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.cycles.denoising_prefilter = "FAST"
        scene.cycles.denoising_quality = "BALANCED"
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 2
        scene.cycles.transparent_max_bounces = 4
        scene.cycles.sample_clamp_indirect = 4.0
        scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = 0.5
        scene.render.use_persistent_data = True
    scene.render.dither_intensity = 1.0


def frame_list(spec, n):
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        bits = [int(b) for b in part.split(":")]
        if len(bits) == 1:
            out.append(bits[0])
        else:
            out.extend(range(bits[0], bits[1] + 1, bits[2] if len(bits) > 2 else 1))
    return out


if __name__ == "__main__":
    t_start = time.time()
    scene, col, hands, cam = build()
    if ARGS.probe:
        sys.exit(0)
    if ARGS.check:
        actors = choreograph(hands)
        def vx(key, t):
            c, q, k = actors[key].at(t)
            return actors[key].hand.verts(actors[key].hand.pose(c, q, k))
        for spec in ARGS.check.split(","):
            t, a, b = spec.split("/")
            t = float(t)
            va, vb = vx(a, t), vx(b, t)
            print(f"t={t:.3f} {a}->{b}: gap along x = {min(v.x for v in vb) - max(v.x for v in va):+.4f} m; "
                  f"closest points {min((p - q).length for p in va[::7] for q in vb[::7]):.4f} m", flush=True)
        sys.exit(0)
    if ARGS.sweep:
        # every frame: the closest approach between each pair of hands (numpy; parts whose boxes are apart are skipped)
        import numpy as np
        actors = choreograph(hands)
        keys = list(actors)
        local = {}
        for k, a in actors.items():
            lst = []
            for obj, bi, G in a.hand.parts:
                co = np.array([tuple(v.co) for v in obj.data.vertices])[::2]
                lst.append((bi, np.c_[co, np.ones(len(co))] @ np.array(G @ CI).T))
            local[k] = lst
        low = {}
        for f in range(1, int(round(DUR * FPS)) + 1):
            t = (f - 1) / FPS
            world = {}
            for k in keys:
                c, q, kk = actors[k].at(t)
                W = actors[k].hand.pose(c, q, kk)
                world[k] = [(p := (vh @ np.array(W[bi]).T)[:, :3], p.min(0), p.max(0)) for bi, vh in local[k]]
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    best = 1.0
                    for pa, la, ha in world[a]:
                        for pb, lb, hb in world[b]:
                            if np.max(np.maximum(lb - ha, la - hb)) > 0.004:
                                continue
                            d2 = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)
                            best = min(best, float(np.sqrt(d2.min())))
                    if best < 0.004:
                        print(f"close f={f} t={t:.2f} {a}-{b} {best * 1000:.1f} mm", flush=True)
                    if best < low.get((a, b), (1.0, 0))[0]:
                        low[(a, b)] = (best, f)
        for (a, b), (d, f) in low.items():
            print(f"closest {a}-{b}: {d * 1000:.1f} mm at frame {f} (t={(f - 1) / FPS:.2f})")
        sys.exit(0)
    flashes = build_flashes(col)
    N = animate(scene, hands, cam, flashes)
    setup_render(scene)
    print(f"built and animated {N} frames in {time.time() - t_start:.1f}s")
    if ARGS.save:
        bpy.ops.wm.save_as_mainfile(filepath=ARGS.save)
    if ARGS.out:
        os.makedirs(ARGS.out, exist_ok=True)
        for f in frame_list(ARGS.frames, N):
            if os.path.exists(os.path.join(ARGS.out, f"f_{f:04d}.png")):
                continue                                        # resume an interrupted render
            t0 = time.time()
            scene.frame_set(f)
            scene.render.filepath = os.path.join(ARGS.out, f"f_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"frame {f} {time.time() - t0:.1f}s", flush=True)
