"""Build the three DexWM hands in Blender: assembled from their joint data (open, upright, palms to the camera),
with the baked surface texture, lit by the lab HDRI. Runs inside the user's Blender (sent over the MCP add-on socket)
or headless with RENDER_TO set, which also renders a Cycles still.

Everything goes into its own collection "DexWM hands"; nothing else in the open file is touched.
"""
import json
import math
import os

import bpy
from mathutils import Matrix, Quaternion, Vector

PUB = "/home/mnwr/Desktop/3CS_ISI/robotics/presentation/dexwm-site/public"
BLUR_HDR = "/home/mnwr/Desktop/3CS_ISI/robotics/presentation/dexwm_repro/outputs/blender/lab_2k_blur.hdr"
RENDER_TO = globals().get("RENDER_TO") or os.environ.get("RENDER_TO")
# in an open file the default 2 m cube sits at the origin: build the hands 3 m above it (headless renders use 0)
LIFT = 0.0 if (RENDER_TO or bpy.app.background) else 3.0
UP = Matrix.Translation((0, 0, LIFT))
film = json.load(open(f"{PUB}/film/film.json"))
C = Matrix.Rotation(math.radians(90), 4, "X")          # glTF (y up) -> Blender (z up)
CI = C.inverted()

HANDS = [  # key in film.json, model, texture, x position, materials
    ("ability", "ability", -0.25, {
        "shell": dict(color=(0.024, 0.027, 0.032), rough=0.4, metal=0.08, coat=0.55),
        "dark": dict(color=(0.011, 0.012, 0.014), rough=0.55, metal=0.2, coat=0.0),
        "rubber": dict(color=(0.006, 0.007, 0.008), rough=0.85, metal=0.0, coat=0.0)}),
    ("allegro", "allegro", 0.0, {
        "black": dict(color=(0.025, 0.027, 0.032), rough=0.4, metal=0.55, coat=0.1),
        "white": dict(color=(0.79, 0.77, 0.74), rough=0.8, metal=0.0, coat=0.0)}),
    ("xhand", "xhand", 0.25, {
        "shell": dict(color=(0.83, 0.81, 0.77), rough=0.36, metal=0.0, coat=0.35),
        "dark": dict(color=(0.023, 0.025, 0.03), rough=0.5, metal=0.3, coat=0.0),
        "rubber": dict(color=(0.010, 0.011, 0.012), rough=0.8, metal=0.0, coat=0.0)}),
]


def hand_data(key):
    return film["allegro"] if key == "allegro" else film["hands"][key]


def forward_kinematics(bodies, curl=0.06):
    world = []
    for b in bodies:
        local = Matrix.Translation(Vector(b["pos"])) @ Quaternion(b["quat"]).to_matrix().to_4x4()
        j = b.get("joint")
        if j:
            ang = j["q0"] + j["k"] * (curl if j["finger"] >= 0 else 0.0)
            ang = min(max(ang, j["range"][0]), j["range"][1])
            local = local @ Matrix.Rotation(ang, 4, Vector(j["axis"]).normalized())
        world.append((world[b["parent"]] if b["parent"] >= 0 else Matrix.Identity(4)) @ local)
    return world


def upright(h, centre):
    """Fingers up (+y), thumb side to +x, palm towards the camera (+z): same pose as the web page."""
    F = Matrix(h["frame"])                               # columns: thumb side, back normal, finger direction
    d, b = Vector((0, 1, 0)), Vector((1, 0, 0))
    n = d.cross(b).normalized()
    bb = n.cross(d)
    T = Matrix((bb, n, d)).transposed()
    R = (T @ F.transposed()).to_4x4()
    p = R @ Vector(h["palm"])
    return Matrix.Translation(Vector(centre) - p) @ R


def material(name, spec, orm):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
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
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = spec["rough"]
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], mul.inputs[0])             # baked roughness pattern
    nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


scene = bpy.context.scene
col = bpy.data.collections.get("DexWM hands")
if col is None:
    col = bpy.data.collections.new("DexWM hands")
    scene.collection.children.link(col)
for o in list(col.objects):
    bpy.data.objects.remove(o, do_unlink=True)

layer = bpy.context.view_layer.layer_collection.children[col.name]
bpy.context.view_layer.active_layer_collection = layer
placed = 0
for key, model, x, mats in HANDS:
    h = hand_data(key)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f"{PUB}/film/hd/{model}.glb")
    by_mesh = {o.name: o for o in set(bpy.data.objects) - before if o.type == "MESH"}
    orm = bpy.data.images.load(f"{PUB}/film/hd/{model}_orm.webp", check_existing=True)
    orm.colorspace_settings.name = "Non-Color"
    made = {k: material(f"DexWM {key} {k}", v, orm) for k, v in mats.items()}
    P = upright(h, (x, 0.0, 0.0))
    W = forward_kinematics(h["bodies"])
    used = set()
    for bi, body in enumerate(h["bodies"]):
        for g in body["geoms"]:
            src = by_mesh.get(g["mesh"]) or next((o for n, o in by_mesh.items() if n.replace(".", "") == g["mesh"].replace(".", "")), None)
            if src is None:
                continue
            first = id(src) not in used
            obj = src if first else src.copy()                     # repeated parts (the Allegro's fingers) share one mesh
            if not first:
                col.objects.link(obj)
            used.add(id(src))
            G = Matrix.Translation(Vector(g["pos"])) @ Quaternion(g["quat"]).to_matrix().to_4x4()
            obj.matrix_world = UP @ C @ P @ W[bi] @ G @ CI
            obj.data.materials.clear()
            obj.data.materials.append(made.get(g["mat"], next(iter(made.values()))))
            obj.name = f"{key}:{body['name']}"
            placed += 1
    for o in by_mesh.values():                                    # meshes no body uses (none expected)
        if id(o) not in used:
            bpy.data.objects.remove(o, do_unlink=True)

# lab lighting: the same photograph as the web page, light from the front-left
world = bpy.data.worlds.get("DexWM lab") or bpy.data.worlds.new("DexWM lab")
world.use_nodes = True
wt = world.node_tree
for n in list(wt.nodes):
    wt.nodes.remove(n)
env = wt.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(f"{PUB}/hdri/lab_2k.hdr", check_existing=True)
mapping = wt.nodes.new("ShaderNodeMapping")
mapping.inputs["Rotation"].default_value = (0, 0, math.radians(-99))
coord = wt.nodes.new("ShaderNodeTexCoord")
soft = wt.nodes.new("ShaderNodeTexEnvironment")
soft.image = bpy.data.images.load(BLUR_HDR, check_existing=True)
bg = wt.nodes.new("ShaderNodeBackground")
bg.inputs["Strength"].default_value = 1.0
bg_cam = wt.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Strength"].default_value = 0.7
path = wt.nodes.new("ShaderNodeLightPath")
mix = wt.nodes.new("ShaderNodeMixShader")
wo = wt.nodes.new("ShaderNodeOutputWorld")
wt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
wt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
wt.links.new(coord.outputs["Generated"], soft.inputs["Vector"])        # the backdrop is not rotated (same view as the web page)
wt.links.new(env.outputs["Color"], bg.inputs["Color"])
wt.links.new(soft.outputs["Color"], bg_cam.inputs["Color"])
wt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
wt.links.new(bg.outputs["Background"], mix.inputs[1])
wt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
wt.links.new(mix.outputs["Shader"], wo.inputs["Surface"])
scene.world = world

cam = bpy.data.objects.get("DexWM camera")
if cam is None:
    cam = bpy.data.objects.new("DexWM camera", bpy.data.cameras.new("DexWM camera"))
    col.objects.link(cam)
cam.data.lens = 45
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = 1.05
cam.data.dof.aperture_fstop = 4.0
cam.location = (0.06, -1.05, 0.045 + LIFT)                        # Blender: -y is towards the viewer, z up
cam.rotation_euler = (math.radians(88), 0.0, 0.0)
scene.camera = cam
scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = 0.5
print(f"placed {placed} parts in collection '{col.name}', camera 'DexWM camera', world 'DexWM lab'")

if not RENDER_TO and not bpy.app.background:
    # look through the new camera with the lab lighting (Material Preview); nothing is rendered here
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.region_3d.view_perspective = "CAMERA"
                space.shading.type = "MATERIAL"
                space.shading.use_scene_world = True
                space.shading.use_scene_lights = True
                area.tag_redraw()

if RENDER_TO:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        scene.cycles.device = "GPU"
    except Exception:
        pass
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.render.filepath = RENDER_TO
    bpy.ops.render.render(write_still=True)
    print("rendered", RENDER_TO)
