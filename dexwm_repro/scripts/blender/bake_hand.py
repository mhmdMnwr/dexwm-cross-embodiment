"""Bake a surface texture for one robot hand (run headless):
    blender --background --factory-startup --python bake_hand.py -- IN.glb OUT.glb OUT_orm.png [size] [samples]

Every part is moved apart first, so each part only occludes itself (the fingers move, so shadowing between parts
would be wrong). All parts share one texture: R = ambient occlusion, G = roughness factor (fine surface mottling
that follows the surface, not the texture layout), B = 1. The parts go back to their exact places before export,
with the same names, so the web page can use the file as a drop-in replacement.
"""
import math, sys, time
import bpy
import numpy as np

inp, out_glb, out_png = sys.argv[sys.argv.index("--") + 1:][:3]
rest = sys.argv[sys.argv.index("--") + 4:]
SIZE = int(rest[0]) if rest else 2048
SAMPLES = int(rest[1]) if len(rest) > 1 else 96
ANGLE = float(rest[2]) if len(rest) > 2 else 60.0      # higher = fewer, larger islands (for jagged, simplified meshes)
WELD = len(rest) > 3 and rest[3] == "weld"             # meshes saved with vertices split at every edge: weld before unwrapping
t0 = time.time()

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=inp)
objs = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
names = [o.name for o in objs]

# 1. spread the parts out (self-occlusion only)
for i, o in enumerate(objs):
    o.location = (i * 0.4, 0.0, 0.0)

# 2. one shared texture layout for all parts
bpy.ops.object.select_all(action="DESELECT")
for o in objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
if WELD:
    # join coincident vertices so the unwrapper sees connected surfaces; hard edges are kept from the stored normals
    bpy.ops.mesh.remove_doubles(threshold=1e-7, use_sharp_edge_from_normals=True)
bpy.ops.uv.smart_project(angle_limit=math.radians(ANGLE), island_margin=0.002, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.uv.pack_islands(rotate=True, margin=0.003)
bpy.ops.object.mode_set(mode="OBJECT")
print(f"[{inp.split('/')[-1]}] unwrapped {len(objs)} parts in {time.time() - t0:.1f}s")

# 3. Cycles, on the GPU when there is one
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = False
device = "CPU"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            device = kind
            break
    except Exception:
        pass
scene.world = bpy.data.worlds.new("bake")
scene.world.light_settings.distance = 0.014          # AO reach: 1.4 cm, the scale of grooves and joints
scene.render.bake.margin = 10
scene.render.bake.margin_type = "EXTEND"

def target(name):
    img = bpy.data.images.new(name, SIZE, SIZE, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    return img

def bake_with(material, kind, img):
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(material)
    for o in objs:
        o.select_set(True)
    bpy.ops.object.bake(type=kind, margin=10, use_clear=True)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(SIZE, SIZE, 4)
    return px[::-1, :, 0]                              # top row first, like an image file

# AO
ao_img = target("ao")
m_ao = bpy.data.materials.new("bake_ao")
m_ao.use_nodes = True
n = m_ao.node_tree.nodes.new("ShaderNodeTexImage")
n.image = ao_img
m_ao.node_tree.nodes.active = n
t1 = time.time()
ao = bake_with(m_ao, "AO", ao_img)
print(f"[{inp.split('/')[-1]}] AO baked on {device} in {time.time() - t1:.1f}s, mean {ao.mean():.3f}")

# roughness mottling: 3D noise in each part's own coordinates, so it is seamless on the surface
r_img = target("rough")
m_r = bpy.data.materials.new("bake_rough")
m_r.use_nodes = True
nt = m_r.node_tree
for node in list(nt.nodes):
    nt.nodes.remove(node)
coord = nt.nodes.new("ShaderNodeTexCoord")
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 260.0          # ~4 mm features
noise.inputs["Detail"].default_value = 6.0
noise.inputs["Roughness"].default_value = 0.6
emit = nt.nodes.new("ShaderNodeEmission")
outn = nt.nodes.new("ShaderNodeOutputMaterial")
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = r_img
nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
nt.links.new(noise.outputs["Fac"], emit.inputs["Color"])
nt.links.new(emit.outputs["Emission"], outn.inputs["Surface"])
nt.nodes.active = tex
t1 = time.time()
scene.cycles.samples = 4
rough = bake_with(m_r, "EMIT", r_img)
print(f"[{inp.split('/')[-1]}] roughness pattern baked in {time.time() - t1:.1f}s")

# 4. pack: R = AO, G = roughness factor 0.82..1.0, B = 1
lo, hi = np.percentile(rough, 2), np.percentile(rough, 98)
g = 0.82 + 0.18 * np.clip((rough - lo) / max(1e-6, hi - lo), 0, 1)
orm = np.stack([np.clip(ao, 0, 1), g, np.ones_like(g)], -1)
out = bpy.data.images.new("orm", SIZE, SIZE, alpha=False)
out.colorspace_settings.name = "Non-Color"
rgba = np.concatenate([orm[::-1], np.ones((SIZE, SIZE, 1), np.float32)], -1)
out.pixels.foreach_set(rgba.ravel())
out.filepath_raw = out_png
out.file_format = "PNG"
out.save()

# 5. parts back where they were; export geometry + texture coordinates only
for o in objs:
    o.location = (0.0, 0.0, 0.0)
    o.data.materials.clear()
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=False, export_texcoords=True,
                          export_normals=True, export_materials="NONE", export_yup=True, export_apply=False)
print(f"[{inp.split('/')[-1]}] wrote {out_glb.split('/')[-1]} + {out_png.split('/')[-1]} ({len(names)} parts) in {time.time() - t0:.1f}s")
