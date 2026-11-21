"""Baked ORM (2048 PNG) -> web texture: white outside the texture islands (no dark bleeding at a distance),
1024 px, lossless WebP.   python3 finish_orm.py HAND.glb HAND_orm.png OUT.webp"""
import json, struct, sys
import cv2
import numpy as np

glb, png, out = sys.argv[1:4]
d = open(glb, "rb").read()
n = struct.unpack("<I", d[12:16])[0]
j = json.loads(d[20:20 + n])
bin_ = d[20 + n + 8:]
CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}

def acc(i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    dt = np.dtype(CT[a["componentType"]])
    cnt = a["count"] * NC[a["type"]]
    return np.frombuffer(bin_, dt, cnt, off).reshape(a["count"], NC[a["type"]])

img = cv2.imread(png, cv2.IMREAD_UNCHANGED)          # BGR
S = img.shape[0]
mask = np.zeros((S, S), np.uint8)
for m in j["meshes"]:
    for p in m["primitives"]:
        uv = acc(p["attributes"]["TEXCOORD_0"])
        idx = acc(p["indices"]).reshape(-1, 3)
        tri = (uv[idx] * S).astype(np.int32)          # glTF uv: origin at the top-left, same as the image rows
        cv2.fillPoly(mask, list(tri), 255)
mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
out_img = img.copy()
out_img[mask == 0] = (255, 232, 255)                  # B=1, G=0.91 (roughness factor), R=1 (no occlusion)
small = cv2.resize(out_img, (S // 2, S // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(out, small, [cv2.IMWRITE_WEBP_QUALITY, 101])   # 101 = lossless
print(out.split("/")[-1], f"{small.shape[0]}px, islands cover {100 * (mask > 0).mean():.0f}%,",
      f"{len(open(out, 'rb').read()) // 1024} KB")
