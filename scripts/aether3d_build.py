#!/usr/bin/env python3
"""Blend It v4.0 Standalone — Unified Dual-Tier AI-First 3D CAD, XPBD Cloth, Spatial QA & Path Tracing Runner.

Tier 1 (Zero-GPU, zero Node.js/npm, zero Blender required):
  - Standalone Python CAD kernel (`scripts/cad_kernel.py`: manifold3d + trimesh + SVG blueprints)
  - Compiled C++17 XPBD Cloth Simulator (`scripts/cloth_sim.cpp`)
  - Hardened GLB 2.0 parser + A3DM v2 packer + Per-Part Spatial Truth JSON
  - Compiled C++17 Monte Carlo Path Tracer + À-Trous Denoiser + AgX + Cutaway

Tier 2 (Optional `--backend blender`):
  - Modular 7-plugin headless Blender suite (`scripts/blender_modules/`)
"""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # Handled gracefully by doctor / clear error message

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

try:
    import manifold3d as _m3d
except ImportError:
    _m3d = None

try:
    import trimesh as _trimesh
except ImportError:
    _trimesh = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
RT_SRC = os.path.join(SCRIPT_DIR, "aether3d_rt.cpp")
CLOTH_SRC = os.path.join(SCRIPT_DIR, "cloth_sim.cpp")
BLENDER_BRIDGE = os.path.join(SCRIPT_DIR, "blender_bridge.py")
RUNTIME_DIR = os.path.expanduser("~/.aether3d-runtime")
RT_BIN = os.path.join(RUNTIME_DIR, "aether3d_rt")
RT_STAMP = os.path.join(RUNTIME_DIR, "aether3d_rt.sha256")
CLOTH_BIN = os.path.join(RUNTIME_DIR, "cloth_sim")
CLOTH_STAMP = os.path.join(RUNTIME_DIR, "cloth_sim.sha256")

A3DM_MAGIC = b"A3DM"
A3DM_VERSION = 2

GLTF_MAGIC = 0x46546C67
GLTF_CHUNK_JSON = 0x4E4F534A
GLTF_CHUNK_BIN = 0x004E4942


def _require_deps():
    missing = []
    if np is None:
        missing.append("numpy")
    if Image is None:
        missing.append("Pillow")
    if missing:
        raise RuntimeError(
            f"Missing Python dependencies: {', '.join(missing)}. "
            f"Install with `pip install {' '.join(missing)}` or run `python3 scripts/aether3d_build.py doctor`."
        )


def _load_font(size: int = 13):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _load_mono_font(size: int = 12):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return _load_font(size)


def _ensure_cpp_binary(src_path: str, bin_path: str, stamp_path: str, force_rebuild: bool = False) -> str:
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    with open(src_path, "rb") as f:
        src_bytes = f.read()

    # Deterministic, IEEE-safe optimization flags (no -ffast-math!)
    base_flags = ["-O3", "-fno-math-errno", "-fno-trapping-math", "-std=c++17", "-pthread"]
    stamp_key = hashlib.sha256(src_bytes + (" ".join(base_flags)).encode("utf-8")).hexdigest()

    if not force_rebuild and os.path.exists(bin_path) and os.path.exists(stamp_path):
        try:
            with open(stamp_path, "r", encoding="utf-8") as f:
                if f.read().strip() == stamp_key:
                    return bin_path
        except OSError:
            pass

    gxx = shutil.which("g++") or shutil.which("clang++")
    if not gxx:
        raise RuntimeError("No C++17 compiler (`g++` or `clang++`) found on PATH. Run `doctor` for details.")

    tmp_bin = f"{bin_path}.{os.getpid()}.tmp"
    cmd_native = [gxx] + base_flags + ["-march=native", src_path, "-o", tmp_bin]
    cmd_portable = [gxx] + base_flags + [src_path, "-o", tmp_bin]

    res = subprocess.run(cmd_native, capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run(cmd_portable, capture_output=True, text=True)
    if res.returncode != 0:
        if os.path.exists(tmp_bin):
            os.remove(tmp_bin)
        raise RuntimeError(f"Failed to compile {os.path.basename(src_path)}:\n{res.stderr}\n{res.stdout}")

    os.replace(tmp_bin, bin_path)
    with open(stamp_path, "w", encoding="utf-8") as f:
        f.write(stamp_key + "\n")
    return bin_path


def ensure_raytracer(force_rebuild: bool = False) -> str:
    return _ensure_cpp_binary(RT_SRC, RT_BIN, RT_STAMP, force_rebuild=force_rebuild)


def ensure_cloth_sim(force_rebuild: bool = False) -> str:
    return _ensure_cpp_binary(CLOTH_SRC, CLOTH_BIN, CLOTH_STAMP, force_rebuild=force_rebuild)


def find_blender() -> Optional[str]:
    env_b = os.environ.get("BLEND_IT_BLENDER")
    if env_b and os.path.exists(env_b):
        return env_b
    return shutil.which("blender")


# ---------------------------------------------------------------------------
# Hardened GLB 2.0 Parser + Transform Graph + Textures + Spatial Truth Engine
# ---------------------------------------------------------------------------

def _quat_to_mat4(q: List[float]) -> "np.ndarray":
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _trs_to_mat4(t=None, r=None, s=None) -> "np.ndarray":
    T = np.eye(4, dtype=np.float64)
    if t is not None:
        T[0, 3], T[1, 3], T[2, 3] = float(t[0]), float(t[1]), float(t[2])
    R = _quat_to_mat4(r) if r is not None else np.eye(4, dtype=np.float64)
    S = np.eye(4, dtype=np.float64)
    if s is not None:
        S[0, 0], S[1, 1], S[2, 2] = float(s[0]), float(s[1]), float(s[2])
    return T @ R @ S


def _euler_deg_to_mat4(rx: float, ry: float, rz: float) -> "np.ndarray":
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _node_local_matrix(node: Dict[str, Any]) -> "np.ndarray":
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF matrices are column-major
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    return _trs_to_mat4(node.get("translation"), node.get("rotation"), node.get("scale"))


def _read_accessor(gltf: Dict[str, Any], bin_buf: bytes, acc_idx: int, warnings: List[str]) -> "np.ndarray":
    acc = gltf["accessors"][acc_idx]
    if "sparse" in acc:
        warnings.append(f"Accessor {acc_idx} uses sparse encoding (partially unsupported; base values used).")
    comp_map = {
        5120: (np.int8, 1),
        5121: (np.uint8, 1),
        5122: (np.int16, 2),
        5123: (np.uint16, 2),
        5125: (np.uint32, 4),
        5126: (np.float32, 4),
    }
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
    ct = acc["componentType"]
    if ct not in comp_map:
        raise ValueError(f"Unsupported glTF componentType: {ct}")
    dt, csize = comp_map[ct]
    nc = type_cnt[acc["type"]]
    cnt = int(acc["count"])

    if "bufferView" not in acc:
        arr = np.zeros((cnt, nc) if nc > 1 else (cnt,), dtype=np.float32)
        return arr

    bv = gltf["bufferViews"][acc["bufferView"]]
    bv_off = int(bv.get("byteOffset", 0))
    acc_off = int(acc.get("byteOffset", 0))
    start = bv_off + acc_off
    elem_bytes = nc * csize
    stride = int(bv.get("byteStride", 0)) or elem_bytes

    if cnt == 0:
        return np.zeros((0, nc) if nc > 1 else (0,), dtype=dt)

    needed_end = start + (cnt - 1) * stride + elem_bytes
    if start < 0 or needed_end > len(bin_buf):
        raise ValueError(f"Accessor {acc_idx} exceeds BIN chunk bounds ({needed_end} > {len(bin_buf)})")

    if stride == elem_bytes:
        raw = np.frombuffer(bin_buf, dtype=dt, count=cnt * nc, offset=start)
        arr = raw.reshape((cnt, nc)).copy() if nc > 1 else raw.copy()
    else:
        # Interleaved bufferView: strided read safely copied to contiguous buffer
        u8 = np.frombuffer(bin_buf, dtype=np.uint8)
        rows = np.lib.stride_tricks.as_strided(
            u8[start:needed_end],
            shape=(cnt, elem_bytes),
            strides=(stride, 1),
        )
        raw = np.ascontiguousarray(rows).view(dt)
        arr = raw.reshape((cnt, nc)).copy() if nc > 1 else raw.reshape((cnt,)).copy()

    if acc.get("normalized", False):
        if ct == 5120:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif ct == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif ct == 5122:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
        elif ct == 5123:
            arr = arr.astype(np.float32) / 65535.0

    return arr


def _decode_gltf_image(gltf: Dict[str, Any], bin_buf: bytes, img_idx: int, warnings: List[str]) -> Optional[Tuple[int, int, bytes]]:
    images = gltf.get("images", [])
    if img_idx < 0 or img_idx >= len(images):
        return None
    img_def = images[img_idx]
    raw_bytes = None
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][img_def["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        if off + ln <= len(bin_buf):
            raw_bytes = bin_buf[off:off + ln]
    elif "uri" in img_def:
        uri = img_def["uri"]
        if uri.startswith("data:") and "," in uri:
            raw_bytes = base64.b64decode(uri.split(",", 1)[1])
        else:
            warnings.append(f"External texture URI '{uri}' is not embedded in GLB; skipped.")
            return None
    if not raw_bytes:
        return None
    try:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        # Cap huge textures at 2048px for fast CPU rendering
        if max(im.size) > 2048:
            im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        return im.width, im.height, im.tobytes()
    except Exception as exc:
        warnings.append(f"Failed to decode embedded image {img_idx}: {exc}")
        return None


def parse_glb_scene(
    glb_path: str,
    root_transform: Optional["np.ndarray"] = None,
    name_prefix: str = "",
    material_override: Optional[Dict[str, Any]] = None,
    part_id_offset: int = 0,
    mat_id_offset: int = 0,
    tex_id_offset: int = 0,
) -> Dict[str, Any]:
    _require_deps()
    warnings: List[str] = []

    with open(glb_path, "rb") as f:
        data = f.read()
    if len(data) < 20:
        raise ValueError(f"GLB file too small ({len(data)} bytes): {glb_path}")

    magic, ver, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLTF_MAGIC:
        raise ValueError(f"Invalid GLB magic 0x{magic:08X} in {glb_path}")
    if ver != 2:
        raise ValueError(f"Unsupported GLB version {ver} (expected 2) in {glb_path}")
    if total_len > len(data):
        warnings.append(f"GLB declared length ({total_len}) > actual bytes ({len(data)}).")

    pos = 12
    gltf: Optional[Dict[str, Any]] = None
    bin_buf = b""
    while pos + 8 <= len(data):
        c_len, c_type = struct.unpack_from("<II", data, pos)
        pos += 8
        if pos + c_len > len(data):
            raise ValueError(f"GLB chunk at offset {pos - 8} truncated ({pos + c_len} > {len(data)})")
        chunk = data[pos:pos + c_len]
        pos += c_len
        if c_type == GLTF_CHUNK_JSON and gltf is None:
            gltf = json.loads(chunk.decode("utf-8"))
        elif c_type == GLTF_CHUNK_BIN and not bin_buf:
            bin_buf = chunk

    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {glb_path}")

    # Decode textures referenced by materials
    textures_out: List[Dict[str, Any]] = []
    tex_cache: Dict[Tuple[int, bool], int] = {}
    gltf_textures = gltf.get("textures", [])

    def get_tex_id(tex_info: Optional[Dict[str, Any]], is_srgb: bool) -> int:
        if not tex_info or "index" not in tex_info:
            return -1
        t_idx = int(tex_info["index"])
        if t_idx < 0 or t_idx >= len(gltf_textures):
            return -1
        img_idx = gltf_textures[t_idx].get("source", -1)
        key = (img_idx, is_srgb)
        if key in tex_cache:
            return tex_cache[key]
        decoded = _decode_gltf_image(gltf, bin_buf, img_idx, warnings)
        if decoded is None:
            tex_cache[key] = -1
            return -1
        w, h, rgba = decoded
        local_id = tex_id_offset + len(textures_out)
        textures_out.append({"w": w, "h": h, "is_srgb": is_srgb, "rgba": rgba})
        tex_cache[key] = local_id
        return local_id

    # Extract materials
    materials_out: List[Dict[str, Any]] = []
    gltf_mats = gltf.get("materials", [])
    for m in gltf_mats:
        pbr = m.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [0.72, 0.72, 0.75, 1.0])
        met = float(pbr.get("metallicFactor", 0.0))
        rough = float(pbr.get("roughnessFactor", 0.55))
        exts = m.get("extensions", {})
        em_fac = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        em_str = float(exts.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
        emissive = [float(em_fac[0]) * em_str, float(em_fac[1]) * em_str, float(em_fac[2]) * em_str]
        trans = float(exts.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0))
        ior = float(exts.get("KHR_materials_ior", {}).get("ior", 1.5))
        clearcoat = float(exts.get("KHR_materials_clearcoat", {}).get("clearcoatFactor", 0.0))

        alpha_mode = m.get("alphaMode", "OPAQUE")
        flags = 0
        if m.get("doubleSided", False):
            flags |= 1
        if alpha_mode == "MASK":
            flags |= 2
        elif alpha_mode == "BLEND":
            flags |= 4
        alpha_cutoff = float(m.get("alphaCutoff", 0.5))

        bc_tex = get_tex_id(pbr.get("baseColorTexture"), is_srgb=True)
        mr_tex = get_tex_id(pbr.get("metallicRoughnessTexture"), is_srgb=False)

        mat_rec = {
            "baseColor": [float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3] if len(bcf) > 3 else 1.0)],
            "emissive": emissive,
            "metallic": met,
            "roughness": rough,
            "transmission": trans,
            "ior": ior,
            "clearcoat": clearcoat,
            "baseColorTex": bc_tex,
            "mrTex": mr_tex,
            "flags": flags,
            "alphaCutoff": alpha_cutoff,
        }
        if material_override:
            for k in ("baseColor", "emissive", "metallic", "roughness", "transmission", "ior", "clearcoat"):
                if k in material_override:
                    mat_rec[k] = material_override[k]
        materials_out.append(mat_rec)

    # Always append a fallback default material for untagged primitives
    default_mat_id = mat_id_offset + len(materials_out)
    def_mat = {
        "baseColor": [0.72, 0.72, 0.75, 1.0],
        "emissive": [0.0, 0.0, 0.0],
        "metallic": 0.05,
        "roughness": 0.55,
        "transmission": 0.0,
        "ior": 1.5,
        "clearcoat": 0.0,
        "baseColorTex": -1,
        "mrTex": -1,
        "flags": 0,
        "alphaCutoff": 0.5,
    }
    if material_override:
        for k in ("baseColor", "emissive", "metallic", "roughness", "transmission", "ior", "clearcoat"):
            if k in material_override:
                def_mat[k] = material_override[k]
    materials_out.append(def_mat)

    # Traverse scene node hierarchy
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    root_mat = root_transform if root_transform is not None else np.eye(4, dtype=np.float64)

    mesh_instances: List[Tuple[int, str, "np.ndarray"]] = []

    def visit_node(node_idx: int, parent_m: "np.ndarray"):
        node = nodes[node_idx]
        world_m = parent_m @ _node_local_matrix(node)
        if "mesh" in node:
            m_idx = int(node["mesh"])
            m_name = node.get("name") or meshes[m_idx].get("name") or f"part_{len(mesh_instances)}"
            full_name = f"{name_prefix}{m_name}" if name_prefix else m_name
            mesh_instances.append((m_idx, full_name, world_m))
        for child_idx in node.get("children", []):
            visit_node(int(child_idx), world_m)

    if scenes and nodes:
        scene_idx = int(gltf.get("scene", 0))
        scene_idx = max(0, min(len(scenes) - 1, scene_idx))
        for root_idx in scenes[scene_idx].get("nodes", []):
            visit_node(int(root_idx), root_mat)
    elif nodes:
        referenced = set()
        for n in nodes:
            for c in n.get("children", []):
                referenced.add(int(c))
        for ni in range(len(nodes)):
            if ni not in referenced:
                visit_node(ni, root_mat)
    else:
        for mi, m in enumerate(meshes):
            m_name = m.get("name") or f"mesh_{mi}"
            full_name = f"{name_prefix}{m_name}" if name_prefix else m_name
            mesh_instances.append((mi, full_name, root_mat))

    tri_chunks = []
    parts_info: List[Dict[str, Any]] = []

    for local_pid, (mesh_idx, part_name, world_m) in enumerate(mesh_instances):
        part_id = part_id_offset + local_pid
        mesh = meshes[mesh_idx]
        m3 = world_m[:3, :3]
        det3 = float(np.linalg.det(m3))
        neg_scale = det3 < 0.0
        if abs(det3) > 1e-12:
            norm_m = np.linalg.inv(m3).T
        else:
            norm_m = np.eye(3, dtype=np.float64)
            warnings.append(f"Part '{part_name}' has singular transform matrix (det={det3:.2e}).")

        part_tris_v = []
        part_tri_count = 0

        for prim in mesh.get("primitives", []):
            mode = int(prim.get("mode", 4))
            if mode != 4:
                warnings.append(f"Part '{part_name}': skipped non-triangle primitive (mode={mode}).")
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue

            pos_raw = _read_accessor(gltf, bin_buf, attrs["POSITION"], warnings).astype(np.float64)
            if pos_raw.ndim != 2 or pos_raw.shape[1] != 3 or len(pos_raw) == 0:
                continue

            # Transform positions to world space
            pos_h = np.hstack([pos_raw, np.ones((len(pos_raw), 1), dtype=np.float64)])
            pos_w = (pos_h @ world_m.T)[:, :3].astype(np.float32)

            if "NORMAL" in attrs:
                nrm_raw = _read_accessor(gltf, bin_buf, attrs["NORMAL"], warnings).astype(np.float64)
                nrm_w = (nrm_raw @ norm_m.T).astype(np.float32)
                lens = np.linalg.norm(nrm_w, axis=1, keepdims=True)
                nrm_w = nrm_w / np.maximum(lens, 1e-8)
            else:
                nrm_w = None

            if "TEXCOORD_0" in attrs:
                uvs = _read_accessor(gltf, bin_buf, attrs["TEXCOORD_0"], warnings).astype(np.float32)
                if uvs.ndim != 2 or uvs.shape[1] < 2:
                    uvs = np.zeros((len(pos_w), 2), dtype=np.float32)
                else:
                    uvs = uvs[:, :2]
            else:
                uvs = np.zeros((len(pos_w), 2), dtype=np.float32)

            if "COLOR_0" in attrs:
                vc_raw = _read_accessor(gltf, bin_buf, attrs["COLOR_0"], warnings).astype(np.float32)
                if vc_raw.max() > 1.01:
                    vc_raw = vc_raw / (255.0 if vc_raw.max() <= 255.0 else 65535.0)
                vcols = vc_raw[:, :3]
            else:
                vcols = None

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_buf, prim["indices"], warnings).astype(np.int64).reshape(-1)
            else:
                idx = np.arange(len(pos_w), dtype=np.int64)

            usable = (len(idx) // 3) * 3
            if usable == 0:
                continue
            idx = idx[:usable].reshape((-1, 3))
            if neg_scale:
                idx = idx[:, [0, 2, 1]]

            v0 = pos_w[idx[:, 0]]
            v1 = pos_w[idx[:, 1]]
            v2 = pos_w[idx[:, 2]]

            if nrm_w is not None:
                n0 = nrm_w[idx[:, 0]]
                n1 = nrm_w[idx[:, 1]]
                n2 = nrm_w[idx[:, 2]]
            else:
                fn = np.cross(v1 - v0, v2 - v0)
                fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
                n0 = n1 = n2 = fn.astype(np.float32)

            uv0 = uvs[idx[:, 0]]
            uv1 = uvs[idx[:, 1]]
            uv2 = uvs[idx[:, 2]]

            if vcols is not None:
                vc = ((vcols[idx[:, 0]] + vcols[idx[:, 1]] + vcols[idx[:, 2]]) / 3.0).astype(np.float32)
            else:
                vc = np.ones((len(idx), 3), dtype=np.float32)

            mi = prim.get("material", None)
            mat_id = (mat_id_offset + int(mi)) if (mi is not None and 0 <= int(mi) < len(gltf_mats)) else default_mat_id

            # Pack 29 × 4 bytes per triangle (27 float32 + 2 uint32)
            tri_arr = np.empty((len(idx), 29), dtype=np.uint32)
            f_view = np.hstack([v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, vc]).astype(np.float32)
            tri_arr[:, :27] = f_view.view(np.uint32)
            tri_arr[:, 27] = np.uint32(mat_id)
            tri_arr[:, 28] = np.uint32(part_id)

            tri_chunks.append(tri_arr)
            part_tris_v.append(np.stack([v0, v1, v2], axis=1))  # (N, 3, 3)
            part_tri_count += len(idx)

        if part_tris_v:
            all_v = np.vstack(part_tris_v)  # (N, 3, 3)
            flat_v = all_v.reshape((-1, 3))
            bmin = flat_v.min(axis=0)
            bmax = flat_v.max(axis=0)
            parts_info.append({
                "part_id": part_id,
                "name": part_name,
                "triangle_count": part_tri_count,
                "bbox_min": bmin.astype(float),
                "bbox_max": bmax.astype(float),
                "centroid": ((bmin + bmax) * 0.5).astype(float),
                "tris_xyz": all_v,
            })

    tris_packed = np.vstack(tri_chunks) if tri_chunks else np.zeros((0, 29), dtype=np.uint32)
    return {
        "tris": tris_packed,
        "materials": materials_out,
        "textures": textures_out,
        "parts": parts_info,
        "warnings": warnings,
    }


def write_a3dm_v2(scene: Dict[str, Any], bin_out: str) -> int:
    tris = scene["tris"]
    mats = scene["materials"]
    texs = scene["textures"]

    with open(bin_out, "wb") as f:
        f.write(A3DM_MAGIC)
        f.write(struct.pack("<IIIII", A3DM_VERSION, len(tris), len(mats), len(texs), 0))
        for t in texs:
            f.write(struct.pack("<IIII", t["w"], t["h"], 4, 1 if t["is_srgb"] else 0))
            f.write(t["rgba"])
        for m in mats:
            bc = m["baseColor"]
            em = m["emissive"]
            f.write(struct.pack(
                "<ffffffffffffiiIf",
                bc[0], bc[1], bc[2], bc[3],
                em[0], em[1], em[2],
                m["metallic"], m["roughness"], m["transmission"], m["ior"], m["clearcoat"],
                int(m["baseColorTex"]), int(m["mrTex"]), int(m["flags"]), float(m["alphaCutoff"]),
            ))
        if len(tris) > 0:
            f.write(np.ascontiguousarray(tris, dtype="<u4").tobytes())
    return int(len(tris))


def _aabb_min_distance(min_a: "np.ndarray", max_a: "np.ndarray", min_b: "np.ndarray", max_b: "np.ndarray") -> float:
    d = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(d))


def _tri_tri_intersect_3d(a0, a1, a2, b0, b1, b2) -> bool:
    """Robust Möller / edge-vs-triangle penetration test (ignores mere shared-boundary kissing)."""
    def seg_hits_tri(p0, p1, v0, v1, v2) -> bool:
        d = p1 - p0
        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(d, e2)
        det = float(np.dot(e1, h))
        if abs(det) < 1e-10:
            return False
        inv_det = 1.0 / det
        s = p0 - v0
        u = float(np.dot(s, h)) * inv_det
        if u < 1e-4 or u > 1.0 - 1e-4:
            return False
        q = np.cross(s, e1)
        v = float(np.dot(d, q)) * inv_det
        if v < 1e-4 or u + v > 1.0 - 1e-4:
            return False
        t = float(np.dot(e2, q)) * inv_det
        return 1e-4 < t < 1.0 - 1e-4

    for p0, p1 in ((a0, a1), (a1, a2), (a2, a0)):
        if seg_hits_tri(p0, p1, b0, b1, b2):
            return True
    for p0, p1 in ((b0, b1), (b1, b2), (b2, b0)):
        if seg_hits_tri(p0, p1, a0, a1, a2):
            return True
    return False


def _point_strictly_inside_mesh(pt: "np.ndarray", tris: "np.ndarray", eps: float = 1e-5) -> bool:
    """Ray-casting parity test along an irrational direction to detect strict interior containment."""
    rd = np.array([0.812341, 0.431729, 0.392054], dtype=np.float64)
    rd /= np.linalg.norm(rd)
    v0 = tris[:, 0].astype(np.float64)
    e1 = tris[:, 1].astype(np.float64) - v0
    e2 = tris[:, 2].astype(np.float64) - v0
    h = np.cross(rd, e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return False
    v0, e1, e2, h, det = v0[valid], e1[valid], e2[valid], h[valid], det[valid]
    inv_det = 1.0 / det
    s = pt.astype(np.float64) - v0
    u = np.einsum("ij,ij->i", s, h) * inv_det
    m = (u >= 0.0) & (u <= 1.0)
    if not np.any(m):
        return False
    s, e1, e2, inv_det, u = s[m], e1[m], e2[m], inv_det[m], u[m]
    q = np.cross(s, e1)
    v = np.einsum("j,ij->i", rd, q) * inv_det
    m2 = (v >= 0.0) & (u + v <= 1.0)
    if not np.any(m2):
        return False
    t = np.einsum("ij,ij->i", e2[m2], q[m2]) * inv_det[m2]
    # If point sits directly on the surface boundary (|t| < eps), treat as flush contact, not interior clip
    if np.any(np.abs(t) < eps):
        return False
    hits = int(np.sum(t > eps))
    return (hits % 2) == 1


def _detect_part_interpenetration(tris_a: "np.ndarray", tris_b: "np.ndarray", max_checks: int = 12000) -> bool:
    # Filter triangles inside the overlapping AABB volume first
    min_a, max_a = tris_a.min(axis=(0, 1)), tris_a.max(axis=(0, 1))
    min_b, max_b = tris_b.min(axis=(0, 1)), tris_b.max(axis=(0, 1))
    ov_min = np.maximum(min_a, min_b)
    ov_max = np.minimum(max_a, max_b)
    # Require positive overlap volume (flush kissing faces with 0 thickness are NOT interpenetration)
    if np.any(ov_max - ov_min <= 1e-5):
        return False

    ov_pad_min = ov_min - 1e-6
    ov_pad_max = ov_max + 1e-6
    ta_min, ta_max = tris_a.min(axis=1), tris_a.max(axis=1)
    tb_min, tb_max = tris_b.min(axis=1), tris_b.max(axis=1)
    mask_a = np.all((ta_max >= ov_pad_min) & (ta_min <= ov_pad_max), axis=1)
    mask_b = np.all((tb_max >= ov_pad_min) & (tb_min <= ov_pad_max), axis=1)
    sub_a = tris_a[mask_a]
    sub_b = tris_b[mask_b]
    if len(sub_a) == 0 or len(sub_b) == 0:
        return False

    if len(sub_a) > 250:
        sub_a = sub_a[np.linspace(0, len(sub_a) - 1, 250, dtype=int)]
    if len(sub_b) > 250:
        sub_b = sub_b[np.linspace(0, len(sub_b) - 1, 250, dtype=int)]

    # 1. Edge-vs-triangle piercing test
    sa_min, sa_max = sub_a.min(axis=1), sub_a.max(axis=1)
    sb_min, sb_max = sub_b.min(axis=1), sub_b.max(axis=1)
    checks = 0
    for i in range(len(sub_a)):
        ov = np.all((sb_max >= sa_min[i]) & (sb_min <= sa_max[i]), axis=1)
        for j in np.nonzero(ov)[0]:
            checks += 1
            if _tri_tri_intersect_3d(
                sub_a[i, 0], sub_a[i, 1], sub_a[i, 2],
                sub_b[j, 0], sub_b[j, 1], sub_b[j, 2],
            ):
                return True
            if checks >= max_checks:
                break

    def _is_closed_mesh(tris: "np.ndarray") -> bool:
        if len(tris) < 4:
            return False
        q = np.round(tris * 1e4).astype(np.int64)
        edge_counts: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
        for t in q:
            p0, p1, p2 = tuple(t[0]), tuple(t[1]), tuple(t[2])
            for u, v in ((p0, p1), (p1, p2), (p2, p0)):
                k = (u, v) if u <= v else (v, u)
                edge_counts[k] = edge_counts.get(k, 0) + 1
        return all(c >= 2 for c in edge_counts.values())

    # 2. Strict interior containment test (only mathematically valid against CLOSED solids, never open cloth sheets)
    eps = max(float(np.linalg.norm(ov_max - ov_min)) * 1e-4, 1e-6)
    closed_a, closed_b = _is_closed_mesh(tris_a), _is_closed_mesh(tris_b)
    for src_sub, dst_full, dst_min, dst_max, dst_closed in (
        (sub_b, tris_a, min_a, max_a, closed_a),
        (sub_a, tris_b, min_b, max_b, closed_b),
    ):
        if not dst_closed:
            continue
        centroids = src_sub.mean(axis=1)
        inside_box = np.all((centroids > dst_min + eps) & (centroids < dst_max - eps), axis=1)
        cands = centroids[inside_box]
        if len(cands) > 40:
            cands = cands[np.linspace(0, len(cands) - 1, 40, dtype=int)]
        for pt in cands:
            if _point_strictly_inside_mesh(pt, dst_full, eps=eps):
                return True
    return False


def compute_spatial_truth(scene: Dict[str, Any], rt_metrics: Optional[Dict[str, Any]] = None, unit_scale_to_mm: float = 1000.0) -> Dict[str, Any]:
    """Build actionable Spatial Truth JSON with per-part coordinates, clearances, overlaps & QA codes."""
    parts = scene["parts"]
    warnings = list(scene["warnings"])
    errors: List[Dict[str, Any]] = []

    if not parts:
        errors.append({
            "code": "E_EMPTY_SCENE",
            "message": "No valid triangles found in input GLB/scene.",
            "fix": "Ensure your script assigns at least one non-empty solid and exports with `--scene`.",
        })
        return {
            "schema_version": "3.0",
            "pass": False,
            "errors": errors,
            "warnings": warnings,
            "scene": {"part_count": 0, "triangle_count": 0, "material_count": len(scene["materials"])},
            "parts": [],
            "pairwise_contacts": [],
            "overlapping_pairs": [],
            "render_metrics": rt_metrics or {},
        }

    scene_min = np.min([p["bbox_min"] for p in parts], axis=0)
    scene_max = np.max([p["bbox_max"] for p in parts], axis=0)
    scene_size = scene_max - scene_min
    floor_y = float(scene_min[1])

    # Auto-detect unit scale: glTF 2.0 is meters (default *1000 -> mm), unless dimensions already look like raw mm (>20)
    max_raw = float(np.max(scene_size))
    scale_mm = unit_scale_to_mm
    units_inferred = "m (glTF standard -> reported in mm)"
    if max_raw > 15.0:
        scale_mm = 1.0
        units_inferred = "mm (raw coordinates > 15 -> kept 1:1 as mm)"

    parts_json = []
    floating_parts = []
    for p in parts:
        sz = p["bbox_max"] - p["bbox_min"]
        gap_mm = float((p["bbox_min"][1] - floor_y) * scale_mm)
        rec = {
            "part_id": int(p["part_id"]),
            "name": p["name"],
            "triangle_count": int(p["triangle_count"]),
            "bbox_min_mm": [round(float(v * scale_mm), 3) for v in p["bbox_min"]],
            "bbox_max_mm": [round(float(v * scale_mm), 3) for v in p["bbox_max"]],
            "centroid_mm": [round(float(v * scale_mm), 3) for v in p["centroid"]],
            "size_mm": [round(float(v * scale_mm), 3) for v in sz],
            "distance_to_floor_mm": round(gap_mm, 3),
        }
        parts_json.append(rec)

    pairwise = []
    overlapping_pairs = []
    n_parts = len(parts)
    for i in range(n_parts):
        for j in range(i + 1, n_parts):
            pa, pb = parts[i], parts[j]
            aabb_gap_mm = _aabb_min_distance(pa["bbox_min"], pa["bbox_max"], pb["bbox_min"], pb["bbox_max"]) * scale_mm
            penetrates = False
            if aabb_gap_mm <= 1e-4:
                penetrates = _detect_part_interpenetration(pa["tris_xyz"], pb["tris_xyz"])
            entry = {
                "part_a": pa["name"],
                "part_b": pb["name"],
                "aabb_gap_mm": round(aabb_gap_mm, 3),
                "interpenetrating": penetrates,
            }
            pairwise.append(entry)
            if penetrates:
                overlapping_pairs.append([pa["name"], pb["name"]])

    # Check if any elevated part is genuinely unsupported (neither on floor nor within 2 mm of another part)
    if n_parts > 1:
        for i, p in enumerate(parts_json):
            if p["distance_to_floor_mm"] > 2.0:
                nearest_neighbor = min(
                    (
                        pw["aabb_gap_mm"]
                        for pw in pairwise
                        if pw["part_a"] == p["name"] or pw["part_b"] == p["name"]
                    ),
                    default=9999.0,
                )
                if nearest_neighbor > 2.0:
                    floating_parts.append({"name": p["name"], "floor_gap_mm": p["distance_to_floor_mm"], "nearest_part_gap_mm": nearest_neighbor})

    if overlapping_pairs:
        errors.append({
            "code": "E_INTERPENETRATION",
            "message": f"Detected geometric interpenetration between parts: {overlapping_pairs}",
            "fix": "Offset mating parts using exact bbox_min_mm/bbox_max_mm deltas or boolean-cut clearances.",
        })

    if floating_parts:
        errors.append({
            "code": "E_FLOATING_PART",
            "message": f"Unsupported floating part(s) detected: {floating_parts}",
            "fix": "Seat parts with `on(base)`, `align_z0(...)`, or `snap_to_floor: true` in scene.json.",
        })

    if rt_metrics:
        bf = float(rt_metrics.get("backface_pixel_pct", 0.0))
        cov = float(rt_metrics.get("frame_coverage_pct", 0.0))
        span = float(rt_metrics.get("bbox_span_pct", 0.0))
        has_span = "bbox_span_pct" in rt_metrics
        clip = float(rt_metrics.get("specular_clip_pct", 0.0))
        if bf > 0.25:
            errors.append({
                "code": "E_BACKFACE",
                "message": f"Detected {bf:.2f}% inverted back-face pixels on single-sided solids.",
                "fix": "Check winding / negative scale transforms or verify watertightness via `cad.validate_all()` in `scripts/cad_kernel.py`.",
            })
        out_of_frame = (span < 25.0 or span > 97.0 or cov < 3.0) if has_span else (cov < 3.0 or cov > 95.0)
        if out_of_frame:
            errors.append({
                "code": "E_OUT_OF_FRAME",
                "message": (
                    f"Abnormal frame span/coverage (bbox_span={span:.1f}%, coverage={cov:.1f}%)."
                    if has_span
                    else f"Abnormal frame coverage ({cov:.1f}%)."
                ),
                "fix": "Check for stray outlier geometry far from origin or adjust `--camera` / `--focal`.",
            })
        if clip > 2.5:
            errors.append({
                "code": "E_SPECULAR_CLIP",
                "message": f"Specular highlight clipping on {clip:.2f}% of mesh pixels.",
                "fix": "Lower linear dielectric albedo below 0.85 or switch to `--lighting studio_soft`.",
            })

    return {
        "schema_version": "3.0",
        "pass": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "scene": {
            "units_note": units_inferred,
            "part_count": len(parts_json),
            "triangle_count": int(len(scene["tris"])),
            "material_count": len(scene["materials"]),
            "texture_count": len(scene["textures"]),
            "bbox_min_mm": [round(float(v * scale_mm), 3) for v in scene_min],
            "bbox_max_mm": [round(float(v * scale_mm), 3) for v in scene_max],
            "size_mm": [round(float(v * scale_mm), 3) for v in scene_size],
            "floor_y_mm": round(floor_y * scale_mm, 3),
        },
        "parts": parts_json,
        "pairwise_contacts": pairwise,
        "overlapping_pairs": overlapping_pairs,
        "render_metrics": rt_metrics or {},
    }


def load_scene_input(input_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load either a single `.glb` or a declarative `.scene.json` multi-asset manifest."""
    _require_deps()
    if input_path.lower().endswith(".json"):
        with open(input_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        base_dir = os.path.dirname(os.path.abspath(input_path))
        merged = {"tris": [], "materials": [], "textures": [], "parts": [], "warnings": []}
        for idx, item in enumerate(spec.get("assets", [])):
            apath = item["path"]
            if not os.path.isabs(apath):
                apath = os.path.join(base_dir, apath)
            t = item.get("translate", [0, 0, 0])
            r = item.get("rotate_deg", [0, 0, 0])
            s = item.get("scale", [1, 1, 1])
            if isinstance(s, (int, float)):
                s = [s, s, s]
            S = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
            R = _euler_deg_to_mat4(float(r[0]), float(r[1]), float(r[2]))
            T = np.eye(4, dtype=np.float64)
            T[0, 3], T[1, 3], T[2, 3] = float(t[0]), float(t[1]), float(t[2])
            M = T @ R @ S

            prefix = f"{item['name']}/" if item.get("name") else f"asset{idx}/"
            sub = parse_glb_scene(
                apath,
                root_transform=M,
                name_prefix=prefix,
                material_override=item.get("material_override"),
                part_id_offset=len(merged["parts"]),
                mat_id_offset=len(merged["materials"]),
                tex_id_offset=len(merged["textures"]),
            )
            if item.get("snap_to_floor", False) and sub["parts"]:
                min_y = min(float(p["bbox_min"][1]) for p in sub["parts"])
                if abs(min_y) > 1e-7:
                    T_fix = np.eye(4, dtype=np.float64)
                    T_fix[1, 3] = -min_y
                    sub = parse_glb_scene(
                        apath,
                        root_transform=T_fix @ M,
                        name_prefix=prefix,
                        material_override=item.get("material_override"),
                        part_id_offset=len(merged["parts"]),
                        mat_id_offset=len(merged["materials"]),
                        tex_id_offset=len(merged["textures"]),
                    )
            if len(sub["tris"]) > 0:
                merged["tris"].append(sub["tris"])
            merged["materials"].extend(sub["materials"])
            merged["textures"].extend(sub["textures"])
            merged["parts"].extend(sub["parts"])
            merged["warnings"].extend(sub["warnings"])
        merged["tris"] = np.vstack(merged["tris"]) if merged["tris"] else np.zeros((0, 29), dtype=np.uint32)
        return merged, spec
    else:
        return parse_glb_scene(input_path), {}


# ---------------------------------------------------------------------------
# HUD & Presentation Compositor
# ---------------------------------------------------------------------------

def _decorate_sheet(
    raw: "Image.Image",
    mode: str,
    stem: str,
    qa: Dict[str, Any],
    clip_plane: Optional[str],
    total_ms: float,
) -> "Image.Image":
    if mode == "hero":
        return raw

    W, H = raw.size
    PW = W // 4
    top_h = 34
    bot_h = 28
    canvas = Image.new("RGB", (W, H + top_h + bot_h), (14, 16, 22))
    canvas.paste(raw, (0, top_h))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(13)
    f_meta = _load_mono_font(11)

    if mode == "turnaround":
        titles = ["1. Front 3/4 (+0°)", "2. Right 3/4 (+90°)", "3. Rear 3/4 (+180°)", "4. Top-Left (+270°)"]
    elif mode == "classic":
        titles = [
            "1. Studio Path Traced (AgX + Denoised)",
            "2. World Normals (Linear / Magenta=Backface)",
            "3. Uniform 1px Screen-Space Wireframe",
            "4. Studio Clay & Contact Shadow",
        ]
    else:
        t3 = f"3. Cutaway Section ({clip_plane})" if clip_plane else "3. Top-Down 3/4 Alignment"
        titles = [
            "1. Front-Right 3/4 Beauty (Path Traced + AgX)",
            "2. Rear-Left 3/4 Beauty (Back-Side Check)",
            t3,
            "4. Diagnostics (Part-ID + 1px Wire + Backfaces)",
        ]

    for i, title in enumerate(titles):
        x = i * PW
        if i > 0:
            draw.line([(x, 0), (x, H + top_h)], fill=(36, 42, 56), width=2)
        draw.text((x + 12, 9), title, fill=(232, 238, 248), font=f_title)

    # Footer QA metadata bar
    draw.line([(0, H + top_h), (W, H + top_h)], fill=(36, 42, 56), width=1)
    sc = qa.get("scene", {})
    rm = qa.get("render_metrics", {})
    sz = sc.get("size_mm", [0, 0, 0])
    status = "PASS" if qa.get("pass") else f"FAIL({','.join(e['code'] for e in qa.get('errors', []))})"
    status_col = (92, 224, 148) if qa.get("pass") else (255, 102, 128)
    meta_txt = (
        f"{stem}  |  {sz[0]:.1f}x{sz[1]:.1f}x{sz[2]:.1f} mm  |  "
        f"parts={sc.get('part_count', 0)}  tris={sc.get('triangle_count', 0)}  |  "
        f"cov={rm.get('frame_coverage_pct', 0):.1f}%  backface={rm.get('backface_pixel_pct', 0):.2f}%  "
        f"clip={rm.get('specular_clip_pct', 0):.2f}%  |  {total_ms:.0f} ms  |  QA: "
    )
    draw.text((12, H + top_h + 7), meta_txt, fill=(176, 186, 204), font=f_meta)
    try:
        tw = draw.textlength(meta_txt, font=f_meta)
    except Exception:
        tw = len(meta_txt) * 6.8
    draw.text((12 + tw, H + top_h + 7), status, fill=status_col, font=f_meta)

    # Scale bar with dark pill background in bottom-left of Tile 1 (legible on light & dark cycloramas)
    max_dim_mm = max(sz) if sz else 0.0
    if max_dim_mm > 0:
        bar_px = int(PW * 0.16)
        bx0, by0 = 18, top_h + H - 20
        label = f"max {max_dim_mm:.1f} mm"
        try:
            lw = draw.textlength(label, font=f_meta)
        except Exception:
            lw = len(label) * 6.8
        pill_box = (bx0 - 8, by0 - 11, int(bx0 + bar_px + 8 + lw + 8), by0 + 11)
        draw.rounded_rectangle(pill_box, radius=6, fill=(14, 16, 22), outline=(44, 52, 68), width=1)
        draw.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(235, 240, 248), width=2)
        draw.line([(bx0, by0 - 4), (bx0, by0 + 4)], fill=(235, 240, 248), width=2)
        draw.line([(bx0 + bar_px, by0 - 4), (bx0 + bar_px, by0 + 4)], fill=(235, 240, 248), width=2)
        draw.text((bx0 + bar_px + 8, by0 - 7), label, fill=(228, 234, 246), font=f_meta)

    return canvas


def _open_rt_image(path: str):
    """Open P6 (RGB PPM) or P7 (RGBA PAM) written by aether3d_rt."""
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic == b"P7":
            w = h = depth = 0
            while True:
                line = f.readline().strip()
                if line == b"ENDHDR":
                    break
                parts = line.split()
                if len(parts) >= 2:
                    if parts[0] == b"WIDTH":
                        w = int(parts[1])
                    elif parts[0] == b"HEIGHT":
                        h = int(parts[1])
                    elif parts[0] == b"DEPTH":
                        depth = int(parts[1])
            raw = f.read(w * h * depth)
            mode = "RGBA" if depth == 4 else "RGB"
            return Image.frombytes(mode, (w, h), raw)
    return Image.open(path).convert("RGB")


def render_pipeline(
    input_path: str,
    out_png: str,
    mode: str = "sheet",
    preset: str = "studio",
    lighting: str = "studio_soft",
    hdr: Optional[str] = None,
    camera: Optional[str] = None,
    focal: float = 50.0,
    dof: float = 0.0,
    clip_plane: Optional[str] = None,
    diag_mode: str = "hybrid",
    spp: Optional[int] = None,
    size: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    hero_out: Optional[str] = None,
    turnaround_out: Optional[str] = None,
    json_out: Optional[str] = None,
    backend: str = "cpp",
    stem: Optional[str] = None,
    fail_on_qa: bool = False,
    shadow_catcher: bool = False,
    keep_studio_lights: bool = False,
    no_adaptive: bool = False,
    bevel_radius: float = 0.0,
    aniso: float = 0.25,
) -> Dict[str, Any]:
    _require_deps()
    t0 = time.perf_counter()
    scene, manifest = load_scene_input(input_path)

    # Apply scene.json defaults when CLI didn't explicitly override
    if manifest:
        lighting = manifest.get("lighting", lighting)
        preset = manifest.get("preset", preset)
        hdr = hdr or manifest.get("hdr")
        camera = camera or manifest.get("camera")
        focal = float(manifest.get("focal_mm", focal))
        clip_plane = clip_plane or manifest.get("clip_plane")

    use_blender = False
    if backend == "blender":
        if not find_blender():
            raise RuntimeError("`--backend blender` requested, but `blender` was not found on PATH.")
        use_blender = True
    elif backend == "auto" and preset == "hero" and find_blender() is not None:
        use_blender = True

    stem_label = stem or os.path.splitext(os.path.basename(input_path))[0]

    with tempfile.TemporaryDirectory(prefix="blend_it_rt_") as td:
        mbin = os.path.join(td, "scene.a3dm")
        ppm = os.path.join(td, "render.ppm")
        mjson = os.path.join(td, "metrics.json")
        write_a3dm_v2(scene, mbin)

        rt_bin = ensure_raytracer()

        def run_cpp(out_ppm: str, r_mode: str, r_preset: str, metrics_file: Optional[str] = None):
            cmd = [
                rt_bin, mbin, out_ppm,
                "--mode", r_mode,
                "--preset", r_preset,
                "--lighting", lighting,
                "--focal", str(focal),
                "--dof", str(dof),
                "--diag-mode", diag_mode,
            ]
            if hdr:
                cmd += ["--hdr", hdr]
            if camera:
                cmd += ["--camera", camera]
            if clip_plane:
                cmd += ["--clip-plane", clip_plane]
            if spp is not None:
                cmd += ["--spp", str(spp)]
            if size is not None:
                cmd += ["--size", str(size)]
            if width is not None:
                cmd += ["--width", str(width)]
            if height is not None:
                cmd += ["--height", str(height)]
            if shadow_catcher and r_mode == "hero":
                cmd += ["--shadow-catcher"]
            if keep_studio_lights:
                cmd += ["--keep-studio-lights"]
            if no_adaptive:
                cmd += ["--no-adaptive"]
            if bevel_radius > 0.0:
                cmd += ["--bevel-radius", str(bevel_radius)]
            if aniso != 0.25:
                cmd += ["--aniso", str(aniso)]
            if metrics_file:
                cmd += ["--metrics-out", metrics_file]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"aether3d_rt failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")

        if use_blender and mode == "hero":
            b_bin = find_blender()
            b_cmd = [
                b_bin, "--background", "--python", BLENDER_BRIDGE, "--",
                "render", "--input", input_path, "--out", out_png,
                "--preset", preset, "--lighting", lighting, "--focal", str(focal),
            ]
            if hdr:
                b_cmd += ["--hdr", hdr]
            if camera:
                b_cmd += ["--camera", camera]
            res = subprocess.run(b_cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Blender Cycles render failed:\n{res.stderr}\n{res.stdout}")
            # Fast draft pass in C++ for exact rendered QA metrics
            run_cpp(ppm, "sheet", "draft", metrics_file=mjson)
        else:
            run_cpp(ppm, mode, preset, metrics_file=mjson)

        with open(mjson, "r", encoding="utf-8") as f:
            rt_metrics = json.load(f)

        qa = compute_spatial_truth(scene, rt_metrics=rt_metrics)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        qa["total_ms"] = total_ms
        qa["backend_used"] = "blender" if (use_blender and mode == "hero") else "cpp"

        if not (use_blender and mode == "hero"):
            raw = _open_rt_image(ppm)
            if mode == "hero" and shadow_catcher:
                final_img = raw
            else:
                final_img = _decorate_sheet(raw.convert("RGB"), mode, stem_label, qa, clip_plane, total_ms)
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            final_img.save(out_png)

        if hero_out:
            os.makedirs(os.path.dirname(os.path.abspath(hero_out)), exist_ok=True)
            if use_blender:
                b_bin = find_blender()
                b_cmd = [
                    b_bin, "--background", "--python", BLENDER_BRIDGE, "--",
                    "render", "--input", input_path, "--out", hero_out,
                    "--preset", preset, "--lighting", lighting, "--focal", str(focal),
                ]
                if hdr:
                    b_cmd += ["--hdr", hdr]
                res = subprocess.run(b_cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"Blender hero render failed:\n{res.stderr}")
            else:
                h_ppm = os.path.join(td, "hero.ppm")
                run_cpp(h_ppm, "hero", preset)
                _open_rt_image(h_ppm).save(hero_out)

        if turnaround_out:
            os.makedirs(os.path.dirname(os.path.abspath(turnaround_out)), exist_ok=True)
            t_ppm = os.path.join(td, "turnaround.ppm")
            run_cpp(t_ppm, "turnaround", preset)
            t_img = _decorate_sheet(Image.open(t_ppm).convert("RGB"), "turnaround", stem_label, qa, None, total_ms)
            t_img.save(turnaround_out)

        if json_out:
            os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(qa, f, indent=2)

    if fail_on_qa and not qa["pass"]:
        codes = ", ".join(e["code"] for e in qa["errors"])
        raise SystemExit(f"QA_FAILED: {codes}")

    return qa


def run_build(args):
    _require_deps()
    if _m3d is None or _trimesh is None:
        missing = [n for n, m in (("manifold3d", _m3d), ("trimesh", _trimesh)) if m is None]
        raise RuntimeError(
            f"Missing CAD kernel dependencies: {', '.join(missing)}. "
            f"Install with `pip install {' '.join(missing)} numpy Pillow` or run `doctor`."
        )
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import cad_kernel

    os.makedirs(args.out_dir, exist_ok=True)
    ensure_raytracer()

    glb = os.path.join(args.out_dir, f"{args.stem}.glb")
    svg = os.path.join(args.out_dir, f"{args.stem}_blueprint.svg")
    studio = os.path.join(args.out_dir, f"{args.stem}_studio_pbr.png")
    qa_json = args.json_out or os.path.join(args.out_dir, f"{args.stem}_qa.json")
    hero_png = args.hero_out or (os.path.join(args.out_dir, f"{args.stem}_hero.png") if args.preset == "hero" else None)

    t0 = time.perf_counter()
    cad = cad_kernel.load_and_run_script(args.script)
    cad_stats = cad.validate_all()
    cad.export_glb(glb)
    cad.export_blueprint_svg(svg, stem=args.stem)

    outputs: Dict[str, Any] = {
        "glb": glb,
        "studio_pbr": studio,
        "blueprint_svg": svg,
        "qa_json": qa_json,
    }
    if hero_png:
        outputs["hero_png"] = hero_png
    if args.turnaround_out:
        outputs["turnaround_png"] = args.turnaround_out

    # Multi-format export in millimeters via trimesh (.stl, .3mf, .obj)
    extra_fmts = [f.strip().lstrip(".").lower() for f in args.formats.split(",") if f.strip()]
    extra_fmts = [f for f in extra_fmts if f != "glb"]
    export_warnings: List[str] = []
    for ext in extra_fmts:
        if ext == "step":
            export_warnings.append(
                "Native B-rep .step export is not included in the manifold3d Tier 1 kernel "
                "(optional follow-up: install build123d/OCP for native STEP)."
            )
            sys.stderr.write(f"WARNING: {export_warnings[-1]}\n")
            continue
        out_path = os.path.join(args.out_dir, f"{args.stem}.{ext}")
        try:
            cad.export_cad_mesh(out_path, ext)
            if os.path.exists(out_path):
                outputs[ext] = out_path
        except Exception as exc:
            msg = f"Could not export .{ext}: {exc}"
            export_warnings.append(msg)
            sys.stderr.write(f"WARNING: {msg}\n")

    cad_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    qa = render_pipeline(
        input_path=glb,
        out_png=studio,
        mode=args.mode,
        preset=args.preset,
        lighting=args.lighting,
        hdr=args.hdr,
        camera=args.camera,
        focal=args.focal,
        dof=args.dof,
        clip_plane=args.clip_plane,
        diag_mode=args.diag_mode,
        spp=args.spp,
        size=args.size,
        hero_out=hero_png,
        turnaround_out=args.turnaround_out,
        json_out=qa_json,
        backend=args.backend,
        stem=args.stem,
        fail_on_qa=False,
    )
    if export_warnings:
        qa.setdefault("warnings", []).extend(export_warnings)
    qa["cad_ms"] = cad_ms
    qa["cad_kernel"] = {
        "engine": "manifold3d+trimesh",
        "units": cad.units,
        "parts": cad_stats,
        "checks": cad.checks,
    }
    qa["outputs"] = {k: {"path": v, "bytes": os.path.getsize(v) if os.path.exists(v) else 0} for k, v in outputs.items()}
    with open(qa_json, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)

    print(json.dumps(qa, indent=2))

    if args.fail_on_qa and not qa["pass"]:
        sys.exit(2)


def _read_clth_v1(clth_path: str):
    with open(clth_path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:4] != b"CLTH":
        raise ValueError(f"Invalid CLTH binary: {clth_path}")
    ver, nv, nt = struct.unpack_from("<III", data, 4)
    if ver != 1:
        raise ValueError(f"Unsupported CLTH version {ver}")
    verts = np.frombuffer(data, dtype="<f4", count=nv * 8, offset=16).reshape((nv, 8)).copy()
    tris = np.frombuffer(data, dtype="<u4", count=nt * 3, offset=16 + nv * 32).reshape((nt, 3)).copy()
    return verts[:, 0:3], verts[:, 3:6], verts[:, 6:8], tris


def _export_meshes_to_glb(parts: List[Dict[str, Any]], glb_out: str):
    bin_buf = bytearray()
    bvs, accs, meshes, nodes, mats = [], [], [], [], []

    def add_bv(raw: bytes) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        return len(bvs) - 1

    for i, part in enumerate(parts):
        pos = np.ascontiguousarray(part["pos"], "<f4")
        nrm = np.ascontiguousarray(part["nrm"], "<f4")
        uvs = np.ascontiguousarray(part["uvs"], "<f4")
        tri = np.ascontiguousarray(part["tri"].reshape(-1), "<u4")
        ap = len(accs)
        accs.append({"bufferView": add_bv(pos.tobytes()), "componentType": 5126, "count": len(pos), "type": "VEC3",
                     "min": [float(v) for v in pos.min(axis=0)], "max": [float(v) for v in pos.max(axis=0)]})
        an = len(accs)
        accs.append({"bufferView": add_bv(nrm.tobytes()), "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        au = len(accs)
        accs.append({"bufferView": add_bv(uvs.tobytes()), "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        ai = len(accs)
        accs.append({"bufferView": add_bv(tri.tobytes()), "componentType": 5125, "count": len(tri), "type": "SCALAR"})
        m = part["material"]
        mats.append({
            "name": f"mat_{part['name']}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in m.get("baseColor", [0.72, 0.72, 0.75, 1.0])],
                "metallicFactor": float(m.get("metallic", 0.0)),
                "roughnessFactor": float(m.get("roughness", 0.75)),
            },
            "doubleSided": bool(m.get("doubleSided", False)),
        })
        meshes.append({"name": part["name"], "primitives": [{"attributes": {"POSITION": ap, "NORMAL": an, "TEXCOORD_0": au}, "indices": ai, "material": i}]})
        nodes.append({"name": part["name"], "mesh": i})

    gltf = {
        "asset": {"version": "2.0", "generator": "Blend It v4.0 Standalone"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": mats,
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    os.makedirs(os.path.dirname(os.path.abspath(glb_out)), exist_ok=True)
    with open(glb_out, "wb") as f:
        f.write(struct.pack("<III", GLTF_MAGIC, 2, 12 + 8 + len(jb) + 8 + len(bin_buf)))
        f.write(struct.pack("<II", len(jb), GLTF_CHUNK_JSON))
        f.write(jb)
        f.write(struct.pack("<II", len(bin_buf), GLTF_CHUNK_BIN))
        f.write(bin_buf)


FABRIC_VISUAL_PRESETS = {
    "cotton": {"baseColor": [0.76, 0.72, 0.65, 1.0], "metallic": 0.0, "roughness": 0.84, "doubleSided": True},
    "silk": {"baseColor": [0.68, 0.14, 0.18, 1.0], "metallic": 0.0, "roughness": 0.34, "doubleSided": True},
    "denim": {"baseColor": [0.11, 0.18, 0.32, 1.0], "metallic": 0.0, "roughness": 0.88, "doubleSided": True},
    "leather": {"baseColor": [0.24, 0.13, 0.08, 1.0], "metallic": 0.0, "roughness": 0.42, "doubleSided": True},
    "velvet": {"baseColor": [0.16, 0.07, 0.24, 1.0], "metallic": 0.0, "roughness": 0.78, "doubleSided": True},
}


def run_cloth(args):
    _require_deps()
    with open(args.spec, "r", encoding="utf-8") as f:
        spec = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    glb = os.path.join(args.out_dir, f"{args.stem}.glb")
    studio = os.path.join(args.out_dir, f"{args.stem}_studio_pbr.png")
    qa_json = args.json_out or os.path.join(args.out_dir, f"{args.stem}_qa.json")
    hero_png = args.hero_out or (os.path.join(args.out_dir, f"{args.stem}_hero.png") if args.preset == "hero" else None)

    use_blender = (args.backend == "blender") or (args.backend == "auto" and find_blender() is not None and spec.get("prefer_blender", False))
    if use_blender:
        b_bin = find_blender()
        if not b_bin:
            raise RuntimeError("`--backend blender` requested, but `blender` was not found.")
        b_cmd = [
            b_bin, "--background", "--python", BLENDER_BRIDGE, "--",
            "cloth", "--spec", args.spec, "--out-glb", glb,
            "--preset", args.preset, "--lighting", args.lighting, "--engine", args.engine,
        ]
        if hero_png:
            b_cmd += ["--out-render", hero_png]
        res = subprocess.run(b_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Blender cloth failed:\n{res.stderr}")
        sim_stats = {"engine": "blender_cloth", "frames": spec.get("frames", 60)}
    else:
        cloth_bin = ensure_cloth_sim()
        ensure_raytracer()
        with tempfile.TemporaryDirectory(prefix="blend_it_cloth_") as td:
            clth_out = os.path.join(td, "cloth.clth")
            stats_path = os.path.join(td, "cloth_stats.json")
            cmd = [
                cloth_bin, "--out", clth_out, "--stats-out", stats_path,
                "--preset", str(spec.get("preset", "cotton")),
                "--width", str(spec.get("width_m", 0.26)),
                "--depth", str(spec.get("depth_m", spec.get("width_m", 0.26))),
                "--nx", str(spec.get("nx", spec.get("subdivisions", 34))),
                "--ny", str(spec.get("ny", spec.get("subdivisions", 34))),
                "--plane", str(spec.get("plane", "xz")),
                "--pin", str(spec.get("pin", "none")),
                "--steps", str(spec.get("steps", 110)),
                "--substeps", str(spec.get("substeps", 8)),
                "--thickness", str(spec.get("thickness_m", 0.0025)),
                "--self-collide", "1" if spec.get("self_collision", True) else "0",
            "--subdiv", str(int(spec.get("subdiv", 0))),
            ]
            if "wind" in spec:
                w = spec["wind"]
                cmd += ["--wind", f"{w[0]},{w[1]},{w[2]}"]
            collider_parts = []
            c_glb = spec.get("collider_glb")
            if c_glb:
                if not os.path.isabs(c_glb):
                    c_glb = os.path.join(os.path.dirname(os.path.abspath(args.spec)), c_glb)
                c_scene = parse_glb_scene(c_glb)
                c_bin = os.path.join(td, "collider.a3dm")
                write_a3dm_v2(c_scene, c_bin)
                cmd += ["--collider", c_bin]
                if c_scene["parts"]:
                    all_min = np.min([p["bbox_min"] for p in c_scene["parts"]], axis=0)
                    all_max = np.max([p["bbox_max"] for p in c_scene["parts"]], axis=0)
                    cmd += [
                        "--center", f"{float(spec.get('center_x', 0.5 * (all_min[0] + all_max[0])))},{float(spec.get('center_z', 0.5 * (all_min[2] + all_max[2])))}",
                        "--height", str(float(spec.get("height_m", all_max[1] + 0.025))),
                        "--floor-y", str(float(all_min[1])),
                    ]
                    for p in c_scene["parts"]:
                        v = p["tris_xyz"].reshape((-1, 3))
                        fn = np.cross(p["tris_xyz"][:, 1] - p["tris_xyz"][:, 0], p["tris_xyz"][:, 2] - p["tris_xyz"][:, 0])
                        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
                        mat0 = c_scene["materials"][min(p["part_id"], len(c_scene["materials"]) - 1)]
                        collider_parts.append({
                            "name": p["name"], "pos": v, "nrm": np.repeat(fn, 3, axis=0),
                            "uvs": np.zeros((len(v), 2), np.float32),
                            "tri": np.arange(len(v), dtype=np.uint32).reshape((-1, 3)),
                            "material": {
                                "baseColor": mat0["baseColor"], "metallic": mat0["metallic"],
                                "roughness": mat0["roughness"], "doubleSided": bool(mat0["flags"] & 1),
                            },
                        })
            else:
                cmd += ["--height", str(spec.get("height_m", 0.16))]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Tier 1 cloth_sim failed:\n{res.stderr}")
            c_pos, c_nrm, c_uvs, c_tri = _read_clth_v1(clth_out)
            with open(stats_path, "r", encoding="utf-8") as sf:
                sim_stats = json.load(sf)
            sim_stats["engine"] = "cpp_xpbd"
            fmat = dict(FABRIC_VISUAL_PRESETS.get(spec.get("preset", "cotton"), FABRIC_VISUAL_PRESETS["cotton"]))
            if isinstance(spec.get("material"), dict):
                fmat.update(spec["material"])
            fmat["doubleSided"] = True
            _export_meshes_to_glb(
                collider_parts + [{"name": spec.get("name", "draped_cloth"), "pos": c_pos, "nrm": c_nrm, "uvs": c_uvs, "tri": c_tri, "material": fmat}],
                glb,
            )

    qa = render_pipeline(
        input_path=glb, out_png=studio, mode=args.mode, preset=args.preset,
        lighting=args.lighting, hdr=args.hdr, camera=args.camera, focal=args.focal,
        dof=args.dof, clip_plane=args.clip_plane, diag_mode=args.diag_mode,
        spp=args.spp, size=args.size, hero_out=hero_png if not use_blender else None,
        turnaround_out=args.turnaround_out, json_out=qa_json, backend="cpp",
        stem=args.stem, fail_on_qa=False,
    )
    qa["cloth_sim"] = sim_stats
    qa["outputs"] = {"glb": glb, "studio_pbr": studio, "qa_json": qa_json}
    if hero_png:
        qa["outputs"]["hero_png"] = hero_png
    with open(qa_json, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)
    print(json.dumps(qa, indent=2))
    if args.fail_on_qa and not qa["pass"]:
        sys.exit(2)


def run_model_blender(args):
    b_bin = find_blender()
    if not b_bin:
        raise RuntimeError("`model-blender` requires Blender on PATH (or BLEND_IT_BLENDER env var).")
    os.makedirs(args.out_dir, exist_ok=True)
    glb = os.path.join(args.out_dir, f"{args.stem}.glb")
    studio = os.path.join(args.out_dir, f"{args.stem}_studio_pbr.png")
    qa_json = args.json_out or os.path.join(args.out_dir, f"{args.stem}_qa.json")
    hero_png = args.hero_out or os.path.join(args.out_dir, f"{args.stem}_hero.png")

    cmd = [
        b_bin, "--background", "--python", BLENDER_BRIDGE, "--",
        "model", "--recipe", args.recipe, "--out-glb", glb, "--out-render", hero_png,
        "--preset", args.preset, "--lighting", args.lighting, "--engine", args.engine,
    ]
    if args.out_video:
        cmd += ["--out-video", args.out_video]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"Blender modeling recipe failed:\n{res.stderr}\n{res.stdout}\n")
        sys.exit(res.returncode)

    qa = render_pipeline(
        input_path=glb,
        out_png=studio,
        mode="sheet",
        preset="studio" if args.preset == "hero" else args.preset,
        lighting=args.lighting,
        json_out=qa_json,
        backend="cpp",
        stem=args.stem,
        fail_on_qa=args.fail_on_qa,
    )
    qa["outputs"] = {"glb": glb, "studio_pbr": studio, "hero_png": hero_png, "qa_json": qa_json}
    with open(qa_json, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)
    print(json.dumps(qa, indent=2))


def run_exec_bpy(args):
    b_bin = find_blender()
    if not b_bin:
        raise RuntimeError("`exec-bpy` requires Blender on PATH (or BLEND_IT_BLENDER env var).")
    os.makedirs(args.out_dir, exist_ok=True)
    glb, studio, hero_png, qa_json = [os.path.join(args.out_dir, f"{args.stem}{s}") for s in (".glb", "_studio_pbr.png", "_hero.png", "_qa.json")]
    res = subprocess.run(
        [
            b_bin, "--background", "--python", BLENDER_BRIDGE, "--",
            "exec-bpy", "--script", args.script, "--out-glb", glb, "--out-render", hero_png,
            "--preset", args.preset, "--lighting", args.lighting, "--engine", args.engine,
        ],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        sys.stderr.write(f"Blender exec-bpy failed:\n{res.stderr}\n{res.stdout}\n")
        sys.exit(res.returncode)
    print(json.dumps(render_pipeline(input_path=glb, out_png=studio, mode="sheet", preset="draft", json_out=qa_json, stem=args.stem), indent=2))


def run_doctor():
    report: Dict[str, Any] = {"python": sys.version.split()[0], "checks": {}}

    def ver_cmd(bin_path: Optional[str], flag: str = "--version"):
        if not bin_path:
            return {"ok": False, "detail": "not found"}
        try:
            out = subprocess.check_output([bin_path, flag], stderr=subprocess.STDOUT, text=True, timeout=10)
            return {"ok": True, "path": bin_path, "version": out.splitlines()[0].strip()}
        except Exception as exc:
            return {"ok": False, "path": bin_path, "detail": str(exc)}

    def pkg_version(mod, dist_name: str):
        if mod is None:
            return {"ok": False, "version": None}
        ver = getattr(mod, "__version__", None)
        if not ver:
            try:
                import importlib.metadata as _im
                ver = _im.version(dist_name)
            except Exception:
                ver = "installed"
        return {"ok": True, "version": str(ver)}

    report["checks"]["g++"] = ver_cmd(shutil.which("g++") or shutil.which("clang++"))
    report["checks"]["numpy"] = pkg_version(np, "numpy")
    report["checks"]["Pillow"] = pkg_version(Image, "Pillow")
    report["checks"]["manifold3d"] = pkg_version(_m3d, "manifold3d")
    report["checks"]["trimesh"] = pkg_version(_trimesh, "trimesh")
    def opt_pkg(name: str):
        try:
            mod = __import__(name)
            return pkg_version(mod, name)
        except Exception:
            return {"ok": False, "version": None}
    report["checks"]["networkx_optional_3mf"] = opt_pkg("networkx")
    report["checks"]["lxml_optional_3mf"] = opt_pkg("lxml")
    report["checks"]["ffmpeg_optional_video"] = ver_cmd(shutil.which("ffmpeg"), "-version")
    report["checks"]["rt_binary_cached"] = {"ok": os.path.exists(RT_BIN), "path": RT_BIN}
    report["checks"]["cloth_binary_cached"] = {"ok": os.path.exists(CLOTH_BIN), "path": CLOTH_BIN}
    report["checks"]["blender_optional"] = ver_cmd(find_blender())

    core_ok = (
        report["checks"]["g++"]["ok"]
        and report["checks"]["numpy"]["ok"]
        and report["checks"]["Pillow"]["ok"]
    )
    cad_ok = (
        core_ok
        and report["checks"]["manifold3d"]["ok"]
        and report["checks"]["trimesh"]["ok"]
    )
    report["tier1_render_ready"] = core_ok
    report["tier1_render_and_cloth_ready"] = core_ok
    report["tier1_cad_ready"] = cad_ok
    report["tier1_3mf_ready"] = (
        cad_ok
        and report["checks"]["networkx_optional_3mf"]["ok"]
        and report["checks"]["lxml_optional_3mf"]["ok"]
    )
    report["tier1_video_ready"] = core_ok and report["checks"]["ffmpeg_optional_video"]["ok"]
    report["tier2_blender_ready"] = core_ok and report["checks"]["blender_optional"]["ok"]
    print(json.dumps(report, indent=2))
    sys.exit(0 if cad_ok else 1)


def _add_render_flags(p: argparse.ArgumentParser):
    p.add_argument("--mode", choices=["sheet", "hero", "turnaround", "classic"], default="sheet")
    p.add_argument("--preset", choices=["raster", "instant", "draft", "studio", "hero"], default="studio")
    p.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "rim_dramatic"], default="studio_soft")
    p.add_argument("--hdr", default=None, help="Optional Radiance .hdr environment map")
    p.add_argument("--camera", default=None, help="Camera azimuth,elevation in degrees (e.g. 38,26)")
    p.add_argument("--focal", type=float, default=50.0, help="Physical camera focal length in mm (36mm sensor)")
    p.add_argument("--dof", type=float, default=0.0, help="Aperture f-stop (0=pinhole, e.g. 2.8=shallow DoF)")
    p.add_argument("--clip-plane", default=None, help="Live cutaway plane e.g. x=mid, y=0.05, z-=0.0")
    p.add_argument("--diag-mode", choices=["hybrid", "normals", "partid", "wire"], default="hybrid")
    p.add_argument("--spp", type=int, default=None)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--width", type=int, default=None, help="Hero output width in px (up to 3840)")
    p.add_argument("--height", type=int, default=None, help="Hero output height in px (up to 2160)")
    p.add_argument("--hero-out", default=None, help="Optional clean standalone hero PNG output")
    p.add_argument("--turnaround-out", default=None, help="Optional 4-angle turnaround PNG output")
    p.add_argument("--json-out", default=None, help="Write Spatial Truth & QA JSON report")
    p.add_argument("--backend", choices=["auto", "cpp", "blender"], default="cpp")
    p.add_argument("--engine", choices=["cycles", "eevee", "workbench"], default="cycles")
    p.add_argument("--shadow-catcher", action="store_true", help="Render hero mode with transparent RGBA shadow-catcher floor")
    p.add_argument("--keep-studio-lights", action="store_true", help="Keep default studio softboxes active alongside --hdr")
    p.add_argument("--no-adaptive", action="store_true", help="Disable variance-guided adaptive sampling")
    p.add_argument("--bevel-radius", type=float, default=0.0, help="Optical ray-traced CAD edge bevel radius (normalized, e.g. 0.004)")
    p.add_argument("--aniso", type=float, default=0.25, help="Brushed metal GGX anisotropy [0..0.95]")
    p.add_argument("--fail-on-qa", action="store_true", help="Exit non-zero if any E_* QA gate fails")


def _simulate_cloth_cpp(spec: Dict[str, Any], spec_path: str, out_input_path: str, stats_path: str) -> Dict[str, Any]:
    """Run C++17 XPBD cloth simulator and emit cloth GLB or .scene.json preserving full collider PBR/glass."""
    cloth_bin = ensure_cloth_sim()
    with tempfile.TemporaryDirectory(prefix="blend_it_cloth_anim_") as td:
        clth_out = os.path.join(td, "cloth.clth")
        cmd = [
            cloth_bin, "--out", clth_out, "--stats-out", stats_path,
            "--preset", str(spec.get("preset", "cotton")),
            "--width", str(spec.get("width_m", 0.26)),
            "--depth", str(spec.get("depth_m", spec.get("width_m", 0.26))),
            "--nx", str(spec.get("nx", spec.get("subdivisions", 34))),
            "--ny", str(spec.get("ny", spec.get("subdivisions", 34))),
            "--plane", str(spec.get("plane", "xz")),
            "--pin", str(spec.get("pin", "none")),
            "--steps", str(spec.get("steps", 110)),
            "--substeps", str(spec.get("substeps", 8)),
            "--thickness", str(spec.get("thickness_m", 0.0025)),
            "--self-collide", "1" if spec.get("self_collision", True) else "0",
        ]
        if "wind" in spec:
            w = spec["wind"]
            cmd += ["--wind", f"{w[0]},{w[1]},{w[2]}"]
        c_glb = spec.get("collider_glb")
        if c_glb:
            if not os.path.isabs(c_glb):
                c_glb = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(spec_path)), c_glb))
            c_scene = parse_glb_scene(c_glb)
            c_bin = os.path.join(td, "collider.a3dm")
            write_a3dm_v2(c_scene, c_bin)
            cmd += ["--collider", c_bin]
            if c_scene["parts"]:
                all_min = np.min([p["bbox_min"] for p in c_scene["parts"]], axis=0)
                all_max = np.max([p["bbox_max"] for p in c_scene["parts"]], axis=0)
                cmd += [
                    "--center", f"{float(spec.get('center_x', 0.5 * (all_min[0] + all_max[0])))},{float(spec.get('center_z', 0.5 * (all_min[2] + all_max[2])))}",
                    "--height", str(float(spec.get("height_m", all_max[1] + 0.025))),
                    "--floor-y", str(float(all_min[1])),
                ]
        else:
            cmd += ["--height", str(spec.get("height_m", 0.16))]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Tier 1 cloth_sim failed:\n{res.stderr}")
        c_pos, c_nrm, c_uvs, c_tri = _read_clth_v1(clth_out)
        fmat = dict(FABRIC_VISUAL_PRESETS.get(spec.get("preset", "cotton"), FABRIC_VISUAL_PRESETS["cotton"]))
        if isinstance(spec.get("material"), dict):
            fmat.update(spec["material"])
        fmat["doubleSided"] = True
        cloth_glb = out_input_path if not c_glb else out_input_path.replace(".scene.json", "_cloth.glb")
        _export_meshes_to_glb(
            [{"name": spec.get("name", "draped_cloth"), "pos": c_pos, "nrm": c_nrm, "uvs": c_uvs, "tri": c_tri, "material": fmat}],
            cloth_glb,
        )
        if c_glb:
            scene_manifest = {
                "assets": [
                    {"name": "collider", "path": c_glb, "translate": [0.0, 0.0, 0.0], "snap_to_floor": False},
                    {"name": spec.get("name", "draped_cloth"), "path": cloth_glb, "translate": [0.0, 0.0, 0.0], "snap_to_floor": False},
                ]
            }
            with open(out_input_path, "w", encoding="utf-8") as sf:
                json.dump(scene_manifest, sf)
        with open(stats_path, "r", encoding="utf-8") as sf:
            return json.load(sf)


def _load_font(size_px: int, bold: bool = False):
    from PIL import ImageFont
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_title_card_png(out_png: str, width: int, height: int, kicker: str, title: str, subtitle: str, bullets: Optional[List[str]] = None):
    from PIL import Image, ImageDraw
    # Subtle dark radial vignette studio card
    y, x = np.ogrid[:height, :width]
    cx, cy = width * 0.5, height * 0.48
    dist = np.sqrt(((x - cx) / (width * 0.65)) ** 2 + ((y - cy) / (height * 0.65)) ** 2)
    v = np.clip(1.0 - 0.55 * dist, 0.25, 1.0)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(14 * v + 4, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(16 * v + 5, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(22 * v + 7, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    dr = ImageDraw.Draw(img)
    s = height / 1080.0
    f_kick = _load_font(max(14, int(24 * s)), bold=True)
    f_title = _load_font(max(24, int(68 * s)), bold=True)
    f_sub = _load_font(max(16, int(30 * s)), bold=False)
    f_bul = _load_font(max(14, int(24 * s)), bold=False)

    cy_pos = int(height * (0.34 if bullets else 0.40))
    if kicker:
        bb = dr.textbbox((0, 0), kicker, font=f_kick)
        dr.text(((width - (bb[2] - bb[0])) // 2, cy_pos - int(58 * s)), kicker, fill=(80, 220, 155), font=f_kick)
    if title:
        bb = dr.textbbox((0, 0), title, font=f_title)
        dr.text(((width - (bb[2] - bb[0])) // 2, cy_pos), title, fill=(244, 246, 250), font=f_title)
    # Thin accent rule
    rw = int(140 * s)
    ry = cy_pos + int(94 * s)
    dr.rectangle([width // 2 - rw // 2, ry, width // 2 + rw // 2, ry + max(2, int(3 * s))], fill=(218, 174, 82))
    if subtitle:
        bb = dr.textbbox((0, 0), subtitle, font=f_sub)
        dr.text(((width - (bb[2] - bb[0])) // 2, ry + int(28 * s)), subtitle, fill=(176, 184, 198), font=f_sub)
    if bullets:
        by = ry + int(96 * s)
        for line in bullets:
            bb = dr.textbbox((0, 0), line, font=f_bul)
            dr.text(((width - (bb[2] - bb[0])) // 2, by), line, fill=(205, 212, 224), font=f_bul)
            by += int(42 * s)
    img.save(out_png)


def _burn_lower_third_png(in_png: str, out_png: str, title: str, subtitle: str, badge: str = ""):
    from PIL import Image, ImageDraw
    img = Image.open(in_png).convert("RGBA")
    w, h = img.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    s = h / 1080.0
    pad_x, pad_y = int(48 * s), int(40 * s)
    bar_w, bar_h = int(5 * s), int(76 * s)
    y0 = h - pad_y - bar_h
    # Translucent dark glass pill behind lower-third
    pill_w = min(w - 2 * pad_x, int(780 * s))
    dr.rounded_rectangle([pad_x - int(18 * s), y0 - int(14 * s), pad_x + pill_w, h - pad_y + int(14 * s)],
                         radius=int(12 * s), fill=(10, 12, 16, 165))
    dr.rectangle([pad_x, y0, pad_x + max(3, bar_w), y0 + bar_h], fill=(218, 174, 82, 255))
    f_t = _load_font(max(14, int(32 * s)), bold=True)
    f_s = _load_font(max(12, int(21 * s)), bold=False)
    dr.text((pad_x + int(22 * s), y0 + int(2 * s)), title, fill=(245, 247, 250, 255), font=f_t)
    if subtitle:
        dr.text((pad_x + int(22 * s), y0 + int(44 * s)), subtitle, fill=(185, 194, 208, 240), font=f_s)
    if badge:
        f_b = _load_font(max(11, int(18 * s)), bold=True)
        bb = dr.textbbox((0, 0), badge, font=f_b)
        bw = (bb[2] - bb[0]) + int(28 * s)
        bh = (bb[3] - bb[1]) + int(16 * s)
        bx0 = w - pad_x - bw
        by0 = pad_y
        dr.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=int(8 * s), fill=(12, 15, 20, 175))
        dr.text((bx0 + int(14 * s), by0 + int(6 * s)), badge, fill=(92, 232, 162, 255), font=f_b)
    Image.alpha_composite(img, ov).convert("RGB").save(out_png)


def _gen_ambient_wav(out_wav: str, duration_s: float, sr: int = 44100):
    """Synthesize a clean, warm, copyright-free studio ambient pad (D minor 9th slow swell)."""
    import wave
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    # Warm harmonic chord: D2, A2, F3, A3, C4, E4 with slow breathing LFOs
    freqs = [(73.42, 0.24, 0.08), (110.00, 0.20, 0.11), (174.61, 0.15, 0.14),
             (220.00, 0.12, 0.17), (261.63, 0.08, 0.21), (329.63, 0.06, 0.25)]
    sig = np.zeros(n, dtype=np.float64)
    for f, amp, lfo in freqs:
        env = 0.65 + 0.35 * np.sin(2.0 * math.pi * lfo * t)
        sig += amp * env * np.sin(2.0 * math.pi * f * t)
    # Soft fade-in (2.0s) and fade-out (2.5s)
    fi = min(n, int(2.0 * sr))
    fo = min(n, int(2.5 * sr))
    sig[:fi] *= np.linspace(0.0, 1.0, fi)
    sig[-fo:] *= np.linspace(1.0, 0.0, fo)
    sig = np.clip(sig * 0.28, -0.95, 0.95)
    pcm = (sig * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _render_shot_clip(
    inp: str, out_mp4: str, frames: int, fps: int, width: Optional[int], height: Optional[int], size: Optional[int],
    spp: Optional[int], preset: str, lighting: str, hdr: Optional[str], dof: float,
    az_start: float, az_end: float, el_start: float, el_end: float, focal_start: float, focal_end: float,
    clip_axis: Optional[str] = None, clip_start: float = 0.06, clip_end: float = 0.0,
    clip_t0: float = 0.25, clip_t1: float = 0.80, clip_plane: Optional[str] = None,
    reverse: bool = False, interp_fps: Optional[int] = None, upscale: Optional[str] = None,
    crf: int = 18, title: str = "", subtitle: str = "", badge: str = "",
    keep_keyframes: Optional[str] = None,
) -> Dict[str, Any]:
    import inspect
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` not found on PATH; required for MP4 encoding.")
    inp = os.path.abspath(inp)
    out_mp4 = os.path.abspath(out_mp4)
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    n_frames = max(2, int(frames))
    fps = max(1, int(fps))
    ext = os.path.splitext(inp)[1].lower()
    is_py = inp.endswith(".blendit.py") or ext == ".py"
    is_cloth = inp.endswith(".cloth.json")

    tmp_root = tempfile.mkdtemp(prefix="blend_it_anim_")
    frames_dir = os.path.join(tmp_root, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    build_fn = None
    takes_t = False
    static_glb = inp
    if is_py:
        import importlib.util
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import cad_kernel
        spec = importlib.util.spec_from_file_location("_blendit_anim_mod", inp)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        build_fn = getattr(mod, "build", None)
        if not callable(build_fn):
            raise RuntimeError(f"Script {inp} must define `def build(cad):` or `def build(cad, t):`.")
        sig = inspect.signature(build_fn)
        takes_t = len(sig.parameters) >= 2
        if not takes_t:
            cad = cad_kernel.BlendItCAD()
            build_fn(cad)
            static_glb = os.path.join(tmp_root, "static.glb")
            cad.export_glb(static_glb)

    cloth_spec = None
    if is_cloth:
        with open(inp, "r", encoding="utf-8") as cf:
            cloth_spec = json.load(cf)

    t0_all = time.perf_counter()
    is_static_geom = (not is_cloth) and (not (is_py and takes_t))
    used_batch_pipe = False
    raw_mp4 = os.path.join(tmp_root, "raw_shot.mp4") if (title or badge) else out_mp4

    vfilters: List[str] = []
    out_fps = fps
    if interp_fps and interp_fps > fps:
        vfilters.append(f"minterpolate=fps={interp_fps}:mi_mode=blend")
        out_fps = interp_fps
    if upscale:
        uw, uh = (int(v) for v in upscale.lower().split("x", 1))
        vfilters.append(f"scale={uw}:{uh}:flags=lanczos")
        vfilters.append("unsharp=5:5:0.45:3:3:0.0")
    vfilters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")

    if is_static_geom and not keep_keyframes:
        # Fast path: build A3DM & BVH4 ONCE, stream raw RGB24 directly into ffmpeg (zero per-frame Python/PNG overhead)
        scene_static, _ = load_scene_input(static_glb)
        mbin_static = os.path.join(tmp_root, "static_anim.a3dm")
        write_a3dm_v2(scene_static, mbin_static)
        rt_bin = ensure_raytracer()
        tile_sz = size if size is not None else (320 if preset == "draft" else (960 if preset == "hero" else 640))
        fw = width if width is not None else tile_sz
        fh = height if height is not None else tile_sz
        batch_txt = os.path.join(tmp_root, "batch_frames.txt")
        with open(batch_txt, "w", encoding="utf-8") as bf:
            for i in range(n_frames):
                u = i / float(n_frames - 1)
                az = az_start + (az_end - az_start) * u
                el = el_start + (el_end - el_start) * u
                focal = focal_start + (focal_end - focal_start) * u
                clip_str = clip_plane or "-"
                if clip_axis:
                    if u < clip_t0:
                        clip_val = clip_start
                    elif u > clip_t1:
                        clip_val = clip_end
                    else:
                        cu = (u - clip_t0) / max(1e-6, clip_t1 - clip_t0)
                        cu = cu * cu * (3.0 - 2.0 * cu)
                        clip_val = clip_start + (clip_end - clip_start) * cu
                    clip_str = f"{clip_axis}={clip_val:.5f}"
                bf.write(f"{az:.4f} {el:.4f} {focal:.4f} {dof:.4f} {clip_str} -\n")

        rt_cmd = [
            rt_bin, mbin_static, "-",
            "--mode", "hero", "--preset", preset, "--lighting", lighting,
            "--width", str(fw), "--height", str(fh),
            "--batch-frames", batch_txt, "--raw-stdout",
        ]
        if hdr:
            rt_cmd += ["--hdr", hdr]
        if spp is not None:
            rt_cmd += ["--spp", str(spp)]

        ff_cmd = [
            ffmpeg_bin, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{fw}x{fh}", "-r", str(fps), "-i", "pipe:0",
            "-vf", ",".join(vfilters), "-r", str(out_fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
            "-movflags", "+faststart", raw_mp4,
        ]
        p_rt = subprocess.Popen(rt_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p_ff = subprocess.Popen(ff_cmd, stdin=p_rt.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert p_rt.stdout is not None
        p_rt.stdout.close()
        _, ff_err = p_ff.communicate()
        _, rt_err = p_rt.communicate()
        if p_rt.returncode != 0:
            raise RuntimeError(f"aether3d_rt batch stream failed: {rt_err.decode('utf-8', 'ignore')[-600:]}")
        if p_ff.returncode != 0:
            raise RuntimeError(f"ffmpeg stream encoding failed: {ff_err.decode('utf-8', 'ignore')[-600:]}")
        used_batch_pipe = True

    if not used_batch_pipe:
      for i in range(n_frames):
        u = i / float(n_frames - 1)
        t_sim = (1.0 - u) if reverse else u
        az = az_start + (az_end - az_start) * u
        el = el_start + (el_end - el_start) * u
        focal = focal_start + (focal_end - focal_start) * u
        cam_str = f"{az:.3f},{el:.3f}"

        clip_str = clip_plane
        if clip_axis:
            if u < clip_t0:
                clip_val = clip_start
            elif u > clip_t1:
                clip_val = clip_end
            else:
                cu = (u - clip_t0) / max(1e-6, clip_t1 - clip_t0)
                cu = cu * cu * (3.0 - 2.0 * cu)
                clip_val = clip_start + (clip_end - clip_start) * cu
            clip_str = f"{clip_axis}={clip_val:.5f}"

        frame_input = static_glb
        if is_py and takes_t:
            cad = cad_kernel.BlendItCAD()
            build_fn(cad, t_sim)
            frame_input = os.path.join(tmp_root, f"geom_{i:04d}.glb")
            cad.export_glb(frame_input)
        elif is_cloth:
            fspec = dict(cloth_spec)
            total_steps = int(cloth_spec.get("steps", 80))
            fspec["steps"] = max(1, int(round(total_steps * t_sim)))
            if "collider_glb" in fspec and not os.path.isabs(fspec["collider_glb"]):
                fspec["collider_glb"] = os.path.normpath(os.path.join(os.path.dirname(inp), fspec["collider_glb"]))
            fspec_path = os.path.join(tmp_root, f"cloth_{i:04d}.cloth.json")
            with open(fspec_path, "w", encoding="utf-8") as ff:
                json.dump(fspec, ff)
            frame_input = os.path.join(tmp_root, f"cloth_{i:04d}.scene.json" if fspec.get("collider_glb") else f"cloth_{i:04d}.glb")
            _simulate_cloth_cpp(fspec, fspec_path, frame_input, os.path.join(tmp_root, f"cloth_{i:04d}_stats.json"))

        out_png = os.path.join(frames_dir, f"frame_{i:04d}.png")
        render_pipeline(
            input_path=frame_input, out_png=out_png, mode="hero", preset=preset,
            lighting=lighting, hdr=hdr, camera=cam_str, focal=focal, dof=dof,
            clip_plane=clip_str, spp=spp, size=size, width=width, height=height,
            backend="cpp", fail_on_qa=False,
        )

    if not used_batch_pipe:
        cmd = [
            ffmpeg_bin, "-y", "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%04d.png"),
            "-vf", ",".join(vfilters),
            "-r", str(out_fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
            "-movflags", "+faststart", raw_mp4,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg encoding failed: {res.stderr[-600:]}")

    # Optional crisp Pillow lower-third overlay composited as transparent PNG via ffmpeg
    if title or badge:
        # Determine output resolution
        if upscale:
            ow, oh = (int(v) for v in upscale.lower().split("x", 1))
        else:
            from PIL import Image
            with Image.open(os.path.join(frames_dir, "frame_0000.png")) as im0:
                ow, oh = im0.size
        ov_png = os.path.join(tmp_root, "hud.png")
        from PIL import Image
        Image.new("RGBA", (ow, oh), (0, 0, 0, 0)).save(ov_png)
        # Render overlay directly onto transparent RGBA
        blank_rgb = os.path.join(tmp_root, "blank_hud.png")
        from PIL import ImageDraw
        ov = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        s = oh / 1080.0
        pad_x, pad_y = int(48 * s), int(40 * s)
        bar_w, bar_h = max(3, int(5 * s)), int(76 * s)
        y0 = oh - pad_y - bar_h
        if title:
            pill_w = min(ow - 2 * pad_x, int(820 * s))
            dr.rounded_rectangle([pad_x - int(18 * s), y0 - int(14 * s), pad_x + pill_w, oh - pad_y + int(14 * s)],
                                 radius=int(12 * s), fill=(10, 12, 16, 175))
            dr.rectangle([pad_x, y0, pad_x + bar_w, y0 + bar_h], fill=(218, 174, 82, 255))
            dr.text((pad_x + int(22 * s), y0 + int(2 * s)), title, fill=(245, 247, 250, 255), font=_load_font(max(14, int(32 * s)), bold=True))
            if subtitle:
                dr.text((pad_x + int(22 * s), y0 + int(44 * s)), subtitle, fill=(185, 194, 208, 240), font=_load_font(max(12, int(21 * s)), bold=False))
        if badge:
            f_b = _load_font(max(11, int(18 * s)), bold=True)
            bb = dr.textbbox((0, 0), badge, font=f_b)
            bw = (bb[2] - bb[0]) + int(28 * s)
            bh = (bb[3] - bb[1]) + int(16 * s)
            bx0, by0 = ow - pad_x - bw, pad_y
            dr.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=int(8 * s), fill=(12, 15, 20, 185))
            dr.text((bx0 + int(14 * s), by0 + int(6 * s)), badge, fill=(92, 232, 162, 255), font=f_b)
        ov.save(ov_png)
        cmd_ov = [
            ffmpeg_bin, "-y", "-i", raw_mp4, "-i", ov_png,
            "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
            "-movflags", "+faststart", out_mp4,
        ]
        res2 = subprocess.run(cmd_ov, capture_output=True, text=True)
        if res2.returncode != 0:
            raise RuntimeError(f"ffmpeg HUD overlay failed: {res2.stderr[-600:]}")

    if keep_keyframes:
        os.makedirs(keep_keyframes, exist_ok=True)
        for idx in sorted({0, n_frames // 3, (2 * n_frames) // 3, n_frames - 1}):
            shutil.copy2(os.path.join(frames_dir, f"frame_{idx:04d}.png"),
                         os.path.join(keep_keyframes, f"kf_{idx:04d}.png"))

    shutil.rmtree(tmp_root, ignore_errors=True)
    return {
        "out_mp4": out_mp4,
        "bytes": os.path.getsize(out_mp4),
        "frames_rendered": n_frames,
        "source_fps": fps,
        "output_fps": out_fps,
        "duration_s": round(n_frames / float(fps), 2),
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }


def run_animate(args):
    res = _render_shot_clip(
        inp=args.input, out_mp4=args.out_mp4, frames=args.frames, fps=args.fps,
        width=args.width, height=args.height, size=args.size, spp=args.spp,
        preset=args.preset, lighting=args.lighting, hdr=args.hdr, dof=args.dof,
        az_start=args.az_start, az_end=args.az_end, el_start=args.el_start, el_end=args.el_end,
        focal_start=args.focal_start, focal_end=args.focal_end,
        clip_axis=args.clip_axis, clip_start=args.clip_start, clip_end=args.clip_end,
        clip_t0=args.clip_t0, clip_t1=args.clip_t1, clip_plane=args.clip_plane,
        reverse=args.reverse, interp_fps=args.interp_fps, upscale=args.upscale,
        crf=args.crf, title=args.title or "", subtitle=args.subtitle or "", badge=args.badge or "",
        keep_keyframes=args.keep_keyframes,
    )
    print(json.dumps(res, indent=2))


def run_reel(args):
    """Multi-shot 1080p/4K storyboard composer with crossfades, title cards, HUD overlays & ambient audio."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` not found on PATH; required for `reel`.")
    with open(args.storyboard, "r", encoding="utf-8") as f:
        sb = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(args.storyboard))
    out_mp4 = os.path.abspath(args.out_mp4)
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    out_w = int(sb.get("output_width", 1920))
    out_h = int(sb.get("output_height", 1080))
    out_fps = int(sb.get("output_fps", 24))
    xfade_s = float(sb.get("crossfade_s", 0.6))
    crf = int(sb.get("crf", 18))

    t0 = time.perf_counter()
    tmp_root = tempfile.mkdtemp(prefix="blend_it_reel_")
    shot_clips: List[Tuple[str, float]] = []

    for idx, sh in enumerate(sb.get("shots", [])):
        clip_mp4 = os.path.join(tmp_root, f"shot_{idx:02d}.mp4")
        stype = sh.get("type", "render")
        if stype == "title_card":
            dur = float(sh.get("duration_s", 3.5))
            card_png = os.path.join(tmp_root, f"card_{idx:02d}.png")
            _render_title_card_png(
                card_png, out_w, out_h,
                kicker=sh.get("kicker", ""), title=sh.get("title", ""),
                subtitle=sh.get("subtitle", ""), bullets=sh.get("bullets"),
            )
            cmd = [
                ffmpeg_bin, "-y", "-loop", "1", "-t", f"{dur:.3f}", "-i", card_png,
                "-r", str(out_fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                clip_mp4,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Title card ffmpeg failed: {res.stderr[-400:]}")
            shot_clips.append((clip_mp4, dur))
        else:
            inp = sh["input"]
            if not os.path.isabs(inp):
                inp = os.path.normpath(os.path.join(base_dir, inp))
            frames = int(sh.get("frames", 28))
            src_fps = int(sh.get("source_fps", 6))
            info = _render_shot_clip(
                inp=inp, out_mp4=clip_mp4, frames=frames, fps=src_fps,
                width=sh.get("render_width", sb.get("render_width", 854)),
                height=sh.get("render_height", sb.get("render_height", 480)),
                size=None, spp=int(sh.get("spp", sb.get("spp", 10))),
                preset=sh.get("preset", "studio"), lighting=sh.get("lighting", "studio_dark"),
                hdr=sh.get("hdr"), dof=float(sh.get("dof", 0.0)),
                az_start=float(sh.get("az_start", 20.0)), az_end=float(sh.get("az_end", 120.0)),
                el_start=float(sh.get("el_start", 22.0)), el_end=float(sh.get("el_end", 28.0)),
                focal_start=float(sh.get("focal_start", 50.0)), focal_end=float(sh.get("focal_end", 50.0)),
                clip_axis=sh.get("clip_axis"), clip_start=float(sh.get("clip_start", 0.06)),
                clip_end=float(sh.get("clip_end", 0.0)), clip_t0=float(sh.get("clip_t0", 0.20)),
                clip_t1=float(sh.get("clip_t1", 0.85)), clip_plane=sh.get("clip_plane"),
                reverse=bool(sh.get("reverse", False)), interp_fps=out_fps,
                upscale=f"{out_w}x{out_h}", crf=crf,
                title=sh.get("title", ""), subtitle=sh.get("subtitle", ""), badge=sh.get("badge", ""),
                keep_keyframes=sh.get("keep_keyframes"),
            )
            shot_clips.append((clip_mp4, info["duration_s"]))

    if not shot_clips:
        raise RuntimeError("Storyboard has no shots.")

    # Stitch with smooth xfade crossfades
    stitched_mp4 = os.path.join(tmp_root, "stitched.mp4")
    if len(shot_clips) == 1:
        shutil.copy2(shot_clips[0][0], stitched_mp4)
        total_dur = shot_clips[0][1]
    else:
        cmd = [ffmpeg_bin, "-y"]
        for cp, _ in shot_clips:
            cmd += ["-i", cp]
        fc_parts = []
        # Normalize timebases
        for i in range(len(shot_clips)):
            fc_parts.append(f"[{i}:v]fps={out_fps},settb=AVTB,format=yuv420p[v{i}]")
        cur_label = "[v0]"
        cur_dur = shot_clips[0][1]
        for i in range(1, len(shot_clips)):
            off = max(0.0, cur_dur - xfade_s)
            nxt = f"[xf{i}]" if i < len(shot_clips) - 1 else "[vout]"
            fc_parts.append(f"{cur_label}[v{i}]xfade=transition=fade:duration={xfade_s:.3f}:offset={off:.3f}{nxt}")
            cur_label = nxt
            cur_dur = off + shot_clips[i][1]
        total_dur = cur_dur
        cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[vout]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", stitched_mp4]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Reel xfade failed: {res.stderr[-600:]}")

    # Mix optional procedural ambient audio pad
    if sb.get("ambient_audio", True):
        wav_path = os.path.join(tmp_root, "ambient.wav")
        _gen_ambient_wav(wav_path, total_dur + 0.5)
        cmd_a = [
            ffmpeg_bin, "-y", "-i", stitched_mp4, "-i", wav_path,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", out_mp4,
        ]
        res_a = subprocess.run(cmd_a, capture_output=True, text=True)
        if res_a.returncode != 0:
            raise RuntimeError(f"Audio mux failed: {res_a.stderr[-400:]}")
    else:
        shutil.copy2(stitched_mp4, out_mp4)

    shutil.rmtree(tmp_root, ignore_errors=True)
    print(json.dumps({
        "out_mp4": out_mp4,
        "bytes": os.path.getsize(out_mp4),
        "resolution": f"{out_w}x{out_h}",
        "fps": out_fps,
        "shots": len(shot_clips),
        "duration_s": round(total_dur, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))

def main():
    ap = argparse.ArgumentParser(description="Blend It v4.0 Standalone — AI-First 3D CAD, XPBD Cloth, Spatial QA & Studio Path Tracer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check compiler, Python CAD deps (manifold3d/trimesh/numpy/Pillow), cloth sim, and optional Blender")
    p_doc.set_defaults(func=lambda _a: run_doctor())

    p_build = sub.add_parser("build", help="Run standalone .blendit.py CAD script, export formats, blueprint SVG, render & run Spatial QA")
    p_build.add_argument("script", help="Path to .blendit.py script defining build(cad)")
    p_build.add_argument("--out-dir", required=True)
    p_build.add_argument("--stem", default="model")
    p_build.add_argument("--formats", default="glb", help="Comma-separated export formats (glb,stl,3mf,obj)")
    _add_render_flags(p_build)
    p_build.set_defaults(func=run_build)

    p_cloth = sub.add_parser("cloth", help="Simulate XPBD cloth draping (.cloth.json) via C++17 Tier 1 or Blender Tier 2")
    p_cloth.add_argument("spec", help="Path to .cloth.json specification")
    p_cloth.add_argument("--out-dir", required=True)
    p_cloth.add_argument("--stem", default="cloth_drape")
    _add_render_flags(p_cloth)
    p_cloth.set_defaults(func=run_cloth)

    p_ren = sub.add_parser("render", help="Path-trace any .glb or .scene.json into AI inspection sheet / hero PNG")
    p_ren.add_argument("input", help="Path to .glb or .scene.json")
    p_ren.add_argument("out_png", help="Destination PNG path")
    p_ren.add_argument("--stem", default=None)
    _add_render_flags(p_ren)
    p_ren.set_defaults(func=lambda a: print(json.dumps(render_pipeline(
        input_path=a.input, out_png=a.out_png, mode=a.mode, preset=a.preset,
        lighting=a.lighting, hdr=a.hdr, camera=a.camera, focal=a.focal, dof=a.dof,
        clip_plane=a.clip_plane, diag_mode=a.diag_mode, spp=a.spp, size=a.size, width=a.width, height=a.height,
        hero_out=a.hero_out, turnaround_out=a.turnaround_out, json_out=a.json_out,
        backend=a.backend, stem=a.stem, fail_on_qa=a.fail_on_qa,
        shadow_catcher=a.shadow_catcher, keep_studio_lights=a.keep_studio_lights, no_adaptive=a.no_adaptive,
        bevel_radius=a.bevel_radius, aniso=a.aniso,
    ), indent=2)))

    p_bl = sub.add_parser("model-blender", help="Run declarative SubD/Modifier/GeoNodes/Physics Blender JSON recipe -> .glb + Cycles + QA")
    p_bl.add_argument("recipe", help="Path to .blender.json recipe")
    p_bl.add_argument("--out-dir", required=True)
    p_bl.add_argument("--stem", default="model")
    p_bl.add_argument("--preset", choices=["raster", "instant", "draft", "studio", "hero"], default="studio")
    p_bl.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "rim_dramatic"], default="studio_soft")
    p_bl.add_argument("--engine", choices=["cycles", "eevee", "workbench"], default="cycles")
    p_bl.add_argument("--hero-out", default=None)
    p_bl.add_argument("--out-video", default=None)
    p_bl.add_argument("--json-out", default=None)
    p_bl.add_argument("--fail-on-qa", action="store_true")
    p_bl.set_defaults(func=run_model_blender)

    p_ex = sub.add_parser("exec-bpy", help="Run managed bpy Python script in headless Blender -> .glb + hero render + QA")
    p_ex.add_argument("script", help="Path to .py script using bpy")
    p_ex.add_argument("--out-dir", required=True)
    p_ex.add_argument("--stem", default="bpy_model")
    p_ex.add_argument("--preset", choices=["raster", "instant", "draft", "studio", "hero"], default="studio")
    p_ex.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "rim_dramatic"], default="studio_soft")
    p_ex.add_argument("--engine", choices=["cycles", "eevee", "workbench"], default="cycles")
    p_ex.set_defaults(func=run_exec_bpy)

    p_an = sub.add_parser("animate", help="Render Tier 1 zero-Blender 1080p/4K H.264 MP4 animation")
    p_an.add_argument("input", help="Path to .blendit.py (with build(cad, t)), .cloth.json, .glb, or .scene.json")
    p_an.add_argument("--out-mp4", required=True, help="Output MP4 path")
    p_an.add_argument("--frames", type=int, default=48)
    p_an.add_argument("--fps", type=int, default=20)
    p_an.add_argument("--interp-fps", type=int, default=None, help="Optical-flow target FPS (e.g. 24 or 30)")
    p_an.add_argument("--upscale", default=None, help="Optional Lanczos upscale target e.g. 1920x1080 or 3840x2160")
    p_an.add_argument("--az-start", type=float, default=25.0)
    p_an.add_argument("--az-end", type=float, default=145.0)
    p_an.add_argument("--el-start", type=float, default=22.0)
    p_an.add_argument("--el-end", type=float, default=28.0)
    p_an.add_argument("--focal-start", type=float, default=50.0)
    p_an.add_argument("--focal-end", type=float, default=50.0)
    p_an.add_argument("--clip-axis", choices=["x", "y", "z", "x-", "y-", "z-"], default=None)
    p_an.add_argument("--clip-start", type=float, default=0.06)
    p_an.add_argument("--clip-end", type=float, default=0.0)
    p_an.add_argument("--clip-t0", type=float, default=0.25)
    p_an.add_argument("--clip-t1", type=float, default=0.80)
    p_an.add_argument("--reverse", action="store_true", help="Reverse simulation time t (1 -> 0)")
    p_an.add_argument("--title", default=None, help="Optional lower-third title overlay")
    p_an.add_argument("--subtitle", default=None, help="Optional lower-third subtitle overlay")
    p_an.add_argument("--badge", default=None, help="Optional top-right technical badge")
    p_an.add_argument("--crf", type=int, default=18)
    p_an.add_argument("--keep-keyframes", default=None, help="Optional dir to save 4 keyframe PNGs")
    _add_render_flags(p_an)
    p_an.set_defaults(func=run_animate)

    p_vw = sub.add_parser("view", help="Generate interactive Browser Studio HTML for any .glb or .blendit.py (static or animated)")
    p_vw.add_argument("input", nargs="?", default=None, help="Optional .glb or .blendit.py file to embed")
    p_vw.add_argument("--out", "-o", required=True, help="Output .html path")
    p_vw.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "sunset"], default="studio_soft")
    p_vw.add_argument("--frames", type=int, default=1, help="Sampled frames for animated build(cad, t) scripts")
    p_vw.add_argument("--duration", type=float, default=6.0, help="Playback duration in seconds")
    p_vw.add_argument("--serve", action="store_true", help="Launch local HTTP server for browser preview")
    p_vw.add_argument("--port", type=int, default=8765, help="Port for --serve")
    def _run_view(a):
        from blendit_viewer import build_viewer_html, serve_viewer
        res = build_viewer_html(a.input, a.out, lighting=a.lighting, frames=a.frames, duration=a.duration)
        print(json.dumps(res, indent=2))
        if a.serve:
            serve_viewer(Path(res["viewer_html"]), port=a.port)
    p_vw.set_defaults(func=_run_view)

    p_rl = sub.add_parser("reel", help="Compose a multi-shot 1080p/4K H.264 showcase reel from a JSON storyboard")
    p_rl.add_argument("storyboard", help="Path to .reel.json storyboard")
    p_rl.add_argument("--out-mp4", required=True, help="Output MP4 path")
    p_rl.set_defaults(func=run_reel)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
