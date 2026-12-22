#!/usr/bin/env python3
"""Blend It v3.0 — Unified Dual-Tier AI-First 3D CAD, Spatial QA & Studio Path Tracing Runner.

Tier 1 (Zero-GPU, zero Blender required):
  - Local cached `sculta-3d` (Rust/WASM exact manifold CSG kernel + blueprints)
  - Hardened GLB 2.0 parser + A3DM v2 packer + Per-Part Spatial Truth JSON
  - Compiled C++17 Monte Carlo Path Tracer + À-Trous Denoiser + AgX + Cutaway

Tier 2 (Optional `--backend blender`):
  - Headless Blender Cycles CPU + OpenImageDenoise + AgX + Bevel Shader + SubD/Modifier DSL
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RT_SRC = os.path.join(SCRIPT_DIR, "aether3d_rt.cpp")
BLENDER_BRIDGE = os.path.join(SCRIPT_DIR, "blender_bridge.py")
RUNTIME_DIR = os.path.expanduser("~/.aether3d-runtime")
RT_BIN = os.path.join(RUNTIME_DIR, "aether3d_rt")
RT_STAMP = os.path.join(RUNTIME_DIR, "aether3d_rt.sha256")
SCULTA_BIN = os.path.join(RUNTIME_DIR, "node_modules", ".bin", "sculta-3d")
SCULTA_PINNED_VERSION = "latest"  # Override via BLEND_IT_SCULTA_VERSION or --upgrade-runtime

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


def ensure_raytracer(force_rebuild: bool = False) -> str:
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    with open(RT_SRC, "rb") as f:
        src_bytes = f.read()

    # Deterministic, IEEE-safe optimization flags (no -ffast-math!)
    base_flags = ["-O3", "-fno-math-errno", "-fno-trapping-math", "-std=c++17", "-pthread"]
    stamp_key = hashlib.sha256(src_bytes + (" ".join(base_flags)).encode("utf-8")).hexdigest()

    if not force_rebuild and os.path.exists(RT_BIN) and os.path.exists(RT_STAMP):
        try:
            with open(RT_STAMP, "r", encoding="utf-8") as f:
                if f.read().strip() == stamp_key:
                    return RT_BIN
        except OSError:
            pass

    gxx = shutil.which("g++") or shutil.which("clang++")
    if not gxx:
        raise RuntimeError("No C++17 compiler (`g++` or `clang++`) found on PATH. Run `doctor` for details.")

    tmp_bin = os.path.join(RUNTIME_DIR, f".aether3d_rt.{os.getpid()}.tmp")
    cmd_native = [gxx] + base_flags + ["-march=native", RT_SRC, "-o", tmp_bin]
    cmd_portable = [gxx] + base_flags + [RT_SRC, "-o", tmp_bin]

    res = subprocess.run(cmd_native, capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run(cmd_portable, capture_output=True, text=True)
    if res.returncode != 0:
        if os.path.exists(tmp_bin):
            os.remove(tmp_bin)
        raise RuntimeError(f"Failed to compile aether3d_rt.cpp:\n{res.stderr}\n{res.stdout}")

    os.replace(tmp_bin, RT_BIN)
    with open(RT_STAMP, "w", encoding="utf-8") as f:
        f.write(stamp_key + "\n")
    return RT_BIN


def ensure_sculta(upgrade: bool = False) -> str:
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    if not upgrade and os.path.exists(SCULTA_BIN):
        return SCULTA_BIN
    npm = shutil.which("npm")
    if not npm:
        raise RuntimeError("`npm` is required to install local `sculta-3d` runtime. Run `doctor` for details.")
    ver = os.environ.get("BLEND_IT_SCULTA_VERSION", SCULTA_PINNED_VERSION)
    pkg = f"sculta-3d@{ver}" if ver else "sculta-3d"
    env = os.environ.copy()
    cache = os.path.expanduser("~/.npm-cache")
    os.makedirs(cache, exist_ok=True)
    env["npm_config_cache"] = cache
    res = subprocess.run(
        [npm, "install", "--prefix", RUNTIME_DIR, "--no-audit", "--no-fund", pkg],
        env=env, capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to install {pkg}:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
    return SCULTA_BIN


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

    # 2. Strict interior containment test (catches coplanar-face overlapping solids & fully nested solids)
    eps = max(float(np.linalg.norm(ov_max - ov_min)) * 1e-4, 1e-6)
    for src_sub, dst_full, dst_min, dst_max in (
        (sub_b, tris_a, min_a, max_a),
        (sub_a, tris_b, min_b, max_b),
    ):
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
        clip = float(rt_metrics.get("specular_clip_pct", 0.0))
        if bf > 0.25:
            errors.append({
                "code": "E_BACKFACE",
                "message": f"Detected {bf:.2f}% inverted back-face pixels on single-sided solids.",
                "fix": "Check winding / negative scale transforms or verify watertightness with `sculta-3d eval --strict`.",
            })
        if cov < 12.0 or cov > 95.0:
            errors.append({
                "code": "E_OUT_OF_FRAME",
                "message": f"Abnormal frame coverage ({cov:.1f}%).",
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

    # Subtle scale bar in bottom-left of Tile 1
    max_dim_mm = max(sz) if sz else 0.0
    if max_dim_mm > 0:
        bar_px = int(PW * 0.16)
        bx0, by0 = 16, top_h + H - 18
        draw.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(235, 240, 248), width=2)
        draw.line([(bx0, by0 - 4), (bx0, by0 + 4)], fill=(235, 240, 248), width=2)
        draw.line([(bx0 + bar_px, by0 - 4), (bx0 + bar_px, by0 + 4)], fill=(235, 240, 248), width=2)
        draw.text((bx0 + bar_px + 8, by0 - 7), f"max {max_dim_mm:.1f} mm", fill=(215, 224, 238), font=f_meta)

    return canvas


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
    hero_out: Optional[str] = None,
    turnaround_out: Optional[str] = None,
    json_out: Optional[str] = None,
    backend: str = "cpp",
    stem: Optional[str] = None,
    fail_on_qa: bool = False,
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
            raw = Image.open(ppm).convert("RGB")
            final_img = _decorate_sheet(raw, mode, stem_label, qa, clip_plane, total_ms)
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
                Image.open(h_ppm).convert("RGB").save(hero_out)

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
    os.makedirs(args.out_dir, exist_ok=True)
    sculta_bin = ensure_sculta(upgrade=args.upgrade_runtime)
    ensure_raytracer()

    glb = os.path.join(args.out_dir, f"{args.stem}.glb")
    quad = os.path.join(args.out_dir, f"{args.stem}_4view.png")
    svg = os.path.join(args.out_dir, f"{args.stem}_blueprint.svg")
    studio = os.path.join(args.out_dir, f"{args.stem}_studio_pbr.png")
    qa_json = args.json_out or os.path.join(args.out_dir, f"{args.stem}_qa.json")
    hero_png = args.hero_out or (os.path.join(args.out_dir, f"{args.stem}_hero.png") if args.preset == "hero" else None)

    t0 = time.perf_counter()
    cmd = [
        sculta_bin, "eval", "--strict", "--critique", "--scene",
        "--out", glb, "--render", quad, "--view", "quad", "--draw", svg, args.script,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write("=== sculta-3d build FAILED ===\n")
        if res.stdout:
            sys.stderr.write("STDOUT:\n" + res.stdout + "\n")
        if res.stderr:
            sys.stderr.write("STDERR:\n" + res.stderr + "\n")
        sys.exit(res.returncode)
    cad_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    outputs: Dict[str, Any] = {
        "glb": glb,
        "studio_pbr": studio,
        "quad_view": quad,
        "blueprint_svg": svg,
        "qa_json": qa_json,
    }
    if hero_png:
        outputs["hero_png"] = hero_png
    if args.turnaround_out:
        outputs["turnaround_png"] = args.turnaround_out

    # Multi-format export forwarding (stl, step, 3mf, obj, usdz, etc.)
    extra_fmts = [f.strip().lstrip(".").lower() for f in args.formats.split(",") if f.strip()]
    extra_fmts = [f for f in extra_fmts if f != "glb"]
    if extra_fmts:
        out_paths = [os.path.join(args.out_dir, f"{args.stem}.{ext}") for ext in extra_fmts]
        conv = subprocess.run(
            [sculta_bin, "convert", glb, "-o", ",".join(out_paths)],
            capture_output=True, text=True,
        )
        if conv.returncode != 0:
            # Fallback: re-eval per format if convert isn't supported for a specific target
            for ext, op in zip(extra_fmts, out_paths):
                r2 = subprocess.run([sculta_bin, "eval", "--strict", "--scene", "--out", op, args.script], capture_output=True, text=True)
                if r2.returncode == 0 and os.path.exists(op):
                    outputs[ext] = op
                else:
                    sys.stderr.write(f"WARNING: Could not export .{ext}: {r2.stderr.strip()}\n")
        else:
            for ext, op in zip(extra_fmts, out_paths):
                if os.path.exists(op):
                    outputs[ext] = op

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
    qa["cad_ms"] = cad_ms
    qa["outputs"] = {k: {"path": v, "bytes": os.path.getsize(v) if os.path.exists(v) else 0} for k, v in outputs.items()}
    with open(qa_json, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2)

    if res.stdout.strip():
        print(res.stdout.strip())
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
        "--preset", args.preset, "--lighting", args.lighting,
    ]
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

    report["checks"]["g++"] = ver_cmd(shutil.which("g++") or shutil.which("clang++"))
    report["checks"]["node"] = ver_cmd(shutil.which("node"))
    report["checks"]["npm"] = ver_cmd(shutil.which("npm"))
    report["checks"]["sculta-3d"] = ver_cmd(SCULTA_BIN if os.path.exists(SCULTA_BIN) else shutil.which("sculta-3d"))
    report["checks"]["blender_optional"] = ver_cmd(find_blender())
    report["checks"]["numpy"] = {"ok": np is not None, "version": getattr(np, "__version__", None)}
    report["checks"]["Pillow"] = {"ok": Image is not None, "version": getattr(Image, "__version__", None)}
    report["checks"]["rt_binary_cached"] = {"ok": os.path.exists(RT_BIN), "path": RT_BIN}

    core_ok = (
        report["checks"]["g++"]["ok"]
        and report["checks"]["numpy"]["ok"]
        and report["checks"]["Pillow"]["ok"]
    )
    report["tier1_render_ready"] = core_ok
    report["tier1_cad_ready"] = core_ok and (report["checks"]["node"]["ok"] or report["checks"]["sculta-3d"]["ok"])
    report["tier2_blender_ready"] = core_ok and report["checks"]["blender_optional"]["ok"]
    print(json.dumps(report, indent=2))
    sys.exit(0 if core_ok else 1)


def _add_render_flags(p: argparse.ArgumentParser):
    p.add_argument("--mode", choices=["sheet", "hero", "turnaround", "classic"], default="sheet")
    p.add_argument("--preset", choices=["draft", "studio", "hero"], default="studio")
    p.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "rim_dramatic"], default="studio_soft")
    p.add_argument("--hdr", default=None, help="Optional Radiance .hdr environment map")
    p.add_argument("--camera", default=None, help="Camera azimuth,elevation in degrees (e.g. 38,26)")
    p.add_argument("--focal", type=float, default=50.0, help="Physical camera focal length in mm (36mm sensor)")
    p.add_argument("--dof", type=float, default=0.0, help="Aperture f-stop (0=pinhole, e.g. 2.8=shallow DoF)")
    p.add_argument("--clip-plane", default=None, help="Live cutaway plane e.g. x=mid, y=0.05, z-=0.0")
    p.add_argument("--diag-mode", choices=["hybrid", "normals", "partid", "wire"], default="hybrid")
    p.add_argument("--spp", type=int, default=None)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--hero-out", default=None, help="Optional clean standalone hero PNG output")
    p.add_argument("--turnaround-out", default=None, help="Optional 4-angle turnaround PNG output")
    p.add_argument("--json-out", default=None, help="Write Spatial Truth & QA JSON report")
    p.add_argument("--backend", choices=["auto", "cpp", "blender"], default="cpp")
    p.add_argument("--fail-on-qa", action="store_true", help="Exit non-zero if any E_* QA gate fails")


def main():
    ap = argparse.ArgumentParser(description="Blend It v3.0 — AI-First 3D CAD, Spatial QA & Studio Path Tracer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check compiler, Python deps, Sculta runtime, and optional Blender")
    p_doc.set_defaults(func=lambda _a: run_doctor())

    p_build = sub.add_parser("build", help="Compile .sculta CAD script, export formats, render & run Spatial QA")
    p_build.add_argument("script", help="Path to .sculta script")
    p_build.add_argument("--out-dir", required=True)
    p_build.add_argument("--stem", default="model")
    p_build.add_argument("--formats", default="glb", help="Comma-separated export formats (e.g. glb,stl,step,3mf)")
    p_build.add_argument("--upgrade-runtime", action="store_true", help="Reinstall/upgrade cached sculta-3d")
    _add_render_flags(p_build)
    p_build.set_defaults(func=run_build)

    p_ren = sub.add_parser("render", help="Path-trace any .glb or .scene.json into AI inspection sheet / hero PNG")
    p_ren.add_argument("input", help="Path to .glb or .scene.json")
    p_ren.add_argument("out_png", help="Destination PNG path")
    p_ren.add_argument("--stem", default=None)
    _add_render_flags(p_ren)
    p_ren.set_defaults(func=lambda a: print(json.dumps(render_pipeline(
        input_path=a.input, out_png=a.out_png, mode=a.mode, preset=a.preset,
        lighting=a.lighting, hdr=a.hdr, camera=a.camera, focal=a.focal, dof=a.dof,
        clip_plane=a.clip_plane, diag_mode=a.diag_mode, spp=a.spp, size=a.size,
        hero_out=a.hero_out, turnaround_out=a.turnaround_out, json_out=a.json_out,
        backend=a.backend, stem=a.stem, fail_on_qa=a.fail_on_qa,
    ), indent=2)))

    p_bl = sub.add_parser("model-blender", help="Run declarative SubD/Modifier Blender JSON recipe -> .glb + Cycles + QA")
    p_bl.add_argument("recipe", help="Path to .blender.json recipe")
    p_bl.add_argument("--out-dir", required=True)
    p_bl.add_argument("--stem", default="model")
    p_bl.add_argument("--preset", choices=["draft", "studio", "hero"], default="studio")
    p_bl.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "rim_dramatic"], default="studio_soft")
    p_bl.add_argument("--hero-out", default=None)
    p_bl.add_argument("--json-out", default=None)
    p_bl.add_argument("--fail-on-qa", action="store_true")
    p_bl.set_defaults(func=run_model_blender)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
