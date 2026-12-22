#!/usr/bin/env python3
"""Aether3D Studio v2.1 - Fast Unified Runner (Local Sculta Rust/WASM + Single-Pass C++17 BVH PBR Raytracer)."""

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RT_SRC = os.path.join(SCRIPT_DIR, "aether3d_rt.cpp")
RUNTIME_DIR = os.path.expanduser("~/.aether3d-runtime")
RT_BIN = os.path.join(RUNTIME_DIR, "aether3d_rt")
SCULTA_BIN = os.path.join(RUNTIME_DIR, "node_modules", ".bin", "sculta-3d")


def ensure_raytracer():
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    if not os.path.exists(RT_BIN) or os.path.getmtime(RT_SRC) > os.path.getmtime(RT_BIN):
        subprocess.run(
            ["g++", "-O3", "-march=native", "-ffast-math", "-std=c++17", "-pthread", RT_SRC, "-o", RT_BIN],
            check=True,
        )


def ensure_sculta():
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    if not os.path.exists(SCULTA_BIN):
        env = os.environ.copy()
        cache = os.path.expanduser("~/.npm-cache")
        os.makedirs(cache, exist_ok=True)
        env["npm_config_cache"] = cache
        subprocess.run(
            ["npm", "install", "--prefix", RUNTIME_DIR, "--no-audit", "--no-fund", "sculta-3d"],
            env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    return SCULTA_BIN


def parse_glb_to_mesh_bin(glb_path: str, bin_out: str):
    with open(glb_path, "rb") as f:
        data = f.read()
    magic, ver, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "Not a valid GLB"
    j_len, j_type = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20:20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", data, b_off)
    bin_buf = data[b_off + 8:b_off + 8 + b_len]

    comp_dtype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_acc(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        cnt = acc["count"]
        nc = type_cnt[acc["type"]]
        dt = comp_dtype[acc["componentType"]]
        arr = np.frombuffer(bin_buf, dtype=dt, count=cnt * nc, offset=off)
        return arr.reshape((cnt, nc)) if nc > 1 else arr

    mats = gltf.get("materials", [])
    tris_pack = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            pos = read_acc(attrs["POSITION"]).astype(np.float32)
            nrm = read_acc(attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else None
            idx = read_acc(prim["indices"]).astype(np.int32) if "indices" in prim else np.arange(len(pos), dtype=np.int32)
            idx = idx.reshape((-1, 3))

            col = np.array([0.72, 0.34, 0.22], dtype=np.float32)
            met, rough = 0.05, 0.72
            mi = prim.get("material", None)
            if mi is not None and mi < len(mats):
                pbr = mats[mi].get("pbrMetallicRoughness", {})
                bcf = pbr.get("baseColorFactor", [0.72, 0.34, 0.22, 1.0])
                col = np.array(bcf[:3], dtype=np.float32)
                met = float(pbr.get("metallicFactor", 0.05))
                rough = float(pbr.get("roughnessFactor", 0.72))

            v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
            if nrm is not None:
                n0, n1, n2 = nrm[idx[:, 0]], nrm[idx[:, 1]], nrm[idx[:, 2]]
            else:
                fn = np.cross(v1 - v0, v2 - v0)
                fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
                n0 = n1 = n2 = fn

            c_arr = np.broadcast_to(col, (len(idx), 3))
            m_arr = np.full((len(idx), 1), met, dtype=np.float32)
            r_arr = np.full((len(idx), 1), rough, dtype=np.float32)
            packed = np.hstack([v0, v1, v2, n0, n1, n2, c_arr, m_arr, r_arr]).astype(np.float32)
            tris_pack.append(packed)

    all_tris = np.vstack(tris_pack) if tris_pack else np.zeros((0, 23), dtype=np.float32)
    with open(bin_out, "wb") as f:
        f.write(struct.pack("<I", len(all_tris)))
        f.write(all_tris.tobytes())
    return len(all_tris)


def render_glb_studio(glb_path: str, out_png: str):
    ensure_raytracer()
    with tempfile.TemporaryDirectory(prefix="aether3d_rt_") as td:
        mbin = os.path.join(td, "mesh.bin")
        ppm = os.path.join(td, "strip.ppm")
        n_tris = parse_glb_to_mesh_bin(glb_path, mbin)
        subprocess.run([RT_BIN, mbin, ppm], check=True)
        raw = Image.open(ppm).convert("RGB")

        W, H = raw.size
        PW = W // 4
        canvas = Image.new("RGB", (W, H + 34), (14, 16, 22))
        canvas.paste(raw, (0, 34))
        draw = ImageDraw.Draw(canvas)
        titles = [
            "1. Studio PBR Raytraced (Softbox IBL + AO)",
            "2. World Normals (2x2 SSAA)",
            "3. Topology & Wireframe",
            "4. Studio Clay & Contact Shadow",
        ]
        for i, title in enumerate(titles):
            x = i * PW
            if i > 0:
                draw.line([(x, 0), (x, H + 34)], fill=(32, 38, 50), width=2)
            draw.text((x + 12, 10), title, fill=(230, 236, 246))
        canvas.save(out_png)
        return n_tris


def run_sculta(script_path: str, out_dir: str, stem: str):
    os.makedirs(out_dir, exist_ok=True)
    sculta_bin = ensure_sculta()
    ensure_raytracer()

    glb = os.path.join(out_dir, f"{stem}.glb")
    quad = os.path.join(out_dir, f"{stem}_4view.png")
    svg = os.path.join(out_dir, f"{stem}_blueprint.svg")
    studio = os.path.join(out_dir, f"{stem}_studio_pbr.png")

    t0 = time.perf_counter()
    res = subprocess.run(
        [sculta_bin, "eval", "--strict", "--critique", "--scene",
         "--out", glb, "--render", quad, "--view", "quad", "--draw", svg, script_path],
        capture_output=True, text=True, check=True,
    )
    cad_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    n_tris = render_glb_studio(glb, studio)
    rt_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    print(res.stdout.strip())
    print(json.dumps({
        "cad_ms": cad_ms,
        "raytrace_ms": rt_ms,
        "total_ms": round(cad_ms + rt_ms, 1),
        "tris_rendered": n_tris,
        "outputs": {"glb": glb, "studio_pbr": studio, "quad_view": quad, "blueprint_svg": svg},
    }, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Aether3D Studio v2.1 Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="Evaluate Sculta-Pipe script and raytrace PBR studio strip")
    p_build.add_argument("script", help="Path to .sculta script")
    p_build.add_argument("--out-dir", required=True)
    p_build.add_argument("--stem", default="model")

    p_ren = sub.add_parser("render", help="Raytrace any existing .glb into 4-panel studio PBR strip")
    p_ren.add_argument("glb")
    p_ren.add_argument("out_png")

    args = ap.parse_args()
    if args.cmd == "build":
        run_sculta(args.script, args.out_dir, args.stem)
    else:
        ensure_raytracer()
        t0 = time.perf_counter()
        n = render_glb_studio(args.glb, args.out_png)
        print(f"RENDER_OK {args.out_png} ({round((time.perf_counter()-t0)*1000,1)} ms, {n} tris)")


if __name__ == "__main__":
    main()
