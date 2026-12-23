#!/usr/bin/env python3
"""Blend It v6.0 Persistent Warm Daemon & Zero-Copy In-Memory Engine.

Eliminates Python/NumPy/Manifold3D cold-start overhead and GLB disk round-trips
by keeping CAD kernels and libaether3d_rt.so loaded in RAM.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cad_kernel as ck  # noqa: E402

RUNTIME_DIR = Path(os.environ.get("BLEND_IT_RUNTIME_DIR", "/tmp/blendit_runtime_v6"))
RT_SRC = SCRIPT_DIR / "aether3d_rt.cpp"
RT_SO = RUNTIME_DIR / "libaether3d_rt_v6.so"
RT_SO_STAMP = RUNTIME_DIR / "libaether3d_rt_v6.sha256"


def ensure_shared_lib() -> Path:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(RT_SRC.read_bytes()).hexdigest()
    if RT_SO.exists() and RT_SO_STAMP.exists() and RT_SO_STAMP.read_text().strip() == digest:
        return RT_SO
    cmd = [
        "g++", "-O3", "-march=native", "-std=c++17", "-pthread",
        "-shared", "-fPIC", "-DA3D_SHARED_LIB", "-DA3D_USE_ZLIB",
        str(RT_SRC), "-lz", "-o", str(RT_SO),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback without zlib if libz is unavailable
        cmd_no_z = [
            "g++", "-O3", "-march=native", "-std=c++17", "-pthread",
            "-shared", "-fPIC", "-DA3D_SHARED_LIB",
            str(RT_SRC), "-o", str(RT_SO),
        ]
        res2 = subprocess.run(cmd_no_z, capture_output=True, text=True)
        if res2.returncode != 0:
            raise RuntimeError(f"Failed to build libaether3d_rt.so:\n{res2.stderr}")
    RT_SO_STAMP.write_text(digest)
    return RT_SO


def _extract_scene_buffers(scene: ck.Scene) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a cad_kernel.Scene directly into contiguous C-layout float32/uint32 arrays."""
    verts_list: List[np.ndarray] = []
    norms_list: List[np.ndarray] = []
    mat_ids_list: List[np.ndarray] = []
    part_ids_list: List[np.ndarray] = []
    mats_rows: List[List[float]] = []

    for part_idx, part in enumerate(scene.parts):
        m = part.solid._m.to_mesh() if hasattr(part.solid, "_m") else part.solid.to_mesh()
        v = np.asarray(m.vert_properties, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] < 3 or len(m.tri_verts) == 0:
            continue
        # Convert Z-up CAD (mm) -> Y-up studio (meters): (x, z, -y) * 0.001
        v3 = np.empty((v.shape[0], 3), dtype=np.float32)
        v3[:, 0] = v[:, 0] * 0.001
        v3[:, 1] = v[:, 2] * 0.001
        v3[:, 2] = -v[:, 1] * 0.001
        f = np.asarray(m.tri_verts, dtype=np.int32)
        tris = v3[f]  # (T, 3, 3)

        # Fast vectorized vertex normals (area-weighted)
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn_unit = fn / np.maximum(fn_len, 1e-12)

        vn = np.zeros_like(v3)
        np.add.at(vn, f[:, 0], fn)
        np.add.at(vn, f[:, 1], fn)
        np.add.at(vn, f[:, 2], fn)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = vn / np.maximum(vn_len, 1e-12)
        tn = vn[f]  # (T, 3, 3)

        # Preserve sharp CAD creases where face normal diverges from smooth normal
        dots = np.einsum("tij,tj->ti", tn, fn_unit)
        sharp = dots < 0.92
        if np.any(sharp):
            tn = np.where(sharp[:, :, None], fn_unit[:, None, :], tn)

        mat = part.material
        bc = getattr(mat, "color", getattr(mat, "base_color", (0.72, 0.72, 0.75)))
        if len(bc) >= 3:
            r, g, b = float(bc[0]), float(bc[1]), float(bc[2])
        else:
            r, g, b = 0.72, 0.72, 0.75
        metal = float(getattr(mat, "metallic", 0.0))
        rough = float(getattr(mat, "roughness", 0.5))
        em = getattr(mat, "emissive", (0.0, 0.0, 0.0))
        er, eg, eb = float(em[0]), float(em[1]), float(em[2])

        mat_idx = len(mats_rows)
        mats_rows.append([r, g, b, metal, rough, er, eg, eb])

        n_t = tris.shape[0]
        verts_list.append(np.ascontiguousarray(tris.reshape(n_t, 9), dtype=np.float32))
        norms_list.append(np.ascontiguousarray(tn.reshape(n_t, 9), dtype=np.float32))
        mat_ids_list.append(np.full(n_t, mat_idx, dtype=np.uint32))
        part_ids_list.append(np.full(n_t, part_idx, dtype=np.uint32))

    if not verts_list:
        return (
            np.zeros((0, 9), dtype=np.float32),
            np.zeros((0, 9), dtype=np.float32),
            np.zeros((0,), dtype=np.uint32),
            np.zeros((0,), dtype=np.uint32),
            np.array([[0.72, 0.72, 0.75, 0.0, 0.5, 0.0, 0.0, 0.0]], dtype=np.float32),
        )

    return (
        np.ascontiguousarray(np.vstack(verts_list), dtype=np.float32),
        np.ascontiguousarray(np.vstack(norms_list), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(mat_ids_list), dtype=np.uint32),
        np.ascontiguousarray(np.concatenate(part_ids_list), dtype=np.uint32),
        np.ascontiguousarray(np.asarray(mats_rows, dtype=np.float32)),
    )


class BlendItWarmEngine:
    """In-process warm CAD + zero-copy C++ shadow-mapped raster preview engine."""

    def __init__(self) -> None:
        so_path = ensure_shared_lib()
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.aether3d_render_memory_raster.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.aether3d_render_memory_raster.restype = ctypes.c_int
        self._script_cache: Dict[str, Any] = {}

    def _load_build_fn(self, script_path: str):
        p = str(Path(script_path).resolve())
        mtime = os.path.getmtime(p)
        cached = self._script_cache.get(p)
        if cached and cached[0] == mtime:
            return cached[1]
        ns: Dict[str, Any] = {"__file__": p, "__name__": "__blendit_warm__"}
        code = Path(p).read_text(encoding="utf-8")
        exec(compile(code, p, "exec"), ns)
        fn = ns.get("build_scene") or ns.get("build")
        if fn is None:
            raise ValueError(f"Script {p} has no build_scene() or build() function")
        self._script_cache[p] = (mtime, fn)
        return fn

    def run_build_and_preview(
        self,
        script_path: str,
        out_png: Optional[str] = None,
        out_glb: Optional[str] = None,
        tile_size: int = 320,
        mode: str = "sheet",
        cam_az: float = 38.0,
        cam_el: float = 26.0,
        focal_mm: float = 50.0,
        lighting: str = "studio_soft",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fn = self._load_build_fn(script_path)
        scene = ck.BlendItCAD()
        fn(scene)
        t_cad = time.perf_counter()

        glb_ms = 0.0
        if out_glb:
            t_g0 = time.perf_counter()
            scene.export_glb(out_glb)
            glb_ms = (time.perf_counter() - t_g0) * 1000.0

        render_ms = 0.0
        pack_ms = 0.0
        n_tris = 0
        if out_png:
            t_p0 = time.perf_counter()
            verts, norms, mat_ids, part_ids, mats = _extract_scene_buffers(scene)
            pack_ms = (time.perf_counter() - t_p0) * 1000.0
            n_tris = int(verts.shape[0])
            c_ms = ctypes.c_double(0.0)
            mode_id = 1 if mode == "hero" else 0
            rc = self.lib.aether3d_render_memory_raster(
                n_tris,
                verts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                norms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mat_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                part_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(mats.shape[0]),
                mats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(tile_size),
                int(mode_id),
                float(cam_az),
                float(cam_el),
                float(focal_mm),
                lighting.encode("utf-8"),
                out_png.encode("utf-8"),
                ctypes.byref(c_ms),
            )
            if rc != 0:
                raise RuntimeError(f"aether3d_render_memory_raster failed with rc={rc}")
            render_ms = float(c_ms.value)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "tris": n_tris,
            "cad_ms": round((t_cad - t0) * 1000.0, 3),
            "glb_ms": round(glb_ms, 3),
            "pack_ms": round(pack_ms, 3),
            "render_ms": round(render_ms, 3),
            "total_ms": round(total_ms, 3),
            "out_png": out_png,
            "out_glb": out_glb,
        }


def serve_stdio(engine: BlendItWarmEngine) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "ping":
                resp = {"ok": True, "pong": True}
            else:
                resp = engine.run_build_and_preview(
                    script_path=req["script"],
                    out_png=req.get("out_png"),
                    out_glb=req.get("out_glb"),
                    tile_size=int(req.get("size", 320)),
                    mode=req.get("mode", "sheet"),
                    cam_az=float(req.get("az", 38.0)),
                    cam_el=float(req.get("el", 26.0)),
                    focal_mm=float(req.get("focal", 50.0)),
                    lighting=req.get("lighting", "studio_soft"),
                )
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def serve_socket(engine: BlendItWarmEngine, sock_path: str) -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                data = conn.recv(65536).decode("utf-8").strip()
                if not data:
                    continue
                try:
                    req = json.loads(data)
                    if req.get("cmd") == "shutdown":
                        conn.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                        return
                    resp = engine.run_build_and_preview(
                        script_path=req["script"],
                        out_png=req.get("out_png"),
                        out_glb=req.get("out_glb"),
                        tile_size=int(req.get("size", 320)),
                        mode=req.get("mode", "sheet"),
                        cam_az=float(req.get("az", 38.0)),
                        cam_el=float(req.get("el", 26.0)),
                        focal_mm=float(req.get("focal", 50.0)),
                        lighting=req.get("lighting", "studio_soft"),
                    )
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Blend It v6.0 Warm Daemon")
    ap.add_argument("--stdio", action="store_true", help="Serve JSON-RPC over stdin/stdout")
    ap.add_argument("--socket", type=str, default=None, help="Serve JSON-RPC over Unix domain socket")
    args = ap.parse_args()
    engine = BlendItWarmEngine()
    if args.socket:
        serve_socket(engine, args.socket)
    else:
        serve_stdio(engine)


if __name__ == "__main__":
    main()
