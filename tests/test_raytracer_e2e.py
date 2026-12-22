#!/usr/bin/env python3
"""End-to-end C++17 raytracer, ASan/UBSan sanitizer, backface, cutaway, and scale-normalization tests."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))
import aether3d_build as ab
from test_glb_and_spatial import build_simple_glb, make_unit_cube


class TestRaytracerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory(prefix="blend_it_rt_e2e_")
        cls.rt_src = os.path.join(REPO_ROOT, "scripts", "aether3d_rt.cpp")
        cls.strict_bin = os.path.join(cls.td.name, "rt_strict")
        gxx = shutil.which("g++") or shutil.which("clang++")
        assert gxx, "C++17 compiler required"
        res = subprocess.run([
            gxx, "-O3", "-fno-math-errno", "-fno-trapping-math", "-std=c++17", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            cls.rt_src, "-o", cls.strict_bin,
        ], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Strict C++ compile failed:\n{res.stderr}")

        cls.san_bin = None
        if os.environ.get("BLEND_IT_RUN_SANITIZER", "1") == "1":
            cand = os.path.join(cls.td.name, "rt_san")
            r_san = subprocess.run([
                gxx, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                cls.rt_src, "-o", cand,
            ], capture_output=True, text=True)
            if r_san.returncode == 0:
                cls.san_bin = cand

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _run_bin(self, binary, mbin, ppm, extra_args=None):
        cmd = [binary, mbin, ppm] + (extra_args or [])
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Binary failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        return res

    def test_sanitizer_edge_cases_empty_and_degenerate(self):
        binary = self.san_bin or self.strict_bin

        # 1. Empty 0-triangle A3DM v2
        m_empty = os.path.join(self.td.name, "empty.a3dm")
        ab.write_a3dm_v2({"tris": np.zeros((0, 29), dtype=np.uint32), "materials": [], "textures": []}, m_empty)
        ppm_e = os.path.join(self.td.name, "empty.ppm")
        met_e = os.path.join(self.td.name, "empty.json")
        self._run_bin(binary, m_empty, ppm_e, ["--mode", "hero", "--preset", "draft", "--size", "64", "--spp", "2", "--metrics-out", met_e])
        with open(met_e) as f:
            data = json.load(f)
        self.assertTrue(data["empty_scene"])
        self.assertEqual(data["tris_rendered"], 0)

        # 2. Single valid triangle + zero-area degenerate + NaN triangle
        tris = np.zeros((3, 29), dtype=np.uint32)
        # Valid tri 0
        f0 = np.array([
            0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,  0.0, 0.0, 1.0,  0.0, 0.0, 1.0,
            0.0, 0.0,  1.0, 0.0,  0.0, 1.0,
            1.0, 1.0, 1.0,
        ], dtype=np.float32)
        # Degenerate zero-area tri 1
        f1 = np.zeros(27, dtype=np.float32)
        # NaN tri 2
        f2 = np.full(27, np.nan, dtype=np.float32)
        tris[0, :27] = f0.view(np.uint32)
        tris[1, :27] = f1.view(np.uint32)
        tris[2, :27] = f2.view(np.uint32)
        m_deg = os.path.join(self.td.name, "deg.a3dm")
        ab.write_a3dm_v2({"tris": tris, "materials": [{
            "baseColor": [0.7, 0.4, 0.3, 1.0], "emissive": [0, 0, 0], "metallic": 0.0, "roughness": 0.6,
            "transmission": 0.0, "ior": 1.5, "clearcoat": 0.0, "baseColorTex": -1, "mrTex": -1, "flags": 1, "alphaCutoff": 0.5,
        }], "textures": []}, m_deg)
        ppm_d = os.path.join(self.td.name, "deg.ppm")
        met_d = os.path.join(self.td.name, "deg.json")
        self._run_bin(binary, m_deg, ppm_d, ["--mode", "hero", "--preset", "draft", "--size", "64", "--spp", "2", "--metrics-out", met_d])
        with open(met_d) as f:
            d2 = json.load(f)
        self.assertEqual(d2["tris_rendered"], 1)

    def test_meter_scale_miniature_part_and_full_modes(self):
        # 5 mm (0.005 m) miniature part -> tests scale normalization fix (old tMin=1e-4 broke this!)
        glb = os.path.join(self.td.name, "mini.glb")
        build_simple_glb(glb, [
            {
                "name": "mini_metal",
                "geom": make_unit_cube((0.0, 0.0025, 0.0), (0.005, 0.005, 0.005)),
                "material": {"pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.78, 0.81, 1.0], "metallicFactor": 0.92, "roughnessFactor": 0.24}},
            },
            {
                "name": "mini_glass",
                "geom": make_unit_cube((0.007, 0.0025, 0.0), (0.004, 0.005, 0.004)),
                "material": {
                    "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.98, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.06},
                    "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.9}, "KHR_materials_ior": {"ior": 1.5}},
                },
            },
        ], embed_png=True)

        sheet_png = os.path.join(self.td.name, "sheet.png")
        hero_png = os.path.join(self.td.name, "hero.png")
        turn_png = os.path.join(self.td.name, "turn.png")
        qa_json = os.path.join(self.td.name, "qa.json")

        qa = ab.render_pipeline(
            input_path=glb,
            out_png=sheet_png,
            mode="sheet",
            preset="draft",
            size=160,
            spp=4,
            clip_plane="x=mid",
            hero_out=hero_png,
            turnaround_out=turn_png,
            json_out=qa_json,
            fail_on_qa=True,
        )
        self.assertTrue(qa["pass"], qa["errors"])
        self.assertEqual(qa["render_metrics"]["backface_pixel_pct"], 0.0)
        self.assertGreater(qa["render_metrics"]["frame_coverage_pct"], 15.0)
        for p in (sheet_png, hero_png, turn_png, qa_json):
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 500, f"Missing/tiny output: {p}")

        im = Image.open(sheet_png)
        self.assertEqual(im.width, 160 * 4)
        arr = np.asarray(im, dtype=np.float32)
        self.assertGreater(arr.std(), 10.0, "Rendered image looks flat/blank")

    def test_inverted_winding_triggers_backface_error_and_magenta(self):
        glb_inv = os.path.join(self.td.name, "inverted.glb")
        build_simple_glb(glb_inv, [
            {"name": "inside_out", "geom": make_unit_cube((0, 0.05, 0), (0.1, 0.1, 0.1), invert=True)}
        ])
        out_png = os.path.join(self.td.name, "inv.png")
        qa = ab.render_pipeline(input_path=glb_inv, out_png=out_png, mode="sheet", preset="draft", size=128, spp=2)
        self.assertFalse(qa["pass"])
        self.assertIn("E_BACKFACE", [e["code"] for e in qa["errors"]])
        self.assertGreater(qa["render_metrics"]["backface_pixel_pct"], 50.0)

        # Verify Tile 4 (Diagnostics) actually painted bright magenta back-face pixels!
        im = np.asarray(Image.open(out_png))
        tile4 = im[34:-28, 3 * 128 : 4 * 128]
        magenta_mask = (tile4[:, :, 0] > 180) & (tile4[:, :, 1] < 80) & (tile4[:, :, 2] > 150)
        self.assertGreater(int(magenta_mask.sum()), 50, "Expected magenta back-face alert pixels in Tile 4!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
