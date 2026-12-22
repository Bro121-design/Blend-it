#!/usr/bin/env python3
"""Tests for Tier 1 C++17 XPBD Cloth Draping (ASan/UBSan + E2E QA) & Tier 2 Modular Blender Suite."""
import json, math, os, shutil, subprocess, sys, tempfile, unittest
import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))
import aether3d_build as ab
import blender_bridge as bb
from test_glb_and_spatial import build_simple_glb


def make_cylinder_mesh(radius=0.055, height=0.095, segs=36):
    pos, nrm, uvs, idx = [], [], [], []
    for i in range(segs):
        a0, a1 = 2.0 * math.pi * i / segs, 2.0 * math.pi * ((i + 1) % segs) / segs
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        b = len(pos)
        pos.extend([[radius*c0, 0.0, radius*s0], [radius*c1, 0.0, radius*s1], [radius*c1, height, radius*s1], [radius*c0, height, radius*s0]])
        nrm.extend([[c0, 0, s0], [c1, 0, s1], [c1, 0, s1], [c0, 0, s0]])
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        idx.extend([b, b+2, b+1, b, b+3, b+2])
    tc = len(pos); pos.append([0.0, height, 0.0]); nrm.append([0, 1, 0]); uvs.append([0.5, 0.5])
    bc = len(pos); pos.append([0.0, 0.0, 0.0]); nrm.append([0, -1, 0]); uvs.append([0.5, 0.5])
    for i in range(segs):
        a0, a1 = 2.0 * math.pi * i / segs, 2.0 * math.pi * ((i + 1) % segs) / segs
        bt = len(pos); pos.extend([[radius*math.cos(a0), height, radius*math.sin(a0)], [radius*math.cos(a1), height, radius*math.sin(a1)]]); nrm.extend([[0, 1, 0], [0, 1, 0]]); uvs.extend([[0, 0], [1, 0]]); idx.extend([tc, bt+1, bt])
        bb_i = len(pos); pos.extend([[radius*math.cos(a0), 0.0, radius*math.sin(a0)], [radius*math.cos(a1), 0.0, radius*math.sin(a1)]]); nrm.extend([[0, -1, 0], [0, -1, 0]]); uvs.extend([[0, 0], [1, 0]]); idx.extend([bc, bb_i, bb_i+1])
    return np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uvs, np.float32), np.array(idx, np.uint32)


class TestClothAndTier2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory(prefix="blend_it_v4_test_")
        gxx = shutil.which("g++") or shutil.which("clang++")
        cls.san_bin = None
        if os.environ.get("BLEND_IT_RUN_SANITIZER", "1") == "1":
            cand = os.path.join(cls.td.name, "cloth_san")
            r = subprocess.run([gxx, "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Wpedantic", "-Werror", os.path.join(REPO_ROOT, "scripts", "cloth_sim.cpp"), "-o", cand], capture_output=True, text=True)
            if r.returncode != 0: raise RuntimeError(f"cloth_sim ASan/UBSan failed:\n{r.stderr}")
            cls.san_bin = cand

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_tier1_xpbd_cloth_sanitizer_wind_flag(self):
        binary = self.san_bin or ab.ensure_cloth_sim()
        clth, stats = os.path.join(self.td.name, "flag.clth"), os.path.join(self.td.name, "flag.json")
        res = subprocess.run([binary, "--out", clth, "--stats-out", stats, "--preset", "silk", "--plane", "xy", "--pin", "left_edge", "--width", "0.22", "--depth", "0.14", "--nx", "16", "--ny", "12", "--height", "0.20", "--steps", "35", "--substeps", "6", "--wind", "2.2,0.1,0.6"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertGreater(json.load(open(stats))["cloth_bbox_max"][2], 0.005)

    def test_tier1_xpbd_cloth_drape_over_pedestal_e2e_render_and_qa(self):
        ped_glb = os.path.join(self.td.name, "pedestal.glb")
        build_simple_glb(ped_glb, [{"name": "walnut_pedestal", "geom": make_cylinder_mesh(0.055, 0.095, 36), "material": {"pbrMetallicRoughness": {"baseColorFactor": [0.24, 0.14, 0.08, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.44}}}])
        spec_path = os.path.join(self.td.name, "drape.cloth.json")
        json.dump({"name": "silk_tablecloth", "collider_glb": ped_glb, "preset": "silk", "width_m": 0.24, "depth_m": 0.24, "nx": 28, "ny": 28, "steps": 95, "substeps": 8, "thickness_m": 0.0024, "self_collision": True, "wind": [0.12, 0.0, 0.06]}, open(spec_path, "w"))
        out_dir = os.path.join(self.td.name, "cloth_out")
        res = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "aether3d_build.py"), "cloth", spec_path, "--out-dir", out_dir, "--stem", "silk_pedestal", "--backend", "cpp", "--preset", "draft", "--size", "200", "--spp", "4", "--fail-on-qa"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Cloth CLI failed:\n{res.stderr}\n{res.stdout}")
        qa = json.load(open(os.path.join(out_dir, "silk_pedestal_qa.json")))
        self.assertTrue(qa["pass"], qa["errors"])
        self.assertEqual(qa["overlapping_pairs"], [])
        self.assertGreater(qa["cloth_sim"]["collider_contacts"], 100)
        self.assertLess(qa["cloth_sim"]["cloth_bbox_min"][1], 0.06)
        self.assertEqual(qa["render_metrics"]["backface_pixel_pct"], 0.0)
        im = Image.open(os.path.join(out_dir, "silk_pedestal_studio_pbr.png"))
        self.assertEqual(im.width, 800)

    def test_tier2_modular_showcase_recipe_validates_offline(self):
        rec_path = os.path.join(REPO_ROOT, "examples", "09_cycles_compositor_geodesign.blender.json")
        res = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "blender_bridge.py"), "validate", rec_path], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        info = json.loads(res.stdout)
        self.assertTrue(info["valid"])
        self.assertGreaterEqual(info["modifiers_supported"], 54)

    def test_tier2_rejects_bad_physics_and_postfx(self):
        bad = {"render": {"engine": "fake", "post_fx": ["nope"]}, "force_fields": [{"type": "QUANTUM"}], "objects": [{"name": "x", "primitive": "grid", "material": {"shader": "bad"}, "geo_nodes": {"preset": "scatter_on_surface"}, "physics": {"type": "cloth", "preset": "cardboard"}}]}
        errs = bb.validate_recipe(bad)
        self.assertGreaterEqual(len(errs), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
