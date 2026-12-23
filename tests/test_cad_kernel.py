#!/usr/bin/env python3
"""Unit tests for the standalone pure-Python CAD kernel (`scripts/cad_kernel.py`)."""

import json
import os
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import trimesh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import cad_kernel as ck


class TestBlendItCADKernel(unittest.TestCase):
    def test_primitives_and_booleans_watertight(self):
        cad = ck.BlendItCAD()
        b = cad.box(40, 30, 10)
        bb = cad.bevel_box(40, 30, 10, r=5, chamfer=1.0).move(60, 0, 0)
        cy = cad.cyl(8, 20).move(-50, 0, 0)
        co = cad.cone(10, 4, 15).move(-50, 40, 0)
        sp = cad.sphere(8, z0=0.0).move(0, 40, 0)
        to = cad.torus(14, 3, z0=0.0).move(50, 40, 0)
        pi = cad.pipe(12, 7, 14).move(0, -40, 0)
        ex = cad.extrude2d(
            [(-10, -10), (10, -10), (14, 6), (0, 14), (-14, 6)],
            h=8.0,
            holes=[[(-3, -3), (3, -3), (3, 3), (-3, 3)]],
        ).move(50, -40, 0)
        rv = cad.revolve([(0, 0), (10, 0), (14, 12), (8, 24), (5, 24), (9, 12), (6, 3), (0, 3)], segs=32, z0=0.0).move(-50, -40, 0)
        sh = cad.shell(cad.bevel_box(30, 20, 16, r=3), wall=2.0, open_top=True).move(110, 0, 0)

        # Booleans (+, -, ^) and patterns
        combo = (b + cad.cyl(10, 14, z0=0)).cut(cad.cyl(4, 30, z0=-10))
        inter = cad.box(20, 20, 20, center=True) ^ cad.sphere(12, center=True)
        lin = cad.cyl(2, 6, z0=0).pattern_linear(3, (8, 0, 0)).move(110, 40, 0)
        rad = cad.cyl(2, 6, z0=0).pattern_radial(6, radius=10).move(110, -40, 0)

        for name, solid in [
            ("combo", combo),
            ("bevel_box", bb),
            ("cyl", cy),
            ("cone", co),
            ("sphere", sp),
            ("torus", to),
            ("pipe", pi),
            ("extrude2d", ex),
            ("revolve", rv),
            ("shell", sh),
            ("intersect", inter),
            ("linear", lin),
            ("radial", rad),
        ]:
            cad.add_part(name, solid)

        stats = cad.validate_all()
        self.assertEqual(len(stats), 13)
        for st in stats:
            self.assertTrue(st["watertight"], st)
            self.assertGreater(st["volume_mm3"], 0.0, st)

    def test_involute_gears_and_helical_thread(self):
        cad = ck.BlendItCAD()
        m, z1, z2 = 2.0, 12, 24
        cd = m * (z1 + z2) / 2.0
        g1 = cad.gear(z1, module=m, h=10.0, bore=3.0, backlash=0.08)
        g2 = cad.gear(z2, module=m, h=10.0, bore=4.0, backlash=0.08).rot(rz=180.0 / z2).move(cd, 0, 0)
        gap = cad.clearance(g1, g2)
        self.assertGreater(gap, 0.0, f"Expected meshing gears to have positive backlash clearance, got {gap}")

        th = cad.thread(5.2, 6.0, 1.75, 8.0, segs_per_turn=32, lead_in=True)
        cad.add_part("pinion", g1)
        cad.add_part("wheel", g2)
        cad.add_part("thread", th.move(-40, 0, 0))
        stats = cad.validate_all()
        self.assertEqual(stats[0]["genus"], 1)
        self.assertEqual(stats[1]["genus"], 1)
        self.assertEqual(stats[2]["genus"], 0)

    def test_glb_yup_meter_conversion_extensions_and_exports(self):
        cad = ck.BlendItCAD()
        base = cad.bevel_box(80.0, 40.0, 10.0, r=4.0, z0=0.0)
        glass = cad.box(20.0, 10.0, 5.0).on(base, gap=0.2)
        led = cad.cyl(2.0, 3.0).on(base, gap=0.2).move(20.0, 0.0, 0.0)
        cad.add_part("base", base, color=(0.76, 0.78, 0.81), metallic=0.95, roughness=0.24)
        cad.add_part("glass", glass, color=(0.95, 0.98, 1.0), roughness=0.05, transmission=0.92, ior=1.50, clearcoat=0.3)
        cad.add_part("led", led, color=(0.12, 0.90, 0.48), emissive=(0.15, 1.0, 0.52), emissive_strength=5.0)

        with tempfile.TemporaryDirectory() as td:
            glb = os.path.join(td, "part.glb")
            stl = os.path.join(td, "part.stl")
            m3f = os.path.join(td, "part.3mf")
            obj = os.path.join(td, "part.obj")
            svg = os.path.join(td, "part_blueprint.svg")

            cad.export_glb(glb)
            cad.export_cad_mesh(stl, "stl")
            expected = [glb, stl, obj, svg]
            try:
                import networkx, lxml  # noqa: F401
                cad.export_cad_mesh(m3f, "3mf")
                expected.append(m3f)
            except ImportError:
                pass
            cad.export_cad_mesh(obj, "obj")
            cad.export_blueprint_svg(svg, stem="test_part")

            for p in expected:
                self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 200, f"Missing/tiny output: {p}")

            # Verify GLB header, extensions & meter scale (80 mm -> 0.080 m, Z-up 15.2 mm -> Y-up 0.0152 m)
            with open(glb, "rb") as f:
                data = f.read()
            magic, ver, _ = struct.unpack_from("<III", data, 0)
            self.assertEqual((magic, ver), (0x46546C67, 2))
            j_len, j_type = struct.unpack_from("<II", data, 12)
            self.assertEqual(j_type, 0x4E4F534A)
            gltf = json.loads(data[20:20 + j_len].decode("utf-8"))
            used = set(gltf.get("extensionsUsed", []))
            self.assertTrue(
                {"KHR_materials_transmission", "KHR_materials_ior", "KHR_materials_clearcoat", "KHR_materials_emissive_strength"}.issubset(used),
                used,
            )
            sc = trimesh.load(glb, force="scene")
            ext = sc.bounds[1] - sc.bounds[0]
            self.assertAlmostEqual(float(ext[0]), 0.080, places=4)
            self.assertAlmostEqual(float(ext[1]), 0.0152, places=4)
            self.assertAlmostEqual(float(ext[2]), 0.040, places=4)

            # Verify STL stays in millimeters (80 mm X extent)
            stl_m = trimesh.load(stl, force="mesh")
            self.assertAlmostEqual(float(stl_m.bounds[1][0] - stl_m.bounds[0][0]), 80.0, places=3)

            # Verify SVG is valid XML containing dimension labels
            tree = ET.parse(svg)
            self.assertEqual(tree.getroot().tag.split("}")[-1], "svg")
            with open(svg, encoding="utf-8") as f:
                svg_txt = f.read()
            self.assertIn("80.00 mm", svg_txt)
            self.assertIn("40.00 mm", svg_txt)
            self.assertIn("WT=OK", svg_txt)

    def test_all_five_canonical_examples_build_and_validate(self):
        ex_dir = os.path.join(REPO_ROOT, "examples")
        scripts = sorted(f for f in os.listdir(ex_dir) if f.endswith(".blendit.py"))
        self.assertEqual(len(scripts), 5, scripts)
        for name in scripts:
            cad = ck.load_and_run_script(os.path.join(ex_dir, name))
            stats = cad.validate_all()
            self.assertGreaterEqual(len(stats), 1, name)
            for st in stats:
                self.assertTrue(st["watertight"], (name, st))

    def test_empty_cad_raises(self):
        cad = ck.BlendItCAD()
        with self.assertRaises(ValueError):
            cad.validate_all()


if __name__ == "__main__":
    unittest.main(verbosity=2)
