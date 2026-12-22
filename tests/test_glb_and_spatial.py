#!/usr/bin/env python3
"""Unit tests for hardened GLB 2.0 parser, A3DM v2 packer, scene.json, and Spatial Truth JSON."""

import io
import json
import os
import struct
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import aether3d_build as ab


def make_unit_cube(center=(0.0, 0.5, 0.0), size=(1.0, 1.0, 1.0), invert=False):
    cx, cy, cz = center
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    faces = [
        # +Z
        ([(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)], (0, 0, 1)),
        # -Z
        ([(sx, -sy, -sz), (-sx, -sy, -sz), (-sx, sy, -sz), (sx, sy, -sz)], (0, 0, -1)),
        # +X
        ([(sx, -sy, sz), (sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz)], (1, 0, 0)),
        # -X
        ([(-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz), (-sx, sy, -sz)], (-1, 0, 0)),
        # +Y
        ([(-sx, sy, sz), (sx, sy, sz), (sx, sy, -sz), (-sx, sy, -sz)], (0, 1, 0)),
        # -Y
        ([(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)], (0, -1, 0)),
    ]
    pos, nrm, uvs, idx = [], [], [], []
    for verts, norm in faces:
        base = len(pos)
        for v in verts:
            pos.append([v[0] + cx, v[1] + cy, v[2] + cz])
            nrm.append(list(norm if not invert else (-norm[0], -norm[1], -norm[2])))
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        if not invert:
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        else:
            idx.extend([base, base + 2, base + 1, base, base + 3, base + 2])
    return (
        np.array(pos, dtype=np.float32),
        np.array(nrm, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


def pack_glb(gltf_dict, bin_bytes: bytes) -> bytes:
    j_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    while len(j_bytes) % 4 != 0:
        j_bytes += b" "
    while len(bin_bytes) % 4 != 0:
        bin_bytes += b"\x00"
    total = 12 + 8 + len(j_bytes) + 8 + len(bin_bytes)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total)
    out += struct.pack("<II", len(j_bytes), 0x4E4F534A)
    out += j_bytes
    out += struct.pack("<II", len(bin_bytes), 0x004E4942)
    out += bin_bytes
    return bytes(out)


def build_simple_glb(path, parts_spec, interleaved=False, norm_int8=False, embed_png=False):
    """Build a synthetic glTF 2.0 .glb with optional nested transforms, byteStride, int8 normals, and PNG texture."""
    bin_buf = bytearray()
    bvs, accs, meshes, nodes, mats, images, textures = [], [], [], [], [], [], []

    def add_bv(raw: bytes, stride: int = 0) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if stride:
            bv["byteStride"] = stride
        bvs.append(bv)
        return len(bvs) - 1

    tex_idx = None
    if embed_png:
        im = Image.new("RGBA", (16, 16), (40, 180, 220, 255))
        for x in range(8):
            for y in range(8):
                im.putpixel((x, y), (240, 120, 40, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        bv_img = add_bv(buf.getvalue())
        images.append({"bufferView": bv_img, "mimeType": "image/png"})
        textures.append({"source": 0})
        tex_idx = 0

    root_nodes = []
    for i, ps in enumerate(parts_spec):
        pos, nrm, uvs, idx = ps["geom"]
        mat_def = ps.get("material", {
            "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.5, 0.3, 1.0], "metallicFactor": 0.2, "roughnessFactor": 0.5}
        })
        if tex_idx is not None and "baseColorTexture" not in mat_def.get("pbrMetallicRoughness", {}):
            mat_def.setdefault("pbrMetallicRoughness", {})["baseColorTexture"] = {"index": tex_idx}
        mats.append(mat_def)
        mat_i = len(mats) - 1

        if interleaved:
            # Interleave: float32x3 pos (12B) + int8x3 norm (+1B pad = 4B) + float32x2 uv (8B) = 24B stride
            stride = 24
            inter = bytearray()
            for k in range(len(pos)):
                inter += struct.pack("<fff", *pos[k])
                if norm_int8:
                    nx, ny, nz = [max(-127, min(127, int(round(v * 127.0)))) for v in nrm[k]]
                    inter += struct.pack("<bbbB", nx, ny, nz, 0)
                else:
                    # fallback 12B not used here
                    inter += struct.pack("<bbbB", 0, 127, 0, 0)
                inter += struct.pack("<ff", *uvs[k])
            bv_v = add_bv(bytes(inter), stride=stride)
            acc_pos = len(accs)
            accs.append({"bufferView": bv_v, "byteOffset": 0, "componentType": 5126, "count": len(pos), "type": "VEC3"})
            acc_nrm = len(accs)
            accs.append({"bufferView": bv_v, "byteOffset": 12, "componentType": 5120, "normalized": True, "count": len(nrm), "type": "VEC3"})
            acc_uv = len(accs)
            accs.append({"bufferView": bv_v, "byteOffset": 16, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        else:
            bv_p = add_bv(pos.tobytes())
            acc_pos = len(accs)
            accs.append({"bufferView": bv_p, "componentType": 5126, "count": len(pos), "type": "VEC3"})
            bv_n = add_bv(nrm.tobytes())
            acc_nrm = len(accs)
            accs.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
            bv_u = add_bv(uvs.tobytes())
            acc_uv = len(accs)
            accs.append({"bufferView": bv_u, "componentType": 5126, "count": len(uvs), "type": "VEC2"})

        bv_i = add_bv(idx.tobytes())
        acc_idx = len(accs)
        accs.append({"bufferView": bv_i, "componentType": 5125, "count": len(idx), "type": "SCALAR"})

        attrs = {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv}
        if "vcol" in ps:
            bv_c = add_bv(ps["vcol"].astype(np.float32).tobytes())
            acc_c = len(accs)
            accs.append({"bufferView": bv_c, "componentType": 5126, "count": len(pos), "type": "VEC3"})
            attrs["COLOR_0"] = acc_c

        meshes.append({"name": ps["name"], "primitives": [{"attributes": attrs, "indices": acc_idx, "material": mat_i}]})
        mesh_idx = len(meshes) - 1

        node = {"name": ps["name"], "mesh": mesh_idx}
        for k in ("translation", "rotation", "scale", "matrix"):
            if k in ps:
                node[k] = ps[k]
        node_idx = len(nodes)
        nodes.append(node)

        if "parent_translation" in ps:
            p_idx = len(nodes)
            nodes.append({"name": f"parent_{ps['name']}", "translation": ps["parent_translation"], "children": [node_idx]})
            root_nodes.append(p_idx)
        else:
            root_nodes.append(node_idx)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": mats,
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
    with open(path, "wb") as f:
        f.write(pack_glb(gltf, bytes(bin_buf)))


class TestGLBAndSpatialTruth(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix="blend_it_test_")

    def tearDown(self):
        self.td.cleanup()

    def test_nested_transforms_and_negative_scale_winding(self):
        glb = os.path.join(self.td.name, "nested.glb")
        cube = make_unit_cube(center=(0, 0.5, 0), size=(0.1, 0.1, 0.1))
        build_simple_glb(glb, [
            {"name": "shifted", "geom": cube, "parent_translation": [0.2, 0.0, 0.0], "translation": [0.1, 0.0, 0.0]},
            {"name": "mirrored", "geom": cube, "translation": [-0.3, 0.0, 0.0], "scale": [-1.0, 1.0, 1.0]},
        ])
        sc = ab.parse_glb_scene(glb)
        self.assertEqual(len(sc["parts"]), 2)
        shifted = next(p for p in sc["parts"] if p["name"] == "shifted")
        self.assertAlmostEqual(shifted["centroid"][0], 0.3, places=4)

        # Verify mirrored cube still has outward-pointing geometric winding!
        mirrored = next(p for p in sc["parts"] if p["name"] == "mirrored")
        c = mirrored["centroid"]
        outward_ok = 0
        for tri in mirrored["tris_xyz"]:
            gn = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            tc = tri.mean(axis=0)
            if np.dot(gn, tc - c) > 0:
                outward_ok += 1
        self.assertEqual(outward_ok, len(mirrored["tris_xyz"]), "Negative-scale winding flip failed!")

    def test_interleaved_stride_normalized_int8_and_embedded_texture(self):
        glb = os.path.join(self.td.name, "interleaved.glb")
        cube = make_unit_cube(center=(0, 0.05, 0), size=(0.1, 0.1, 0.1))
        vcol = np.full((len(cube[0]), 3), [0.8, 0.6, 0.4], dtype=np.float32)
        build_simple_glb(glb, [{"name": "tex_cube", "geom": cube, "vcol": vcol}], interleaved=True, norm_int8=True, embed_png=True)
        sc = ab.parse_glb_scene(glb)
        self.assertEqual(len(sc["textures"]), 1)
        self.assertEqual(sc["textures"][0]["w"], 16)
        self.assertEqual(sc["materials"][0]["baseColorTex"], 0)
        self.assertEqual(len(sc["tris"]), 12)
        # Verify A3DM v2 write succeeds
        mbin = os.path.join(self.td.name, "mesh.a3dm")
        n = ab.write_a3dm_v2(sc, mbin)
        self.assertEqual(n, 12)
        with open(mbin, "rb") as f:
            self.assertEqual(f.read(4), b"A3DM")

    def test_corrupt_glb_rejected(self):
        bad = os.path.join(self.td.name, "bad.glb")
        with open(bad, "wb") as f:
            f.write(b"NOT_A_VALID_GLB_FILE_AT_ALL")
        with self.assertRaises(ValueError):
            ab.parse_glb_scene(bad)

    def test_spatial_truth_overlap_and_floating_detection(self):
        # 1. Clean separated parts on floor -> PASS
        glb_ok = os.path.join(self.td.name, "ok.glb")
        build_simple_glb(glb_ok, [
            {"name": "left", "geom": make_unit_cube((0, 0.05, 0), (0.1, 0.1, 0.1))},
            {"name": "right", "geom": make_unit_cube((0.12, 0.05, 0), (0.1, 0.1, 0.1))},
        ])
        qa_ok = ab.compute_spatial_truth(ab.parse_glb_scene(glb_ok))
        self.assertTrue(qa_ok["pass"], qa_ok["errors"])
        self.assertAlmostEqual(qa_ok["pairwise_contacts"][0]["aabb_gap_mm"], 20.0, delta=0.5)

        # 2. Interpenetrating parts -> E_INTERPENETRATION
        glb_clip = os.path.join(self.td.name, "clip.glb")
        build_simple_glb(glb_clip, [
            {"name": "a", "geom": make_unit_cube((0, 0.05, 0), (0.1, 0.1, 0.1))},
            {"name": "b", "geom": make_unit_cube((0.04, 0.05, 0), (0.1, 0.1, 0.1))},
        ])
        qa_clip = ab.compute_spatial_truth(ab.parse_glb_scene(glb_clip))
        self.assertFalse(qa_clip["pass"])
        self.assertIn("E_INTERPENETRATION", [e["code"] for e in qa_clip["errors"]])

        # 3. Floating part -> E_FLOATING_PART
        glb_float = os.path.join(self.td.name, "float.glb")
        build_simple_glb(glb_float, [
            {"name": "base", "geom": make_unit_cube((0, 0.05, 0), (0.1, 0.1, 0.1))},
            {"name": "floater", "geom": make_unit_cube((0, 0.25, 0), (0.05, 0.05, 0.05))},
        ])
        qa_float = ab.compute_spatial_truth(ab.parse_glb_scene(glb_float))
        self.assertFalse(qa_float["pass"])
        self.assertIn("E_FLOATING_PART", [e["code"] for e in qa_float["errors"]])

        # 4. Flush-kissing stacked parts (exact 0 mm contact, zero penetration) -> PASS!
        glb_flush = os.path.join(self.td.name, "flush.glb")
        build_simple_glb(glb_flush, [
            {"name": "bottom", "geom": make_unit_cube((0, 0.05, 0), (0.1, 0.1, 0.1))},
            {"name": "top", "geom": make_unit_cube((0, 0.15, 0), (0.08, 0.1, 0.08))},
        ])
        qa_flush = ab.compute_spatial_truth(ab.parse_glb_scene(glb_flush))
        self.assertTrue(qa_flush["pass"], f"Flush contact falsely flagged: {qa_flush['errors']}")
        self.assertEqual(qa_flush["overlapping_pairs"], [])


    def test_scene_json_snap_to_floor(self):
        glb = os.path.join(self.td.name, "hover.glb")
        build_simple_glb(glb, [{"name": "box", "geom": make_unit_cube((0, 0.5, 0), (0.1, 0.1, 0.1))}])
        scene_path = os.path.join(self.td.name, "stage.scene.json")
        with open(scene_path, "w") as f:
            json.dump({"assets": [{"name": "item", "path": glb, "snap_to_floor": True}]}, f)
        sc, _ = ab.load_scene_input(scene_path)
        self.assertAlmostEqual(sc["parts"][0]["bbox_min"][1], 0.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
