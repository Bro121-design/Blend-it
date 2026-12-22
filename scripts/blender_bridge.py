#!/usr/bin/env python3
"""Blend It v3.0 — Tier 2 Headless Blender Bridge (Cycles CPU + OIDN + AgX + Declarative SubD/Modifier DSL).

Usage:
  1. Validate a modeling recipe anywhere (no Blender required):
       python3 scripts/blender_bridge.py validate examples/07_subd_speaker.blender.json

  2. Render any .glb or .scene.json with Cycles CPU + OIDN + AgX + Bevel shader:
       blender --background --python scripts/blender_bridge.py -- render \
           --input model.glb --out hero.png --preset studio --lighting studio_soft

  3. Build a SubD/Modifier model from a declarative .blender.json recipe -> .glb + Cycles hero:
       blender --background --python scripts/blender_bridge.py -- model \
           --recipe examples/07_subd_speaker.blender.json --out-glb out/speaker.glb --out-render out/speaker_hero.png
"""

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    import bpy
    import mathutils
    HAS_BPY = True
except ImportError:
    bpy = None
    mathutils = None
    HAS_BPY = False


MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "anodized_black": {"base_color": [0.045, 0.048, 0.055, 1.0], "metallic": 0.88, "roughness": 0.30, "noise_scale": 140.0, "bump_strength": 0.025},
    "brushed_aluminum": {"base_color": [0.76, 0.78, 0.81, 1.0], "metallic": 0.96, "roughness": 0.24, "anisotropic": 0.65, "noise_scale": 220.0, "bump_strength": 0.02},
    "bead_blasted_steel": {"base_color": [0.58, 0.61, 0.65, 1.0], "metallic": 0.92, "roughness": 0.36, "noise_scale": 300.0, "bump_strength": 0.04},
    "raw_brass": {"base_color": [0.82, 0.63, 0.28, 1.0], "metallic": 0.94, "roughness": 0.24, "noise_scale": 160.0, "bump_strength": 0.02},
    "matte_abs": {"base_color": [0.16, 0.17, 0.19, 1.0], "metallic": 0.0, "roughness": 0.52, "noise_scale": 240.0, "bump_strength": 0.035},
    "satin_ceramic": {"base_color": [0.78, 0.75, 0.71, 1.0], "metallic": 0.0, "roughness": 0.38, "coat_weight": 0.45, "noise_scale": 90.0, "bump_strength": 0.02},
    "clear_glass": {"base_color": [0.96, 0.98, 0.99, 1.0], "metallic": 0.0, "roughness": 0.04, "transmission": 0.95, "ior": 1.50},
    "amber_glass": {"base_color": [0.76, 0.36, 0.08, 1.0], "metallic": 0.0, "roughness": 0.06, "transmission": 0.92, "ior": 1.52},
    "walnut_wood": {"base_color": [0.22, 0.12, 0.06, 1.0], "metallic": 0.0, "roughness": 0.44, "coat_weight": 0.25, "noise_scale": 18.0, "bump_strength": 0.06},
    "woven_fabric": {"base_color": [0.22, 0.24, 0.27, 1.0], "metallic": 0.0, "roughness": 0.86, "noise_scale": 420.0, "bump_strength": 0.12},
    "emissive_led": {"base_color": [0.1, 0.9, 0.5, 1.0], "metallic": 0.0, "roughness": 0.2, "emissive": [0.15, 1.0, 0.55], "emissive_strength": 6.0},
}

VALID_PRIMITIVES = {"cube", "cylinder", "uv_sphere", "ico_sphere", "torus", "cone", "plane"}
VALID_MODIFIERS = {"subsurf", "bevel", "solidify", "array", "mirror", "boolean"}


def validate_recipe(recipe: Dict[str, Any]) -> List[str]:
    """Validate a declarative .blender.json modeling recipe without requiring Blender."""
    errs: List[str] = []
    if not isinstance(recipe, dict):
        return ["Recipe root must be a JSON object."]
    objs = recipe.get("objects")
    if not isinstance(objs, list) or len(objs) == 0:
        errs.append("Recipe must contain a non-empty `objects` list.")
        return errs

    names = set()
    for i, obj in enumerate(objs):
        if not isinstance(obj, dict):
            errs.append(f"objects[{i}] must be a JSON object.")
            continue
        name = obj.get("name")
        if not name or not isinstance(name, str):
            errs.append(f"objects[{i}] missing string `name`.")
        elif name in names:
            errs.append(f"Duplicate object name '{name}'.")
        else:
            names.add(name)

        prim = obj.get("primitive")
        if prim not in VALID_PRIMITIVES:
            errs.append(f"Object '{name}': unsupported primitive '{prim}' (valid: {sorted(VALID_PRIMITIVES)}).")

        mat = obj.get("material")
        if isinstance(mat, str) and mat not in MATERIAL_PRESETS:
            errs.append(f"Object '{name}': unknown material preset '{mat}' (valid: {sorted(MATERIAL_PRESETS)}).")

        for m_idx, mod in enumerate(obj.get("modifiers", [])):
            mtype = mod.get("type")
            if mtype not in VALID_MODIFIERS:
                errs.append(f"Object '{name}' modifier[{m_idx}]: invalid type '{mtype}'.")
            if mtype == "boolean" and not mod.get("target"):
                errs.append(f"Object '{name}' boolean modifier missing `target` object name.")
    return errs


# ---------------------------------------------------------------------------
# Blender Runtime Implementation (only called when HAS_BPY is True)
# ---------------------------------------------------------------------------

def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _set_principled_input(bsdf, names: Tuple[str, ...], value):
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = value
            return


def _build_procedural_material(name: str, spec: Any, bevel_radius: float = 0.002):
    if isinstance(spec, str):
        cfg = dict(MATERIAL_PRESETS.get(spec, MATERIAL_PRESETS["matte_abs"]))
    elif isinstance(spec, dict):
        preset_name = spec.get("preset")
        cfg = dict(MATERIAL_PRESETS[preset_name]) if preset_name in MATERIAL_PRESETS else {}
        cfg.update(spec)
    else:
        cfg = dict(MATERIAL_PRESETS["matte_abs"])

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bc = cfg.get("base_color", [0.72, 0.72, 0.75, 1.0])
    if len(bc) == 3:
        bc = [bc[0], bc[1], bc[2], 1.0]
    _set_principled_input(bsdf, ("Base Color",), tuple(bc))
    _set_principled_input(bsdf, ("Metallic",), float(cfg.get("metallic", 0.0)))
    _set_principled_input(bsdf, ("Roughness",), float(cfg.get("roughness", 0.45)))
    _set_principled_input(bsdf, ("IOR",), float(cfg.get("ior", 1.5)))
    _set_principled_input(bsdf, ("Transmission Weight", "Transmission"), float(cfg.get("transmission", 0.0)))
    _set_principled_input(bsdf, ("Coat Weight", "Clearcoat"), float(cfg.get("coat_weight", 0.0)))
    _set_principled_input(bsdf, ("Anisotropic",), float(cfg.get("anisotropic", 0.0)))

    if "emissive" in cfg:
        em = cfg["emissive"]
        em4 = (em[0], em[1], em[2], 1.0)
        _set_principled_input(bsdf, ("Emission Color", "Emission"), em4)
        _set_principled_input(bsdf, ("Emission Strength",), float(cfg.get("emissive_strength", 2.0)))

    # Automatic hard-surface Bevel shader + optional procedural micro-bump
    bevel_node = nt.nodes.new("ShaderNodeBevel")
    bevel_node.samples = 4
    bevel_node.inputs["Radius"].default_value = max(bevel_radius, 0.0002)

    bump_str = float(cfg.get("bump_strength", 0.0))
    if bump_str > 1e-4:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = float(cfg.get("noise_scale", 160.0))
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.6
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_str
        bump.inputs["Distance"].default_value = max(bevel_radius * 0.4, 0.0005)
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bevel_node.outputs["Normal"], bump.inputs["Normal"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        nt.links.new(bevel_node.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _inject_bevel_into_imported_materials(bevel_radius: float):
    """Add subtle Bevel Shader to imported CAD Principled BSDFs so edges catch studio highlights."""
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        if bsdf.inputs["Normal"].is_linked:
            continue  # Preserve explicit normal maps
        bevel = nt.nodes.new("ShaderNodeBevel")
        bevel.samples = 4
        bevel.inputs["Radius"].default_value = bevel_radius
        nt.links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])


def _scene_mesh_bounds() -> Tuple["mathutils.Vector", "mathutils.Vector"]:
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("__studio_")]
    if not meshes:
        return mathutils.Vector((-0.5, -0.5, 0.0)), mathutils.Vector((0.5, 0.5, 1.0))
    pts = []
    for obj in meshes:
        for corner in obj.bound_box:
            pts.append(obj.matrix_world @ mathutils.Vector(corner))
    bmin = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return bmin, bmax


def _setup_cycles_studio(bmin, bmax, preset: str, lighting: str, focal_mm: float, hdr: Optional[str], camera_spec: Optional[str]):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    # AgX color management (Blender 4.0+ standard, graceful fallback to Filmic)
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.0

    res_map = {"draft": (512, 24), "studio": (800, 64), "hero": (1200, 128)}
    px, samples = res_map.get(preset, (800, 64))
    scene.render.resolution_x = px
    scene.render.resolution_y = px
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6

    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    max_dim = max(size.x, size.y, size.z, 1e-3)

    # World background / optional HDRI
    world = bpy.data.worlds.new("__studio_world")
    scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    bg = wnt.nodes.get("Background")
    if hdr and os.path.exists(hdr):
        env = wnt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(hdr)
        wnt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0
    else:
        bg_col = (0.04, 0.045, 0.06, 1.0) if lighting in ("studio_dark", "rim_dramatic") else (0.14, 0.15, 0.18, 1.0)
        bg.inputs["Color"].default_value = bg_col
        bg.inputs["Strength"].default_value = 0.45

    # Seamless curved studio cyclorama floor + backdrop
    bpy.ops.mesh.primitive_plane_add(size=max_dim * 10.0, location=(center.x, center.y, bmin.z - max_dim * 0.0005))
    cyc = bpy.context.active_object
    cyc.name = "__studio_cyclorama"
    cyc_col = [0.06, 0.065, 0.075, 1.0] if lighting in ("studio_dark", "rim_dramatic") else [0.38, 0.39, 0.42, 1.0]
    cyc_mat = _build_procedural_material("__studio_cyc_mat", {"base_color": cyc_col, "metallic": 0.0, "roughness": 0.40}, bevel_radius=0.0)
    cyc.data.materials.append(cyc_mat)

    # Calibrated area softbox lights
    def add_softbox(name: str, offset: Tuple[float, float, float], power_scale: float, color: Tuple[float, float, float], sz: float):
        loc = center + mathutils.Vector(offset) * max_dim
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = sz * max_dim
        ld.size_y = sz * 0.75 * max_dim
        ld.energy = power_scale * (max_dim * max_dim) * 140.0
        ld.color = color
        lo = bpy.data.objects.new(name=name, object_data=ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = center - loc
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    if lighting == "studio_dark":
        add_softbox("__studio_key", (1.8, -1.6, 2.0), 1.3, (1.0, 0.94, 0.86), 1.1)
        add_softbox("__studio_rim", (-1.9, 1.6, 1.3), 0.9, (0.68, 0.84, 1.0), 0.9)
        add_softbox("__studio_top", (0.0, 0.0, 2.6), 0.5, (0.95, 0.97, 1.0), 1.4)
    elif lighting == "daylight":
        add_softbox("__studio_sun", (2.4, -1.8, 3.0), 2.4, (1.0, 0.95, 0.85), 0.6)
        add_softbox("__studio_sky", (-2.0, 1.4, 2.0), 0.7, (0.76, 0.88, 1.0), 2.0)
    elif lighting == "rim_dramatic":
        add_softbox("__studio_rim", (-1.8, 1.8, 1.6), 1.8, (0.72, 0.86, 1.0), 0.9)
        add_softbox("__studio_key", (1.9, -1.2, 1.5), 1.5, (1.0, 0.84, 0.68), 0.85)
    else:
        add_softbox("__studio_key", (1.8, -1.7, 2.1), 1.2, (1.0, 0.95, 0.88), 1.4)
        add_softbox("__studio_fill", (-2.1, -1.2, 1.4), 0.55, (0.82, 0.90, 1.0), 1.6)
        add_softbox("__studio_rim", (-0.8, 2.0, 1.7), 0.85, (0.90, 0.94, 1.0), 1.1)

    # Physical 8-corner auto-framed camera (Blender is Z-up)
    az_deg, el_deg = 38.0, 24.0
    if camera_spec and "," in camera_spec:
        az_s, el_s = camera_spec.split(",", 1)
        az_deg, el_deg = float(az_s), float(el_s)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    cam_dir = mathutils.Vector((math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el))).normalized()

    cam_data = bpy.data.cameras.new("__studio_cam")
    cam_data.lens = focal_mm
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("__studio_cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    fov_half = math.atan(36.0 / (2.0 * max(focal_mm, 12.0)))
    tan_h = math.tan(fov_half)
    world_up = mathutils.Vector((0, 0, 1))
    right = (-cam_dir).cross(world_up).normalized()
    up = right.cross(-cam_dir).normalized()
    req_dist = max_dim * 1.4
    for i in range(8):
        corner = mathutils.Vector((
            bmax.x if (i & 1) else bmin.x,
            bmax.y if (i & 2) else bmin.y,
            bmax.z if (i & 4) else bmin.z,
        ))
        rel = corner - center
        d_req = rel.dot(cam_dir) + max(abs(rel.dot(right)), abs(rel.dot(up))) / (tan_h * 0.74)
        req_dist = max(req_dist, d_req)

    cam_obj.location = center + cam_dir * req_dist
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()


def _run_blender_render(args):
    _clear_scene()
    inp = args.input
    if inp.lower().endswith(".json"):
        with open(inp, "r", encoding="utf-8") as f:
            spec = json.load(f)
        base_dir = os.path.dirname(os.path.abspath(inp))
        for item in spec.get("assets", []):
            ap = item["path"]
            if not os.path.isabs(ap):
                ap = os.path.join(base_dir, ap)
            before = set(bpy.context.scene.objects)
            bpy.ops.import_scene.gltf(filepath=ap)
            added = [o for o in bpy.context.scene.objects if o not in before]
            t = item.get("translate", [0, 0, 0])
            r = item.get("rotate_deg", [0, 0, 0])
            s = item.get("scale", [1, 1, 1])
            if isinstance(s, (int, float)):
                s = [s, s, s]
            for o in added:
                if o.parent is None:
                    o.location = (o.location.x + t[0], o.location.y + t[1], o.location.z + t[2])
                    o.rotation_euler = (math.radians(r[0]), math.radians(r[1]), math.radians(r[2]))
                    o.scale = (o.scale.x * s[0], o.scale.y * s[1], o.scale.z * s[2])
    else:
        bpy.ops.import_scene.gltf(filepath=inp)

    bpy.context.view_layer.update()
    bmin, bmax = _scene_mesh_bounds()
    max_dim = max((bmax - bmin).x, (bmax - bmin).y, (bmax - bmin).z, 1e-3)
    _inject_bevel_into_imported_materials(max_dim * 0.0035)
    _setup_cycles_studio(bmin, bmax, args.preset, args.lighting, args.focal, args.hdr, args.camera)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bpy.context.scene.render.filepath = os.path.abspath(args.out)
    bpy.ops.render.render(write_still=True)


def _run_blender_model(args):
    with open(args.recipe, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    errs = validate_recipe(recipe)
    if errs:
        raise ValueError("Invalid Blender recipe:\n  - " + "\n  - ".join(errs))

    _clear_scene()
    unit_scale = 0.001 if recipe.get("units", "mm") == "mm" else 1.0
    created: Dict[str, Any] = {}
    helper_cutters: List[str] = []

    for spec in recipe["objects"]:
        name = spec["name"]
        prim = spec["primitive"]
        p = spec.get("params", {})
        loc = [float(v) * unit_scale for v in spec.get("location", [0, 0, 0])]
        rot = [math.radians(float(v)) for v in spec.get("rotation_deg", [0, 0, 0])]

        if prim == "cube":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
            obj = bpy.context.active_object
            sz = spec.get("size", [100, 100, 100])
            obj.scale = (sz[0] * unit_scale, sz[1] * unit_scale, sz[2] * unit_scale)
        elif prim == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=int(p.get("segments", 48)),
                radius=float(p.get("radius", 50.0)) * unit_scale,
                depth=float(p.get("depth", 100.0)) * unit_scale,
                location=loc, rotation=rot,
            )
            obj = bpy.context.active_object
        elif prim == "uv_sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=int(p.get("segments", 48)),
                ring_count=int(p.get("rings", 24)),
                radius=float(p.get("radius", 50.0)) * unit_scale,
                location=loc, rotation=rot,
            )
            obj = bpy.context.active_object
        elif prim == "ico_sphere":
            bpy.ops.mesh.primitive_ico_sphere_add(
                subdivisions=int(p.get("subdivisions", 3)),
                radius=float(p.get("radius", 50.0)) * unit_scale,
                location=loc, rotation=rot,
            )
            obj = bpy.context.active_object
        elif prim == "torus":
            bpy.ops.mesh.primitive_torus_add(
                major_segments=int(p.get("major_segments", 48)),
                minor_segments=int(p.get("minor_segments", 20)),
                major_radius=float(p.get("major_radius", 50.0)) * unit_scale,
                minor_radius=float(p.get("minor_radius", 12.0)) * unit_scale,
                location=loc, rotation=rot,
            )
            obj = bpy.context.active_object
        elif prim == "cone":
            bpy.ops.mesh.primitive_cone_add(
                vertices=int(p.get("segments", 48)),
                radius1=float(p.get("radius1", 50.0)) * unit_scale,
                radius2=float(p.get("radius2", 10.0)) * unit_scale,
                depth=float(p.get("depth", 100.0)) * unit_scale,
                location=loc, rotation=rot,
            )
            obj = bpy.context.active_object
        else:
            bpy.ops.mesh.primitive_plane_add(size=float(p.get("size", 100.0)) * unit_scale, location=loc, rotation=rot)
            obj = bpy.context.active_object

        obj.name = name
        if "scale" in spec:
            sc = spec["scale"]
            obj.scale = (obj.scale.x * sc[0], obj.scale.y * sc[1], obj.scale.z * sc[2])
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        if spec.get("smooth", True):
            bpy.ops.object.shade_smooth()

        if spec.get("is_cutter", False):
            helper_cutters.append(name)

        if "material" in spec and not spec.get("is_cutter", False):
            mat = _build_procedural_material(f"mat_{name}", spec["material"], bevel_radius=2.0 * unit_scale)
            obj.data.materials.append(mat)

        created[name] = obj

    # Apply modifier stacks in declared order
    for spec in recipe["objects"]:
        obj = created[spec["name"]]
        for m_idx, m in enumerate(spec.get("modifiers", [])):
            mtype = m["type"]
            if mtype == "bevel":
                mod = obj.modifiers.new(f"Bevel_{m_idx}", "BEVEL")
                mod.width = float(m.get("width", 2.0)) * unit_scale
                mod.segments = int(m.get("segments", 3))
                mod.limit_method = m.get("limit_method", "ANGLE")
            elif mtype == "subsurf":
                mod = obj.modifiers.new(f"Subsurf_{m_idx}", "SUBSURF")
                mod.levels = int(m.get("levels", 2))
                mod.render_levels = int(m.get("levels", 2))
            elif mtype == "solidify":
                mod = obj.modifiers.new(f"Solidify_{m_idx}", "SOLIDIFY")
                mod.thickness = float(m.get("thickness", 3.0)) * unit_scale
                mod.offset = float(m.get("offset", -1.0))
            elif mtype == "array":
                mod = obj.modifiers.new(f"Array_{m_idx}", "ARRAY")
                mod.count = int(m.get("count", 3))
                if "offset" in m:
                    mod.use_relative_offset = False
                    mod.use_constant_offset = True
                    off = m["offset"]
                    mod.constant_offset_displace = (off[0] * unit_scale, off[1] * unit_scale, off[2] * unit_scale)
            elif mtype == "mirror":
                mod = obj.modifiers.new(f"Mirror_{m_idx}", "MIRROR")
                ax = m.get("axis", "x").lower()
                mod.use_axis = (ax == "x", ax == "y", ax == "z")
            elif mtype == "boolean":
                target = created.get(m["target"])
                if target is None:
                    raise ValueError(f"Boolean target '{m['target']}' not found for '{spec['name']}'.")
                mod = obj.modifiers.new(f"Bool_{m_idx}", "BOOLEAN")
                mod.operation = m.get("operation", "DIFFERENCE").upper()
                mod.object = target

    # Evaluate and remove helper cutter objects before export
    bpy.context.view_layer.update()
    for obj in list(created.values()):
        if obj.name in helper_cutters:
            continue
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for mod in list(obj.modifiers):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        try:
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        except Exception:
            pass
        bpy.ops.object.mode_set(mode="OBJECT")

    for cname in helper_cutters:
        cobj = created.get(cname)
        if cobj:
            bpy.data.objects.remove(cobj, do_unlink=True)

    # Export clean GLB
    if args.out_glb:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_glb)), exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=os.path.abspath(args.out_glb),
            export_format="GLB",
            export_apply=True,
            export_normals=True,
            export_materials="EXPORT",
        )

    # Optional Cycles hero render
    if args.out_render:
        bmin, bmax = _scene_mesh_bounds()
        _setup_cycles_studio(bmin, bmax, args.preset, args.lighting, float(recipe.get("focal_mm", 50.0)), None, recipe.get("camera"))
        os.makedirs(os.path.dirname(os.path.abspath(args.out_render)), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.abspath(args.out_render)
        bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Blend It v3.0 Headless Blender Bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a .blender.json recipe (works without Blender)")
    p_val.add_argument("recipe")

    p_ren = sub.add_parser("render", help="Render .glb or .scene.json with Cycles CPU + OIDN + AgX")
    p_ren.add_argument("--input", required=True)
    p_ren.add_argument("--out", required=True)
    p_ren.add_argument("--preset", choices=["draft", "studio", "hero"], default="studio")
    p_ren.add_argument("--lighting", default="studio_soft")
    p_ren.add_argument("--focal", type=float, default=50.0)
    p_ren.add_argument("--hdr", default=None)
    p_ren.add_argument("--camera", default=None)

    p_mod = sub.add_parser("model", help="Build SubD/Modifier model from .blender.json recipe")
    p_mod.add_argument("--recipe", required=True)
    p_mod.add_argument("--out-glb", required=True)
    p_mod.add_argument("--out-render", default=None)
    p_mod.add_argument("--preset", choices=["draft", "studio", "hero"], default="studio")
    p_mod.add_argument("--lighting", default="studio_soft")

    args = ap.parse_args(argv)
    if args.cmd == "validate":
        with open(args.recipe, "r", encoding="utf-8") as f:
            rec = json.load(f)
        errs = validate_recipe(rec)
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2))
            sys.exit(1)
        print(json.dumps({"valid": True, "object_count": len(rec["objects"]), "presets_available": sorted(MATERIAL_PRESETS)}, indent=2))
        return

    if not HAS_BPY:
        sys.stderr.write("ERROR: `bpy` not available. Run this command via `blender --background --python scripts/blender_bridge.py -- ...`\n")
        sys.exit(1)

    if args.cmd == "render":
        _run_blender_render(args)
    elif args.cmd == "model":
        _run_blender_model(args)


if __name__ == "__main__":
    main()
