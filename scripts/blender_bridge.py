#!/usr/bin/env python3
"""Blend It v4.0 Standalone — Tier 2 Modular Headless Blender Orchestrator.

Orchestrates 7 modular plugins under `scripts/blender_modules/`:
  - shader_graph.py      (Procedural Principled BSDF & Bevel shader)
  - render_and_comp.py   (Cycles / EEVEE / Workbench + AgX + Compositor FX)
  - modeling_and_uv.py   (54 modifiers, BMesh edit ops, Smart UV unwrap)
  - geo_nodes.py         (Procedural Geometry Nodes presets)
  - physics_sim.py       (Cloth, Rigid/Soft Body, Fluid, Ocean, 13 Force Fields)
  - anim_gp_vse.py       (Grease Pencil Line Art & animation video rendering)
  - io_pipeline.py       (Universal import/export & managed exec-bpy escape hatch)
"""
import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from blender_modules import (
    anim_gp_vse,
    geo_nodes,
    io_pipeline,
    modeling_and_uv,
    physics_sim,
    render_and_comp,
    shader_graph,
)

try:
    import bpy
    HAS_BPY = True
except ImportError:
    bpy = None
    HAS_BPY = False

MATERIAL_PRESETS = shader_graph.MATERIAL_PRESETS
VALID_PRIMITIVES = modeling_and_uv.VALID_PRIMITIVES
VALID_MODIFIERS = set(modeling_and_uv.MODIFIER_TYPE_MAP.keys())


def validate_recipe(recipe: Dict[str, Any]) -> List[str]:
    """Validate a declarative `.blender.json` recipe offline (no Blender required)."""
    errs: List[str] = []
    if not isinstance(recipe, dict):
        return ["Recipe root must be a JSON object."]
    objs = recipe.get("objects")
    if not isinstance(objs, list) or len(objs) == 0:
        return ["Recipe must contain a non-empty `objects` list."]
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
        errs.extend(modeling_and_uv.validate_object_spec(obj, i))
        if "material" in obj:
            errs.extend(shader_graph.validate_material_spec(obj["material"], f"Object '{name}'.material"))
        if "geo_nodes" in obj:
            errs.extend(geo_nodes.validate_geo_nodes_spec(obj["geo_nodes"], f"Object '{name}'.geo_nodes"))
        if "physics" in obj:
            errs.extend(physics_sim.validate_physics_spec(obj["physics"], f"Object '{name}'.physics"))
    for fi, ff in enumerate(recipe.get("force_fields", [])):
        errs.extend(physics_sim.validate_force_field(ff, fi))
    if "render" in recipe:
        errs.extend(render_and_comp.validate_render_config(recipe["render"]))
    errs.extend(anim_gp_vse.validate_anim_gp_spec(recipe))
    return errs


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _run_blender_render(args):
    _clear_scene()
    inp = os.path.abspath(args.input)
    if inp.lower().endswith(".json"):
        spec = json.load(open(inp, "r", encoding="utf-8"))
        base_dir = os.path.dirname(inp)
        for item in spec.get("assets", []):
            ap = item["path"]
            if not os.path.isabs(ap):
                ap = os.path.join(base_dir, ap)
            before = set(bpy.data.objects)
            io_pipeline.import_asset(ap)
            added = [o for o in bpy.data.objects if o not in before and o.parent is None]
            t = item.get("translate", [0.0, 0.0, 0.0])
            r = item.get("rotate_deg", [0.0, 0.0, 0.0])
            s = item.get("scale", [1.0, 1.0, 1.0])
            if isinstance(s, (int, float)):
                s = [s, s, s]
            for o in added:
                o.location = (o.location.x + float(t[0]), o.location.y - float(t[2]), o.location.z + float(t[1]))
                o.rotation_euler = (
                    o.rotation_euler.x + math.radians(float(r[0])),
                    o.rotation_euler.y + math.radians(float(r[2])),
                    o.rotation_euler.z + math.radians(float(r[1])),
                )
                o.scale = (o.scale.x * float(s[0]), o.scale.y * float(s[1]), o.scale.z * float(s[2]))
    else:
        io_pipeline.import_asset(inp)

    shader_graph.inject_bevel_into_imported_materials(bevel_radius=0.002)
    bmin, bmax = render_and_comp.scene_mesh_bounds()
    render_and_comp.setup_studio_render(
        bmin,
        bmax,
        preset=args.preset or "studio",
        lighting=args.lighting or "studio_soft",
        focal_mm=float(args.focal or 50.0),
        hdr=args.hdr,
        camera_spec=args.camera,
        engine=args.engine or "cycles",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bpy.context.scene.render.filepath = os.path.abspath(args.out)
    bpy.ops.render.render(write_still=True)


def _run_blender_model(args):
    recipe = json.load(open(args.recipe, "r", encoding="utf-8"))
    errs = validate_recipe(recipe)
    if errs:
        raise ValueError(f"Invalid recipe:\n" + "\n".join(f"  - {e}" for e in errs))

    _clear_scene()
    unit_scale = 0.001 if recipe.get("units", "mm") == "mm" else 1.0
    created: Dict[str, Any] = {}
    cutters = set()

    for spec in recipe["objects"]:
        obj = modeling_and_uv.create_primitive(spec, unit_scale)
        created[spec["name"]] = obj
        if spec.get("hide_render"):
            cutters.add(spec["name"])
            obj.hide_render = True
        if spec.get("edit_ops"):
            modeling_and_uv.apply_bmesh_edit_ops(obj, spec["edit_ops"], unit_scale)
        if spec.get("smooth", True) and obj.type == "MESH":
            for poly in obj.data.polygons:
                poly.use_smooth = True
        if "material" in spec:
            mat = shader_graph.build_material(f"mat_{spec['name']}", spec["material"], bevel_radius=0.0015)
            obj.data.materials.append(mat)

    for spec in recipe["objects"]:
        obj = created[spec["name"]]
        for m_idx, mod in enumerate(spec.get("modifiers", [])):
            modeling_and_uv.add_modifier_generic(obj, m_idx, mod, created, unit_scale)
        if "geo_nodes" in spec:
            geo_nodes.apply_geo_nodes(obj, spec["geo_nodes"], created, unit_scale)
        if "physics" in spec:
            physics_sim.apply_physics(obj, spec["physics"], unit_scale)

    for ff in recipe.get("force_fields", []):
        physics_sim.add_force_field(ff, unit_scale)

    has_physics = any("physics" in o for o in recipe["objects"])
    if has_physics:
        physics_sim.bake_simulation_to_frame(int(recipe.get("frames", 60)))

    bpy.context.view_layer.update()
    for name, obj in list(created.items()):
        if name in cutters or obj.type != "MESH":
            continue
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for mod in list(obj.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception:
                pass
        modeling_and_uv.apply_uv_unwrap(obj, "smart_project")

    for cname in cutters:
        cobj = created.get(cname)
        if cobj is not None:
            bpy.data.objects.remove(cobj, do_unlink=True)

    if recipe.get("grease_pencil"):
        anim_gp_vse.setup_grease_pencil_line_art(recipe["grease_pencil"])

    if args.out_glb:
        io_pipeline.export_asset(args.out_glb)

    rcfg = recipe.get("render", {})
    bmin, bmax = render_and_comp.scene_mesh_bounds()
    render_and_comp.setup_studio_render(
        bmin,
        bmax,
        preset=args.preset or rcfg.get("preset", "studio"),
        lighting=args.lighting or rcfg.get("lighting", "studio_soft"),
        focal_mm=float(rcfg.get("focal_mm", recipe.get("focal_mm", 50.0))),
        hdr=rcfg.get("hdr"),
        camera_spec=rcfg.get("camera", recipe.get("camera")),
        engine=args.engine or rcfg.get("engine", "cycles"),
        view_transform=rcfg.get("view_transform", "AgX"),
        exposure=float(rcfg.get("exposure", 0.0)),
        post_fx=rcfg.get("post_fx"),
        dof_fstop=float(rcfg.get("dof_fstop", 0.0)),
    )

    if args.out_render:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_render)), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.abspath(args.out_render)
        bpy.ops.render.render(write_still=True)

    if args.out_video and recipe.get("animation"):
        anim_gp_vse.setup_animation(recipe["animation"], args.out_video)
        bpy.ops.render.render(animation=True)


def _run_blender_cloth(args):
    spec = json.load(open(args.spec, "r", encoding="utf-8"))
    _clear_scene()
    if spec.get("collider_glb"):
        cpath = spec["collider_glb"]
        if not os.path.isabs(cpath):
            cpath = os.path.join(os.path.dirname(os.path.abspath(args.spec)), cpath)
        io_pipeline.import_asset(cpath)
        for obj in list(bpy.data.objects):
            if obj.type == "MESH":
                physics_sim.apply_physics(obj, {"type": "collision"}, 1.0)

    bmin, bmax = render_and_comp.scene_mesh_bounds()
    cx = float(spec.get("center_x", 0.5 * (bmin[0] + bmax[0])))
    cz = float(spec.get("center_z", 0.5 * (bmin[2] + bmax[2])))
    height = float(spec.get("height_m", max(bmax[1], 0.12) + 0.03))
    w = float(spec.get("width_m", 0.26))
    nx = int(spec.get("nx", spec.get("subdivisions", 34)))

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=nx, y_subdivisions=nx, size=w, location=(cx, -cz, height))
    cloth_obj = bpy.context.active_object
    cloth_obj.name = spec.get("name", "draped_cloth")
    for poly in cloth_obj.data.polygons:
        poly.use_smooth = True
    mat = shader_graph.build_material(
        f"mat_{cloth_obj.name}",
        spec.get("material") or {"preset": spec.get("preset", "cotton")},
        bevel_radius=0.0,
    )
    cloth_obj.data.materials.append(mat)
    physics_sim.apply_physics(
        cloth_obj,
        {"type": "cloth", "preset": spec.get("preset", "cotton"), "self_collision": spec.get("self_collision", True)},
        1.0,
    )
    physics_sim.bake_simulation_to_frame(int(spec.get("frames", 60)))

    if args.out_glb:
        io_pipeline.export_asset(args.out_glb)
    if args.out_render:
        bmin2, bmax2 = render_and_comp.scene_mesh_bounds()
        render_and_comp.setup_studio_render(
            bmin2,
            bmax2,
            preset=args.preset or "studio",
            lighting=args.lighting or "studio_soft",
            engine=args.engine or "cycles",
            post_fx=spec.get("post_fx"),
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out_render)), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.abspath(args.out_render)
        bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Blend It v4.0 Modular Headless Blender Bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate").add_argument("recipe")
    for cname, flags in (
        ("render", (("--input", True), ("--out", True), ("--preset", False), ("--lighting", False), ("--engine", False), ("--focal", False), ("--hdr", False), ("--camera", False))),
        ("model", (("--recipe", True), ("--out-glb", True), ("--out-render", False), ("--out-video", False), ("--preset", False), ("--lighting", False), ("--engine", False))),
        ("cloth", (("--spec", True), ("--out-glb", True), ("--out-render", False), ("--preset", False), ("--lighting", False), ("--engine", False))),
        ("convert", (("--input", True), ("--output", True))),
        ("exec-bpy", (("--script", True), ("--out-glb", True), ("--out-render", False), ("--preset", False), ("--lighting", False), ("--engine", False))),
    ):
        p = sub.add_parser(cname)
        for fn, req in flags:
            p.add_argument(fn, required=req, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "validate":
        rec = json.load(open(args.recipe, "r", encoding="utf-8"))
        errs = validate_recipe(rec)
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2))
            sys.exit(1)
        print(
            json.dumps(
                {
                    "valid": True,
                    "object_count": len(rec["objects"]),
                    "material_presets": sorted(MATERIAL_PRESETS),
                    "modifiers_supported": len(VALID_MODIFIERS),
                    "geo_node_presets": sorted(geo_nodes.VALID_GN_PRESETS),
                    "physics_types": sorted(physics_sim.VALID_PHYSICS_TYPES),
                    "post_fx": sorted(render_and_comp.VALID_POST_FX),
                },
                indent=2,
            )
        )
        return

    if not HAS_BPY:
        sys.stderr.write("ERROR: `bpy` not available.\n")
        sys.exit(1)

    if args.cmd == "render":
        _run_blender_render(args)
    elif args.cmd == "model":
        _run_blender_model(args)
    elif args.cmd == "cloth":
        _run_blender_cloth(args)
    elif args.cmd == "convert":
        _clear_scene()
        io_pipeline.import_asset(args.input)
        io_pipeline.export_asset(args.output)
    elif args.cmd == "exec-bpy":
        _clear_scene()
        io_pipeline.run_escape_hatch_script(args.script)
        io_pipeline.export_asset(args.out_glb)
        if args.out_render:
            bmin, bmax = render_and_comp.scene_mesh_bounds()
            render_and_comp.setup_studio_render(
                bmin,
                bmax,
                preset=args.preset or "studio",
                lighting=args.lighting or "studio_soft",
                engine=args.engine or "cycles",
            )
            os.makedirs(os.path.dirname(os.path.abspath(args.out_render)), exist_ok=True)
            bpy.context.scene.render.filepath = os.path.abspath(args.out_render)
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
