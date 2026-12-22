"""Cycles/EEVEE/Workbench Render Engines, Color Management & Stackable Compositor FX."""
import math, os
from typing import Any, Dict, List
try:
    import bpy, mathutils
except ImportError:
    bpy = mathutils = None
from . import shader_graph

VALID_ENGINES = {"cycles", "eevee", "workbench"}
VALID_VIEW_TRANSFORMS = {"AgX", "Filmic", "Khronos PBR Neutral", "Standard"}
VALID_POST_FX = {"bloom", "glare", "chromatic_aberration", "film_grain", "vignette", "defocus", "color_balance", "denoise", "sharpen"}


def validate_render_config(cfg: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if cfg.get("engine", "cycles") not in VALID_ENGINES:
        errs.append(f"render.engine: invalid '{cfg.get('engine')}' (valid: {sorted(VALID_ENGINES)}).")
    if cfg.get("view_transform", "AgX") not in VALID_VIEW_TRANSFORMS:
        errs.append(f"render.view_transform: invalid '{cfg.get('view_transform')}'.")
    for i, fx in enumerate(cfg.get("post_fx", [])):
        t = fx.get("type") if isinstance(fx, dict) else fx
        if t not in VALID_POST_FX:
            errs.append(f"post_fx[{i}]: unknown effect '{t}' (valid: {sorted(VALID_POST_FX)}).")
    return errs


def scene_mesh_bounds():
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("__studio_")]
    if not meshes:
        return mathutils.Vector((-0.5, -0.5, 0.0)), mathutils.Vector((0.5, 0.5, 1.0))
    pts = [o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box]
    return (mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def apply_compositor_post_fx(post_fx: List[Any]):
    if not post_fx: return
    sc = bpy.context.scene; sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear()
    rl, comp = nt.nodes.new("CompositorNodeRLayers"), nt.nodes.new("CompositorNodeComposite")
    curr = rl.outputs["Image"]
    for item in post_fx:
        fx = {"type": item} if isinstance(item, str) else dict(item)
        ft = fx["type"]
        if ft in ("bloom", "glare"):
            g = nt.nodes.new("CompositorNodeGlare"); g.glare_type = "FOG_GLOW"; g.quality = "HIGH"
            g.threshold = float(fx.get("threshold", 1.1)); g.mix = float(fx.get("mix", -0.6))
            nt.links.new(curr, g.inputs["Image"]); curr = g.outputs["Image"]
        elif ft == "chromatic_aberration":
            ld = nt.nodes.new("CompositorNodeLensdist"); ld.use_fit = True; ld.inputs["Dispersion"].default_value = float(fx.get("dispersion", 0.012))
            nt.links.new(curr, ld.inputs["Image"]); curr = ld.outputs["Image"]
        elif ft == "vignette":
            em = nt.nodes.new("CompositorNodeEllipseMask"); em.width = float(fx.get("width", 0.82)); em.height = float(fx.get("height", 0.82))
            bl = nt.nodes.new("CompositorNodeBlur"); bl.use_relative = True; bl.factor_x = bl.factor_y = 22.0
            mx = nt.nodes.new("CompositorNodeMixRGB"); mx.blend_type = "MULTIPLY"; mx.inputs["Fac"].default_value = float(fx.get("strength", 0.35))
            nt.links.new(em.outputs["Mask"], bl.inputs["Image"]); nt.links.new(curr, mx.inputs[1]); nt.links.new(bl.outputs["Image"], mx.inputs[2]); curr = mx.outputs["Image"]
        elif ft == "film_grain":
            td = bpy.data.textures.new("__grain_tex", type="NOISE"); tn = nt.nodes.new("CompositorNodeTexture"); tn.texture = td
            mx = nt.nodes.new("CompositorNodeMixRGB"); mx.blend_type = "OVERLAY"; mx.inputs["Fac"].default_value = float(fx.get("strength", 0.04))
            nt.links.new(curr, mx.inputs[1]); nt.links.new(tn.outputs["Color"], mx.inputs[2]); curr = mx.outputs["Image"]
        elif ft == "denoise":
            dn = nt.nodes.new("CompositorNodeDenoise"); nt.links.new(curr, dn.inputs["Image"]); curr = dn.outputs["Image"]
        elif ft == "sharpen":
            fl = nt.nodes.new("CompositorNodeFilter"); fl.filter_type = "SHARPEN"; fl.inputs["Fac"].default_value = float(fx.get("strength", 0.25))
            nt.links.new(curr, fl.inputs["Image"]); curr = fl.outputs["Image"]
        elif ft == "defocus":
            df = nt.nodes.new("CompositorNodeDefocus")
            df.use_zbuffer = bool(fx.get("use_zbuffer", True))
            df.f_stop = float(fx.get("f_stop", 2.8))
            df.blur_max = float(fx.get("blur_max", 16.0))
            nt.links.new(curr, df.inputs["Image"])
            if "Depth" in rl.outputs and "Z" in df.inputs:
                nt.links.new(rl.outputs["Depth"], df.inputs["Z"])
            curr = df.outputs["Image"]
        elif ft == "color_balance":
            cb = nt.nodes.new("CompositorNodeColorBalance")
            cb.correction_method = "LIFT_GAMMA_GAIN"
            cb.lift = tuple(float(v) for v in fx.get("lift", [1.0, 1.0, 1.0]))
            cb.gamma = tuple(float(v) for v in fx.get("gamma", [1.0, 1.0, 1.0]))
            cb.gain = tuple(float(v) for v in fx.get("gain", [1.0, 1.0, 1.0]))
            nt.links.new(curr, cb.inputs["Image"]); curr = cb.outputs["Image"]
    nt.links.new(curr, comp.inputs["Image"])


def setup_studio_render(bmin, bmax, preset="studio", lighting="studio_soft", focal_mm=50.0, hdr=None,
                        camera_spec=None, engine="cycles", view_transform="AgX", exposure=0.0,
                        post_fx=None, dof_fstop=0.0):
    sc = bpy.context.scene
    if engine == "eevee":
        for en in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try: sc.render.engine = en; break
            except Exception: pass
    elif engine == "workbench": sc.render.engine = "BLENDER_WORKBENCH"
    else:
        sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.use_adaptive_sampling = True; sc.cycles.use_denoising = True
        try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception: pass
        sc.cycles.samples = {"draft": 24, "studio": 64, "hero": 128}.get(preset, 64)
    try:
        sc.view_settings.view_transform = view_transform
        if view_transform == "AgX": sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception: sc.view_settings.view_transform = "Filmic"
    sc.view_settings.exposure = float(exposure)
    px = {"draft": 512, "studio": 800, "hero": 1200}.get(preset, 800)
    sc.render.resolution_x = sc.render.resolution_y = px
    center, size = (bmin + bmax) * 0.5, bmax - bmin
    max_dim = max(size.x, size.y, size.z, 1e-3)
    world = bpy.data.worlds.new("__studio_world"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if hdr and os.path.exists(hdr):
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(hdr)
        world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.04, 0.045, 0.06, 1.0) if lighting in ("studio_dark", "rim_dramatic") else (0.14, 0.15, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    bpy.ops.mesh.primitive_plane_add(size=max_dim * 12.0, location=(center.x, center.y, bmin.z - max_dim * 0.0005))
    cyc = bpy.context.active_object; cyc.name = "__studio_cyclorama"
    cyc_col = [0.06, 0.065, 0.075, 1.0] if lighting in ("studio_dark", "rim_dramatic") else [0.38, 0.39, 0.42, 1.0]
    cyc.data.materials.append(shader_graph.build_material("__studio_cyc_mat", {"base_color": cyc_col, "roughness": 0.40, "disable_bevel": True}, bevel_radius=0.0))
    def add_sb(name, off, pwr, col, sz):
        loc = center + mathutils.Vector(off) * max_dim
        ld = bpy.data.lights.new(name=name, type="AREA"); ld.shape = "RECTANGLE"; ld.size = sz * max_dim; ld.size_y = sz * 0.75 * max_dim; ld.energy = pwr * (max_dim ** 2) * 140.0; ld.color = col
        lo = bpy.data.objects.new(name=name, object_data=ld); sc.collection.objects.link(lo); lo.location = loc; lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
    add_sb("__studio_key", (1.8, -1.7, 2.1), 1.2, (1.0, 0.95, 0.88), 1.4)
    add_sb("__studio_fill", (-2.1, -1.2, 1.4), 0.55, (0.82, 0.90, 1.0), 1.6)
    add_sb("__studio_rim", (-0.8, 2.0, 1.7), 0.85, (0.90, 0.94, 1.0), 1.1)
    az_deg, el_deg = (38.0, 24.0) if not (camera_spec and "," in camera_spec) else tuple(float(v) for v in camera_spec.split(",", 1))
    az, el = math.radians(az_deg), math.radians(el_deg)
    cdir = mathutils.Vector((math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el))).normalized()
    cd = bpy.data.cameras.new("__studio_cam"); cd.lens = focal_mm; cd.sensor_width = 36.0
    co = bpy.data.objects.new("__studio_cam", cd); sc.collection.objects.link(co); sc.camera = co
    tan_h = math.tan(math.atan(36.0 / (2.0 * max(focal_mm, 12.0))))
    right = (-cdir).cross(mathutils.Vector((0, 0, 1))).normalized(); up = right.cross(-cdir).normalized()
    req = max_dim * 1.35
    for i in range(8):
        rel = mathutils.Vector((bmax.x if (i & 1) else bmin.x, bmax.y if (i & 2) else bmin.y, bmax.z if (i & 4) else bmin.z)) - center
        req = max(req, rel.dot(cdir) + max(abs(rel.dot(right)), abs(rel.dot(up))) / (tan_h * 0.80))
    co.location = center + cdir * req; co.rotation_euler = (center - co.location).to_track_quat("-Z", "Y").to_euler()
    if dof_fstop > 0.1: cd.dof.use_dof = True; cd.dof.focus_distance = req; cd.dof.aperture_fstop = dof_fstop
    if post_fx: apply_compositor_post_fx(post_fx)
