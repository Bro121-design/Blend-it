"""Full Blender Physics Suite: Cloth, Collision, Rigid Body, Soft Body, Fluid, Ocean & 13 Force Fields."""
import math
from typing import Any, Dict, List
try:
    import bpy
except ImportError:
    bpy = None

CLOTH_PRESETS: Dict[str, Dict[str, Any]] = {
    "cotton": {"mass": 0.30, "tension_stiffness": 15.0, "compression_stiffness": 15.0, "shear_stiffness": 15.0, "bending_stiffness": 0.5, "air_damping": 1.0},
    "silk": {"mass": 0.15, "tension_stiffness": 5.0, "compression_stiffness": 5.0, "shear_stiffness": 5.0, "bending_stiffness": 0.05, "air_damping": 1.4},
    "denim": {"mass": 0.85, "tension_stiffness": 40.0, "compression_stiffness": 40.0, "shear_stiffness": 40.0, "bending_stiffness": 10.0, "air_damping": 1.0},
    "leather": {"mass": 0.95, "tension_stiffness": 80.0, "compression_stiffness": 80.0, "shear_stiffness": 80.0, "bending_stiffness": 40.0, "air_damping": 1.0},
    "velvet": {"mass": 0.45, "tension_stiffness": 18.0, "compression_stiffness": 18.0, "shear_stiffness": 18.0, "bending_stiffness": 1.2, "air_damping": 1.2},
}
FORCE_FIELD_TYPES = {"FORCE", "WIND", "VORTEX", "MAGNET", "HARMONIC", "CHARGE", "LENNARDJ", "TEXTURE", "GUIDE", "BOID", "TURBULENCE", "DRAG", "FLUID_FLOW"}
VALID_PHYSICS_TYPES = {"cloth", "collision", "rigid_body", "soft_body", "fluid", "ocean"}


def validate_physics_spec(spec: Dict[str, Any], ctx: str = "physics") -> List[str]:
    errs: List[str] = []
    if not isinstance(spec, dict):
        return [f"{ctx}: must be a JSON object."]
    pt = spec.get("type")
    if pt not in VALID_PHYSICS_TYPES:
        errs.append(f"{ctx}: unknown physics type '{pt}'.")
    if pt == "cloth" and spec.get("preset", "cotton") not in CLOTH_PRESETS:
        errs.append(f"{ctx}: unknown cloth preset '{spec.get('preset')}'.")
    return errs


def validate_force_field(spec: Dict[str, Any], idx: int) -> List[str]:
    ft = str(spec.get("type", "WIND")).upper()
    return [f"force_fields[{idx}]: unknown type '{ft}'."] if ft not in FORCE_FIELD_TYPES else []


def apply_physics(obj, spec: Dict[str, Any], unit_scale: float):
    pt = spec["type"]
    if pt == "cloth":
        mod = obj.modifiers.new("Cloth", "CLOTH")
        s, p = mod.settings, CLOTH_PRESETS.get(spec.get("preset", "cotton"), CLOTH_PRESETS["cotton"])
        s.quality = int(spec.get("quality", 8))
        for k, v in p.items():
            setattr(s, k, float(spec.get(k, v)))
        col = mod.collision_settings
        col.use_collision = True
        col.distance_min = float(spec.get("collision_distance", 2.0)) * unit_scale
        col.use_self_collision = bool(spec.get("self_collision", True))
        return mod
    elif pt == "collision":
        mod = obj.modifiers.new("Collision", "COLLISION")
        obj.collision.thickness_outer = float(spec.get("thickness_outer", 2.0)) * unit_scale
        obj.collision.cloth_friction = float(spec.get("friction", 12.0))
        return mod
    elif pt == "rigid_body":
        bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
        bpy.ops.rigidbody.object_add(type=str(spec.get("rb_type", "ACTIVE")).upper())
        obj.rigid_body.mass = float(spec.get("mass", 1.0))
        if "friction" in spec:
            obj.rigid_body.friction = float(spec["friction"])
        if "restitution" in spec:
            obj.rigid_body.restitution = float(spec["restitution"])
        return None
    elif pt == "soft_body":
        mod = obj.modifiers.new("Softbody", "SOFT_BODY")
        sb = getattr(mod, "settings", None)
        if sb is not None:
            sb.mass = float(spec.get("mass", 1.0))
            sb.use_goal = bool(spec.get("use_goal", False))
            sb.goal_spring = float(spec.get("goal_spring", 0.5))
            sb.pull = float(spec.get("pull", 0.5))
            sb.push = float(spec.get("push", 0.5))
        return mod
    elif pt == "ocean":
        mod = obj.modifiers.new("Ocean", "OCEAN")
        mod.resolution = int(spec.get("resolution", 8))
        mod.spatial_size = int(spec.get("spatial_size", 50))
        mod.wave_scale = float(spec.get("wave_scale", 1.0))
        mod.choppiness = float(spec.get("choppiness", 1.0))
        return mod
    elif pt == "fluid":
        mod = obj.modifiers.new("Fluid", "FLUID")
        ft = str(spec.get("fluid_type", "DOMAIN")).upper()
        mod.fluid_type = ft
        if ft == "DOMAIN" and hasattr(mod, "domain_settings"):
            ds = mod.domain_settings
            ds.domain_type = str(spec.get("domain_type", "LIQUID")).upper()
            ds.resolution_max = int(spec.get("resolution_max", 64))
        elif ft == "FLOW" and hasattr(mod, "flow_settings"):
            fs = mod.flow_settings
            fs.flow_type = str(spec.get("flow_type", "LIQUID")).upper()
            fs.flow_behavior = str(spec.get("flow_behavior", "INFLOW")).upper()
        return mod
    return None


def add_force_field(spec: Dict[str, Any], unit_scale: float):
    ft = str(spec.get("type", "WIND")).upper()
    bpy.ops.object.effector_add(
        type=ft,
        location=tuple(v * unit_scale for v in spec.get("location", [0, 0, 0])),
        rotation=tuple(math.radians(v) for v in spec.get("rotation_deg", [0, 0, 0])),
    )
    o = bpy.context.active_object
    o.field.strength = float(spec.get("strength", 5.0))
    return o


def bake_simulation_to_frame(end_frame: int):
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = max(1, int(end_frame))
    try:
        bpy.ops.ptcache.bake_all(bake=True)
        sc.frame_set(sc.frame_end)
    except Exception:
        for f in range(1, sc.frame_end + 1):
            sc.frame_set(f)
    bpy.context.view_layer.update()
