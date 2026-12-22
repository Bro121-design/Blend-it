"""Generic 54-Modifier Dispatcher, Primitives, bmesh Edit Ops & UV Unwrap."""
import math
from typing import Any, Dict, List
try:
    import bpy, bmesh
except ImportError:
    bpy = bmesh = None

VALID_PRIMITIVES = {"cube", "cylinder", "uv_sphere", "ico_sphere", "torus", "cone", "plane", "grid", "monkey", "text", "curve_bezier"}
MODIFIER_TYPE_MAP: Dict[str, str] = {
    "array": "ARRAY", "bevel": "BEVEL", "boolean": "BOOLEAN", "build": "BUILD", "decimate": "DECIMATE",
    "edge_split": "EDGE_SPLIT", "geometry_nodes": "NODES", "mask": "MASK", "mirror": "MIRROR",
    "multires": "MULTIRES", "remesh": "REMESH", "screw": "SCREW", "skin": "SKIN", "solidify": "SOLIDIFY",
    "subsurf": "SUBSURF", "triangulate": "TRIANGULATE", "volume_to_mesh": "VOLUME_TO_MESH", "weld": "WELD", "wireframe": "WIREFRAME",
    "armature": "ARMATURE", "cast": "CAST", "curve": "CURVE", "displace": "DISPLACE", "hook": "HOOK",
    "laplacian_deform": "LAPLACIANDEFORM", "lattice": "LATTICE", "mesh_deform": "MESH_DEFORM",
    "shrinkwrap": "SHRINKWRAP", "simple_deform": "SIMPLE_DEFORM", "smooth": "SMOOTH",
    "corrective_smooth": "CORRECTIVE_SMOOTH", "laplacian_smooth": "LAPLACIANSMOOTH",
    "surface_deform": "SURFACE_DEFORM", "warp": "WARP", "wave": "WAVE",
    "data_transfer": "DATA_TRANSFER", "mesh_cache": "MESH_CACHE", "mesh_sequence_cache": "MESH_SEQUENCE_CACHE",
    "normal_edit": "NORMAL_EDIT", "weighted_normal": "WEIGHTED_NORMAL", "uv_project": "UV_PROJECT",
    "uv_warp": "UV_WARP", "vertex_weight_edit": "VERTEX_WEIGHT_EDIT", "vertex_weight_mix": "VERTEX_WEIGHT_MIX",
    "vertex_weight_proximity": "VERTEX_WEIGHT_PROXIMITY",
    "cloth": "CLOTH", "collision": "COLLISION", "dynamic_paint": "DYNAMIC_PAINT", "explode": "EXPLODE",
    "fluid": "FLUID", "ocean": "OCEAN", "particle_instance": "PARTICLE_INSTANCE",
    "particle_system": "PARTICLE_SYSTEM", "soft_body": "SOFT_BODY",
}
VALID_EDIT_OPS = {"recalc_normals", "merge_by_distance", "convex_hull", "bisect", "subdivide", "triangulate", "tris_to_quads"}
VALID_UV_MODES = {"smart_project", "angle_based", "cube_project", "cylinder_project", "sphere_project", "none"}


def validate_object_spec(obj: Dict[str, Any], idx: int) -> List[str]:
    errs: List[str] = []
    name = obj.get("name", f"objects[{idx}]")
    if obj.get("primitive") not in VALID_PRIMITIVES:
        errs.append(f"Object '{name}': unsupported primitive '{obj.get('primitive')}' (valid: {sorted(VALID_PRIMITIVES)}).")
    for mi, mod in enumerate(obj.get("modifiers", [])):
        mt = mod.get("type")
        if mt not in MODIFIER_TYPE_MAP:
            errs.append(f"Object '{name}' modifier[{mi}]: unknown modifier '{mt}'.")
        if mt == "boolean" and not mod.get("target"):
            errs.append(f"Object '{name}' boolean modifier[{mi}] missing `target`.")
    for ei, eop in enumerate(obj.get("edit_ops", [])):
        et = eop.get("type") if isinstance(eop, dict) else eop
        if et not in VALID_EDIT_OPS:
            errs.append(f"Object '{name}' edit_ops[{ei}]: unknown edit op '{et}'.")
    if obj.get("uv", "smart_project") not in VALID_UV_MODES:
        errs.append(f"Object '{name}': invalid uv mode.")
    return errs


def create_primitive(spec: Dict[str, Any], unit_scale: float):
    prim, p = spec["primitive"], spec.get("params", {})
    loc = [float(v) * unit_scale for v in spec.get("location", [0, 0, 0])]
    rot = [math.radians(float(v)) for v in spec.get("rotation_deg", [0, 0, 0])]
    if prim == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot); obj = bpy.context.active_object
        sz = spec.get("size", [100, 100, 100]); obj.scale = (sz[0]*unit_scale, sz[1]*unit_scale, sz[2]*unit_scale)
    elif prim == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=int(p.get("segments", 48)), radius=float(p.get("radius", 50.0))*unit_scale, depth=float(p.get("depth", 100.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "uv_sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=int(p.get("segments", 48)), ring_count=int(p.get("rings", 24)), radius=float(p.get("radius", 50.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "ico_sphere":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=int(p.get("subdivisions", 3)), radius=float(p.get("radius", 50.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "torus":
        bpy.ops.mesh.primitive_torus_add(major_segments=int(p.get("major_segments", 48)), minor_segments=int(p.get("minor_segments", 20)), major_radius=float(p.get("major_radius", 50.0))*unit_scale, minor_radius=float(p.get("minor_radius", 12.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=int(p.get("segments", 48)), radius1=float(p.get("radius1", 50.0))*unit_scale, radius2=float(p.get("radius2", 10.0))*unit_scale, depth=float(p.get("depth", 100.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "grid":
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=int(p.get("x_subdivisions", 32)), y_subdivisions=int(p.get("y_subdivisions", 32)), size=float(p.get("size", 200.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "monkey":
        bpy.ops.mesh.primitive_monkey_add(size=float(p.get("size", 100.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    elif prim == "text":
        bpy.ops.object.text_add(location=loc, rotation=rot); obj = bpy.context.active_object
        obj.data.body = str(p.get("body", spec.get("text", "Blend It")))
        obj.data.size = float(p.get("size", 20.0)) * unit_scale
        obj.data.extrude = float(p.get("extrude", 2.0)) * unit_scale
        obj.data.bevel_depth = float(p.get("bevel_depth", 0.3)) * unit_scale
        if p.get("convert_to_mesh", True):
            bpy.ops.object.convert(target="MESH")
    elif prim == "curve_bezier":
        bpy.ops.curve.primitive_bezier_curve_add(radius=float(p.get("radius", 50.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
        obj.data.bevel_depth = float(p.get("bevel_depth", 0.0)) * unit_scale
        obj.data.resolution_u = int(p.get("resolution_u", 24))
    else:
        bpy.ops.mesh.primitive_plane_add(size=float(p.get("size", 100.0))*unit_scale, location=loc, rotation=rot); obj = bpy.context.active_object
    obj.name = spec["name"]
    if "scale" in spec:
        sc = spec["scale"]; obj.scale = (obj.scale.x*sc[0], obj.scale.y*sc[1], obj.scale.z*sc[2])
    if obj.type == "MESH":
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if spec.get("smooth", True):
            bpy.ops.object.shade_smooth()
    return obj


def apply_bmesh_edit_ops(obj, edit_ops: List[Any], unit_scale: float):
    if not edit_ops or obj.type != "MESH":
        return
    bm = bmesh.new(); bm.from_mesh(obj.data)
    for item in edit_ops:
        op = {"type": item} if isinstance(item, str) else dict(item)
        t = op["type"]
        if t == "recalc_normals":
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        elif t == "merge_by_distance":
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=float(op.get("dist", 0.05))*unit_scale)
        elif t == "convex_hull":
            bmesh.ops.convex_hull(bm, input=bm.verts)
        elif t == "bisect":
            plane_co = tuple(float(v)*unit_scale for v in op.get("plane_co", [0.0, 0.0, 0.0]))
            plane_no = tuple(float(v) for v in op.get("plane_no", [0.0, 0.0, 1.0]))
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            bmesh.ops.bisect_plane(
                bm, geom=geom, plane_co=plane_co, plane_no=plane_no,
                clear_inner=bool(op.get("clear_inner", False)),
                clear_outer=bool(op.get("clear_outer", True)),
            )
        elif t == "subdivide":
            bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=int(op.get("cuts", 2)), use_grid_fill=True)
        elif t == "triangulate":
            bmesh.ops.triangulate(bm, faces=bm.faces)
        elif t == "tris_to_quads":
            bmesh.ops.join_triangles(bm, faces=bm.faces)
    bm.to_mesh(obj.data); bm.free(); obj.data.update()


def add_modifier_generic(obj, m_idx: int, m: Dict[str, Any], created: Dict[str, Any], unit_scale: float):
    mt = m["type"]
    mod = obj.modifiers.new(f"{MODIFIER_TYPE_MAP[mt]}_{m_idx}", MODIFIER_TYPE_MAP[mt])
    if mt == "bevel":
        mod.width = float(m.get("width", 2.0))*unit_scale; mod.segments = int(m.get("segments", 3)); mod.limit_method = m.get("limit_method", "ANGLE")
    elif mt == "subsurf":
        mod.levels = mod.render_levels = int(m.get("levels", 2))
    elif mt == "solidify":
        mod.thickness = float(m.get("thickness", 3.0))*unit_scale; mod.offset = float(m.get("offset", -1.0))
    elif mt == "array":
        mod.count = int(m.get("count", 3))
        if "offset" in m:
            mod.use_relative_offset = False; mod.use_constant_offset = True; mod.constant_offset_displace = tuple(v*unit_scale for v in m["offset"])
    elif mt == "mirror":
        ax = str(m.get("axis", "x")).lower(); mod.use_axis = ("x" in ax, "y" in ax, "z" in ax)
    elif mt == "boolean":
        mod.operation = str(m.get("operation", "DIFFERENCE")).upper(); mod.object = created[m["target"]]
    for k, v in m.get("props", {}).items():
        if hasattr(mod, k):
            setattr(mod, k, v)
    return mod


def apply_uv_unwrap(obj, mode: str = "smart_project"):
    if mode == "none" or obj.type != "MESH":
        return
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    try:
        if mode == "angle_based":
            bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.02)
        elif mode == "cube_project":
            bpy.ops.uv.cube_project(cube_size=1.0)
        elif mode == "cylinder_project":
            bpy.ops.uv.cylinder_project()
        elif mode == "sphere_project":
            bpy.ops.uv.sphere_project()
        else:
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
