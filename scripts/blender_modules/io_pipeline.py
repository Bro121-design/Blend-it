"""Universal Blender I/O (.glb, .blend, .usd/.usdz, .abc, .fbx, .obj, .stl, .ply) & Managed bpy Escape Hatch."""
import os, runpy
try:
    import bpy
except ImportError:
    bpy = None


def import_asset(path: str):
    ext, ap = os.path.splitext(path)[1].lstrip(".").lower(), os.path.abspath(path)
    if ext in ("glb", "gltf"): bpy.ops.import_scene.gltf(filepath=ap)
    elif ext in ("usd", "usda", "usdc", "usdz"): bpy.ops.wm.usd_import(filepath=ap)
    elif ext == "abc": bpy.ops.wm.alembic_import(filepath=ap)
    elif ext == "fbx": bpy.ops.import_scene.fbx(filepath=ap)
    elif ext == "obj": bpy.ops.wm.obj_import(filepath=ap)
    elif ext == "stl": bpy.ops.wm.stl_import(filepath=ap)
    elif ext == "ply": bpy.ops.wm.ply_import(filepath=ap)
    elif ext == "blend": bpy.ops.wm.open_mainfile(filepath=ap)
    else: raise ValueError(f"Unsupported import format '.{ext}'")


def export_asset(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext, ap = os.path.splitext(path)[1].lstrip(".").lower(), os.path.abspath(path)
    if ext in ("glb", "gltf"): bpy.ops.export_scene.gltf(filepath=ap, export_format="GLB" if ext == "glb" else "GLTF_SEPARATE", export_apply=True, export_normals=True, export_materials="EXPORT")
    elif ext == "blend": bpy.ops.wm.save_as_mainfile(filepath=ap)
    elif ext in ("usd", "usdz"): bpy.ops.wm.usd_export(filepath=ap)
    elif ext == "abc": bpy.ops.wm.alembic_export(filepath=ap)
    elif ext == "fbx": bpy.ops.export_scene.fbx(filepath=ap)
    elif ext == "obj": bpy.ops.wm.obj_export(filepath=ap)
    elif ext == "stl": bpy.ops.wm.stl_export(filepath=ap)
    elif ext == "ply": bpy.ops.wm.ply_export(filepath=ap)
    else: raise ValueError(f"Unsupported export format '.{ext}'")


def run_escape_hatch_script(script_path: str):
    runpy.run_path(os.path.abspath(script_path), run_name="__main__")
