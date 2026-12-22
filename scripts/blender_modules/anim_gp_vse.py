"""Grease Pencil Automatic Line Art & Turntable / Keyframe MP4 Animation."""
import math, os
from typing import Any, Dict, List
try:
    import bpy
except ImportError:
    bpy = None


def validate_anim_gp_spec(recipe: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if recipe.get("grease_pencil_line_art") is not None and not isinstance(recipe["grease_pencil_line_art"], dict):
        errs.append("grease_pencil_line_art must be a JSON object.")
    anim = recipe.get("animation")
    if anim is not None:
        if not isinstance(anim, dict) or anim.get("mode", "turntable") not in {"turntable", "keyframes"}:
            errs.append("animation must be an object with mode 'turntable' or 'keyframes'.")
        elif anim.get("mode") == "keyframes" and not isinstance(anim.get("keyframes"), list):
            errs.append("animation with mode 'keyframes' requires a `keyframes` list.")
    return errs


def setup_grease_pencil_line_art(spec: Dict[str, Any]):
    if not spec or not spec.get("enabled", True):
        return None
    try:
        bpy.ops.object.grease_pencil_add(type="LINEART_SCENE")
    except Exception:
        return None
    gp = bpy.context.active_object
    for m in gp.modifiers:
        if "LINEART" in m.type and hasattr(m, "thickness"):
            m.thickness = int(spec.get("thickness", 18))
    return gp


def setup_animation(anim_spec: Dict[str, Any], out_video: str, unit_scale: float = 0.001):
    sc = bpy.context.scene
    frames = int(anim_spec.get("frames", 60))
    sc.frame_start = 1
    sc.frame_end = frames
    sc.render.fps = int(anim_spec.get("fps", 24))
    mode = anim_spec.get("mode", "turntable")
    if mode == "turntable" and sc.camera is not None:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
        piv = bpy.context.active_object
        sc.camera.parent = piv
        piv.rotation_euler = (0, 0, 0)
        piv.keyframe_insert(data_path="rotation_euler", frame=1)
        piv.rotation_euler = (0, 0, math.radians(360.0))
        piv.keyframe_insert(data_path="rotation_euler", frame=frames + 1)
    elif mode == "keyframes":
        for kf in anim_spec.get("keyframes", []):
            obj_name = kf.get("object")
            obj = bpy.data.objects.get(obj_name) if obj_name else sc.camera
            if obj is None:
                continue
            fr = int(kf.get("frame", 1))
            if "location" in kf:
                obj.location = tuple(float(v) * unit_scale for v in kf["location"])
                obj.keyframe_insert(data_path="location", frame=fr)
            if "rotation_deg" in kf:
                obj.rotation_euler = tuple(math.radians(float(v)) for v in kf["rotation_deg"])
                obj.keyframe_insert(data_path="rotation_euler", frame=fr)
            if "scale" in kf:
                obj.scale = tuple(float(v) for v in kf["scale"])
                obj.keyframe_insert(data_path="scale", frame=fr)
    os.makedirs(os.path.dirname(os.path.abspath(out_video)), exist_ok=True)
    sc.render.image_settings.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.filepath = os.path.abspath(out_video)
    bpy.ops.render.render(animation=True)
