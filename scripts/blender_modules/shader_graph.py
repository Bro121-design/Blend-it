"""Layered Procedural Shader Graph Compiler & Calibrated Material Library."""
from typing import Any, Dict, List, Tuple
try:
    import bpy
except ImportError:
    bpy = None

MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "anodized_black": {"base_color": [0.045, 0.048, 0.055, 1.0], "metallic": 0.88, "roughness": 0.30, "noise_scale": 140.0, "bump_strength": 0.025},
    "brushed_aluminum": {"base_color": [0.76, 0.78, 0.81, 1.0], "metallic": 0.96, "roughness": 0.24, "anisotropic": 0.65, "noise_scale": 220.0, "bump_strength": 0.02},
    "bead_blasted_steel": {"base_color": [0.58, 0.61, 0.65, 1.0], "metallic": 0.92, "roughness": 0.36, "noise_scale": 300.0, "bump_strength": 0.04},
    "raw_brass": {"base_color": [0.82, 0.63, 0.28, 1.0], "metallic": 0.94, "roughness": 0.24, "noise_scale": 160.0, "bump_strength": 0.02},
    "matte_abs": {"base_color": [0.16, 0.17, 0.19, 1.0], "metallic": 0.0, "roughness": 0.52, "noise_scale": 240.0, "bump_strength": 0.035},
    "satin_ceramic": {"base_color": [0.78, 0.75, 0.71, 1.0], "metallic": 0.0, "roughness": 0.38, "coat_weight": 0.45, "noise_scale": 90.0, "bump_strength": 0.02},
    "clear_glass": {"base_color": [0.96, 0.98, 0.99, 1.0], "metallic": 0.0, "roughness": 0.04, "transmission": 0.95, "ior": 1.50},
    "amber_glass": {"base_color": [0.76, 0.36, 0.08, 1.0], "metallic": 0.0, "roughness": 0.06, "transmission": 0.92, "ior": 1.52},
    "walnut_wood": {"base_color": [0.22, 0.12, 0.06, 1.0], "metallic": 0.0, "roughness": 0.44, "coat_weight": 0.25, "tex_type": "wave", "noise_scale": 18.0, "bump_strength": 0.06},
    "woven_fabric": {"base_color": [0.22, 0.24, 0.27, 1.0], "metallic": 0.0, "roughness": 0.86, "sheen_weight": 0.45, "noise_scale": 420.0, "bump_strength": 0.12},
    "cotton_linen": {"base_color": [0.76, 0.72, 0.65, 1.0], "metallic": 0.0, "roughness": 0.82, "sheen_weight": 0.55, "noise_scale": 340.0, "bump_strength": 0.09},
    "silk": {"base_color": [0.68, 0.14, 0.18, 1.0], "metallic": 0.0, "roughness": 0.32, "anisotropic": 0.55, "sheen_weight": 0.75, "coat_weight": 0.15, "noise_scale": 480.0, "bump_strength": 0.03},
    "denim": {"base_color": [0.11, 0.18, 0.32, 1.0], "metallic": 0.0, "roughness": 0.88, "sheen_weight": 0.35, "tex_type": "wave", "noise_scale": 380.0, "bump_strength": 0.11},
    "velvet": {"base_color": [0.14, 0.06, 0.22, 1.0], "metallic": 0.0, "roughness": 0.78, "sheen_weight": 1.0, "sheen_roughness": 0.35, "noise_scale": 500.0, "bump_strength": 0.06},
    "leather": {"base_color": [0.24, 0.13, 0.08, 1.0], "metallic": 0.0, "roughness": 0.42, "coat_weight": 0.22, "tex_type": "voronoi", "noise_scale": 190.0, "bump_strength": 0.08},
    "emissive_led": {"base_color": [0.10, 0.90, 0.50, 1.0], "metallic": 0.0, "roughness": 0.20, "emissive": [0.15, 1.0, 0.55], "emissive_strength": 6.0},
}
VALID_SHADER_TYPES = {"principled", "glass", "toon", "emission", "volume"}
VALID_TEX_TYPES = {"noise", "voronoi", "wave", "brick", "checker", "gabor"}


def validate_material_spec(spec: Any, ctx: str = "material") -> List[str]:
    errs: List[str] = []
    if isinstance(spec, str):
        if spec not in MATERIAL_PRESETS:
            errs.append(f"{ctx}: unknown material preset '{spec}' (valid: {sorted(MATERIAL_PRESETS)}).")
        return errs
    if not isinstance(spec, dict):
        return [f"{ctx}: must be preset string or material dict."]
    p = spec.get("preset")
    if p is not None and p not in MATERIAL_PRESETS:
        errs.append(f"{ctx}: unknown material preset '{p}'.")
    st = spec.get("shader", "principled")
    if st not in VALID_SHADER_TYPES:
        errs.append(f"{ctx}: unsupported shader '{st}' (valid: {sorted(VALID_SHADER_TYPES)}).")
    tt = spec.get("tex_type")
    if tt is not None and tt not in VALID_TEX_TYPES:
        errs.append(f"{ctx}: unsupported tex_type '{tt}' (valid: {sorted(VALID_TEX_TYPES)}).")
    return errs


def _set_input(node, names: Tuple[str, ...], value):
    for nm in names:
        if nm in node.inputs:
            node.inputs[nm].default_value = value; return


def build_material(name: str, spec: Any, bevel_radius: float = 0.002):
    if isinstance(spec, str): cfg = dict(MATERIAL_PRESETS.get(spec, MATERIAL_PRESETS["matte_abs"]))
    elif isinstance(spec, dict):
        pn = spec.get("preset")
        cfg = dict(MATERIAL_PRESETS[pn]) if pn in MATERIAL_PRESETS else {}
        cfg.update(spec)
    else: cfg = dict(MATERIAL_PRESETS["matte_abs"])
    mat = bpy.data.materials.new(name=name); mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    st = cfg.get("shader", "principled")
    if st == "volume":
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        bc = cfg.get("base_color", [0.85, 0.88, 0.92, 1.0])
        _set_input(vol, ("Color",), tuple(bc if len(bc) == 4 else [*bc, 1.0]))
        _set_input(vol, ("Density",), float(cfg.get("density", 0.25)))
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"]); return mat
    if st == "toon":
        toon = nt.nodes.new("ShaderNodeBsdfToon")
        bc = cfg.get("base_color", [0.7, 0.7, 0.75, 1.0])
        _set_input(toon, ("Color",), tuple(bc if len(bc) == 4 else [*bc, 1.0]))
        nt.links.new(toon.outputs["BSDF"], out.inputs["Surface"]); return mat
    if st == "glass":
        gl = nt.nodes.new("ShaderNodeBsdfGlass")
        bc = cfg.get("base_color", [0.95, 0.98, 0.99, 1.0])
        _set_input(gl, ("Color",), tuple(bc if len(bc) == 4 else [*bc, 1.0]))
        _set_input(gl, ("Roughness",), float(cfg.get("roughness", 0.04)))
        _set_input(gl, ("IOR",), float(cfg.get("ior", 1.50)))
        nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"]); return mat
    if st == "emission":
        em_node = nt.nodes.new("ShaderNodeEmission")
        ec = cfg.get("emissive", cfg.get("base_color", [1.0, 1.0, 1.0, 1.0]))
        _set_input(em_node, ("Color",), tuple(ec if len(ec) == 4 else [*ec, 1.0]))
        _set_input(em_node, ("Strength",), float(cfg.get("emissive_strength", 4.0)))
        nt.links.new(em_node.outputs["Emission"], out.inputs["Surface"]); return mat
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bc = cfg.get("base_color", [0.72, 0.72, 0.75, 1.0])
    if len(bc) == 3: bc = [*bc, 1.0]
    _set_input(bsdf, ("Base Color",), tuple(bc))
    _set_input(bsdf, ("Metallic",), float(cfg.get("metallic", 0.0)))
    _set_input(bsdf, ("Roughness",), float(cfg.get("roughness", 0.45)))
    _set_input(bsdf, ("IOR",), float(cfg.get("ior", 1.5)))
    _set_input(bsdf, ("Transmission Weight", "Transmission"), float(cfg.get("transmission", 0.0)))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), float(cfg.get("coat_weight", 0.0)))
    _set_input(bsdf, ("Anisotropic",), float(cfg.get("anisotropic", 0.0)))
    _set_input(bsdf, ("Sheen Weight", "Sheen"), float(cfg.get("sheen_weight", 0.0)))
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), float(cfg.get("subsurface", 0.0)))
    if "emissive" in cfg:
        em = cfg["emissive"]
        _set_input(bsdf, ("Emission Color", "Emission"), (em[0], em[1], em[2], 1.0))
        _set_input(bsdf, ("Emission Strength",), float(cfg.get("emissive_strength", 2.0)))
    if float(cfg.get("cavity_grime", 0.0)) > 1e-4:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.samples = 8; ao.inputs["Distance"].default_value = float(cfg.get("cavity_distance", 0.04))
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs[6].default_value = tuple(bc); mix.inputs[7].default_value = tuple(cfg.get("grime_color", [0.18, 0.16, 0.14, 1.0]))
        nt.links.new(ao.outputs["AO"], mix.inputs["Factor"]); nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    bevel_node = None
    if bevel_radius > 1e-5 and not cfg.get("disable_bevel", False):
        bevel_node = nt.nodes.new("ShaderNodeBevel"); bevel_node.samples = 4; bevel_node.inputs["Radius"].default_value = bevel_radius
    bump_str = float(cfg.get("bump_strength", 0.0))
    if bump_str > 1e-4:
        tc = nt.nodes.new("ShaderNodeTexCoord"); tt, scale = cfg.get("tex_type", "noise"), float(cfg.get("noise_scale", 160.0))
        if tt == "voronoi": tex = nt.nodes.new("ShaderNodeTexVoronoi"); tex.inputs["Scale"].default_value = scale; osock = tex.outputs["Distance"]
        elif tt == "wave": tex = nt.nodes.new("ShaderNodeTexWave"); tex.inputs["Scale"].default_value = scale; osock = tex.outputs["Fac"]
        elif tt == "brick": tex = nt.nodes.new("ShaderNodeTexBrick"); tex.inputs["Scale"].default_value = scale; osock = tex.outputs["Fac"]
        elif tt == "checker": tex = nt.nodes.new("ShaderNodeTexChecker"); tex.inputs["Scale"].default_value = scale; osock = tex.outputs["Fac"]
        elif tt == "gabor":
            try:
                tex = nt.nodes.new("ShaderNodeTexGabor"); tex.inputs["Scale"].default_value = scale; osock = tex.outputs["Value"]
            except Exception:
                tex = nt.nodes.new("ShaderNodeTexNoise"); tex.inputs["Scale"].default_value = scale; tex.inputs["Detail"].default_value = 6.0; osock = tex.outputs["Fac"]
        else: tex = nt.nodes.new("ShaderNodeTexNoise"); tex.inputs["Scale"].default_value = scale; tex.inputs["Detail"].default_value = 6.0; osock = tex.outputs["Fac"]
        nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = bump_str; bump.inputs["Distance"].default_value = max(bevel_radius * 0.4, 0.0005)
        nt.links.new(osock, bump.inputs["Height"])
        if bevel_node is not None: nt.links.new(bevel_node.outputs["Normal"], bump.inputs["Normal"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif bevel_node is not None:
        nt.links.new(bevel_node.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def inject_bevel_into_imported_materials(bevel_radius: float):
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree: continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf or bsdf.inputs["Normal"].is_linked: continue
        bevel = nt.nodes.new("ShaderNodeBevel"); bevel.samples = 4; bevel.inputs["Radius"].default_value = bevel_radius
        nt.links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])
