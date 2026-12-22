"""Procedural Geometry Nodes Presets & Generic JSON Node-Graph Compiler."""
from typing import Any, Dict, List
try:
    import bpy
except ImportError:
    bpy = None

VALID_GN_PRESETS = {"scatter_on_surface", "curve_to_mesh", "sdf_voxel_boolean", "radial_array", "custom_graph"}


def validate_geo_nodes_spec(spec: Dict[str, Any], ctx: str = "geo_nodes") -> List[str]:
    errs: List[str] = []
    if not isinstance(spec, dict): return [f"{ctx}: must be a JSON object."]
    preset = spec.get("preset")
    if preset not in VALID_GN_PRESETS: errs.append(f"{ctx}: unsupported preset '{preset}'.")
    if preset == "scatter_on_surface" and not spec.get("instance_object"): errs.append(f"{ctx}: scatter_on_surface requires `instance_object`.")
    if preset == "custom_graph" and not isinstance(spec.get("nodes"), list): errs.append(f"{ctx}: custom_graph requires a `nodes` list.")
    return errs


def apply_geo_nodes(obj, spec: Dict[str, Any], created: Dict[str, Any], unit_scale: float):
    preset = spec["preset"]
    mod = obj.modifiers.new(name=f"GN_{preset}", type="NODES")
    ng = bpy.data.node_groups.new(name=f"GNTree_{obj.name}_{preset}", type="GeometryNodeTree")
    mod.node_group = ng
    if hasattr(ng, "interface"):
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, gout = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    if preset == "scatter_on_surface":
        dist = ng.nodes.new("GeometryNodeDistributePointsOnFaces"); dist.distribute_method = "POISSON"
        dist.inputs["Distance Min"].default_value = float(spec.get("min_distance", 12.0))*unit_scale
        dist.inputs["Density Max"].default_value = float(spec.get("density", 250.0))
        oinfo = ng.nodes.new("GeometryNodeObjectInfo"); oinfo.inputs["Object"].default_value = created[spec["instance_object"]]
        iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
        realize, join = ng.nodes.new("GeometryNodeRealizeInstances"), ng.nodes.new("GeometryNodeJoinGeometry")
        ng.links.new(gin.outputs["Geometry"], dist.inputs["Mesh"])
        ng.links.new(dist.outputs["Points"], iop.inputs["Points"]); ng.links.new(dist.outputs["Rotation"], iop.inputs["Rotation"])
        ng.links.new(oinfo.outputs["Geometry"], iop.inputs["Instance"]); ng.links.new(iop.outputs["Instances"], realize.inputs["Geometry"])
        if spec.get("keep_base", True): ng.links.new(gin.outputs["Geometry"], join.inputs["Geometry"])
        ng.links.new(realize.outputs["Geometry"], join.inputs["Geometry"]); ng.links.new(join.outputs["Geometry"], gout.inputs["Geometry"])
    return mod
