"""Procedural Geometry Nodes Presets & Generic JSON Node-Graph Compiler."""
import math
from typing import Any, Dict, List
try:
    import bpy
except ImportError:
    bpy = None

VALID_GN_PRESETS = {"scatter_on_surface", "curve_to_mesh", "sdf_voxel_boolean", "radial_array", "custom_graph"}


def validate_geo_nodes_spec(spec: Dict[str, Any], ctx: str = "geo_nodes") -> List[str]:
    errs: List[str] = []
    if not isinstance(spec, dict):
        return [f"{ctx}: must be a JSON object."]
    preset = spec.get("preset")
    if preset not in VALID_GN_PRESETS:
        errs.append(f"{ctx}: unsupported preset '{preset}'.")
    if preset == "scatter_on_surface" and not spec.get("instance_object"):
        errs.append(f"{ctx}: scatter_on_surface requires `instance_object`.")
    if preset == "custom_graph" and not isinstance(spec.get("nodes"), list):
        errs.append(f"{ctx}: custom_graph requires a `nodes` list.")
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
        dist = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
        dist.distribute_method = "POISSON"
        dist.inputs["Distance Min"].default_value = float(spec.get("min_distance", 12.0)) * unit_scale
        dist.inputs["Density Max"].default_value = float(spec.get("density", 250.0))
        oinfo = ng.nodes.new("GeometryNodeObjectInfo")
        oinfo.inputs["Object"].default_value = created[spec["instance_object"]]
        iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
        realize = ng.nodes.new("GeometryNodeRealizeInstances")
        join = ng.nodes.new("GeometryNodeJoinGeometry")
        ng.links.new(gin.outputs["Geometry"], dist.inputs["Mesh"])
        ng.links.new(dist.outputs["Points"], iop.inputs["Points"])
        ng.links.new(dist.outputs["Rotation"], iop.inputs["Rotation"])
        ng.links.new(oinfo.outputs["Geometry"], iop.inputs["Instance"])
        ng.links.new(iop.outputs["Instances"], realize.inputs["Geometry"])
        if spec.get("keep_base", True):
            ng.links.new(gin.outputs["Geometry"], join.inputs["Geometry"])
        ng.links.new(realize.outputs["Geometry"], join.inputs["Geometry"])
        ng.links.new(join.outputs["Geometry"], gout.inputs["Geometry"])

    elif preset == "curve_to_mesh":
        prof = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
        prof.inputs["Resolution"].default_value = int(spec.get("resolution", 16))
        prof.inputs["Radius"].default_value = float(spec.get("radius", 3.0)) * unit_scale
        c2m = ng.nodes.new("GeometryNodeCurveToMesh")
        if "Fill Caps" in c2m.inputs:
            c2m.inputs["Fill Caps"].default_value = bool(spec.get("fill_caps", True))
        ng.links.new(gin.outputs["Geometry"], c2m.inputs["Curve"])
        ng.links.new(prof.outputs["Curve"], c2m.inputs["Profile Curve"])
        ng.links.new(c2m.outputs["Mesh"], gout.inputs["Geometry"])

    elif preset == "radial_array":
        circ = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
        circ.inputs["Resolution"].default_value = max(2, int(spec.get("count", 8)))
        circ.inputs["Radius"].default_value = float(spec.get("radius", 40.0)) * unit_scale
        c2p = ng.nodes.new("GeometryNodeCurveToPoints")
        c2p.mode = "EVALUATED"
        iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
        realize = ng.nodes.new("GeometryNodeRealizeInstances")
        ng.links.new(circ.outputs["Curve"], c2p.inputs["Curve"])
        ng.links.new(c2p.outputs["Points"], iop.inputs["Points"])
        if spec.get("align_rotation", True) and "Rotation" in c2p.outputs:
            ng.links.new(c2p.outputs["Rotation"], iop.inputs["Rotation"])
        inst_name = spec.get("instance_object")
        if inst_name and inst_name in created:
            oinfo = ng.nodes.new("GeometryNodeObjectInfo")
            oinfo.inputs["Object"].default_value = created[inst_name]
            ng.links.new(oinfo.outputs["Geometry"], iop.inputs["Instance"])
        else:
            ng.links.new(gin.outputs["Geometry"], iop.inputs["Instance"])
        ng.links.new(iop.outputs["Instances"], realize.inputs["Geometry"])
        ng.links.new(realize.outputs["Geometry"], gout.inputs["Geometry"])

    elif preset == "sdf_voxel_boolean":
        m2v = ng.nodes.new("GeometryNodeMeshToVolume")
        m2v.resolution_mode = "VOXEL_SIZE"
        m2v.inputs["Voxel Size"].default_value = float(spec.get("voxel_size", 2.0)) * unit_scale
        v2m = ng.nodes.new("GeometryNodeVolumeToMesh")
        v2m.inputs["Adaptivity"].default_value = float(spec.get("adaptivity", 0.05))
        src_out = gin.outputs["Geometry"]
        target_name = spec.get("target")
        if target_name and target_name in created:
            oinfo = ng.nodes.new("GeometryNodeObjectInfo")
            oinfo.inputs["Object"].default_value = created[target_name]
            join = ng.nodes.new("GeometryNodeJoinGeometry")
            ng.links.new(src_out, join.inputs["Geometry"])
            ng.links.new(oinfo.outputs["Geometry"], join.inputs["Geometry"])
            src_out = join.outputs["Geometry"]
        ng.links.new(src_out, m2v.inputs["Mesh"])
        ng.links.new(m2v.outputs["Volume"], v2m.inputs["Volume"])
        ng.links.new(v2m.outputs["Mesh"], gout.inputs["Geometry"])

    elif preset == "custom_graph":
        node_map = {"INPUT": gin, "OUTPUT": gout}
        for nspec in spec.get("nodes", []):
            nd = ng.nodes.new(nspec["type"])
            nid = nspec.get("id", nspec["type"])
            node_map[nid] = nd
            for prop, val in nspec.get("props", {}).items():
                if hasattr(nd, prop):
                    setattr(nd, prop, val)
            for sock_name, val in nspec.get("inputs", {}).items():
                if sock_name in nd.inputs:
                    nd.inputs[sock_name].default_value = val
        links = spec.get("links", [])
        if links:
            for lk in links:
                fn = node_map[lk["from_node"]]
                tn = node_map[lk["to_node"]]
                ng.links.new(fn.outputs[lk["from_socket"]], tn.inputs[lk["to_socket"]])
        else:
            ng.links.new(gin.outputs["Geometry"], gout.inputs["Geometry"])

    return mod
