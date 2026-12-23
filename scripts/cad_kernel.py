#!/usr/bin/env python3
"""Blend It v3.0 Standalone — Pure-Python Exact Manifold CAD Kernel & Blueprint Generator.

Powered by `manifold3d` (Apache-2.0 exact manifold CSG) and `trimesh` (MIT export).
Zero Node.js, zero npm, zero external CAD CLI required.

Coordinate convention inside `.blendit.py` scripts:
  - Units: millimeters (mm)
  - Axes:  Z-up (right-handed: +X right, +Y back/depth, +Z up)

Export conventions:
  - `.glb`: converted to meters (mm / 1000.0) and Y-up (x' = x, y' = z, z' = -y; det = +1)
  - `.stl`, `.3mf`, `.obj`: preserved in millimeters (Z-up) for 3D printing & CAD tools
  - `_blueprint.svg`: crisp 4-view orthographic engineering blueprint with crease/silhouette edges & mm dimensions
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import manifold3d as m3d
import numpy as np
import trimesh


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb_srgb_to_linear(rgb: Sequence[float]) -> List[float]:
    return [_srgb_to_linear(rgb[0]), _srgb_to_linear(rgb[1]), _srgb_to_linear(rgb[2])]


def _ensure_vec3(v: Sequence[float], default_z: float = 0.0) -> Tuple[float, float, float]:
    if len(v) == 2:
        return (float(v[0]), float(v[1]), float(default_z))
    if len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    raise ValueError(f"Expected 2 or 3 numeric components, got {v!r}")


def _circle_quality(segs: int) -> int:
    return max(3, int(segs))


def _dedupe_contour(pts: Sequence[Tuple[float, float]], eps: float = 1e-7) -> List[List[float]]:
    out: List[List[float]] = []
    for p in pts:
        x, y = float(p[0]), float(p[1])
        if not out or math.hypot(x - out[-1][0], y - out[-1][1]) > eps:
            out.append([x, y])
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _signed_area_2d(pts: Sequence[Sequence[float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _catmull_rom_subdivide_closed(
    pts: Sequence[Sequence[float]],
    steps_per_seg: int = 6,
    corner_deg: float = 65.0,
) -> List[List[float]]:
    """Subdivide a closed 2D (r, z) contour with corner-preserving Catmull-Rom splines.

    Keeps segments meeting at sharp turns (>= corner_deg) or touching the r=0 axis linear so
    flat bases and crisp rims never bow or self-intersect while curved walls turn smooth.
    """
    n = len(pts)
    if n < 4 or steps_per_seg < 2:
        return [[float(p[0]), float(p[1])] for p in pts]

    cos_thresh = math.cos(math.radians(float(corner_deg)))
    is_sharp: List[bool] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        if p_curr[0] <= 1e-6:
            is_sharp.append(True)
            continue
        ax, ay = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        bx, by = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        if la < 1e-9 or lb < 1e-9:
            is_sharp.append(True)
            continue
        dot_ab = (ax * bx + ay * by) / (la * lb)
        is_sharp.append(dot_ab < cos_thresh)

    out: List[List[float]] = []
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        # Keep edge linear if both endpoints are sharp (flat base, rim lip, axis segment)
        if is_sharp[i] and is_sharp[(i + 1) % n]:
            out.append([float(p1[0]), float(p1[1])])
            continue

        # Clamp tangent across sharp corners by reflecting/mirroring along the segment
        p0 = [2.0 * p1[0] - p2[0], 2.0 * p1[1] - p2[1]] if is_sharp[i] else pts[(i - 1) % n]
        p3 = [2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1]] if is_sharp[(i + 1) % n] else pts[(i + 2) % n]

        for s in range(steps_per_seg):
            t = s / float(steps_per_seg)
            t2 = t * t
            t3 = t2 * t
            r = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            z = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append([max(0.0, float(r)), float(z)])
    return out


def _cross_section_from_contour(pts: Sequence[Tuple[float, float]]) -> m3d.CrossSection:
    clean = _dedupe_contour(pts)
    if len(clean) < 3:
        raise ValueError(f"Contour needs at least 3 distinct points, got {len(clean)}")
    if _signed_area_2d(clean) < 0.0:
        clean.reverse()
    return m3d.CrossSection([clean])


def _manifold_to_raw_trimesh(m: m3d.Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _manifold_to_smooth_arrays(m: m3d.Manifold, sharp_angle_deg: float = 52.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (vertices_xyz, vertex_normals, faces_tri) with crease-split normals from manifold3d."""
    if m.is_empty():
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )
    mn = m.calculate_normals(min_sharp_angle=float(sharp_angle_deg))
    mesh = mn.to_mesh()
    vp = np.asarray(mesh.vert_properties, dtype=np.float64)
    faces = np.asarray(mesh.tri_verts, dtype=np.uint32)
    verts = vp[:, :3].copy()
    if vp.shape[1] >= 6:
        norms = vp[:, 3:6].copy()
        nlen = np.linalg.norm(norms, axis=1, keepdims=True)
        bad = nlen[:, 0] < 1e-8
        norms = np.where(nlen >= 1e-8, norms / np.maximum(nlen, 1e-8), np.array([0.0, 0.0, 1.0]))
        if np.any(bad):
            # Fallback to adjacent face normal for any degenerate vertex normal
            v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            flen = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(flen >= 1e-12, fn / np.maximum(flen, 1e-12), np.array([0.0, 0.0, 1.0]))
            acc = np.zeros_like(norms)
            np.add.at(acc, faces[:, 0], fn)
            np.add.at(acc, faces[:, 1], fn)
            np.add.at(acc, faces[:, 2], fn)
            alen = np.linalg.norm(acc[bad], axis=1, keepdims=True)
            norms[bad] = np.where(alen >= 1e-12, acc[bad] / np.maximum(alen, 1e-12), np.array([0.0, 0.0, 1.0]))
    else:
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        norms = np.asarray(tm.vertex_normals, dtype=np.float64)
    return verts, norms, faces


def _batch_union(solids: Sequence[m3d.Manifold]) -> m3d.Manifold:
    if not solids:
        return m3d.Manifold()
    if len(solids) == 1:
        return solids[0]
    return m3d.Manifold.batch_boolean(list(solids), m3d.OpType.Add)


class Solid:
    """Ergonomic, immutable wrapper around an exact `manifold3d.Manifold` (mm, Z-up)."""

    def __init__(self, manifold: m3d.Manifold):
        self._m = manifold

    @property
    def manifold(self) -> m3d.Manifold:
        return self._m

    # --- CSG Boolean Operators ---
    def __add__(self, other: "Solid") -> "Solid":
        if not isinstance(other, Solid):
            return NotImplemented
        return Solid(self._m + other._m)

    def __sub__(self, other: "Solid") -> "Solid":
        if not isinstance(other, Solid):
            return NotImplemented
        return Solid(self._m - other._m)

    def __xor__(self, other: "Solid") -> "Solid":
        if not isinstance(other, Solid):
            return NotImplemented
        return Solid(self._m ^ other._m)

    def union(self, *others: "Solid") -> "Solid":
        items = [self._m] + [o._m for o in others]
        return Solid(_batch_union(items))

    def cut(self, *cutters: "Solid", at: Optional[Sequence[Sequence[float]]] = None) -> "Solid":
        if not cutters:
            return self
        all_cutters: List[m3d.Manifold] = []
        for c in cutters:
            if at:
                for pt in at:
                    tx, ty, tz = _ensure_vec3(pt, 0.0)
                    all_cutters.append(c._m.translate([tx, ty, tz]))
            else:
                all_cutters.append(c._m)
        return Solid(m3d.Manifold.batch_boolean([self._m] + all_cutters, m3d.OpType.Subtract))

    def add(self, *others: "Solid", at: Optional[Sequence[Sequence[float]]] = None) -> "Solid":
        if not others:
            return self
        all_items: List[m3d.Manifold] = [self._m]
        for o in others:
            if at:
                for pt in at:
                    tx, ty, tz = _ensure_vec3(pt, 0.0)
                    all_items.append(o._m.translate([tx, ty, tz]))
            else:
                all_items.append(o._m)
        return Solid(_batch_union(all_items))

    def intersect(self, other: "Solid") -> "Solid":
        return Solid(self._m ^ other._m)

    # --- Rigid & Affine Transforms ---
    def move(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "Solid":
        return Solid(self._m.translate([float(x), float(y), float(z)]))

    def rot(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> "Solid":
        return Solid(self._m.rotate([float(rx), float(ry), float(rz)]))

    def scale(self, s: Union[float, Sequence[float]]) -> "Solid":
        if isinstance(s, (int, float)):
            sv = [float(s), float(s), float(s)]
        else:
            sv = [float(s[0]), float(s[1]), float(s[2])]
        return Solid(self._m.scale(sv))

    def mirror(self, normal: Sequence[float]) -> "Solid":
        nx, ny, nz = _ensure_vec3(normal, 0.0)
        return Solid(self._m.mirror([nx, ny, nz]))

    def at(self, points: Sequence[Sequence[float]]) -> "Solid":
        copies = []
        for pt in points:
            tx, ty, tz = _ensure_vec3(pt, 0.0)
            copies.append(self._m.translate([tx, ty, tz]))
        return Solid(_batch_union(copies))

    def pattern_linear(self, count: int, step: Sequence[float]) -> "Solid":
        n = int(count)
        if n < 1:
            raise ValueError(f"pattern_linear count must be >= 1, got {count}")
        dx, dy, dz = _ensure_vec3(step, 0.0)
        copies = [self._m.translate([i * dx, i * dy, i * dz]) for i in range(n)]
        return Solid(_batch_union(copies))

    def pattern_radial(
        self,
        count: int,
        radius: float = 0.0,
        start_deg: float = 0.0,
        sweep_deg: float = 360.0,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        rotate_items: bool = True,
    ) -> "Solid":
        n = int(count)
        if n < 1:
            raise ValueError(f"pattern_radial count must be >= 1, got {count}")
        cx, cy, cz = _ensure_vec3(center, 0.0)
        full_circle = abs(abs(float(sweep_deg)) - 360.0) < 1e-6
        denom = float(n) if (full_circle or n == 1) else float(n - 1)
        copies = []
        for i in range(n):
            ang_deg = float(start_deg) + (float(sweep_deg) * i) / denom
            ang_rad = math.radians(ang_deg)
            m = self._m
            if radius != 0.0:
                if rotate_items:
                    m = m.translate([float(radius), 0.0, 0.0]).rotate([0.0, 0.0, ang_deg])
                else:
                    m = m.translate([float(radius) * math.cos(ang_rad), float(radius) * math.sin(ang_rad), 0.0])
            else:
                if rotate_items:
                    m = m.rotate([0.0, 0.0, ang_deg])
            if cx != 0.0 or cy != 0.0 or cz != 0.0:
                m = m.translate([cx, cy, cz])
            copies.append(m)
        return Solid(_batch_union(copies))

    def bbox(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        if self._m.is_empty():
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        b = self._m.bounding_box()
        return ((float(b[0]), float(b[1]), float(b[2])), (float(b[3]), float(b[4]), float(b[5])))

    def size(self) -> Tuple[float, float, float]:
        bmin, bmax = self.bbox()
        return (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])

    def align_z0(self, z: float = 0.0) -> "Solid":
        if self._m.is_empty():
            return self
        bmin, _ = self.bbox()
        return self.move(0.0, 0.0, float(z) - bmin[2])

    def center_xy(self, x: float = 0.0, y: float = 0.0) -> "Solid":
        if self._m.is_empty():
            return self
        bmin, bmax = self.bbox()
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        return self.move(float(x) - cx, float(y) - cy, 0.0)

    def on(self, other: "Solid", gap: float = 0.0) -> "Solid":
        if self._m.is_empty() or other._m.is_empty():
            return self
        bmin, _ = self.bbox()
        _, obmax = other.bbox()
        return self.move(0.0, 0.0, (obmax[2] + float(gap)) - bmin[2])

    # --- Inspection & Checks ---
    def is_empty(self) -> bool:
        return self._m.is_empty()

    def status(self) -> m3d.Error:
        return self._m.status()

    def volume(self) -> float:
        return float(self._m.volume())

    def surface_area(self) -> float:
        return float(self._m.surface_area())

    def genus(self) -> int:
        return int(self._m.genus())

    def min_gap(self, other: "Solid", search_length: float = 10000.0) -> float:
        sl = float(search_length)
        if sl <= 2.0:
            return float(self._m.min_gap(other._m, sl))
        # Exact progressive search-radius tightening: Manifold3D prunes BVH pairs beyond search_length
        b1 = self._m.bounding_box()
        b2 = other._m.bounding_box()
        dx = max(0.0, max(b1[0] - b2[3], b2[0] - b1[3]))
        dy = max(0.0, max(b1[1] - b2[4], b2[1] - b1[4]))
        dz = max(0.0, max(b1[2] - b2[5], b2[2] - b1[5]))
        d_aabb = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d_aabb >= sl:
            return sl
        r = min(sl, max(d_aabb + 1.5, 1.5))
        while True:
            g = float(self._m.min_gap(other._m, r))
            if g < r - 1e-5 or r >= sl:
                return min(g, sl)
            r = min(sl, r * 4.0)

    def trim_by_plane(self, normal: Sequence[float], origin_offset: float) -> "Solid":
        nx, ny, nz = _ensure_vec3(normal, 0.0)
        return Solid(self._m.trim_by_plane([nx, ny, nz], float(origin_offset)))

    def slice(self, z: float) -> m3d.CrossSection:
        return self._m.slice(float(z))

    def to_trimesh(self) -> trimesh.Trimesh:
        return _manifold_to_raw_trimesh(self._m)


@dataclass
class MaterialSpec:
    color: Tuple[float, float, float] = (0.75, 0.75, 0.75)
    metallic: float = 0.0
    roughness: float = 0.5
    alpha: float = 1.0
    transmission: float = 0.0
    ior: float = 1.5
    clearcoat: float = 0.0
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_strength: float = 1.0
    double_sided: bool = False


@dataclass
class PartRecord:
    name: str
    solid: Solid
    material: MaterialSpec = field(default_factory=MaterialSpec)


class BlendItCAD:
    """Standalone exact manifold CAD context passed to `build(cad)` in `.blendit.py` scripts."""

    def __init__(self, units: str = "mm"):
        if units != "mm":
            raise ValueError(f"BlendItCAD operates strictly in 'mm', got {units!r}")
        self.units = units
        self.parts: List[PartRecord] = []
        self._part_map: Dict[str, PartRecord] = {}
        self.checks: List[Dict[str, Any]] = []

    def _place_z_xy(self, m: m3d.Manifold, z0: Optional[float], center: bool, at: Optional[Sequence[float]]) -> Solid:
        s = Solid(m)
        if not center and z0 is not None:
            s = s.align_z0(z0)
        elif center and z0 is not None:
            s = s.align_z0(z0)
        if at is not None:
            tx, ty, tz = _ensure_vec3(at, 0.0)
            s = s.move(tx, ty, tz)
        return s

    # --- Primitives ---
    def box(
        self,
        w: float,
        d: float,
        h: float,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create an axis-aligned box (default: centered in XY, resting at z0=0.0)."""
        m = m3d.Manifold.cube([float(w), float(d), float(h)], center=True)
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def bevel_box(
        self,
        w: float,
        d: float,
        h: float,
        r: float = 2.0,
        segs: int = 4,
        chamfer: float = 0.0,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a box with rounded vertical corners and optional top/bottom chamfer bevel."""
        w, d, h = float(w), float(d), float(h)
        max_r = min(w, d) * 0.49
        r_eff = max(0.0, min(float(r), max_r))
        q = _circle_quality(max(4, segs * 4))
        if r_eff > 1e-6:
            cs = m3d.CrossSection.square([w - 2.0 * r_eff, d - 2.0 * r_eff], center=True).offset(
                r_eff, m3d.JoinType.Round, quality=q
            )
        else:
            cs = m3d.CrossSection.square([w, d], center=True)

        ch = max(0.0, min(float(chamfer), h * 0.45, min(w, d) * 0.45))
        if ch > 1e-6:
            cs_in = cs.offset(-ch, m3d.JoinType.Round, quality=q)
            if not cs_in.is_empty():
                bot = m3d.Manifold.extrude(cs_in, 1e-3).translate([0.0, 0.0, -h * 0.5])
                lo = m3d.Manifold.extrude(cs, max(1e-3, h - 2.0 * ch)).translate([0.0, 0.0, -h * 0.5 + ch])
                top = m3d.Manifold.extrude(cs_in, 1e-3).translate([0.0, 0.0, h * 0.5 - 1e-3])
                m = m3d.Manifold.batch_hull([bot, lo, top])
            else:
                m = m3d.Manifold.extrude(cs, h).translate([0.0, 0.0, -h * 0.5])
        else:
            m = m3d.Manifold.extrude(cs, h).translate([0.0, 0.0, -h * 0.5])

        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def cyl(
        self,
        r: float,
        h: float,
        segs: int = 48,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a cylinder along Z."""
        m = m3d.Manifold.cylinder(float(h), float(r), float(r), quality=_circle_quality(segs), center=True)
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def cone(
        self,
        r_low: float,
        r_high: float,
        h: float,
        segs: int = 48,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a cone or frustum along Z."""
        m = m3d.Manifold.cylinder(float(h), float(r_low), float(r_high), quality=_circle_quality(segs), center=True)
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def sphere(
        self,
        r: float,
        segs: int = 32,
        center: bool = True,
        z0: Optional[float] = None,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a geodesic sphere."""
        m = m3d.Manifold.sphere(float(r), quality=_circle_quality(segs))
        return self._place_z_xy(m, z0, center, at)

    def torus(
        self,
        major_r: float,
        minor_r: float,
        segs: int = 48,
        rings: int = 24,
        center: bool = True,
        z0: Optional[float] = None,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a torus centered in XY around Z."""
        maj, minr = float(major_r), float(minor_r)
        if minr <= 0.0 or maj <= minr:
            raise ValueError(f"torus requires major_r > minor_r > 0, got major_r={maj}, minor_r={minr}")
        cs = m3d.CrossSection.circle(minr, quality=_circle_quality(rings)).translate([maj, 0.0])
        m = m3d.Manifold.revolve(cs, quality=_circle_quality(segs), revolve_degrees=360.0)
        return self._place_z_xy(m, z0, center, at)

    def pipe(
        self,
        outer_r: float,
        inner_r: float,
        h: float,
        segs: int = 48,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a hollow tube/annulus extruded cleanly along Z."""
        ro, ri, hh = float(outer_r), float(inner_r), float(h)
        if ri < 0.0 or ri >= ro:
            raise ValueError(f"pipe requires 0 <= inner_r < outer_r, got inner_r={ri}, outer_r={ro}")
        q = _circle_quality(segs)
        cs = m3d.CrossSection.circle(ro, quality=q)
        if ri > 1e-6:
            cs = cs - m3d.CrossSection.circle(ri, quality=q)
        m = m3d.Manifold.extrude(cs, hh).translate([0.0, 0.0, -hh * 0.5])
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def extrude2d(
        self,
        profile: Union[m3d.CrossSection, Sequence[Tuple[float, float]]],
        h: float,
        holes: Optional[Sequence[Sequence[Tuple[float, float]]]] = None,
        divisions: int = 0,
        twist_deg: float = 0.0,
        scale_top: Tuple[float, float] = (1.0, 1.0),
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Extrude a 2D polygon or CrossSection (with optional hole polygons) along Z."""
        cs = profile if isinstance(profile, m3d.CrossSection) else _cross_section_from_contour(profile)
        if holes:
            for hole in holes:
                cs = cs - _cross_section_from_contour(hole)
        m = m3d.Manifold.extrude(
            cs,
            float(h),
            n_divisions=int(divisions),
            twist_degrees=float(twist_deg),
            scale_top=(float(scale_top[0]), float(scale_top[1])),
        ).translate([0.0, 0.0, -float(h) * 0.5])
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def revolve(
        self,
        profile_rz: Sequence[Tuple[float, float]],
        segs: int = 64,
        degrees: float = 360.0,
        smooth: bool = False,
        steps_per_seg: int = 6,
        z0: Optional[float] = None,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Revolve a closed 2D `(radius, z)` profile around the Z-axis.

        Set `smooth=True` to subdivide curved segments using Catmull-Rom spline interpolation
        (preserving sharp base/rim corners and keeping radii non-negative).
        """
        clean = _dedupe_contour(profile_rz)
        if len(clean) < 3:
            raise ValueError("revolve profile needs at least 3 distinct (r, z) points")
        if smooth and int(steps_per_seg) >= 2:
            clean = _catmull_rom_subdivide_closed(clean, steps_per_seg=int(steps_per_seg))
        # Clamp tiny negative radii caused by rounding to 0.0
        clamped = [[max(0.0, pt[0]), pt[1]] for pt in clean]
        if _signed_area_2d(clamped) < 0.0:
            clamped.reverse()
        cs = m3d.CrossSection([clamped])
        m = m3d.Manifold.revolve(cs, quality=_circle_quality(segs), revolve_degrees=float(degrees))
        s = Solid(m)
        if z0 is not None:
            s = s.align_z0(z0)
        if at is not None:
            tx, ty, tz = _ensure_vec3(at, 0.0)
            s = s.move(tx, ty, tz)
        return s

    def gear(
        self,
        teeth: int,
        module: float = 2.0,
        h: float = 10.0,
        bore: float = 0.0,
        pressure_angle_deg: float = 20.0,
        backlash: float = 0.08,
        segs_per_tooth: int = 6,
        center: bool = False,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create an exact extruded involute spur gear (pitch radius = module * teeth / 2)."""
        z = int(teeth)
        mod = float(module)
        if z < 5:
            raise ValueError(f"gear requires teeth >= 5, got {z}")
        if mod <= 0.0 or h <= 0.0:
            raise ValueError("gear module and height must be positive")

        pa = math.radians(float(pressure_angle_deg))
        rp = 0.5 * mod * z
        rb = rp * math.cos(pa)
        ra = rp + mod
        rf = max(0.2 * mod, rp - 1.25 * mod)
        if bore > 0.0 and bore >= rf:
            raise ValueError(f"gear bore radius {bore} exceeds root radius {rf:.3f}")

        # Involute angle at pitch circle
        inv_pa = math.tan(pa) - pa
        pitch_ang = 2.0 * math.pi / z
        # Half tooth thickness angle at base circle, thinned slightly by backlash for clean meshing
        bl_ang = float(backlash) / max(rp, 1e-6)
        half_tooth_base = (math.pi / (2.0 * z)) + inv_pa - 0.5 * bl_ang

        def involute_pt(r: float, side: float, tooth_center_ang: float) -> Tuple[float, float]:
            if r <= rb + 1e-9:
                ang = tooth_center_ang + side * half_tooth_base
            else:
                alpha = math.acos(min(1.0, rb / r))
                inv_a = math.tan(alpha) - alpha
                ang = tooth_center_ang + side * (half_tooth_base - inv_a)
            return (r * math.cos(ang), r * math.sin(ang))

        flank_steps = max(3, int(segs_per_tooth))
        r_start = max(rf, rb)
        rs = [r_start + (ra - r_start) * i / flank_steps for i in range(flank_steps + 1)]

        pts: List[Tuple[float, float]] = []
        for i in range(z):
            tc = i * pitch_ang
            # Root arc start -> rising flank -> addendum tip -> falling flank
            if rf < rb:
                ang_rf_lo = tc - half_tooth_base - 0.02 * pitch_ang
                pts.append((rf * math.cos(ang_rf_lo), rf * math.sin(ang_rf_lo)))
            for r in rs:
                pts.append(involute_pt(r, -1.0, tc))
            for r in reversed(rs):
                pts.append(involute_pt(r, +1.0, tc))
            if rf < rb:
                ang_rf_hi = tc + half_tooth_base + 0.02 * pitch_ang
                pts.append((rf * math.cos(ang_rf_hi), rf * math.sin(ang_rf_hi)))

        cs = _cross_section_from_contour(pts)
        if bore > 1e-6:
            cs = cs - m3d.CrossSection.circle(float(bore), quality=_circle_quality(max(32, z * 2)))
        m = m3d.Manifold.extrude(cs, float(h)).translate([0.0, 0.0, -float(h) * 0.5])
        return self._place_z_xy(m, None if center and z0 == 0.0 else z0, center, at)

    def thread(
        self,
        minor_r: float,
        major_r: float,
        pitch: float,
        turns: float,
        segs_per_turn: int = 32,
        lead_in: bool = True,
        z0: Optional[float] = 0.0,
        at: Optional[Sequence[float]] = None,
    ) -> Solid:
        """Create a watertight helical external V/trapezoidal thread solid along Z."""
        r_min = float(minor_r)
        r_max = float(major_r)
        p = float(pitch)
        nt = float(turns)
        if r_min <= 0.0 or r_max <= r_min or p <= 0.0 or nt <= 0.0:
            raise ValueError("thread requires 0 < minor_r < major_r, pitch > 0, turns > 0")

        height = p * nt
        n_seg = max(16, int(segs_per_turn))
        # Use fine axial resolution (8 rings per pitch) so helical crest & root flanks stay sharp and accurate
        n_rings = max(8, int(math.ceil(nt * 10)))
        amp = r_max - r_min

        def ridge_profile(phase: float) -> float:
            # ISO-like flat-crest truncated trapezoidal thread in [0, 1]
            u = phase - math.floor(phase)
            if u < 0.14:
                return 0.0
            if u < 0.44:
                return (u - 0.14) / 0.30
            if u < 0.56:
                return 1.0
            if u < 0.86:
                return (0.86 - u) / 0.30
            return 0.0

        verts: List[List[float]] = []
        # Bottom center (idx 0) and top center (idx 1)
        verts.append([0.0, 0.0, 0.0])
        verts.append([0.0, 0.0, height])

        ring_start = 2
        for ir in range(n_rings + 1):
            z = height * ir / n_rings
            taper = 1.0
            if lead_in:
                edge = min(z, height - z)
                fade = min(0.45 * p, 0.25 * height)
                if fade > 1e-6 and edge < fade:
                    taper = edge / fade
            for js in range(n_seg):
                theta = 2.0 * math.pi * js / n_seg
                phase = (z / p) - (js / n_seg)
                r = r_min + amp * taper * ridge_profile(phase)
                verts.append([r * math.cos(theta), r * math.sin(theta), z])

        def vid(ir: int, js: int) -> int:
            return ring_start + ir * n_seg + (js % n_seg)

        faces: List[List[int]] = []
        # Side wall quads (CCW outward)
        for ir in range(n_rings):
            for js in range(n_seg):
                a = vid(ir, js)
                b = vid(ir, js + 1)
                c = vid(ir + 1, js + 1)
                d = vid(ir + 1, js)
                faces.append([a, b, c])
                faces.append([a, c, d])
        # Bottom cap (-Z normal)
        for js in range(n_seg):
            faces.append([0, vid(0, js + 1), vid(0, js)])
        # Top cap (+Z normal)
        for js in range(n_seg):
            faces.append([1, vid(n_rings, js), vid(n_rings, js + 1)])

        vp = np.asarray(verts, dtype=np.float32)
        tv = np.asarray(faces, dtype=np.uint32)
        mesh = m3d.Mesh(vert_properties=vp, tri_verts=tv)
        m = m3d.Manifold(mesh)
        if m.status() != m3d.Error.NoError:
            raise RuntimeError(f"Helical thread construction failed: {m.status()}")
        s = Solid(m)
        if z0 is not None:
            s = s.align_z0(z0)
        if at is not None:
            tx, ty, tz = _ensure_vec3(at, 0.0)
            s = s.move(tx, ty, tz)
        return s

    def shell(
        self,
        solid: Solid,
        wall: float,
        open_top: bool = True,
        open_bottom: bool = False,
        segs: int = 32,
    ) -> Solid:
        """Hollow out a prismatic/vertical-walled solid with exact uniform wall thickness."""
        w = float(wall)
        if w <= 0.0:
            raise ValueError(f"shell wall thickness must be > 0, got {w}")
        bmin, bmax = solid.bbox()
        z_lo, z_hi = bmin[2], bmax[2]
        height = z_hi - z_lo
        if height <= 2.0 * w and not (open_top or open_bottom):
            raise ValueError(f"shell wall {w} is too thick for solid height {height:.3f}")

        z_mid = 0.5 * (z_lo + z_hi)
        cs = solid.slice(z_mid)
        if cs.is_empty():
            raise ValueError("Cannot shell solid: empty horizontal cross-section at midpoint")
        inner_cs = cs.offset(-w, m3d.JoinType.Round, quality=_circle_quality(segs))
        if inner_cs.is_empty():
            raise ValueError(f"shell wall {w} collapses the interior cavity completely")

        cav_lo = (z_lo - 1.0) if open_bottom else (z_lo + w)
        cav_hi = (z_hi + 1.0) if open_top else (z_hi - w)
        cav_h = cav_hi - cav_lo
        if cav_h <= 1e-4:
            raise ValueError(f"shell cavity height is non-positive ({cav_h:.4f})")
        cavity = Solid(m3d.Manifold.extrude(inner_cs, cav_h).translate([0.0, 0.0, cav_lo]))
        return solid - cavity

    # --- Registration & Spatial Checks ---
    def add_part(
        self,
        name: str,
        solid: Solid,
        color: Sequence[float] = (0.75, 0.75, 0.75),
        metallic: float = 0.0,
        roughness: float = 0.5,
        alpha: float = 1.0,
        transmission: float = 0.0,
        ior: float = 1.5,
        clearcoat: float = 0.0,
        emissive: Sequence[float] = (0.0, 0.0, 0.0),
        emissive_strength: float = 1.0,
        double_sided: bool = False,
    ) -> Solid:
        if not name or not isinstance(name, str):
            raise ValueError("Part name must be a non-empty string")
        if name in self._part_map:
            raise ValueError(f"Duplicate part name: {name!r}")
        if not isinstance(solid, Solid):
            raise TypeError(f"Part {name!r} must be a Solid instance, got {type(solid).__name__}")
        mat = MaterialSpec(
            color=(float(color[0]), float(color[1]), float(color[2])),
            metallic=float(metallic),
            roughness=float(roughness),
            alpha=float(alpha),
            transmission=float(transmission),
            ior=float(ior),
            clearcoat=float(clearcoat),
            emissive=(float(emissive[0]), float(emissive[1]), float(emissive[2])),
            emissive_strength=float(emissive_strength),
            double_sided=bool(double_sided),
        )
        rec = PartRecord(name=name, solid=solid, material=mat)
        self.parts.append(rec)
        self._part_map[name] = rec
        return solid

    def part(self, name: str) -> Solid:
        return self._part_map[name].solid

    def clearance(self, a: Union[Solid, str], b: Union[Solid, str], search_length: float = 10000.0) -> float:
        sa = self.part(a) if isinstance(a, str) else a
        sb = self.part(b) if isinstance(b, str) else b
        gap = sa.min_gap(sb, search_length=search_length)
        self.checks.append({
            "type": "clearance",
            "a": a if isinstance(a, str) else "solid_a",
            "b": b if isinstance(b, str) else "solid_b",
            "min_gap_mm": round(gap, 4),
        })
        return gap

    def section(self, solid: Union[Solid, str], z: float) -> Dict[str, Any]:
        s = self.part(solid) if isinstance(solid, str) else solid
        cs = s.slice(float(z))
        b = cs.bounds() if not cs.is_empty() else (0.0, 0.0, 0.0, 0.0)
        info = {
            "type": "section",
            "z_mm": round(float(z), 4),
            "area_mm2": round(float(cs.area()), 4),
            "contours": int(cs.num_contour()),
            "bounds_xy_mm": [round(float(v), 4) for v in b],
        }
        self.checks.append(info)
        return info

    # --- Validation ---
    def validate_all(self) -> List[Dict[str, Any]]:
        if not self.parts:
            raise ValueError("CAD script registered zero parts via cad.add_part(...).")
        stats: List[Dict[str, Any]] = []
        for rec in self.parts:
            s = rec.solid
            st = s.status()
            if st != m3d.Error.NoError:
                raise ValueError(f"Part {rec.name!r} failed manifold status check: {st}")
            if s.is_empty():
                raise ValueError(f"Part {rec.name!r} is empty (0 triangles).")
            tm = s.to_trimesh()
            if len(tm.faces) == 0:
                raise ValueError(f"Part {rec.name!r} has 0 triangles.")
            if not bool(tm.is_watertight):
                raise ValueError(f"Part {rec.name!r} is NOT watertight!")
            vol = float(tm.volume)
            if vol <= 0.0:
                raise ValueError(f"Part {rec.name!r} has non-positive signed volume ({vol:.4f}); check winding.")
            bmin, bmax = s.bbox()
            stats.append({
                "name": rec.name,
                "triangles": int(len(tm.faces)),
                "watertight": True,
                "volume_mm3": round(vol, 3),
                "genus": int(s.genus()),
                "bbox_min_mm": [round(v, 3) for v in bmin],
                "bbox_max_mm": [round(v, 3) for v in bmax],
            })
        return stats

    # --- Exporters ---
    def export_glb(self, out_path: str, sharp_angle_deg: float = 52.5) -> str:
        """Export named nodes & PBR materials to GLB 2.0 (mm -> m, Z-up -> Y-up)."""
        self.validate_all()
        scene = trimesh.Scene()
        mat_specs: List[MaterialSpec] = []
        geom_to_mat_idx: Dict[str, int] = {}

        # Z-up (x, y, z) mm -> Y-up (x, z, -y) m (right-handed, det = +1)
        for idx, rec in enumerate(self.parts):
            v_mm, n_zup, faces = _manifold_to_smooth_arrays(rec.solid.manifold, sharp_angle_deg=sharp_angle_deg)
            v_m = np.empty_like(v_mm, dtype=np.float32)
            v_m[:, 0] = v_mm[:, 0] * 0.001
            v_m[:, 1] = v_mm[:, 2] * 0.001
            v_m[:, 2] = -v_mm[:, 1] * 0.001

            n_yup = np.empty_like(n_zup, dtype=np.float32)
            n_yup[:, 0] = n_zup[:, 0]
            n_yup[:, 1] = n_zup[:, 2]
            n_yup[:, 2] = -n_zup[:, 1]
            nlen = np.linalg.norm(n_yup, axis=1, keepdims=True)
            n_yup = np.where(nlen > 1e-8, n_yup / np.maximum(nlen, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))

            lin_rgb = _rgb_srgb_to_linear(rec.material.color)
            pbr = trimesh.visual.material.PBRMaterial(
                name=f"mat_{rec.name}",
                baseColorFactor=[lin_rgb[0], lin_rgb[1], lin_rgb[2], float(rec.material.alpha)],
                metallicFactor=float(rec.material.metallic),
                roughnessFactor=float(rec.material.roughness),
                doubleSided=bool(rec.material.double_sided),
                emissiveFactor=[_srgb_to_linear(c) for c in rec.material.emissive],
            )
            tm = trimesh.Trimesh(
                vertices=v_m,
                faces=faces.astype(np.int64),
                vertex_normals=n_yup,
                process=False,
            )
            tm.visual = trimesh.visual.TextureVisuals(material=pbr)
            scene.add_geometry(tm, node_name=rec.name, geom_name=rec.name)
            mat_specs.append(rec.material)
            geom_to_mat_idx[rec.name] = idx

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        glb_bytes = scene.export(file_type="glb")
        patched = _patch_glb_materials(glb_bytes, self.parts, mat_specs)
        with open(out_path, "wb") as f:
            f.write(patched)
        return out_path

    def export_cad_mesh(self, out_path: str, fmt: str) -> str:
        """Export combined assembly in millimeters (Z-up) via trimesh (.stl, .3mf, .obj)."""
        self.validate_all()
        fmt = fmt.lower().lstrip(".")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        if fmt == "stl":
            meshes = [rec.solid.to_trimesh() for rec in self.parts]
            combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
            data = combined.export(file_type="stl")
        elif fmt in ("3mf", "obj"):
            sc = trimesh.Scene()
            for rec in self.parts:
                sc.add_geometry(rec.solid.to_trimesh(), node_name=rec.name, geom_name=rec.name)
            try:
                data = sc.export(file_type=fmt)
            except ModuleNotFoundError as exc:
                if fmt == "3mf":
                    raise RuntimeError(
                        f"3MF export requires optional package ({exc.name or exc}) (`pip install networkx lxml`), "
                        "or omit `3mf` from --formats."
                    ) from exc
                raise
        else:
            raise ValueError(f"Unsupported export format '.{fmt}' (supported: glb, stl, 3mf, obj)")

        if isinstance(data, str):
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(data)
        else:
            with open(out_path, "wb") as f:
                f.write(data)
        return out_path

    def export_blueprint_svg(self, out_path: str, stem: str = "model") -> str:
        """Generate a clean 4-view dimensioned SVG orthographic blueprint directly from mesh projections."""
        stats = self.validate_all()
        total_tris = sum(s["triangles"] for s in stats)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        svg_text = _generate_blueprint_svg(self.parts, stem=stem, total_tris=total_tris)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(svg_text)
        return out_path


def _patch_glb_materials(glb_bytes: bytes, parts: List[PartRecord], mat_specs: List[MaterialSpec]) -> bytes:
    """Guarantee exact glTF 2.0 node names, linear baseColor, emissive, transmission, IOR & clearcoat extensions."""
    magic, ver, _length = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67 or ver != 2:
        return glb_bytes
    j_len, j_type = struct.unpack_from("<II", glb_bytes, 12)
    if j_type != 0x4E4F534A:
        return glb_bytes
    gltf = json.loads(glb_bytes[20:20 + j_len].decode("utf-8"))
    rest = glb_bytes[20 + j_len:]

    used_exts = set(gltf.get("extensionsUsed", []))
    mats = gltf.setdefault("materials", [])
    by_name = {f"mat_{p.name}": m for p, m in zip(parts, mat_specs)}

    for mat in mats:
        mname = mat.get("name", "")
        spec = by_name.get(mname)
        if spec is None:
            continue
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        lin_rgb = _rgb_srgb_to_linear(spec.color)
        pbr["baseColorFactor"] = [round(lin_rgb[0], 6), round(lin_rgb[1], 6), round(lin_rgb[2], 6), round(spec.alpha, 6)]
        pbr["metallicFactor"] = round(spec.metallic, 6)
        pbr["roughnessFactor"] = round(spec.roughness, 6)
        mat["doubleSided"] = bool(spec.double_sided)
        if spec.alpha < 0.99 and spec.transmission < 0.05:
            mat["alphaMode"] = "BLEND"

        em_max = max(spec.emissive)
        if em_max > 1e-6:
            mat["emissiveFactor"] = [round(_srgb_to_linear(c), 6) for c in spec.emissive]
            if abs(spec.emissive_strength - 1.0) > 1e-4:
                exts = mat.setdefault("extensions", {})
                exts["KHR_materials_emissive_strength"] = {"emissiveStrength": round(spec.emissive_strength, 6)}
                used_exts.add("KHR_materials_emissive_strength")

        if spec.transmission > 1e-4:
            exts = mat.setdefault("extensions", {})
            exts["KHR_materials_transmission"] = {"transmissionFactor": round(spec.transmission, 6)}
            used_exts.add("KHR_materials_transmission")
            exts["KHR_materials_ior"] = {"ior": round(spec.ior, 6)}
            used_exts.add("KHR_materials_ior")

        if spec.clearcoat > 1e-4:
            exts = mat.setdefault("extensions", {})
            exts["KHR_materials_clearcoat"] = {"clearcoatFactor": round(spec.clearcoat, 6), "clearcoatRoughnessFactor": 0.06}
            used_exts.add("KHR_materials_clearcoat")

    if used_exts:
        gltf["extensionsUsed"] = sorted(used_exts)

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json) % 4 != 0:
        new_json += b" "
    total_len = 12 + 8 + len(new_json) + len(rest)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<II", len(new_json), 0x4E4F534A)
    out += new_json
    out += rest
    return bytes(out)


def _extract_feature_edges(tm: trimesh.Trimesh, crease_deg: float = 22.0) -> Tuple[np.ndarray, np.ndarray]:
    """Extract silhouette/crease/boundary edges (v0_xyz, v1_xyz) so SVG blueprints stay crisp & compact."""
    verts = tm.vertices
    if len(tm.faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    adj = tm.face_adjacency
    adj_edges = tm.face_adjacency_edges
    adj_angles = tm.face_adjacency_angles
    thresh = math.radians(crease_deg)
    keep_edges = adj_edges[adj_angles >= thresh] if len(adj) > 0 else np.zeros((0, 2), dtype=np.int64)
    if len(keep_edges) == 0:
        keep_edges = tm.edges_unique[: min(len(tm.edges_unique), 600)]
    return verts[keep_edges[:, 0]], verts[keep_edges[:, 1]]


def _generate_blueprint_svg(parts: List[PartRecord], stem: str, total_tris: int) -> str:
    """Render a crisp 1200x840 4-view orthographic SVG engineering blueprint (Z-up mm)."""
    W_SVG, H_SVG = 1200, 840
    all_a, all_b = [], []
    all_min, all_max = [], []
    for rec in parts:
        tm = rec.solid.to_trimesh()
        a, b = _extract_feature_edges(tm, crease_deg=20.0)
        if len(a) > 0:
            all_a.append(a)
            all_b.append(b)
        bmin, bmax = rec.solid.bbox()
        all_min.append(bmin)
        all_max.append(bmax)

    ea = np.vstack(all_a) if all_a else np.zeros((0, 3))
    eb = np.vstack(all_b) if all_b else np.zeros((0, 3))
    # Cap extreme edge counts so blueprint SVG stays lightweight & fast to open
    if len(ea) > 4500:
        sel = np.linspace(0, len(ea) - 1, 4500, dtype=int)
        ea, eb = ea[sel], eb[sel]

    gmin = np.min(np.asarray(all_min), axis=0)
    gmax = np.max(np.asarray(all_max), axis=0)
    size = gmax - gmin
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])

    # Projection helpers returning (u, v) in mm with +v pointing up on the page
    def proj_front(p):  # XZ
        return p[:, 0], p[:, 2]

    def proj_top(p):  # XY
        return p[:, 0], p[:, 1]

    def proj_right(p):  # YZ
        return p[:, 1], p[:, 2]

    def proj_iso(p):  # Classic isometric 3/4 Z-up
        az = math.radians(-35.0)
        el = math.radians(28.0)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        xr = x * ca - y * sa
        yr = x * sa + y * ca
        u = xr
        v = z * ce - yr * se
        return u, v

    panels = [
        ("TOP VIEW (XY)", proj_top, 40, 64, 540, 340, f"W = {sx:.2f} mm", f"D = {sy:.2f} mm"),
        ("ISOMETRIC 3/4", proj_iso, 620, 64, 540, 340, None, None),
        ("FRONT VIEW (XZ)", proj_front, 40, 444, 540, 340, f"W = {sx:.2f} mm", f"H = {sz:.2f} mm"),
        ("RIGHT VIEW (YZ)", proj_right, 620, 444, 540, 340, f"D = {sy:.2f} mm", f"H = {sz:.2f} mm"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_SVG}" height="{H_SVG}" viewBox="0 0 {W_SVG} {H_SVG}">',
        '<defs><style>',
        'text { font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; fill: #dbeafe; }',
        '.label { font-size: 12px; font-weight: bold; fill: #93c5fd; }',
        '.dim { font-size: 11px; fill: #67e8f9; }',
        '.title { font-size: 16px; font-weight: bold; fill: #f8fafc; }',
        '.sub { font-size: 11px; fill: #94a3b8; }',
        '</style></defs>',
        f'<rect width="{W_SVG}" height="{H_SVG}" fill="#0f172a"/>',
        # Outer frame
        f'<rect x="18" y="16" width="{W_SVG - 36}" height="{H_SVG - 32}" fill="none" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="40" y="42" class="title">{saxutils.escape(stem)} — Orthographic Blueprint (mm, Z-up)</text>',
        f'<text x="1160" y="42" text-anchor="end" class="sub">{len(parts)} part(s) | {total_tris:,} tris | {sx:.2f} x {sy:.2f} x {sz:.2f} mm | WT=OK</text>',
    ]

    for title, fn, px, py, pw, ph, dim_h, dim_v in panels:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#111c33" stroke="#253451" stroke-width="1"/>')
        lines.append(f'<text x="{px + 14}" y="{py + 22}" class="label">{saxutils.escape(title)}</text>')
        if len(ea) == 0:
            continue

        # Subtle gridlines
        for gi in range(1, 6):
            gx = px + pw * gi / 6.0
            lines.append(f'<line x1="{gx:.1f}" y1="{py + 30}" x2="{gx:.1f}" y2="{py + ph - 12}" stroke="#1b2944" stroke-width="0.7"/>')
        for gi in range(1, 4):
            gy = py + 30 + (ph - 42) * gi / 4.0
            lines.append(f'<line x1="{px + 10}" y1="{gy:.1f}" x2="{px + pw - 10}" y2="{gy:.1f}" stroke="#1b2944" stroke-width="0.7"/>')

        ua, va = fn(ea)
        ub, vb = fn(eb)
        umin = min(float(ua.min()), float(ub.min()))
        umax = max(float(ua.max()), float(ub.max()))
        vmin = min(float(va.min()), float(vb.min()))
        vmax = max(float(va.max()), float(vb.max()))
        du = max(umax - umin, 1e-3)
        dv = max(vmax - vmin, 1e-3)

        pad_l, pad_r, pad_t, pad_b = 42.0, 56.0, 44.0, 44.0
        scale = min((pw - pad_l - pad_r) / du, (ph - pad_t - pad_b) / dv)
        cu = 0.5 * (umin + umax)
        cv = 0.5 * (vmin + vmax)
        ocx = px + pad_l + 0.5 * (pw - pad_l - pad_r)
        ocy = py + pad_t + 0.5 * (ph - pad_t - pad_b)

        x1 = ocx + (ua - cu) * scale
        y1 = ocy - (va - cv) * scale
        x2 = ocx + (ub - cu) * scale
        y2 = ocy - (vb - cv) * scale

        path_cmds = [f"M{a:.1f},{b:.1f}L{c:.1f},{d:.1f}" for a, b, c, d in zip(x1, y1, x2, y2)]
        lines.append(f'<path d="{"".join(path_cmds)}" fill="none" stroke="#e2e8f0" stroke-width="1.05" stroke-linecap="round" opacity="0.92"/>')

        # Bounding dimension lines
        bx0 = ocx - 0.5 * du * scale
        bx1 = ocx + 0.5 * du * scale
        by0 = ocy - 0.5 * dv * scale
        by1 = ocy + 0.5 * dv * scale
        if dim_h:
            dy_line = by1 + 18.0
            lines.append(f'<line x1="{bx0:.1f}" y1="{by1 + 4:.1f}" x2="{bx0:.1f}" y2="{dy_line + 4:.1f}" stroke="#22d3ee" stroke-width="0.9" opacity="0.8"/>')
            lines.append(f'<line x1="{bx1:.1f}" y1="{by1 + 4:.1f}" x2="{bx1:.1f}" y2="{dy_line + 4:.1f}" stroke="#22d3ee" stroke-width="0.9" opacity="0.8"/>')
            lines.append(f'<line x1="{bx0:.1f}" y1="{dy_line:.1f}" x2="{bx1:.1f}" y2="{dy_line:.1f}" stroke="#22d3ee" stroke-width="1.0"/>')
            lines.append(f'<text x="{ocx:.1f}" y="{dy_line + 14:.1f}" text-anchor="middle" class="dim">{saxutils.escape(dim_h)}</text>')
        if dim_v:
            dx_line = bx1 + 18.0
            lines.append(f'<line x1="{bx1 + 4:.1f}" y1="{by0:.1f}" x2="{dx_line + 4:.1f}" y2="{by0:.1f}" stroke="#22d3ee" stroke-width="0.9" opacity="0.8"/>')
            lines.append(f'<line x1="{bx1 + 4:.1f}" y1="{by1:.1f}" x2="{dx_line + 4:.1f}" y2="{by1:.1f}" stroke="#22d3ee" stroke-width="0.9" opacity="0.8"/>')
            lines.append(f'<line x1="{dx_line:.1f}" y1="{by0:.1f}" x2="{dx_line:.1f}" y2="{by1:.1f}" stroke="#22d3ee" stroke-width="1.0"/>')
            lines.append(f'<text x="{dx_line + 6:.1f}" y="{ocy + 4:.1f}" class="dim">{saxutils.escape(dim_v)}</text>')

    # Footer
    lines.append(f'<text x="40" y="{H_SVG - 24}" class="sub">Generated by Blend It v3.0 Standalone (manifold3d + trimesh, zero external CAD CLI)</text>')
    lines.append('</svg>\n')
    return "\n".join(lines)


def load_and_run_script(script_path: str) -> BlendItCAD:
    """Import a `.blendit.py` script and execute its `build(cad)` entry point."""
    abs_path = os.path.abspath(script_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"CAD script not found: {abs_path}")
    spec = importlib.util.spec_from_file_location("blendit_user_script", abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load CAD script module from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    build_fn = getattr(mod, "build", None)
    if not callable(build_fn):
        raise AttributeError(f"CAD script {script_path} must define a callable `build(cad)` function.")
    cad = BlendItCAD(units="mm")
    build_fn(cad)
    return cad
