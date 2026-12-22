# Standalone Python CAD API Reference (`scripts/cad_kernel.py`)

Blend It v4.2 Standalone replaces external CAD CLIs with `BlendItCAD`, a pure-Python exact manifold CSG kernel powered by `manifold3d` (Apache-2.0) and `trimesh` (MIT).

## 1. Script Contract & Coordinate System

Every `.blendit.py` script defines a single entry point:

```python
def build(cad):
    base = cad.bevel_box(80.0, 50.0, 10.0, r=5.0, chamfer=0.6, z0=0.0)
    hole = cad.cyl(6.0, 30.0, z0=-10.0)
    cad.add_part("plate", base - hole, color=(0.76, 0.78, 0.81), metallic=0.95, roughness=0.24)
```

- **Script units:** millimeters (`mm`), **Z-up** right-handed (`+X` right, `+Y` depth/back, `+Z` up).
- **`.glb` export:** automatically converted to **meters** (`mm / 1000.0`) and **Y-up** (`x' = x, y' = z, z' = -y`, `det = +1`) with crease-split vertex normals and glTF 2.0 material extensions.
- **`.stl`, `.3mf`, `.obj` exports:** kept in **millimeters (Z-up)** for 3D printing and CAD interoperability.
- **Blueprints (`_blueprint.svg`):** 4-view orthographic SVG (`TOP`, `ISOMETRIC 3/4`, `FRONT`, `RIGHT`) generated directly from mesh crease/feature edges with exact millimeter bounding dimensions.

## 2. `BlendItCAD` Primitives

| Method | Key Parameters | Default Anchor |
| :--- | :--- | :--- |
| `cad.box(w, d, h, center=False, z0=0.0, at=None)` | Width X, depth Y, height Z | Centered XY, bottom at `z0=0` |
| `cad.bevel_box(w, d, h, r=2.0, segs=4, chamfer=0.0, z0=0.0, at=None)` | Rounded vertical corners + optional top/bottom chamfer bevel | Centered XY, bottom at `z0=0` |
| `cad.cyl(r, h, segs=48, center=False, z0=0.0, at=None)` | Radius, height | Centered XY, bottom at `z0=0` |
| `cad.cone(r_low, r_high, h, segs=48, center=False, z0=0.0, at=None)` | Frustum/cone radii (`0` allowed at either end) | Centered XY, bottom at `z0=0` |
| `cad.sphere(r, segs=32, center=True, z0=None, at=None)` | Geodesic sphere | Centered at `(0, 0, 0)` |
| `cad.torus(major_r, minor_r, segs=48, rings=24, center=True, z0=None, at=None)` | Requires `major_r > minor_r > 0` | Centered at `(0, 0, 0)` |
| `cad.pipe(outer_r, inner_r, h, segs=48, center=False, z0=0.0, at=None)` | Clean annulus extrusion | Centered XY, bottom at `z0=0` |
| `cad.extrude2d(profile, h, holes=None, divisions=0, twist_deg=0.0, scale_top=(1,1), z0=0.0)` | 2D contour or `CrossSection` + optional hole polygons | Bottom at `z0=0` |
| `cad.revolve(profile_rz, segs=64, degrees=360.0, smooth=False, steps_per_seg=6, z0=None)` | Closed `(radius, z)` profile (`r >= 0`) around Z; optional corner-preserving Catmull-Rom smoothing | Profile Z |
| `cad.gear(teeth, module=2.0, h=10.0, bore=0.0, pressure_angle_deg=20.0, backlash=0.08, z0=0.0)` | True involute spur gear (`pitch_r = module * teeth / 2`) | Centered XY, bottom at `z0=0` |
| `cad.thread(minor_r, major_r, pitch, turns, segs_per_turn=32, lead_in=True, z0=0.0)` | Watertight helical ISO-style external thread solid | Centered XY, bottom at `z0=0` |
| `cad.shell(solid, wall, open_top=True, open_bottom=False, segs=32)` | Uniform wall hollowing for prismatic/vertical-walled solids | Preserves outer bbox |

## 3. `Solid` Booleans, Transforms & Patterns

- **Operators:** `a + b` (union), `a - b` (difference), `a ^ b` (intersection).
- **Batched methods:** `solid.add(*others, at=pts)`, `solid.cut(*cutters, at=pts)`, `solid.union(*others)`, `solid.intersect(other)`.
- **Transforms (return new `Solid`):** `move(x, y, z)`, `rot(rx, ry, rz)` (degrees), `scale(s)`, `mirror(normal)`, `align_z0(z=0.0)`, `center_xy(x=0.0, y=0.0)`, `on(other, gap=0.0)`, `trim_by_plane(normal, origin_offset)`.
- **Patterns:** `at(points)`, `pattern_linear(count, step)`, `pattern_radial(count, radius=0.0, start_deg=0.0, sweep_deg=360.0, center=(0,0,0), rotate_items=True)`.
- **Inspection:** `bbox()`, `size()`, `volume()`, `surface_area()`, `genus()`, `min_gap(other)`, `status()`, `is_empty()`, `slice(z)`, `to_trimesh()`.

## 4. Part Registration & Spatial Checks

```python
cad.add_part(
    "acrylic_window",
    window_solid,
    color=(0.94, 0.98, 1.0),    # Display sRGB (auto-linearized for glTF)
    metallic=0.0,
    roughness=0.05,
    alpha=1.0,
    transmission=0.92,          # Exports KHR_materials_transmission
    ior=1.50,                   # Exports KHR_materials_ior
    clearcoat=0.0,              # Exports KHR_materials_clearcoat
    emissive=(0.0, 0.0, 0.0),   # Display sRGB emissive color
    emissive_strength=1.0,      # Exports KHR_materials_emissive_strength
    double_sided=False,
)
cad.clearance("part_a", "part_b")  # Exact manifold min_gap recorded in QA JSON
cad.section("part_a", 12.0)        # Cross-section area/contours/bounds recorded in QA JSON
```

## 5. Strict Validation Rules

`cad.validate_all()` runs automatically on every export and checks every registered part for:
1. `manifold3d.Error.NoError` status.
2. Non-empty triangle count.
3. `trimesh.is_watertight == True`.
4. Strictly positive signed volume (`volume > 0.0`, verifying outward winding).

## 6. Top CAD Pitfalls to Avoid

1. **Coplanar through-cutters:** Make cutting cylinders/boxes taller than the part (`H + 20`, `z0=-10`) so faces never graze coplanarly.
2. **Interpenetrating multi-part assemblies:** Cut matching shaft bores / window pockets with `0.15–0.35 mm` radial clearance, or seat stacked parts flush via `on(base, gap=0.0)`. Overlapping solids fail `E_INTERPENETRATION`.
3. **Floating fasteners/collars:** Keep unsupported parts seated on floor (`z0=0`) or within `<= 2.0 mm` of their mating part (`on(base, gap=0.05)`).
4. **Bevel before cutting:** Prefer `cad.bevel_box(...)` for the outer body, then subtract holes and pockets.
5. **Meshing spur gears:** Place gears at center distance `cd = module * (z1 + z2) / 2.0`, rotate the mating gear by `180.0 / z2` degrees around Z, and keep `backlash >= 0.06` mm so `clearance()` is positive.
6. **Zero-thickness bosses on curved shells:** Overlap joined sub-solids by `0.5–2.0 mm` *before* unioning (`base + boss`), never only touching at a knife-edge seam.
7. **Mirroring notes:** `solid.mirror([1, 0, 0])` keeps valid outward winding inside `manifold3d`, and glTF negative-scale nodes (`scale: [-1, 1, 1]`) are flipped properly by `scripts/aether3d_build.py`.
8. **Missing `.step` expectation:** Tier 1 outputs `.glb`, `.stl`, `.3mf`, `.obj`, and `_blueprint.svg`. Requesting `step` emits a warning until optional `build123d`/OCP is added.
