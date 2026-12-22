# Sculta-Pipe Verified Cheatsheet (Blend It v3.0)

`sculta-3d` is a pure-Rust/WASM exact manifold CSG engine (Z-up coordinates). `scripts/aether3d_build.py build` caches it under `~/.aether3d-runtime/node_modules/.bin/sculta-3d` and runs it with `--strict --critique --scene`.

## 1. Core Rules & Structure

- Start CAD scripts with `units("mm")` (numbers default to meters otherwise; `.glb` scales to meters while `.3mf`/`.step` keep mm).
- Primitives center at `(0, 0, 0)` unless placed with `at=(x, y, z)` or `z0=Z` (`z0=` overrides Z).
- Comments start with `#`. Floor division is `//`.
- Prefix temporary cutters/helpers with `_` (`_hole = ...`) so they never enter exported scenes.
- Pipe syntax: `part = expr | op | op`. Assign edits back (`plate = plate | cut(_hole)`).
- Persistent helpers:
  - Macros: `def bolt_ring(n, r, z=0) = [(r*cos(2*pi*i/n), r*sin(2*pi*i/n), z) for i in range(n)]`
  - Comprehensions: `[cyl(2, 10, at=(i*10, 0, 0)) for i in range(4)]`
  - Math: `+ - * / // % sqrt sin cos tan asin acos atan atan2 abs pi floor ceil round min max clamp pow rand(i, seed=0)`

## 2. Primitives

| Primitive | Signature / Notes |
| :--- | :--- |
| Box | `box(sx, sy, sz, at=, z0=)` |
| Cylinder | `cyl(r, h, segs=32, axis=x\|y\|z, at=, z0=)` (`segs=6` = hex) |
| Cone / Frustum | `cone(r0, r1, h)` |
| Sphere / Ico | `sphere(r, segs=32, rings=)` / `icosphere(r, subdiv=1)` |
| Torus | `torus(R, r, segs=32, rings=)` (`0 < r < R`) |
| Hollow Tube | `pipe(ro, ri, h, segs=32)` |
| Involute Gear | `gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0)` |
| 2D Extrude | `extrude2d([(x,y), ...], z0, z1, holes=)` |
| Lathe / Revolve | `revolve([(r, z), ...], segs=32)` (repeat first point for closed ring) |
| Smooth Loft | `loft([(z, [(x,y), ...]), ...], segs=24)` |
| Helical Thread | `thread(r0, r1, pitch, turns)` |
| Arc / Polyline Pipe | `arc_tube(center=, rx=, rz=, start=-90, end=90, r=)` / `tube([(x,y,z), ...], r=)` |
| Thickened Sheet | `sheet([[(x,y,z), ...], ...], t=0.02)` |
| 3D Vector Text | `text3d("TEXT", height=0.3, depth=0.08)` |
| External Mesh | `load("path.glb\|obj\|stl")` |

## 3. Operations, Relational Placement & Queries

- **Booleans:** `add(b, at=)`, `cut(b, at=)`, `intersect(b)` — batch multiple holes with `at=[(x,y,z), ...]`.
- **Features:**
  - `bevel(edges, w, segs=3)` — selectors: `vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `sharp`, `all`.
  - `shell(t, open_top=true)` — hollow solid with wall thickness `t`.
  - `subsurf(levels=1, crease=false)` — Catmull-Clark subdivision.
  - `extrude(faces, d)` / `inset(faces, amt, depth=0)` — selectors: `top`, `bottom`, `sides`, `all`.
  - `mirror(x|y|z)`, `pattern_linear(n, step=(dx,dy,dz))`, `pattern_radial(n, r=, axis=z)`, `decimate(ratio=0.5)`.
- **Placement:** `move(x, y, z)`, `rot(rx, ry, rz)` (degrees), `scale(sx, sy, sz)`, `on(base)`, `align(x|y|z, min|center|max, val)`, `align_z0(z)`.
- **Materials:**
  ```sculta
  mat("anodized_black", color=(0.06, 0.065, 0.075), metallic=0.88, roughness=0.30)
  mat("glass", color=(0.95, 0.98, 1.0), metallic=0.0, roughness=0.05, transmission=0.92, ior=1.5)
  mat("led_green", color=(0.1, 0.9, 0.45), emissive=(0.15, 1.0, 0.5), emissive_strength=4.0)
  ```
  Colors are display sRGB (`0..1`) and auto-converted to linear in `.glb`. Always give distinct material names to distinct colors.
- **Spatial Queries:** `section(part, z)` (cross-section loops & area) and `clearance(a, b)` (exact minimum 3D gap).

## 4. Top 10 CAD Pitfalls & Deterministic Fixes

1. **Coplanar grazing cutters fail `--strict`:** Make through-cutters taller than the solid (`H + 20`) and centered so faces never kiss coplanarly.
2. **Kissing `add()` joins create non-manifold seams:** Overlap joined bodies by `0.05–0.5 mm` before `add()`.
3. **`bevel()` after `shell()` or `cut()` fails:** Apply outer `bevel(vertical, r, segs=3)` **before** `shell()` or complex boolean cuts.
4. **Boolean-merging separate assembly parts destroys Part-IDs & materials:** Leave distinct parts as separate named variables (`base = ...`, `lid = ...`) — `build` passes `--scene` automatically.
5. **Reusing a material name with new colors:** Give each color a unique name (`"panel_" + i`).
6. **Chaining 12 separate `cut()` calls:** Batch into one `cut(_hole, at=[...])` for cleaner manifold topology.
7. **Low segment counts on printable bores:** Use `segs=48` or `segs=64` for cylindrical holes and shafts.
8. **Silent 1000× unit drift:** Always place `units("mm")` on line 1 and verify `size_mm` in `*_qa.json`.
9. **Floating sub-parts:** Use `on(base)` or `align_z0(target_z)` instead of hand-typing approximate Z heights.
10. **Unwanted helper parts in export:** Prefix every cutter/construction helper with `_` or call `del("name")`.
