---
name: blend-it
description: Design, build, drape cloth, validate, path-trace, and export watertight 3D CAD parts, mechanical assemblies, XPBD cloth simulations, staged product scenes, and modular Blender Cycles/GeoNodes renders using Blend It v4.0 Standalone (pure-Python manifold3d + trimesh CAD kernel + SVG blueprints + C++17 XPBD cloth simulator + C++17 Monte Carlo path tracer with À-Trous denoiser, AgX, Spatial Truth JSON, and 7-plugin Tier 2 headless Blender bridge). Zero Node.js, zero npm, zero GPU required.
---
# Blend It v4.0 Standalone

AI-first, dual-tier 3D CAD, XPBD cloth physics, spatial QA, and photoreal studio path tracing pipeline with **zero Node.js/npm** and **zero GPU** required for Tier 1.

## Tier Routing (Choose Before Writing Code)

1. **Mechanical CAD, enclosures, gears, threads, smooth revolves, `.glb`/`.stl`/`.3mf`/`.obj` + SVG blueprints:**
   Use **Tier 1 (`build`)** — write a parametric `.blendit.py` script (`def build(cad): ...`) and run `scripts/aether3d_build.py build`.
2. **Cloth draping, tablecloths, flags, fabric-over-collider simulation:**
   Use **Tier 1 (`cloth`)** — write a `.cloth.json` spec (`examples/08_cloth_drape_table.cloth.json`) and run `scripts/aether3d_build.py cloth`. Runs C++17 XPBD offline (`--backend cpp`) or Blender Cloth (`--backend blender`).
3. **Staged multi-asset product shots (multiple `.glb` files on a studio cyclorama):**
   Use **Tier 1 (`render`)** with a declarative `.scene.json` manifest (`examples/06_product_staging.scene.json`).
4. **SubD organic products, 54 modifiers, GeoNodes, physics, Grease Pencil, Cycles/EEVEE/compositor:**
   Check `doctor` for `tier2_blender_ready`. If `true`, use **Tier 2 (`model-blender` or `exec-bpy`)** with a `.blender.json` recipe (`examples/07_subd_speaker.blender.json`, `examples/09_cycles_compositor_geodesign.blender.json`). If Blender is absent, model in Tier 1 (`cad_kernel.py` + `cloth_sim.cpp`) and render with `--preset hero`.

## Strict Quality Rules

- **Always build CAD geometry via `scripts/cad_kernel.py` (`BlendItCAD`)** — never write ad-hoc Python rasterizers or unvalidated raw mesh builders.
- **Never render with PIL/matplotlib pixel loops.** Render via `scripts/aether3d_build.py` (compiled C++17 path tracer + À-Trous denoiser + AgX, or optional headless Blender).
- **Never fake realistic human characters with stacked cylinders.** Import a real anatomical `.glb` base mesh via `render`, or state that an external mesh/Blender pipeline is required.
- **Resolve scripts relative to the skill root** (`python3 <skill_dir>/scripts/aether3d_build.py ...`).
- **Native `.step` note:** Tier 1 exports exact `.glb`, `.stl`, `.3mf`, `.obj`, and `_blueprint.svg`; `.step` emits a warning noting optional `build123d`/OCP is required.

## Core Commands

```bash
# 1. Preflight check
python3 scripts/aether3d_build.py doctor

# 2. CAD build + exports + SVG blueprint + 4-tile inspection sheet + Spatial Truth QA
python3 scripts/aether3d_build.py build part.blendit.py \
  --out-dir ./out --stem part --formats glb,stl,3mf,obj --preset studio --fail-on-qa

# 3. Tier 1 C++17 XPBD cloth draping (zero Blender required)
python3 scripts/aether3d_build.py cloth examples/08_cloth_drape_table.cloth.json \
  --out-dir ./out --stem cloth_demo --backend cpp --preset studio --fail-on-qa

# 4. Path-trace any .glb / .scene.json (live cutaway via --clip-plane x=mid)
python3 scripts/aether3d_build.py render model.glb ./out/inspect.png \
  --mode sheet --preset studio --clip-plane x=mid --json-out ./out/qa.json

# 5. Tier 2 Modular Blender validation (offline) / execution (when Blender installed)
python3 scripts/blender_bridge.py validate examples/09_cycles_compositor_geodesign.blender.json
python3 scripts/aether3d_build.py model-blender examples/09_cycles_compositor_geodesign.blender.json \
  --out-dir ./out --stem showcase --engine cycles --preset studio --fail-on-qa
```

## Mandatory 3-Iteration Closed Repair Loop

Never deliver the first render uninspected. Repeat up to **3 iterations**:

1. **Read Spatial Truth JSON first (`*_qa.json`)** — inspect `pass`, `errors[]`, per-part `bbox_min_mm` / `bbox_max_mm` / `distance_to_floor_mm`, `pairwise_contacts`, and `overlapping_pairs`. Fix coordinates mathematically from exact millimeter values.
2. **Inspect the 4-tile AI Inspection Sheet (`*_studio_pbr.png`) with `view_file`:**
   - **Tile 1 (Front-Right 3/4 Beauty):** silhouette, bevel highlights, roughness contrast, grounded floor shadow, scale bar pill.
   - **Tile 2 (Rear-Left 3/4 Beauty):** rear ports/cutouts, symmetry, no missing back faces.
   - **Tile 3 (Top-Down / `--clip-plane` Cutaway):** hole alignment, concentricity, wall thickness, standoffs.
   - **Tile 4 (Diagnostics):** distinct Part-ID colors, crisp 1px screen-space wireframe, zero magenta back-face hatching.
3. **Fix root cause, rebuild, re-check:**
   - `E_EMPTY_SCENE` → register at least one non-empty solid via `cad.add_part(...)`.
   - `E_BACKFACE` → inspect winding, negative-scale transforms, or `cad.validate_all()`.
   - `E_INTERPENETRATION` → offset by exact overlap + `0.25–0.35 mm` clearance, or boolean-cut a mating pocket.
   - `E_FLOATING_PART` → seat with `solid.on(base)` / `solid.align_z0(0.0)` / `"snap_to_floor": true`.
   - `E_OUT_OF_FRAME` → triggers when `bbox_span_pct < 25` or `> 97` or `frame_coverage_pct < 3`; remove stray outlier geometry or adjust `--focal` / `--camera`.
   - `E_SPECULAR_CLIP` → keep dielectric sRGB channels `<= 0.85` or switch to `--lighting studio_soft`.

After 3 iterations, report any unresolved trade-off explicitly with the latest `*_qa.json` metrics.

## Live References & Canonical Examples

- `references/cad-api.md` — `BlendItCAD`, `Solid`, Catmull-Rom smooth `revolve`, gears, threads, blueprints
- `references/cloth-and-physics.md` — Tier 1 XPBD cloth (`cloth_sim.cpp`) & Tier 2 Blender physics
- `references/blender-modules.md` — 7 modular Tier 2 Blender plugins (54 modifiers, GeoNodes, compositor, `exec-bpy`)
- `references/materials-and-realism.md` — Calibrated PBR table & hard-surface realism checklist
- `references/qa-contract.md` — Spatial Truth JSON v3.0 schema & QA error codes
- `examples/`: `01_flanged_bracket.blendit.py` .. `05_threaded_fastener.blendit.py`, `06_product_staging.scene.json`, `07_subd_speaker.blender.json`, `08_cloth_drape_table.cloth.json`, `09_cycles_compositor_geodesign.blender.json`
