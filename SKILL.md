---
name: blend-it
description: Design, build, validate, path-trace, and export watertight 3D CAD parts, mechanical assemblies, staged product scenes, and SubD hero renders using Blend It v3.0 Standalone (pure-Python manifold3d + trimesh CAD kernel + SVG blueprints + C++17 Monte Carlo path tracer with À-Trous denoiser, AgX, Spatial Truth JSON, and optional headless Blender Cycles/SubD bridge). Zero Node.js, zero npm, zero GPU required.
---
# Blend It v3.0 Standalone

AI-first, dual-tier 3D CAD, spatial QA, and photoreal studio path tracing pipeline with **zero Node.js/npm** and **zero GPU** required for Tier 1.

## Tier Routing (Choose Before Writing Code)

1. **Mechanical CAD, enclosures, gears, threads, revolves, multi-part assemblies, `.glb`/`.stl`/`.3mf`/`.obj` + SVG blueprints:**
   Use **Tier 1 (`build`)** — write a parametric `.blendit.py` script defining `def build(cad): ...` and run `scripts/aether3d_build.py build`.
2. **Staged multi-asset product shots (multiple `.glb` files on a studio cyclorama):**
   Use **Tier 1 (`render`)** with a declarative `.scene.json` manifest (see `examples/06_product_staging.scene.json`).
3. **SubD organic consumer electronics, soft bevels, procedural Cycles node shaders (wood/fabric/ceramic):**
   Run `python3 scripts/aether3d_build.py doctor` and check `tier2_blender_ready`. If `true`, use **Tier 2 (`model-blender` or `--backend blender`)** with a `.blender.json` recipe (`examples/07_subd_speaker.blender.json`). If Blender is unavailable, model cleanly in Tier 1 (`revolve`, `bevel_box`, `torus`, `shell`) and render with `--preset hero`.

## Strict Quality Rules

- **Always build CAD geometry via `scripts/cad_kernel.py` (`BlendItCAD`)** — never write ad-hoc Python rasterizers or unvalidated raw mesh builders. Every exported part passes `manifold3d` `Error.NoError` and `trimesh.is_watertight == True`.
- **Never render with PIL/matplotlib pixel loops.** Render via `scripts/aether3d_build.py` (compiled C++17 path tracer + À-Trous denoiser + AgX, or optional headless Blender Cycles CPU).
- **Never fake realistic human characters with stacked cylinders.** Import a real anatomical `.glb` base mesh via `render`, or clearly state that an external mesh/Blender pipeline is required.
- **Resolve scripts relative to the skill root** (`python3 <skill_dir>/scripts/aether3d_build.py ...`).
- **Native `.step` note:** Tier 1 exports exact `.glb`, `.stl`, `.3mf`, and `.obj` plus dimensioned `_blueprint.svg`. Requesting `.step` emits a warning explaining that optional `build123d`/OCP is required for native B-rep STEP.

## Core Workflow

1. **Preflight (once per environment):**
   ```bash
   python3 scripts/aether3d_build.py doctor
   ```
2. **Build, export, blueprint, path-trace & run Spatial Truth QA:**
   ```bash
   python3 scripts/aether3d_build.py build part.blendit.py \
     --out-dir ./out --stem part \
     --formats glb,stl,3mf,obj \
     --preset studio --lighting studio_soft --fail-on-qa
   ```
   Outputs `part.glb`, `part.stl`, `part.3mf`, `part.obj`, `part_blueprint.svg`, `part_studio_pbr.png` (4-tile AI Inspection Sheet), and `part_qa.json` (Spatial Truth v3.0).
3. **Path-trace any `.glb` or `.scene.json` directly (with optional live cutaway):**
   ```bash
   python3 scripts/aether3d_build.py render model.glb ./out/inspect.png \
     --mode sheet --preset studio --clip-plane x=mid --json-out ./out/qa.json
   ```
   Use `--mode hero --preset hero --backend auto` for a clean shareable hero shot, or `--mode turnaround` for a 4-angle sheet.
4. **Validate or run Tier 2 Blender SubD recipes:**
   ```bash
   python3 scripts/blender_bridge.py validate examples/07_subd_speaker.blender.json
   python3 scripts/aether3d_build.py model-blender examples/07_subd_speaker.blender.json \
     --out-dir ./out --stem speaker --preset studio --fail-on-qa
   ```

## Mandatory 3-Iteration Closed Repair Loop

Never deliver the first render uninspected. Repeat up to **3 iterations**:

1. **Read Spatial Truth JSON first (`*_qa.json`)** — inspect `pass`, `errors[]`, per-part `bbox_min_mm` / `bbox_max_mm` / `distance_to_floor_mm`, `pairwise_contacts`, and `overlapping_pairs`. Fix coordinates mathematically from exact millimeter values, never by guesswork.
2. **Inspect the 4-tile AI Inspection Sheet (`*_studio_pbr.png`) with `view_file`:**
   - **Tile 1 (Front-Right 3/4 Beauty):** silhouette, bevel highlights, roughness contrast, grounded floor shadow.
   - **Tile 2 (Rear-Left 3/4 Beauty):** rear ports/cutouts, symmetry, no missing back faces.
   - **Tile 3 (Top-Down / `--clip-plane` Cutaway):** hole alignment, concentricity, wall thickness, standoffs.
   - **Tile 4 (Diagnostics):** distinct Part-ID colors, crisp 1px screen-space wireframe, zero magenta back-face hatching.
3. **Fix root cause, rebuild, re-check:**
   - `E_EMPTY_SCENE` → register at least one non-empty solid with `cad.add_part(...)`.
   - `E_BACKFACE` → inspect winding, negative-scale transforms, or `cad.validate_all()`.
   - `E_INTERPENETRATION` → offset by exact overlap + `0.25–0.35 mm` clearance, or boolean-cut a mating pocket/bore.
   - `E_FLOATING_PART` → seat with `solid.on(base)` / `solid.align_z0(0.0)` / `"snap_to_floor": true`.
   - `E_OUT_OF_FRAME` → remove stray distant geometry or adjust `--focal` / `--camera`.
   - `E_SPECULAR_CLIP` → keep dielectric sRGB channels `<= 0.85` or switch to `--lighting studio_soft`.

After 3 iterations, report any unresolved trade-off explicitly with the latest `*_qa.json` metrics.

## Live References & Canonical Examples

- Standalone Python CAD API (`BlendItCAD`, `Solid`, blueprints, pitfalls): `references/cad-api.md`
- Calibrated PBR material table & manufacturing realism checklist: `references/materials-and-realism.md`
- Spatial Truth JSON v3.0 schema & QA error codes: `references/qa-contract.md`
- Working templates:
  - `examples/01_flanged_bracket.blendit.py` — CNC bracket with chamfered base, boss & counterbored bolt circle
  - `examples/02_spur_gear_assembly.blendit.py` — meshing involute pinion + brass wheel + anodized plate
  - `examples/03_electronics_enclosure.blendit.py` — shelled enclosure, standoffs, USB-C cut, glass window & LED
  - `examples/04_revolved_vessel.blendit.py` — smooth ceramic revolve + brass torus collar
  - `examples/05_threaded_fastener.blendit.py` — M12 titanium hex socket bolt with helical threads + washer
  - `examples/06_product_staging.scene.json` — multi-asset studio cyclorama staging
  - `examples/07_subd_speaker.blender.json` — Tier 2 SubD walnut studio monitor recipe
