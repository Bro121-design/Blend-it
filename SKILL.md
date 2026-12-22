---
name: blend-it
description: Design, build, validate, path-trace, and export watertight 3D CAD parts, mechanical assemblies, staged product scenes, and SubD hero renders using Blend It v3.0 (local cached Sculta Rust/WASM CSG kernel + C++17 Monte Carlo path tracer with À-Trous denoiser, AgX, Spatial Truth JSON, and optional headless Blender Cycles/SubD bridge). Use whenever a user asks for 3D modeling, CAD parts, studio product renders, cutaways, blueprints, or .glb/.stl/.step/.3mf exports.
---
# Blend It v3.0

Blend It is a dual-tier, AI-first 3D engineering and studio rendering pipeline designed to minimize trial-and-error iterations by combining **exact per-part Spatial Truth JSON** with **multi-angle path-traced inspection**.

## 1. Engine Routing Decision Tree

1. **Hard-surface parametric CAD, enclosures, brackets, gears, threads, dimensioned blueprints, `.stl`/`.step`/`.3mf`:**
   Use **Tier 1 (`build`)**: write a parametric `.sculta` script and run `scripts/aether3d_build.py build`.
2. **Organic/SubD consumer products, non-destructive modifier stacks (`Subsurf`, `Bevel`, `Solidify`, `Array`, `Mirror`), or Cycles+OIDN hero lookdev:**
   Check `doctor` for `tier2_blender_ready`. If `true`, use **Tier 2 (`model-blender` or `--backend blender`)** with a declarative `.blender.json` recipe. If Blender is unavailable, approximate cleanly with `sculta-3d` (`revolve`/`loft`/`subsurf`) and render via Tier 1 C++ path tracer (`--preset hero`).
3. **Inspecting or staging existing `.glb` assets:**
   Use `scripts/aether3d_build.py render <file.glb|scene.json> <out.png>`.

## 2. Strict Quality Rules

- **Never write custom Python mesh loops or PIL/matplotlib rasterizers.** Always compile geometry with `sculta-3d` or `blender_bridge.py` and render via `aether3d_build.py`.
- **Never fake realistic human anatomy with stacked cylinders.** Import a real anatomical `.glb` base mesh or state clearly when an external character asset is needed.
- **Never deliver razor-sharp 90° CG blocks.** Follow `references/materials-and-realism.md`: add edge bevels/chamfers, panel seam gaps (`0.2–0.5 mm`), realistic wall thicknesses, and physically calibrated albedos (`0.03–0.85` linear on dielectrics).
- **Always pass `--scene` (handled automatically by `build`)** so multi-part assemblies keep all named parts and materials. Prefix temporary cutters with `_`.

## 3. Mandatory 3-Iteration Closed Repair Loop

Run up to **3 iterations** before presenting deliverables:

1. **Build & Measure:**
   ```bash
   python3 scripts/aether3d_build.py build part.sculta      --out-dir ./out --stem part      --formats glb,stl,step,3mf      --preset studio --lighting studio_soft
   ```
   Use `--clip-plane x=mid` (or `y=mid`/`z=mid`) on hollow enclosures or assemblies to inspect internal walls and standoffs.
2. **Read `out/part_qa.json` (Spatial Truth) FIRST, then inspect `out/part_studio_pbr.png`:**
   - Verify `pass == true` (`errors == []`).
   - Check every part's `size_mm`, `distance_to_floor_mm`, `pairwise_contacts`, and `overlapping_pairs`.
   - Visually inspect all 4 tiles: **1. Front 3/4 | 2. Rear 3/4 | 3. Top/Cutaway | 4. Diagnostics (Part-ID + 1px Wireframe + Magenta Back-faces)**.
3. **Compute Exact Numeric Fix & Rebuild:**
   - Do **not** eyeball offsets from PNGs—compute exact deltas directly from `bbox_min_mm`/`bbox_max_mm` in `part_qa.json`.
   - Re-run until `pass == true`, then emit final standalone hero if requested (`--mode hero --preset hero --backend auto`).

## 4. Verified Runtime References

Load only what you need (every file below matches live v3.0 behavior):
- `Sculta-Pipe` syntax, CLI flags, primitives, and top 10 CAD pitfalls: `references/sculta-cheatsheet.md`
- Calibrated PBR material table & hard-surface realism rules: `references/materials-and-realism.md`
- Spatial Truth JSON v3.0 schema, `E_*` error codes, and deterministic fixes: `references/qa-contract.md`
- Copy-pasteable working templates: `examples/01_flanged_bracket.sculta` through `examples/07_subd_speaker.blender.json`
