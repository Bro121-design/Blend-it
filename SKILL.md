---
name: blend-it
description: Design, build, validate, raytrace, and export watertight 3D CAD parts, mechanical assemblies, organic forms, and studio PBR previews using Blend It (local cached Sculta Rust/WASM solid-modeling kernel + single-pass Zero-GPU C++17 BVH PBR raytracer with studio softbox IBL, stratified Fibonacci AO, soft shadows, and 2x2 SSAA). Use whenever a user asks for 3D modeling, CAD parts, studio PBR renders, dimensioned SVG blueprints, or watertight .glb/.stl/.step/.3mf exports.
allowed-tools: execute_bash view_file write_to_file
---
# Blend It

Blend It combines two real compiled engines (Zero-GPU CPU, ~1.0s end-to-end) instead of crude Python mesh/rasterizer scripts:

1. **Geometry Kernel — Local Cached `sculta-3d` (Compiled Rust/WASM):** Installed once in `~/.aether3d-runtime/node_modules/.bin/sculta-3d` (zero `npx` overhead). Performs exact manifold CSG booleans, bevels, threads, gears, lofts, revolves, pipes, `--strict` topological verification (`WT=ok NM=0 B=0`, genus & cross-section proofs), lean `.glb`/`.stl`/`.step`/`.3mf` export, 4-view orthographic `.png`, and dimensioned `.svg` engineering blueprints.
2. **Studio Renderer — `scripts/aether3d_rt.cpp` (Compiled C++17 BVH PBR Raytracer, `-O3 -march=native -ffast-math`):** Single-pass primary-ray sharing across all 4 panels (`4×` fewer primary BVH traversals), near-child-first BVH traversal, stratified golden-angle Fibonacci AO (8 samples), 4-sample soft shadows, analytic studio softbox HDRI IBL, smooth 3D trilinear fBm micro-grain, ACES Filmic tone mapping, and `2×2` SSAA (~500 ms for 1920×514):
   - **Panel 1 — Studio PBR Raytraced:** GGX specular + Softbox IBL + stratified AO + soft contact shadows.
   - **Panel 2 — World Normals:** Anti-aliased outward normal verification.
   - **Panel 3 — Topology & Wireframe:** Shaded solid with crisp cyan triangle edges.
   - **Panel 4 — Studio Clay & Contact Shadow:** Neutral matte clay for silhouette, bevel, and grounding checks.

## Strict Quality Rules (No Cheap Fallbacks)

- **Never write custom Python Delaunay/lathe/cylinder geometry scripts** when `sculta-3d` can build exact manifold CSG solids.
- **Never render 3D meshes with a Python/PIL/matplotlib pixel loop.** Always render `.glb` outputs with `scripts/aether3d_build.py` (compiled C++17 BVH raytracer) and/or `sculta-3d --render`.
- **Never fake realistic human characters with stacked cylinders or lathes.** For characters/creatures, either import a real anatomical base mesh (`.glb`/`.obj`, e.g., MPFB2 CC0 or Meta MHR) via `load("mesh.glb")` and render/inspect it with `aether3d_build.py render`, or state clearly when an external anatomical base mesh / Blender / GPU sidecar is needed rather than delivering a wooden-toy mannequin.

## Core Workflow

1. **Write a parametric `Sculta-Pipe` script (`.sculta`):**
   - Start with `units("mm")` for CAD/parts.
   - Use shared parameters, `bevel(vertical, r, segs=3)` before cuts, taller through-cutters (`H + 20`) to avoid coplanar grazing, batched `cut(_hole, at=[...])`, `_` prefixes for temporary cutters, and PBR `mat("name", color=(r,g,b), metallic=..., roughness=...)`.
   - Include a spatial check such as `section(part, H / 2)` or `clearance(a, b)`.
2. **Build, verify, and raytrace in one command (~1.0s warm):**
   ```bash
   python3 scripts/aether3d_build.py build part.sculta --out-dir ./out --stem part
   ```
   Outputs `part.glb`, `part_studio_pbr.png`, `part_4view.png`, and `part_blueprint.svg`.
3. **Raytrace any existing `.glb` directly (~0.5s warm):**
   ```bash
   python3 scripts/aether3d_build.py render model.glb studio_pbr.png
   ```
4. **Visually inspect before presenting:** Always inspect `*_studio_pbr.png` with `view_file` to verify silhouette, hole depth/shadows, outward normals, clean wireframe topology, and floor contact shadow before delivering files to the user.

## Progressive Reference Routing

- Rust workspace crate stack, MIT/Apache-2.0 license audit, and Salsa/Rapier3D architecture: `references/architecture-and-crates.md`
- Game-ready characters (`MHR`/`MPFB2` base meshes, `wrap_cage` nICP, ARKit 52, hair cards, XPBD cloth): `references/character-pipeline.md`
- Visual critique & numeric QA gates: `references/critique-rubric.md`
