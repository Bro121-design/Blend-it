# Blend It

Zero-GPU CPU 3D CAD, validation, and studio PBR raytracing pipeline combining a locally cached **Rust/WASM CSG geometry kernel (`sculta-3d`)** with a **single-pass C++17 BVH PBR raytracer** (`-O3 -march=native -ffast-math -pthread`).

Designed for ~1.0s end-to-end builds without requiring a GPU or Blender runtime.

## Highlights

- **Exact Manifold CSG Kernel (`sculta-3d`):** Parametric `.sculta` scripts compiled to watertight `.glb`, `.stl`, `.step`, and `.3mf` assets with strict topological verification (`WT=ok NM=0 B=0`), 4-view orthographic PNGs, and dimensioned `.svg` engineering blueprints.
- **Single-Pass C++17 BVH PBR Raytracer (`scripts/aether3d_rt.cpp`):** Shares primary BVH traversals across 4 diagnostic studio panels simultaneously:
  1. **Studio PBR Raytraced** — GGX microfacet specular, analytic studio softbox HDRI IBL, 8-sample stratified golden-angle Fibonacci AO, 4-sample soft shadows, trilinear 3D fBm surface micro-grain, and ACES Filmic tone mapping.
  2. **World Normals** — Anti-aliased outward winding verification (`2×2` SSAA).
  3. **Topology & Wireframe** — Shaded solid with cyan triangle edges.
  4. **Studio Clay & Contact Shadow** — Matte clay silhouette, bevel, and grounding check.
- **Fast Unified Runner (`scripts/aether3d_build.py`):** Auto-compiles the C++17 raytracer and caches `sculta-3d` locally under `~/.aether3d-runtime` (zero `npx` overhead on subsequent runs).
- **AI Agent Skill Ready:** Includes `SKILL.md` and progressive engineering references (`references/`).

## Quick Start

### Prerequisites
- Python 3.9+ with `numpy` and `Pillow`
- `g++` (C++17 support + `-pthread`)
- Node.js / `npm` (for one-time local caching of `sculta-3d`)

### Build, Verify & Raytrace a `.sculta` Part
```bash
python3 scripts/aether3d_build.py build part.sculta --out-dir ./out --stem part
```
Generates `part.glb`, `part_studio_pbr.png`, `part_4view.png`, and `part_blueprint.svg`.

### Raytrace Any Existing `.glb`
```bash
python3 scripts/aether3d_build.py render model.glb studio_pbr.png
```

## Repository Structure

```text
blend-it/
├── SKILL.md
├── README.md
├── LICENSE
├── .gitignore
├── scripts/
│   ├── aether3d_build.py      # Unified build, GLB parser, and runner
│   └── aether3d_rt.cpp        # Zero-GPU single-pass C++17 BVH PBR raytracer
└── references/
    ├── architecture-and-crates.md
    ├── character-pipeline.md
    └── critique-rubric.md
```

## License

MIT License — © 2026 Mohit Chauhan
