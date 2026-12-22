# Blend It v3.0 Standalone

AI-first, dual-tier 3D CAD, spatial QA, and photoreal studio path tracing pipeline built for zero-GPU machines and autonomous AI agents — **zero Node.js, zero npm, and zero external CAD CLI required.**

## Dual-Tier Architecture

| Tier | Engine | Typical CPU Time | Capabilities |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Standalone Core)** | Pure-Python `scripts/cad_kernel.py` (`manifold3d` + `trimesh`) + C++17 **Monte Carlo Path Tracer & À-Trous Denoiser** | `~0.4s` draft / `~1.5–2.5s` studio | Exact watertight manifold CSG CAD (`build`), `.glb`/`.stl`/`.3mf`/`.obj` export, 4-view dimensioned SVG blueprints (`_blueprint.svg`), 4-tile Multi-Angle AI Inspection Sheet, live `--clip-plane` cutaways, **Spatial Truth JSON v3.0**, AgX tone mapping |
| **Tier 2 (`--backend blender`)** | Headless Blender 4.x Cycles CPU + OpenImageDenoise (OIDN) + Declarative SubD/Modifier DSL | `~3–15s` CPU | Cycles photorealism, automatic hard-surface Bevel shader, procedural node materials, SubD/Bevel/Solidify/Array/Mirror/Boolean recipes — checked by the exact same Spatial Truth QA gates |

## Key Features

- **Standalone Python CAD Kernel (`scripts/cad_kernel.py`):** Exact manifold CSG powered by `manifold3d` (Apache-2.0) and `trimesh` (MIT) in millimeters (Z-up). Includes `box`, `bevel_box`, `cyl`, `cone`, `sphere`, `torus`, `pipe`, `revolve`, `extrude2d`, involute `gear`, watertight helical `thread`, `shell`, boolean operators (`+`, `-`, `^`), patterns, `align_z0`/`on`, `clearance`/`section` checks, strict watertight validation, mm→m Z-up→Y-up `.glb` export (with transmission/IOR/clearcoat/emissive extensions), mm `.stl`/`.3mf`/`.obj` export, and 4-view dimensioned SVG blueprint generation.
- **CPU Monte Carlo Path Tracer (`scripts/aether3d_rt.cpp`):** 2–4 bounce path tracing with NEE + MIS rectangular softboxes, Heitz GGX VNDF, Smith correlated G, multi-scattering compensation, clearcoat, thin-glass transmission, emission, UB-free finite-difference 3D fBm micro-bump, shadow-terminator offset, curved studio cyclorama, 4 lighting presets, optional Radiance `.hdr` loader, 3-pass edge-stopping À-Trous denoiser, Blender AgX tone mapping, and exact IEC 61966-2-1 sRGB encoding.
- **4-Tile AI Inspection Sheet (`--mode sheet`):** **Front-Right 3/4 Beauty | Rear-Left 3/4 Beauty | Top-Down / Live Cutaway | Diagnostics (Part-ID + Uniform 1px Screen-Space Wireframe + Magenta Back-face Alert)**.
- **Per-Part Spatial Truth JSON v3.0 (`--json-out`):** Reports per-part `bbox_min_mm`, `bbox_max_mm`, `centroid_mm`, `size_mm`, `distance_to_floor_mm`, pairwise `aabb_gap_mm`, triangle-level `overlapping_pairs`, `backface_pixel_pct`, `frame_coverage_pct`, and actionable `E_*` error codes (`--fail-on-qa`).
- **Hardened GLB 2.0 Loader & Multi-Asset Staging (`scripts/aether3d_build.py`):** Recursive `scenes`/`nodes` transforms, inverse-transpose normals with negative-determinant winding flips, `byteStride` interleaved buffers, `normalized` ints, `COLOR_0`, embedded textures, `doubleSided`, `alphaMode`, and declarative `.scene.json` composition.
- **Optional Blender Bridge (`scripts/blender_bridge.py`):** Standalone recipe validation (`validate`) plus headless Cycles CPU + OIDN rendering and SubD modeling recipes.

## Quick Start

### 1. Install Tier 1 Python Dependencies
```bash
pip install manifold3d trimesh numpy Pillow networkx lxml
```
*(Optional: install Blender 4.x on `PATH` for Tier 2 Cycles rendering and SubD recipes. `networkx` and `lxml` enable `.3mf` export via `trimesh`.)*

### 2. Run Preflight Check
```bash
python3 scripts/aether3d_build.py doctor
```

### 3. Build, Export, Blueprint & QA-Check a `.blendit.py` Part
```bash
python3 scripts/aether3d_build.py build examples/01_flanged_bracket.blendit.py \
  --out-dir ./out --stem bracket \
  --formats glb,stl,3mf,obj \
  --preset studio --lighting studio_soft --fail-on-qa
```
Generates `bracket.glb`, `bracket.stl`, `bracket.3mf`, `bracket.obj`, `bracket_blueprint.svg`, `bracket_studio_pbr.png`, and `bracket_qa.json`.

### 4. Path-Trace Any `.glb` or `.scene.json`
```bash
# Multi-angle AI inspection sheet + live X-mid cutaway + Spatial Truth JSON
python3 scripts/aether3d_build.py render ./out/enclosure.glb ./out/inspect.png \
  --mode sheet --preset studio --clip-plane x=mid --json-out ./out/qa.json

# Clean standalone hero shot (auto-uses Blender Cycles+OIDN if installed, else C++ path tracer)
python3 scripts/aether3d_build.py render ./out/bracket.glb ./out/hero.png \
  --mode hero --preset hero --backend auto --lighting studio_dark
```

## Repository Layout

```text
Blend-it/
├── SKILL.md
├── README.md
├── LICENSE
├── .github/workflows/ci.yml
├── scripts/
│   ├── cad_kernel.py               # Standalone manifold3d + trimesh CAD kernel & SVG blueprints
│   ├── aether3d_build.py           # GLB 2.0 loader, Spatial Truth JSON & unified CLI runner
│   ├── aether3d_rt.cpp             # C++17 Monte Carlo path tracer, À-Trous denoiser & AgX
│   └── blender_bridge.py           # Optional Tier 2 headless Blender Cycles + SubD DSL bridge
├── references/
│   ├── cad-api.md
│   ├── materials-and-realism.md
│   └── qa-contract.md
├── examples/                       # 7 canonical .blendit.py, .scene.json & .blender.json templates
├── tests/                          # CAD kernel, GLB/Spatial, C++ E2E + ASan/UBSan & bridge tests
├── evals/                          # 10-task AI agent benchmark suite & scorer
└── docs/vision/                    # Non-live long-term architectural roadmap (quarantined)
```

## Note on Native `.step` Export

Tier 1 uses `manifold3d` exact mesh CSG and exports `.glb`, `.stl`, `.3mf`, and `.obj` natively. If exact B-rep `.step` output is needed later, add an optional `build123d`/OCP exporter plugin.

## License

MIT License — © 2026 Mohit Chauhan
