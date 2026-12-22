# Blend It v3.0

AI-first, dual-tier 3D CAD, spatial QA, and photoreal studio path tracing pipeline built for zero-GPU machines and autonomous AI agents.

## Dual-Tier Architecture

| Tier | Engine | Typical CPU Time | Capabilities |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Zero-Dependency Core)** | Local cached `sculta-3d` (Rust/WASM CSG) + C++17 **Monte Carlo Path Tracer & À-Trous Denoiser** | `~0.4s` draft / `~1.5–2.5s` studio | Exact manifold CSG CAD (`WT=ok NM=0`), multi-format export (`.glb`/`.stl`/`.step`/`.3mf`), 4-view blueprints (`.svg`), Multi-Angle AI Inspection Sheet, live `--clip-plane` cutaways, **Spatial Truth JSON**, AgX tone mapping |
| **Tier 2 (`--backend blender`)** | Headless Blender Cycles CPU + OpenImageDenoise (OIDN) + Declarative SubD/Modifier DSL | `~3–15s` CPU | True Cycles photorealism, automatic hard-surface Bevel shader, procedural node materials, SubD/Bevel/Solidify/Array/Mirror/Boolean modeling recipes — checked by the exact same Spatial Truth QA gates |

## What's New in v3.0

- **Real CPU Path Tracer (`scripts/aether3d_rt.cpp`):** 2–4 bounce Monte Carlo path tracing with NEE + MIS, Heitz GGX VNDF, multi-scattering energy conservation, clearcoat, thin-glass transmission, emission, true finite-difference normal micro-bump, shadow-terminator smoothing, curved studio cyclorama, Radiance `.hdr` support, 3-pass edge-stopping À-Trous denoiser, Blender AgX tone mapping, and exact IEC sRGB.
- **Multi-Angle AI Inspection Sheet (`--mode sheet`):** Replaces 4 redundant same-angle panels with **Front-Right 3/4 Beauty | Rear-Left 3/4 Beauty | Top-Down / Live Cutaway | Diagnostics (Part-ID + Uniform 1px Screen-Space Wireframe + Magenta Back-face Alert)**.
- **Per-Part Spatial Truth JSON (`--json-out`):** Emits exact per-part `bbox_min_mm`, `bbox_max_mm`, `centroid_mm`, `size_mm`, `distance_to_floor_mm`, pairwise `aabb_gap_mm`, triangle-level `overlapping_pairs`, `backface_pixel_pct`, `frame_coverage_pct`, and actionable `E_*` error codes (`--fail-on-qa`).
- **Hardened GLB 2.0 Loader & Multi-Asset `scene.json` Staging (`scripts/aether3d_build.py`):** Recursive `scenes`/`nodes` transform composition, inverse-transpose normals with negative-determinant winding flips, `byteStride` interleaved buffers, `normalized` ints, `COLOR_0`, embedded `baseColor`/`metallicRoughness` textures, `doubleSided`, `alphaMode`, and multi-GLB `scene.json` composition.
- **Headless Blender Bridge (`scripts/blender_bridge.py`):** Drop-in `--backend blender` Cycles + OIDN lookdev and declarative `.blender.json` SubD/modifier modeling without fragile raw `bpy` scripts.

## Quick Start

### 1. Check Environment
```bash
python3 scripts/aether3d_build.py doctor
```

### 2. Build, Export & Inspect a Parametric `.sculta` Part
```bash
python3 scripts/aether3d_build.py build examples/01_flanged_bracket.sculta   --out-dir ./out --stem bracket   --formats glb,stl,step,3mf   --preset studio --lighting studio_soft --fail-on-qa
```
Generates `bracket.glb`, `bracket.stl`, `bracket.step`, `bracket.3mf`, `bracket_studio_pbr.png`, `bracket_4view.png`, `bracket_blueprint.svg`, and `bracket_qa.json`.

### 3. Path-Trace Any `.glb` or Multi-Asset `.scene.json`
```bash
# Multi-angle AI inspection sheet + live X-mid cutaway + Spatial Truth JSON
python3 scripts/aether3d_build.py render model.glb out/inspect.png   --mode sheet --preset studio --clip-plane x=mid --json-out out/qa.json

# Clean standalone hero shot (auto-uses Blender Cycles+OIDN if installed, else C++ path tracer)
python3 scripts/aether3d_build.py render model.glb out/hero.png   --mode hero --preset hero --backend auto --lighting studio_dark
```

### 4. Declarative SubD/Modifier Modeling via Headless Blender
```bash
python3 scripts/aether3d_build.py model-blender examples/07_subd_speaker.blender.json   --out-dir ./out --stem speaker --preset studio
```

## Run Tests
```bash
python3 tests/test_glb_and_spatial.py
python3 tests/test_raytracer_e2e.py
python3 tests/test_blender_bridge.py
```

## Repository Structure

```text
Blend-it/
├── SKILL.md                        # Lean AI agent workflow & closed QA repair loop
├── README.md
├── scripts/
│   ├── aether3d_build.py           # Unified CLI, hardened GLB 2.0 loader, Spatial Truth JSON & runner
│   ├── aether3d_rt.cpp             # C++17 CPU Monte Carlo path tracer, À-Trous denoiser & AgX
│   └── blender_bridge.py           # Optional Tier 2 headless Cycles+OIDN & SubD/Modifier bridge
├── references/                     # Verified live runtime contracts only
│   ├── sculta-cheatsheet.md
│   ├── materials-and-realism.md
│   └── qa-contract.md
├── examples/                       # 7 canonical .sculta, .scene.json & .blender.json templates
├── tests/                          # GLB parser, Spatial Truth, C++ sanitizer & bridge tests
├── evals/                          # 10-prompt AI agent benchmark suite
├── docs/vision/                    # Long-term architectural vision (non-live roadmap)
└── .github/workflows/ci.yml        # Automated strict C++, ASan/UBSan & Python CI
```

## License

MIT License — © 2026 Mohit Chauhan
