# Blend It v4.0 Standalone

AI-first, dual-tier 3D CAD, XPBD cloth physics, Spatial Truth QA, and photoreal studio path tracing pipeline — **zero Node.js, zero npm, and zero GPU required for Tier 1**, paired with a **7-plugin modular Tier 2 headless Blender suite**.

## Dual-Tier Architecture

| Tier | Engine | Capabilities |
| :--- | :--- | :--- |
| **Tier 1 (Standalone Core)** | `scripts/cad_kernel.py` (`manifold3d` + `trimesh`) + `scripts/cloth_sim.cpp` (C++17 XPBD) + `scripts/aether3d_rt.cpp` (C++17 Monte Carlo Path Tracer + À-Trous Denoiser) | Exact watertight CSG CAD (`build`), smooth Catmull-Rom `revolve`, involute gears, helical threads, `.glb`/`.stl`/`.3mf`/`.obj` export, 4-view dimensioned SVG blueprints, XPBD cloth draping (`cloth`) with BVH collision & self-collision, 4-tile AI Inspection Sheet, live `--clip-plane` cutaways, **Spatial Truth JSON v3.0**, AgX tone mapping |
| **Tier 2 (`--backend blender`)** | `scripts/blender_bridge.py` + 7 plugins in `scripts/blender_modules/` | Cycles CPU (+ OIDN) / EEVEE / Workbench, compositor FX, 54 modifiers, BMesh ops, Geometry Nodes presets, Cloth/Rigid/Soft/Fluid/Ocean + 13 Force Fields, Grease Pencil Line Art, animation video export, universal I/O, and managed `exec-bpy` escape hatch |

## Quick Start

### 1. Install Tier 1 Python Dependencies
```bash
pip install manifold3d trimesh numpy Pillow networkx lxml
```
*(Optional: install Blender 4.x on `PATH` for Tier 2. `networkx` and `lxml` enable `.3mf` export via `trimesh`.)*

### 2. Preflight Check
```bash
python3 scripts/aether3d_build.py doctor
```

### 3. Build a Parametric `.blendit.py` CAD Part
```bash
python3 scripts/aether3d_build.py build examples/01_flanged_bracket.blendit.py \
  --out-dir ./out --stem bracket \
  --formats glb,stl,3mf,obj --preset studio --lighting studio_soft --fail-on-qa
```

### 4. Simulate XPBD Cloth Draping (Zero Blender Required)
```bash
python3 scripts/aether3d_build.py cloth examples/08_cloth_drape_table.cloth.json \
  --out-dir ./out --stem silk_drape --backend cpp --preset studio --fail-on-qa
```

### 5. Path-Trace Any `.glb` or Multi-Asset `.scene.json`
```bash
python3 scripts/aether3d_build.py render ./out/enclosure.glb ./out/inspect.png \
  --mode sheet --preset studio --clip-plane x=mid --json-out ./out/qa.json
```

### 6. Validate / Run Tier 2 Modular Blender Recipes
```bash
python3 scripts/blender_bridge.py validate examples/09_cycles_compositor_geodesign.blender.json
python3 scripts/aether3d_build.py model-blender examples/09_cycles_compositor_geodesign.blender.json \
  --out-dir ./out --stem showcase --engine cycles --preset studio --fail-on-qa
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
│   ├── cloth_sim.cpp               # Zero-GPU C++17 XPBD cloth simulator (5 fabric presets)
│   ├── aether3d_rt.cpp             # C++17 Monte Carlo path tracer, À-Trous denoiser & AgX
│   ├── aether3d_build.py           # Unified CLI runner, GLB 2.0 loader & Spatial Truth QA
│   ├── blender_bridge.py           # Tier 2 modular headless Blender orchestrator
│   └── blender_modules/            # 7 plugins: shader, render/comp, modeling/UV, geo_nodes, physics, anim/GP, io
├── references/
│   ├── cad-api.md
│   ├── cloth-and-physics.md
│   ├── blender-modules.md
│   ├── materials-and-realism.md
│   └── qa-contract.md
├── examples/                       # 9 canonical .blendit.py, .scene.json, .cloth.json & .blender.json templates
├── tests/                          # 5 test suites (CAD, GLB/Spatial, RT E2E+ASan/UBSan, Cloth+Tier2, Bridge)
├── evals/                          # 10-task AI agent benchmark suite & scorer
└── docs/vision/                    # Non-live long-term architectural roadmap (quarantined)
```

## Note on Native `.step` Export

Tier 1 uses `manifold3d` exact mesh CSG and exports `.glb`, `.stl`, `.3mf`, and `.obj` natively. For native B-rep `.step` output, add an optional `build123d`/OCP backend.

## License

MIT License — © 2026 Mohit Chauhan


## Interactive Browser Studio (v6.1)
Inspect any `.glb` or `.blendit.py` (static or animated `build(cad, t)`) interactively in the browser with live lighting presets, key/fill/exposure controls, orbit/pan/zoom, clay/normals/wireframe shading, PNG capture, and timeline scrubbing:
```bash
python3 scripts/aether3d_build.py view model.glb --out viewer.html
python3 scripts/aether3d_build.py view sim.blendit.py --frames 36 --duration 6.0 --out sim_viewer.html --serve
```
