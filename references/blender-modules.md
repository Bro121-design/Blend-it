# Tier 2 Modular Headless Blender Suite (`scripts/blender_modules/`)

Orchestrated by `scripts/blender_bridge.py` (`--backend blender`, `model-blender`, or `exec-bpy`). Recipe validation runs **offline without Blender**.

## 7 Modular Plugins

| Module | Responsibility |
| :--- | :--- |
| `shader_graph.py` | Procedural Principled BSDF materials, 16 calibrated presets, automatic hard-surface Bevel shader injection on imported `.glb` meshes |
| `render_and_comp.py` | Cycles CPU (+ OpenImageDenoise), EEVEE, Workbench, AgX / color management, studio cyclorama lighting, compositor post-FX (`bloom`, `vignette`, etc.) |
| `modeling_and_uv.py` | Primitives, BMesh edit ops, 54 Blender modifiers (`subsurf`, `bevel`, `solidify`, `array`, `mirror`, `boolean`, etc.), Smart UV Project |
| `geo_nodes.py` | Procedural Geometry Nodes presets |
| `physics_sim.py` | Cloth, Collision, Rigid Body, Soft Body, Fluid, Ocean, and 13 Force Fields |
| `anim_gp_vse.py` | Grease Pencil Line Art & turntable/keyframe MP4 animation (`--out-video`) |
| `io_pipeline.py` | Universal import/export (`.glb`/`.gltf`/`.usd`/`.usdz`/`.abc`/`.fbx`/`.obj`/`.stl`/`.ply`/`.blend`) & managed `exec-bpy` script runner |

## CLI Commands

```bash
# Offline recipe validation (no Blender required)
python3 scripts/blender_bridge.py validate examples/09_cycles_compositor_geodesign.blender.json

# Build declarative recipe -> .glb + Cycles/EEVEE/Workbench render + Tier 1 Spatial Truth QA
python3 scripts/aether3d_build.py model-blender examples/09_cycles_compositor_geodesign.blender.json \
  --out-dir ./out --stem geo_design --engine cycles --preset studio --fail-on-qa

# Managed bpy escape hatch
python3 scripts/aether3d_build.py exec-bpy custom_script.py --out-dir ./out --stem custom
```
