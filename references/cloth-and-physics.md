# Dual-Tier Cloth & Physics Reference

Blend It v4.0 supports cloth simulation both **offline without Blender** (Tier 1 C++17 XPBD) and via **full Blender physics** (Tier 2).

## Tier 1 — Zero-GPU C++17 XPBD Cloth (`scripts/cloth_sim.cpp`)

Auto-compiled to `~/.aether3d-runtime/cloth_sim` with deterministic IEEE-safe flags (`-O3 -fno-math-errno -fno-trapping-math -std=c++17 -pthread`).

- **5 Fabric Presets:** `cotton`, `silk`, `denim`, `leather`, `velvet`
- **Features:** BVH mesh collision against any collider `.glb`, multi-point rim clearance, spatial-hash self-collision, wind force vector `[x, y, z]`, `plane` (`xz`/`xy`), and 5 pin modes (`none`, `left_edge`, etc.)
- **Spatial Truth compatibility:** Open cloth sheets are recognized by `_is_closed_mesh()` in `scripts/aether3d_build.py` so only true edge-piercing collisions (not closed-volume parity) flag `E_INTERPENETRATION`.

```bash
python3 scripts/aether3d_build.py cloth examples/08_cloth_drape_table.cloth.json \
  --out-dir ./out --stem silk_drape --backend cpp --preset studio --fail-on-qa
```

### `.cloth.json` Keys
- `name`, `preset` (`cotton`|`silk`|`denim`|`leather`|`velvet`), `collider_glb` (optional)
- `width_m`, `depth_m`, `nx`, `ny`, `plane`, `pin`, `height_m`, `center_x`, `center_z`
- `steps`, `substeps`, `thickness_m`, `self_collision`, `wind: [x, y, z]`, `material: {...}`

## Tier 2 — Full Blender Physics (`--backend blender`)

When Blender is installed (`doctor` reports `tier2_blender_ready: true`), `scripts/blender_modules/physics_sim.py` unlocks Blender Cloth, Collision, Rigid Body, Soft Body, Fluid, Ocean, and 13 Force Fields.
