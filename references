# Aether3D Architecture & Verified Rust Crate Stack

## 1. Dual-Tier System Design

Keep the core engine strictly headless (CLI + 4-tool MCP + WASM), pure Rust, zero-GPU by default, and **100% MIT / Apache-2.0**:

- **Zero-GPU Rust Fast Path (0 GB VRAM):** Handles hard-surface CSG, SDF organic blends, `ezpz` 2D/3D constrained sketches, parametric humanoids (`MHR`/`MPFB2`), cage wrapping, CPU BVH baking, smart-material PBR layering, DQS/DDM skinning, ARKit 52 transfer, XPBD cloth draping, 5-panel diagnostic rendering, and `.glb`/`.usdz`/`.step` export.
- **Optional GPU Neural Sidecar (isolated Python/CUDA worker or serverless per-second API):** Invoked only for bespoke monsters, stylized concept silhouettes, or novel arbitrary-topology auto-rigging.

## 2. Verified `Cargo.toml` Dependencies (Dec 2026)

Enforce license hygiene in CI with `cargo-deny` allowing only `MIT`, `Apache-2.0`, and `Apache-2.0 WITH LLVM-exception`.

```toml
[workspace.dependencies]
# Core IR & Incremental DAG (MSRV 1.95 via salsa)
salsa         = "0.29.0"    # Apache-2.0 OR MIT | demand-driven memoization + early cutoff
thunderdome   = "0.6.1"     # MIT OR Apache-2.0 | arena IDs (replaces Zlib-licensed slotmap)
petgraph      = "0.8.3"     # MIT OR Apache-2.0 | dependency & contact graphs
glam          = "0.34.4"    # MIT OR Apache-2.0 | SIMD math
nalgebra      = "0.35.0"    # Apache-2.0        | matched to rapier3d
rayon         = "1.12.0"    # MIT OR Apache-2.0 | parallel dirty-part rebuilds (native)

# Hybrid Geometry Kernel
manifold-rust = { version = "0.19.10", default-features = false } # Apache-2.0 | pure-Rust CSG + WASM
isomesh       = "0.0.15"    # MIT OR Apache-2.0 | no_std Dual Contouring for SDF bytecode tape
ezpz          = "0.2.29"    # MIT               | 2D/3D geometric constraint solver (WASM-ready)
solidcore     = "1.0.1"     # Apache-2.0        | opt-in feature `brep`: pure-Rust SMLib B-rep/STEP

# Physics-Settled Scene Graph & Collision
rapier3d      = { version = "0.36.1", default-features = false, features = ["dim3", "f32", "enhanced-determinism", "serde-serialize"] }
parry3d       = "0.31.1"    # Apache-2.0        | BVH queries + VHACD concave decomposition

# Headless Rendering, PBR & I/O
bvh           = "0.13.0"    # MIT               | Tier 0 zero-GPU CPU/BVH AOV renderer
textura       = { version = "1.1.0", default-features = false } # MIT OR Apache-2.0 | strips tokio/rmcp
image         = { version = "0.25.10", default-features = false, features = ["png"] }
gltf          = "1.4.1"     # MIT OR Apache-2.0 | glTF 2.0 I/O
openusd       = "0.9.0"     # MIT               | pure-Rust USD/USDZ with UsdSkel (MSRV 1.96)

# Opt-In GPU Lookdev (feature `gpu-render`)
wgpu          = "31.0.1"    # MIT OR Apache-2.0
threers       = { version = "0.1.2", default-features = false, features = ["render", "raytrace", "mesh-bvh"] } # MIT (MSRV 1.99)
```

### Excluded from Default Builds (License or Toolchain Guards)

- `fidget` (v0.6.0): **MPL-2.0** (weak copyleft). Use a compact pure-Rust SDF bytecode tape + `isomesh` by default.
- `opencascade` / `occt-wasm`: **LGPL-2.1**. Keep strictly out-of-process if ever needed.
- `alice-physics`: **AGPL-3.0**. Never link into core.
- `fbxcel` (v0.9.0): unmaintained low-level writer with no skeleton/morph support. Route legacy `.fbx` export via an isolated out-of-process headless Blender CLI or Autodesk FBX SDK shim.

## 3. Persistent Topological Naming & Per-Part Validation

Store an authoritative `GeoRepr` (`Sketch`, `Manifold`, `Sdf`, `BRep`, `Mesh`) per DAG node inside `salsa`. Track every triangle back to a hashed `FaceKey` built from `FaceOrigin`:

- `Primitive { op, role }` (e.g., `top`, `bottom`, `side:0`)
- `SweepWall { op, sketch_entity }`
- `SweepCap { op, loop_id, end }`
- `BoolSplit { op, parent, cutter, frag_idx }`
- `Blend { op, face_a, face_b }`

**Per-part strict validation:** Every op validates watertightness, outward winding, finite coords, and non-zero signed volume *per part*. A failure preserves that part's `last_good` mesh (flagged red in Panel 3 Part-ID) without tainting unrelated parts.

## 4. 4-Tool MCP Interface (<= 1,000 Schema Tokens)

1. `eval(code, strict=true, settle=true)`: Executes transactional DAG + SDF remesh + `rapier3d` settle + assertions; returns spatial digest and `rustc`-style JSON diagnostics.
2. `patch(edits[])`: Applies surgical line-range fixes from `suggestions[].patch` without re-emitting the entire script.
3. `inspect(target?, mode="metrics"|"strip"|"section"|"topic")`: Returns CAD/CoM/pose metrics, the 5-panel diagnostic strip PNG, cross-sections, or lazy-loaded reference specs.
4. `export(path, format, profile?)`: Writes `.glb`, `.usdz`, `.step`, `.3mf`, `.stl`, or `.fbx` (via optional isolated shim) and blocks export on unresolved `E*` errors.

## 5. Realistic Footprint Targets

- **Minimal Zero-GPU Core:** ~8-16 MB native binary, ~2.5-6 MB uncompressed WASM (~1-2 MB gzip), ~40-150 MB peak RSS on 50-part scenes.
- **With `brep` (`solidcore`) + `gpu-render` (`wgpu`):** ~22-45 MB native binary, ~200-600 MB peak RSS during multi-AOV GPU bakes.
