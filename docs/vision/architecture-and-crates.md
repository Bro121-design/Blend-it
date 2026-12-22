# [NON-LIVE ROADMAP] Pure-Rust Workspace & MCP Vision

> **Status:** Aspirational future design. Live v3.0 uses `sculta-3d` + `scripts/aether3d_rt.cpp` + optional `scripts/blender_bridge.py`.

## Proposed Long-Term Dual-Tier Pure-Rust Design
- Incremental DAG memoization via `salsa` + `thunderdome` + `petgraph`.
- Hybrid CSG (`manifold-rust`), SDF (`isomesh`), 2D/3D constraint solver (`ezpz`), opt-in B-rep (`solidcore`).
- Physics-settled scene graph (`rapier3d` + `parry3d`) and pure-Rust USDZ (`openusd`).
- 4-tool MCP interface (`eval`, `patch`, `inspect`, `export`) targeting ~8–16 MB native binary footprint under MIT/Apache-2.0 licenses.
