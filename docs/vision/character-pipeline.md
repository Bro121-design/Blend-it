# [NON-LIVE ROADMAP] Game-Ready Character Pipeline Vision

> **Status:** Reference architecture for future character tooling (not bundled in Blend It v3.0).

- Zero-GPU base meshes: Meta MHR (Apache-2.0) or MakeHuman/MPFB2 raw CC0 assets.
- Non-rigid ICP cage wrapping (`wrap_cage`) onto pre-looped quad cages for deformation-ready topology.
- Optional GPU sidecar (`TRELLIS.2-4B` / `Step1X-3D` / `UniRig`) isolated from the zero-GPU core.
- High-to-low baking (`mikktspace-rs`, `xatlas-rs`), DQS + DDM skinning, ARKit 52 blendshape transfer, hair cards, and XPBD cloth draping.
