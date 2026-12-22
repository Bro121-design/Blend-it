# Game-Ready Character Pipeline Reference

Use this reference when creating humanoids, stylized heroes, creatures, armor, hair, cloth, or facial rigs.

## 1. Zero-GPU Fast Path First (Covers ~85-90% of Character Work)

Avoid burning 12-24 GB VRAM on neural models when deterministic CPU pipelines produce cleaner topology and sharper 4K delit textures:

- **Humanoid Base Mesh:**
  - **Meta MHR (Momentum Human Rig, Apache-2.0):** 45 identity params, 204 pose params, 72 sparse FACS expressions, twist joints, multi-LODs.
  - **MakeHuman / MPFB2 raw CC0 1.0 assets:** 13,380-vert pre-looped quad body plus explicit eyes, teeth, and tongue helpers. Load raw CC0 asset files directly; never link GPLv3 Python code.
  - **Excluded:** SMPL-X (non-commercial research license).
- **Detail Micro-Sculpting:** Apply procedural or library-backed vector displacement / alpha stamps (pores, wrinkles, fabric seams, armor engravings, scars) before baking.
- **Smart-Material Delit PBR:** Drive a layered CPU/GPU `textura` stack directly from baked AO, Curvature, Cavity, and World-Normal maps (skin melanin/undertone + pore normal + edge-wear metal + cavity grime). Stage at 512px-1K during AI critique loops, 4K only on final export.

## 2. Optional GPU Neural Sidecar (Bespoke Monsters & Silhouettes)

Keep the Rust core CPU-only; route bespoke silhouettes to a local CUDA worker or serverless per-second GPU endpoint:

- **3D Sculpt Generation:** `TRELLIS.2-4B` (MIT, >= 24 GB VRAM for full `1024^3-1536^3`, ~3s at `512^3` on H100) or `Step1X-3D` (Apache-2.0, 20-24 GB VRAM). Avoid `Hunyuan3D 2.1` for global SaaS (EU/UK/KR license exclusion).
- **Low-VRAM Strategy:** Generate a coarse `512^3` macro silhouette only, unload weights between stages, and run retopo, 4K smart-material texturing, and rigging in the Zero-GPU Rust core.
- **Permissive Multi-View PBR Chain:** `MV-Adapter` (Apache-2.0, >12 GB VRAM) -> `Marigold-IID-Lighting v1.1` (linear-light luminance transfer prevents chroma drift) + `Marigold-IID-Appearance v1.1` (roughness/metallic) + `MaterialAnything` (MIT, mesh-space refiner). Verify Marigold Hugging Face weight license cards before commercial bundling.
- **Arbitrary-Topology Auto-Rigging:** `MagicArticulate` (Apache-2.0, 4.6 GB VRAM, 1-2s/mesh), `UniRig` (MIT, >= 8 GB VRAM), or `SkinTokens` (MIT, >= 14 GB VRAM, GRPO-refined). Avoid `Make-It-Animatable` for commercial shipping (Mixamo data terms risk).

## 3. Deformation-Ready Quad Retopology

- **Hero Humanoids (`wrap_cage`):** Never regenerate humanoid topology from scratch. Rigid-align via pure-Rust `modern-icp` (MIT), project landmarks, and run stiffness-annealed Non-Rigid ICP (nICP) + bounded normal-ray shrinkwrap onto the pre-looped `MHR`/`MPFB2` quad cage. Guarantees concentric eye, mouth, shoulder, elbow, and knee loops (`quad_ratio = 1.00`).
- **Armor, Props & Non-Humanoids (`retopo_quad`):** Use `QuadriFlow` (MIT with `-DBUILD_FREE_LICENSE=ON`) or isolated out-of-process `QuadWild Bi-MDF` (GPL-3.0 subprocess) guided by `.sharp` feature lines.

## 4. High-to-Low Cage Baking & Shader Contracts

- Lock tangent frames with `mikktspace-rs` before baking; pack charts with `xatlas-rs` (MIT) plus a world-to-UV texel-density normalization pass (`2x` face, `1x` torso, `0.5x` soles; `>= 8 px` padding at 2K, `16 px` at 4K).
- Bake **Tangent Normal, AO, Bent Normal, Curvature, and inward-ray Thickness (SSS)** with jump-flood dilation.
- **glTF 2.0:** `baseColorTexture` (delit sRGB), `metallicRoughnessTexture` (G=rough, B=metal), `normalTexture` (+Y OpenGL), `KHR_materials_volume` (thickness), `KHR_materials_transmission` + `clearcoat` for cornea.
- **Unreal Engine 5:** `Subsurface Profile` (Burley SSS, `Opacity` = SSS mask, -Y DirectX normal) + `Eye` shading model.
- **Unity HDRP:** `Subsurface Scattering` with registered `Diffusion Profile` + `HDRP > Eye`.

## 5. Rigging, ARKit 52 Blendshapes, Hair & Cloth

- **Smooth Skinning:** Normalize to A/T-pose first. Map humanoids to UE5 Mannequin or Unity Humanoid with 2-bone twist chains. Enforce max 4 bone influences per vertex (`sum = 1.0`), run **Dual-Quaternion Skinning (DQS)** + **Direct Delta Mush (DDM)**, and bake **Pose-Space Deformation (PSD)** morph targets for extreme bends.
- **ARKit 52 Transfer:** Register facial landmarks -> RBF thin-plate spline warp from ARKit-52 template -> barycentric tangent-frame delta transfer + localized Delta Mush smoothing (pin eye sockets/teeth/scalp) -> export with **glTF sparse accessors**.
- **Hair Cards:** Sweep parallel-transport tapered ribbon strips (`segments = 6..16`) along scalp-masked guide curves with root-to-tip flow UVs and a procedural strand atlas (Alpha, Depth, Flow, ID). Optionally write Unreal Groom `.abc` (`groom_width`, `groom_root_uv`, `groom_id`).
- **XPBD Cloth Draping:** Run compliance-scaled XPBD (`rapier-cloth` MIT, `8-16` substeps, spatial-hash self-collision) against a `128^3-256^3` posed-body SDF inflated by 2-4 mm garment thickness. Export weights for **Unreal Chaos Cloth** (`MaxDistance`), **Unity Cloth**, and **`VRMC_springBone` 1.0**.
