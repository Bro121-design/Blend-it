# 5-Panel Diagnostic Strip & Automated QA Rubric

Always inspect the single horizontal 5-panel diagnostic strip (`Beauty PBR | World Normals | Part-ID | Contact Heatmap | Dimensioned Ortho Quads`) before approving any export.

## Panel-by-Panel Binary Checks

1. **Panel 1 - Beauty PBR (Smart Mat):**
   - Form and silhouette match the brief from the hero angle.
   - Materials show clear roughness separation (metallic highlights vs. matte skin/fabric).
   - Edge wear lands cleanly on convex ridges and grime sits in concave cavities with no blown-out specular clips (`L_alb > 0.92` linear on dielectrics).

2. **Panel 2 - World Normals:**
   - Smooth, continuous RGB color gradients across curved surfaces.
   - No dark/inverted patches indicating flipped triangle winding or inside-out shells.
   - Sharp normal breaks only on intentional bevels/creases.

3. **Panel 3 - Part-ID Map:**
   - Every named sub-assembly is distinct and readable.
   - Zero objects vanish or merge accidentally due to missing `--scene` flags or boolean mistakes.
   - Zero red-hatched `last_good` error overlays remain.

4. **Panel 4 - Contact Heatmap (Critical Grounding & Clearance Gate):**
   - **Green** (`0..10 mm` near/flush): expected mating contacts (bust-on-plinth, feet-on-floor, pauldron clearance).
   - **Blue** (`> 10 mm` free): non-contacting open space.
   - **Red** (`< 0 mm` clip): zero tolerance on rigid parts, armor, or draped cloth. Fix every red zone via `patch` or `settle()` before exporting.

5. **Panel 5 - Dimensioned Ortho Quads:**
   - Verify absolute `W` and `H` tick labels match the requested `mm` or `m` spec (catches silent 1000x unit drift).
   - Verify clean quad edge flow around joints, head, and armor seams.

## Automated Numeric Pass/Fail Thresholds

| Gate | Pass Threshold | Recovery Action on Fail |
| :--- | :--- | :--- |
| **Manifoldness** | `non_manifold_edges == 0` | Auto-rollback op; inspect cutter/boolean overlap |
| **Quad Ratio (Hero Character)** | `>= 0.97` (`1.00` for `wrap_cage`) | Retry `QuadWild Bi-MDF` at +15% budget or wrap template cage |
| **Pole Ratio & N-gons** | `pole_ratio <= 0.10`, `ngon_count == 0` | Avoid `valence >= 6` poles in face/joint loops |
| **Loop Closure & Coverage** | Closed eye/mouth/joint rings; `coverage >= 0.97` | Add landmark constraints, lower nICP stiffness `alpha` |
| **Pose-Stress (`E401-E404`)** | `0` unweighted verts, `L_posed/L_rest >= 0.25`, volume drop `<= 40%`, `0` clips | Run DDM smoothing, add twist bones, rigid-bind armor, bake PSD |
| **ARKit 52 (`E405`)** | `0` eyelid-eyeball penetrations, sealed blink, clean lip parting | Offset eyelid along normal, clamp lip delta mask |
| **Texel Density** | `CV <= 0.15` per importance band, `0` UV overlaps, miss rays `<= 0.5%` | Re-normalize chart scale before `PackCharts` |
| **Albedo Delighting** | `|corr(L_alb, AO)| <= 0.35`, `|corr(L_alb, N.L)| <= 0.25` | Re-run linear-light luminance transfer delighting |
| **Cloth Clip** | `min(sdf_body(v)) >= 0.0 mm` across all stress poses | Increase SDF inflation margin and XPBD substep count |
