# Spatial Truth JSON v3.0 & Visual Inspection Contract

Every `build` and `render --json-out` call emits a machine-readable **Spatial Truth JSON** alongside the 4-tile **AI Multi-Angle Inspection Sheet**. Always read the JSON **before** editing geometry so fixes use exact millimeter math instead of visual guesswork.

## 1. 4-Tile AI Inspection Sheet (`--mode sheet`)

1. **Tile 1 — Front-Right 3/4 Beauty (Path Traced + AgX + Denoised):** Verify hero silhouette, lighting contrast, surface roughness separation, and grounded floor contact shadow.
2. **Tile 2 — Rear-Left 3/4 Beauty (Back-Side Check):** Verify back ports, cutouts, symmetry, and zero missing back faces.
3. **Tile 3 — Top-Down 3/4 Alignment (or Live Cutaway via `--clip-plane`):** Verify concentricity, bolt circles, alignment, and (with `--clip-plane x=mid`) internal wall thickness & standoffs.
4. **Tile 4 — Diagnostics (Part-ID + Uniform 1px Screen-Space Wireframe + Magenta Back-faces):**
   - Every distinct sub-part has a unique deterministic hue (catches accidental merges or missing `--scene`).
   - Uniform 1px anti-aliased wireframe reveals mesh density and bevel quality.
   - Bright **magenta hatching** marks inverted/inside-out winding immediately.

## 2. Spatial Truth JSON v3.0 Schema

```json
{
  "schema_version": "3.0",
  "pass": true,
  "errors": [],
  "warnings": [],
  "scene": {
    "units_note": "m (glTF standard -> reported in mm)",
    "part_count": 2,
    "triangle_count": 4820,
    "material_count": 3,
    "texture_count": 0,
    "bbox_min_mm": [-40.0, 0.0, -30.0],
    "bbox_max_mm": [40.0, 28.0, 30.0],
    "size_mm": [80.0, 28.0, 60.0],
    "floor_y_mm": 0.0
  },
  "parts": [
    {
      "part_id": 0,
      "name": "housing",
      "triangle_count": 3100,
      "bbox_min_mm": [-40.0, 0.0, -30.0],
      "bbox_max_mm": [40.0, 22.0, 30.0],
      "centroid_mm": [0.0, 11.0, 0.0],
      "size_mm": [80.0, 22.0, 60.0],
      "distance_to_floor_mm": 0.0
    }
  ],
  "pairwise_contacts": [
    {
      "part_a": "housing",
      "part_b": "lid",
      "aabb_gap_mm": 0.25,
      "interpenetrating": false
    }
  ],
  "overlapping_pairs": [],
  "render_metrics": {
    "frame_coverage_pct": 42.8,
    "backface_pixel_pct": 0.0,
    "specular_clip_pct": 0.12,
    "mean_luminance": 0.31,
    "render_ms": 1420.5
  }
}
```

## 3. Actionable Error Codes (`--fail-on-qa`)

| Error Code | Trigger Condition | Deterministic Fix |
| :--- | :--- | :--- |
| `E_EMPTY_SCENE` | `triangle_count == 0` | Ensure script registers at least one non-empty solid via `cad.add_part(...)`. |
| `E_BACKFACE` | `backface_pixel_pct > 0.25%` on single-sided solids | Fix inverted winding, negative-scale transforms, or verify watertightness via `cad.validate_all()`. |
| `E_INTERPENETRATION` | Actual 3D triangle penetration between two named parts | Read `bbox_min_mm`/`bbox_max_mm` of both parts and offset by exact overlap + `0.25 mm` clearance, or boolean-cut a mating pocket. |
| `E_FLOATING_PART` | Part is `> 2.0 mm` above floor AND `> 2.0 mm` away from all other parts | Seat part with `solid.on(base)`, `solid.align_z0(0.0)`, or `"snap_to_floor": true` in `.scene.json`. |
| `E_OUT_OF_FRAME` | `bbox_span_pct < 25%` or `> 97%` or `frame_coverage_pct < 3%` | Remove stray distant geometry (check per-part `centroid_mm`) or adjust `--focal` / `--camera`. |
| `E_SPECULAR_CLIP` | `specular_clip_pct > 2.5%` | Reduce dielectric baseColor below `0.85` or switch to `--lighting studio_soft`. |
