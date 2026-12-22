# Calibrated PBR Materials & Manufacturing Realism Guide

AI-generated 3D models look fake for two reasons: **impossible CG geometry** (razor-sharp 90° edges, zero seam gaps, paper-thin walls) and **uncalibrated materials** (albedo `(1,1,1)` pure white or `roughness = 0.0` mirrors).

## 1. Physically Calibrated PBR Table

Values below are display sRGB `(r, g, b)` suitable for `cad.add_part(...)` in `.blendit.py` (auto-linearized in `.glb`). Keep dielectric channels inside `0.04–0.85` to avoid `E_SPECULAR_CLIP`.

| Material | `color` (sRGB) | `metallic` | `roughness` | Extra (`transmission` / `ior` / `emissive`) |
| :--- | :--- | ---: | ---: | :--- |
| **Brushed Aluminum** | `(0.76, 0.78, 0.81)` | `0.95` | `0.24` | — |
| **Anodized Black Aluminum** | `(0.14, 0.15, 0.17)` | `0.88` | `0.30` | — |
| **Bead-Blasted Stainless Steel** | `(0.62, 0.65, 0.69)` | `0.92` | `0.36` | — |
| **Raw Machined Brass** | `(0.84, 0.67, 0.32)` | `0.94` | `0.24` | — |
| **Cast Iron / Dark Steel** | `(0.26, 0.28, 0.31)` | `0.85` | `0.48` | — |
| **Matte ABS / Injection Plastic** | `(0.20, 0.21, 0.24)` | `0.00` | `0.52` | — |
| **Off-White Enclosure Polymer** | `(0.82, 0.81, 0.78)` | `0.00` | `0.44` | — |
| **Satin Terracotta Ceramic** | `(0.72, 0.38, 0.25)` | `0.00` | `0.62` | — |
| **Glazed Porcelain** | `(0.84, 0.83, 0.80)` | `0.00` | `0.18` | `clearcoat=0.6` |
| **Walnut Hardwood** | `(0.34, 0.21, 0.13)` | `0.00` | `0.46` | — |
| **Clear Acrylic / Glass Window** | `(0.95, 0.98, 0.99)` | `0.00` | `0.05` | `transmission=0.92, ior=1.50` |
| **Amber Glass** | `(0.78, 0.42, 0.12)` | `0.00` | `0.06` | `transmission=0.90, ior=1.52` |
| **Frosted Polycarbonate** | `(0.90, 0.92, 0.94)` | `0.00` | `0.28` | `transmission=0.65, ior=1.58` |
| **Status LED (Emerald)** | `(0.12, 0.88, 0.48)` | `0.00` | `0.20` | `emissive=(0.15, 1.0, 0.52), emissive_strength=5.0` |
| **Studio Clay (Neutral)** | `(0.74, 0.76, 0.79)` | `0.00` | `0.64` | — |

## 2. Mandatory Hard-Surface Realism Checklist

1. **No razor-sharp 90° edges:** Every external machined or molded edge must have at least a `0.5–2.0 mm` chamfer/bevel (`cad.bevel_box(..., r=..., chamfer=...)` or `bevel` modifier). Real edges catch specular highlights; mathematical 90° edges disappear.
2. **Real panel seam gaps (`0.25–0.50 mm`):** Separate lids, bezels, and mating housings with a physical reveal/clearance rather than letting boxes interpenetrate (`E_INTERPENETRATION`).
3. **Functional wall thickness:** Hollow enclosures must use realistic walls (`2.0–4.0 mm` for molded plastic, `1.5–3.0 mm` for machined aluminum) — verify with `--clip-plane x=mid`.
4. **Fasteners, bosses & recesses:** Add counterbores, screw standoffs, recessed ports, or rubber feet (`1–2 mm` lift with grounded pads) so silhouettes read as engineered products, not primitive blocks.
5. **Material contrast:** Pair at least two contrasting roughness tiers on assemblies (e.g., `0.24` brushed metal against `0.52` matte ABS or `0.05` clear window).
