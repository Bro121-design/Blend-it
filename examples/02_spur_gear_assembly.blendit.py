"""Canonical Example 02: Meshing Involute Spur Gear Assembly (Multi-Part).

Units: millimeters (mm), Z-up.
Center distance cd = m * (z1 + z2) / 2 = 36.0 mm.
Bores in the base plate and gears keep real mechanical clearances (zero interpenetration).
"""

import math


def _ring(n: int, r: float, z: float = 0.0):
    return [(r * math.cos(2.0 * math.pi * i / n), r * math.sin(2.0 * math.pi * i / n), z) for i in range(n)]


def build(cad):
    m = 2.0
    z1 = 12
    z2 = 24
    h = 10.0
    cd = m * (z1 + z2) / 2.0
    base_h = 6.0

    shaft_p_r = 2.9
    shaft_w_r = 3.9

    base_plate = (
        cad.bevel_box(cd + 68.0, 62.0, base_h, r=5.0, segs=3, chamfer=0.5, z0=0.0, at=(cd / 2.0, 0.0, 0.0))
        .cut(cad.cyl(shaft_p_r + 0.15, base_h + 10.0, segs=32, z0=-5.0))
        .cut(cad.cyl(shaft_w_r + 0.15, base_h + 10.0, segs=32, z0=-5.0, at=(cd, 0.0, 0.0)))
    )
    cad.add_part(
        "base_plate",
        base_plate,
        color=(0.14, 0.15, 0.17),
        metallic=0.88,
        roughness=0.30,
    )

    shaft_pinion = cad.cyl(shaft_p_r, base_h + h + 4.0, segs=32, z0=0.0)
    cad.add_part(
        "steel_shaft_a",
        shaft_pinion,
        color=(0.62, 0.65, 0.69),
        metallic=0.92,
        roughness=0.32,
    )

    shaft_wheel = cad.cyl(shaft_w_r, base_h + h + 4.0, segs=32, z0=0.0, at=(cd, 0.0, 0.0))
    cad.add_part(
        "steel_shaft_b",
        shaft_wheel,
        color=(0.62, 0.65, 0.69),
        metallic=0.92,
        roughness=0.32,
    )

    pinion = cad.gear(z1, module=m, h=h, bore=shaft_p_r + 0.15, backlash=0.08, z0=base_h + 0.5)
    cad.add_part(
        "pinion_gear",
        pinion,
        color=(0.68, 0.72, 0.78),
        metallic=0.92,
        roughness=0.26,
    )

    lightening = cad.cyl(3.2, h + 10.0, segs=24, z0=base_h - 4.0)
    wheel = (
        cad.gear(z2, module=m, h=h, bore=shaft_w_r + 0.15, backlash=0.08, z0=base_h + 0.5)
        .cut(lightening, at=_ring(6, 14.0, 0.0))
        .rot(rz=180.0 / z2)
        .move(cd, 0.0, 0.0)
    )
    cad.add_part(
        "wheel_gear",
        wheel,
        color=(0.84, 0.67, 0.32),
        metallic=0.94,
        roughness=0.24,
    )

    cad.clearance("pinion_gear", "wheel_gear")
