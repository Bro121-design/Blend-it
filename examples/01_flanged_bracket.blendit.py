"""Canonical Example 01: Parametric CNC Mounting Bracket with Counterbored Bolt Circle.

Units: millimeters (mm), Z-up.
"""

import math


def _bolt_ring(n: int, r: float, z: float = 0.0):
    return [(r * math.cos(2.0 * math.pi * i / n), r * math.sin(2.0 * math.pi * i / n), z) for i in range(n)]


def build(cad):
    W = 90.0
    D = 60.0
    H = 10.0
    boss_r = 22.0
    boss_h = 18.0
    bore_r = 12.0

    base = cad.bevel_box(W, D, H, r=6.0, segs=4, chamfer=0.6, z0=0.0)
    boss = cad.cyl(boss_r, boss_h + 2.0, segs=48, z0=H - 2.0)

    center_bore = cad.cyl(bore_r, H + boss_h + 20.0, segs=48, z0=-10.0)
    corner_hole = cad.cyl(3.4, H + 20.0, segs=32, z0=-10.0)
    counterbore = cad.cyl(6.2, 5.0, segs=32, z0=H - 3.5)
    ring_hole = cad.cyl(2.2, H + boss_h + 20.0, segs=24, z0=-10.0)

    corner_pts = [
        (-W / 2 + 12, -D / 2 + 12, 0.0),
        (W / 2 - 12, -D / 2 + 12, 0.0),
        (-W / 2 + 12, D / 2 - 12, 0.0),
        (W / 2 - 12, D / 2 - 12, 0.0),
    ]

    bracket = (
        (base + boss)
        .cut(center_bore)
        .cut(corner_hole, at=corner_pts)
        .cut(counterbore, at=corner_pts)
        .cut(ring_hole, at=_bolt_ring(6, 17.0, 0.0))
    )

    cad.add_part(
        "bracket",
        bracket,
        color=(0.76, 0.78, 0.81),
        metallic=0.95,
        roughness=0.24,
    )
    cad.section("bracket", H / 2.0)
