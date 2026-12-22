"""Canonical Example 04: Smooth Curved Terracotta Ceramic Vessel with Brass Rim Collar.

Units: millimeters (mm), Z-up.
"""


def build(cad):
    vessel = cad.revolve(
        [
            (0.0, 0.0),
            (30.0, 0.0),
            (32.0, 4.0),
            (44.0, 28.0),
            (46.0, 56.0),
            (36.0, 88.0),
            (26.0, 108.0),
            (29.0, 118.0),
            (25.0, 118.0),
            (22.0, 106.0),
            (38.0, 56.0),
            (26.0, 6.0),
            (0.0, 6.0),
        ],
        segs=64,
        smooth=True,
        z0=0.0,
    )
    cad.add_part(
        "terracotta_vessel",
        vessel,
        color=(0.72, 0.38, 0.25),
        metallic=0.0,
        roughness=0.62,
    )

    rim_ring = cad.torus(27.0, 1.8, segs=64, rings=20).on(vessel, gap=0.05)
    cad.add_part(
        "brass_collar",
        rim_ring,
        color=(0.84, 0.67, 0.32),
        metallic=0.94,
        roughness=0.24,
    )

    cad.section("terracotta_vessel", 56.0)
    cad.clearance("terracotta_vessel", "brass_collar")
