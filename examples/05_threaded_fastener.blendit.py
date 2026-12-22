"""Canonical Example 05: M12 Titanium Hex Socket Bolt with Dark Steel Washer.

Units: millimeters (mm), Z-up.
"""


def build(cad):
    head = cad.cyl(9.5, 7.5, segs=6, z0=0.0)
    socket = cad.cyl(5.0, 5.0, segs=6, z0=-0.5)
    shank = cad.cyl(5.9, 14.0, segs=48, z0=7.0)
    threads = cad.thread(minor_r=5.2, major_r=6.0, pitch=1.75, turns=12, segs_per_turn=32, z0=20.5)

    bolt = (head + shank + threads).cut(socket)
    cad.add_part(
        "titanium_bolt",
        bolt,
        color=(0.72, 0.75, 0.80),
        metallic=0.94,
        roughness=0.22,
    )

    washer = cad.pipe(11.5, 6.3, 2.2, segs=48, z0=7.8)
    cad.add_part(
        "dark_steel_washer",
        washer,
        color=(0.24, 0.26, 0.29),
        metallic=0.88,
        roughness=0.40,
    )

    cad.clearance("titanium_bolt", "dark_steel_washer")
