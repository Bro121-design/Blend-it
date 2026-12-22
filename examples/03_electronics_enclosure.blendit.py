"""Canonical Example 03: Shelled Electronics Enclosure with Standoffs, USB-C Port, Clear Window & LED.

Units: millimeters (mm), Z-up.
"""


def build(cad):
    W = 100.0
    D = 68.0
    H = 26.0
    wall = 3.0

    usb_cut = cad.box(14.0, 12.0, 8.0, center=True, z0=None, at=(0.0, -D / 2.0, 10.0))
    standoff = cad.pipe(4.0, 1.6, 8.0, segs=24, z0=wall - 0.5)
    so_pts = [(-38.0, -22.0, 0.0), (38.0, -22.0, 0.0), (-38.0, 22.0, 0.0), (38.0, 22.0, 0.0)]

    outer = cad.bevel_box(W, D, H, r=6.0, segs=4, z0=0.0)
    housing = cad.shell(outer, wall=wall, open_top=True).add(standoff, at=so_pts).cut(usb_cut)
    cad.add_part(
        "housing",
        housing,
        color=(0.18, 0.19, 0.22),
        metallic=0.0,
        roughness=0.50,
    )

    lid_z0 = H + 0.35
    lid_h = 3.2
    win_cut = cad.box(48.0, 26.0, 12.0, center=True, z0=None, at=(-8.0, 0.0, lid_z0 + lid_h * 0.5))
    led_cut = cad.cyl(2.6, 12.0, segs=24, center=True, z0=None, at=(32.0, 0.0, lid_z0 + lid_h * 0.5))

    lid = (
        cad.bevel_box(W, D, lid_h, r=6.0, segs=4, chamfer=0.4, z0=lid_z0)
        .cut(win_cut)
        .cut(led_cut)
    )
    cad.add_part(
        "lid",
        lid,
        color=(0.74, 0.76, 0.79),
        metallic=0.92,
        roughness=0.26,
    )

    window = cad.box(47.4, 25.4, 2.0, z0=lid_z0 + 0.6, at=(-8.0, 0.0, 0.0))
    cad.add_part(
        "acrylic_window",
        window,
        color=(0.94, 0.98, 1.0),
        metallic=0.0,
        roughness=0.05,
        transmission=0.92,
        ior=1.50,
    )

    status_led = cad.cyl(2.3, 2.4, segs=24, z0=lid_z0 + 0.6, at=(32.0, 0.0, 0.0))
    cad.add_part(
        "emerald_led",
        status_led,
        color=(0.12, 0.90, 0.48),
        metallic=0.0,
        roughness=0.20,
        emissive=(0.15, 1.0, 0.52),
        emissive_strength=5.0,
    )

    cad.clearance("housing", "lid")
