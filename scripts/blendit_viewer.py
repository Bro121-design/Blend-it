#!/usr/bin/env python3
"""Blend It v6.1 Interactive Browser Studio generator and optional local server.

Converts any .glb asset or .blendit.py CAD/simulation script into a self-contained
interactive HTML viewer with real-time PBR lighting controls, camera presets,
zoom/orbit/pan, clay/normals/wireframe shading, GLB drop-in, PNG capture, and
timeline scrubbing for multi-frame simulations.
"""
from __future__ import annotations

import argparse
import base64
import functools
import http.server
import inspect
import json
import socketserver
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = SCRIPTS_DIR / "viewer_template.html"


def _export_blendit_script(script_path: Path, frames: int, duration: float) -> dict:
    """Execute a .blendit.py script (static build(cad) or animated build(cad, t))."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import importlib.util
    from cad_kernel import BlendItCAD

    spec = importlib.util.spec_from_file_location("_blendit_user_scene", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build"):
        raise RuntimeError(f"{script_path} must define build(cad) or build(cad, t)")

    sig = inspect.signature(mod.build)
    is_animated = len(sig.parameters) >= 2 and frames > 1

    with tempfile.TemporaryDirectory(prefix="blendit_view_") as td:
        td_path = Path(td)
        if is_animated:
            frames_b64 = []
            for i in range(frames):
                t = i / max(1, frames - 1)
                cad = BlendItCAD()
                mod.build(cad, t)
                glb_p = td_path / f"frame_{i:04d}.glb"
                cad.export_glb(str(glb_p))
                frames_b64.append(base64.b64encode(glb_p.read_bytes()).decode("ascii"))
            return {
                "title": script_path.stem,
                "frames_b64": frames_b64,
                "duration": float(duration),
                "fps": max(1.0, frames / max(0.1, duration)),
            }
        else:
            cad = BlendItCAD()
            if len(sig.parameters) >= 2:
                mod.build(cad, 0.0)
            else:
                mod.build(cad)
            glb_p = td_path / "model.glb"
            cad.export_glb(str(glb_p))
            return {
                "title": script_path.stem,
                "glb_b64": base64.b64encode(glb_p.read_bytes()).decode("ascii"),
            }


def build_viewer_html(
    input_path: str | Path | None,
    out_html: str | Path,
    *,
    lighting: str = "studio_soft",
    frames: int = 1,
    duration: float = 6.0,
) -> dict:
    """Generate a self-contained Blend It v6.1 Browser Studio HTML file."""
    t0 = time.perf_counter()
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Missing viewer template: {TEMPLATE_PATH}")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = None

    if input_path is not None:
        inp = Path(input_path).resolve()
        if not inp.exists():
            raise FileNotFoundError(f"Input file not found: {inp}")
        if inp.suffix.lower() == ".glb":
            payload = {
                "title": inp.stem,
                "glb_b64": base64.b64encode(inp.read_bytes()).decode("ascii"),
                "lighting": lighting,
            }
        elif inp.suffix.lower() == ".py":
            payload = _export_blendit_script(inp, frames=frames, duration=duration)
            payload["lighting"] = lighting
        else:
            raise ValueError(f"Unsupported input format for viewer: {inp.suffix} (use .glb or .blendit.py)")

    json_str = json.dumps(payload) if payload is not None else "null"
    out_content = template.replace("/*__BLENDIT_INIT_JSON__*/null", json_str, 1)
    out_path = Path(out_html).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_content, encoding="utf-8")

    elapsed = time.perf_counter() - t0
    return {
        "status": "ok",
        "viewer_html": str(out_path),
        "bytes": out_path.stat().st_size,
        "mode": "animation" if (payload and "frames_b64" in payload) else ("glb" if payload else "studio"),
        "frames": len(payload["frames_b64"]) if (payload and "frames_b64" in payload) else 1,
        "elapsed_s": round(elapsed, 3),
    }


def serve_viewer(html_path: Path, port: int = 8765) -> None:
    """Serve the generated viewer HTML over localhost."""
    directory = str(html_path.parent)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/{html_path.name}"
        print(f"Blend It v6.1 Browser Studio running at {url} (Ctrl+C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate interactive Blend It v6.1 Browser Studio HTML")
    ap.add_argument("input", nargs="?", default=None, help="Optional .glb or .blendit.py file to embed")
    ap.add_argument("--out", "-o", required=True, help="Output .html path")
    ap.add_argument("--lighting", choices=["studio_soft", "studio_dark", "daylight", "sunset"], default="studio_soft")
    ap.add_argument("--frames", type=int, default=1, help="Number of frames to sample for animated build(cad, t) scripts")
    ap.add_argument("--duration", type=float, default=6.0, help="Playback duration in seconds for multi-frame simulations")
    ap.add_argument("--serve", action="store_true", help="Serve the generated HTML over localhost")
    ap.add_argument("--port", type=int, default=8765, help="Localhost port when using --serve")
    args = ap.parse_args(argv)

    res = build_viewer_html(
        args.input, args.out, lighting=args.lighting, frames=args.frames, duration=args.duration
    )
    print(json.dumps(res, indent=2))
    if args.serve:
        serve_viewer(Path(res["viewer_html"]), port=args.port)


if __name__ == "__main__":
    main()
