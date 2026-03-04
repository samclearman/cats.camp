#!/usr/bin/env python3
"""Generate a looping Droste effect zoom video from an image or SVG.

The image is assumed to contain a self-similar copy of itself at a given point,
scaled to fit within a 1x1 pixel box. The video zooms into that point,
revealing the recursive copy, and loops seamlessly.

SVG inputs are re-rasterized at each zoom level for crisp vector output.
"""

import numpy as np
import cv2
import argparse
import math
import sys
import os
import io
import xml.etree.ElementTree as ET

# Ensure cairocffi can find Homebrew's cairo on macOS
if sys.platform == "darwin" and os.path.isdir("/opt/homebrew/lib"):
    os.environ.setdefault("DYLD_LIBRARY_PATH",
                          "/opt/homebrew/lib:" + os.environ.get("DYLD_LIBRARY_PATH", ""))


def compute_zoom_params(cx, cy, W, H):
    """Compute scale factor and fixed point for the Droste recursion."""
    S = float(max(W, H))
    fx = (cx - W / (2.0 * S)) * S / (S - 1.0)
    fy = (cy - H / (2.0 * S)) * S / (S - 1.0)
    return S, fx, fy


def compute_levels(t, z, S, W, H):
    """Return list of viewport scales for visible recursion levels (outer to inner)."""
    levels = []
    k_center = int(round(t))
    for k in range(k_center - 3, k_center + 5):
        s_k = z / (S ** k)
        if s_k * max(W, H) < 0.5:
            continue
        if s_k > S * 2:
            continue
        levels.append(s_k)
    return levels


def render_raster_frame(img, frame, levels, fx, fy, W, H):
    """Render one frame using OpenCV warpAffine (raster path)."""
    for s_k in levels:
        M = np.array([
            [s_k, 0, W / 2.0 - s_k * fx],
            [0, s_k, H / 2.0 - s_k * fy],
        ], dtype=np.float64)
        cv2.warpAffine(img, M, (W, H), dst=frame,
                       flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_TRANSPARENT)


def render_svg_frame(svg_root, frame, levels, fx, fy, W, H,
                     vb_x, vb_y, vb_w, vb_h, px2svg_x, px2svg_y):
    """Render one frame by re-rasterizing the SVG at each level (vector path)."""
    import cairosvg

    fx_svg = vb_x + fx * px2svg_x
    fy_svg = vb_y + fy * px2svg_y

    for s_k in levels:
        # Viewport bounds of this level in pixel space
        px_min = W / 2.0 - s_k * fx
        py_min = H / 2.0 - s_k * fy
        px_max = W / 2.0 + s_k * (W - fx)
        py_max = H / 2.0 + s_k * (H - fy)

        # Clip to output viewport, inset by a few pixels to hide SVG edge artifacts
        border = max(1, int(math.ceil(s_k * 2)))
        vp_x1 = int(max(0, math.floor(px_min) + border))
        vp_y1 = int(max(0, math.floor(py_min) + border))
        vp_x2 = int(min(W, math.ceil(px_max) - border))
        vp_y2 = int(min(H, math.ceil(py_max) - border))

        vp_w = vp_x2 - vp_x1
        vp_h = vp_y2 - vp_y1
        if vp_w < 1 or vp_h < 1:
            continue

        # Corresponding SVG user-coordinate region
        new_vb_x = fx_svg + (vp_x1 - W / 2.0) / s_k * px2svg_x
        new_vb_y = fy_svg + (vp_y1 - H / 2.0) / s_k * px2svg_y
        new_vb_w = vp_w / s_k * px2svg_x
        new_vb_h = vp_h / s_k * px2svg_y

        # Set viewBox to render only the visible portion at viewport resolution
        svg_root.set("viewBox", f"{new_vb_x} {new_vb_y} {new_vb_w} {new_vb_h}")
        svg_root.set("width", str(vp_w))
        svg_root.set("height", str(vp_h))
        svg_root.set("preserveAspectRatio", "none")

        svg_bytes = ET.tostring(svg_root, encoding="unicode").encode("utf-8")
        png_bytes = cairosvg.svg2png(bytestring=svg_bytes,
                                     output_width=vp_w, output_height=vp_h)

        # Decode with PIL (cv2 mishandles cairosvg's premultiplied alpha PNGs)
        from PIL import Image
        pil_img = Image.open(io.BytesIO(png_bytes))

        # Composite onto white background then convert to BGR
        if pil_img.mode == "RGBA":
            bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
            pil_img = Image.alpha_composite(bg, pil_img)
        level_bgr = np.array(pil_img.convert("RGB"))[:, :, ::-1]

        # Paste directly — each level overwrites the previous (outer to inner)
        frame[vp_y1:vp_y2, vp_x1:vp_x2] = level_bgr


def main():
    p = argparse.ArgumentParser(description="Generate a looping Droste effect zoom video.")
    p.add_argument("image", help="Input image or SVG path")
    p.add_argument("x", type=float, help="X pixel coordinate of zoom center")
    p.add_argument("y", type=float, help="Y pixel coordinate of zoom center")
    p.add_argument("-o", "--output", default="droste.mp4", help="Output video (default: droste.mp4)")
    p.add_argument("-n", "--frames", type=int, default=300, help="Frames per loop (default: 300)")
    p.add_argument("--loops", type=int, default=1, help="Loop repetitions (default: 1)")
    p.add_argument("--fps", type=int, default=30, help="FPS (default: 30)")
    args = p.parse_args()

    is_svg = args.image.lower().endswith(".svg")

    if is_svg:
        import cairosvg

        # Register namespaces to prevent ns0: prefix mangling
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

        # Get pixel dimensions via a test render (handles all unit types correctly)
        test_png = cairosvg.svg2png(url=args.image)
        test_img = cv2.imdecode(np.frombuffer(test_png, np.uint8), cv2.IMREAD_UNCHANGED)
        H, W = test_img.shape[:2]

        # Parse SVG to get viewBox for coordinate mapping
        etree = ET.parse(args.image)
        svg_root = etree.getroot()
        vb_str = svg_root.get("viewBox")
        if vb_str:
            vb_x, vb_y, vb_w, vb_h = map(float, vb_str.split())
        else:
            vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, float(W), float(H)

        # Pixel-to-SVG-user-coordinate conversion
        px2svg_x = vb_w / W
        px2svg_y = vb_h / H

        img = None
    else:
        img = cv2.imread(args.image)
        if img is None:
            print(f"Error: cannot load '{args.image}'", file=sys.stderr)
            sys.exit(1)
        H, W = img.shape[:2]
        svg_root = None

    cx, cy = args.x, args.y
    if not (0 < cx < W - 1 and 0 < cy < H - 1):
        print(f"Error: ({cx},{cy}) outside bounds ({W}x{H})", file=sys.stderr)
        sys.exit(1)

    S, fx, fy = compute_zoom_params(cx, cy, W, H)

    kind = "SVG" if is_svg else "Image"
    print(f"{kind}: {W}x{H}")
    print(f"Zoom point: ({cx}, {cy})")
    print(f"Fixed point: ({fx:.1f}, {fy:.1f})")
    print(f"Scale factor: {S:.0f}x per cycle")
    duration = args.frames / args.fps
    print(f"Duration: {duration:.1f}s per loop ({args.frames} frames @ {args.fps} fps)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, args.fps, (W, H))
    if not out.isOpened():
        print("Error: cannot open video writer", file=sys.stderr)
        sys.exit(1)

    total = args.frames * args.loops

    for i in range(total):
        t = (i % args.frames) / args.frames
        z = S ** t

        levels = compute_levels(t, z, S, W, H)
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        if is_svg:
            render_svg_frame(svg_root, frame, levels, fx, fy, W, H,
                             vb_x, vb_y, vb_w, vb_h, px2svg_x, px2svg_y)
        else:
            render_raster_frame(img, frame, levels, fx, fy, W, H)

        out.write(frame)

        if (i + 1) % 10 == 0 or i == total - 1:
            print(f"\r  {i+1}/{total} ({100 * (i + 1) // total}%)", end="", flush=True)

    print()
    out.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
