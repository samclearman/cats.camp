#!/usr/bin/env python3
"""Generate a looping Droste effect zoom video from an image or SVG.

The image is assumed to contain a self-similar copy of itself at a given point,
scaled to fit within a specified region. The video zooms into that point,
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


def compute_zoom_params(cx, cy, W, H, iw, ih):
    """Compute per-axis scale factors and fixed point for the Droste recursion."""
    S_x = float(W) / iw
    S_y = float(H) / ih
    fx = (cx - iw / 2.0) * S_x / (S_x - 1.0)
    fy = (cy - ih / 2.0) * S_y / (S_y - 1.0)
    return S_x, S_y, fx, fy


def compute_levels(t, S_x, S_y, fx, fy, cx, cy, W, H):
    """Return list of (sx, sy, tx, ty) affine params for visible levels."""
    z_x = S_x ** t
    z_y = S_y ** t

    # Camera linearly pans from image center to (cx, cy)
    cam_x = W / 2.0 + (cx - W / 2.0) * t
    cam_y = H / 2.0 + (cy - H / 2.0) * t

    log_S = math.log(max(S_x, S_y, 1.01))
    k_max = int(math.ceil(t + math.log(2 * max(W, H)) / log_S)) + 1
    k_primary = int(math.floor(t))

    levels = []
    for k in range(k_primary, k_max + 1):
        sx = S_x ** (t - k)
        sy = S_y ** (t - k)
        if max(sx * W, sy * H) < 0.5:
            continue
        # Affine: px = sx*u + tx, py = sy*v + ty
        tx = fx * (z_x - sx) - cam_x * z_x + W / 2.0
        ty = fy * (z_y - sy) - cam_y * z_y + H / 2.0
        levels.append((sx, sy, tx, ty))
    return levels


def render_raster_frame(img, frame, levels, W, H):
    """Render one frame using OpenCV warpAffine (raster path)."""
    for sx, sy, tx, ty in levels:
        M = np.array([[sx, 0, tx], [0, sy, ty]], dtype=np.float64)
        cv2.warpAffine(img, M, (W, H), dst=frame,
                       flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_TRANSPARENT)


def render_svg_frame(svg_root, frame, levels, W, H,
                     vb_x, vb_y, px2svg_x, px2svg_y):
    """Render one frame by re-rasterizing the SVG at each level (vector path)."""
    import cairosvg

    for sx, sy, tx, ty in levels:
        # Viewport bounds of this level in pixel space
        px_min = tx
        py_min = ty
        px_max = sx * W + tx
        py_max = sy * H + ty

        # Clip to output viewport
        vp_x1 = int(max(0, math.floor(px_min)))
        vp_y1 = int(max(0, math.floor(py_min)))
        vp_x2 = int(min(W, math.ceil(px_max)))
        vp_y2 = int(min(H, math.ceil(py_max)))

        vp_w = vp_x2 - vp_x1
        vp_h = vp_y2 - vp_y1
        if vp_w < 1 or vp_h < 1:
            continue

        # Corresponding SVG user-coordinate region
        new_vb_x = vb_x + (vp_x1 - tx) / sx * px2svg_x
        new_vb_y = vb_y + (vp_y1 - ty) / sy * px2svg_y
        new_vb_w = vp_w / sx * px2svg_x
        new_vb_h = vp_h / sy * px2svg_y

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

        # Composite onto black background then convert to BGR
        if pil_img.mode == "RGBA":
            bg = Image.new("RGBA", pil_img.size, (0, 0, 0, 255))
            pil_img = Image.alpha_composite(bg, pil_img)
        level_bgr = np.array(pil_img.convert("RGB"))[:, :, ::-1]

        # Paste directly — each level overwrites the previous (outer to inner)
        frame[vp_y1:vp_y2, vp_x1:vp_x2] = level_bgr


def main():
    p = argparse.ArgumentParser(description="Generate a looping Droste effect zoom video.")
    p.add_argument("image", help="Input image or SVG path")
    p.add_argument("x", type=float, help="X pixel coordinate of inner copy left edge")
    p.add_argument("y", type=float, help="Y pixel coordinate of inner copy top edge")
    p.add_argument("width", type=float, help="Width of inner copy region in pixels")
    p.add_argument("height", type=float, help="Height of inner copy region in pixels")
    p.add_argument("-o", "--output", default="droste.mp4", help="Output video (default: droste.mp4)")
    p.add_argument("-n", "--frames", type=int, default=300, help="Frames per loop (default: 300)")
    p.add_argument("--loops", type=int, default=1, help="Loop repetitions (default: 1)")
    p.add_argument("--fps", type=int, default=30, help="FPS (default: 30)")
    args = p.parse_args()

    is_svg = args.image.lower().endswith(".svg")

    if is_svg:
        import cairosvg

        ET.register_namespace("", "http://www.w3.org/2000/svg")
        ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

        test_png = cairosvg.svg2png(url=args.image)
        test_img = cv2.imdecode(np.frombuffer(test_png, np.uint8), cv2.IMREAD_UNCHANGED)
        H, W = test_img.shape[:2]

        etree = ET.parse(args.image)
        svg_root = etree.getroot()
        vb_str = svg_root.get("viewBox")
        if vb_str:
            vb_x, vb_y, vb_w, vb_h = map(float, vb_str.split())
        else:
            vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, float(W), float(H)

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

    iw, ih = args.width, args.height
    cx, cy = args.x + iw / 2.0, args.y + ih / 2.0

    if not (0 < cx < W - 1 and 0 < cy < H - 1):
        print(f"Error: ({cx},{cy}) outside bounds ({W}x{H})", file=sys.stderr)
        sys.exit(1)
    if iw >= W or ih >= H:
        print(f"Error: inner region ({iw}x{ih}) must be smaller than image ({W}x{H})", file=sys.stderr)
        sys.exit(1)

    S_x, S_y, fx, fy = compute_zoom_params(cx, cy, W, H, iw, ih)

    kind = "SVG" if is_svg else "Image"
    print(f"{kind}: {W}x{H}")
    print(f"Zoom point: ({cx}, {cy}), inner region: {iw}x{ih}")
    print(f"Scale factor: {S_x:.1f}x (horizontal), {S_y:.1f}x (vertical) per cycle")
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

        levels = compute_levels(t, S_x, S_y, fx, fy, cx, cy, W, H)
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        if is_svg:
            render_svg_frame(svg_root, frame, levels, W, H,
                             vb_x, vb_y, px2svg_x, px2svg_y)
        else:
            render_raster_frame(img, frame, levels, W, H)

        out.write(frame)

        if (i + 1) % 10 == 0 or i == total - 1:
            print(f"\r  {i+1}/{total} ({100 * (i + 1) // total}%)", end="", flush=True)

    print()
    out.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
