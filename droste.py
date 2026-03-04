#!/usr/bin/env python3
"""Generate a looping Droste effect zoom video from an image.

The image is assumed to contain a self-similar copy of itself at a given point,
scaled to fit within a 1x1 pixel box. The video zooms into that point,
revealing the recursive copy, and loops seamlessly.
"""

import numpy as np
import cv2
import argparse
import math
import sys


def main():
    p = argparse.ArgumentParser(description="Generate a looping Droste effect zoom video.")
    p.add_argument("image", help="Input image path")
    p.add_argument("x", type=float, help="X pixel coordinate of zoom center")
    p.add_argument("y", type=float, help="Y pixel coordinate of zoom center")
    p.add_argument("-o", "--output", default="droste.mp4", help="Output video (default: droste.mp4)")
    p.add_argument("-n", "--frames", type=int, default=300, help="Frames per loop (default: 300)")
    p.add_argument("--loops", type=int, default=1, help="Loop repetitions (default: 1)")
    p.add_argument("--fps", type=int, default=30, help="FPS (default: 30)")
    args = p.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: cannot load '{args.image}'", file=sys.stderr)
        sys.exit(1)

    H, W = img.shape[:2]
    cx, cy = args.x, args.y

    if not (0 < cx < W - 1 and 0 < cy < H - 1):
        print(f"Error: ({cx},{cy}) outside image bounds ({W}x{H})", file=sys.stderr)
        sys.exit(1)

    # Scale factor: the embedded copy fits in 1x1 px, so one zoom cycle = max(W,H)
    S = float(max(W, H))
    log_S = math.log(S)

    # Fixed point of the recursive embedding T(u,v) = (u/S + cx - W/(2S), v/S + cy - H/(2S))
    # Solving x* = x*/S + cx - W/(2S) gives x* = (cx - W/(2S)) * S/(S-1)
    fx = (cx - W / (2.0 * S)) * S / (S - 1.0)
    fy = (cy - H / (2.0 * S)) * S / (S - 1.0)

    print(f"Image: {W}x{H}")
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
        t = (i % args.frames) / args.frames  # [0, 1)
        z = S ** t  # exponential zoom

        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # Render levels from outermost (largest scale) to innermost (smallest).
        # Each level k has viewport scale s_k = z / S^k.
        # Typically only ~3-5 levels are visible at once.
        k_center = int(round(t))
        for k in range(k_center - 3, k_center + 5):
            s_k = z / (S ** k)

            # Skip if image would be sub-pixel or absurdly large
            if s_k * max(W, H) < 0.5:
                continue
            if s_k > S * 2:
                continue

            # Affine: maps image pixel (u,v) -> viewport pixel (px,py)
            # px = s_k*(u - fx) + W/2,  py = s_k*(v - fy) + H/2
            M = np.array([
                [s_k, 0, W / 2.0 - s_k * fx],
                [0, s_k, H / 2.0 - s_k * fy],
            ], dtype=np.float64)

            cv2.warpAffine(img, M, (W, H), dst=frame,
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_TRANSPARENT)

        out.write(frame)

        if (i + 1) % 10 == 0 or i == total - 1:
            print(f"\r  {i+1}/{total} ({100 * (i + 1) // total}%)", end="", flush=True)

    print()
    out.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
