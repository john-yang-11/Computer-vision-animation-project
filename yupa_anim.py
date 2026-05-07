"""
PNG sequence overlay for the 'index up' pose: frames frame_00001.png … frame_00048.png
with paper-colored background keyed to transparent.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Playback speed (loop while pose is active)
YUPA_FPS = 18.0
# After one full playthrough (frame_00001 … last loaded), loop only from this file index onward
YUPA_LOOP_FROM_FRAME_1BASED = 19  # frame_00019 … frame_00048
# Max width in pixels when drawn on the webcam frame
YUPA_MAX_WIDTH = 1000
# Normalized point in each YUPA frame (0–1 from top-left) that should sit on the index tip.
# The art’s “center hole” is often not the image bbox center; tweak if the overlay is still off.
YUPA_ANCHOR_NORM: Tuple[float, float] = (0.36, 0.30)


def _paper_mask_bgr(bgr: np.ndarray) -> np.ndarray:
    """True where pixel looks like off-white paper (texture), not the red drawing."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    b, g, r = cv2.split(bgr.astype(np.int16))
    light = (b + g + r) // 3
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Paper: bright, low saturation, low chroma; drawing adds chroma / hue
    paper = (v >= 188) & (s <= 62) & (light >= 188) & (chroma <= 38)
    # Red/salmon strokes: keep if clearly red-dominant even when light
    redish = (r > g + 12) & (r > b + 12)
    return paper & ~redish


def bgr_to_bgra_keyed(bgr: np.ndarray) -> np.ndarray:
    """BGR → BGRA with paper background alpha 0."""
    bg = _paper_mask_bgr(bgr)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.where(bg, 0, 255).astype(np.uint8)
    return bgra


def yupa_frame_index(elapsed_s: float, n_frames: int, fps: float) -> int:
    """
    First pass: play list indices 0 .. n_frames-1 once (full initial loop).
    After that: loop only indices for file frames YUPA_LOOP_FROM_FRAME_1BASED .. n (inclusive).
    """
    if n_frames <= 0:
        return 0
    repeat_idx = YUPA_LOOP_FROM_FRAME_1BASED - 1  # frame_00019 -> index 18
    repeat_idx = max(0, min(repeat_idx, n_frames - 1))
    spf = 1.0 / max(float(fps), 1e-6)
    total = elapsed_s / spf
    if total < n_frames:
        return min(int(total), n_frames - 1)
    span = n_frames - repeat_idx
    if span <= 1:
        return n_frames - 1
    t2 = total - float(n_frames)
    return repeat_idx + int(t2 % span)


def load_yupa_frames(frames_dir: Path) -> List[np.ndarray]:
    """Load frame_00001 … frame_00048 as BGRA (background removed)."""
    out: List[np.ndarray] = []
    for i in range(1, 49):
        path = frames_dir / f"frame_{i:05d}.png"
        if not path.is_file():
            continue
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        out.append(bgr_to_bgra_keyed(bgr))
    return out


def resize_keep_w(bgra: np.ndarray, max_w: int) -> np.ndarray:
    h, w = bgra.shape[:2]
    if w <= max_w:
        return bgra
    scale = max_w / float(w)
    nh, nw = int(round(h * scale)), max_w
    return cv2.resize(bgra, (nw, nh), interpolation=cv2.INTER_AREA)


def composite_anchored(
    dst_bgr: np.ndarray,
    src_bgra: np.ndarray,
    dst_xy: Tuple[int, int],
    anchor_norm: Tuple[float, float] = (0.5, 0.5),
) -> None:
    """Alpha-composite src onto dst so anchor_norm * size aligns with dst_xy (clipped to dst)."""
    fh, fw = src_bgra.shape[:2]
    H, W = dst_bgr.shape[:2]
    nx, ny = anchor_norm
    ax = int(round(float(nx) * max(fw - 1, 0)))
    ay = int(round(float(ny) * max(fh - 1, 0)))
    cx, cy = dst_xy
    x0 = int(cx - ax)
    y0 = int(cy - ay)
    x1 = x0 + fw
    y1 = y0 + fh
    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(W, x1)
    iy1 = min(H, y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    sx0 = ix0 - x0
    sy0 = iy0 - y0
    sx1 = sx0 + (ix1 - ix0)
    sy1 = sy0 + (iy1 - iy0)
    roi = dst_bgr[iy0:iy1, ix0:ix1]
    patch = src_bgra[sy0:sy1, sx0:sx1]
    a = patch[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    fg = patch[:, :, :3].astype(np.float32)
    bg = roi.astype(np.float32)
    roi[:] = (fg * a + bg * (1.0 - a)).astype(np.uint8)


def composite_centered(
    dst_bgr: np.ndarray,
    src_bgra: np.ndarray,
    center_xy: Tuple[int, int],
) -> None:
    """Alpha-composite src onto dst with bbox center at center_xy (clipped to dst)."""
    fh, fw = src_bgra.shape[:2]
    H, W = dst_bgr.shape[:2]
    cx, cy = center_xy
    x0 = int(cx - fw // 2)
    y0 = int(cy - fh // 2)
    x1 = x0 + fw
    y1 = y0 + fh
    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(W, x1)
    iy1 = min(H, y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    sx0 = ix0 - x0
    sy0 = iy0 - y0
    sx1 = sx0 + (ix1 - ix0)
    sy1 = sy0 + (iy1 - iy0)
    roi = dst_bgr[iy0:iy1, ix0:ix1]
    patch = src_bgra[sy0:sy1, sx0:sx1]
    a = patch[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    fg = patch[:, :, :3].astype(np.float32)
    bg = roi.astype(np.float32)
    roi[:] = (fg * a + bg * (1.0 - a)).astype(np.uint8)


def is_index_up_pose_label(pose: str) -> bool:
    """True for built-in INDEX UP and common custom saves like 'Index'."""
    p = (pose or "").strip().upper()
    if not p:
        return False
    if p == "INDEX UP":
        return True
    if p == "INDEX":
        return True
    return "INDEX" in p and "UP" in p
