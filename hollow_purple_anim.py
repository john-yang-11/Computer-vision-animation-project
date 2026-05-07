"""
Hollow Purple overlay: frame_00001.png … (any consecutive or globbed PNGs) on the index tip.

Textured white / paper background is keyed to transparent; lavender/purple strokes stay opaque.
Loops while the pose matches Hollow_purple; stops when switching to hollow_purple2.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from yupa_anim import resize_keep_w

HOLLOW_PURPLE_FPS = 12.0
HOLLOW_PURPLE_MAX_WIDTH = 420
HOLLOW_PURPLE_ANCHOR_NORM: Tuple[float, float] = (0.5, 0.5)
# Load frame_NNNNN with N >= this (1 = frame_00001 …). If none found, fall back to including 00000.
HOLLOW_PURPLE_MIN_FRAME_NUMBER = 1


def _hollow_purple_paper_mask(bgr: np.ndarray) -> np.ndarray:
    """True = background / paper → transparent. False = keep opaque (ink)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    b, g, r = cv2.split(bgr.astype(np.int16))
    light = (b + g + r) // 3
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Off-white / textured paper (similar idea to YUPA keying)
    paper = (v >= 158) & (s <= 92) & (light >= 152) & (chroma <= 58)
    # Lavender / purple strokes: magenta tilt in BGR
    lavender = (r > g + 2) & (b > g + 2) & (chroma > 8)
    return paper & ~lavender


def bgr_to_bgra_hollow_purple_keyed(bgr: np.ndarray) -> np.ndarray:
    """BGR → BGRA with paper background alpha 0."""
    bg = _hollow_purple_paper_mask(bgr)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.where(bg, 0, 255).astype(np.uint8)
    return bgra


def _first_int_in_name(name: str) -> Optional[int]:
    m = re.search(r"(\d{4,6})", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else None


def _strict_paths_from_one(frames_dir: Path) -> List[Path]:
    out: List[Path] = []
    for i in range(1, 512):
        p = frames_dir / f"frame_{i:05d}.png"
        if not p.is_file():
            break
        out.append(p)
    return out


def _collect_png_paths(frames_dir: Path) -> List[Path]:
    """Ordered paths: frame_00001, 00002, … if present; else *.png by number (min ≥ 1 preferred)."""
    if not frames_dir.is_dir():
        return []
    strict = _strict_paths_from_one(frames_dir)
    if strict:
        return strict

    candidates: List[Tuple[int, Path]] = []
    for sub in (frames_dir, frames_dir / "images"):
        if not sub.is_dir():
            continue
        for p in sub.glob("*.png"):
            n = _first_int_in_name(p.name)
            if n is None:
                continue
            candidates.append((n, p))

    if not candidates:
        return []

    by_n: dict[int, Path] = {}
    for n, p in sorted(candidates, key=lambda t: t[0]):
        if n not in by_n:
            by_n[n] = p

    keys = sorted(by_n.keys())
    use = [k for k in keys if k >= HOLLOW_PURPLE_MIN_FRAME_NUMBER]
    if not use:
        use = keys
    return [by_n[k] for k in use]


def load_hollow_purple_frames(frames_dir: Path) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for path in _collect_png_paths(frames_dir):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            break
        if img.ndim != 3:
            break
        ch = img.shape[2]
        if ch == 4:
            bgr = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGRA2BGR)
            a = img[:, :, 3]
            keyed = bgr_to_bgra_hollow_purple_keyed(bgr)
            keyed[:, :, 3] = np.minimum(keyed[:, :, 3], a).astype(np.uint8)
            out.append(keyed)
        else:
            out.append(bgr_to_bgra_hollow_purple_keyed(img[:, :, :3]))
    return out


def hollow_purple_loop_index(elapsed_s: float, n_frames: int, fps: float) -> int:
    """Continuous loop index for Hollow_purple pose."""
    if n_frames <= 0:
        return 0
    return int(elapsed_s * fps) % n_frames
