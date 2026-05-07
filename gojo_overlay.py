"""
Gojo-style hair + blindfold: key out flat white, composite on webcam using face detection.

The sprite anchor (bandana / eye line) is aligned to the detected face eye row.

**Size**
- Auto width from face + ``GOJO_WIDTH_VS_FACE`` / ``GOJO_MAX_WIDTH_FRAC``.
- Multiply with :func:`set_gojo_user_scale` / :func:`get_gojo_user_scale`, or CLI ``--gojo-scale``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from yupa_anim import composite_anchored, resize_keep_w

_GOJO_DEFAULT = Path(__file__).resolve().parent / "assets" / "gojo" / "gojo_overlay.png"

# Max width relative to frame width
GOJO_MAX_WIDTH_FRAC = 0.52
# Sprite width ≈ this × detected face width
GOJO_WIDTH_VS_FACE = 2.05
# Normalized point on the PNG that should sit on the user’s eye line (center of bandana)
GOJO_ANCHOR_NORM: Tuple[float, float] = (0.5, 0.56)
# Eye row: down from top of OpenCV frontal face rect (tune if bandana sits high/low)
GOJO_EYE_FRAC_FROM_FACE_TOP = 0.36
_FACE_SMOOTH_N = 5

# Runtime multiplier on auto-sized width (see set_gojo_user_scale).
_GOJO_USER_SCALE = 2.0
_GOJO_USER_SCALE_MIN = 0.25
_GOJO_USER_SCALE_MAX = 5.0


def set_gojo_user_scale(factor: float) -> float:
    """
    Set how large the Gojo overlay is relative to the automatic face-based size.

    ``1.0`` = default. ``1.5`` = 50% bigger, ``0.7`` = 30% smaller.
    Returns the clamped value actually applied.
    """
    global _GOJO_USER_SCALE
    s = float(factor)
    _GOJO_USER_SCALE = min(_GOJO_USER_SCALE_MAX, max(_GOJO_USER_SCALE_MIN, s))
    return _GOJO_USER_SCALE


def get_gojo_user_scale() -> float:
    """Current user scale factor (same unit as :func:`set_gojo_user_scale`)."""
    return _GOJO_USER_SCALE


def _white_background_mask_bgr(bgr: np.ndarray) -> np.ndarray:
    """True where pixel is flat / studio white (make transparent)."""
    b, g, r = cv2.split(bgr.astype(np.int16))
    light = (b + g + r) // 3
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Pure-ish white backdrop; hair keeps shading (higher chroma or lower light)
    return (light >= 244) & (chroma <= 14)


def bgr_to_bgra_gojo_keyed(bgr: np.ndarray) -> np.ndarray:
    bg = _white_background_mask_bgr(bgr)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.where(bg, 0, 255).astype(np.uint8)
    return bgra


def load_gojo_overlay(path: Optional[Path] = None) -> Optional[np.ndarray]:
    p = path or _GOJO_DEFAULT
    if not p.is_file():
        return None
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return bgr_to_bgra_gojo_keyed(bgr)


def _cascade_path() -> str:
    return str(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


class GojoFaceOverlay:
    """Face detect + smoothed rect → anchor for compositing."""

    __slots__ = ("_cascade", "_rect_hist")

    def __init__(self) -> None:
        self._cascade = cv2.CascadeClassifier(_cascade_path())
        self._rect_hist: Deque[Tuple[int, int, int, int]] = deque(maxlen=_FACE_SMOOTH_N)

    def enabled(self) -> bool:
        return not self._cascade.empty()

    def update(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int]]:
        """Returns (anchor_x, anchor_y, smoothed_face_w) for bandana / eye line, or None."""
        if self._cascade.empty():
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(80, 80),
        )
        if len(faces) == 0:
            return None
        # Largest face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        self._rect_hist.append((int(x), int(y), int(w), int(h)))
        if not self._rect_hist:
            return None
        xs = sum(r[0] for r in self._rect_hist) // len(self._rect_hist)
        ys = sum(r[1] for r in self._rect_hist) // len(self._rect_hist)
        ws = sum(r[2] for r in self._rect_hist) // len(self._rect_hist)
        hs = sum(r[3] for r in self._rect_hist) // len(self._rect_hist)
        ax = xs + ws // 2
        ay = ys + int(GOJO_EYE_FRAC_FROM_FACE_TOP * hs)
        return (ax, ay, ws)


def resize_gojo_for_frame(
    bgra: np.ndarray,
    frame_w: int,
    face_w: int,
) -> np.ndarray:
    base = min(frame_w * GOJO_MAX_WIDTH_FRAC, max(60.0, float(face_w) * GOJO_WIDTH_VS_FACE))
    tw = int(round(base * _GOJO_USER_SCALE))
    tw = max(16, min(frame_w - 1, tw))
    return resize_keep_w(bgra, tw)


def draw_gojo_on_frame(
    frame_bgr: np.ndarray,
    gojo_bgra: np.ndarray,
    anchor_xy: Tuple[int, int],
) -> None:
    composite_anchored(frame_bgr, gojo_bgra, anchor_xy, GOJO_ANCHOR_NORM)
