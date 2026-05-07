"""
Full-frame transition: Hollow_purple → hollow_purple2.

Static dark high-contrast edges with chromatic fringing (no moving glitch).
Smooth pre-grade and long ease from camera into that look, then fade to white.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

# Phase durations (seconds)
# Build must cover blend-in + peak hold + fade to white
PURPLE_FX_BUILD_S = 0.5
PURPLE_FX_WHITE_HOLD_S = 1.2
# How long the full red / blue–purple fringe look stays on screen before fading to white
CHROMATIC_PEAK_HOLD_S = 0.3


def _ease_in_out(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _dark_chromatic_static(
    bgr: np.ndarray,
    *,
    chroma_px: int,
    edge_vis: float,
) -> np.ndarray:
    """
    Black / crushed field + edge outlines with static RGB split (dark chromatic look).
    No temporal noise or rolling bands — only per-frame edges from current image.
    """
    edge_vis = float(np.clip(edge_vis, 0.06, 1.0))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    lo = int(18 + 52 * (1.0 - edge_vis))
    hi = int(65 + 85 * edge_vis)
    edges = cv2.Canny(gray, max(8, lo), min(255, hi))
    d_it = max(0, min(3, int(round(2.4 * edge_vis))))
    if d_it > 0:
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=d_it)

    h, w = gray.shape
    dx = max(1, int(chroma_px))

    e = edges.astype(np.float32) * (1.0 / 255.0)
    e_r = np.roll(edges, -dx, axis=1).astype(np.float32) * (1.0 / 255.0)
    e_b = np.roll(edges, dx, axis=1).astype(np.float32) * (1.0 / 255.0)

    # BGR fringes: cool / purple on one side, warm / magenta-red on the other
    bch = np.clip(e_b * 255.0 * 1.0, 0, 255)
    gch = np.clip(e * 255.0 * 0.5, 0, 255)
    rch = np.clip(e_r * 255.0 * 1.0, 0, 255)

    outline = np.zeros((h, w, 3), dtype=np.float32)
    outline[:, :, 0] = bch
    outline[:, :, 1] = gch
    outline[:, :, 2] = rch

    base_mul = 0.015 + 0.11 * edge_vis
    base = bgr.astype(np.float32) * base_mul
    out = np.clip(base + outline * (0.62 + 0.36 * edge_vis), 0, 255).astype(np.uint8)
    return out


def _soft_pre_grade(bgr: np.ndarray, amount: float) -> np.ndarray:
    """Gentle desat + dim before dark-chromatic (amount 0..1)."""
    if amount <= 1e-6:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.0 - 0.35 * amount
    hsv[:, :, 2] *= 1.0 - 0.22 * amount
    mid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return cv2.addWeighted(bgr, 1.0 - amount, mid, amount, 0)


def render_purple_transition(bgr: np.ndarray, elapsed_s: float) -> np.ndarray:
    """Ease into dark-chromatic, hold full red/purple fringe ~½s, then fade to white."""
    if elapsed_s >= PURPLE_FX_BUILD_S + PURPLE_FX_WHITE_HOLD_S:
        return bgr
    if elapsed_s >= PURPLE_FX_BUILD_S:
        return np.full_like(bgr, 255)

    h, w = bgr.shape[:2]
    chrom_base = max(2, int(round(min(h, w) * 0.011)))

    dur_fade = max(0.14, min(0.42, PURPLE_FX_BUILD_S * 0.3))
    dur_peak = float(
        np.clip(CHROMATIC_PEAK_HOLD_S, 0.08, PURPLE_FX_BUILD_S - dur_fade - 0.16)
    )
    dur_blend = PURPLE_FX_BUILD_S - dur_peak - dur_fade
    if dur_blend < 0.14:
        dur_fade = max(0.12, PURPLE_FX_BUILD_S - float(CHROMATIC_PEAK_HOLD_S) - 0.14)
        dur_peak = min(float(CHROMATIC_PEAK_HOLD_S), PURPLE_FX_BUILD_S - dur_fade - 0.14)
        dur_blend = PURPLE_FX_BUILD_S - dur_peak - dur_fade

    if elapsed_s < dur_blend:
        u = elapsed_s / dur_blend
        t_params = _ease_in_out(u)
        edge_v = 0.07 + 0.90 * t_params
        chrom_eff = max(1, int(round(chrom_base * (0.1 + 0.9 * t_params))))
        dark = _dark_chromatic_static(bgr, chroma_px=chrom_eff, edge_vis=edge_v)
        t_pre = _ease_in_out(u * u)
        washed = _soft_pre_grade(bgr, t_pre * 0.82)
        t_mix = _ease_in_out(u)
        return cv2.addWeighted(washed, 1.0 - t_mix, dark, t_mix, 0)

    if elapsed_s < dur_blend + dur_peak:
        return _dark_chromatic_static(bgr, chroma_px=chrom_base, edge_vis=1.0)

    u_w = (elapsed_s - dur_blend - dur_peak) / dur_fade
    u_w = float(np.clip(u_w, 0.0, 1.0))
    t_white = _ease_in_out(u_w)
    peak = _dark_chromatic_static(bgr, chroma_px=chrom_base, edge_vis=1.0)
    white = np.full_like(bgr, 255)
    return cv2.addWeighted(peak, 1.0 - t_white, white, t_white, 0)


class PurpleTransitionFX:
    """One-shot effect; call trigger() on hollowpurple → hollowpurple2 edge."""

    __slots__ = ("_t0",)

    def __init__(self) -> None:
        self._t0: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._t0 is not None

    def trigger(self) -> None:
        if self._t0 is not None:
            return
        self._t0 = time.monotonic()

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._t0 is None:
            return frame_bgr
        now = time.monotonic()
        elapsed = now - self._t0
        total = PURPLE_FX_BUILD_S + PURPLE_FX_WHITE_HOLD_S
        if elapsed >= total:
            self._t0 = None
            return frame_bgr
        return render_purple_transition(frame_bgr, elapsed)
