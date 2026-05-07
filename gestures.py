"""
Define your own movement / gesture labels here.

MediaPipe hand landmarks (0–20):
https://developers.google.com/mediapipe/solutions/vision/hand_landmarker

Index tip: 8, index MCP: 5
Middle tip: 12, middle MCP: 9
Ring tip: 16, ring MCP: 13
Pinky tip: 20, pinky MCP: 17
Thumb tip: 4, thumb IP: 3, thumb MCP: 2
Wrist: 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

# Type alias: list of (x, y, z) normalized [0,1] in image space for 21 points
Landmarks = List[Tuple[float, float, float]]

# Rolling average window for pose labels (reduces jitter while the hand moves)
POSE_SMOOTH_FRAMES = 7


def normalize_handedness_label(raw: Optional[str]) -> str:
    """MediaPipe may use different casing; map to stable 'Left' / 'Right' / ''."""
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("left"):
        return "Left"
    if s.startswith("right"):
        return "Right"
    return ""

@dataclass
class MovementSample:
    """One timestep: full 21-point landmarks for motion-based gestures."""

    landmarks: Landmarks
    handedness: str


# --- Movement thresholds (normalized image coords) — tune for distance / FOV ---
MIN_SAMPLES_FOR_MOTION = 5
STATIC_PATH_EPS = 0.02  # total path length below this → no motion label
SWIPE_CHORD_MIN = 0.08  # min wrist displacement (first→last) for swipe
SWIPE_AXIS_DOMINANCE = 1.3  # dominant axis must exceed the other by this ratio
CIRCLE_PATH_RATIO = 2.2  # path length / chord; loops are “long path, short net”
CIRCLE_CHORD_MAX = 0.12  # net displacement cap so it is not a swipe
WAVE_REVERSALS_MIN = 3  # sign flips on detrended position
WAVE_CHORD_MAX = 0.07  # small net drift
SHAKE_REVERSALS_MIN = 6  # fast jitter on both axes
SHAKE_CHORD_MAX = 0.05


def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    ax, ay, az = a
    bx, by, bz = b
    return float(np.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2))


def _as_vec(landmarks: Landmarks, idx: int) -> np.ndarray:
    x, y, z = landmarks[idx]
    return np.array([x, y, z], dtype=np.float64)


def _finger_extended(
    landmarks: Landmarks,
    tip_idx: int,
    pip_idx: int,
    mcp_idx: int,
    *,
    palm_up_bias: bool = True,
    cos_joint_min: float = 0.12,
    mcp_tip_vs_pip_ratio: float = 1.02,
) -> bool:
    """
    Rotation-friendly extension check: MCP→PIP and PIP→TIP should align (joint
    nearly straight) and the tip should sit farther from the MCP than the PIP is.
    `palm_up_bias` is kept for call-site compatibility; it is not used.
    """
    del palm_up_bias
    mcp = _as_vec(landmarks, mcp_idx)
    pip = _as_vec(landmarks, pip_idx)
    tip = _as_vec(landmarks, tip_idx)
    v1 = pip - mcp
    v2 = tip - pip
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_joint = float(np.dot(v1, v2) / (n1 * n2))
    tip_vs_pip_from_mcp = float(np.linalg.norm(tip - mcp)) > float(np.linalg.norm(pip - mcp)) * mcp_tip_vs_pip_ratio
    return tip_vs_pip_from_mcp and cos_joint > cos_joint_min


def _index_is_raised(landmarks: Landmarks) -> bool:
    """
    Index extended / pointing in any direction (including toward camera).
    Tries MCP–PIP–tip, tip–DIP–PIP, then a wrist-distance fallback.
    """
    for cos_min, ratio in ((0.02, 0.995), (0.0, 0.99)):
        if _finger_extended(
            landmarks,
            8,
            6,
            5,
            cos_joint_min=cos_min,
            mcp_tip_vs_pip_ratio=ratio,
        ):
            return True
    # Tip–DIP–PIP chain (helps when PIP is bent but tip still “up”)
    if _finger_extended(
        landmarks,
        8,
        7,
        6,
        cos_joint_min=0.0,
        mcp_tip_vs_pip_ratio=0.99,
    ):
        return True
    w = _as_vec(landmarks, 0)
    mcp, pip, tip = _as_vec(landmarks, 5), _as_vec(landmarks, 6), _as_vec(landmarks, 8)
    d_tm = float(np.linalg.norm(tip - mcp))
    d_pm = float(np.linalg.norm(pip - mcp))
    if d_tm < d_pm * 0.91:
        return False
    d_tw = float(np.linalg.norm(tip - w))
    d_pw = float(np.linalg.norm(pip - w))
    if d_tw < d_pw * 0.98:
        return False
    v1, v2 = pip - mcp, tip - pip
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_joint = float(np.dot(v1, v2) / (n1 * n2))
    return cos_joint > -0.38


def _finger_other_clearly_up(
    landmarks: Landmarks,
    tip_idx: int,
    pip_idx: int,
    mcp_idx: int,
) -> bool:
    """Stricter than default — only block INDEX UP when non-index finger is clearly extended."""
    return _finger_extended(
        landmarks,
        tip_idx,
        pip_idx,
        mcp_idx,
        cos_joint_min=0.14,
        mcp_tip_vs_pip_ratio=1.025,
    )


def _thumb_tucked_beside_index(landmarks: Landmarks) -> bool:
    """Thumb tip near index MCP — common when pointing; not an extended thumb."""
    return _dist(landmarks[4], landmarks[5]) < 0.135


def _wrist_xy(samples: List[MovementSample]) -> np.ndarray:
    return np.array([[s.landmarks[0][0], s.landmarks[0][1]] for s in samples], dtype=np.float64)


def _path_length_and_chord(path: np.ndarray) -> Tuple[float, float]:
    if len(path) < 2:
        return 0.0, 0.0
    segs = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path_len = float(np.sum(segs))
    chord = float(np.linalg.norm(path[-1] - path[0]))
    return path_len, chord


def _reversals_1d(series: np.ndarray) -> int:
    d = np.diff(series.astype(np.float64))
    signs = np.sign(d)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0
    return int(np.sum(signs[1:] * signs[:-1] < 0))


def _detrend_linear(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones_like(t), t])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - (A @ coef)


def classify_gesture(landmarks: Landmarks, handedness: str) -> str:
    """
    Replace / extend this function with your own rules or a small ML model.

    `handedness`: "Left" or "Right" from MediaPipe.

    Returns a short label shown on screen.
    """
    if len(landmarks) < 21:
        return "unknown"

    # JSON templates in refs/ — see custom_gestures.save_reference_pose (press 's' in track_hands)
    from custom_gestures import match_custom_gesture

    custom_hit = match_custom_gesture(landmarks, handedness)
    if custom_hit is not None:
        return custom_hit

    # Thumb: chain MCP(2)→IP(3)→tip(4), rotation-friendly like other fingers
    mcp_t, ip_t, tip_t = _as_vec(landmarks, 2), _as_vec(landmarks, 3), _as_vec(landmarks, 4)
    v1t = ip_t - mcp_t
    v2t = tip_t - ip_t
    nt1, nt2 = float(np.linalg.norm(v1t)), float(np.linalg.norm(v2t))
    cos_thumb = float(np.dot(v1t, v2t) / (nt1 * nt2 + 1e-8)) if nt1 > 1e-6 and nt2 > 1e-6 else -1.0
    thumb_len = _dist(landmarks[4], landmarks[0]) > _dist(landmarks[3], landmarks[0]) * 1.02
    thumb_ext = thumb_len and cos_thumb > 0.1

    index_ext = _finger_extended(landmarks, 8, 6, 5)
    middle_ext = _finger_extended(landmarks, 12, 10, 9)
    ring_ext = _finger_extended(landmarks, 16, 14, 13)
    pinky_ext = _finger_extended(landmarks, 20, 18, 17)

    fingers_up = (index_ext, middle_ext, ring_ext, pinky_ext)

    # --- Example labels (delete and add yours) ---
    if fingers_up == (False, False, False, False) and not thumb_ext:
        return "fist"
    if fingers_up == (True, True, True, True) and thumb_ext:
        return "open_palm"

    # OK ring: thumb tip near index tip; other fingers folded
    if (
        _dist(landmarks[4], landmarks[8]) < 0.055
        and not middle_ext
        and not ring_ext
        and not pinky_ext
    ):
        return "ok"

    if thumb_ext and fingers_up == (False, False, False, False):
        return "thumbs_up"

    # Index only, any orientation: robust index + others down + thumb not extended (or tucked)
    thumb_ok_for_index = (not thumb_ext) or _thumb_tucked_beside_index(landmarks)
    thumb_clear_of_index_tip = _dist(landmarks[4], landmarks[8]) > 0.065
    if (
        _index_is_raised(landmarks)
        and thumb_ok_for_index
        and not _finger_other_clearly_up(landmarks, 12, 10, 9)
        and not _finger_other_clearly_up(landmarks, 16, 14, 13)
        and not _finger_other_clearly_up(landmarks, 20, 18, 17)
    ):
        return "INDEX UP"

    if fingers_up == (True, False, False, False) and thumb_ext and thumb_clear_of_index_tip:
        return "point"
    if fingers_up == (True, True, False, False) and not thumb_ext:
        return "peace"

    return "custom"  # hook: branch on thumb_ext, angles, velocity, etc.


def landmarks_for_pose_detection(samples: List[MovementSample], max_frames: int = POSE_SMOOTH_FRAMES) -> Landmarks:
    """Mean landmarks over the last `max_frames` samples to stabilize pose while moving."""
    if not samples:
        raise ValueError("samples must be non-empty")
    tail = samples[-max_frames:]
    arr = np.stack([np.asarray(s.landmarks, dtype=np.float64) for s in tail], axis=0)
    mean = np.mean(arr, axis=0)
    out: Landmarks = []
    for i in range(mean.shape[0]):
        out.append((float(mean[i, 0]), float(mean[i, 1]), float(mean[i, 2])))
    return out


def classify_movement_from_sequence(samples: List[MovementSample]) -> Optional[str]:
    """
    Classify short motion from a deque of recent frames (wrist path + oscillation).

    Uses landmark 0 (wrist) in normalized xy. Returns None when motion is tiny or
    ambiguous so the HUD stays clean during static poses.

    Extend: add fingertip tracks (e.g. index tip 8), timestamps in MovementSample,
    or a learned model on stacked landmarks.
    """
    if len(samples) < MIN_SAMPLES_FOR_MOTION:
        return None

    path = _wrist_xy(samples)
    path_len, chord = _path_length_and_chord(path)

    if path_len < STATIC_PATH_EPS:
        return None

    n = len(samples)
    t = np.arange(n, dtype=np.float64)
    x = path[:, 0]
    y = path[:, 1]
    xd = _detrend_linear(t, x)
    yd = _detrend_linear(t, y)
    rev_x = _reversals_1d(xd)
    rev_y = _reversals_1d(yd)

    # Fast small jitter on both axes
    if chord < SHAKE_CHORD_MAX and rev_x >= SHAKE_REVERSALS_MIN and rev_y >= SHAKE_REVERSALS_MIN:
        return "shake"

    # Oscillation with little net travel
    if chord < WAVE_CHORD_MAX:
        if rev_x >= WAVE_REVERSALS_MIN and rev_x >= rev_y:
            return "wave_h"
        if rev_y >= WAVE_REVERSALS_MIN:
            return "wave_v"

    # Curved path: long arc, modest net displacement
    if chord > 1e-6 and path_len / chord >= CIRCLE_PATH_RATIO and chord <= CIRCLE_CHORD_MAX:
        return "circle"

    # Dominant straight-line wrist travel
    if chord >= SWIPE_CHORD_MIN:
        dx = float(path[-1, 0] - path[0, 0])
        dy = float(path[-1, 1] - path[0, 1])
        adx, ady = abs(dx), abs(dy)
        if adx >= ady * SWIPE_AXIS_DOMINANCE:
            return "swipe_left" if dx < 0 else "swipe_right"
        if ady >= adx * SWIPE_AXIS_DOMINANCE:
            # Image y grows downward
            return "swipe_up" if dy < 0 else "swipe_down"

    return None
