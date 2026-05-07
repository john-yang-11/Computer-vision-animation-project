"""
Reference-based custom gestures: save normalized hand landmarks as JSON in refs/,
then match live poses by L2 distance in a wrist-centered, scale-normalized space.

Press 's' in track_hands.py to capture (see track_hands). Edit label / max_dist in JSON.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Landmarks = List[Tuple[float, float, float]]

_REFS_DIR = Path(__file__).resolve().parent / "refs"
_templates_cache: Optional[List["_GestureTemplate"]] = None


@dataclass
class _GestureTemplate:
    label: str
    handedness: Optional[str]  # "Left", "Right", or None = any hand
    max_dist: float
    vec: np.ndarray  # shape (63,) float64


def refs_dir() -> Path:
    return _REFS_DIR


def reload_templates() -> None:
    """Clear cache so the next match reloads all JSON from refs/."""
    global _templates_cache
    _templates_cache = None


def _normalize_h(s: Optional[str]) -> str:
    if not s:
        return ""
    t = str(s).strip().lower()
    if t.startswith("left"):
        return "Left"
    if t.startswith("right"):
        return "Right"
    return ""


def _landmarks_to_matrix(landmarks: Landmarks) -> np.ndarray:
    return np.asarray(landmarks, dtype=np.float64).reshape(21, 3)


def normalize_for_match(landmarks: Landmarks) -> np.ndarray:
    """Wrist at origin; scale by max distance from wrist so size-invariant."""
    p = _landmarks_to_matrix(landmarks)
    p = p - p[0:1, :]
    scale = float(np.max(np.linalg.norm(p, axis=1))) + 1e-6
    return (p / scale).ravel()


def _load_templates() -> List[_GestureTemplate]:
    out: List[_GestureTemplate] = []
    if not _REFS_DIR.is_dir():
        return out
    for path in sorted(_REFS_DIR.glob("*.json")):
        try:
            data: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        label = str(data.get("label") or path.stem).strip() or path.stem
        raw_lm = data.get("landmarks")
        if not isinstance(raw_lm, list) or len(raw_lm) < 21:
            continue
        lm: Landmarks = []
        for i in range(21):
            row = raw_lm[i]
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                lm = []
                break
            lm.append((float(row[0]), float(row[1]), float(row[2])))
        if len(lm) != 21:
            continue
        h_raw = data.get("handedness")
        h = _normalize_h(str(h_raw)) if h_raw not in (None, "", "any", "Any") else None
        max_dist = float(data.get("max_dist", 2.5))
        vec = normalize_for_match(lm)
        out.append(_GestureTemplate(label=label, handedness=h, max_dist=max_dist, vec=vec))
    return out


def _get_templates() -> List[_GestureTemplate]:
    global _templates_cache
    if _templates_cache is None:
        _templates_cache = _load_templates()
    return _templates_cache


def match_custom_gesture(landmarks: Landmarks, handedness: str) -> Optional[str]:
    """
    If live landmarks are close to a saved template (under that template's max_dist),
    return its label. Best (lowest) distance wins. Otherwise None.
    """
    if len(landmarks) < 21:
        return None
    live_h = _normalize_h(handedness)
    live = normalize_for_match(landmarks)
    best_label: Optional[str] = None
    best_d = float("inf")
    for t in _get_templates():
        if t.handedness and t.handedness != live_h:
            continue
        d = float(np.linalg.norm(live - t.vec))
        if d <= t.max_dist and d < best_d:
            best_d = d
            best_label = t.label
    return best_label


def _safe_filename_part(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", s.strip(), flags=re.UNICODE)
    return s[:48] or "gesture"


def save_reference_pose(
    landmarks: Landmarks,
    *,
    label: str,
    handedness: Optional[str] = None,
    max_dist: float = 2.5,
) -> Path:
    """Write refs/<safe_label>_<time>.json and invalidate cache."""
    _REFS_DIR.mkdir(parents=True, exist_ok=True)
    side = _normalize_h(handedness)
    suffix = f"_{side}" if side else ""
    stem = f"{_safe_filename_part(label)}{suffix}_{int(time.time() * 1000)}"
    path = _REFS_DIR / f"{stem}.json"
    payload = {
        "label": label.strip() or stem,
        "handedness": side if side else None,
        "max_dist": max_dist,
        "landmarks": [[float(x), float(y), float(z)] for x, y, z in landmarks],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    reload_templates()
    return path
