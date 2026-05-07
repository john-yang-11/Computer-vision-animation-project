"""
Webcam hand tracking template: OpenCV + MediaPipe Tasks (Hand Landmarker).

Uses the Tasks API (mediapipe >= 0.10). The legacy `mediapipe.solutions` API
is not available on many current wheels.

Run:  python track_hands.py
Quit: press 'q' in the video window
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from custom_gestures import reload_templates, save_reference_pose
from gojo_overlay import (
    GojoFaceOverlay,
    draw_gojo_on_frame,
    get_gojo_user_scale,
    load_gojo_overlay,
    resize_gojo_for_frame,
    set_gojo_user_scale,
)
from purple_transition import PurpleTransitionFX
from hollow_purple_anim import (
    HOLLOW_PURPLE_ANCHOR_NORM,
    HOLLOW_PURPLE_FPS,
    HOLLOW_PURPLE_MAX_WIDTH,
    hollow_purple_loop_index,
    load_hollow_purple_frames,
)
from yupa_anim import (
    YUPA_ANCHOR_NORM,
    YUPA_FPS,
    YUPA_MAX_WIDTH,
    composite_anchored,
    is_index_up_pose_label,
    load_yupa_frames,
    resize_keep_w,
    yupa_frame_index,
)
from gestures import (
    MovementSample,
    POSE_SMOOTH_FRAMES,
    classify_gesture,
    landmarks_for_pose_detection,
    normalize_handedness_label,
)

# --- Tunables ---
CAMERA_INDEX = 0
WINDOW_NAME = "Hand movement template"
MAX_HANDS = 2
# History length for motion-based classification (see gestures.py)
SEQUENCE_LEN = 12
# Majority vote over recent pose labels per hand (reduces INDEX UP flicker)
POSE_VOTE_FRAMES = 5

def _pose_slug(label: str) -> str:
    return re.sub(r"[_\s\-]+", "", (label or "").strip().lower())


HOLLOW_PURPLE_SLUG = "hollowpurple"
HOLLOW_PURPLE2_SLUG = "hollowpurple2"
FINGERSNAP1_SLUG = "fingersnap1"
FINGERSNAP2_SLUG = "fingersnap2"

_MODEL_DIR = Path(__file__).resolve().parent / "models"
_MODEL_PATH = _MODEL_DIR / "hand_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_YUPA_FRAMES_DIR = Path(__file__).resolve().parent / "assets" / "yupa"
_HOLLOW_PURPLE_FRAMES_DIR = Path(__file__).resolve().parent / "assets" / "hollow_purple"


def _ensure_hand_landmarker_model(path: Path) -> None:
    if path.is_file() and path.stat().st_size > 1_000_000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    print(f"Downloading hand landmarker model (one-time)…\n  {_MODEL_URL}", file=sys.stderr)
    try:
        with urllib.request.urlopen(_MODEL_URL, timeout=120) as resp:
            tmp.write_bytes(resp.read())
    except OSError as e:
        print(
            f"Failed to download model: {e}\n"
            f"Save the file manually as:\n  {path}",
            file=sys.stderr,
        )
        raise SystemExit(1) from e
    tmp.replace(path)
    print(f"Saved model to {path}", file=sys.stderr)


def _majority_pose(votes: List[str]) -> str:
    if not votes:
        return "unknown"
    return Counter(votes).most_common(1)[0][0]


def main(*, default_gesture_label: str = "MY_GESTURE", gojo_scale: float = 1.0) -> int:
    set_gojo_user_scale(gojo_scale)
    _ensure_hand_landmarker_model(_MODEL_PATH)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Could not open camera index {CAMERA_INDEX}", file=sys.stderr)
        return 1

    motion_by_side: Dict[str, Deque[MovementSample]] = defaultdict(lambda: deque(maxlen=SEQUENCE_LEN))
    pose_vote_by_side: Dict[str, Deque[str]] = defaultdict(lambda: deque(maxlen=POSE_VOTE_FRAMES))
    hp_enter_mono_by_side: Dict[str, float] = {}
    hp_slug_prev_by_side: Dict[str, str] = {}
    frame_ms = 0
    yupa_frames = [
        resize_keep_w(f, YUPA_MAX_WIDTH) for f in load_yupa_frames(_YUPA_FRAMES_DIR)
    ]
    if yupa_frames:
        print(
            f"Yupa overlay: {len(yupa_frames)} frames from {_YUPA_FRAMES_DIR}",
            file=sys.stderr,
        )
    else:
        print(
            f"No yupa frames in {_YUPA_FRAMES_DIR} (expected frame_00001.png … frame_00048.png)",
            file=sys.stderr,
        )
    yupa_anim_start: Optional[float] = None
    def _load_hp_resized() -> List[np.ndarray]:
        raw = load_hollow_purple_frames(_HOLLOW_PURPLE_FRAMES_DIR)
        return [resize_keep_w(f, HOLLOW_PURPLE_MAX_WIDTH) for f in raw]

    hp_frames = _load_hp_resized()
    if hp_frames:
        print(
            f"Hollow Purple overlay: {len(hp_frames)} frame(s) from {_HOLLOW_PURPLE_FRAMES_DIR}",
            file=sys.stderr,
        )
    else:
        print(
            f"No Hollow Purple PNGs found under {_HOLLOW_PURPLE_FRAMES_DIR} — "
            f"add frame_00001.png … (or any *.png with a frame number; white paper is keyed out).",
            file=sys.stderr,
        )

    purple_fx = PurpleTransitionFX()
    after_fingersnap1: Dict[str, bool] = {}
    gojo_snap_visible = False
    gojo_bgra_raw = load_gojo_overlay()
    gojo_tracker = GojoFaceOverlay()
    if gojo_bgra_raw is None:
        print(
            "Gojo overlay: missing assets/gojo/gojo_overlay.png (optional).",
            file=sys.stderr,
        )
    elif not gojo_tracker.enabled():
        print("Gojo overlay: OpenCV face cascade not loaded.", file=sys.stderr)
    else:
        print(
            f"Gojo overlay: {FINGERSNAP1_SLUG}→{FINGERSNAP2_SLUG} toggles (same hand); "
            f"g off | scale={get_gojo_user_scale():.2f} | --gojo-scale N | [ / ]",
            file=sys.stderr,
        )

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                h, w = frame_bgr.shape[:2]
                gojo_face = (
                    gojo_tracker.update(frame_bgr)
                    if gojo_bgra_raw is not None and gojo_tracker.enabled()
                    else None
                )
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_ms = int(time.monotonic() * 1000)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, frame_ms)

                save_snapshots: List[Tuple[List[Tuple[float, float, float]], str]] = []
                yupa_active = False
                yupa_center: Tuple[int, int] = (w // 2, h // 3)

                if not result.hand_landmarks:
                    for buf in motion_by_side.values():
                        buf.clear()
                    for pv in pose_vote_by_side.values():
                        pv.clear()
                    hp_enter_mono_by_side.clear()
                    hp_slug_prev_by_side.clear()
                    after_fingersnap1.clear()

                hp_draw_queue: List[Tuple[int, int, int]] = []
                for idx, hand_lms in enumerate(result.hand_landmarks):
                    handed_cats = result.handedness[idx] if idx < len(result.handedness) else []
                    cat = handed_cats[0] if handed_cats else None
                    raw_side = (cat.category_name or cat.display_name or "") if cat else ""
                    side_key = normalize_handedness_label(raw_side) or f"_hand{idx}"

                    lm_list: List[Tuple[float, float, float]] = []
                    landmarks_px: List[Tuple[int, int]] = []
                    for lm in hand_lms:
                        x = float(lm.x) if lm.x is not None else 0.0
                        y = float(lm.y) if lm.y is not None else 0.0
                        z = float(lm.z) if lm.z is not None else 0.0
                        lm_list.append((x, y, z))
                        landmarks_px.append((int(x * w), int(y * h)))

                    handed_for_sample = side_key if side_key in ("Left", "Right") else raw_side or "?"
                    motion_by_side[side_key].append(MovementSample(landmarks=lm_list, handedness=handed_for_sample))
                    buf = list(motion_by_side[side_key])
                    lm_pose = landmarks_for_pose_detection(buf, POSE_SMOOTH_FRAMES)
                    pose = classify_gesture(lm_pose, handed_for_sample)

                    pose_vote_by_side[side_key].append(pose)
                    display_pose = _majority_pose(list(pose_vote_by_side[side_key]))
                    combo_slug = _pose_slug(display_pose)

                    if combo_slug == FINGERSNAP1_SLUG:
                        after_fingersnap1[side_key] = True
                    elif combo_slug == FINGERSNAP2_SLUG:
                        if after_fingersnap1.get(side_key):
                            gojo_snap_visible = not gojo_snap_visible
                            after_fingersnap1[side_key] = False
                    elif combo_slug not in (FINGERSNAP1_SLUG, FINGERSNAP2_SLUG):
                        after_fingersnap1.pop(side_key, None)

                    hp_slug = _pose_slug(pose)

                    prev_hp_slug = hp_slug_prev_by_side.get(side_key, "")
                    if prev_hp_slug == HOLLOW_PURPLE_SLUG and hp_slug == HOLLOW_PURPLE2_SLUG:
                        purple_fx.trigger()
                    if hp_slug == HOLLOW_PURPLE_SLUG:
                        if prev_hp_slug != HOLLOW_PURPLE_SLUG:
                            hp_enter_mono_by_side[side_key] = time.monotonic()
                    elif hp_slug == HOLLOW_PURPLE2_SLUG:
                        hp_enter_mono_by_side.pop(side_key, None)
                    elif hp_slug not in (HOLLOW_PURPLE_SLUG, HOLLOW_PURPLE2_SLUG):
                        hp_enter_mono_by_side.pop(side_key, None)
                    hp_slug_prev_by_side[side_key] = hp_slug

                    save_snapshots.append((list(lm_pose), handed_for_sample))

                    if is_index_up_pose_label(display_pose):
                        yupa_active = True
                        tx, ty = landmarks_px[8]  # INDEX_FINGER_TIP
                        yupa_center = (tx, ty)

                    if hp_slug == HOLLOW_PURPLE_SLUG and hp_frames:
                        t_enter = hp_enter_mono_by_side.get(side_key)
                        if t_enter is not None:
                            elapsed_hp = time.monotonic() - t_enter
                            hpi = hollow_purple_loop_index(
                                elapsed_hp, len(hp_frames), HOLLOW_PURPLE_FPS
                            )
                            ix, iy = landmarks_px[8]
                            hp_draw_queue.append((hpi, ix, iy))

                # Gojo first so Yupa / Hollow Purple draw on top when they play.
                if gojo_snap_visible and gojo_bgra_raw is not None and gojo_face is not None:
                    gx, gy, gfw = gojo_face
                    spr = resize_gojo_for_frame(gojo_bgra_raw, w, gfw)
                    draw_gojo_on_frame(frame_bgr, spr, (gx, gy))

                if yupa_active and yupa_frames:
                    if yupa_anim_start is None:
                        yupa_anim_start = time.monotonic()
                    elapsed = time.monotonic() - yupa_anim_start
                    fi = yupa_frame_index(elapsed, len(yupa_frames), YUPA_FPS)
                    composite_anchored(
                        frame_bgr, yupa_frames[fi], yupa_center, YUPA_ANCHOR_NORM
                    )
                else:
                    yupa_anim_start = None

                for hpi, hpx, hpy in hp_draw_queue:
                    if not hp_frames or hpi < 0 or hpi >= len(hp_frames):
                        continue
                    composite_anchored(
                        frame_bgr,
                        hp_frames[hpi],
                        (hpx, hpy),
                        HOLLOW_PURPLE_ANCHOR_NORM,
                    )

                frame_bgr = purple_fx.process(frame_bgr)

                cv2.imshow(WINDOW_NAME, frame_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("]") and gojo_bgra_raw is not None:
                    s = set_gojo_user_scale(get_gojo_user_scale() * 1.08)
                    print(f"Gojo scale -> {s:.2f}", file=sys.stderr)
                if key == ord("[") and gojo_bgra_raw is not None:
                    s = set_gojo_user_scale(get_gojo_user_scale() / 1.08)
                    print(f"Gojo scale -> {s:.2f}", file=sys.stderr)
                if key == ord("g"):
                    gojo_snap_visible = False
                    print("Gojo overlay off (snap1→2 toggles, or do combo again).", file=sys.stderr)
                if key == ord("r"):
                    reload_templates()
                    hp_frames = _load_hp_resized()
                    gojo_snap_visible = False
                    after_fingersnap1.clear()
                    print(
                        f"Reloaded refs/ and Hollow Purple frames ({len(hp_frames)}).",
                        file=sys.stderr,
                    )
                if key == ord("s"):
                    if not save_snapshots:
                        print("No hand detected — cannot save.", file=sys.stderr)
                    else:
                        for si, (lm_snap, h_sample) in enumerate(save_snapshots):
                            tag = default_gesture_label if len(save_snapshots) == 1 else f"{default_gesture_label}_{si}"
                            p = save_reference_pose(lm_snap, label=tag, handedness=h_sample)
                            print(f"Saved custom gesture -> {p}", file=sys.stderr)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Webcam hand tracking + custom refs/ gestures")
    ap.add_argument(
        "--gesture-label",
        default="MY_GESTURE",
        metavar="NAME",
        help="Label embedded in JSON when you press 's' (default: MY_GESTURE)",
    )
    ap.add_argument(
        "--gojo-scale",
        type=float,
        default=1.0,
        metavar="N",
        help="Gojo head size multiplier vs auto face-based width (default: 1.0); also [ ] while running",
    )
    args = ap.parse_args()
    raise SystemExit(main(default_gesture_label=args.gesture_label, gojo_scale=args.gojo_scale))
