"""Movement Lab: real-time squat counter.

Run from the repo root:
    python src/main.py                                  # webcam (index 0)
    python src/main.py --camera 1                       # a different camera
    python src/main.py --video data/raw/test-video-1.mov

Keys (click the video window first): q = quit, r = reset counter.
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import ui
from geometry import joint_angle
from squat_counter import SquatCounter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_full.task"

WINDOW_NAME = "Movement Lab"
DEFAULT_CAMERA_INDEX = 1
MAX_WIDTH, MAX_HEIGHT = 1280, 800   # downscale big frames (e.g. 4K video) to fit the screen
MIN_VISIBILITY = 0.5    # ignore a leg if any of hip/knee/ankle is less visible than this

# MediaPipe landmark indices for (hip, knee, ankle)
LEGS = {"left": (23, 25, 27), "right": (24, 26, 28)}
LEG_SIDES = {joints: side for side, joints in LEGS.items()}
SHOULDERS = {"left": 11, "right": 12}


# ---------------------------------------------------------------- pose helpers

def create_landmarker():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Normalised [0, 1] landmarks -> (33, 2) array of pixel coordinates (x, y).

    Angles must be computed in pixels, not normalised units: x and y are
    normalised by different lengths (width vs height), which distorts angles.
    """
    return np.array([(lm.x * width, lm.y * height) for lm in landmarks])


def leg_visibility(landmarks, side: str) -> float:
    """Score a leg by its least-visible joint."""
    return min(landmarks[i].visibility for i in LEGS[side])


def best_leg(landmarks) -> str | None:
    """Pick the leg whose least-visible joint is most visible."""
    scores = {side: leg_visibility(landmarks, side) for side in LEGS}
    side = max(scores, key=scores.get)
    return side if scores[side] >= MIN_VISIBILITY else None


def landmark_angle(result, joints, pts: np.ndarray, use_3d: bool) -> float:
    if use_3d:
        if not result.pose_world_landmarks:
            return math.nan
        world = result.pose_world_landmarks[0]
        return joint_angle(*((world[i].x, world[i].y, world[i].z) for i in joints))
    return joint_angle(*(pts[i] for i in joints))


def knee_angle(result, side: str, pts: np.ndarray, use_3d: bool) -> float:
    """Knee angle for one leg.

    2D: angle in the image plane (pixels). Accurate side-on, but foreshortened
        when the thigh points towards the camera (front-on views read ~30 deg too straight).
    3D: angle from MediaPipe's world landmarks (metres, hip-centred), which is
        largely independent of where the camera is.
    """
    return landmark_angle(result, LEGS[side], pts, use_3d)


def visible_knee_angles(result, pts: np.ndarray | None, use_3d: bool) -> dict[str, float | None]:
    """Report each leg's raw angle, or None if visibility or geometry rules it out."""
    angles = dict.fromkeys(LEGS)
    if pts is None:
        return angles

    landmarks = result.pose_landmarks[0]
    for side in LEGS:
        if leg_visibility(landmarks, side) >= MIN_VISIBILITY:
            angle = knee_angle(result, side, pts, use_3d)
            if math.isfinite(angle):
                angles[side] = angle
    return angles


def biomechanics_readings(
    result, pts: np.ndarray | None, use_3d: bool, knee_angles: dict[str, float | None],
) -> dict[str, float | None]:
    """Return raw hip bend, image-plane torso lean, and knee angle difference in degrees."""
    readings = {"hip_left": None, "hip_right": None, "torso_lean_2d": None, "knee_gap": None}
    if pts is None:
        return readings

    landmarks = result.pose_landmarks[0]
    for side, (hip, knee, _) in LEGS.items():
        joints = (SHOULDERS[side], hip, knee)
        if all(landmarks[i].visibility >= MIN_VISIBILITY for i in joints):
            angle = landmark_angle(result, joints, pts, use_3d)
            if math.isfinite(angle):
                readings[f"hip_{side}"] = 180.0 - angle

    shoulders = list(SHOULDERS.values())
    hips = [hip for hip, _, _ in LEGS.values()]
    if all(landmarks[i].visibility >= MIN_VISIBILITY for i in shoulders + hips):
        shoulder_mid = pts[shoulders].mean(axis=0)
        hip_mid = pts[hips].mean(axis=0)
        lean = joint_angle(shoulder_mid, hip_mid, hip_mid + (0, -1))
        if math.isfinite(lean):
            readings["torso_lean_2d"] = lean

    left, right = knee_angles["left"], knee_angles["right"]
    if left is not None and right is not None:
        readings["knee_gap"] = abs(left - right)
    return readings


def read_pose(result, width: int, height: int, use_3d: bool, *, locked_leg: str | None = None):
    """MediaPipe result -> (pixel landmarks or None, tracked leg indices or None, knee angle or None)."""
    if not result.pose_landmarks:
        return None, None, None
    landmarks = result.pose_landmarks[0]
    pts = to_pixels(landmarks, width, height)
    side = locked_leg if locked_leg is not None else best_leg(landmarks)
    if side is not None and leg_visibility(landmarks, side) >= MIN_VISIBILITY:
        angle = knee_angle(result, side, pts, use_3d)
        if math.isfinite(angle):
            return pts, LEGS[side], angle
    return pts, None, None


def resize_to_fit(img, max_width: int, max_height: int):
    """Shrink (never enlarge) so the frame fits in max_width x max_height, keeping aspect ratio."""
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    if scale >= 1:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ main loop

def calculate_timestamp(is_file: bool, frame_idx: int, video_fps: float,
                        last_ts: int, now_ms: int) -> int:
    """
    Timestamp (ms) for this frame. It must be strictly greater than last_ts.

    Files: worked out from the frame index, so results repeat run to run.
    Cameras: uses now_ms, a clock reading the caller passes in.
    """
    if is_file:
        ts = int(frame_idx * 1000 / video_fps)
    else:
        ts = now_ms
    return max(ts, last_ts + 1)


def run(source, is_file: bool, mirror: bool, display: bool, counter: SquatCounter,
        use_3d: bool = True, goal: int = 10, *, report_knee_angles: bool = False,
        biomechanics: bool = False) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open {source!r}. For a camera, check the index and "
            "System Settings → Privacy & Security → Camera."
        )

    video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
    frame_idx = 0
    last_ts = -1
    fps = 0.0
    prev_time = time.perf_counter()
    flash_until = 0.0
    shown = None

    try:
        with create_landmarker() as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = resize_to_fit(frame, MAX_WIDTH, MAX_HEIGHT)
                h, w = frame.shape[:2]

                # VIDEO mode needs strictly increasing timestamps in milliseconds:
                # derived from the frame index for files, monotonic clock for cameras.
                now_ms = 0 if is_file else time.monotonic_ns() // 1_000_000
                ts = calculate_timestamp(is_file, frame_idx, video_fps, last_ts, now_ms)
                last_ts = ts
                frame_idx += 1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
                )
                pts, leg, raw_angle = read_pose(
                    result, w, h, use_3d, locked_leg=counter.locked_leg(ts)
                )
                side = LEG_SIDES.get(leg)

                angles = None
                metrics = None
                if report_knee_angles or biomechanics:
                    angles = visible_knee_angles(result, pts, use_3d)
                    if biomechanics:
                        metrics = biomechanics_readings(result, pts, use_3d, angles)
                    readings = " ".join(
                        f"{side}={angle:.1f}" if angle is not None else f"{side}=None"
                        for side, angle in (angles | (metrics or {})).items()
                    )
                    print(f"frame={frame_idx - 1} timestamp_ms={ts} selected={side} {readings}")

                now = time.perf_counter()
                if counter.update(raw_angle, timestamp_ms=ts, side=side):
                    flash_until = now + 0.5
                    print(f"Rep {counter.reps}")

                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt

                if not display:
                    continue

                shown = ui.render(frame, pts, leg, counter, goal=goal, fps=fps,
                                  mirror=mirror, flash=now < flash_until, knee_angles=angles,
                                  biomechanics=metrics)
                cv2.imshow(WINDOW_NAME, shown)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return counter.reps
                if key == ord("r"):
                    counter.reset()

            # Video file finished: keep the last frame up until a key is pressed
            if display and is_file and shown is not None:
                ui.finished_banner(shown, counter.reps)
                cv2.imshow(WINDOW_NAME, shown)
                cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return counter.reps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time squat counter")
    parser.add_argument("--video", type=Path, help="process a video file instead of the camera")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="camera index")
    parser.add_argument("--goal", type=int, default=10, help="target reps for the progress ring")
    parser.add_argument("--down", type=float, default=100.0, help="knee angle (deg) to enter DOWN")
    parser.add_argument("--up", type=float, default=150.0, help="knee angle (deg) to return UP")
    parser.add_argument("--angle", choices=["3d", "2d"], default="3d",
                        help="3d world landmarks (view-independent) or 2d image angle")
    parser.add_argument("--no-mirror", action="store_true", help="don't mirror the camera view")
    parser.add_argument("--no-display", action="store_true", help="no window; just print the count")
    parser.add_argument("--report-knee-angles", action="store_true",
                        help="report raw left and right knee angles in the terminal and overlay")
    parser.add_argument("--biomechanics", action="store_true",
                        help="report knee angles, hip bend, image-plane torso lean, and knee angle difference")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counter = SquatCounter(down_threshold=args.down, up_threshold=args.up)
    is_file = args.video is not None # is there a video file to analyse? (true or false)
    source = str(args.video) if is_file else args.camera
    reps = run(
        source,
        is_file=is_file,
        mirror=not is_file and not args.no_mirror,
        display=not args.no_display,
        counter=counter,
        use_3d=args.angle == "3d",
        goal=args.goal,
        report_knee_angles=args.report_knee_angles,
        biomechanics=args.biomechanics,
    )
    print(f"Total squats: {reps}")


if __name__ == "__main__":
    main()
