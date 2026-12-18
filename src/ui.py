"""Rendering for the live view: a clean skeleton overlay and a frosted-glass HUD.

OpenCV draws the shapes. Text is rendered with Pillow using the macOS system
font (SF Pro), because OpenCV's built-in Hershey fonts can't do real typography.
Rendered text and panel masks are cached, so the per-frame cost stays small.
"""

import math
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from squat_counter import DOWN, SquatCounter

# Colours are BGR (OpenCV's order)
ACCENT = (69, 107, 255)   # #FF6B45 coral
GREEN = (89, 199, 52)     # #34C759
AMBER = (10, 159, 255)    # #FF9F0A
WHITE = (255, 255, 255)
MUTED = (166, 161, 161)   # #A1A1A6
TINT = (20, 17, 15)       # glass tint, near-black
TRACK = (78, 72, 68)      # unfilled ring / bar

FONTS = {
    "text": ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"],
    "rounded": [
        "/System/Library/Fonts/SFNSRounded.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ],
}

# Body connections only (indices 0-10 are the face, which just adds clutter)
BODY_CONNECTIONS = [
    (c.start, c.end)
    for c in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
    if c.start > 10 and c.end > 10
]


# ------------------------------------------------------------- text and shapes

@lru_cache(maxsize=None)
def _font(size: int, weight: str, family: str):
    for path in FONTS[family]:
        try:
            font = ImageFont.truetype(path, size)
        except OSError:
            continue
        try:
            font.set_variation_by_name(weight)  # SF Pro is a variable font
        except Exception:
            pass  # not a variable font: keep its default weight
        return font
    return ImageFont.load_default(size)


@lru_cache(maxsize=2048)
def _text_mask(text: str, size: int, weight: str, family: str, anchor: str):
    """Greyscale coverage mask for a string, plus its offset from the anchor point."""
    font = _font(size, weight, family)
    left, top, right, bottom = font.getbbox(text, anchor=anchor)
    w, h = max(right - left, 1), max(bottom - top, 1)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((-left, -top), text, font=font, fill=255, anchor=anchor)
    return np.asarray(im, dtype=np.float32) / 255.0, left, top


@lru_cache(maxsize=256)
def _rounded_mask(w: int, h: int, r: int) -> np.ndarray:
    """Anti-aliased rounded-rectangle mask (drawn 4x larger, then downsampled)."""
    ss = 4
    r = min(r, w // 2, h // 2)
    im = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=r * ss, fill=255)
    return np.asarray(im.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0


def _blend(img, alpha: np.ndarray, x: int, y: int, color, opacity: float = 1.0) -> None:
    """Paint a solid colour into img through an alpha mask, clipped to the image."""
    H, W = img.shape[:2]
    h, w = alpha.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x, None] * opacity
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


def text(img, s: str, x, y, size, color, weight="Regular", family="text", anchor="ls") -> None:
    """Draw text. (x, y) is the anchor point, using Pillow's anchors ('ls' = left baseline)."""
    mask, left, top = _text_mask(s, max(int(round(size)), 8), weight, family, anchor)
    _blend(img, mask, int(x) + left, int(y) + top, color)


def text_width(s: str, size, weight="Regular", family="text") -> float:
    return _font(max(int(round(size)), 8), weight, family).getlength(s)


def fill_rounded(img, x, y, w, h, r, color, opacity=1.0) -> None:
    _blend(img, _rounded_mask(int(w), int(h), int(r)), int(x), int(y), color, opacity)


def glass(img, x, y, w, h, r, strength=0.74) -> None:
    """Frosted-glass panel: blur what's behind it, tint it dark, clip to a rounded rect."""
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(r)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    # Blur at quarter resolution: looks the same, ~16x cheaper
    small = cv2.resize(roi, (max(rw // 4, 1), max(rh // 4, 1)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    frosted = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    frosted = frosted * (1 - strength) + np.array(TINT, np.float32) * strength
    a = _rounded_mask(w, h, r)[y0 - y:y1 - y, x0 - x:x1 - x, None]
    img[y0:y1, x0:x1] = (roi.astype(np.float32) * (1 - a) + frosted * a).astype(np.uint8)


def pill(img, label: str, x, cy, size, color, dot=None, align="center") -> None:
    """Glass capsule with optional status dot. x is the centre, or the right edge if align='right'."""
    pad = 0.95 * size
    dot_r = 0.3 * size
    dot_w = (2 * dot_r + 0.55 * size) if dot else 0
    w = int(text_width(label, size, "Semibold") + 2 * pad + dot_w)
    h = int(2.2 * size)
    left = int(x - w / 2) if align == "center" else int(x - w)
    top = int(cy - h / 2)
    glass(img, left, top, w, h, h // 2)
    tx = left + pad
    if dot:
        cv2.circle(img, (int(tx + dot_r), int(cy)), int(dot_r), dot, -1, cv2.LINE_AA)
        tx += dot_w
    text(img, label, tx, cy, size, color, "Semibold", anchor="lm")


def ring(img, center, radius, thickness, frac, color) -> None:
    """Progress ring starting at 12 o'clock, with round caps."""
    cx, cy = int(center[0]), int(center[1])
    radius, thickness = int(radius), max(int(thickness), 1)
    cv2.circle(img, (cx, cy), radius, TRACK, thickness, cv2.LINE_AA)
    frac = min(max(frac, 0.0), 1.0)
    if frac <= 0:
        return
    end = -90 + 360 * frac
    cv2.ellipse(img, (cx, cy), (radius, radius), 0, -90, end, color, thickness, cv2.LINE_AA)
    for ang in (-90, end):
        t = math.radians(ang)
        cap = (int(round(cx + radius * math.cos(t))), int(round(cy + radius * math.sin(t))))
        cv2.circle(img, cap, thickness // 2, color, -1, cv2.LINE_AA)


# -------------------------------------------------------------------- skeleton

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def draw_skeleton(img, pts: np.ndarray, leg, s: float):
    """Soft body skeleton, highlighted leg and knee-angle arc.

    Returns the pixel position for the angle label (outside the knee angle), or None.
    """
    p = pts.astype(int)
    overlay = img.copy()
    line_t = max(2, int(4 * s))
    for a, b in BODY_CONNECTIONS:
        cv2.line(overlay, tuple(p[a]), tuple(p[b]), WHITE, line_t, cv2.LINE_AA)
    head = pts[0:11].mean(axis=0).astype(int)
    head_r = max(int(np.linalg.norm(pts[7] - pts[8]) * 0.75), int(12 * s))
    cv2.circle(overlay, tuple(head), head_r, WHITE, line_t, cv2.LINE_AA)
    for i in range(11, 33):
        cv2.circle(overlay, tuple(p[i]), max(2, int(4 * s)), WHITE, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, dst=img)

    if leg is None:
        return None

    hip, knee, ankle = (p[i] for i in leg)
    leg_t = max(4, int(9 * s))
    cv2.line(img, tuple(hip), tuple(knee), ACCENT, leg_t, cv2.LINE_AA)
    cv2.line(img, tuple(knee), tuple(ankle), ACCENT, leg_t, cv2.LINE_AA)

    # Arc showing the knee angle (the short way round between the two bones)
    u1, u2 = _unit((hip - knee).astype(float)), _unit((ankle - knee).astype(float))
    a1 = math.degrees(math.atan2(u1[1], u1[0]))
    a2 = math.degrees(math.atan2(u2[1], u2[0]))
    sweep = (a2 - a1) % 360
    if sweep > 180:
        a1, sweep = a2, 360 - sweep
    arc_r = int(38 * s)
    cv2.ellipse(img, tuple(knee), (arc_r, arc_r), 0, a1, a1 + sweep, WHITE, max(2, int(3 * s)), cv2.LINE_AA)

    joint_r = max(5, int(10 * s))
    for j in (hip, knee, ankle):
        cv2.circle(img, tuple(j), joint_r, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(j), joint_r, ACCENT, max(2, int(3 * s)), cv2.LINE_AA)

    bisector = _unit(u1 + u2)
    if not bisector.any():          # straight leg: put the label to the side
        bisector = np.array([-1.0, 0.0])
    return knee - bisector * 78 * s


# ------------------------------------------------------------------------ HUD

def _status(has_pose: bool, has_leg: bool, counter: SquatCounter, goal: int):
    if not has_pose:
        return "Step into view", AMBER
    if not has_leg:
        return "Step back so your legs are visible", AMBER
    if counter.reps >= goal:
        return f"Goal reached · {counter.reps} reps", GREEN
    if counter.state == DOWN:
        return "Good depth · now stand tall", GREEN
    return f"Tracking · squat below {counter.down_threshold:.0f}°", GREEN


def _rep_card(img, counter: SquatCounter, goal: int, flash: bool, s: float) -> float:
    """Draw the rep card in the top-left (top is usually background; legs are lower down).

    Returns the y coordinate of the card's bottom edge.
    """
    h, w = img.shape[:2]
    pad = 22 * s
    cw = w - 48 * s if h > w else 380 * s   # full width on portrait frames
    ch = 230 * s
    x, y = 24 * s, 24 * s
    glass(img, x, y, cw, ch, 30 * s)

    text(img, "SQUATS", x + pad, y + pad + 15 * s, 15 * s, MUTED, "Semibold")
    count = str(counter.reps)
    base = y + pad + 112 * s
    count_colour = ACCENT if flash else WHITE
    text(img, count, x + pad - 4 * s, base, 104 * s, count_colour, "Bold", "rounded")
    gx = x + pad + text_width(count, 104 * s, "Bold", "rounded") + 8 * s
    text(img, f"/ {goal}", gx, base, 30 * s, MUTED, "Semibold", "rounded")

    # Goal ring
    frac = counter.reps / goal if goal else 0
    cx, cy = x + cw - pad - 54 * s, y + pad + 62 * s
    ring(img, (cx, cy), 50 * s, 12 * s, frac, GREEN if frac >= 1 else ACCENT)
    text(img, f"{min(round(frac * 100), 100)}%", cx, cy, 22 * s, WHITE, "Bold", "rounded", anchor="mm")

    # Depth bar: empty standing tall, full at the DOWN threshold
    bx, by, bw, bh = x + pad, y + pad + 136 * s, cw - 2 * pad, max(int(8 * s), 4)
    fill_rounded(img, bx, by, bw, bh, bh // 2, TRACK)
    depth = 0.0
    if counter.angle is not None:
        span = counter.up_threshold - counter.down_threshold
        depth = float(np.clip((counter.up_threshold - counter.angle) / span, 0, 1))
    if depth > 0:
        bar_colour = GREEN if counter.state == DOWN else ACCENT
        fill_rounded(img, bx, by, max(int(bw * depth), bh), bh, bh // 2, bar_colour)

    row = by + bh + 34 * s
    angle = "--" if counter.angle is None else f"{counter.angle:.0f}°"
    text(img, "Knee", x + pad, row, 18 * s, MUTED, "Medium")
    text(img, angle, x + pad + text_width("Knee ", 18 * s, "Medium"), row, 18 * s, WHITE, "Semibold")
    state_colour = GREEN if counter.state == DOWN else MUTED
    text(img, counter.state, x + cw - pad, row, 16 * s, state_colour, "Bold", anchor="rs")
    return y + ch


def render(frame, pts, leg, counter: SquatCounter, *, goal: int, fps: float,
           mirror: bool, flash: bool,
           knee_angles: dict[str, float | None] | None = None,
           biomechanics: dict[str, float | None] | None = None) -> np.ndarray:
    """Draw everything for one frame and return the image to display.

    The skeleton is drawn before mirroring (so it lines up with the body);
    all text is drawn after, so it reads the right way round.
    """
    h, w = frame.shape[:2]
    portrait = h > w
    s = min(w, h) / (560 if portrait else 720)  # scale the UI with the frame size

    label_at = None
    if pts is not None:
        label_at = draw_skeleton(frame, pts, leg, s)
    if mirror:
        frame = cv2.flip(frame, 1)
        if label_at is not None:
            label_at = np.array([w - 1 - label_at[0], label_at[1]])

    if label_at is not None and counter.angle is not None:
        lx = float(np.clip(label_at[0], 50 * s, w - 50 * s))   # keep the label on screen
        ly = float(np.clip(label_at[1], 30 * s, h - 30 * s))
        pill(frame, f"{counter.angle:.0f}°", lx, ly, 20 * s, WHITE)

    card_bottom = _rep_card(frame, counter, goal, flash, s)

    # Status: top-centre beside the card on landscape, just under it on portrait
    msg, colour = _status(pts is not None, leg is not None, counter, goal)
    status_y = card_bottom + 36 * s if portrait else 24 * s + 19 * s
    status_x = w / 2 if portrait else (24 * s + 380 * s + w) / 2
    pill(frame, msg, status_x, status_y, 17 * s, WHITE, dot=colour)

    if knee_angles is not None:
        readings = "  ·  ".join(
            f"{side.title()} {angle:.0f}°" if angle is not None else f"{side.title()} --"
            for side, angle in knee_angles.items()
        )
        pill(frame, f"Raw angles · {readings}", status_x, status_y + 32 * s, 17 * s, WHITE)

    if biomechanics is not None:
        labels = {"hip_left": "Hip bend L", "hip_right": "R",
                  "torso_lean_2d": "Torso lean (2D)", "knee_gap": "Knee difference"}
        values = {
            key: f"{labels[key]} {angle:.0f}°" if angle is not None else f"{labels[key]} --"
            for key, angle in biomechanics.items()
        }
        pill(frame, f"{values['hip_left']}  ·  {values['hip_right']}",
             status_x, status_y + 64 * s, 17 * s, WHITE)
        pill(frame, f"{values['torso_lean_2d']}  ·  {values['knee_gap']}",
             status_x, status_y + 96 * s, 17 * s, WHITE)

    pill(frame, f"{fps:.0f} fps  ·  q quit  ·  r reset", w - 24 * s, h - 40 * s, 13 * s,
         MUTED, align="right")
    return frame


def finished_banner(frame, reps: int) -> None:
    h, w = frame.shape[:2]
    s = min(w, h) / (560 if h > w else 720)
    pill(frame, f"Video finished · {reps} squats · press any key", w / 2, h / 2, 20 * s, WHITE, dot=GREEN)
