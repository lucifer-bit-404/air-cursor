"""Configuration settings for Air Cursor — 15.6-inch Windows laptop."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    # ── Model & Camera ───────────────────────────────────────────────────────
    model_path: Path = BASE_DIR / "hand_landmarker.task"
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    max_empty_frames: int = 30
    window_title: str = 'Air Cursor Smart (15.6")'

    # ── Active Tracking Box ──────────────────────────────────────────────────
    margin_x: float = 0.26
    margin_top: float = 0.18
    margin_bottom: float = 0.26
    screen_edge_pad: int = 4

    # ── One-Euro Filter (normalized [0..1] coords) ───────────────────────────
    # LOW min_cutoff = more smoothing when hand is barely moving (precision aim)
    # HIGH beta = stays responsive when moving quickly across screen
    filter_min_cutoff: float = 0.7
    filter_beta: float = 14.0
    filter_d_cutoff: float = 1.0

    # Pixel deadzone — tiny sub-pixel jitter is swallowed so cursor looks "sticky"
    # when you're trying to hold still over a small target.
    cursor_deadzone_px: float = 3.5

    # ── Pinch Click & Drag ───────────────────────────────────────────────────
    # ON  threshold: ratio must drop BELOW this to start pinch
    pinch_on_ratio: float = 0.23
    # OFF threshold for CLICK release (wider = less accidental mid-pinch noise)
    pinch_off_ratio_click: float = 0.36
    # OFF threshold for DRAG release — even wider so you don't accidentally drop
    pinch_off_ratio_drag: float = 0.42

    # Minimum time thumb+index must stay close to count as an intentional tap.
    # Filters out accidental brush-past contacts (< 50 ms → ignored).
    min_pinch_tap_sec: float = 0.05

    # Time to hold pinch before drag starts (shorter = easier tab-drag)
    drag_hold_sec: float = 0.14

    # Cooldown prevents double-clicks on quick release
    click_cooldown_sec: float = 0.22

    # Pixel tolerance: anchor shifts only if hand drifts this far during pre-drag
    pinch_anchor_tolerance_px: float = 20.0

    # Velocity gate (normalized units/sec): if cursor is moving faster than this
    # when pinch is first detected, the pinch start is deferred until movement
    # slows — prevents "click-while-swiping" accidents.
    pinch_velocity_gate: float = 0.40

    # ── Fist Clutch / Lock ───────────────────────────────────────────────────
    fist_hold_sec: float = 0.20
    lock_cooldown_sec: float = 0.70

    # ── 1-Hand Scroll (Peace / V-sign) ───────────────────────────────────────
    scroll_deadzone_norm: float = 0.008
    scroll_velocity_gain: float = 55.0
    scroll_max_ticks: int = 12

    # ── 2-Hand Zoom (pinch and open-palm distance thresholds) ────────────────
    zoom_step_norm: float = 0.06
    zoom_cooldown_sec: float = 0.18

    # ── 2-Hand Media / Slides (1 Fist + 1 Open/Point) ───────────────────────
    media_swipe_norm: float = 0.10
    media_swipe_cooldown_sec: float = 0.55
    volume_step_norm: float = 0.06
    volume_cooldown_sec: float = 0.18
    both_fist_hold_sec: float = 0.15
    play_pause_cooldown_sec: float = 1.00

    # ── MediaPipe Detection ──────────────────────────────────────────────────
    min_detection_confidence: float = 0.30
    min_tracking_confidence: float = 0.30
