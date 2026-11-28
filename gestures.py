"""
Gesture recognition and state machines for Air Cursor.

Gesture Map:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1-HAND:
  POINT / OTHER    → Move cursor (filtered, deadzoned)
  PEACE (✌)       → Scroll: hand up=↑  down=↓  (velocity per-frame)
  PINCH tap        → Left Click  (at exact frozen anchor position)
  PINCH hold 0.14s → Drag / Drop (wider release threshold = no accidental drops)
  FIST hold 0.2s   → Toggle Lock / Unlock

2-HAND:
  Both PINCH       → Webpage zoom in / out
  Both OPEN        → Browser tab zoom in / out (normalized distance)
  FIST + OPEN/POINT→ Left/Right seek ±5s  |  Up/Down volume
  Both FISTS       → Play / Pause (Space)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

from config import Settings

_FINGER_SPECS: Tuple[Tuple[int, int, int], ...] = (
    (8,  6,  5),
    (12, 10,  9),
    (16, 14, 13),
    (20, 18, 17),
)


# ─── Landmark helpers ─────────────────────────────────────────────────────────

def dist_pts(p1: Any, p2: Any, w: float = 1.0, h: float = 1.0) -> float:
    return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


def palm_scale(lm: Sequence[Any], w: float = 1.0, h: float = 1.0) -> float:
    return max(dist_pts(lm[0], lm[9], w, h), dist_pts(lm[5], lm[17], w, h), 0.05)


def _is_extended(lm: Sequence[Any], tip: int, pip: int, mcp: int) -> bool:
    w = lm[0]
    return (dist_pts(w, lm[tip]) > dist_pts(w, lm[pip]) * 1.10 and
            dist_pts(w, lm[tip]) > dist_pts(w, lm[mcp]) * 1.18)


def _is_curled(lm: Sequence[Any], tip: int, pip: int, mcp: int) -> bool:
    w = lm[0]
    return (dist_pts(w, lm[tip]) < dist_pts(w, lm[pip]) * 1.04 and
            dist_pts(w, lm[tip]) < dist_pts(w, lm[mcp]) * 1.28)


def classify_hand_pose(lm: Sequence[Any]) -> str:
    ext  = [_is_extended(lm, t, p, m) for t, p, m in _FINGER_SPECS]
    curl = [_is_curled(lm,   t, p, m) for t, p, m in _FINGER_SPECS]
    if all(curl):               return "FIST"
    if all(ext):                return "OPEN"
    if ext[0] and ext[1] and curl[2] and curl[3]:  return "PEACE"
    if ext[0] and curl[1] and curl[2] and curl[3]: return "POINT"
    return "OTHER"


def pinch_ratio(lm: Sequence[Any], w: float, h: float) -> float:
    return dist_pts(lm[4], lm[8], w, h) / palm_scale(lm, w, h)


# ─── 1-Hand: Scroll ──────────────────────────────────────────────────────────

@dataclass
class ScrollOutput:
    active: bool
    ticks: int
    mode_label: str


class ScrollController:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.prev_y: Optional[float] = None

    def reset(self) -> None:
        self.prev_y = None

    def update(self, lm: Sequence[Any], pose: str) -> ScrollOutput:
        if pose != "PEACE":
            self.reset()
            return ScrollOutput(False, 0, "")

        mid_y = 0.5 * (lm[8].y + lm[12].y)
        if self.prev_y is None:
            self.prev_y = mid_y
            return ScrollOutput(True, 0, "SCROLL READY ✌")

        dy = mid_y - self.prev_y
        self.prev_y = mid_y

        if abs(dy) < self.s.scroll_deadzone_norm:
            return ScrollOutput(True, 0, "SCROLL READY ✌")

        raw   = -dy * self.s.scroll_velocity_gain
        ticks = int(round(raw))
        ticks = max(-self.s.scroll_max_ticks, min(self.s.scroll_max_ticks, ticks))
        if ticks == 0:
            ticks = 1 if raw > 0 else -1

        direction = "UP ↑" if ticks > 0 else "DOWN ↓"
        return ScrollOutput(True, ticks, f"SCROLL {direction}")


# ─── 1-Hand: Pinch Click / Drag ──────────────────────────────────────────────

@dataclass
class PinchOutput:
    pinching: bool
    dragging: bool
    freeze_cursor: bool
    event: Optional[str] = None           # "CLICK" | "DRAG_START" | "DROP" | None
    # For CLICK: exact pixel coords to pass to pyautogui.click(x, y).
    # Using explicit coords ensures the click always lands at the frozen anchor,
    # not wherever the mouse happened to drift to.
    click_xy: Optional[Tuple[int, int]] = None
    anchor_xy: Optional[Tuple[int, int]] = None
    charge_pct: int = 0                   # 0-100, for drag charge-up arc visual


class PinchController:
    """
    Precision pinch state machine.

    Key correctness guarantees:
    ① Cursor is locked to anchor_xy for the ENTIRE pre-drag hold — no drift.
    ② Click event carries click_xy so caller does pyautogui.click(x, y) → atomic.
    ③ min_pinch_tap_sec filters out sub-50ms accidental brush contacts.
    ④ velocity_gate defers pinch start if cursor is still moving fast.
    ⑤ Separate pinch_off_ratio for CLICK vs DRAG — drag needs wider separation
       to prevent accidental drops.
    ⑥ Fist transition cancels any in-flight pinch without firing a stray click.
    """

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._state: str = "IDLE"       # IDLE | PINCH_HELD | DRAGGING
        self.pinch_start: float = 0.0
        self.last_click: float = 0.0
        self.anchor_xy: Optional[Tuple[int, int]] = None
        self._anchor_fx: float = 0.0
        self._anchor_fy: float = 0.0
        self.dragging: bool = False      # public flag for callers

    # ── Public ───────────────────────────────────────────────────────────────

    @property
    def pinching(self) -> bool:
        return self._state != "IDLE"

    def reset(self) -> Optional[str]:
        """Hard reset; returns 'DROP' if a live drag must be released."""
        was_dragging = self._state == "DRAGGING"
        self._state = "IDLE"
        self.dragging = False
        self.anchor_xy = None
        return "DROP" if was_dragging else None

    def update(
        self,
        ratio: float,
        pose: str,
        cursor_xy: Tuple[int, int],
        now: float,
        cursor_velocity: float = 0.0,   # normalized px/sec, used for velocity gate
        canvas_mode: bool = False,
    ) -> PinchOutput:

        # ── Fist guard ───────────────────────────────────────────────────────
        if pose == "FIST":
            if self._state == "DRAGGING":
                self._state = "IDLE"
                self.dragging = False
                self.anchor_xy = None
                return PinchOutput(False, False, False, event="DROP")
            if self._state == "PINCH_HELD":
                self._state = "IDLE"
                self.anchor_xy = None
            return PinchOutput(False, False, False)

        # ── Determine release threshold based on current state ────────────────
        if self._state == "DRAGGING":
            off_thresh = self.s.pinch_off_ratio_drag
        else:
            off_thresh = self.s.pinch_off_ratio_click

        on_thresh  = self.s.pinch_on_ratio if self._state == "IDLE" else off_thresh
        is_pinched = ratio < on_thresh

        # ════ IDLE → PINCH_HELD ══════════════════════════════════════════════
        if self._state == "IDLE":
            if not is_pinched:
                return PinchOutput(False, False, False)

            # Velocity gate: defer pinch if cursor is still swinging
            if cursor_velocity > self.s.pinch_velocity_gate:
                return PinchOutput(False, False, False)

            # Pinch just started — freeze cursor here
            self._state = "PINCH_HELD"
            self.pinch_start = now
            self.anchor_xy = cursor_xy
            self._anchor_fx = float(cursor_xy[0])
            self._anchor_fy = float(cursor_xy[1])
            return PinchOutput(True, False, True,
                               anchor_xy=self.anchor_xy, charge_pct=0)

        # ════ PINCH_HELD ═════════════════════════════════════════════════════
        if self._state == "PINCH_HELD":
            held = now - self.pinch_start

            if is_pinched:
                # Drift-resistant anchor: smoothly track large hand shifts only
                dx = abs(cursor_xy[0] - self._anchor_fx)
                dy = abs(cursor_xy[1] - self._anchor_fy)
                if dx > self.s.pinch_anchor_tolerance_px or dy > self.s.pinch_anchor_tolerance_px:
                    self._anchor_fx = self._anchor_fx * 0.88 + cursor_xy[0] * 0.12
                    self._anchor_fy = self._anchor_fy * 0.88 + cursor_xy[1] * 0.12
                    self.anchor_xy = (int(round(self._anchor_fx)),
                                      int(round(self._anchor_fy)))

                if not canvas_mode and held >= self.s.drag_hold_sec:
                    # Promote to DRAG
                    self._state = "DRAGGING"
                    self.dragging = True
                    self.anchor_xy = None
                    return PinchOutput(True, True, False, event="DRAG_START",
                                       charge_pct=100)

                charge = min(int(held / self.s.drag_hold_sec * 100), 99)
                return PinchOutput(True, False, True,
                                   anchor_xy=self.anchor_xy, charge_pct=charge)

            # Pinch released while in PINCH_HELD → possible CLICK
            snap_xy = self.anchor_xy
            self._state = "IDLE"
            self.anchor_xy = None

            if canvas_mode:
                return PinchOutput(False, False, False)

            if held < self.s.min_pinch_tap_sec:
                # Too brief — accidental brush, ignore
                return PinchOutput(False, False, False)

            if (now - self.last_click) >= self.s.click_cooldown_sec:
                self.last_click = now
                # Return click_xy so caller fires pyautogui.click(x, y)
                return PinchOutput(False, False, False,
                                   event="CLICK", click_xy=snap_xy)

            return PinchOutput(False, False, False)

        # ════ DRAGGING ═══════════════════════════════════════════════════════
        if self._state == "DRAGGING":
            if not is_pinched:
                self._state = "IDLE"
                self.dragging = False
                return PinchOutput(False, False, False, event="DROP")
            return PinchOutput(True, True, False, charge_pct=100)

        return PinchOutput(False, False, False)


# ─── 1-Hand: Fist Clutch / Lock ──────────────────────────────────────────────

class ClutchController:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.locked = False
        self.fist_since: Optional[float] = None
        self.toggled_this_hold = False
        self.last_toggle_time = 0.0

    def reset_hold(self) -> None:
        self.fist_since = None
        self.toggled_this_hold = False

    def update(self, pose: str, now: float) -> bool:
        if pose != "FIST":
            self.reset_hold()
            return False
        if self.fist_since is None:
            self.fist_since = now
            self.toggled_this_hold = False
            return False
        if (not self.toggled_this_hold
                and (now - self.fist_since) >= self.s.fist_hold_sec
                and (now - self.last_toggle_time) >= self.s.lock_cooldown_sec):
            self.locked = not self.locked
            self.toggled_this_hold = True
            self.last_toggle_time = now
            return True
        return False


# ─── 2-Hand: Zoom / Media ────────────────────────────────────────────────────

@dataclass
class TwoHandResult:
    mode_label: str
    zoom_action: Optional[str] = None
    scroll_delta: int = 0
    media_action: Optional[str] = None
    line_pts: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None


class TwoHandController:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.zoom_ref_norm: Optional[float] = None
        self.pinch_zoom_ref_norm: Optional[float] = None
        self.last_zoom_time = 0.0
        self.media_anchor: Optional[Tuple[float, float]] = None
        self.last_swipe_time = 0.0
        self.last_vol_time = 0.0
        self.both_fist_since: Optional[float] = None
        self.both_fist_fired = False
        self.last_space_time = 0.0

    def reset(self) -> None:
        self.zoom_ref_norm = None
        self.pinch_zoom_ref_norm = None
        self.media_anchor = None
        self.both_fist_since = None
        self.both_fist_fired = False

    def _reset_except(self, keep: str) -> None:
        if keep != "ZOOM":       self.zoom_ref_norm = None
        if keep != "PINCH_ZOOM": self.pinch_zoom_ref_norm = None
        if keep != "MEDIA":      self.media_anchor  = None
        if keep != "BFIST":
            self.both_fist_since = None
            self.both_fist_fired = False

    def update(self, hands: Sequence[Sequence[Any]], w: int, h: int, now: float) -> TwoHandResult:
        if len(hands) < 2:
            self.reset()
            return TwoHandResult("IDLE")

        h_sorted = sorted(hands[:2], key=lambda lm: lm[9].x)
        lm1, lm2 = h_sorted[0], h_sorted[1]
        p1 = (int(lm1[9].x * w), int(lm1[9].y * h))
        p2 = (int(lm2[9].x * w), int(lm2[9].y * h))
        pose1 = classify_hand_pose(lm1)
        pose2 = classify_hand_pose(lm2)

        # 1. Both pinched → webpage zoom, based on the distance between pinches.
        if (pose1 != "FIST" and pose2 != "FIST"
                and pinch_ratio(lm1, w, h) < self.s.pinch_off_ratio_click
                and pinch_ratio(lm2, w, h) < self.s.pinch_off_ratio_click):
            self._reset_except("PINCH_ZOOM")
            pinch1 = ((lm1[4].x + lm1[8].x) / 2, (lm1[4].y + lm1[8].y) / 2)
            pinch2 = ((lm2[4].x + lm2[8].x) / 2, (lm2[4].y + lm2[8].y) / 2)
            palm_size = (palm_scale(lm1, w, h) + palm_scale(lm2, w, h)) / 2
            pinch_gap = math.hypot((pinch2[0] - pinch1[0]) * w,
                                   (pinch2[1] - pinch1[1]) * h) / max(palm_size, 1e-4)
            if self.pinch_zoom_ref_norm is None:
                self.pinch_zoom_ref_norm = pinch_gap
                return TwoHandResult("2H PAGE ZOOM READY 🤏🤏", line_pts=(p1, p2))
            diff = pinch_gap - self.pinch_zoom_ref_norm
            if (now - self.last_zoom_time) >= self.s.zoom_cooldown_sec:
                if diff >= self.s.zoom_step_norm:
                    self.pinch_zoom_ref_norm = pinch_gap
                    self.last_zoom_time = now
                    return TwoHandResult("PAGE ZOOM IN 🔍+", zoom_action="PAGE_ZOOM_IN",
                                         line_pts=(p1, p2))
                if diff <= -self.s.zoom_step_norm:
                    self.pinch_zoom_ref_norm = pinch_gap
                    self.last_zoom_time = now
                    return TwoHandResult("PAGE ZOOM OUT 🔍-", zoom_action="PAGE_ZOOM_OUT",
                                         line_pts=(p1, p2))
            return TwoHandResult("2H PAGE ZOOM READY 🤏🤏", line_pts=(p1, p2))

        # 2. Both OPEN → browser tab zoom (normalized distance)
        if pose1 == "OPEN" and pose2 == "OPEN":
            self._reset_except("ZOOM")
            norm_gap = math.hypot(lm2[9].x - lm1[9].x, lm2[9].y - lm1[9].y)
            if self.zoom_ref_norm is None:
                self.zoom_ref_norm = norm_gap
                return TwoHandResult("2H TAB ZOOM READY 🤲🤲", line_pts=(p1, p2))
            diff = norm_gap - self.zoom_ref_norm
            if (now - self.last_zoom_time) >= self.s.zoom_cooldown_sec:
                if diff >= self.s.zoom_step_norm:
                    self.zoom_ref_norm = norm_gap
                    self.last_zoom_time = now
                    return TwoHandResult("ZOOM IN 🔍+", zoom_action="ZOOM_IN", line_pts=(p1, p2))
                if diff <= -self.s.zoom_step_norm:
                    self.zoom_ref_norm = norm_gap
                    self.last_zoom_time = now
                    return TwoHandResult("ZOOM OUT 🔍-", zoom_action="ZOOM_OUT", line_pts=(p1, p2))
            return TwoHandResult("2H TAB ZOOM READY 🤲🤲", line_pts=(p1, p2))

        # 3. 1 FIST + 1 OPEN/POINT → Media
        active_lm = None
        if pose1 == "FIST" and pose2 in ("OPEN", "POINT"):   active_lm = lm2
        elif pose2 == "FIST" and pose1 in ("OPEN", "POINT"): active_lm = lm1

        if active_lm is not None:
            self._reset_except("MEDIA")
            ax, ay = active_lm[9].x, active_lm[9].y
            if self.media_anchor is None:
                self.media_anchor = (ax, ay)
                return TwoHandResult("2H MEDIA READY ✊🖐", line_pts=(p1, p2))
            dx = ax - self.media_anchor[0]
            dy = ay - self.media_anchor[1]
            if abs(dx) >= abs(dy):
                if abs(dx) >= self.s.media_swipe_norm and (now - self.last_swipe_time) >= self.s.media_swipe_cooldown_sec:
                    self.last_swipe_time = now
                    self.media_anchor = (ax, ay)
                    action = "RIGHT" if dx > 0 else "LEFT"
                    label  = "SEEK +5s ▶" if action == "RIGHT" else "SEEK -5s ◀"
                    return TwoHandResult(f"2H {label}", media_action=action, line_pts=(p1, p2))
            else:
                if abs(dy) >= self.s.volume_step_norm and (now - self.last_vol_time) >= self.s.volume_cooldown_sec:
                    self.last_vol_time = now
                    self.media_anchor = (ax, ay)
                    action = "VOL_UP" if dy < 0 else "VOL_DOWN"
                    label  = "🔊 VOL UP" if action == "VOL_UP" else "🔉 VOL DOWN"
                    return TwoHandResult(f"2H {label}", media_action=action, line_pts=(p1, p2))
            return TwoHandResult("2H MEDIA READY ✊🖐", line_pts=(p1, p2))

        # 4. Both FISTS → Space
        if pose1 == "FIST" and pose2 == "FIST":
            self._reset_except("BFIST")
            if self.both_fist_since is None:
                self.both_fist_since = now
                self.both_fist_fired = False
            elif (not self.both_fist_fired
                  and (now - self.both_fist_since) >= self.s.both_fist_hold_sec
                  and (now - self.last_space_time)  >= self.s.play_pause_cooldown_sec):
                self.both_fist_fired = True
                self.last_space_time = now
                return TwoHandResult("2H PLAY/PAUSE ⏯", media_action="SPACE", line_pts=(p1, p2))
            return TwoHandResult("2H FIST HOLD ✊✊", line_pts=(p1, p2))

        self.reset()
        return TwoHandResult(f"2H — ({pose1}+{pose2})", line_pts=(p1, p2))
