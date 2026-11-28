"""Unit tests — covers all 5 precision/click fixes + existing gesture logic."""

from dataclasses import dataclass
import unittest

from config import Settings
from filters import OneEuroFilter2D
from gestures import (
    ClutchController,
    PinchController,
    ScrollController,
    TwoHandController,
    classify_hand_pose,
    pinch_ratio,
)


@dataclass
class Pt:
    x: float
    y: float
    z: float = 0.0


def make_hand(ox: float = 0.5, oy: float = 0.5,
              ext: tuple = (True, True, True, True),
              pinch: bool = False) -> list:
    lm = [Pt(ox, oy) for _ in range(21)]
    lm[0]  = Pt(ox, oy + 0.13)
    lm[5]  = Pt(ox - 0.04, oy)
    lm[9]  = Pt(ox,        oy)
    lm[13] = Pt(ox + 0.03, oy)
    lm[17] = Pt(ox + 0.06, oy)
    lm[1]  = Pt(ox - 0.03, oy + 0.08)
    lm[2]  = Pt(ox - 0.05, oy + 0.04)
    lm[3]  = Pt(ox - 0.06, oy + 0.01)
    lm[4]  = Pt(ox - 0.08, oy - 0.02)
    for idx, (mcp_i, pip_i, dip_i, tip_i, dx) in enumerate(
        [(5,6,7,8,-0.04),(9,10,11,12,0.00),(13,14,15,16,0.03),(17,18,19,20,0.06)]
    ):
        if ext[idx]:
            lm[pip_i] = Pt(ox + dx, oy - 0.05)
            lm[dip_i] = Pt(ox + dx, oy - 0.09)
            lm[tip_i] = Pt(ox + dx, oy - 0.14)
        else:
            lm[pip_i] = Pt(ox + dx, oy - 0.02)
            lm[dip_i] = Pt(ox + dx, oy + 0.02)
            lm[tip_i] = Pt(ox + dx, oy + 0.05)
    if pinch:
        lm[4] = Pt(lm[8].x + 0.004, lm[8].y + 0.004)
    return lm


def pinch_thumb(hand: list) -> list:
    hand[4] = Pt(hand[8].x + 0.004, hand[8].y + 0.004)
    return hand


class TestFilters(unittest.TestCase):
    def test_smooth_and_reset(self):
        f = OneEuroFilter2D(0.7, 14.0)
        x1, _ = f(0.50, 0.50, 1.00)
        x2, _ = f(0.51, 0.50, 1.03)
        self.assertAlmostEqual(x1, 0.50, places=5)
        self.assertTrue(0.50 < x2 < 0.51)
        f.reset()
        x3, _ = f(0.80, 0.20, 2.00)
        self.assertAlmostEqual(x3, 0.80, places=5)

    def test_low_cutoff_gives_more_smoothing_at_low_speed(self):
        """Lower min_cutoff should produce smaller step at same slow movement."""
        from filters import OneEuroFilter
        f_smooth = OneEuroFilter(min_cutoff=0.7, beta=14.0)
        f_coarse = OneEuroFilter(min_cutoff=1.5, beta=14.0)
        # Feed identical slow movement
        f_smooth(0.50, 1.0); f_coarse(0.50, 1.0)
        s2 = f_smooth(0.51, 1.03)
        c2 = f_coarse(0.51, 1.03)
        self.assertLess(s2, c2, "Lower cutoff should produce less step at slow speed")


class TestPoseClassification(unittest.TestCase):
    def test_all_poses(self):
        self.assertEqual(classify_hand_pose(make_hand(ext=(True,  True,  True,  True))),  "OPEN")
        self.assertEqual(classify_hand_pose(make_hand(ext=(False, False, False, False))), "FIST")
        self.assertEqual(classify_hand_pose(make_hand(ext=(True,  True,  False, False))), "PEACE")
        self.assertEqual(classify_hand_pose(make_hand(ext=(True,  False, False, False))), "POINT")


class TestPinchPrecisionFixes(unittest.TestCase):
    def setUp(self):
        self.s = Settings()

    def _pc(self):
        return PinchController(self.s)

    # ── Fix ①: click_xy carries exact anchor coords ──────────────────────────
    def test_click_returns_exact_anchor_coords(self):
        pc = self._pc()
        anchor = (640, 400)
        pc.update(0.20, "POINT", anchor, 1.00, cursor_velocity=0.0)   # pinch start
        # Release after min_tap_sec
        out = pc.update(0.45, "POINT", (650, 410), 1.08, cursor_velocity=0.0)
        self.assertEqual(out.event, "CLICK")
        self.assertIsNotNone(out.click_xy)
        # click_xy must be close to original anchor, NOT the drifted (650,410)
        self.assertAlmostEqual(out.click_xy[0], anchor[0], delta=25)
        self.assertAlmostEqual(out.click_xy[1], anchor[1], delta=25)

    # ── Fix ②: cursor freezes to anchor during pre-drag ──────────────────────
    def test_cursor_frozen_at_anchor_during_hold(self):
        pc = self._pc()
        anchor = (500, 500)
        out = pc.update(0.20, "POINT", anchor, 1.00, cursor_velocity=0.0)
        self.assertTrue(out.freeze_cursor)
        self.assertIsNotNone(out.anchor_xy)
        self.assertEqual(out.anchor_xy, anchor)

    # ── Fix ③: min_pinch_tap_sec filters accidental brush contacts ────────────
    def test_too_brief_pinch_is_ignored(self):
        pc = self._pc()
        # Hold for only 20ms (< min_pinch_tap_sec = 50ms) → no click
        pc.update(0.20, "POINT", (500, 500), 1.000, cursor_velocity=0.0)
        out = pc.update(0.45, "POINT", (500, 500), 1.020, cursor_velocity=0.0)
        self.assertIsNone(out.event)

    # ── Fix ④: velocity gate defers pinch when cursor is swiping ─────────────
    def test_velocity_gate_defers_pinch(self):
        pc = self._pc()
        # Feed a pinch while cursor velocity is above gate
        out = pc.update(0.20, "POINT", (500, 500), 1.00,
                        cursor_velocity=self.s.pinch_velocity_gate + 0.10)
        # Pinch should NOT activate
        self.assertFalse(out.pinching)
        self.assertFalse(out.freeze_cursor)

    def test_velocity_gate_allows_pinch_when_slow(self):
        pc = self._pc()
        out = pc.update(0.20, "POINT", (500, 500), 1.00,
                        cursor_velocity=self.s.pinch_velocity_gate - 0.05)
        self.assertTrue(out.pinching)

    # ── Fix ⑤: drag uses wider release threshold ──────────────────────────────
    def test_drag_does_not_drop_at_click_threshold(self):
        pc = self._pc()
        # Activate drag
        pc.update(0.20, "POINT", (500, 500), 1.00, cursor_velocity=0.0)
        pc.update(0.20, "POINT", (500, 500), 1.16, cursor_velocity=0.0)   # DRAG_START
        # Release at pinch_off_ratio_click (0.36) — should NOT drop (drag threshold is 0.42)
        ratio_mid = (self.s.pinch_off_ratio_click + self.s.pinch_on_ratio) / 2 + 0.01
        out = pc.update(ratio_mid, "POINT", (600, 600), 1.30, cursor_velocity=0.0)
        self.assertNotEqual(out.event, "DROP")  # still dragging

    # ── Existing: drag and drop ───────────────────────────────────────────────
    def test_drag_start_and_drop(self):
        pc = self._pc()
        pc.update(0.20, "POINT", (500, 500), 2.00, cursor_velocity=0.0)
        out_drag = pc.update(0.20, "POINT", (510, 510), 2.20, cursor_velocity=0.0)
        self.assertEqual(out_drag.event, "DRAG_START")
        out_drop = pc.update(0.45, "POINT", (600, 600), 2.50, cursor_velocity=0.0)
        self.assertEqual(out_drop.event, "DROP")

    # ── Fist guard ───────────────────────────────────────────────────────────
    def test_fist_guard_during_pre_drag(self):
        pc = self._pc()
        pc.update(0.20, "POINT", (500, 500), 3.00, cursor_velocity=0.0)
        out = pc.update(0.20, "FIST",  (500, 500), 3.05, cursor_velocity=0.0)
        self.assertIsNone(out.event)
        self.assertFalse(out.pinching)

    def test_fist_guard_during_drag_fires_drop(self):
        pc = self._pc()
        pc.update(0.20, "POINT", (500, 500), 1.00, cursor_velocity=0.0)
        pc.update(0.20, "POINT", (500, 500), 1.16, cursor_velocity=0.0)   # DRAG_START
        out = pc.update(0.20, "FIST",  (500, 500), 1.30, cursor_velocity=0.0)
        self.assertEqual(out.event, "DROP")


class TestScrollController(unittest.TestCase):
    def setUp(self):
        self.sc = ScrollController(Settings())

    def test_not_active_for_non_peace(self):
        self.assertFalse(self.sc.update(make_hand(ext=(True,False,False,False)), "POINT").active)

    def test_scroll_up(self):
        self.sc.update(make_hand(oy=0.55, ext=(True,True,False,False)), "PEACE")
        out = self.sc.update(make_hand(oy=0.50, ext=(True,True,False,False)), "PEACE")
        self.assertTrue(out.active)
        self.assertGreater(out.ticks, 0)

    def test_scroll_down(self):
        self.sc.update(make_hand(oy=0.45, ext=(True,True,False,False)), "PEACE")
        out = self.sc.update(make_hand(oy=0.52, ext=(True,True,False,False)), "PEACE")
        self.assertLess(out.ticks, 0)


class TestClutchController(unittest.TestCase):
    def test_toggle_on_hold(self):
        cc = ClutchController(Settings())
        cc.update("FIST", 1.00); cc.update("FIST", 1.10)
        self.assertTrue(cc.update("FIST", 1.25))
        self.assertTrue(cc.locked)


class TestTwoHandController(unittest.TestCase):
    def setUp(self):
        self.th = TwoHandController(Settings())

    def test_open_palms_zoom_tab_in(self):
        h_l = make_hand(0.35, 0.5, ext=(True,True,True,True))
        h_r = make_hand(0.65, 0.5, ext=(True,True,True,True))
        self.th.update([h_l, h_r], 960, 540, 1.0)
        res = self.th.update([make_hand(0.25, 0.5, ext=(True,True,True,True)),
                              make_hand(0.75, 0.5, ext=(True,True,True,True))], 960, 540, 1.3)
        self.assertEqual(res.zoom_action, "ZOOM_IN")

    def test_open_palms_zoom_tab_out(self):
        self.th.update([make_hand(0.25, 0.5, ext=(True,True,True,True)),
                        make_hand(0.75, 0.5, ext=(True,True,True,True))], 960, 540, 1.0)
        res = self.th.update([make_hand(0.38, 0.5, ext=(True,True,True,True)),
                              make_hand(0.62, 0.5, ext=(True,True,True,True))], 960, 540, 1.3)
        self.assertEqual(res.zoom_action, "ZOOM_OUT")

    def test_two_pinches_zoom_page_in(self):
        self.th.update([make_hand(0.35, 0.5, pinch=True),
                        make_hand(0.65, 0.5, pinch=True)], 960, 540, 1.0)
        res = self.th.update([make_hand(0.25, 0.5, pinch=True),
                              make_hand(0.75, 0.5, pinch=True)], 960, 540, 1.3)
        self.assertEqual(res.zoom_action, "PAGE_ZOOM_IN")

    def test_two_pinches_zoom_page_out(self):
        self.th.update([make_hand(0.25, 0.5, pinch=True),
                        make_hand(0.75, 0.5, pinch=True)], 960, 540, 1.0)
        res = self.th.update([make_hand(0.38, 0.5, pinch=True),
                              make_hand(0.62, 0.5, pinch=True)], 960, 540, 1.3)
        self.assertEqual(res.zoom_action, "PAGE_ZOOM_OUT")

    def test_two_pinches_work_with_natural_finger_gap(self):
        def near_pinch_hand(ox):
            hand = make_hand(ox, 0.5)
            hand[4] = Pt(hand[8].x + 0.03, hand[8].y + 0.02)
            return hand

        left, right = near_pinch_hand(0.35), near_pinch_hand(0.65)
        ratio = pinch_ratio(left, 960, 540)
        self.assertGreater(ratio, self.th.s.pinch_on_ratio)
        self.assertLess(ratio, self.th.s.pinch_off_ratio_click)
        self.th.update([left, right], 960, 540, 1.0)
        res = self.th.update([near_pinch_hand(0.25), near_pinch_hand(0.75)],
                             960, 540, 1.3)
        self.assertEqual(res.zoom_action, "PAGE_ZOOM_IN")

    def test_media_right(self):
        f = pinch_thumb(make_hand(0.30, 0.5, ext=(False,False,False,False)))
        o = pinch_thumb(make_hand(0.60, 0.5, ext=(True,True,True,True)))
        self.th.update([f, o], 960, 540, 2.0)
        moved_open = pinch_thumb(make_hand(0.72, 0.5, ext=(True,True,True,True)))
        res = self.th.update([f, moved_open], 960, 540, 2.65)
        self.assertEqual(res.media_action, "RIGHT")

    def test_media_left(self):
        f = pinch_thumb(make_hand(0.70, 0.5, ext=(False,False,False,False)))
        o = pinch_thumb(make_hand(0.40, 0.5, ext=(True,True,True,True)))
        self.th.update([f, o], 960, 540, 2.0)
        moved_open = pinch_thumb(make_hand(0.28, 0.5, ext=(True,True,True,True)))
        res = self.th.update([f, moved_open],
                             960, 540, 2.65)
        self.assertEqual(res.media_action, "LEFT")

    def test_both_fist_space(self):
        f1 = pinch_thumb(make_hand(0.30, 0.5, ext=(False,False,False,False)))
        f2 = pinch_thumb(make_hand(0.70, 0.5, ext=(False,False,False,False)))
        self.assertLess(pinch_ratio(f1, 960, 540), self.th.s.pinch_off_ratio_click)
        self.assertLess(pinch_ratio(f2, 960, 540), self.th.s.pinch_off_ratio_click)
        self.th.update([f1, f2], 960, 540, 3.0)
        res = self.th.update([f1, f2], 960, 540, 3.2)
        self.assertEqual(res.media_action, "SPACE")


class TestPinchRatio(unittest.TestCase):
    def test_pinch_vs_open(self):
        s = Settings()
        self.assertLess(pinch_ratio(make_hand(pinch=True),  960, 540), s.pinch_on_ratio)
        self.assertGreater(pinch_ratio(make_hand(pinch=False), 960, 540), s.pinch_off_ratio_click)


if __name__ == "__main__":
    unittest.main(verbosity=2)
