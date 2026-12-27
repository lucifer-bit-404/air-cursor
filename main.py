"""Air Cursor — MediaPipe Tasks HandLandmarker (15.6-inch Windows laptop)."""

from pathlib import Path
import sys
import time
import collections
import argparse
import threading
from typing import Deque, Optional, Tuple

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import ctypes
import tkinter as tk
from tkinter import ttk
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pyautogui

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

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

HAND_CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
)

CANVAS_COLORS = [
    ("CYAN",    (255, 255,   0)),
    ("GREEN",   (  0, 220, 100)),
    ("YELLOW",  (  0, 230, 255)),
    ("MAGENTA", (255,   0, 255)),
    ("WHITE",   (255, 255, 255)),
]


# ─── Windows raw scroll ───────────────────────────────────────────────────────

def _raw_scroll(ticks: int) -> None:
    """Direct WM_MOUSEWHEEL — 1 tick = 1 standard notch (120 WHEEL_DELTA units)."""
    ctypes.windll.user32.mouse_event(0x0800, 0, 0, ctypes.c_long(ticks * 120), 0)


# ─── CLAHE low-light enhancement ─────────────────────────────────────────────

_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

def enhance_frame(frame: np.ndarray) -> np.ndarray:
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        if float(l.mean()) < 90:
            l = _clahe.apply(l)
            frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    except Exception:
        pass
    return frame


# ─── Cursor velocity tracker ──────────────────────────────────────────────────

class VelocityTracker:
    def __init__(self, window: int = 5) -> None:
        self._xs: Deque[Tuple[float, float]] = collections.deque(maxlen=window)

    def update(self, nx: float, ny: float, t: float) -> float:
        if self._xs:
            px, py = self._xs[-1][0], self._xs[-1][1]
            pt = self._xs[-1][2] if len(self._xs[0]) > 2 else t
        self._xs.append((nx, ny, t))
        if len(self._xs) < 2:
            return 0.0
        (x0, y0, t0), (x1, y1, t1) = self._xs[0], self._xs[-1]
        dt = max(t1 - t0, 1e-4)
        return (abs(x1 - x0) + abs(y1 - y0)) / dt

    def reset(self) -> None:
        self._xs.clear()


# ─── Logging ──────────────────────────────────────────────────────────────────

class StatusLogger:
    def __init__(self) -> None:
        self._last_mode: Optional[str] = None

    def mode(self, label: str) -> None:
        if label != self._last_mode:
            self._last_mode = label
            print(f"[MODE]  {label}")

    @staticmethod
    def event(msg: str) -> None:
        print(f"[EVENT] {msg}")


# ─── Threaded Camera Frame Grabber ───────────────────────────────────────────

class FrameGrabber:
    """Non-blocking background thread for capturing camera frames continuously."""
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.frame: Optional[np.ndarray] = None
        self.ok = False
        self.frame_id = 0
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.ok = ok
                    self.frame_id += 1
            else:
                time.sleep(0.005)

    def read(self) -> Tuple[bool, Optional[np.ndarray], int]:
        with self.lock:
            if self.frame is not None:
                return self.ok, self.frame.copy(), self.frame_id
            return False, None, 0

    def stop(self) -> None:
        self.running = False
        try:
            self.thread.join(timeout=1.0)
        except Exception:
            pass


# ─── Camera / Landmarker setup ────────────────────────────────────────────────

def open_camera(s: Settings) -> cv2.VideoCapture:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(s.camera_index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  s.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.frame_height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return cv2.VideoCapture(s.camera_index)


def create_landmarker(s: Settings) -> vision.HandLandmarker:
    if not s.model_path.is_file():
        raise FileNotFoundError(f"Model not found: {s.model_path}")
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(s.model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=s.min_detection_confidence,
        min_tracking_confidence=s.min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(opts)


# ─── Coordinate mapping ───────────────────────────────────────────────────────

def map_to_screen(x: float, y: float, s: Settings) -> Tuple[float, float]:
    span_x = max(1.0 - 2.0 * s.margin_x,              1e-4)
    span_y = max(1.0 - s.margin_top - s.margin_bottom, 1e-4)
    return (min(max((x - s.margin_x)   / span_x, 0.0), 1.0),
            min(max((y - s.margin_top) / span_y, 0.0), 1.0))


def norm_to_px(nx: float, ny: float, sw: int, sh: int, pad: int) -> Tuple[int, int]:
    return (max(pad, min(sw - 1 - pad, int(round(nx * (sw - 1))))),
            max(pad, min(sh - 1 - pad, int(round(ny * (sh - 1))))))


# ─── Drawing ──────────────────────────────────────────────────────────────────

def draw_skeleton(frame: np.ndarray, lm, w: int, h: int, color: Tuple) -> None:
    for s_i, e_i in HAND_CONNECTIONS:
        cv2.line(frame,
                 (int(lm[s_i].x * w), int(lm[s_i].y * h)),
                 (int(lm[e_i].x * w), int(lm[e_i].y * h)),
                 color, 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, s: Settings, mode: str, locked: bool,
             canvas_mode: bool, color_name: str, fps: float,
             vel: float, pose_dbg: str) -> None:
    h, w = frame.shape[:2]
    bx1, bx2 = int(s.margin_x * w), int((1 - s.margin_x) * w)
    by1, by2 = int(s.margin_top * h), int((1 - s.margin_bottom) * h)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2),
                  (60, 60, 230) if locked else (0, 200, 160), 1)

    cv2.rectangle(frame, (0, 0), (w, 46), (15, 15, 20), -1)
    status_col = (80, 90, 255) if locked else (0, 255, 230)
    canvas_tag = f" | Canvas:{color_name}" if canvas_mode else ""
    dbg_tag    = f"  [{pose_dbg}  v={vel:.2f}]" if pose_dbg else ""
    cv2.putText(frame, f"{mode}{canvas_tag}  {fps:.0f}fps{dbg_tag}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, h - 32), (w, h), (15, 15, 20), -1)
    cv2.putText(frame, "[c]Canvas  [x]Clear  [k]Color  [l]Lock  [d]Debug  [q]Quit",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)


def exec_two_hand(res, logger: StatusLogger) -> None:
    if res.zoom_action in ("PAGE_ZOOM_IN", "ZOOM_IN"):
        pyautogui.hotkey("ctrl", "=");  logger.event("Zoom In (ctrl+=)")
    elif res.zoom_action in ("PAGE_ZOOM_OUT", "ZOOM_OUT"):
        pyautogui.hotkey("ctrl", "-");  logger.event("Zoom Out (ctrl+-)")
    if res.media_action == "SPACE":
        pyautogui.press("space");       logger.event("Play/Pause")
    elif res.media_action == "LEFT":
        pyautogui.press("left");        logger.event("Seek -5s ◀")
    elif res.media_action == "RIGHT":
        pyautogui.press("right");       logger.event("Seek +5s ▶")
    elif res.media_action == "VOL_UP":
        pyautogui.press("volumeup");    logger.event("Vol Up 🔊")
    elif res.media_action == "VOL_DOWN":
        pyautogui.press("volumedown");  logger.event("Vol Down 🔉")


# ─── Floating Status Widget ───────────────────────────────────────────────────

class FloatingStatusWidget:
    def __init__(self, parent, toggle_callback):
        self.parent = parent
        self.toggle_callback = toggle_callback
        self.x = 0
        self.y = 0
        self._last_text = ""
        self._last_locked = None

        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.85)
        self.win.configure(bg="#1e1e1e")
        self.win.geometry("240x55+50+50")

        self.label = tk.Label(self.win, text="Air Cursor: IDLE\n(Double-click to open Panel)", fg="#00ffcc", bg="#1e1e1e", font=("Segoe UI", 9, "bold"), justify=tk.CENTER)
        self.label.pack(expand=True, fill=tk.BOTH, padx=6, pady=6)

        self.label.bind("<Button-1>", self.start_move)
        self.label.bind("<B1-Motion>", self.do_move)
        self.label.bind("<Double-Button-1>", lambda e: self.toggle_callback())

        self.win.bind("<Button-1>", self.start_move)
        self.win.bind("<B1-Motion>", self.do_move)
        self.win.bind("<Double-Button-1>", lambda e: self.toggle_callback())
        self.win.withdraw()

    def start_move(self, event):
        self.x = event.x
        self.y = event.y

    def do_move(self, event):
        deltax = event.x - self.x
        deltay = event.y - self.y
        x = self.win.winfo_x() + deltax
        y = self.win.winfo_y() + deltay
        self.win.geometry(f"+{x}+{y}")

    def update_text(self, text: str, locked: bool = False):
        if text != self._last_text or locked != self._last_locked:
            self._last_text = text
            self._last_locked = locked
            self.label.config(text=f"{text}\n(Double-click to open Panel)", fg="#ff5555" if locked else "#00ffcc")

    def show(self):
        try:
            self.win.deiconify()
        except Exception:
            pass

    def hide(self):
        try:
            self.win.withdraw()
        except Exception:
            pass

    def destroy(self):
        try:
            self.win.destroy()
        except Exception:
            pass


# ─── Main loop ────────────────────────────────────────────────────────────────

def run() -> int:
    s = Settings()
    logger   = StatusLogger()
    screen_w, screen_h = pyautogui.size()

    # ── Command-line arguments ────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Air Cursor AI Gesture Control")
    parser.add_argument("--debug", action="store_true", help="Show OpenCV camera preview and Tkinter control panel")
    args, unknown = parser.parse_known_args()
    debug_flag = args.debug

    # ── Initialize Tkinter Control Panel ─────────────────────────────────────
    root = tk.Tk()
    root.title("Air Cursor - Control Panel")
    root.geometry("360x440")
    root.minsize(320, 420)
    root.attributes("-topmost", True)

    show_preview_var = tk.BooleanVar(value=True)
    canvas_mode_var  = tk.BooleanVar(value=False)
    locked_var       = tk.BooleanVar(value=False)
    debug_mode_var   = tk.BooleanVar(value=False)
    status_var       = tk.StringVar(value="IDLE")

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    header_frame = ttk.Frame(root, padding=10)
    header_frame.pack(fill=tk.X)
    ttk.Label(header_frame, text="🖐️ Air Cursor Control Panel", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)

    status_frame = ttk.LabelFrame(root, text="Current Status", padding=10)
    status_frame.pack(fill=tk.X, padx=10, pady=5)
    status_lbl = ttk.Label(status_frame, textvariable=status_var, font=("Segoe UI", 10, "bold"), foreground="#007acc")
    status_lbl.pack(anchor=tk.W)

    controls_frame = ttk.LabelFrame(root, text="Display & Feature Controls", padding=10)
    controls_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    show_preview = True
    running_loop = True
    debug_mode = debug_flag
    canvas_mode = False
    cv_window_created = False

    def toggle_control_panel():
        if root.winfo_viewable():
            root.withdraw()
            logger.event("Control Panel hidden by user")
        else:
            root.deiconify()
            logger.event("Control Panel shown by user")

    floating_widget = FloatingStatusWidget(root, toggle_control_panel)

    if not debug_flag:
        # Truly 100% zero-window background mode
        root.withdraw()
        show_preview = False
        show_preview_var.set(False)
        floating_widget.hide()
        print("[INFO] Air Cursor running in 100% background mode (zero windows). Use python main.py --debug for preview & control panel.")
    else:
        # Debug mode
        root.deiconify()
        show_preview = True
        show_preview_var.set(True)
        debug_mode_var.set(True)
        debug_mode = True
        floating_widget.hide()
        print("[INFO] Air Cursor running in Debug mode with camera preview & Control Panel.")

    def apply_lock_state(state: bool):
        nonlocal prev_canvas_pt, last_sent_xy
        clutch_ctrl.locked = state
        clutch_ctrl.reset_hold()
        cursor_filter.reset()
        scroll_ctrl.reset()
        vel_tracker.reset()
        prev_canvas_pt = None
        last_sent_xy = None
        if pinch_ctrl.reset() == "DROP":
            pyautogui.mouseUp()
        two_hand_ctrl.reset()
        logger.event("LOCKED 🔒" if clutch_ctrl.locked else "UNLOCKED 🔓")

    def on_toggle_preview():
        nonlocal show_preview, cv_window_created
        show_preview = show_preview_var.get()
        if not show_preview:
            try:
                cv2.destroyWindow(s.window_title)
            except Exception:
                pass
            cv_window_created = False
            floating_widget.show()
            logger.event("Camera Preview HIDDEN (Floating Indicator active)")
        else:
            floating_widget.hide()
            logger.event("Camera Preview SHOWN")

    def on_toggle_canvas():
        nonlocal canvas_mode, prev_canvas_pt
        canvas_mode = canvas_mode_var.get()
        prev_canvas_pt = None
        if pinch_ctrl.reset() == "DROP": pyautogui.mouseUp()
        logger.event(f"Canvas {'ON' if canvas_mode else 'OFF'}")

    def on_toggle_lock():
        apply_lock_state(locked_var.get())

    def on_toggle_debug():
        nonlocal debug_mode
        debug_mode = debug_mode_var.get()
        logger.event(f"Debug {'ON' if debug_mode else 'OFF'}")

    preview_chk = ttk.Checkbutton(controls_frame, text="Show Camera Preview Window", variable=show_preview_var, command=on_toggle_preview)
    preview_chk.pack(anchor=tk.W, pady=3)

    canvas_chk = ttk.Checkbutton(controls_frame, text="Air Canvas Mode [c]", variable=canvas_mode_var, command=on_toggle_canvas)
    canvas_chk.pack(anchor=tk.W, pady=3)

    lock_chk = ttk.Checkbutton(controls_frame, text="Lock Cursor (Fist) [l]", variable=locked_var, command=on_toggle_lock)
    lock_chk.pack(anchor=tk.W, pady=3)

    debug_chk = ttk.Checkbutton(controls_frame, text="Debug Overlay [d]", variable=debug_mode_var, command=on_toggle_debug)
    debug_chk.pack(anchor=tk.W, pady=3)

    # ── Window Size Controls ──────────────────────────────────────────────────
    size_frame = ttk.LabelFrame(controls_frame, text="Window Size Controls", padding=6)
    size_frame.pack(fill=tk.X, pady=6)

    def resize_panel(w: int, h: int):
        root.geometry(f"{w}x{h}")

    panel_size_btn_frame = ttk.Frame(size_frame)
    panel_size_btn_frame.pack(fill=tk.X, pady=2)
    ttk.Label(panel_size_btn_frame, text="Panel Size:").pack(side=tk.LEFT, padx=4)
    ttk.Button(panel_size_btn_frame, text="Small", width=6, command=lambda: resize_panel(340, 420)).pack(side=tk.LEFT, padx=2)
    ttk.Button(panel_size_btn_frame, text="Med", width=6, command=lambda: resize_panel(380, 480)).pack(side=tk.LEFT, padx=2)
    ttk.Button(panel_size_btn_frame, text="Large", width=6, command=lambda: resize_panel(440, 540)).pack(side=tk.LEFT, padx=2)

    def resize_opencv(w: int, h: int):
        if show_preview:
            try:
                cv2.resizeWindow(s.window_title, w, h)
            except Exception:
                pass

    cv_size_btn_frame = ttk.Frame(size_frame)
    cv_size_btn_frame.pack(fill=tk.X, pady=2)
    ttk.Label(cv_size_btn_frame, text="Preview Size:").pack(side=tk.LEFT, padx=4)
    ttk.Button(cv_size_btn_frame, text="640x360", width=8, command=lambda: resize_opencv(640, 360)).pack(side=tk.LEFT, padx=2)
    ttk.Button(cv_size_btn_frame, text="960x540", width=8, command=lambda: resize_opencv(960, 540)).pack(side=tk.LEFT, padx=2)
    ttk.Button(cv_size_btn_frame, text="1280x720", width=8, command=lambda: resize_opencv(1280, 720)).pack(side=tk.LEFT, padx=2)

    actions_frame = ttk.Frame(root, padding=10)
    actions_frame.pack(fill=tk.X, padx=5)

    def on_quit():
        nonlocal running_loop
        running_loop = False

    quit_btn = ttk.Button(actions_frame, text="Quit Air Cursor [q]", command=on_quit)
    quit_btn.pack(fill=tk.X, pady=2)

    root.protocol("WM_DELETE_WINDOW", on_quit)

    try:
        landmarker = create_landmarker(s)
    except Exception as exc:
        print(f"[ERROR] HandLandmarker load failed: {exc}")
        root.destroy()
        return 1

    cap = open_camera(s)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera privacy permissions.")
        landmarker.close()
        root.destroy()
        return 1

    # Non-blocking threaded camera grabber
    frame_grabber = FrameGrabber(cap)

    cursor_filter = OneEuroFilter2D(s.filter_min_cutoff, s.filter_beta, s.filter_d_cutoff)
    pinch_ctrl    = PinchController(s)
    scroll_ctrl   = ScrollController(s)
    clutch_ctrl   = ClutchController(s)
    two_hand_ctrl = TwoHandController(s)
    vel_tracker   = VelocityTracker(window=5)

    canvas: Optional[np.ndarray] = None
    color_idx     = 0
    prev_canvas_pt: Optional[Tuple[int, int]] = None
    last_sent_xy: Optional[Tuple[int, int]] = None

    start_mono = time.monotonic()
    last_ts_ms = -1
    fps = 0.0;  prev_fps_t = start_mono
    empty_frames = 0
    cur_vel = 0.0
    mode_text = "IDLE"

    # Caching variables for optimized UI updates
    last_status = ""
    last_canvas_mode = None
    last_locked = None
    last_debug_mode = None

    last_processed_frame_id = -1

    print(
        f"[READY] {screen_w}×{screen_h}  |  "
        "POINT=Move  PEACE=Scroll  PINCH=Click(exact pos)  PINCH-HOLD=Drag  FIST=Lock  |  "
        "2H: PinchPinch=Page Zoom  OpenOpen=Tab Zoom  FistOpen=Media  FistFist=Space"
    )

    try:
        while running_loop:
            try:
                root.update()
            except Exception:
                break

            if not root.winfo_exists():
                break

            # Optimized UI sync (only update when values change)
            if mode_text != last_status:
                status_var.set(mode_text)
                last_status = mode_text
            if canvas_mode != last_canvas_mode:
                canvas_mode_var.set(canvas_mode)
                last_canvas_mode = canvas_mode
            if clutch_ctrl.locked != last_locked:
                locked_var.set(clutch_ctrl.locked)
                last_locked = clutch_ctrl.locked
            if debug_mode != last_debug_mode:
                debug_mode_var.set(debug_mode)
                last_debug_mode = debug_mode

            ok, frame, frame_id = frame_grabber.read()
            if not ok or frame is None or frame.size == 0:
                empty_frames += 1
                if empty_frames >= s.max_empty_frames:
                    print("[ERROR] Webcam disconnected or stopped responding.")
                    break
                time.sleep(0.010)
                continue

            # Skip duplicate processing if no new frame was captured by the thread
            if frame_id == last_processed_frame_id:
                time.sleep(0.003)
                continue
            last_processed_frame_id = frame_id
            empty_frames = 0

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            # ── Fast Inference Downscaling (640x360) ───────────────────────
            small_frame = cv2.resize(frame, (640, 360))
            small_frame = enhance_frame(small_frame)

            if canvas is None or canvas.shape[:2] != (h, w):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

            now = time.monotonic()
            dt  = max(now - prev_fps_t, 1e-4)
            fps = 0.92 * fps + 0.08 / dt if fps > 0 else 1.0 / dt
            prev_fps_t = now

            ts_ms  = max(last_ts_ms + 1, int((now - start_mono) * 1000))
            last_ts_ms = ts_ms
            rgb    = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, ts_ms)
            hands  = result.hand_landmarks if result.hand_landmarks else []

            skel_col = (60, 60, 230) if clutch_ctrl.locked else (0, 220, 110)
            if show_preview:
                for lm in hands:
                    draw_skeleton(frame, lm, w, h, skel_col)

            mode_text = "LOCKED 🔒" if clutch_ctrl.locked else "IDLE"
            pose_dbg  = ""

            # ── Fist Clutch (1-hand only) ──────────────────────────────────
            if len(hands) == 1:
                pose_s = classify_hand_pose(hands[0])
                if debug_mode: pose_dbg = pose_s
                if clutch_ctrl.update(pose_s, now):
                    apply_lock_state(not clutch_ctrl.locked)
            else:
                clutch_ctrl.reset_hold()

            if clutch_ctrl.locked:
                mode_text = "LOCKED 🔒 (Fist to Unlock)"

            elif len(hands) >= 2:
                # ── 2-Hand Mode ───────────────────────────────────────────
                if debug_mode:
                    pose_dbg = f"{classify_hand_pose(hands[0])}+{classify_hand_pose(hands[1])}"
                if pinch_ctrl.reset() == "DROP": pyautogui.mouseUp()
                scroll_ctrl.reset(); cursor_filter.reset(); vel_tracker.reset()
                prev_canvas_pt = None

                res2 = two_hand_ctrl.update(hands, w, h, now)
                mode_text = res2.mode_label
                if res2.line_pts and show_preview:
                    cv2.line(frame, res2.line_pts[0], res2.line_pts[1], (0, 255, 255), 2, cv2.LINE_AA)
                exec_two_hand(res2, logger)

            elif len(hands) == 1:
                # ── 1-Hand Mode ───────────────────────────────────────────
                two_hand_ctrl.reset()
                lm   = hands[0]
                pose = classify_hand_pose(lm)
                if debug_mode: pose_dbg = pose

                index_lm = lm[8];  thumb_lm = lm[4]
                ix, iy   = int(index_lm.x * w), int(index_lm.y * h)
                tx, ty   = int(thumb_lm.x * w), int(thumb_lm.y * h)

                # Filtered cursor
                nx, ny       = map_to_screen(index_lm.x, index_lm.y, s)
                sx, sy       = cursor_filter(nx, ny, now)
                target_xy    = norm_to_px(sx, sy, screen_w, screen_h, s.screen_edge_pad)
                cur_vel      = vel_tracker.update(sx, sy, now)

                # ── Scroll (Peace) ─────────────────────────────────────────
                scroll_out = scroll_ctrl.update(lm, pose)
                if scroll_out.active:
                    pinch_ctrl.reset()
                    if scroll_out.ticks != 0:
                        _raw_scroll(scroll_out.ticks)
                    mode_text = scroll_out.mode_label
                    if show_preview:
                        cv2.circle(frame, (ix, iy), 8, (100, 255, 100), -1)
                        cv2.circle(frame, (int(lm[12].x * w), int(lm[12].y * h)), 8, (100, 255, 100), -1)

                # ── Pinch / Drag / Click ───────────────────────────────────
                else:
                    scroll_ctrl.reset()
                    ratio     = pinch_ratio(lm, w, h)
                    pinch_out = pinch_ctrl.update(
                        ratio, pose, target_xy, now,
                        cursor_velocity=cur_vel,
                        canvas_mode=canvas_mode,
                    )

                    if canvas_mode:
                        _, draw_bgr = CANVAS_COLORS[color_idx]
                        pen_down = pose == "POINT" or pinch_out.pinching
                        if pen_down and pose != "FIST":
                            if prev_canvas_pt:
                                cv2.line(canvas, prev_canvas_pt, (ix, iy), draw_bgr, 4, cv2.LINE_AA)
                            prev_canvas_pt = (ix, iy)
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 7, draw_bgr, -1)
                            mode_text = "CANVAS DRAW ✏"
                        else:
                            prev_canvas_pt = None
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 8, draw_bgr, 2)
                            mode_text = "CANVAS HOVER"
                    else:
                        prev_canvas_pt = None

                        # ── Move cursor ────────────────────────────────────
                        if pinch_out.freeze_cursor and pinch_out.anchor_xy:
                            move_xy = pinch_out.anchor_xy
                        else:
                            move_xy = target_xy

                        if pose != "FIST":
                            if (last_sent_xy is None
                                    or abs(move_xy[0] - last_sent_xy[0]) >= s.cursor_deadzone_px
                                    or abs(move_xy[1] - last_sent_xy[1]) >= s.cursor_deadzone_px):
                                pyautogui.moveTo(move_xy[0], move_xy[1])
                                last_sent_xy = move_xy

                        # ── Pinch events ───────────────────────────────────
                        if pinch_out.event == "DRAG_START":
                            pyautogui.mouseDown()
                            logger.event("🖱 Drag START")

                        elif pinch_out.event == "DROP":
                            pyautogui.mouseUp()
                            logger.event("🖱 Drop")

                        elif pinch_out.event == "CLICK":
                            if pinch_out.click_xy:
                                cx, cy = pinch_out.click_xy
                                pyautogui.click(cx, cy)
                                logger.event(f"🖱 Click @ ({cx},{cy})")
                            else:
                                pyautogui.click()
                                logger.event("🖱 Click")

                        # ── Mode text & Visual feedback ────────────────────
                        if pinch_out.dragging:
                            mode_text = "DRAGGING 🖐 (Release to drop)"
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 10, (0, 80, 255), -1)
                                cv2.line(frame, (tx, ty), (ix, iy), (0, 100, 255), 2, cv2.LINE_AA)

                        elif pinch_out.pinching:
                            pct = pinch_out.charge_pct
                            mode_text = f"PINCH HOLD {pct}%  →  Drag"
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 10, (0, 200, 255), 2)
                                angle = int(360 * pct / 100)
                                cv2.ellipse(frame, (ix, iy), (22, 22), -90, 0, angle,
                                            (0, 200, 255), 3, cv2.LINE_AA)
                                if pinch_out.anchor_xy:
                                    span_x = max(1.0 - 2.0 * s.margin_x, 1e-4)
                                    span_y = max(1.0 - s.margin_top - s.margin_bottom, 1e-4)
                                    ax_norm = pinch_out.anchor_xy[0] / max(screen_w - 1, 1)
                                    ay_norm = pinch_out.anchor_xy[1] / max(screen_h - 1, 1)
                                    ax_f = int((ax_norm * span_x + s.margin_x) * w)
                                    ay_f = int((ay_norm * span_y + s.margin_top) * h)
                                    cv2.drawMarker(frame, (ax_f, ay_f), (0, 255, 180),
                                                   cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

                        elif cur_vel > s.pinch_velocity_gate:
                            mode_text = "MOVING (slow down to click)"
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 8, (60, 180, 255), 2)
                        else:
                            mode_text = "MOVE 👆  (ready to click)"
                            if show_preview:
                                cv2.circle(frame, (ix, iy), 8, (0, 255, 230), -1)

                        if show_preview:
                            cv2.circle(frame, (tx, ty), 6, (255, 140, 0), -1)

            else:
                two_hand_ctrl.reset(); scroll_ctrl.reset()
                vel_tracker.reset();   prev_canvas_pt = None; last_sent_xy = None
                if pinch_ctrl.reset() == "DROP": pyautogui.mouseUp()
                mode_text = "NO HAND DETECTED"

            logger.mode(mode_text)

            # Update floating widget if preview is hidden and widget is active
            if not show_preview:
                floating_widget.update_text(mode_text, locked=clutch_ctrl.locked)

            # ── Canvas overlay & HUD ───────────────────────────────────────
            if show_preview:
                if not cv_window_created:
                    cv2.namedWindow(s.window_title, cv2.WINDOW_NORMAL)
                    cv_window_created = True

                if canvas_mode and canvas is not None:
                    mask = canvas.any(axis=2)
                    frame[mask] = cv2.addWeighted(frame, 0.20, canvas, 0.80, 0)[mask]

                draw_hud(frame, s, mode_text, clutch_ctrl.locked, canvas_mode,
                         CANVAS_COLORS[color_idx][0], fps,
                         cur_vel if debug_mode else 0.0,
                         pose_dbg if debug_mode else "")
                cv2.imshow(s.window_title, frame)

                # ── Keyboard shortcuts ─────────────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    canvas_mode = not canvas_mode;  prev_canvas_pt = None
                    if pinch_ctrl.reset() == "DROP": pyautogui.mouseUp()
                    logger.event(f"Canvas {'ON' if canvas_mode else 'OFF'}")
                elif key == ord("x"):
                    canvas = np.zeros((h, w, 3), dtype=np.uint8);  prev_canvas_pt = None
                    logger.event("Canvas cleared")
                elif key == ord("k"):
                    color_idx = (color_idx + 1) % len(CANVAS_COLORS)
                    logger.event(f"Canvas color → {CANVAS_COLORS[color_idx][0]}")
                elif key == ord("l"):
                    apply_lock_state(not clutch_ctrl.locked)
                elif key == ord("d"):
                    debug_mode = not debug_mode
                    logger.event(f"Debug {'ON' if debug_mode else 'OFF'}")

                if cv2.getWindowProperty(s.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    show_preview = False
                    show_preview_var.set(False)
                    cv_window_created = False
                    try:
                        cv2.destroyWindow(s.window_title)
                    except Exception:
                        pass
                    floating_widget.show()

    except pyautogui.FailSafeException:
        print("[INFO] FailSafe triggered. Exiting.")
    except KeyboardInterrupt:
        print("[INFO] Interrupted.")
    finally:
        frame_grabber.stop()
        if pinch_ctrl.pinching:
            try: pyautogui.mouseUp()
            except Exception: pass
        landmarker.close();  cap.release();  cv2.destroyAllWindows()
        try:
            floating_widget.destroy()
            root.destroy()
        except Exception:
            pass
        print("[EXIT] Cleaned up: webcam, landmarker, mouse state, UI.")

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
