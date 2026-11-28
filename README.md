# Air Cursor

Control your Windows laptop's mouse with hand gestures using only your webcam — no mouse or touchpad needed.
Built with Python, OpenCV and MediaPipe's Hand Landmarker.

## Features
- Smooth cursor movement using a One-Euro filter (steady when slow, responsive when fast)
- Pinch to click, hold the pinch to drag and drop
- Fist to lock / unlock the cursor
- Peace (V) sign to scroll
- Two-hand gestures for zoom, seek, volume and play/pause
- Air canvas mode: draw on the camera preview with your hand
- Automatic low-light enhancement for the webcam feed

## Gestures

**One hand**

| Gesture | Action |
|---------|--------|
| Point / normal hand | Move the cursor |
| Pinch (thumb + index) quick tap | Left click |
| Pinch and hold (~0.14 s) | Drag and drop |
| Peace sign (index + middle up), move hand up/down | Scroll up / down |
| Fist, hold (~0.2 s) | Lock / unlock the cursor |

**Two hands**

| Gesture | Action |
|---------|--------|
| Both hands pinching, move apart / together | Page zoom in / out |
| Both hands open, move apart / together | Browser zoom in / out |
| One fist + one open hand, move sideways | Seek -5s / +5s |
| One fist + one open hand, move up / down | Volume up / down |
| Both fists | Play / pause (Space) |

## Keyboard shortcuts (in the camera window)

| Key | Action |
|-----|--------|
| `q` or `Esc` | Quit |
| `l` | Lock / unlock |
| `c` | Canvas mode on / off |
| `x` | Clear canvas |
| `k` | Change canvas color |
| `d` | Debug mode on / off |

## Setup

Requirements: Windows, a webcam, Python 3.9+

```bash
git clone https://github.com/lucifer-bit-404/air-cursor.git
cd air-cursor
python -m venv venv
venv\Scripts\activate
pip install opencv-python mediapipe numpy pyautogui
python main.py
```

Keep `hand_landmarker.task` in the same folder as `main.py`.

Safety: PyAutoGUI fail-safe is on, so moving the real mouse to a screen corner stops the program.

## Run tests

```bash
python -m unittest test_gestures -v
```

## Project structure

| File | Purpose |
|------|---------|
| `main.py` | Camera loop, cursor control, canvas, on-screen display |
| `gestures.py` | Pinch, scroll, lock and two-hand gesture logic |
| `filters.py` | One-Euro smoothing filter |
| `config.py` | All tunable settings (sensitivity, thresholds, timings) |
| `test_gestures.py` | Unit tests |
| `hand_landmarker.task` | MediaPipe hand landmark model by Google |

## Author

Rohan Pradhan — [@lucifer-bit-404](https://github.com/lucifer-bit-404)
