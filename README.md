<div align="center">

# 🖐️ Air Cursor
### Touchless AI Mouse & Gesture Control System for Windows

*Control your Windows laptop's mouse and media using only your webcam and hand gestures — no mouse or touchpad required.*

[![Python](https://img.shields.io/badge/Python-3.9%252B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision-orange.svg)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 🌟 Overview

**Air Cursor** is an advanced, high-precision computer vision application built with Python, OpenCV, and Google MediaPipe. It translates real-time hand movements captured via your webcam into smooth cursor actions, clicks, drags, scrolls, zooms, and media shortcuts on Windows.

Designed with custom filters (One-Euro filter) and robust velocity gates, it eliminates jitter and accidental clicks, giving you a fluid air-mouse experience.

---

## ✨ Features

### 🖱️ Current Capabilities
- **Precision Cursor Movement:** Powered by the One-Euro smoothing filter (smooth when slow for precision aim, responsive when fast).
- **Pinch Actions:** Quick pinch for left click, hold for drag-and-drop.
- **Fist Clutch / Lock:** Lock or unlock cursor control instantly with a fist hold.
- **1-Hand Scrolling:** Use the Peace (V) sign and move your hand up/down to scroll.
- **2-Hand Gestures:**
  - Page & Browser Zoom (pinch / open palms spread)
  - Media Seek (-5s / +5s)
  - Volume Control
  - Play / Pause (Space)
- **Air Canvas Mode:** Draw directly on the camera feed with your hand.
- **Low-Light Enhancement:** Automatic CLAHE contrast enhancement for dim lighting.

### 🚀 Upcoming / Planned Features (Roadmap)
- **🎛️ Tkinter Control Panel / Settings Window:** A dedicated GUI control panel to adjust sensitivity, smoothing, thresholds, and camera selection on the fly.
- **👁️ Toggle Camera Preview (Show / Hide):** Option to toggle off the heavy camera debug window to save CPU/GPU and battery.
- **📌 Floating Status Indicator:** A lightweight, minimalist floating status widget or tray indicator showing current state (`IDLE`, `LOCKED 🔒`, `DRAGGING`) when the camera preview is hidden.
- **📖 Built-in User Manual & Onboarding:** An interactive in-app guide and user manual for new users to learn gestures instantly.

---

## 🖐️ Gesture Cheat Sheet

### One-Hand Gestures
| Gesture | Action |
|---------|--------|
| **Point / Open Hand** | Move the cursor |
| **Quick Pinch** (Thumb + Index) | Left click |
| **Pinch & Hold** (~0.14s) | Drag and drop |
| **Peace Sign** (Index + Middle up) + Up/Down | Scroll up / down |
| **Fist Hold** (~0.2s) | Lock / unlock cursor |

### Two-Hand Gestures
| Gesture | Action |
|---------|--------|
| **Two Pinches** moving apart / together | Page zoom in / out |
| **Two Open Palms** moving apart / together | Browser zoom in / out |
| **1 Fist + 1 Open Hand** moving sideways | Seek backward / forward (-5s / +5s) |
| **1 Fist + 1 Open Hand** moving up / down | Volume down / up |
| **Both Fists** | Play / Pause (Space) |

---

## ⌨️ Keyboard Shortcuts (Debug Window)

| Key | Action |
|-----|--------|
| `q` or `Esc` | Quit application |
| `l` | Lock / unlock cursor |
| `c` | Toggle Air Canvas mode |
| `x` | Clear canvas |
| `k` | Change canvas drawing color |
| `d` | Toggle debug overlay |

---

## ⚙️ Quick Start & Installation

### Prerequisites
- Windows OS
- Webcam
- Python 3.9 or higher

### Setup Steps
```bash
# 1. Clone the repository
git clone https://github.com/lucifer-bit-404/air-cursor.git
cd air-cursor

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install required dependencies
pip install opencv-python mediapipe numpy pyautogui

# 4. Ensure model file is in root
# Make sure 'hand_landmarker.task' is placed in the project root folder.

# 5. Run the application
python main.py
```

> **Safety Note:** PyAutoGUI fail-safe is enabled. Moving your physical mouse rapidly to any of the 4 corners of your screen will instantly abort the program.

---

## 🧪 Running Tests

Verify the gesture recognition logic using the unit test suite:
```bash
python -m unittest test_gestures -v
```

---

## 📂 Project Structure

| File | Description |
|------|-------------|
| [`main.py`](file:///C:/Users/Asus/AndroidStudioProjects/air-cursor/main.py) | Main application loop, webcam capture, cursor control, canvas |
| [`gestures.py`](file:///C:/Users/Asus/AndroidStudioProjects/air-cursor/gestures.py) | Gesture classification, pinch state machine, scroll & two-hand logic |
| [`filters.py`](file:///C:/Users/Asus/AndroidStudioProjects/air-cursor/filters.py) | One-Euro smoothing filter implementation |
| [`config.py`](file:///C:/Users/Asus/AndroidStudioProjects/air-cursor/config.py) | Tunable settings (sensitivity, deadzones, thresholds, timings) |
| [`test_gestures.py`](file:///C:/Users/Asus/AndroidStudioProjects/air-cursor/test_gestures.py) | Comprehensive unit tests for all gestures and filters |
| `hand_landmarker.task` | Google MediaPipe hand landmark detection model |

---

## 🤝 Contributing

Contributions are always welcome! Feel free to open issues or submit pull requests for new features, bug fixes, or performance improvements.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the [MIT License](LICENSE). See `LICENSE` for more information.

---

## 👤 Author

**Rohan Pradhan**
- GitHub: [@lucifer-bit-404](https://github.com/lucifer-bit-404)
