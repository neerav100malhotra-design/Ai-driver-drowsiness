# AI-Powered Driver Drowsiness Detection System

A real-time webcam system that watches for **eye closure (micro-sleep)** and
**repeated yawning** to catch driver fatigue before it becomes dangerous —
and sounds an alarm when it does.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.18-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-orange)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

## How it works

1. **MediaPipe Face Landmarker** finds 468 facial landmarks per frame — fast, CPU-only, no GPU needed.
2. **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio (MAR)** are computed from those landmarks — a lighting-robust geometric signal that doesn't depend on distance to the camera.
3. Two **optional CNNs** (one for eyes, one for mouth/yawn) classify the cropped eye/mouth images for a second, appearance-based opinion.
4. A **fusion rule** only calls "eyes closed" / "yawning" when geometry *and* CNN agree (when CNNs are present), killing single-frame false alarms from blinks, bad crops, or motion blur.
5. **Micro-sleep timer:** eyes continuously closed for 1.5 s+ → alarm (a normal 0.2 s blink never triggers it).
6. **Yawn-frequency window:** 3+ yawns inside 60 s → alarm (fatigue *pattern*, not just one yawn).
7. **Low-light handling:** CLAHE contrast enhancement on every CNN crop, plus an on-screen warning when the cabin is dark.

> **No trained models? No problem.** The app runs immediately in a pure
> EAR/MAR geometry fallback mode — train the CNNs later and it auto-detects
> the `.h5` files with no code changes.

## Project structure

```
AI-Driver-Drowsiness-Detection/
├── drowsiness_detector.py   # Main real-time app — run this
├── utils.py                 # Landmark indices, EAR/MAR math, ROI cropping, CLAHE
├── train_eye_model.py       # Trains models/eye_model.h5  (0=closed, 1=open)
├── train_yawn_model.py      # Trains models/yawn_model.h5 (0=no_yawn, 1=yawn)
├── face_landmarker.task     # MediaPipe model (auto-downloaded if missing)
├── alarm.wav                # Siren sound played on alarm (optional, replaceable)
├── run_demo.bat             # One-click Windows launcher
├── VIVA_CRASH_COURSE.pdf    # Viva/exam revision notes for this codebase
├── VIVA_NOTES.md            # Quick viva Q&A
├── requirements.txt
├── dataset/                 # Your training images go here (see Training)
└── models/                  # Trained .h5 files go here (auto-detected)
```

## Setup

**Prerequisites:** Python 3.12 and a webcam.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install dependencies (demo needs no TensorFlow)
pip install -r requirements.txt
```

## Run the demo

**Windows:** double-click `run_demo.bat`, or:

```bash
python drowsiness_detector.py
```

- Sit in front of the camera → green **"Alert - Eyes open"** with live EAR/MAR values
- Close your eyes for ~2 seconds → red **"DROWSY!"** + siren alarm
- Yawn 3 times within a minute → **"FATIGUE!"** + alarm
- Press **ESC** to quit

## Tuning

All thresholds live at the top of `drowsiness_detector.py`:

| Constant | Default | Meaning |
|---|---|---|
| `EAR_CLOSED_THRESH` | `0.21` | EAR below this = eyes closed (open ≈ 0.3, closed ≈ 0.1) |
| `MAR_YAWN_THRESH` | `0.6` | MAR above this = mouth wide open (yawn) |
| `MICROSLEEP_SECONDS` | `1.5` | Continuous eye closure before alarm |
| `YAWN_COUNT_ALERT` | `3` | Yawns within the window that trigger fatigue alarm |
| `YAWN_WINDOW_SECONDS` | `60` | Rolling yawn-count window |

False "closed" alarms → lower `EAR_CLOSED_THRESH` (e.g. 0.18) or raise
`MICROSLEEP_SECONDS`. Missing real closures → raise the EAR threshold or
lower the timer.

## Training the CNNs (optional enhancement)

Download a labelled eye dataset (e.g. **MRL Eye Dataset** or **Closed Eyes
In The Wild**) and a yawn dataset (e.g. Kaggle's **"Yawn Eye Dataset New"**),
then arrange:

```
dataset/
├── eyes/{open,closed}/*.jpg
└── yawn/{yawn,no_yawn}/*.jpg
```

Then train (requires TensorFlow — see the commented line in `requirements.txt`):

```bash
pip install tensorflow
python train_eye_model.py     # -> models/eye_model.h5
python train_yawn_model.py    # -> models/yawn_model.h5
```

Each CNN is a small custom Sequential model on 64×64 grayscale crops:
Conv32 → BatchNorm → MaxPool → Conv64 → BatchNorm → MaxPool → Conv128 →
BatchNorm → MaxPool → Flatten → Dense(128) → Dropout(0.5) → Dense(1, sigmoid),
trained with augmentation, Adam + binary cross-entropy, early stopping, and
best-checkpoint saving. The next detector run auto-detects the `.h5` files —
no code changes needed.

## Alarm sound

On alarm, the bundled `alarm.wav` siren plays on a background thread (so the
video loop never freezes). Replace it with any `.wav` file of the same name.
Without it, Windows falls back to a repeated system beep.

## Troubleshooting

- **"Could not open webcam"** — another app (Teams/Zoom/browser) may be using
  the camera; close it. Also check Windows Settings → Privacy → Camera.
- **`ModuleNotFoundError: cv2`** — the virtual environment isn't activated;
  use `run_demo.bat` or activate `venv` first.
- **No sound** — check system volume; the beep/siren uses the default output device.
- **False/missed eye closures** — tune `EAR_CLOSED_THRESH` / `MICROSLEEP_SECONDS` (see above) and sit facing the camera.

## Limitations & future work

- Shipped demo runs the geometry-only fallback (no trained `.h5` included); CNN training needs a labelled dataset.
- Single frontal face; large head pitch/roll and some glasses reflections degrade EAR.
- Fixed population thresholds rather than per-driver calibration; no IR night-vision support beyond CLAHE + a low-light warning.
- Future: PERCLOS scoring, head-nod detection, auto-calibration, TFLite/edge deployment.

## Notes

- MediaPipe's current **Tasks API** (`vision.FaceLandmarker`, VIDEO mode) is used;
  the legacy `mp.solutions.face_mesh` API is deprecated. VIDEO mode requires
  strictly increasing per-frame timestamps, handled in the main loop.
- Real-time performance depends on CPU; FaceMesh alone typically runs above 20 FPS on a laptop webcam.
- See `VIVA_NOTES.md` / `VIVA_CRASH_COURSE.pdf` for a code-by-code explanation and viva Q&A.
