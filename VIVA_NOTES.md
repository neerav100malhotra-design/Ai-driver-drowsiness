# Viva Notes — AI Driver Drowsiness Detection

## One-line summary
Real-time webcam system: MediaPipe Face Landmarker finds 468 facial landmarks,
EAR/MAR geometry + (optional) CNNs on eye/mouth crops detect microsleep and
frequent yawning, and an alarm sounds when thresholds are crossed.

## Demo steps (for sir)
1. Double-click `run_demo.bat` (or: activate `venv`, run `python drowsiness_detector.py`)
2. Sit in front of camera → status shows **Alert - Eyes open**, EAR/MAR values on screen
3. Close eyes continuously for ~1.5 s → **DROWSY!** + beep alarm (microsleep)
4. Yawn 3 times within 60 s → **FATIGUE! Frequent yawning** + alarm
5. Press **ESC** to quit

## Pipeline (per frame)
1. Webcam frame → flip horizontally → RGB
2. MediaPipe FaceLandmarker (VIDEO mode, GPU-less CPU model `face_landmarker.task`) → 468 landmarks
3. EAR computed from 6 landmarks/eye; MAR from mouth landmarks (`utils.py`)
4. Optional CNNs classify cropped eye/mouth ROIs (CLAHE-enhanced, 64×64 grayscale)
5. Fusion rule + timers decide alarm; overlays drawn; alarm on background thread

## Likely viva questions

**Q: What is EAR and how is it calculated?**
Eye Aspect Ratio = (|p2−p6| + |p3−p5|) / (2·|p1−p4|) using 6 standard eye landmarks.
Open eye ≈ 0.25–0.35, closed eye ≈ 0.05–0.15. We average both eyes and threshold at 0.21.
It is scale/position invariant because it's a ratio of distances. Code: `utils.eye_aspect_ratio`.

**Q: What is MAR?**
Mouth Aspect Ratio = mean of 3 vertical mouth distances / horizontal mouth width.
Yawn → mouth opens wide → MAR rises; threshold 0.6. Code: `utils.mouth_aspect_ratio`.

**Q: Why MediaPipe? Why not Haar cascades / dlib?**
MediaPipe FaceMesh gives 468 dense 3D landmarks in real time on CPU (>20 FPS),
works in low light better, single model, no separate detector needed. Tasks API
(`vision.FaceLandmarker`) is the current API; the legacy `mp.solutions.face_mesh`
is deprecated.

**Q: Why two signals — geometry AND CNN? (fusion)**
EAR alone false-alarms on blinks/bad frames; CNN alone depends on crop quality.
`fused_eye_state`: call eyes "closed" only when EAR < 0.21 **and** CNN says closed
(label 0). Same AND-fusion for yawning (MAR + CNN). Fewer false positives.
If no `.h5` models exist, code gracefully falls back to geometry-only mode.

**Q: How do you distinguish a blink from microsleep?**
Blink ≈ 0.1–0.4 s. Microsleep timer: eyes must stay closed continuously for
1.5 s (`MICROSLEEP_SECONDS`) before alarm. Timer resets the moment eyes open.

**Q: Why count yawns in a window instead of alarming on one yawn?**
One yawn ≠ fatigue. 3+ yawns within 60 s (`YAWN_COUNT_ALERT`, `YAWN_WINDOW_SECONDS`)
is a fatigue *pattern*. Timestamps older than 60 s are pruned.

**Q: CNN architecture?**
Custom Sequential CNN (both models): Input 64×64×1 → Conv32 → BatchNorm → MaxPool →
Conv64 → BN → Pool → Conv128 → BN → Pool → Flatten → Dense128 → Dropout(0.5) →
Dense(1, sigmoid). Binary cross-entropy, Adam. Eye labels: 0=closed, 1=open.
Yawn labels: 0=no_yawn, 1=yawn. Trained with augmentation (rotation, shift, zoom,
brightness 0.4–1.4 for low-light robustness, horizontal flip), EarlyStopping + checkpoint.

**Q: Low-light handling?**
CLAHE (contrast-limited adaptive histogram equalization) on every ROI before the CNN
(`enhance_low_light` in utils), plus HUD warning when mean brightness < 60.

**Q: Why is the alarm on a separate thread?**
So `winsound.Beep` (blocking, 700 ms) never stalls the video loop/FPS.

**Q: Why strictly increasing timestamps in VIDEO mode?**
MediaPipe Tasks VIDEO mode requires monotonically increasing timestamps per frame;
we enforce `max(now_ms, last+1)` to avoid duplicate-ms errors.

**Q: Thresholds — how chosen?**
Empirically tuned on webcam video: EAR cutoff 0.21 sits between typical open (~0.3)
and closed (~0.1) values; all tunables are constants at top of `drowsiness_detector.py`.

**Q: Limitations / future work (honest answer)**
- No trained `.h5` CNNs shipped → demo runs geometry-only fallback; training needs a labeled dataset (MRL Eye / CEW, Kaggle yawn dataset) → `train_eye_model.py`, `train_yawn_model.py`
- Single user tested; glasses, head pose, camera angle affect EAR
- No PERCLOS (percentage of eyelid closure over time) — natural extension
- Future: steering/head-nod detection, phone integration, edge deployment (TFLite)

## File map
| File | Purpose |
|---|---|
| `drowsiness_detector.py` | Main real-time app — run this |
| `utils.py` | EAR/MAR math, landmark indices, ROI crop, CLAHE |
| `train_eye_model.py` | Trains `models/eye_model.h5` (open/closed) |
| `train_yawn_model.py` | Trains `models/yawn_model.h5` (yawn/no_yawn) |
| `face_landmarker.task` | MediaPipe model (auto-downloaded if missing) |
| `run_demo.bat` | One-click demo launcher for Windows |
| `requirements.txt` | Demo deps; TensorFlow only needed for training |
