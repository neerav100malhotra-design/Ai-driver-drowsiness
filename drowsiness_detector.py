"""
drowsiness_detector.py
Real-time Driver Drowsiness Detection System.

Pipeline per frame:
    1. MediaPipe FaceMesh locates the face + 468 landmarks.
    2. Eye + mouth regions are cropped for the CNN classifiers.
    3. Geometric EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio) are
       computed as a fast, lighting-robust secondary signal.
    4. A "smart fusion" rule combines CNN confidence + EAR/MAR so a single
       noisy frame can't trigger a false alarm.
    5. Eyes-closed duration is timed (micro-sleep). Yawn frequency is
       tracked in a rolling window. Either crossing its threshold fires
       the audible alarm.

Run:
    python drowsiness_detector.py

Notes:
    - If models/eye_model.h5 and models/yawn_model.h5 exist (see
      train_eye_model.py / train_yawn_model.py), the CNNs are used.
    - If they don't exist yet, the script automatically falls back to a
      pure EAR/MAR (landmark-geometry) mode so you can test the camera
      and alarm pipeline before you've trained anything.
"""

import os
import time
import threading
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

from utils import (
    get_eye_landmarks,
    get_mouth_landmarks,
    eye_aspect_ratio,
    mouth_aspect_ratio,
    crop_box,
    preprocess_for_cnn,
    frame_brightness,
)

# ---------------------------------------------------------------------------
# Config -- tune these for your webcam / seating position
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _p(*parts):
    return os.path.join(BASE_DIR, *parts)


EYE_MODEL_PATH = _p("models", "eye_model.h5")
YAWN_MODEL_PATH = _p("models", "yawn_model.h5")

EAR_CLOSED_THRESH = 0.21          # below this, geometry says "eye closed"
MAR_YAWN_THRESH = 0.6             # above this, geometry says "mouth open wide"

MICROSLEEP_SECONDS = 1.5          # eyes closed continuously -> alarm
YAWN_WINDOW_SECONDS = 60          # rolling window for yawn frequency
YAWN_COUNT_ALERT = 3              # this many yawns in the window -> alarm

CNN_EYE_CLOSED_CONF = 0.5         # CNN output < this => "closed" (label 0=closed,1=open)
CNN_YAWN_CONF = 0.5               # CNN output > this => "yawn" (label 1=yawn)

ALARM_SOUND_PATH = _p("alarm.wav")  # put any .wav file here, or leave missing for a beep

# MediaPipe's newer "Tasks" API needs a small model file. It's downloaded
# automatically the first time you run this script (needs internet once).
FACE_LANDMARKER_MODEL_PATH = _p("face_landmarker.task")
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_face_landmarker_model():
    if os.path.exists(FACE_LANDMARKER_MODEL_PATH):
        return
    print("[INFO] Downloading face landmark model (one-time, ~4MB)...")
    urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, FACE_LANDMARKER_MODEL_PATH)
    print("[INFO] Model downloaded.")


def try_load_cnn_models():
    eye_model, yawn_model = None, None
    try:
        if os.path.exists(EYE_MODEL_PATH):
            import tensorflow as tf
            eye_model = tf.keras.models.load_model(EYE_MODEL_PATH)
            print("[INFO] Loaded eye CNN model.")
        else:
            print("[WARN] No eye_model.h5 found -- running on EAR geometry only for eyes.")
    except Exception as e:
        print(f"[WARN] Could not load eye model ({e}). Falling back to EAR only.")

    try:
        if os.path.exists(YAWN_MODEL_PATH):
            import tensorflow as tf
            yawn_model = tf.keras.models.load_model(YAWN_MODEL_PATH)
            print("[INFO] Loaded yawn CNN model.")
        else:
            print("[WARN] No yawn_model.h5 found -- running on MAR geometry only for yawns.")
    except Exception as e:
        print(f"[WARN] Could not load yawn model ({e}). Falling back to MAR only.")

    return eye_model, yawn_model


class Alarm:
    """Plays an alert sound on a background thread so the video loop never blocks."""

    def __init__(self, sound_path=ALARM_SOUND_PATH):
        self.sound_path = sound_path
        self._playing = False
        self._use_playsound = os.path.exists(sound_path)
        if self._use_playsound:
            try:
                from playsound import playsound  # noqa: F401
            except ImportError:
                self._use_playsound = False

    def trigger(self):
        if self._playing:
            return
        self._playing = True
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        try:
            if self._use_playsound:
                from playsound import playsound
                playsound(self.sound_path)
            else:
                # Cross-platform fallback (no external sound file needed)
                import sys
                if sys.platform.startswith("win"):
                    import winsound
                    if os.path.exists(self.sound_path):
                        # Play the bundled siren wav (blocking this thread only)
                        winsound.PlaySound(self.sound_path, winsound.SND_FILENAME)
                    else:
                        for _ in range(5):
                            winsound.Beep(2000, 500)
                            time.sleep(0.15)
                else:
                    print("\a", end="", flush=True)  # terminal bell
                    time.sleep(0.5)
        finally:
            self._playing = False


def fused_eye_state(ear_value, cnn_prob_open):
    """
    Combine EAR geometry and CNN probability ("smart logic" to cut false alarms).
    Returns True if eyes should be considered CLOSED this frame.
    cnn_prob_open is None if no CNN model is loaded.
    """
    ear_says_closed = ear_value < EAR_CLOSED_THRESH
    if cnn_prob_open is None:
        return ear_says_closed
    cnn_says_closed = cnn_prob_open < CNN_EYE_CLOSED_CONF
    # Require agreement to call it closed -> fewer false positives from a
    # single noisy signal (e.g. a blink or a bad crop).
    return ear_says_closed and cnn_says_closed


def fused_yawn_state(mar_value, cnn_prob_yawn):
    mar_says_yawn = mar_value > MAR_YAWN_THRESH
    if cnn_prob_yawn is None:
        return mar_says_yawn
    cnn_says_yawn = cnn_prob_yawn > CNN_YAWN_CONF
    return mar_says_yawn and cnn_says_yawn


def main():
    eye_model, yawn_model = try_load_cnn_models()
    alarm = Alarm()

    ensure_face_landmarker_model()
    landmarker_options = mp_vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    face_mesh = mp_vision.FaceLandmarker.create_from_options(landmarker_options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera is connected/permitted "
            "(Windows Settings > Privacy > Camera), then try again."
        )

    eyes_closed_start = None
    last_timestamp_ms = 0
    yawn_timestamps = []
    fps_start = time.time()
    frame_count = 0
    fps = 0.0

    print("[INFO] Starting detection. Press ESC to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # MediaPipe VIDEO mode needs strictly increasing timestamps
        timestamp_ms = max(int(time.time() * 1000), last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms
        results = face_mesh.detect_for_video(mp_image, timestamp_ms)

        status_text = "No face detected"
        status_color = (0, 165, 255)
        alarm_active = False

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]

            # ---- Eyes ----
            l_ear_pts, r_ear_pts, l_box_pts, r_box_pts = get_eye_landmarks(landmarks, w, h)
            left_ear = eye_aspect_ratio(l_ear_pts)
            right_ear = eye_aspect_ratio(r_ear_pts)
            ear = (left_ear + right_ear) / 2.0

            cnn_prob_open = None
            if eye_model is not None:
                crop = crop_box(frame, np.vstack([l_box_pts, r_box_pts]))
                if crop is not None:
                    roi, _ = crop
                    tensor = preprocess_for_cnn(roi)
                    cnn_prob_open = float(eye_model.predict(tensor, verbose=0)[0][0])

            eyes_closed = fused_eye_state(ear, cnn_prob_open)

            # ---- Mouth / yawn ----
            mar_pts, mouth_box_pts = get_mouth_landmarks(landmarks, w, h)
            mar = mouth_aspect_ratio(mar_pts)

            cnn_prob_yawn = None
            if yawn_model is not None:
                crop = crop_box(frame, mouth_box_pts)
                if crop is not None:
                    roi, _ = crop
                    tensor = preprocess_for_cnn(roi)
                    cnn_prob_yawn = float(yawn_model.predict(tensor, verbose=0)[0][0])

            is_yawning = fused_yawn_state(mar, cnn_prob_yawn)

            # ---- Micro-sleep timing ----
            now = time.time()
            if eyes_closed:
                if eyes_closed_start is None:
                    eyes_closed_start = now
                closed_duration = now - eyes_closed_start
            else:
                eyes_closed_start = None
                closed_duration = 0.0

            # ---- Yawn frequency window ----
            if is_yawning:
                if not yawn_timestamps or now - yawn_timestamps[-1] > 2.0:
                    yawn_timestamps.append(now)
            yawn_timestamps = [t for t in yawn_timestamps if now - t <= YAWN_WINDOW_SECONDS]

            # ---- Decide alarm ----
            if closed_duration >= MICROSLEEP_SECONDS:
                status_text = f"DROWSY! Eyes closed {closed_duration:.1f}s"
                status_color = (0, 0, 255)
                alarm_active = True
            elif len(yawn_timestamps) >= YAWN_COUNT_ALERT:
                status_text = "FATIGUE! Frequent yawning detected"
                status_color = (0, 0, 255)
                alarm_active = True
            elif is_yawning:
                status_text = "Yawn detected"
                status_color = (0, 200, 255)
            else:
                status_text = "Alert - Eyes open"
                status_color = (0, 200, 0)

            if alarm_active:
                alarm.trigger()

            # ---- Draw overlays ----
            for pt in np.vstack([l_ear_pts, r_ear_pts]):
                cv2.circle(frame, tuple(pt), 1, (255, 255, 0), -1)
            for pt in mar_pts:
                cv2.circle(frame, tuple(pt), 1, (255, 0, 255), -1)

            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"MAR: {mar:.2f}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Yawns (last {YAWN_WINDOW_SECONDS}s): {len(yawn_timestamps)}",
                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        brightness = frame_brightness(frame)
        low_light = brightness < 60
        if low_light:
            cv2.putText(frame, "Low light - enhancement active", (10, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1)

        cv2.putText(frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        # FPS counter
        frame_count += 1
        if time.time() - fps_start >= 1.0:
            fps = frame_count / (time.time() - fps_start)
            frame_count = 0
            fps_start = time.time()
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()  # FaceLandmarker also implements close()


if __name__ == "__main__":
    main()
