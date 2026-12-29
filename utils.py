"""
utils.py
Shared helpers for the Driver Drowsiness Detection System.

Handles:
- MediaPipe FaceMesh landmark indices for eyes and mouth
- Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) math (geometric signal)
- ROI (region of interest) cropping for feeding the CNN classifiers
- Low-light enhancement (CLAHE) so detection stays reliable at night
"""

import cv2
import numpy as np
from scipy.spatial import distance as dist

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark indices (468-point mesh)
# ---------------------------------------------------------------------------
# 6 points per eye, ordered so EAR can be computed the standard way:
# p1, p2, p3, p4, p5, p6  ->  vertical pairs (p2,p6) & (p3,p5), horizontal (p1,p4)
LEFT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]

# Wider box (for cropping the eye image fed into the CNN)
LEFT_EYE_BOX_IDX = [33, 133, 160, 159, 158, 144, 153, 145]
RIGHT_EYE_BOX_IDX = [362, 263, 387, 386, 385, 380, 373, 374]

# Mouth points for MAR (vertical + horizontal) and for the yawn-CNN crop box
MOUTH_EAR_IDX = [61, 291, 39, 181, 0, 17, 269, 405]  # left, right, + 3 top/bottom pairs
MOUTH_BOX_IDX = [61, 291, 13, 14, 78, 308, 0, 17]


def _landmarks_to_px(landmarks, idxs, w, h):
    return np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idxs])


def eye_aspect_ratio(pts):
    """pts: 6 (x,y) points in the standard EAR ordering."""
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    if C == 0:
        return 0.3
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(pts):
    """pts: 8 (x,y) points -> horizontal corners + 3 vertical pairs."""
    left, right = pts[0], pts[1]
    top1, bot1 = pts[2], pts[3]
    top2, bot2 = pts[4], pts[5]
    top3, bot3 = pts[6], pts[7]
    horizontal = dist.euclidean(left, right)
    if horizontal == 0:
        return 0.0
    vertical = (dist.euclidean(top1, bot1) +
                dist.euclidean(top2, bot2) +
                dist.euclidean(top3, bot3)) / 3.0
    return vertical / horizontal


def get_eye_landmarks(face_landmarks, w, h):
    left_ear_pts = _landmarks_to_px(face_landmarks, LEFT_EYE_EAR_IDX, w, h)
    right_ear_pts = _landmarks_to_px(face_landmarks, RIGHT_EYE_EAR_IDX, w, h)
    left_box_pts = _landmarks_to_px(face_landmarks, LEFT_EYE_BOX_IDX, w, h)
    right_box_pts = _landmarks_to_px(face_landmarks, RIGHT_EYE_BOX_IDX, w, h)
    return left_ear_pts, right_ear_pts, left_box_pts, right_box_pts


def get_mouth_landmarks(face_landmarks, w, h):
    mar_pts = _landmarks_to_px(face_landmarks, MOUTH_EAR_IDX, w, h)
    box_pts = _landmarks_to_px(face_landmarks, MOUTH_BOX_IDX, w, h)
    return mar_pts, box_pts


def crop_box(frame, pts, pad=8, out_size=(64, 64)):
    """Crop a padded bounding box around a set of points, return resized ROI or None."""
    h, w = frame.shape[:2]
    x1 = max(int(np.min(pts[:, 0])) - pad, 0)
    y1 = max(int(np.min(pts[:, 1])) - pad, 0)
    x2 = min(int(np.max(pts[:, 0])) + pad, w)
    y2 = min(int(np.max(pts[:, 1])) + pad, h)
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame[y1:y2, x1:x2]
    roi = cv2.resize(roi, out_size, interpolation=cv2.INTER_AREA)
    return roi, (x1, y1, x2, y2)


def enhance_low_light(gray_roi):
    """CLAHE contrast enhancement -- keeps CNN input usable in dark cabins."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray_roi)


def preprocess_for_cnn(roi_bgr):
    """BGR ROI -> normalized (1,64,64,1) grayscale tensor, with low-light boost."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = enhance_low_light(gray)
    gray = gray.astype("float32") / 255.0
    gray = np.expand_dims(gray, axis=(0, -1))  # (1, 64, 64, 1)
    return gray


def frame_brightness(frame_bgr):
    """Mean brightness (0-255) -- used to decide how aggressively to enhance."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))
