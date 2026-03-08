"""Process a single image and nudge the eyes toward camera gaze."""

import argparse
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/face_landmarker.task"
MODEL_NAME = "face_landmarker.task"

LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154,
                155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [263, 249, 390, 373, 374, 380, 381,
                 382, 362, 398, 384, 385, 386, 387, 388, 466]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]


def download_model(dest_path: str):
    if os.path.exists(dest_path):
        return dest_path
    print(f"downloading model to {dest_path}...")
    try:
        urllib.request.urlretrieve(MODEL_URL, dest_path)
    except Exception as exc:
        raise RuntimeError(
            "unable to download face_landmarker.task. "
            f"Put it at '{dest_path}' or pass --model-path."
        ) from exc
    return dest_path


def resolve_model_path(custom_path: str = None, download_if_missing: bool = True):
    script_dir = os.path.dirname(__file__)
    default_models_path = os.path.join(script_dir, "models", MODEL_NAME)
    fallback_root_path = os.path.join(script_dir, MODEL_NAME)
    candidates = [custom_path, default_models_path, fallback_root_path]

    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate

    if not download_if_missing:
        return None

    target = custom_path or default_models_path
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    return download_model(target)


def eye_center(landmarks, idxs, w, h):
    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((lm.x * w, lm.y * h))
    pts = np.array(pts, dtype=np.float32)
    return np.mean(pts, axis=0)


def eye_size(landmarks, idxs, w, h):
    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((lm.x * w, lm.y * h))
    pts = np.array(pts, dtype=np.float32)
    min_xy = np.min(pts, axis=0)
    max_xy = np.max(pts, axis=0)
    size = max_xy - min_xy
    return float(size[0]), float(size[1])


def iris_center_and_radius(landmarks, idxs, w, h, fallback_center):
    if max(idxs) >= len(landmarks):
        return fallback_center, 0.0

    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((lm.x * w, lm.y * h))
    pts = np.array(pts, dtype=np.float32)
    center = np.mean(pts, axis=0)
    dists = np.linalg.norm(pts - center, axis=1)
    radius = float(np.mean(dists))
    return center, radius


def bbox_from_idxs(landmarks, idxs, w, h, margin=5):
    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((int(lm.x * w), int(lm.y * h)))
    pts = np.array(pts, dtype=np.int32)
    x, y, bw, bh = cv2.boundingRect(pts)
    max_x = max(0, w - 1)
    max_y = max(0, h - 1)
    x0 = int(np.clip(x - margin, 0, max_x))
    y0 = int(np.clip(y - margin, 0, max_y))
    x1 = int(np.clip(x + bw + margin, x0 + 1, w))
    y1 = int(np.clip(y + bh + margin, y0 + 1, h))
    return x0, y0, x1 - x0, y1 - y0


def estimate_pupil_center(frame, eye_box, fallback_center):
    if frame is None or frame.size == 0:
        return fallback_center

    fh, fw = frame.shape[:2]
    x, y, w, h = [int(v) for v in eye_box]
    x = int(np.clip(x, 0, max(0, fw - 1)))
    y = int(np.clip(y, 0, max(0, fh - 1)))
    w = int(np.clip(w, 1, max(1, fw - x)))
    h = int(np.clip(h, 1, max(1, fh - y)))
    if w < 3 or h < 3:
        return fallback_center

    roi = frame[y: y + h, x: x + w]
    if roi.size == 0:
        return fallback_center

    try:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kx = 5 if w >= 5 else 3
        ky = 5 if h >= 5 else 3
        gray = cv2.GaussianBlur(gray, (kx, ky), 0)
    except cv2.error:
        return fallback_center
    ys, xs = np.indices((h, w), dtype=np.float32)
    cx = w / 2.0
    cy = h / 2.0
    nx = (xs - cx) / max(1.0, 0.52 * w)
    ny = (ys - cy) / max(1.0, 0.65 * h)
    mask = ((nx * nx + ny * ny) <= 1.0).astype(np.uint8)
    vals = gray[mask == 1]
    if vals.size < 10:
        return fallback_center

    thresh = float(np.percentile(vals, 35))
    dark = ((gray <= thresh).astype(np.float32) * mask).astype(np.float32)
    if float(np.sum(dark)) < 5.0:
        dark = mask.astype(np.float32)
    weights = (255.0 - gray.astype(np.float32)) * dark
    total = float(np.sum(weights))
    if total <= 1e-3:
        return fallback_center

    px = float(np.sum(weights * xs) / total)
    py = float(np.sum(weights * ys) / total)
    return np.array([x + px, y + py], dtype=np.float32)


def shift_eye_region(frame, eye_box, iris_center_px, shift, iris_radius):
    x, y, w, h = eye_box
    if w <= 0 or h <= 0:
        return frame

    roi = frame[y: y + h, x: x + w]
    cx = float(np.clip(iris_center_px[0] - x, 0, max(0, w - 1)))
    cy = float(np.clip(iris_center_px[1] - y, 0, max(0, h - 1)))
    ys, xs = np.indices((h, w), dtype=np.float32)
    dx = xs - cx
    dy = ys - cy
    dist2 = dx * dx + dy * dy
    sigma = max(2.0, max(2.0, iris_radius) * 1.5)
    influence = np.exp(-dist2 / (2.0 * sigma * sigma))

    disp_x = shift[0] * influence
    disp_y = shift[1] * influence
    map_x = (xs - disp_x).astype(np.float32)
    map_y = (ys - disp_y).astype(np.float32)
    warped = cv2.remap(
        roi,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    alpha = np.clip(influence * 1.35, 0.0, 1.0)[..., None].astype(np.float32)
    out = warped.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[y: y + h, x: x + w] = out.astype(np.uint8)
    return frame


def process_image(
    in_path: str,
    out_path: str,
    offset_scale: float,
    camera_x_bias: float = 0.0,
    camera_y_bias: float = -0.24,
    max_shift_ratio: float = 0.40,
    model_path: str = None,
):
    img = cv2.imread(in_path)
    if img is None:
        raise SystemExit(f"cannot read image: {in_path}")
    h, w = img.shape[:2]

    model_path = resolve_model_path(model_path, download_if_missing=True)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
    )
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    try:
        result = landmarker.detect(mp_image)
    finally:
        landmarker.close()

    if not result.face_landmarks:
        print("no faces found")
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(out_path, img)
        return

    landmarks = result.face_landmarks[0]
    left_eye_c = eye_center(landmarks, LEFT_EYE_IDX, w, h)
    right_eye_c = eye_center(landmarks, RIGHT_EYE_IDX, w, h)
    left_eye_w, left_eye_h = eye_size(landmarks, LEFT_EYE_IDX, w, h)
    right_eye_w, right_eye_h = eye_size(landmarks, RIGHT_EYE_IDX, w, h)
    left_box = bbox_from_idxs(
        landmarks, LEFT_EYE_IDX, w, h, margin=max(4, int(0.08 * left_eye_w)))
    right_box = bbox_from_idxs(
        landmarks, RIGHT_EYE_IDX, w, h, margin=max(4, int(0.08 * right_eye_w)))
    left_iris_c, left_iris_r = iris_center_and_radius(
        landmarks, LEFT_IRIS_IDX, w, h, left_eye_c)
    right_iris_c, right_iris_r = iris_center_and_radius(
        landmarks, RIGHT_IRIS_IDX, w, h, right_eye_c)
    left_pupil_c = estimate_pupil_center(img, left_box, left_eye_c)
    right_pupil_c = estimate_pupil_center(img, right_box, right_eye_c)

    if left_iris_r > 0.5:
        left_current = 0.65 * left_iris_c + 0.35 * left_pupil_c
    else:
        left_current = left_pupil_c
    if right_iris_r > 0.5:
        right_current = 0.65 * right_iris_c + 0.35 * right_pupil_c
    else:
        right_current = right_pupil_c

    bias_l = np.array(
        [camera_x_bias * left_eye_w, camera_y_bias * left_eye_w], dtype=np.float32)
    bias_r = np.array(
        [camera_x_bias * right_eye_w, camera_y_bias * right_eye_w], dtype=np.float32)
    shift_l = (left_eye_c - left_current) * offset_scale + bias_l
    shift_r = (right_eye_c - right_current) * offset_scale + bias_r

    max_shift_l = max(1.0, max_shift_ratio * left_eye_w)
    max_shift_r = max(1.0, max_shift_ratio * right_eye_w)
    mag_l = float(np.linalg.norm(shift_l))
    mag_r = float(np.linalg.norm(shift_r))
    if mag_l > max_shift_l and mag_l > 1e-6:
        shift_l = shift_l * (max_shift_l / mag_l)
    if mag_r > max_shift_r and mag_r > 1e-6:
        shift_r = shift_r * (max_shift_r / mag_r)

    out = img.copy()
    out = shift_eye_region(
        out, left_box, left_current, shift_l, max(left_iris_r, 0.24 * left_eye_h))
    out = shift_eye_region(
        out, right_box, right_current, shift_r, max(right_iris_r, 0.24 * right_eye_h))

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if not cv2.imwrite(out_path, out):
        raise SystemExit(f"failed to write output image: {out_path}")
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description="Fix gaze in a single photo")
    p.add_argument("input", help="input image path")
    p.add_argument("output", help="output image path")
    p.add_argument("--offset-scale", type=float, default=0.58,
                   help="0.2-0.8 range; larger = stronger")
    p.add_argument("--camera-x-bias", type=float, default=0.0,
                   help="horizontal target bias as fraction of eye width")
    p.add_argument("--camera-y-bias", type=float, default=-0.24,
                   help="vertical target bias as fraction of eye width (negative = up)")
    p.add_argument("--max-shift-ratio", type=float, default=0.40,
                   help="max shift as a fraction of eye width")
    p.add_argument("--model-path", type=str, default=None,
                   help="optional path to MediaPipe face_landmarker.task")
    args = p.parse_args()
    try:
        process_image(
            args.input,
            args.output,
            args.offset_scale,
            camera_x_bias=args.camera_x_bias,
            camera_y_bias=args.camera_y_bias,
            max_shift_ratio=args.max_shift_ratio,
            model_path=args.model_path,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
