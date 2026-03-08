"""gaze_correction.py

Simple eye-contact fixer using your webcam.

This script captures video from your physical camera, detects the eyes
using MediaPipe Face Mesh, and subtly translates (warps) the eye regions
so that the pupils appear to look straight at the camera. The processed
frames are then streamed out through a virtual camera (via pyvirtualcam),
which you can select in Zoom, Teams, or any other conferencing app.

Requirements
------------
- Python 3.7+
- opencv-python
- mediapipe
- pyvirtualcam
- numpy

Usage
-----
1. Install dependencies:
       pip install -r requirements.txt

2. Run the script:
       python gaze_correction.py

3. In your meeting software select the camera named
   "Python Virtual Camera" (or similar). The script will print the
   camera resolution and framerate on startup.

Press Ctrl-C to quit.
"""

import sys
import argparse
import ctypes

import cv2
import numpy as np

# mediapipe usually uses `import mediapipe as mp`
import mediapipe as mp

# determine whether to use the legacy ``mp.solutions.face_mesh`` API or the
# newer "tasks" API introduced in 0.10.  The code below handles either case
# transparently.
USE_TASKS = not hasattr(mp, "solutions")
if USE_TASKS:
    # importing lazily to avoid clutter when legacy API is available
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    import os
    import urllib.request

    # we'll keep the vision namespace around to instantiate later
    Vision = vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/face_landmarker.task"
MODEL_NAME = "face_landmarker.task"

# try/except import for pyvirtualcam so script is still somewhat usable
# if virtual camera isn't available; you can still view the window.
try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None

# set of landmark indices that cover the left and right eye regions;
# copied from MP FaceMesh documentation (approximate).  Only used to
# compute a bounding box for the eye ROI and its center.  The actual
# eyeball/iris points are included but that's fine.
LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154,
                155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [263, 249, 390, 373, 374, 380, 381,
                 382, 362, 398, 384, 385, 386, 387, 388, 466]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]
LEFT_EAR_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EAR_IDX = [362, 385, 387, 263, 373, 380]

# face landmarks used for coarse head-pose estimation via solvePnP
HEAD_POSE_LM = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "mouth_left": 61,
    "mouth_right": 291,
}

# approximate 3D model points for head pose (generic face model, millimeters)
HEAD_POSE_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # nose tip
        (0.0, -63.6, -12.5),      # chin
        (-43.3, 32.7, -26.0),     # left eye outer corner
        (43.3, 32.7, -26.0),      # right eye outer corner
        (-28.9, -28.9, -24.1),    # left mouth corner
        (28.9, -28.9, -24.1),     # right mouth corner
    ],
    dtype=np.float64,
)

# fraction of tracked pupil drift to correct. Keep this moderate to avoid
# uncanny results while still producing visible camera-look adjustment.
OFFSET_SCALE = 0.58


def resolve_model_path(custom_path=None, download_if_missing=True):
    """Find a face-landmarker model path, optionally downloading it.

    Preferred location is `<project>/models/face_landmarker.task`.
    """
    if not USE_TASKS:
        return None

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
    print(f"downloading face-landmarker model to {target} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, target)
    except Exception as exc:
        raise RuntimeError(
            "unable to find/download face_landmarker.task. "
            f"Please place it at '{default_models_path}' or pass --model-path."
        ) from exc
    return target


def eye_center(landmarks, idxs, image_w, image_h):
    """Return the (x,y) pixel coordinates of the center of the points
    indexed by ``idxs``. ``landmarks`` is a normalized list of outputs from
    MediaPipe (each landmark has ``x`` and ``y`` in [0,1]).
    """
    points = []
    for i in idxs:
        lm = landmarks[i]
        points.append((lm.x * image_w, lm.y * image_h))
    points = np.array(points, dtype=np.float32)
    return np.mean(points, axis=0)


def landmark_xy(landmarks, idx, image_w, image_h):
    lm = landmarks[idx]
    return np.array([lm.x * image_w, lm.y * image_h], dtype=np.float32)


def compute_eye_aspect_ratio(landmarks, idxs, image_w, image_h):
    """Compute EAR (eye aspect ratio) for blink detection."""
    pts = [landmark_xy(landmarks, idx, image_w, image_h) for idx in idxs]
    p1, p2, p3, p4, p5, p6 = pts
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    if horizontal <= 1e-6:
        return 0.0
    return float(vertical / horizontal)


def estimate_head_pose(landmarks, image_w, image_h):
    """Return (yaw, pitch, roll) in degrees using solvePnP, or None."""
    image_points = np.array(
        [
            landmark_xy(landmarks, HEAD_POSE_LM["nose_tip"], image_w, image_h),
            landmark_xy(landmarks, HEAD_POSE_LM["chin"], image_w, image_h),
            landmark_xy(landmarks, HEAD_POSE_LM["left_eye_outer"], image_w, image_h),
            landmark_xy(landmarks, HEAD_POSE_LM["right_eye_outer"], image_w, image_h),
            landmark_xy(landmarks, HEAD_POSE_LM["mouth_left"], image_w, image_h),
            landmark_xy(landmarks, HEAD_POSE_LM["mouth_right"], image_w, image_h),
        ],
        dtype=np.float64,
    )

    focal_length = float(image_w)
    camera_center = (float(image_w) / 2.0, float(image_h) / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, camera_center[0]],
            [0.0, focal_length, camera_center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        ok, rvec, _ = cv2.solvePnP(
            HEAD_POSE_MODEL_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None
    if not ok:
        return None

    rot_m, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rot_m[0, 0] * rot_m[0, 0] + rot_m[1, 0] * rot_m[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(rot_m[2, 1], rot_m[2, 2])
        yaw = np.arctan2(-rot_m[2, 0], sy)
        roll = np.arctan2(rot_m[1, 0], rot_m[0, 0])
    else:
        pitch = np.arctan2(-rot_m[1, 2], rot_m[1, 1])
        yaw = np.arctan2(-rot_m[2, 0], sy)
        roll = 0.0
    return (
        float(np.degrees(yaw)),
        float(np.degrees(pitch)),
        float(np.degrees(roll)),
    )


def classify_head_direction(yaw_deg, pitch_deg, yaw_thr=12.0, pitch_thr=10.0):
    if yaw_deg > yaw_thr:
        return "Right"
    if yaw_deg < -yaw_thr:
        return "Left"
    if pitch_deg > pitch_thr:
        return "Down"
    if pitch_deg < -pitch_thr:
        return "Up"
    return "Forward"


def classify_gaze_direction(gaze_x, gaze_y, thr_x=0.07, thr_y=0.06):
    if gaze_x > thr_x:
        return "Right"
    if gaze_x < -thr_x:
        return "Left"
    if gaze_y > thr_y:
        return "Down"
    if gaze_y < -thr_y:
        return "Up"
    return "Center"


def eye_size(landmarks, idxs, image_w, image_h):
    """Return approximate eye width and height from landmark bounds."""
    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((lm.x * image_w, lm.y * image_h))
    pts = np.array(pts, dtype=np.float32)
    min_xy = np.min(pts, axis=0)
    max_xy = np.max(pts, axis=0)
    size = max_xy - min_xy
    return float(size[0]), float(size[1])


def iris_center_and_radius(landmarks, idxs, image_w, image_h, fallback_center):
    """Return iris center/radius if iris points are available, else fallback."""
    if max(idxs) >= len(landmarks):
        return fallback_center, 0.0

    points = []
    for i in idxs:
        lm = landmarks[i]
        points.append((lm.x * image_w, lm.y * image_h))
    points = np.array(points, dtype=np.float32)
    center = np.mean(points, axis=0)
    dists = np.linalg.norm(points - center, axis=1)
    radius = float(np.mean(dists))
    return center, radius


def bbox_from_idxs(landmarks, idxs, image_w, image_h, margin=5):
    """Compute a tight bounding box around the landmarks with a pixel margin."""
    pts = []
    for i in idxs:
        lm = landmarks[i]
        pts.append((lm.x * image_w, lm.y * image_h))
    pts = np.array(pts, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    max_x = max(0, image_w - 1)
    max_y = max(0, image_h - 1)
    x0 = int(np.clip(x - margin, 0, max_x))
    y0 = int(np.clip(y - margin, 0, max_y))
    x1 = int(np.clip(x + w + margin, x0 + 1, image_w))
    y1 = int(np.clip(y + h + margin, y0 + 1, image_h))
    return x0, y0, x1 - x0, y1 - y0


def estimate_pupil_center(frame, eye_box, fallback_center):
    """Estimate pupil center from darkest region inside eye ROI."""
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

    # Focus on center of the eye to avoid eyebrows/lashes.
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
    """Warp the iris neighborhood by ``shift`` while preserving detail."""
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

    local_radius = max(2.0, iris_radius)
    sigma = max(2.0, local_radius * 1.5)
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

    # Blend with a spatial mask; center is fully warped, edges stay original.
    alpha = np.clip(influence * 1.35, 0.0, 1.0)[..., None].astype(np.float32)
    out = warped.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[y: y + h, x: x + w] = out.astype(np.uint8)
    return frame


def main():
    # allow user to override the default offset scale
    global OFFSET_SCALE
    parser = argparse.ArgumentParser(
        description="Simple gaze-correction webcam filter")
    parser.add_argument(
        "--offset-scale",
        type=float,
        default=OFFSET_SCALE,
        help="fraction of the pupil offset to apply (larger = stronger correction, "
             "0.2-0.8 is a reasonable range)",
    )
    parser.add_argument(
        "--camera-x-bias",
        type=float,
        default=0.0,
        help="horizontal target bias as fraction of eye width (positive = right)",
    )
    parser.add_argument(
        "--camera-y-bias",
        type=float,
        default=-0.24,
        help="vertical target bias as fraction of eye width (negative = up)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.45,
        help="temporal smoothing for eye shifts (0-0.95; larger = steadier)",
    )
    parser.add_argument(
        "--max-shift-ratio",
        type=float,
        default=0.40,
        help="max shift as a fraction of eye width to prevent unnatural warps",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.20,
        help="EAR blink threshold; lower values reduce blink sensitivity",
    )
    parser.add_argument(
        "--gaze-threshold-x",
        type=float,
        default=0.09,
        help="normalized horizontal gaze threshold for eye-contact detection",
    )
    parser.add_argument(
        "--gaze-threshold-y",
        type=float,
        default=0.08,
        help="normalized vertical gaze threshold for eye-contact detection",
    )
    parser.add_argument(
        "--head-yaw-threshold",
        type=float,
        default=14.0,
        help="head yaw threshold in degrees for eye-contact detection",
    )
    parser.add_argument(
        "--head-pitch-threshold",
        type=float,
        default=12.0,
        help="head pitch threshold in degrees for eye-contact detection",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="optional path to MediaPipe face_landmarker.task (tasks API only)",
    )
    args = parser.parse_args()

    # update global constant from command line
    OFFSET_SCALE = args.offset_scale

    # Prefer DirectShow on Windows to reduce camera-lock conflicts.
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        msg = (
            "Could not open camera.\n\n"
            "Close Zoom/WhatsApp/Teams/Browser camera tabs, then try again."
        )
        print(msg, file=sys.stderr)
        if sys.platform.startswith("win"):
            try:
                ctypes.windll.user32.MessageBoxW(0, msg, "EyeContactFix", 0x10)
            except Exception:
                pass
        sys.exit(1)

    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"camera resolution {img_w}x{img_h} @ {fps:.1f}fps")

    # prepare mediapipe face mesh / landmarker depending on API version
    if not USE_TASKS:
        # legacy solutions API (pre‑0.10)
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # enables iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    else:
        # tasks API (0.10+).  model_path has been ensured earlier.
        try:
            model_path = resolve_model_path(
                args.model_path, download_if_missing=True)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            cap.release()
            sys.exit(1)
        options = Vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=Vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_mesh = Vision.FaceLandmarker.create_from_options(options)

    cam = None
    if pyvirtualcam is not None:
        try:
            cam = pyvirtualcam.Camera(width=img_w, height=img_h, fps=fps)
            print(f"virtual camera started: {cam.device}")
        except Exception as e:
            print("failed to open virtual camera", e, file=sys.stderr)
            cam = None

    try:
        frame_idx = 0
        prev_shift_l = np.array([0.0, 0.0], dtype=np.float32)
        prev_shift_r = np.array([0.0, 0.0], dtype=np.float32)
        smooth = float(np.clip(args.smooth, 0.0, 0.95))
        offset_scale = float(OFFSET_SCALE)
        camera_x_bias = float(args.camera_x_bias)
        camera_y_bias = float(args.camera_y_bias)
        max_shift_ratio = float(args.max_shift_ratio)
        calib_delta_l = np.array([0.0, 0.0], dtype=np.float32)
        calib_delta_r = np.array([0.0, 0.0], dtype=np.float32)
        cal_gaze = np.array([0.0, 0.0], dtype=np.float32)
        cal_head = np.array([0.0, 0.0], dtype=np.float32)
        has_calibration = False
        last_left_eye_c = None
        last_right_eye_c = None
        last_left_current = None
        last_right_current = None
        last_head = None
        last_gaze = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lm = None
            if not USE_TASKS:
                results = face_mesh.process(rgb)
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
            else:
                # tasks API path
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = int(frame_idx * (1000.0 / max(1.0, fps)))
                frame_idx += 1
                res = face_mesh.detect_for_video(mp_img, timestamp)
                if res.face_landmarks:
                    lm = res.face_landmarks[0]

            eye_contact = False
            blink = False
            head_dir = "N/A"
            gaze_dir = "N/A"
            yaw_pitch_text = "yaw:-- pitch:--"
            if lm is not None:
                # Estimate eyes, gaze, blink and head pose to gate correction.
                left_eye_c = eye_center(lm, LEFT_EYE_IDX, img_w, img_h)
                right_eye_c = eye_center(lm, RIGHT_EYE_IDX, img_w, img_h)
                left_eye_w, left_eye_h = eye_size(lm, LEFT_EYE_IDX, img_w, img_h)
                right_eye_w, right_eye_h = eye_size(lm, RIGHT_EYE_IDX, img_w, img_h)

                left_box = bbox_from_idxs(
                    lm, LEFT_EYE_IDX, img_w, img_h, margin=max(4, int(0.08 * left_eye_w)))
                right_box = bbox_from_idxs(
                    lm, RIGHT_EYE_IDX, img_w, img_h, margin=max(4, int(0.08 * right_eye_w)))
                left_iris_c, left_iris_r = iris_center_and_radius(
                    lm, LEFT_IRIS_IDX, img_w, img_h, left_eye_c)
                right_iris_c, right_iris_r = iris_center_and_radius(
                    lm, RIGHT_IRIS_IDX, img_w, img_h, right_eye_c)
                left_pupil_c = estimate_pupil_center(frame, left_box, left_eye_c)
                right_pupil_c = estimate_pupil_center(frame, right_box, right_eye_c)

                if left_iris_r > 0.5:
                    left_current = 0.65 * left_iris_c + 0.35 * left_pupil_c
                else:
                    left_current = left_pupil_c
                if right_iris_r > 0.5:
                    right_current = 0.65 * right_iris_c + 0.35 * right_pupil_c
                else:
                    right_current = right_pupil_c

                ear_l = compute_eye_aspect_ratio(lm, LEFT_EAR_IDX, img_w, img_h)
                ear_r = compute_eye_aspect_ratio(lm, RIGHT_EAR_IDX, img_w, img_h)
                ear = 0.5 * (ear_l + ear_r)
                blink = ear < args.ear_threshold

                head_pose = estimate_head_pose(lm, img_w, img_h)
                if head_pose is not None:
                    yaw_deg, pitch_deg, _ = head_pose
                else:
                    yaw_deg, pitch_deg = 0.0, 0.0
                head_vec = np.array([yaw_deg, pitch_deg], dtype=np.float32)

                gaze_l = (left_current - left_eye_c) / max(1.0, left_eye_w)
                gaze_r = (right_current - right_eye_c) / max(1.0, right_eye_w)
                gaze_vec = ((gaze_l + gaze_r) * 0.5).astype(np.float32)

                if has_calibration:
                    gaze_err = gaze_vec - cal_gaze
                    head_err = head_vec - cal_head
                else:
                    gaze_err = gaze_vec
                    head_err = head_vec

                eye_contact = (
                    (not blink)
                    and (abs(float(gaze_err[0])) <= args.gaze_threshold_x)
                    and (abs(float(gaze_err[1])) <= args.gaze_threshold_y)
                    and (abs(float(head_err[0])) <= args.head_yaw_threshold)
                    and (abs(float(head_err[1])) <= args.head_pitch_threshold)
                )
                head_dir = classify_head_direction(
                    float(head_err[0]),
                    float(head_err[1]),
                    args.head_yaw_threshold,
                    args.head_pitch_threshold,
                )
                gaze_dir = classify_gaze_direction(
                    float(gaze_err[0]),
                    float(gaze_err[1]),
                    args.gaze_threshold_x,
                    args.gaze_threshold_y,
                )
                yaw_pitch_text = f"yaw:{head_err[0]:+.1f} pitch:{head_err[1]:+.1f}"

                last_left_eye_c = left_eye_c.copy()
                last_right_eye_c = right_eye_c.copy()
                last_left_current = left_current.copy()
                last_right_current = right_current.copy()
                last_head = head_vec.copy()
                last_gaze = gaze_vec.copy()

                if not eye_contact and not blink:
                    bias_l = np.array(
                        [camera_x_bias * left_eye_w, camera_y_bias * left_eye_w],
                        dtype=np.float32,
                    )
                    bias_r = np.array(
                        [camera_x_bias * right_eye_w, camera_y_bias * right_eye_w],
                        dtype=np.float32,
                    )
                    target_l = left_eye_c + calib_delta_l
                    target_r = right_eye_c + calib_delta_r
                    shift_l = (target_l - left_current) * offset_scale + bias_l
                    shift_r = (target_r - right_current) * offset_scale + bias_r

                    max_shift_l = max(1.0, max_shift_ratio * left_eye_w)
                    max_shift_r = max(1.0, max_shift_ratio * right_eye_w)
                    mag_l = float(np.linalg.norm(shift_l))
                    mag_r = float(np.linalg.norm(shift_r))
                    if mag_l > max_shift_l and mag_l > 1e-6:
                        shift_l = shift_l * (max_shift_l / mag_l)
                    if mag_r > max_shift_r and mag_r > 1e-6:
                        shift_r = shift_r * (max_shift_r / mag_r)

                    prev_shift_l = smooth * prev_shift_l + (1.0 - smooth) * shift_l
                    prev_shift_r = smooth * prev_shift_r + (1.0 - smooth) * shift_r
                    frame = shift_eye_region(
                        frame, left_box, left_current, prev_shift_l, max(left_iris_r, 0.24 * left_eye_h))
                    frame = shift_eye_region(
                        frame, right_box, right_current, prev_shift_r, max(right_iris_r, 0.24 * right_eye_h))
                else:
                    prev_shift_l = smooth * prev_shift_l
                    prev_shift_r = smooth * prev_shift_r

            status = (
                f"{'Eye Contact' if eye_contact else 'No Eye Contact'} "
                f"{'(Blink)' if blink else ''} | "
                f"{'CAL' if has_calibration else 'UNCAL'} | "
                f"head:{head_dir} gaze:{gaze_dir} {yaw_pitch_text}"
            )
            cv2.putText(
                frame,
                status,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Q/E:offset W/S:y-bias A/D:x-bias Z/X:max C:calibrate R:reset Esc:quit",
                (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"offset:{offset_scale:.2f} y_bias:{camera_y_bias:.2f} x_bias:{camera_x_bias:.2f} max:{max_shift_ratio:.2f}",
                (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 180),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Look at camera and press C to calibrate",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 180),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("gaze_corrected", frame)
            if cam is not None:
                # pyvirtualcam expects RGB
                cam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cam.sleep_until_next_frame()

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                offset_scale = float(np.clip(offset_scale - 0.01, 0.05, 0.8))
            elif key == ord("e"):
                offset_scale = float(np.clip(offset_scale + 0.01, 0.05, 0.8))
            elif key == ord("w"):
                camera_y_bias = float(np.clip(camera_y_bias - 0.01, -0.5, 0.2))
            elif key == ord("s"):
                camera_y_bias = float(np.clip(camera_y_bias + 0.01, -0.5, 0.2))
            elif key == ord("a"):
                camera_x_bias = float(np.clip(camera_x_bias - 0.01, -0.3, 0.3))
            elif key == ord("d"):
                camera_x_bias = float(np.clip(camera_x_bias + 0.01, -0.3, 0.3))
            elif key == ord("z"):
                max_shift_ratio = float(np.clip(max_shift_ratio - 0.01, 0.05, 0.6))
            elif key == ord("x"):
                max_shift_ratio = float(np.clip(max_shift_ratio + 0.01, 0.05, 0.6))
            elif key == ord("c"):
                if (
                    last_left_eye_c is not None
                    and last_right_eye_c is not None
                    and last_left_current is not None
                    and last_right_current is not None
                    and last_head is not None
                    and last_gaze is not None
                ):
                    calib_delta_l = last_left_current - last_left_eye_c
                    calib_delta_r = last_right_current - last_right_eye_c
                    cal_head = last_head.copy()
                    cal_gaze = last_gaze.copy()
                    has_calibration = True
            elif key == ord("r"):
                calib_delta_l = np.array([0.0, 0.0], dtype=np.float32)
                calib_delta_r = np.array([0.0, 0.0], dtype=np.float32)
                cal_head = np.array([0.0, 0.0], dtype=np.float32)
                cal_gaze = np.array([0.0, 0.0], dtype=np.float32)
                has_calibration = False
            elif key == 27:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if face_mesh is not None and hasattr(face_mesh, "close"):
            face_mesh.close()
        if cam is not None:
            cam.close()


if __name__ == "__main__":
    main()
