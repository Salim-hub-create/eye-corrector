"""Run NVIDIA Maxine Eye Contact using local nim-clients folder.

This script can:
1) process an existing MP4 file, or
2) record a short webcam clip and process it.

It uses the downloaded folder:
  C:/Users/basma/Downloads/nim-clients-master/nim-clients-master/eye-contact
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

DEFAULT_NIM_DIR = Path(
    r"C:\Users\basma\Downloads\nim-clients-master\nim-clients-master\eye-contact"
)
DEFAULT_PREVIEW_TARGET = "grpc.nvcf.nvidia.com:443"
DEFAULT_FUNCTION_ID = "15c6f1a0-3843-4cde-b5bc-803a4966fbb6"


def record_webcam(output_path: Path, seconds: float, camera_index: int, fps: float) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"could not open webcam index {camera_index}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps_val = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps_val, (width, height))
    if not out.isOpened():
        cap.release()
        raise SystemExit(f"could not open writer for {output_path}")

    print(f"recording webcam for {seconds:.1f}s -> {output_path}")
    start = time.time()
    try:
        while (time.time() - start) < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
    finally:
        out.release()
        cap.release()


def run_nim_client(
    nim_dir: Path,
    input_mp4: Path,
    output_mp4: Path,
    target: str,
    function_id: str,
    api_key: str | None,
    streaming: bool,
) -> None:
    script_path = nim_dir / "scripts" / "eye-contact.py"
    req_path = nim_dir / "requirements.txt"
    if not script_path.exists():
        raise SystemExit(f"missing NIM client script: {script_path}")
    if not req_path.exists():
        raise SystemExit(f"missing requirements file: {req_path}")
    if not input_mp4.exists():
        raise SystemExit(f"input file does not exist: {input_mp4}")

    cmd = [
        sys.executable,
        str(script_path),
        "--preview-mode",
        "--target",
        target,
        "--function-id",
        function_id,
        "--input",
        str(input_mp4),
        "--output",
        str(output_mp4),
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])
    if streaming:
        cmd.append("--streaming")

    print("running NIM eye-contact client...")
    subprocess.run(cmd, cwd=str(script_path.parent), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use local nim-clients folder to run NVIDIA Eye Contact"
    )
    parser.add_argument("--nim-dir", type=Path, default=DEFAULT_NIM_DIR)
    parser.add_argument("--input", type=Path, default=None, help="existing MP4 input path")
    parser.add_argument("--output", type=Path, default=Path("nim_eye_contact_output.mp4"))
    parser.add_argument(
        "--record-seconds",
        type=float,
        default=0.0,
        help="if >0, records webcam clip first and uses it as input",
    )
    parser.add_argument("--record-path", type=Path, default=Path("nim_eye_contact_input.mp4"))
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--target", type=str, default=DEFAULT_PREVIEW_TARGET)
    parser.add_argument("--function-id", type=str, default=DEFAULT_FUNCTION_ID)
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="NVIDIA API key. If omitted, uses environment variable API_KEY.",
    )
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("API_KEY")
    if api_key is None:
        raise SystemExit("missing API key: pass --api-key or set API_KEY")

    input_path = args.input
    if args.record_seconds > 0:
        input_path = args.record_path
        record_webcam(
            output_path=input_path,
            seconds=args.record_seconds,
            camera_index=args.camera_index,
            fps=args.fps,
        )

    if input_path is None:
        raise SystemExit("provide --input <mp4> or set --record-seconds > 0")

    run_nim_client(
        nim_dir=args.nim_dir,
        input_mp4=input_path,
        output_mp4=args.output,
        target=args.target,
        function_id=args.function_id,
        api_key=api_key,
        streaming=args.streaming,
    )
    print(f"done -> {args.output}")


if __name__ == "__main__":
    main()
