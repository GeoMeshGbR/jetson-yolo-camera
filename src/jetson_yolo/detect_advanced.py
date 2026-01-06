#!/usr/bin/env python3
"""Advanced YOLO object detection with auto camera type detection.

Features:
  - CSI cameras via GStreamer (auto-detected via v4l2-ctl)
  - USB cameras via V4L2
  - Optional grayscale input for thermal cameras
  - Configurable display scaling

Usage:
    uv run detect-advanced [camera_id] [--grayscale] [--scale SCALE]

Examples:
    uv run detect-advanced 2 --grayscale --scale 3.0
    uv run detect-advanced 0 --scale 1.5
"""

import argparse
import subprocess
import sys

import cv2
from ultralytics import YOLO

from jetson_yolo.pipeline import gstreamer_pipeline


def detect_camera_type(camera: int) -> bool:
    """Detect whether a camera is CSI by inspecting v4l2 device info.

    Returns True if the camera is a CSI camera (vi-output driver).
    """
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        current_section = ""
        for line in result.stdout.split("\n"):
            if line and not line.startswith(("\t", " ")):
                current_section = line
            elif f"/dev/video{camera}" in line:
                return "vi-output" in current_section
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    # Fallback heuristic
    return camera == 2


def draw_scaled_detections(
    frame, results, model, display_scale: float,
):
    """Draw detection boxes on a scaled frame."""
    if display_scale != 1.0:
        h, w = frame.shape[:2]
        frame = cv2.resize(
            frame,
            (int(w * display_scale), int(h * display_scale)),
            interpolation=cv2.INTER_LINEAR,
        )

    display = frame.copy()

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        if display_scale != 1.0:
            x1 *= display_scale
            y1 *= display_scale
            x2 *= display_scale
            y2 *= display_scale

        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = f"{model.names[cls]} {conf:.2f}"

        cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            display,
            (int(x1), int(y1) - lh - 10),
            (int(x1) + lw, int(y1)),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            display, label, (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
        )

    return display


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO Object Detection on Jetson Cameras",
    )
    parser.add_argument(
        "camera", type=int, nargs="?", default=0,
        help="Camera ID (0-1: CSI, 2+: USB)",
    )
    parser.add_argument(
        "--grayscale", action="store_true",
        help="Feed grayscale image to YOLO (useful for thermal cameras)",
    )
    parser.add_argument(
        "--scale", type=float, default=1.0,
        help="Display window scale factor (e.g., 2.0 for double size)",
    )
    args = parser.parse_args()

    camera = args.camera
    use_grayscale = args.grayscale
    display_scale = args.scale

    print(f"Starting YOLO on camera {camera}...")
    print(f"Grayscale mode: {'ON' if use_grayscale else 'OFF'}")
    print(f"Display scale: {display_scale}x")
    print("Press 'q' to quit\n")

    model = YOLO("yolov8n.pt")

    is_csi = detect_camera_type(camera)
    if is_csi:
        sensor_id = 0 if camera == 2 else camera
        print(f"Opening CSI camera (sensor_id={sensor_id}) via GStreamer...")
        cap = cv2.VideoCapture(gstreamer_pipeline(sensor_id), cv2.CAP_GSTREAMER)
        camera_type = "CSI"
    else:
        print(f"Opening USB camera at /dev/video{camera}...")
        cap = cv2.VideoCapture(camera)
        camera_type = "USB"

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera}!")
        print("Make sure camera is connected and accessible.")
        sys.exit(1)

    print(f"{camera_type} camera opened successfully!")
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read frame, exiting...")
                break

            if use_grayscale:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                inference_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                inference_frame = frame

            results = model(inference_frame, imgsz=320, verbose=False)
            display_frame = draw_scaled_detections(
                frame, results, model, display_scale,
            )

            window_name = f"YOLO {camera_type} Camera {camera}"
            if use_grayscale:
                window_name += " (Grayscale)"
            cv2.imshow(window_name, display_frame)

            if len(results[0].boxes) > 0 and frame_count % 30 == 0:
                print(f"Frame {frame_count}: Detected {len(results[0].boxes)} objects")

            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Processed {frame_count} frames")


if __name__ == "__main__":
    main()
