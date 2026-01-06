#!/usr/bin/env python3
"""Basic YOLO object detection on a Jetson CSI camera.

Runs YOLOv8 nano on a single CSI camera feed via GStreamer.

Usage:
    uv run detect [camera_id]
"""

import sys

import cv2
from ultralytics import YOLO

from jetson_yolo.pipeline import gstreamer_pipeline


def main() -> None:
    camera = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    print(f"Starting YOLO on CSI camera {camera}...")
    print("Press 'q' to quit\n")

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(gstreamer_pipeline(camera), cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("ERROR: Cannot open camera!")
        sys.exit(1)

    print("Camera opened successfully!")
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read frame, exiting...")
                break

            results = model(frame, imgsz=320, verbose=False)
            annotated_frame = results[0].plot()
            cv2.imshow(f"YOLO Camera {camera}", annotated_frame)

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
