# Jetson YOLO Camera

Real-time YOLO object detection on NVIDIA Jetson using CSI, USB, and thermal cameras.

## Prerequisites

### Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installing, restart your terminal or run `source $HOME/.local/bin/env`.

### Install system dependencies (optional)

```bash
sudo apt install python3-pip v4l-utils
```

### Jetson Camera Configuration

1. **Enable CSI camera ports** using the Jetson IO tool:
   ```bash
   sudo /opt/nvidia/jetson-io/jetson-io.py
   ```
   Select "Configure Jetson 40pin Header" → enable the CSI connector(s) you need, then reboot.

2. **Verify cameras are detected:**
   ```bash
   v4l2-ctl --list-devices
   ```
   CSI cameras appear under `vi-output` (e.g. `/dev/video0`). USB cameras appear under their own device name.

## Setup

```bash
uv sync
```

YOLO model weights (`yolov8n.pt`) are downloaded automatically on first run.

## Usage

The main script is `detect-advanced`. It automatically determines whether a camera is CSI or USB and supports grayscale mode (useful for thermal cameras) as well as display scaling.

```bash
uv run detect-advanced 0                          # camera 0
uv run detect-advanced 2 --grayscale --scale 3.0  # thermal camera, scaled up
```

There is also a minimal `detect` script that only supports CSI cameras. This was our initial version and is kept for reference only.

```bash
uv run detect
```

Press `q` to quit.

## Gallery

See [docs/GALLERY.md](docs/GALLERY.md) for annotated screenshots showing detection results across thermal and visible-light cameras.
