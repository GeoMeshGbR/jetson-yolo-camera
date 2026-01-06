"""GStreamer pipeline utilities for Jetson CSI cameras."""


def gstreamer_pipeline(
    sensor_id: int = 0,
    capture_width: int = 1920,
    capture_height: int = 1080,
    display_width: int = 640,
    display_height: int = 480,
    framerate: int = 30,
) -> str:
    """Create a GStreamer pipeline string for Jetson CSI cameras.

    Args:
        sensor_id: CSI camera sensor index.
        capture_width: Capture resolution width.
        capture_height: Capture resolution height.
        display_width: Output resolution width.
        display_height: Output resolution height.
        framerate: Capture framerate.

    Returns:
        GStreamer pipeline string for use with cv2.VideoCapture.
    """
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={capture_width}, height={capture_height}, "
        f"framerate={framerate}/1 ! "
        f"nvvidconv ! "
        f"video/x-raw, width={display_width}, height={display_height}, format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=BGR ! appsink"
    )
