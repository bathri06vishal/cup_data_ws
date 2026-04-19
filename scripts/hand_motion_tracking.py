import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def create_parser():
    parser = argparse.ArgumentParser(description="Hand motion tracking with OpenCV")
    parser.add_argument("--source", default="0", help="Video source: webcam index (0) or file path")
    parser.add_argument("--output", default="", help="Optional output video path")
    parser.add_argument("--min-area", type=int, default=2500, help="Minimum contour area for valid hand")
    parser.add_argument("--trail", type=int, default=32, help="Length of motion trail")
    parser.add_argument(
        "--slow-factor",
        type=float,
        default=1.0,
        help="Playback slow-down factor for display. Example: 2.0 = 2x slower",
    )
    return parser


def parse_source(source_value: str):
    if source_value.isdigit():
        return int(source_value)
    return source_value


def open_video_source(source):
    if isinstance(source, int):
        # Try preferred index first, then nearby indices.
        indices = [source] + [i for i in range(6) if i != source]
        backends = [None, cv2.CAP_V4L2]
        for idx in indices:
            for backend in backends:
                cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    print(f"Opened camera index: {idx}")
                    return cap
                cap.release()
        return None

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def get_skin_mask(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Basic skin-color ranges in HSV; works as a starting point.
    lower1 = np.array([0, 30, 60], dtype=np.uint8)
    upper1 = np.array([20, 180, 255], dtype=np.uint8)
    lower2 = np.array([160, 30, 60], dtype=np.uint8)
    upper2 = np.array([179, 180, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    skin_mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    return skin_mask


def get_motion_mask(curr_gray, prev_gray):
    if prev_gray is None:
        return np.zeros_like(curr_gray)

    diff = cv2.absdiff(curr_gray, prev_gray)
    _, motion_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
    motion_mask = cv2.dilate(motion_mask, kernel, iterations=1)
    return motion_mask


def find_hand_contour(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    return largest


def contour_center(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    cx = int(m["m10"] / m["m00"])
    cy = int(m["m01"] / m["m00"])
    return cx, cy


def main():
    args = create_parser().parse_args()
    source = parse_source(args.source)

    cap = open_video_source(source)
    if cap is None:
        raise RuntimeError(
            "Could not open camera/video source. "
            "If webcam is busy, close other camera apps or run with a file, e.g. "
            "--source /home/user/cup_detection_ws/videos/task1.mp4"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    slow_factor = max(0.1, args.slow_factor)
    delay_ms = max(1, int((1000.0 / fps) * slow_factor))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer = None
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer = None
            print(f"Warning: could not open output writer at {output_path}")

    prev_gray = None
    last_center = None
    last_time = None
    speed_px_s = 0.0
    trail = deque(maxlen=max(8, args.trail))

    print("Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)

            skin_mask = get_skin_mask(frame)
            motion_mask = get_motion_mask(gray, prev_gray)
            combined_mask = cv2.bitwise_and(skin_mask, motion_mask)

            contour = find_hand_contour(combined_mask, args.min_area)
            now = time.time()

            if contour is not None:
                x, y, w, h = cv2.boundingRect(contour)
                center = contour_center(contour)

                if center is not None:
                    trail.appendleft(center)
                    if last_center is not None and last_time is not None:
                        dt = max(1e-6, now - last_time)
                        dx = center[0] - last_center[0]
                        dy = center[1] - last_center[1]
                        speed_px_s = (dx * dx + dy * dy) ** 0.5 / dt
                    last_center = center
                    last_time = now

                    cv2.circle(frame, center, 6, (0, 0, 255), -1)
                    cv2.putText(
                        frame,
                        f"Center: ({center[0]}, {center[1]})",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Hand speed: {speed_px_s:.1f} px/s",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    frame,
                    "Hand: not found",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            for i in range(1, len(trail)):
                if trail[i - 1] is None or trail[i] is None:
                    continue
                thickness = int(np.sqrt(args.trail / float(i + 1)) * 2)
                cv2.line(frame, trail[i - 1], trail[i], (255, 0, 255), thickness)

            cv2.imshow("Hand Motion Tracking", frame)
            cv2.imshow("Combined Mask", combined_mask)

            if writer is not None:
                writer.write(frame)

            prev_gray = gray
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
