import argparse
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import rclpy
    from geometry_msgs.msg import PointStamped
    from std_msgs.msg import String
except Exception:
    rclpy = None
    PointStamped = None
    String = None


def parse_source(source_value: str):
    if source_value.isdigit():
        return int(source_value)
    return source_value


def _backend_list(name: str):
    n = (name or "auto").strip().lower()
    if n == "v4l2":
        return [cv2.CAP_V4L2]
    if n == "any":
        return [cv2.CAP_ANY]
    # auto
    return [cv2.CAP_ANY, cv2.CAP_V4L2]


def _camera_looks_valid(cap, warmup=12):
    ok_count = 0
    for _ in range(max(1, warmup)):
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            continue
        # Reject completely dark frames only if all channels are near-zero.
        if float(frame.mean()) < 2.0:
            continue
        ok_count += 1
        if ok_count >= 2:
            return True
    return False


def open_video_source(source, camera_max_index=5, camera_backend="auto"):
    if isinstance(source, int):
        indices = [source] + [i for i in range(max(0, camera_max_index + 1)) if i != source]
        backends = _backend_list(camera_backend)
        for idx in indices:
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened() and _camera_looks_valid(cap):
                    print(f"Opened camera index: {idx} (backend={backend})")
                    return cap
                cap.release()
        return None

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def smooth_point(prev, curr, alpha=0.7):
    if curr is None:
        return prev
    if prev is None:
        return curr
    return (
        int(alpha * prev[0] + (1.0 - alpha) * curr[0]),
        int(alpha * prev[1] + (1.0 - alpha) * curr[1]),
    )


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ------------------ Cup Detection ------------------

def load_yolo_model(model_path: Path):
    if YOLO is None:
        return None
    if not model_path.exists():
        return None
    try:
        return YOLO(str(model_path))
    except Exception:
        return None


def detect_cup_box_yolo(model, frame_bgr, conf=0.25):
    if model is None:
        return None
    try:
        result = model.predict(
            source=frame_bgr,
            conf=conf,
            imgsz=640,
            verbose=False,
            device="cpu",
            classes=[0],
        )[0]
    except Exception:
        return None

    if result.boxes is None or len(result.boxes) == 0:
        return None

    confidences = result.boxes.conf.tolist()
    best_idx = max(range(len(confidences)), key=lambda i: confidences[i])
    x1, y1, x2, y2 = result.boxes.xyxy[best_idx].tolist()
    score = float(confidences[best_idx])
    return int(x1), int(y1), int(x2), int(y2), score


def detect_cup_circle_fallback(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.8)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=120,
        param2=20,
        minRadius=8,
        maxRadius=55,
    )
    if circles is None:
        return None

    c = circles[0][0]
    x, y, r = int(c[0]), int(c[1]), int(c[2])
    return x - r, y - r, x + r, y + r, 0.35


def cup_center_and_depth(x1, y1, x2, y2, frame_w, frame_h):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(frame_w * frame_h)
    depth_score = clamp(area_ratio / 0.08, 0.0, 1.0)
    return (cx, cy), depth_score


# ------------------ Hand Detection ------------------

def get_skin_mask(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 25, 55], dtype=np.uint8)
    upper1 = np.array([20, 200, 255], dtype=np.uint8)
    lower2 = np.array([160, 25, 55], dtype=np.uint8)
    upper2 = np.array([179, 200, 255], dtype=np.uint8)

    mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1), cv2.inRange(hsv, lower2, upper2))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def largest_contour(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    return c


def contour_center(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])


def hand_gesture_from_contour(contour):
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    rect_area = max(1.0, float(w * h))
    extent = area / rect_area
    # Higher extent = more compact shape (often closed hand).
    return "CLOSED" if extent > 0.58 else "OPEN", extent


# ------------------ ROS Publisher ------------------

class RosFusionPublisher:
    def __init__(self, ns="/universal_hand_control"):
        self.enabled = False
        self._owns_context = False
        self.node = None
        self.cup_pub = None
        self.hand_pub = None
        self.cmd_pub = None

        if rclpy is None or PointStamped is None or String is None:
            return

        try:
            if not rclpy.ok():
                rclpy.init(args=None)
                self._owns_context = True
            self.node = rclpy.create_node("universal_hand_cup_control_node")
            self.cup_pub = self.node.create_publisher(PointStamped, f"{ns}/cup_center", 10)
            self.hand_pub = self.node.create_publisher(PointStamped, f"{ns}/hand_center", 10)
            self.cmd_pub = self.node.create_publisher(String, f"{ns}/command", 10)
            self.enabled = True
            print(f"ROS2 fusion publish enabled at {ns}")
        except Exception:
            self.enabled = False

    def publish(self, cup_center, hand_center, command, depth_score):
        if not self.enabled:
            return
        try:
            now = self.node.get_clock().now().to_msg()

            if cup_center is not None:
                msg = PointStamped()
                msg.header.stamp = now
                msg.header.frame_id = "image"
                msg.point.x = float(cup_center[0])
                msg.point.y = float(cup_center[1])
                msg.point.z = float(depth_score)
                self.cup_pub.publish(msg)

            if hand_center is not None:
                msg = PointStamped()
                msg.header.stamp = now
                msg.header.frame_id = "image"
                msg.point.x = float(hand_center[0])
                msg.point.y = float(hand_center[1])
                msg.point.z = 0.0
                self.hand_pub.publish(msg)

            cmd = String()
            cmd.data = command
            self.cmd_pub.publish(cmd)
            rclpy.spin_once(self.node, timeout_sec=0.0)
        except Exception:
            self.enabled = False

    def close(self):
        if not self.enabled:
            return
        try:
            self.node.destroy_node()
            if self._owns_context and rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


def choose_command(hand_center, hand_gesture, cup_center, depth_score, frame_diag):
    if cup_center is None:
        return "SEARCH_CUP"
    if hand_center is None:
        return "WAIT_HAND"

    dist = math.hypot(hand_center[0] - cup_center[0], hand_center[1] - cup_center[1])
    near = dist < 0.18 * frame_diag

    if near and hand_gesture == "CLOSED" and depth_score > 0.35:
        return "GRAB"
    if near and hand_gesture == "OPEN":
        return "ALIGN"
    if hand_gesture == "OPEN":
        return "MOVE_HAND_TO_CUP"
    return "TRACK"


def create_parser():
    p = argparse.ArgumentParser(description="Robust universal hand control + cup detection")
    p.add_argument("--source", default="0", help="Webcam index or video path")
    p.add_argument("--output", default="", help="Optional output video path")
    p.add_argument("--min-hand-area", type=int, default=2200)
    p.add_argument("--slow-factor", type=float, default=1.0)
    p.add_argument("--cup-model", default="outputs/yolo_train/cup_task1/weights/best.pt")
    p.add_argument("--cup-conf", type=float, default=0.25)
    p.add_argument("--camera-max-index", type=int, default=5, help="Highest camera index to probe for webcam mode")
    p.add_argument("--camera-backend", default="auto", choices=["auto", "v4l2", "any"], help="OpenCV camera backend")
    p.add_argument("--show-mask", action="store_true", help="Show hand mask debug window")
    return p


def main():
    args = create_parser().parse_args()
    source = parse_source(args.source)
    cap = open_video_source(
        source,
        camera_max_index=args.camera_max_index,
        camera_backend=args.camera_backend,
    )
    if cap is None:
        raise RuntimeError(
            "Could not open source. "
            "Try --source 1 (other webcam index) or "
            "--source /home/user/cup_detection_ws/videos/task1.mp4"
        )

    ws_root = Path(__file__).resolve().parents[1]
    cup_model_path = Path(args.cup_model)
    if not cup_model_path.is_absolute():
        cup_model_path = ws_root / cup_model_path
    cup_model = load_yolo_model(cup_model_path)
    if cup_model is None:
        print("Cup detector: YOLO unavailable, using circle fallback")
    else:
        print(f"Cup detector: YOLO loaded from {cup_model_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    delay_ms = max(1, int((1000.0 / fps) * max(0.1, args.slow_factor)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    frame_diag = math.hypot(width, height)

    writer = None
    if args.output:
        out = Path(args.output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=20, detectShadows=False)
    prev_gray = None
    hand_center_s = None
    cup_center_s = None
    trail_hand = deque(maxlen=32)
    trail_cup = deque(maxlen=32)
    missed_hand = 0
    missed_cup = 0

    ros_pub = RosFusionPublisher()

    print("Press 'q' to quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            vis = frame.copy()

            # Cup detection
            cup_box = detect_cup_box_yolo(cup_model, frame, conf=args.cup_conf)
            if cup_box is None:
                cup_box = detect_cup_circle_fallback(frame)

            cup_center = None
            cup_depth = 0.0
            if cup_box is not None:
                x1, y1, x2, y2, cup_score = cup_box
                cup_center, cup_depth = cup_center_and_depth(x1, y1, x2, y2, width, height)
                cup_center_s = smooth_point(cup_center_s, cup_center, alpha=0.72)
                trail_cup.appendleft(cup_center_s)
                missed_cup = 0

                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(vis, f"Cup {cup_score:.2f}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            else:
                missed_cup += 1
                if missed_cup > 10:
                    cup_center_s = None

            # Hand detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)
            skin = get_skin_mask(frame)
            fg = bg_sub.apply(frame)
            _, fg = cv2.threshold(fg, 180, 255, cv2.THRESH_BINARY)

            if prev_gray is None:
                motion = np.zeros_like(gray)
            else:
                diff = cv2.absdiff(gray, prev_gray)
                _, motion = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

            combined = cv2.bitwise_and(skin, cv2.bitwise_or(motion, fg))
            kernel = np.ones((5, 5), np.uint8)
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

            h_contour = largest_contour(combined, args.min_hand_area)
            hand_gesture = "UNKNOWN"
            if h_contour is not None:
                hx, hy, hw, hh = cv2.boundingRect(h_contour)
                hc = contour_center(h_contour)
                hand_gesture, extent = hand_gesture_from_contour(h_contour)
                if hc is not None:
                    hand_center_s = smooth_point(hand_center_s, hc, alpha=0.65)
                    trail_hand.appendleft(hand_center_s)
                    missed_hand = 0

                    cv2.rectangle(vis, (hx, hy), (hx + hw, hy + hh), (255, 150, 0), 2)
                    cv2.circle(vis, hand_center_s, 5, (0, 0, 255), -1)
                    cv2.putText(vis, f"Hand {hand_gesture} ({extent:.2f})", (hx, max(20, hy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 120), 2)
            else:
                missed_hand += 1
                if missed_hand > 10:
                    hand_center_s = None

            # Draw trails
            for i in range(1, len(trail_hand)):
                cv2.line(vis, trail_hand[i - 1], trail_hand[i], (255, 0, 255), max(1, 5 - i // 6))
            for i in range(1, len(trail_cup)):
                cv2.line(vis, trail_cup[i - 1], trail_cup[i], (0, 255, 255), max(1, 5 - i // 6))

            command = choose_command(hand_center_s, hand_gesture, cup_center_s, cup_depth, frame_diag)
            ros_pub.publish(cup_center_s, hand_center_s, command, cup_depth)

            if cup_center_s is not None:
                cv2.circle(vis, cup_center_s, 5, (0, 255, 255), -1)
            if hand_center_s is not None and cup_center_s is not None:
                cv2.line(vis, hand_center_s, cup_center_s, (100, 255, 100), 2)

            cv2.putText(vis, f"Command: {command}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(vis, f"Cup depth: {cup_depth:.2f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(vis, "Fusion: Cup + Universal Hand Control", (10, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Universal Hand Cup Control (Robust)", vis)
            if args.show_mask:
                cv2.imshow("Hand Combined Mask", combined)

            if writer is not None and writer.isOpened():
                writer.write(vis)

            prev_gray = gray
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        ros_pub.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
