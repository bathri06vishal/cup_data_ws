import cv2
from pathlib import Path
import math
import subprocess
from typing import Optional, Tuple

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import rclpy
    from geometry_msgs.msg import PointStamped
    from std_msgs.msg import Bool
except Exception:
    rclpy = None
    PointStamped = None
    Bool = None


def find_video_path(video_name: str) -> Path:
    ws_root = Path(__file__).resolve().parents[1]
    candidate_paths = [
        ws_root / "videos" / video_name,  # workspace videos folder
        Path(video_name),  # relative to current working directory
        Path(__file__).resolve().parent / video_name,  # relative to this script
        Path.home() / "Downloads" / video_name,  # common location
    ]
    video_path = next((p for p in candidate_paths if p.exists()), None)
    if video_path is None:
        raise FileNotFoundError(
            f"Could not find '{video_name}'. Put it in the run directory or in {Path(__file__).resolve().parent}"
        )
    return video_path


def score_circle(frame_hsv, circle):
    x, y, r = circle
    h, w = frame_hsv.shape[:2]
    x0 = max(0, x - r)
    y0 = max(0, y - r)
    x1 = min(w, x + r + 1)
    y1 = min(h, y + r + 1)
    roi = frame_hsv[y0:y1, x0:x1]
    if roi.size == 0:
        return -1e9
    mean_h, mean_s, mean_v, _ = cv2.mean(roi)
    # Cup top is usually bright and low saturation compared to the table.
    return mean_v - 0.7 * mean_s


def detect_circles_in_region(frame_bgr, region=None, scale=0.5):
    h, w = frame_bgr.shape[:2]
    if region is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = region
        x0 = max(0, min(w - 1, x0))
        y0 = max(0, min(h - 1, y0))
        x1 = max(x0 + 1, min(w, x1))
        y1 = max(y0 + 1, min(h, y1))

    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return []

    small = cv2.resize(
        roi,
        (max(1, int(roi.shape[1] * scale)), max(1, int(roi.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.8)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=15,
        param1=120,
        param2=18,
        minRadius=6,
        maxRadius=45,
    )

    if circles is None:
        return []

    mapped = []
    for c in circles[0]:
        sx, sy, sr = int(c[0]), int(c[1]), int(c[2])
        if sx < 3 or sy < 3 or sx >= small.shape[1] - 3 or sy >= small.shape[0] - 3:
            continue
        x = int(sx / scale) + x0
        y = int(sy / scale) + y0
        r = int(sr / scale)
        mapped.append((x, y, r))
    return mapped


def pick_best_circle(frame_bgr, circles, prev_circle=None):
    if not circles:
        return None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    scored = []
    for c in circles:
        x, y, r = c
        score = score_circle(hsv, c)
        if prev_circle is not None:
            px, py, pr = prev_circle
            score -= 0.09 * math.hypot(x - px, y - py)
            score -= 0.5 * abs(r - pr)
        scored.append((score, c))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def detect_cup_circle(frame_bgr, prev_circle=None):
    if prev_circle is not None:
        px, py, pr = prev_circle
        margin = int(max(50, pr * 2.8))
        local_region = (px - margin, py - margin, px + margin, py + margin)
        local_circles = detect_circles_in_region(frame_bgr, region=local_region, scale=0.5)
        local_best = pick_best_circle(frame_bgr, local_circles, prev_circle=prev_circle)
        if local_best is not None:
            return local_best

    global_circles = detect_circles_in_region(frame_bgr, region=None, scale=0.5)
    return pick_best_circle(frame_bgr, global_circles, prev_circle=prev_circle)


def load_yolo_model(model_path: Path):
    if YOLO is None:
        print("YOLO model: unavailable (ultralytics not installed)")
        return None
    if not model_path.exists():
        print(f"YOLO model: not found at {model_path}")
        return None
    try:
        model = YOLO(str(model_path))
        print(f"YOLO model: loaded from {model_path}")
        return model
    except Exception as exc:
        print(f"YOLO model: failed to load ({exc})")
        return None


def detect_cup_box_yolo(model, frame_bgr) -> Optional[Tuple[int, int, int, int, float]]:
    try:
        result = model.predict(
            source=frame_bgr,
            conf=0.25,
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
    conf = float(confidences[best_idx])
    return int(x1), int(y1), int(x2), int(y2), conf


def smooth_box(prev_box, new_box, alpha=0.75):
    if prev_box is None:
        return new_box
    px1, py1, px2, py2, pconf = prev_box
    x1, y1, x2, y2, conf = new_box
    return (
        int(alpha * px1 + (1.0 - alpha) * x1),
        int(alpha * py1 + (1.0 - alpha) * y1),
        int(alpha * px2 + (1.0 - alpha) * x2),
        int(alpha * py2 + (1.0 - alpha) * y2),
        float(alpha * pconf + (1.0 - alpha) * conf),
    )


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def compute_grasp_targets_from_box(x1, y1, x2, y2, frame_w, frame_h):
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    area_ratio = (box_w * box_h) / float(frame_w * frame_h)

    cup_x = int((x1 + x2) / 2)
    cup_y = int((y1 + y2) / 2)

    # Depth proxy from apparent size: larger bounding box ~= closer cup.
    depth_score = clamp(area_ratio / 0.08, 0.0, 1.0)
    grasp_x = cup_x
    grasp_y = int(cup_y + 0.12 * box_h)
    grasp_ready = depth_score >= 0.45
    return cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready


class RosCupPublisher:
    def __init__(self, topic_ns="/cup_detector"):
        self.enabled = False
        self._owns_context = False
        self.node = None
        self.cup_pub = None
        self.grasp_pub = None
        self.ready_pub = None

        if rclpy is None or PointStamped is None or Bool is None:
            print("ROS2 publish: disabled (rclpy/msgs unavailable)")
            return

        try:
            if not rclpy.ok():
                rclpy.init(args=None)
                self._owns_context = True
            self.node = rclpy.create_node("cup_detection_video_node")
            self.cup_pub = self.node.create_publisher(PointStamped, f"{topic_ns}/cup_center", 10)
            self.grasp_pub = self.node.create_publisher(PointStamped, f"{topic_ns}/grasp_point", 10)
            self.ready_pub = self.node.create_publisher(Bool, f"{topic_ns}/grasp_ready", 10)
            self.enabled = True
            print(f"ROS2 publish: enabled in namespace {topic_ns}")
        except Exception as exc:
            print(f"ROS2 publish: disabled ({exc})")

    def publish(self, cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready):
        if not self.enabled:
            return
        try:
            now = self.node.get_clock().now().to_msg()

            cup_msg = PointStamped()
            cup_msg.header.stamp = now
            cup_msg.header.frame_id = "image"
            cup_msg.point.x = float(cup_x)
            cup_msg.point.y = float(cup_y)
            cup_msg.point.z = float(depth_score)
            self.cup_pub.publish(cup_msg)

            grasp_msg = PointStamped()
            grasp_msg.header.stamp = now
            grasp_msg.header.frame_id = "image"
            grasp_msg.point.x = float(grasp_x)
            grasp_msg.point.y = float(grasp_y)
            grasp_msg.point.z = float(depth_score)
            self.grasp_pub.publish(grasp_msg)

            ready_msg = Bool()
            ready_msg.data = bool(grasp_ready)
            self.ready_pub.publish(ready_msg)

            rclpy.spin_once(self.node, timeout_sec=0.0)
        except Exception:
            # Keep detector alive even if ROS context disappears.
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


def main():
    ws_root = Path(__file__).resolve().parents[1]
    outputs_dir = ws_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    video_name = "task1.mp4"
    video_path = find_video_path(video_name)
    yolo_weights = ws_root / "outputs" / "yolo_train" / "cup_task1" / "weights" / "best.pt"
    yolo_model = load_yolo_model(yolo_weights)
    use_yolo = yolo_model is not None
    ros_pub = RosCupPublisher(topic_ns="/cup_detector")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise ValueError(
            f"Invalid FPS ({fps}) from video: {video_path}. File may be corrupted or codec unsupported."
        )

    output_path = outputs_dir / "task1_detected.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video for writing: {output_path}")

    prev_circle = None
    prev_box = None
    missed = 0
    detected_frames = 0
    idx = 0

    interrupted = False
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if use_yolo:
                box = detect_cup_box_yolo(yolo_model, frame)
                if box is not None:
                    box = smooth_box(prev_box, box, alpha=0.75)
                    x1, y1, x2, y2, conf = box
                    cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready = compute_grasp_targets_from_box(
                        x1, y1, x2, y2, width, height
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"Cup {conf:.2f}",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.circle(frame, (cup_x, cup_y), 4, (255, 255, 0), -1)
                    cv2.circle(frame, (grasp_x, grasp_y), 5, (255, 0, 255), -1)
                    cv2.putText(
                        frame,
                        f"Depth:{depth_score:.2f} Ready:{int(grasp_ready)}",
                        (x1, min(height - 20, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    ros_pub.publish(cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready)
                    prev_box = box
                    prev_circle = None
                    missed = 0
                    detected_frames += 1
                else:
                    missed += 1
                    if prev_box is not None and missed <= 8:
                        x1, y1, x2, y2, _ = prev_box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                        cv2.putText(
                            frame,
                            "Cup (tracked)",
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 200, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        detected_frames += 1
                    else:
                        prev_box = None
                        cv2.putText(
                            frame,
                            "Cup: not found",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
            else:
                circle = detect_cup_circle(frame, prev_circle=prev_circle)
                if circle is not None:
                    if prev_circle is not None:
                        # Smooth position to reduce per-frame jitter.
                        a = 0.75
                        x = int(a * prev_circle[0] + (1.0 - a) * circle[0])
                        y = int(a * prev_circle[1] + (1.0 - a) * circle[1])
                        r = int(a * prev_circle[2] + (1.0 - a) * circle[2])
                        circle = (x, y, r)
                    else:
                        x, y, r = circle

                    cv2.circle(frame, (x, y), r, (0, 255, 0), 2)
                    cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)
                    cv2.putText(
                        frame,
                        "Cup",
                        (x - 25, max(20, y - r - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    x1 = max(0, x - r)
                    y1 = max(0, y - r)
                    x2 = min(width - 1, x + r)
                    y2 = min(height - 1, y + r)
                    cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready = compute_grasp_targets_from_box(
                        x1, y1, x2, y2, width, height
                    )
                    cv2.circle(frame, (cup_x, cup_y), 4, (255, 255, 0), -1)
                    cv2.circle(frame, (grasp_x, grasp_y), 5, (255, 0, 255), -1)
                    cv2.putText(
                        frame,
                        f"Depth:{depth_score:.2f} Ready:{int(grasp_ready)}",
                        (x - 40, min(height - 20, y + r + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    ros_pub.publish(cup_x, cup_y, grasp_x, grasp_y, depth_score, grasp_ready)
                    prev_circle = circle
                    prev_box = None
                    missed = 0
                    detected_frames += 1
                else:
                    missed += 1
                    if prev_circle is not None and missed <= 8:
                        x, y, r = prev_circle
                        cv2.circle(frame, (x, y), r, (0, 200, 255), 2)
                        cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)
                        cv2.putText(
                            frame,
                            "Cup (tracked)",
                            (x - 45, max(20, y - r - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 200, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        detected_frames += 1
                    else:
                        prev_circle = None
                        cv2.putText(
                            frame,
                            "Cup: not found",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )

            cv2.putText(
                frame,
                f"Frame {idx + 1}/{frame_count}",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            idx += 1

            if idx % 100 == 0:
                print(f"Processed {idx}/{frame_count} frames...")
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user. Saving partial output video...")
    finally:
        cap.release()
        writer.release()
        ros_pub.close()

    duration = idx / fps
    print(f"Input video: {video_path}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Detected frames: {detected_frames}/{idx}")
    if interrupted:
        print(f"Stopped early at frame: {idx}/{frame_count}")
    print(f"Output video: {output_path}")

    # Create a widely compatible H.264 output when ffmpeg is available.
    ffmpeg_bin = "ffmpeg"
    h264_path = outputs_dir / "task1_detected_h264.mp4"
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(output_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(h264_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"H264 output: {h264_path}")
    except Exception:
        print("H264 output: skipped (ffmpeg not available)")

if __name__ == "__main__":
    main()
