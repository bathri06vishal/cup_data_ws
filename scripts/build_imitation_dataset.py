import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import mediapipe as mp
except Exception:
    mp = None


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def ema_point(prev, curr, alpha=0.7):
    if curr is None:
        return prev
    if prev is None:
        return curr
    return (
        int(alpha * prev[0] + (1.0 - alpha) * curr[0]),
        int(alpha * prev[1] + (1.0 - alpha) * curr[1]),
    )


def find_video_path(video_value: str, ws_root: Path) -> Path:
    p = Path(video_value)
    if p.is_absolute() and p.exists():
        return p
    candidates = [
        ws_root / video_value,
        ws_root / "videos" / video_value,
        Path.cwd() / video_value,
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f"Video not found: {video_value}")


def load_yolo_model(weights_path: Path):
    if YOLO is None:
        return None
    if not weights_path.exists():
        return None
    try:
        return YOLO(str(weights_path))
    except Exception:
        return None


def detect_cup_yolo(model, frame_bgr, conf=0.25):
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

    confs = result.boxes.conf.tolist()
    idx = max(range(len(confs)), key=lambda i: confs[i])
    x1, y1, x2, y2 = result.boxes.xyxy[idx].tolist()
    return int(x1), int(y1), int(x2), int(y2), float(confs[idx])


def detect_cup_circle(frame_bgr):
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


def cup_center_depth(x1, y1, x2, y2, w, h):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, w * h))
    depth_score = clamp(area_ratio / 0.08, 0.0, 1.0)
    return (cx, cy), depth_score


def landmark_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h), float(lm.z)


def parse_args():
    p = argparse.ArgumentParser(description="Build imitation-learning dataset with cup + hand annotations")
    # Support both flags so this script matches other workspace scripts.
    p.add_argument("--video", "--source", dest="video", default="videos/task1.mp4")
    p.add_argument("--out", default="datasets/imitation_task1")
    p.add_argument("--frame-step", type=int, default=1)
    p.add_argument("--instruction", default="Pick the cup and place it at the target location.")
    p.add_argument("--task-label", default="cup_pick_place")
    p.add_argument("--success", choices=["auto", "success", "failure"], default="auto")
    p.add_argument("--scene-name", default="task1_table_scene")
    p.add_argument("--cup-model", default="outputs/yolo_train/cup_task1/weights/best.pt")
    p.add_argument("--cup-conf", type=float, default=0.25)
    return p.parse_args()


def main():
    args = parse_args()
    ws_root = Path(__file__).resolve().parents[1]

    video_path = find_video_path(args.video, ws_root)
    out_root = (ws_root / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    frames_dir = out_root / "rgb_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    yolo_weights = (ws_root / args.cup_model) if not Path(args.cup_model).is_absolute() else Path(args.cup_model)
    cup_model = load_yolo_model(yolo_weights)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if mp is None:
        raise RuntimeError("mediapipe is required for hand keypoints")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    frame_csv_path = out_root / "frame_annotations.csv"
    hand_kp_path = out_root / "hand_keypoints.jsonl"
    obj_traj_path = out_root / "object_trajectory.csv"
    hand_traj_path = out_root / "hand_trajectory.csv"
    action_path = out_root / "action_timestamps.csv"
    meta_path = out_root / "episode_metadata.json"

    frame_headers = [
        "frame_idx", "timestamp_sec", "rgb_path", "cup_detected", "cup_x1", "cup_y1", "cup_x2", "cup_y2",
        "cup_conf", "cup_center_x", "cup_center_y", "depth_score", "hand_detected", "hand_center_x", "hand_center_y",
        "hand_gesture", "hand_landmark_count"
    ]

    obj_headers = ["frame_idx", "timestamp_sec", "x", "y", "x_smooth", "y_smooth", "depth_score"]
    hand_headers = ["frame_idx", "timestamp_sec", "x", "y", "x_smooth", "y_smooth", "gesture"]
    action_headers = ["frame_idx", "timestamp_sec", "event", "detail"]

    frame_file = open(frame_csv_path, "w", newline="", encoding="utf-8")
    obj_file = open(obj_traj_path, "w", newline="", encoding="utf-8")
    hand_file = open(hand_traj_path, "w", newline="", encoding="utf-8")
    action_file = open(action_path, "w", newline="", encoding="utf-8")
    kp_file = open(hand_kp_path, "w", encoding="utf-8")

    frame_writer = csv.DictWriter(frame_file, fieldnames=frame_headers)
    obj_writer = csv.DictWriter(obj_file, fieldnames=obj_headers)
    hand_writer = csv.DictWriter(hand_file, fieldnames=hand_headers)
    action_writer = csv.DictWriter(action_file, fieldnames=action_headers)

    frame_writer.writeheader()
    obj_writer.writeheader()
    hand_writer.writeheader()
    action_writer.writeheader()

    obj_s = None
    hand_s = None
    prev_near = False
    prev_gesture = "UNKNOWN"

    processed = 0
    cup_frames = 0
    hand_frames = 0
    grasp_events = 0

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, args.frame_step) != 0:
                idx += 1
                continue

            ts = idx / fps
            rgb_name = f"frame_{idx:06d}.jpg"
            rgb_rel = f"rgb_frames/{rgb_name}"
            rgb_abs = frames_dir / rgb_name
            cv2.imwrite(str(rgb_abs), frame)

            cup = detect_cup_yolo(cup_model, frame, conf=args.cup_conf)
            if cup is None:
                cup = detect_cup_circle(frame)

            cup_detected = cup is not None
            cup_x1 = cup_y1 = cup_x2 = cup_y2 = cup_conf = None
            cup_cx = cup_cy = None
            depth_score = 0.0
            if cup_detected:
                cup_x1, cup_y1, cup_x2, cup_y2, cup_conf = cup
                (cup_cx, cup_cy), depth_score = cup_center_depth(cup_x1, cup_y1, cup_x2, cup_y2, width, height)
                obj_s = ema_point(obj_s, (cup_cx, cup_cy), alpha=0.72)
                cup_frames += 1

                obj_writer.writerow(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": f"{ts:.6f}",
                        "x": cup_cx,
                        "y": cup_cy,
                        "x_smooth": obj_s[0] if obj_s else "",
                        "y_smooth": obj_s[1] if obj_s else "",
                        "depth_score": f"{depth_score:.6f}",
                    }
                )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_result = hands.process(rgb)

            hand_detected = False
            hand_cx = hand_cy = None
            hand_gesture = "UNKNOWN"
            keypoints = []

            if hand_result.multi_hand_landmarks:
                lm = hand_result.multi_hand_landmarks[0]
                points = [landmark_px(p, width, height) for p in lm.landmark]
                keypoints = [{"x": p[0], "y": p[1], "z": p[2]} for p in points]
                hand_detected = True
                hand_frames += 1

                hand_cx = int(sum(p[0] for p in points) / len(points))
                hand_cy = int(sum(p[1] for p in points) / len(points))
                hand_s = ema_point(hand_s, (hand_cx, hand_cy), alpha=0.68)

                thumb = np.array([points[4][0], points[4][1]], dtype=np.float32)
                index_tip = np.array([points[8][0], points[8][1]], dtype=np.float32)
                wrist = np.array([points[0][0], points[0][1]], dtype=np.float32)
                middle_mcp = np.array([points[9][0], points[9][1]], dtype=np.float32)
                pinch = np.linalg.norm(thumb - index_tip)
                hand_scale = max(1.0, np.linalg.norm(wrist - middle_mcp))
                pinch_ratio = pinch / hand_scale
                hand_gesture = "CLOSED" if pinch_ratio < 0.75 else "OPEN"

                hand_writer.writerow(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": f"{ts:.6f}",
                        "x": hand_cx,
                        "y": hand_cy,
                        "x_smooth": hand_s[0] if hand_s else "",
                        "y_smooth": hand_s[1] if hand_s else "",
                        "gesture": hand_gesture,
                    }
                )

            kp_file.write(
                json.dumps(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": round(ts, 6),
                        "hand_detected": hand_detected,
                        "keypoints": keypoints,
                    }
                )
                + "\n"
            )

            near = False
            if cup_detected and hand_detected and hand_s is not None and obj_s is not None:
                d = math.hypot(hand_s[0] - obj_s[0], hand_s[1] - obj_s[1])
                near = d < 0.18 * math.hypot(width, height)

            if near and not prev_near:
                action_writer.writerow(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": f"{ts:.6f}",
                        "event": "APPROACH_CUP",
                        "detail": "hand entered near-cup zone",
                    }
                )

            if prev_gesture != hand_gesture and cup_detected and hand_detected and near:
                if prev_gesture == "OPEN" and hand_gesture == "CLOSED":
                    action_writer.writerow(
                        {
                            "frame_idx": idx,
                            "timestamp_sec": f"{ts:.6f}",
                            "event": "GRASP_START",
                            "detail": "open->closed while near cup",
                        }
                    )
                    grasp_events += 1
                elif prev_gesture == "CLOSED" and hand_gesture == "OPEN":
                    action_writer.writerow(
                        {
                            "frame_idx": idx,
                            "timestamp_sec": f"{ts:.6f}",
                            "event": "RELEASE",
                            "detail": "closed->open while near cup",
                        }
                    )

            frame_writer.writerow(
                {
                    "frame_idx": idx,
                    "timestamp_sec": f"{ts:.6f}",
                    "rgb_path": rgb_rel,
                    "cup_detected": int(cup_detected),
                    "cup_x1": cup_x1 if cup_x1 is not None else "",
                    "cup_y1": cup_y1 if cup_y1 is not None else "",
                    "cup_x2": cup_x2 if cup_x2 is not None else "",
                    "cup_y2": cup_y2 if cup_y2 is not None else "",
                    "cup_conf": f"{cup_conf:.6f}" if cup_conf is not None else "",
                    "cup_center_x": cup_cx if cup_cx is not None else "",
                    "cup_center_y": cup_cy if cup_cy is not None else "",
                    "depth_score": f"{depth_score:.6f}",
                    "hand_detected": int(hand_detected),
                    "hand_center_x": hand_cx if hand_cx is not None else "",
                    "hand_center_y": hand_cy if hand_cy is not None else "",
                    "hand_gesture": hand_gesture,
                    "hand_landmark_count": len(keypoints),
                }
            )

            prev_near = near
            if hand_detected:
                prev_gesture = hand_gesture
            processed += 1

            if processed % 100 == 0:
                print(f"Processed {processed} frames...")

            idx += 1
    finally:
        hands.close()
        cap.release()
        frame_file.close()
        obj_file.close()
        hand_file.close()
        action_file.close()
        kp_file.close()

    if args.success == "success":
        success_label = True
    elif args.success == "failure":
        success_label = False
    else:
        success_label = bool(grasp_events > 0 and cup_frames > 0 and hand_frames > 0)

    metadata = {
        "task_label": args.task_label,
        "instruction_text": args.instruction,
        "success": bool(success_label),
        "failure": bool(not success_label),
        "frame_count_source": frame_count,
        "frame_count_processed": processed,
        "video_fps": fps,
        "video_resolution": {"width": width, "height": height},
        "video_path": str(video_path),
        "scene_metadata": {
            "scene_name": args.scene_name,
            "camera_view": "single_rgb",
            "environment": "tabletop",
            "lighting": "unknown",
            "notes": "autogenerated from video",
        },
        "annotation_summary": {
            "cup_detected_frames": cup_frames,
            "hand_detected_frames": hand_frames,
            "grasp_events": grasp_events,
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nDataset created:")
    print(f"- Root: {out_root}")
    print(f"- RGB frames: {frames_dir}")
    print(f"- Frame annotations: {frame_csv_path}")
    print(f"- Hand keypoints: {hand_kp_path}")
    print(f"- Hand trajectory: {hand_traj_path}")
    print(f"- Object trajectory: {obj_traj_path}")
    print(f"- Action timestamps: {action_path}")
    print(f"- Episode metadata: {meta_path}")


if __name__ == "__main__":
    main()
