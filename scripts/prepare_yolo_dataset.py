import argparse
import random
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import math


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


def yolo_line_from_circle(circle: Tuple[int, int, int], w: int, h: int, cls_id: int = 0) -> str:
    x, y, r = circle
    x0 = max(0, x - r)
    y0 = max(0, y - r)
    x1 = min(w - 1, x + r)
    y1 = min(h - 1, y + r)

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0

    return f"{cls_id} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def extract_and_label(video_path: Path, all_images_dir: Path, all_labels_dir: Path, target_fps: float):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        raise RuntimeError("Invalid video FPS")

    step = max(1, int(round(src_fps / target_fps)))
    frame_idx = 0
    saved_idx = 0
    prev_circle = None
    detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step != 0:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]
        stem = f"frame_{saved_idx:05d}"
        img_path = all_images_dir / f"{stem}.jpg"
        lbl_path = all_labels_dir / f"{stem}.txt"

        cv2.imwrite(str(img_path), frame)

        circle = detect_cup_circle(frame, prev_circle=prev_circle)
        if circle is not None:
            lbl_path.write_text(yolo_line_from_circle(circle, w, h) + "\n", encoding="utf-8")
            prev_circle = circle
            detections += 1
        else:
            lbl_path.write_text("", encoding="utf-8")
            prev_circle = None

        saved_idx += 1
        frame_idx += 1

    cap.release()
    return saved_idx, detections, src_fps, step


def split_dataset(
    all_images_dir: Path,
    all_labels_dir: Path,
    out_root: Path,
    train_ratio: float,
    seed: int,
) -> Tuple[int, int]:
    image_files = sorted(all_images_dir.glob("*.jpg"))
    if not image_files:
        raise RuntimeError("No extracted frames found")

    rng = random.Random(seed)
    rng.shuffle(image_files)

    n_train = int(len(image_files) * train_ratio)
    train_set = set(image_files[:n_train])

    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_count = 0
    val_count = 0
    for img in image_files:
        split = "train" if img in train_set else "val"
        if split == "train":
            train_count += 1
        else:
            val_count += 1

        lbl = all_labels_dir / f"{img.stem}.txt"
        dst_img = out_root / "images" / split / img.name
        dst_lbl = out_root / "labels" / split / lbl.name

        shutil.copy2(img, dst_img)
        shutil.copy2(lbl, dst_lbl)

    return train_count, val_count


def write_yaml(out_root: Path):
    yaml_text = "\n".join(
        [
            f"path: {out_root}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: cup",
            "",
        ]
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Extract frames + auto-label YOLO dataset for cup detection")
    parser.add_argument("--video", default="videos/task1.mp4", help="Input video path")
    parser.add_argument("--out", default="datasets/cup_yolo", help="Output dataset root")
    parser.add_argument("--fps", type=float, default=8.0, help="Target extraction FPS")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ws_root = Path(__file__).resolve().parents[1]
    video_path = (ws_root / args.video).resolve() if not Path(args.video).is_absolute() else Path(args.video)
    out_root = (ws_root / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    all_images_dir = out_root / "images" / "all"
    all_labels_dir = out_root / "labels" / "all"
    all_images_dir.mkdir(parents=True, exist_ok=True)
    all_labels_dir.mkdir(parents=True, exist_ok=True)

    total, detected, src_fps, step = extract_and_label(video_path, all_images_dir, all_labels_dir, args.fps)
    train_count, val_count = split_dataset(all_images_dir, all_labels_dir, out_root, args.train_ratio, args.seed)

    shutil.rmtree(out_root / "images" / "all", ignore_errors=True)
    shutil.rmtree(out_root / "labels" / "all", ignore_errors=True)
    write_yaml(out_root)

    print(f"Video: {video_path}")
    print(f"Source FPS: {src_fps:.2f}, target FPS: {args.fps:.2f}, step: {step}")
    print(f"Extracted frames: {total}")
    print(f"Auto-labeled frames with cup: {detected}")
    print(f"Train/Val split: {train_count}/{val_count}")
    print(f"Dataset root: {out_root}")
    print(f"Data YAML: {out_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
