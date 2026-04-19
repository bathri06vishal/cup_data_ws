# Cup Detection Work Summary (Simple)

## What Was Done
- Extracted frames from `videos/task1.mp4` at ~8 FPS.
- Created cup annotations in YOLO format (`.txt` per image).
- Built YOLO dataset (`train/val`) with `data.yaml`.
- Trained YOLOv8 model for cup detection.
- Updated video detection script to use trained YOLO weights.
- Kept fallback: if YOLO is missing, old circle-based detection still works.
- Generated final detected output video.

## Files Added
- `scripts/prepare_yolo_dataset.py` (frame extraction + YOLO label generation)
- `scripts/train_cup_yolo.py` (YOLO training runner)

## File Updated
- `scripts/cup_detect_video.py`
  - Loads YOLO model from:
    - `outputs/yolo_train/cup_task1/weights/best.pt`
  - Runs YOLO detection and draws cup boxes on video.
  - Falls back to circle detection if YOLO/weights unavailable.

## Important Output Paths
- Input video:
  - `videos/task1.mp4`
- Dataset:
  - `datasets/cup_yolo/`
- Trained weights (training run):
  - `outputs/yolo_train/cup_task1_fast/weights/best.pt`
- Weights copied to script-default path:
  - `outputs/yolo_train/cup_task1/weights/best.pt`
- Final output videos:
  - `outputs/task1_detected.mp4`
  - `outputs/task1_detected_h264.mp4`

## Result Snapshot
- Extracted frames: `314`
- Train/Val split: `251 / 63`
- Detection output: `1143 / 1253` frames detected
- Trained model quality (best): `mAP50 0.898`, `mAP50-95 0.689`

## Commands Used (for rerun)
```bash
python3 scripts/prepare_yolo_dataset.py --video videos/task1.mp4 --out datasets/cup_yolo --fps 8
python3 scripts/train_cup_yolo.py --data datasets/cup_yolo/data.yaml --model yolov8n.pt --epochs 8 --imgsz 416 --batch 8 --project outputs/yolo_train --name cup_task1_fast
cp outputs/yolo_train/cup_task1_fast/weights/best.pt outputs/yolo_train/cup_task1/weights/best.pt
python3 scripts/cup_detect_video.py
```
