import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on cup dataset")
    parser.add_argument("--data", default="datasets/cup_yolo/data.yaml", help="Dataset YAML path")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO model")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="outputs/yolo_train")
    parser.add_argument("--name", default="cup_task1")
    args = parser.parse_args()

    ws_root = Path(__file__).resolve().parents[1]
    data_path = (ws_root / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    project_path = (ws_root / args.project).resolve() if not Path(args.project).is_absolute() else Path(args.project)

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project=str(project_path),
        name=args.name,
        exist_ok=True,
        workers=2,
        verbose=True,
    )

    best_path = project_path / args.name / "weights" / "best.pt"
    print(f"Best weights: {best_path}")


if __name__ == "__main__":
    main()
