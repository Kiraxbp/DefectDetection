from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 detector on NEU-DET.")
    parser.add_argument("--data", type=Path, default=Path("datasets/steel_defects/yolo/data.yaml"))
    parser.add_argument("--model", default="yolov8n.pt", help="Base model or checkpoint path.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1, help="-1 automatically chooses a safe batch size.")
    parser.add_argument("--device", default=None, help="CUDA device, 'cpu', or omit for automatic selection.")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "detect")
    parser.add_argument("--name", default="neudet_yolov8n")
    args = parser.parse_args()

    data_path = args.data.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        # Must be absolute: ultralytics re-roots relative project paths under runs/detect,
        # which is what created runs/detect/runs/detect/... before.
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=False,
        seed=42,
        pretrained=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
