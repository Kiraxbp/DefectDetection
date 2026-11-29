"""Evaluate a checkpoint and save per-class metrics next to it for the dashboard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-class evaluation of a YOLO checkpoint.")
    parser.add_argument("--weights", type=Path, default=Path("runs/best/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("datasets/steel_defects/yolo/data.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        plots=False,
        verbose=False,
    )
    box = metrics.box
    per_class = []
    for row, class_id in enumerate(box.ap_class_index):
        per_class.append(
            {
                "class": metrics.names[int(class_id)],
                "precision": float(box.p[row]),
                "recall": float(box.r[row]),
                "mAP50": float(box.ap50[row]),
                "mAP50-95": float(box.ap[row]),
            }
        )
    out = {
        "split": args.split,
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "mAP50": float(box.map50),
            "mAP50-95": float(box.map),
        },
        "per_class": per_class,
    }
    out_path = args.weights.parent / f"evaluation_{args.split}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
