"""Carve a held-out test split out of the NEU-DET validation split.

The original `validation` split (360 images) was used both to pick the best epoch and to
report metrics. This script moves half of it (stratified by defect class) into `test`,
leaving the rest as `validation`. Re-train after running it: a checkpoint that already
saw all 360 images during epoch selection cannot give a clean test number.
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def class_of(stem: str) -> str:
    match = re.match(r"^(.*)_\d+$", stem)
    return match.group(1) if match else stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Split validation into validation + test.")
    parser.add_argument("--root", type=Path, default=Path("datasets/steel_defects/yolo"))
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_val = args.root / "images" / "validation"
    labels_val = args.root / "labels" / "validation"
    images_test = args.root / "images" / "test"
    labels_test = args.root / "labels" / "test"
    if images_test.exists() and any(images_test.iterdir()):
        raise SystemExit(f"{images_test} already has files; refusing to split twice.")
    if not images_val.is_dir():
        raise FileNotFoundError(f"Run scripts/prepare_yolo_dataset.py first ({images_val} missing).")

    groups: dict[str, list[Path]] = defaultdict(list)
    for image in sorted(images_val.iterdir()):
        if image.is_file():
            groups[class_of(image.stem)].append(image)

    rng = random.Random(args.seed)
    images_test.mkdir(parents=True, exist_ok=True)
    labels_test.mkdir(parents=True, exist_ok=True)
    moved = 0
    for name, images in sorted(groups.items()):
        rng.shuffle(images)
        for image in images[: round(len(images) * args.test_fraction)]:
            label = labels_val / f"{image.stem}.txt"
            if not label.is_file():
                print(f"WARN no label for {image.name}; skipped")
                continue
            shutil.move(str(image), images_test / image.name)
            shutil.move(str(label), labels_test / label.name)
            moved += 1
        print(f"{name}: {len(images)} -> test {round(len(images) * args.test_fraction)}")

    yaml = "train: images/train\nval: images/validation\ntest: images/test\nnames:\n" + "".join(
        f"  {i}: {name}\n" for i, name in enumerate(CLASSES)
    )
    (args.root / "data.yaml").write_text(yaml, encoding="utf-8")
    print(f"Moved {moved} images to test. data.yaml updated. Re-train before trusting any metric.")


if __name__ == "__main__":
    main()
