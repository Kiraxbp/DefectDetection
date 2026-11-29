from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def image_index(image_root: Path) -> dict[str, Path]:
    """Index nested class folders once, keyed by filename."""
    index: dict[str, Path] = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.name in index:
                raise ValueError(f"Duplicate image filename: {path.name}")
            index[path.name] = path
    return index


def convert_box(obj: ET.Element, width: int, height: int) -> tuple[int, float, float, float, float] | None:
    name = (obj.findtext("name") or "").strip()
    if name not in CLASSES:
        return None
    box = obj.find("bndbox")
    if box is None:
        return None
    try:
        xmin, ymin = float(box.findtext("xmin", "")), float(box.findtext("ymin", ""))
        xmax, ymax = float(box.findtext("xmax", "")), float(box.findtext("ymax", ""))
    except ValueError:
        return None
    # VOC coordinates are 1-based; clamp to image bounds before normalization.
    xmin, ymin = min(max(xmin - 1, 0), width), min(max(ymin - 1, 0), height)
    xmax, ymax = min(max(xmax - 1, 0), width), min(max(ymax - 1, 0), height)
    if xmax <= xmin or ymax <= ymin:
        return None
    return CLASSES.index(name), ((xmin + xmax) / 2) / width, ((ymin + ymax) / 2) / height, (xmax - xmin) / width, (ymax - ymin) / height


def convert_split(source: Path, output: Path, split: str) -> Counter:
    annotations, images = source / split / "annotations", source / split / "images"
    if not annotations.is_dir() or not images.is_dir():
        raise FileNotFoundError(f"Expected {annotations} and {images}")
    lookup = image_index(images)
    stats: Counter = Counter()
    out_images, out_labels = output / "images" / split, output / "labels" / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    for xml_path in sorted(annotations.glob("*.xml")):
        stats["xml_files"] += 1
        try:
            root = ET.parse(xml_path).getroot()
            filename = root.findtext("filename") or xml_path.stem
            image_name = Path(filename).name
            image_path = lookup.get(image_name)
            if image_path is None and not Path(image_name).suffix:
                image_path = lookup.get(f"{image_name}.jpg")
            if image_path is None:
                stats["missing_images"] += 1
                continue
            width, height = int(root.findtext("size/width", "0")), int(root.findtext("size/height", "0"))
            if width <= 0 or height <= 0:
                stats["invalid_dimensions"] += 1
                continue
            lines = []
            for obj in root.findall("object"):
                converted = convert_box(obj, width, height)
                if converted is None:
                    stats["invalid_or_unknown_boxes"] += 1
                    continue
                class_id, xc, yc, bw, bh = converted
                lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                stats[f"class:{CLASSES[class_id]}"] += 1
            if not lines:
                stats["images_without_valid_boxes"] += 1
                continue
            shutil.copy2(image_path, out_images / image_path.name)
            (out_labels / f"{image_path.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats["images_converted"] += 1
            stats["boxes_converted"] += len(lines)
        except (ET.ParseError, OSError, ValueError) as exc:
            stats["failed_xml"] += 1
            print(f"WARN {xml_path}: {exc}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert NEU-DET Pascal VOC XML annotations to YOLO format.")
    parser.add_argument("--source", type=Path, default=Path("datasets/steel_defects/NEUDET"))
    parser.add_argument("--output", type=Path, default=Path("datasets/steel_defects/yolo"))
    args = parser.parse_args()
    for split in ("train", "validation"):
        stats = convert_split(args.source, args.output, split)
        print(f"{split}: " + ", ".join(f"{key}={value}" for key, value in sorted(stats.items())))
    # No absolute `path:` -- ultralytics resolves splits relative to this yaml's folder,
    # so the file works on any machine. `test` is added by scripts/make_test_split.py.
    yaml = "train: images/train\nval: images/validation\nnames:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    (args.output / "data.yaml").write_text(yaml, encoding="utf-8")
    print(f"Wrote {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()

