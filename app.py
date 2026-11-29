from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent


def find_run_dir() -> Path | None:
    """Prefer the curated runs/best folder, else the newest training run with weights."""
    curated = PROJECT_ROOT / "runs" / "best"
    if (curated / "best.pt").is_file() and (curated / "results.csv").is_file():
        return curated
    candidates = [
        results.parent
        for results in (PROJECT_ROOT / "runs").rglob("results.csv")
        if (results.parent / "weights" / "best.pt").is_file()
    ]
    return max(candidates, key=lambda run: (run / "results.csv").stat().st_mtime, default=None)


RUN_DIR = find_run_dir()
if RUN_DIR is None:
    MODEL_PATH = RESULTS_PATH = None
else:
    MODEL_PATH = RUN_DIR / ("best.pt" if (RUN_DIR / "best.pt").is_file() else "weights/best.pt")
    RESULTS_PATH = RUN_DIR / "results.csv"


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


@st.cache_data
def load_metrics(results_path: str) -> dict[str, float]:
    results = pd.read_csv(results_path)
    results.columns = [column.strip() for column in results.columns]
    best = results.loc[results["metrics/mAP50-95(B)"].idxmax()]
    return {
        "Precision": float(best["metrics/precision(B)"]),
        "Recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50-95": float(best["metrics/mAP50-95(B)"]),
        "Best epoch": int(best["epoch"]),
    }


def format_detections(result, threshold: float) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if result.boxes is None:
        return rows
    names = result.names
    for box in result.boxes:
        confidence = float(box.conf[0])
        if confidence < threshold:
            continue
        class_id = int(box.cls[0])
        x1, y1, x2, y2 = (round(float(value), 1) for value in box.xyxy[0])
        rows.append(
            {
                "Defect": names[class_id],
                "Confidence": f"{confidence:.1%}",
                "Location": f"({x1}, {y1}) to ({x2}, {y2})",
            }
        )
    return rows


def prepare_for_neudet(image: Image.Image) -> Image.Image:
    """Match the grayscale, square image style used by the NEU-DET dataset."""
    grayscale = ImageOps.grayscale(image)
    return ImageOps.pad(
        grayscale,
        (200, 200),
        method=Image.Resampling.LANCZOS,
        color=0,
        centering=(0.5, 0.5),
    ).convert("RGB")


st.set_page_config(page_title="IndustrialVision", page_icon="🔍", layout="wide")
st.title("IndustrialVision")
st.caption("Steel surface defect inspection")

if MODEL_PATH is None or not MODEL_PATH.is_file() or not RESULTS_PATH.is_file():
    st.error("The trained model or its results are missing. Complete training before opening the dashboard.")
    st.stop()

metrics = load_metrics(str(RESULTS_PATH))
metric_columns = st.columns(4)
for column, label in zip(metric_columns, ("Precision", "Recall", "mAP50", "mAP50-95")):
    column.metric(label, f"{metrics[label]:.1%}")
st.caption(
    f"Validation metrics from the best checkpoint at epoch {metrics['Best epoch']}. "
    "The best epoch was chosen on this same split, so treat these as optimistic; "
    "see the held-out test numbers below when available."
)

for split in ("test", "val"):
    evaluation_path = RUN_DIR / f"evaluation_{split}.json"
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        with st.expander(f"Per-class metrics ({'held-out test' if split == 'test' else 'validation'} split)"):
            st.dataframe(pd.DataFrame(evaluation["per_class"]).set_index("class").style.format("{:.3f}"))
        break

confusion_path = RUN_DIR / "confusion_matrix_normalized.png"
if confusion_path.is_file():
    with st.expander("Normalized confusion matrix"):
        st.image(str(confusion_path))

with st.sidebar:
    st.header("Inspection settings")
    confidence = st.slider("Detection confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    normalize = st.checkbox("Normalize to NEU-DET format", value=True)
    st.caption("Converts the upload to grayscale and a padded 200×200 square before inspection.")
    st.caption("An image passes when no defect is detected at or above this confidence.")

upload = st.file_uploader("Upload a steel-surface image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if upload is None:
    st.info("Upload an image to begin inspection.")
    st.stop()

image = Image.open(upload).convert("RGB")
inspection_image = prepare_for_neudet(image) if normalize else image
model = load_model(str(MODEL_PATH))
with st.spinner("Inspecting image..."):
    result = model.predict(inspection_image, conf=confidence, verbose=False)[0]

detections = format_detections(result, confidence)
image_column, decision_column = st.columns((2, 1))
with image_column:
    caption = "Detected defects — normalized to NEU-DET format" if normalize else "Detected defects — original upload"
    st.image(result.plot(), channels="BGR", caption=caption)
with decision_column:
    if detections:
        st.error("FAIL — defect detected")
        st.write(f"{len(detections)} detection(s) at {confidence:.0%} confidence or higher.")
    else:
        st.success("PASS — no defect detected")
        st.write(f"No detections at {confidence:.0%} confidence or higher.")

if detections:
    st.subheader("Detected defects")
    st.dataframe(pd.DataFrame(detections), hide_index=True)

st.divider()
st.caption("Pass/fail is a screening result from this defect model. Review uncertain or safety-critical inspections manually.")
