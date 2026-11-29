from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
RUN_DIR = PROJECT_ROOT / "runs" / "detect" / "runs" / "detect" / "neudet_yolov8n-2"
MODEL_PATH = RUN_DIR / "weights" / "best.pt"
RESULTS_PATH = RUN_DIR / "results.csv"


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


@st.cache_data
def load_metrics(results_path: str) -> dict[str, float]:
    results = pd.read_csv(results_path)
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

if not MODEL_PATH.is_file() or not RESULTS_PATH.is_file():
    st.error("The trained model or its results are missing. Complete training before opening the dashboard.")
    st.stop()

metrics = load_metrics(str(RESULTS_PATH))
metric_columns = st.columns(4)
for column, label in zip(metric_columns, ("Precision", "Recall", "mAP50", "mAP50-95")):
    column.metric(label, f"{metrics[label]:.1%}")
st.caption(f"Validation metrics from the best checkpoint at epoch {metrics['Best epoch']}.")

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
    st.dataframe(pd.DataFrame(detections), hide_index=True, use_container_width=True)

st.divider()
st.caption("Pass/fail is a screening result from this defect model. Review uncertain or safety-critical inspections manually.")
