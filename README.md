# IndustrialVision

NEU-DET steel defect detection project.

## Dataset preparation

The raw Pascal VOC dataset is stored at `datasets/steel_defects/NEUDET` with its original `train` and `validation` splits. Convert it to YOLO detection format with:

```powershell
python scripts/prepare_yolo_dataset.py
```

Output is written to `datasets/steel_defects/yolo` (`images/`, `labels/`, and `data.yaml`; no absolute paths, so it works on any machine). The dataset folders are git-ignored; download NEU-DET yourself. Class IDs follow the six NEU-DET defect classes listed in the conversion script.

## Held-out test split

The original validation split was also used to pick the best epoch, so its metrics are optimistic. Carve out a test set, then re-train:

```powershell
python scripts/make_test_split.py
```

## Training

Install the training dependency:

```powershell
python -m pip install -r requirements.txt
```

Run a 50-epoch YOLOv8 Nano baseline:

```powershell
python scripts/train_yolo.py
```

Training results are saved under `runs/detect/neudet_yolov8n` (absolute project path, so no more nested `runs/detect/runs/detect`). Copy `weights/best.pt`, `results.csv` and `confusion_matrix_normalized.png` into `runs/best/`; the dashboard uses that folder, or the newest run if it is missing.

Per-class metrics for the dashboard:

```powershell
python scripts/evaluate.py --split val
python scripts/evaluate.py --split test
```

## Inspection dashboard

Install the dashboard dependency, then run the app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a steel-surface image. The dashboard displays the annotated image, detected defects, a pass/fail screening result, and the validation metrics from the saved best checkpoint.
