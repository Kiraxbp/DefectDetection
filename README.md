# IndustrialVision

NEU-DET steel defect detection project.

## Dataset preparation

The raw Pascal VOC dataset is stored at `datasets/steel_defects/NEUDET` with its original `train` and `validation` splits. Convert it to YOLO detection format with:

```powershell
python scripts/prepare_yolo_dataset.py
```

Output is written to `datasets/steel_defects/yolo` (`images/`, `labels/`, and `data.yaml`). Class IDs follow the six NEU-DET defect classes listed in the conversion script.

## Training

Install the training dependency:

```powershell
python -m pip install -r requirements.txt
```

Run a 50-epoch YOLOv8 Nano baseline:

```powershell
python scripts/train_yolo.py
```

Training results are saved under `runs/detect/neudet_yolov8n`. The best model checkpoint is `weights/best.pt` in that run folder.

## Inspection dashboard

Install the dashboard dependency, then run the app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a steel-surface image. The dashboard displays the annotated image, detected defects, a pass/fail screening result, and the validation metrics from the saved best checkpoint.
