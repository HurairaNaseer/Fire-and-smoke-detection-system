# 🔥 Fire & Smoke Detection System

Real-time fire and smoke detection using **YOLOv8 (Ultralytics)**, **OpenCV** and **Streamlit**.
Detects two classes, `fire` and `smoke`, from images, video files and a live webcam feed, with a visual alert banner and a sound alarm.

## Features

- **Upload Image:** original and annotated image side by side, with a table of detections.
- **Upload Video:** frame-by-frame processing with progress bar, alerts, and a downloadable annotated MP4.
- **Live Webcam Feed:** real-time detection with a pulsing alert banner (red for fire, grey for smoke) and FPS counter.
- **Sound alert:** three-beep alarm when fire or smoke is detected (can be turned off in the sidebar).
- **Sidebar controls:** mode selection, confidence threshold (0.10 to 1.00), sound toggle, weights path.
- **Dark theme** with custom CSS.

## Model performance

Trained on the Roboflow *Fire and Smoke* dataset (version 4, about 18,000 training images) with `yolov8s.pt`, 40 epochs, image size 640.

| Metric | Validation | Test |
|---|---|---|
| mAP50 | 90.9% | 90.2% |
| mAP50-95 | 68.9% | 68.3% |
| Precision | 93.0% | 92.2% |
| Recall | 82.5% | 82.1% |

| Class | mAP50 (test) |
|---|---|
| fire | 89.9% |
| smoke | 90.6% |

Recall is about 82%, so some fire or smoke can be missed. For safety use cases, keep the confidence threshold around 0.25 to 0.30.

## Project structure

```
fire-smoke-detection/
├── app.py                  # Streamlit app (image, video, webcam modes)
├── train_yolov8.ipynb      # Google Colab training notebook
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml         # dark theme + 500 MB upload limit
├── utils/
│   ├── __init__.py
│   ├── detector.py         # YOLOv8 wrapper + bounding box drawing
│   └── ui.py               # CSS, alert banners, metric cards
└── weights/
    └── best.pt             # trained model (not committed to git)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

## Run

1. Put your trained weights at `weights/best.pt`.
2. Start the app:

```bash
streamlit run app.py
```

3. Open http://localhost:8501.

## Training (Google Colab)

1. Open a new Colab notebook and set **Runtime > Change runtime type > T4 GPU**.
2. Install packages and mount Google Drive (so checkpoints survive disconnects):

```python
!pip install -q ultralytics roboflow
from google.colab import drive
drive.mount('/content/drive')
```

3. Download the dataset from Roboflow (YOLOv8 format). Enter your own API key when prompted and never share it publicly:

```python
from getpass import getpass
from roboflow import Roboflow

rf = Roboflow(api_key=getpass("Roboflow API key: "))
project = rf.workspace("rahuls-workspace-piv5l").project("fire-and-smoke-ct3ad")
dataset = project.version(4).download("yolov8")
DATA_YAML = f"{dataset.location}/data.yaml"
```

4. Train:

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data=DATA_YAML,
    epochs=40,
    imgsz=640,
    batch=16,
    patience=15,
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    close_mosaic=8,
    mixup=0.0,
    project="/content/drive/MyDrive/fire_runs",
    name="fire_smoke_v8s",
    exist_ok=True,
    save_period=3,
)
```

5. If Colab disconnects, reinstall, mount Drive, re-download the dataset and resume:

```python
YOLO("/content/drive/MyDrive/fire_runs/fire_smoke_v8s/weights/last.pt").train(resume=True)
```

6. Evaluate and download the weights:

```python
best = YOLO("/content/drive/MyDrive/fire_runs/fire_smoke_v8s/weights/best.pt")
m = best.val(data=DATA_YAML, split="test", imgsz=640)
print(m.box.map50, m.box.mp, m.box.mr)
```

Download `best.pt` from `MyDrive/fire_runs/fire_smoke_v8s/weights/` and place it in `weights/`.

## Usage tips

- **Confidence threshold:** lower values (0.25) catch more fires but may raise false alarms; higher values (0.40+) reduce false alarms but may miss fires.
- **Camera index:** `0` is the built-in webcam. Use `1` or `2` for an external USB camera.
- **Sound:** browsers only play audio after you click something on the page, so click the webcam toggle or the Start button first.
- **Video speed:** increase "Process every Nth frame" in the sidebar if processing is slow.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model weights not found` | Put `best.pt` inside the `weights/` folder |
| `Could not access the webcam` | Change the camera index, and close other apps using the camera |
| Streamlit errors about unknown arguments | Run `pip install -U streamlit` |
| Slow inference | No GPU detected, so it runs on CPU. Use video frame skipping |
| No alert banner although boxes appear | Class names must contain `fire` or `smoke` (handled in `utils/detector.py`) |

## Notes

- Webcam mode reads from the computer running Streamlit, so it is for local use. For a hosted deployment use `streamlit-webrtc`.
- This is a computer-vision aid and **not a certified safety system**. Do not rely on it as the only fire protection.

## Tech stack

Python · PyTorch · Ultralytics YOLOv8 · OpenCV · Streamlit · Pillow · NumPy
