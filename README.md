# AI-Based Sustainable Agriculture and Disease Detection Using Drone Imagery

A Streamlit application for collecting drone/field crop imagery, comparing images against a YOLOv8 disease dataset (and running custom `.pt` YOLOv8 inference), detecting crop diseases and severity, and recommending sustainable bio-pesticides and precision spot-spraying plans.

## Project Structure

- `app.py` — Multi-tab Streamlit UI (Image Collection, YOLOv8 Detection & Dataset Comparison, Sustainable Pesticide Recommender, YOLOv8 Dataset Manager)
- `src/dataset_manager.py` — Drone image collection storage (`data/collected/`) and YOLOv8 dataset parser/importer (`data/yolo_dataset/`)
- `src/detector.py` — Dual-mode YOLOv8 inference (`ultralytics`) + YOLOv8 reference dataset visual comparison & HSV lesion segmentation
- `src/recommender.py` — Sustainable pesticide, bio-control, IPM, and spot-spraying dosage calculator
- `src/knowledge_base.py` & `data/pesticide_kb.json` — Crop disease and eco-friendly pesticide knowledge base
- `models/` — Place custom-trained YOLOv8 `.pt` weights here (or upload directly in the app sidebar)

## Setup & Run

```powershell
# Using uv (recommended with Python 3.12)
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
streamlit run app.py
```

## Plugging in Your Own YOLOv8 Dataset or Model

1. **Custom YOLOv8 Dataset**: In Tab 4 (**YOLOv8 Dataset Manager**), upload a YOLOv8 `.zip` archive containing `data.yaml`, `images/`, and `labels/` (e.g., exported from Roboflow).
2. **Custom YOLOv8 Weights**: In the sidebar, upload your trained `.pt` weights file (e.g., `best.pt`), or drop it into `models/`.
