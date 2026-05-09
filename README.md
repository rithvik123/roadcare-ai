# 🛣️ RoadCare AI  
## Road Damage Detection and Maintenance Prioritization

<p align="center">
  <img src="app/streamlit/assets/road_damage.png" alt="RoadCare AI Hero Image" width="900"/>
</p>

<p align="center">
  <b>Rough roads should not wait. Let us detect damage and prioritize repairs.</b>
</p>

---

## 📌 Overview

**RoadCare AI** is an end-to-end computer vision project that detects visible road damage from road-surface images and converts the detections into maintenance-priority recommendations.

The project combines:

- a **road-image validator** to check whether the uploaded image is suitable for road-damage detection,
- a **fine-tuned YOLOv8s object detection model** to detect cracks and potholes,
- a **priority scoring module** to convert detections into repair urgency,
- and a **Streamlit web application** for interactive use.

The main goal is not only to detect road damage, but also to answer a practical maintenance question:

> Which road sections should be inspected or repaired first?

---

## 🚀 Project Demo

RoadCare AI takes a road-surface image as input and returns:

- detected road-damage regions,
- damage class,
- confidence score,
- bounding-box information,
- severity score,
- maintenance priority,
- and repair recommendation.

The full workflow is:

```text
Road image upload
        ↓
Road-image validation
        ↓
YOLOv8s road-damage detection
        ↓
Severity scoring
        ↓
Maintenance-priority recommendation
```

---

## 🧠 Why This Project?

Road inspection is usually manual, slow, subjective, and difficult to scale. Civic bodies, road-maintenance teams, and infrastructure companies often need to decide which damaged road sections require immediate attention.

RoadCare AI provides a prototype workflow where a single road image can be converted into an interpretable maintenance-priority output.

Instead of only saying:

```text
Damage detected
```

the system gives a more useful operational output:

```text
Critical priority — Immediate repair recommended.
```

This makes the project more practical for civic-tech, infrastructure monitoring, and road-maintenance prioritization.

---

## ✨ Key Features

- Upload road images through a Streamlit web app
- Validate whether the uploaded image is a valid road-surface image
- Reject invalid images before YOLO inference
- Detect road cracks and potholes using YOLOv8s
- Support four RDD-style road-damage classes
- Compute severity score from damage type, confidence, and bounding-box area
- Assign maintenance priority:
  - No damage
  - Low
  - Medium
  - High
  - Critical
- Display annotated detection images
- Display detailed prediction table
- Generate JSON summaries for each prediction
- Include sample results directly in the README

---

## 🧩 System Architecture

```text
User uploads image
        ↓
Streamlit web interface
        ↓
Road image validator
        ↓
If invalid:
    Reject upload and show warning
        ↓
If valid:
    Run YOLOv8s road-damage detector
        ↓
Extract detections
        ↓
Priority scoring module
        ↓
Display:
    - Annotated image
    - Damage table
    - Severity score
    - Maintenance priority
    - Repair recommendation
```

---

## 🖼️ Web App Interface

The Streamlit app includes:

- website-style landing hero section,
- road image upload,
- road-image validation output,
- YOLO detection output,
- maintenance-priority summary,
- detected damage details table,
- upload guidance for valid road-surface images.

The Streamlit web application is implemented in:

```text
app/streamlit/streamlit_app.py
```

This file contains the website interface, road-image validation step, YOLO damage detection step, and maintenance-priority display.

The hero background image used by the app is located at:

```text
app/streamlit/assets/road_damage.png
```

---

## 🌐 Streamlit Web App Preview

RoadCare AI includes a Streamlit-based web interface with a landing-page style layout, road-image validation, YOLO detection output, and maintenance-priority summary.

### Landing Page

<p align="center">
  <img src="docs/assets/website_home.png" alt="RoadCare AI Streamlit Landing Page" width="900"/>
</p>

Image path:

```text
docs/assets/website_home.png
```

### Prediction Output

<p align="center">
  <img src="docs/assets/website_prediction.png" alt="RoadCare AI Prediction Output" width="900"/>
</p>

Image path:

```text
docs/assets/website_prediction.png
```

> If the above screenshots do not appear, save your website screenshots using the exact filenames `website_home.png` and `website_prediction.png` inside `docs/assets/`.

---

## 🧠 Models Used

### 1. Road Damage Detector

The main road-damage detector is a fine-tuned **YOLOv8s** model.

The selected final detector is stored at:

```text
models/weights/best.pt
```

It detects the following road-damage categories:

| Class Code | Damage Type |
|---|---|
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

---

### 2. Road Image Validator

Before YOLO inference, the uploaded image is passed through a **MobileNetV2 binary classifier**.

The validator checks whether the uploaded image is a valid road-surface inspection image.

The validator model is stored at:

```text
models/weights/road_validator_mobilenetv2.pt
```

The validator class map is stored at:

```text
models/weights/road_validator_class_map.json
```

Validator classes:

| Class | Meaning |
|---|---|
| invalid_image | Not suitable for RoadCare AI |
| valid_road_surface | Valid road-surface inspection image |

The validator helps reject invalid uploads such as:

- indoor images,
- animal images,
- random object images,
- satellite-style images,
- non-road images,
- and other unsuitable inputs.

---

## 📊 Final Model Performance

### YOLOv8s Fine-tuned Road Damage Detector

The selected final YOLOv8s model achieved:

| Metric | Value |
|---|---:|
| Precision | 0.448 |
| Recall | 0.419 |
| mAP50 | 0.367 |
| mAP50-95 | 0.156 |

The fine-tuned YOLOv8s model was selected because it gave the best practical balance between recall, pothole detection, and visual output quality among the tested models.

---

### Road Image Validator Dataset

The road-image validator was trained as a binary classifier:

```text
valid_road_surface vs invalid_image
```

The validator dataset contained:

| Class | Number of Images |
|---|---:|
| valid_road_surface | 1000 |
| invalid_image | 1000 |

The invalid-image class was built using a mixture of:

- pet/animal images,
- general object images,
- CIFAR100 generic images,
- and EuroSAT satellite-style images.

---

## 🖼️ RoadCare AI Results

This section shows sample outputs from the final RoadCare AI pipeline.

Each example contains:

- the original road-surface image,
- the YOLOv8s detection output,
- the predicted maintenance priority,
- and the saved JSON summary path.

---

## 📊 Result Summary

| Example | Image ID | Predicted Priority | Input Image Path | Detection Output Path | JSON Summary Path |
|---|---|---|---|---|---|
| 1 | India_000027 | Critical | `docs/assets/sample_input_India_000027.jpg` | `docs/assets/sample_prediction_India_000027.jpg` | `docs/assets/sample_summary_India_000027.json` |
| 2 | India_000052 | Critical | `docs/assets/sample_input_India_000052.jpg` | `docs/assets/sample_prediction_India_000052.jpg` | `docs/assets/sample_summary_India_000052.json` |
| 3 | India_000054 | Critical | `docs/assets/sample_input_India_000054.jpg` | `docs/assets/sample_prediction_India_000054.jpg` | `docs/assets/sample_summary_India_000054.json` |
| 4 | India_000057 | High | `docs/assets/sample_input_India_000057.jpg` | `docs/assets/sample_prediction_India_000057.jpg` | `docs/assets/sample_summary_India_000057.json` |
| 5 | India_000071 | Critical | `docs/assets/sample_input_India_000071.jpg` | `docs/assets/sample_prediction_India_000071.jpg` | `docs/assets/sample_summary_India_000071.json` |

---

### Example 1 — Critical Priority

**Input image path**

```text
docs/assets/sample_input_India_000027.jpg
```

**Detection output path**

```text
docs/assets/sample_prediction_India_000027.jpg
```

**Summary JSON path**

```text
docs/assets/sample_summary_India_000027.json
```

| Input Road Image | RoadCare AI Detection Output |
|---|---|
| <img src="docs/assets/sample_input_India_000027.jpg" width="420"/> | <img src="docs/assets/sample_prediction_India_000027.jpg" width="420"/> |

---

### Example 2 — Critical Priority

**Input image path**

```text
docs/assets/sample_input_India_000052.jpg
```

**Detection output path**

```text
docs/assets/sample_prediction_India_000052.jpg
```

**Summary JSON path**

```text
docs/assets/sample_summary_India_000052.json
```

| Input Road Image | RoadCare AI Detection Output |
|---|---|
| <img src="docs/assets/sample_input_India_000052.jpg" width="420"/> | <img src="docs/assets/sample_prediction_India_000052.jpg" width="420"/> |

---

### Example 3 — Critical Priority

**Input image path**

```text
docs/assets/sample_input_India_000054.jpg
```

**Detection output path**

```text
docs/assets/sample_prediction_India_000054.jpg
```

**Summary JSON path**

```text
docs/assets/sample_summary_India_000054.json
```

| Input Road Image | RoadCare AI Detection Output |
|---|---|
| <img src="docs/assets/sample_input_India_000054.jpg" width="420"/> | <img src="docs/assets/sample_prediction_India_000054.jpg" width="420"/> |

---

### Example 4 — High Priority

**Input image path**

```text
docs/assets/sample_input_India_000057.jpg
```

**Detection output path**

```text
docs/assets/sample_prediction_India_000057.jpg
```

**Summary JSON path**

```text
docs/assets/sample_summary_India_000057.json
```

| Input Road Image | RoadCare AI Detection Output |
|---|---|
| <img src="docs/assets/sample_input_India_000057.jpg" width="420"/> | <img src="docs/assets/sample_prediction_India_000057.jpg" width="420"/> |

---

### Example 5 — Critical Priority

**Input image path**

```text
docs/assets/sample_input_India_000071.jpg
```

**Detection output path**

```text
docs/assets/sample_prediction_India_000071.jpg
```

**Summary JSON path**

```text
docs/assets/sample_summary_India_000071.json
```

| Input Road Image | RoadCare AI Detection Output |
|---|---|
| <img src="docs/assets/sample_input_India_000071.jpg" width="420"/> | <img src="docs/assets/sample_prediction_India_000071.jpg" width="420"/> |

---

## 🧾 Result Output Format

For every prediction, RoadCare AI saves two main outputs:

```text
1. Annotated detection image
2. JSON summary file
```

The JSON summary contains information such as:

```text
damage_count
overall_score
overall_priority
recommendation
detected damage type
confidence
bounding box
severity score
```

Example output paths:

```text
docs/assets/sample_prediction_India_000027.jpg
docs/assets/sample_summary_India_000027.json
```

These files make the project easy to inspect directly from GitHub without running the app locally.

---

## 🧮 Maintenance Priority Scoring

RoadCare AI computes a maintenance-priority score using:

- damage class,
- detection confidence,
- bounding-box area ratio,
- and severity weighting.

The final output can be:

| Priority | Meaning |
|---|---|
| No damage | No visible road damage detected |
| Low | Minor damage |
| Medium | Monitor and plan repair |
| High | Schedule maintenance soon |
| Critical | Immediate inspection or repair recommended |

Example recommendation:

```text
Critical — Immediate repair recommended. Road section should be inspected urgently.
```

---

## 📁 Project Structure

```text
roadcare-ai/
│
├── app/
│   └── streamlit/
│       ├── streamlit_app.py
│       └── assets/
│           └── road_damage.png
│
├── configs/
│   ├── data.yaml
│   └── data_balanced.yaml
│
├── docs/
│   └── assets/
│       ├── website_home.png
│       ├── website_prediction.png
│       ├── sample_input_India_000027.jpg
│       ├── sample_prediction_India_000027.jpg
│       ├── sample_summary_India_000027.json
│       ├── sample_input_India_000052.jpg
│       ├── sample_prediction_India_000052.jpg
│       ├── sample_summary_India_000052.json
│       └── ...
│
├── models/
│   └── weights/
│       ├── best.pt
│       ├── road_validator_mobilenetv2.pt
│       └── road_validator_class_map.json
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── prepare_dataset_balanced.py
│   ├── check_dataset.py
│   ├── train_yolo.py
│   ├── finetune_yolo.py
│   ├── predict_image.py
│   ├── download_invalid_images.py
│   ├── download_more_invalid_images.py
│   └── train_road_validator.py
│
├── src/
│   └── roadcare_ai/
│       ├── data/
│       ├── inference/
│       ├── models/
│       ├── scoring/
│       │   └── priority_scoring.py
│       └── utils/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/rithvik123/roadcare-ai.git
cd roadcare-ai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Streamlit Web App

From the project root:

```bash
streamlit run app/streamlit/streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

Upload a clear road-surface image. The app will first validate the upload and then run road-damage detection.

---

## ✅ Valid Upload Type

Upload images where:

- road surface is clearly visible,
- image is captured from ground-level or vehicle-level view,
- cracks or potholes would be visible if present,
- image is not too blurry, dark, or heavily obstructed.

Avoid uploading:

- satellite images,
- map screenshots,
- indoor images,
- animal/person/object images,
- vehicle-only images,
- far-away traffic scenes,
- very blurry images,
- night images.

---

## 🧪 Command-Line Inference

Run prediction on a single image:

```bash
python scripts/predict_image.py \
    --weights models/weights/best.pt \
    --image path/to/road_image.jpg \
    --conf 0.33 \
    --output-dir outputs/predictions
```

For Windows PowerShell:

```powershell
python scripts\predict_image.py `
    --weights models\weights\best.pt `
    --image data\processed\yolo\images\val\India_000027.jpg `
    --conf 0.33 `
    --output-dir outputs\predictions
```

The script saves:

```text
annotated prediction image
summary JSON file
```

---

## 🛠️ Training Pipeline

The repository contains scripts for reproducing the full training workflow.

### 1. Prepare YOLO Dataset

```powershell
python scripts\prepare_dataset.py
python scripts\check_dataset.py
```

This converts RDD2022 India XML annotations into YOLO format.

### 2. Train YOLOv8s Detector

```powershell
python scripts\train_yolo.py `
    --model yolov8s.pt `
    --data configs\data.yaml `
    --epochs 100 `
    --imgsz 640 `
    --batch 8 `
    --name roadcare_yolov8s_100 `
    --device 0
```

### 3. Balanced Dataset Experiment

```powershell
python scripts\prepare_dataset_balanced.py
```

This creates a balanced dataset experiment by keeping all damaged images and reducing background-only images.

### 4. Fine-tune YOLOv8s

```powershell
python scripts\finetune_yolo.py `
    --weights models\weights\roadcare_yolov8s_100_best.pt `
    --data configs\data.yaml `
    --epochs 50 `
    --imgsz 640 `
    --batch 8 `
    --name roadcare_yolov8s_finetune_lr3e4_noerase `
    --device 0
```

The final selected detector is copied to:

```text
models/weights/best.pt
```

### 5. Prepare Invalid Images for Validator

```powershell
python scripts\download_invalid_images.py
python scripts\download_more_invalid_images.py
```

These scripts prepare invalid examples such as pet images, object images, generic images, and satellite-style images.

### 6. Train Road Image Validator

```powershell
python scripts\train_road_validator.py --epochs 10 --batch 32
```

This saves:

```text
models/weights/road_validator_mobilenetv2.pt
models/weights/road_validator_class_map.json
```

---

## 📦 Dataset

The main detector uses **RDD2022 India road-damage images**.

The raw and processed datasets are not included in this repository because of size constraints.

The following folders are ignored by Git:

```text
data/raw/
data/external/
data/processed/
data/road_validator/
runs/
outputs/
```

Expected raw RDD2022 India folder structure:

```text
data/raw/RDD2022_India/
└── India/
    ├── train/
    │   ├── images/
    │   └── annotations/
    │       └── xmls/
    └── test/
        └── images/
```

---

## 🔬 Experiments Performed

The following model experiments were performed:

| Model | Purpose |
|---|---|
| YOLOv8n baseline | Lightweight initial baseline |
| YOLOv8s standard training | Stronger detector |
| YOLOv8s balanced training | Dataset balancing experiment |
| YOLOv8s 768 fine-tuning | Higher image-size experiment |
| YOLOv8s gentle fine-tuning | Final selected detector |
| MobileNetV2 validator | Road-image validation before YOLO |

The final selected detector was the fine-tuned YOLOv8s model.

---

## 🚧 Limitations

This project is a functional prototype and portfolio-grade ML application. It is not yet a production-grade municipal road-inspection system.

Current limitations:

- India-only RDD2022 data was used for the main detector.
- Some road-damage classes have very few examples.
- Thin cracks and faint defects are difficult to detect.
- The road-image validator needs more hard invalid examples.
- The detector may miss small damage or generate false positives in challenging scenes.
- Bounding boxes are less precise for irregular cracks and potholes.

---

## 🔮 Future Improvements

Possible improvements:

- Add more countries from RDD2022 for better generalization.
- Add more D10 transverse crack examples.
- Use segmentation models for precise damage area estimation.
- Add GPS/location metadata support.
- Add batch upload for road-inspection surveys.
- Build a map-based repair-priority dashboard.
- Add class-specific confidence thresholds.
- Add more hard invalid examples for validator training.
- Deploy the app on cloud infrastructure.

---

## 🧾 Tech Stack

- Python
- PyTorch
- Torchvision
- Ultralytics YOLOv8
- Streamlit
- OpenCV
- Pandas
- PIL
- RDD2022 road-damage dataset

---

## 👤 Author

**Rithvik Yarroju**

- GitHub: [rithvik123](https://github.com/rithvik123)
- LinkedIn: [Rithvik Yarroju](https://www.linkedin.com/in/rithvik-yarroju-0b4056136/)

---

## 📌 Project Status

RoadCare AI currently supports:

- road-image validation,
- road-damage detection,
- severity scoring,
- maintenance-priority recommendation,
- Streamlit web application,
- command-line inference,
- and sample result visualization in README.

The project is ready to be used as an end-to-end computer vision portfolio project.