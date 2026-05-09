from pathlib import Path
import sys
import tempfile
import base64
from textwrap import dedent

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

import torch
import torch.nn as nn
from torchvision import models, transforms


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from roadcare_ai.scoring.priority_scoring import score_detections


# ------------------------------------------------------------
# Model paths
# ------------------------------------------------------------
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "weights" / "best.pt"
ROAD_VALIDATOR_WEIGHTS = PROJECT_ROOT / "models" / "weights" / "road_validator_mobilenetv2.pt"

VALID_ROAD_CLASS = "valid_road_surface"
ROAD_VALIDATOR_THRESHOLD = 0.70

HERO_IMAGE = PROJECT_ROOT / "app" / "streamlit" / "assets" / "road_damage.png"


# ------------------------------------------------------------
# Streamlit page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="RoadCare AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ------------------------------------------------------------
# HTML helper
# ------------------------------------------------------------
def html_block(html: str):
    """
    Render HTML safely without Streamlit/Markdown interpreting indentation
    as a code block.
    """
    clean_html = " ".join(dedent(html).strip().splitlines())
    st.markdown(clean_html, unsafe_allow_html=True)


# ------------------------------------------------------------
# Background image helper
# ------------------------------------------------------------
def image_to_base64(image_path: Path):
    if not image_path.exists():
        return ""

    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


hero_bg = image_to_base64(HERO_IMAGE)


# ------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------
st.markdown(
    f"""
<style>
.stApp {{
    background: linear-gradient(135deg, #050b14 0%, #0b1728 45%, #111827 100%);
    color: #f8fafc;
}}

.block-container {{
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}}

.roadcare-nav {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.9rem 1.2rem;
    border-radius: 18px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.22);
    margin-bottom: 1.2rem;
    box-shadow: 0 18px 45px rgba(0, 0, 0, 0.22);
}}

.roadcare-brand {{
    font-size: 1.1rem;
    font-weight: 900;
    letter-spacing: 0.08em;
    color: #f8fafc;
}}

.roadcare-links {{
    display: flex;
    gap: 1rem;
    color: #cbd5e1;
    font-size: 0.85rem;
    letter-spacing: 0.08em;
}}

.roadcare-hero {{
    position: relative;
    min-height: 570px;
    border-radius: 34px;
    overflow: hidden;
    padding: 4.5rem 3.6rem;
    background:
        linear-gradient(90deg, rgba(2, 6, 23, 0.92), rgba(15, 23, 42, 0.68), rgba(2, 6, 23, 0.18)),
        url("data:image/png;base64,{hero_bg}") center/cover no-repeat;
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 35px 90px rgba(0, 0, 0, 0.45);
    margin-bottom: 1.5rem;
}}

.roadcare-watermark {{
    position: absolute;
    right: 2rem;
    bottom: 1rem;
    font-size: 6rem;
    font-weight: 950;
    letter-spacing: -0.08em;
    color: rgba(255, 255, 255, 0.055);
    user-select: none;
    white-space: nowrap;
}}

.roadcare-hero-content {{
    position: relative;
    z-index: 2;
    max-width: 900px;
}}

.roadcare-badge {{
    display: inline-block;
    padding: 0.5rem 0.9rem;
    border-radius: 999px;
    background: rgba(34, 197, 94, 0.18);
    border: 1px solid rgba(34, 197, 94, 0.42);
    color: #bbf7d0;
    font-size: 0.9rem;
    font-weight: 800;
    margin-bottom: 1.15rem;
}}

.roadcare-title {{
    font-size: 4.45rem;
    line-height: 1.04;
    font-weight: 950;
    letter-spacing: -0.065em;
    margin: 0;
    color: #ffffff;
    text-shadow: 0 14px 38px rgba(0, 0, 0, 0.58);
}}

.roadcare-title-highlight {{
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}

.roadcare-subtitle {{
    margin-top: 1.35rem;
    max-width: 780px;
    color: #e0f2fe;
    font-size: 1.25rem;
    line-height: 1.75;
    text-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
}}

.roadcare-actions {{
    margin-top: 2rem;
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
}}

.roadcare-primary {{
    padding: 0.95rem 1.35rem;
    border-radius: 15px;
    font-weight: 900;
    color: #07111f;
    background: linear-gradient(135deg, #38bdf8, #22c55e);
    box-shadow: 0 18px 42px rgba(34, 197, 94, 0.28);
}}

.roadcare-secondary {{
    padding: 0.95rem 1.35rem;
    border-radius: 15px;
    font-weight: 800;
    color: #e2e8f0;
    background: rgba(15, 23, 42, 0.68);
    border: 1px solid rgba(226, 232, 240, 0.28);
}}

.glass-card {{
    border-radius: 24px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.20);
    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.28);
    padding: 1.25rem;
    margin-bottom: 1rem;
}}

.section-title {{
    font-size: 1.55rem;
    font-weight: 850;
    color: #f8fafc;
    margin-bottom: 0.35rem;
}}

.muted {{
    color: #94a3b8;
    line-height: 1.6;
}}

div[data-testid="stFileUploader"] {{
    background: rgba(15, 23, 42, 0.72);
    border: 1px dashed rgba(56, 189, 248, 0.42);
    border-radius: 22px;
    padding: 1rem;
}}

div[data-testid="stMetric"] {{
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    padding: 1rem;
    border-radius: 20px;
    box-shadow: 0 14px 35px rgba(0, 0, 0, 0.18);
}}

@media (max-width: 900px) {{
    .roadcare-title {{
        font-size: 2.75rem;
    }}

    .roadcare-hero {{
        padding: 2.2rem;
        min-height: 460px;
    }}

    .roadcare-links {{
        display: none;
    }}

    .roadcare-watermark {{
        font-size: 3.5rem;
    }}
}}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Model loading functions
# ------------------------------------------------------------
@st.cache_resource
def load_yolo_model(weights_path: str):
    return YOLO(weights_path)


@st.cache_resource
def load_road_validator(weights_path: str):
    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
    )

    idx_to_class = checkpoint["idx_to_class"]
    idx_to_class = {int(k): v for k, v in idx_to_class.items()}

    imgsz = checkpoint.get("imgsz", 224)
    num_classes = len(idx_to_class)

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return model, transform, idx_to_class


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def validate_road_image(image: Image.Image):
    if not ROAD_VALIDATOR_WEIGHTS.exists():
        return {
            "is_valid": True,
            "predicted_class": "validator_not_found",
            "confidence": 1.0,
            "message": "Road validator not found. Skipping validation.",
        }

    model, transform, idx_to_class = load_road_validator(str(ROAD_VALIDATOR_WEIGHTS))

    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_idx = int(torch.argmax(probabilities).item())
    predicted_class = idx_to_class[predicted_idx]
    confidence = float(probabilities[predicted_idx].item())

    is_valid = (
        predicted_class == VALID_ROAD_CLASS
        and confidence >= ROAD_VALIDATOR_THRESHOLD
    )

    return {
        "is_valid": is_valid,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "message": (
            "Valid road-surface image."
            if is_valid
            else "This does not look like a valid road-surface inspection image."
        ),
    }


def extract_detections(result, model):
    detections = []
    image_height, image_width = result.orig_shape

    if result.boxes is None:
        return detections, image_width, image_height

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        class_name = model.names[class_id]

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            }
        )

    return detections, image_width, image_height


def show_recommendation(priority: str, recommendation: str):
    if priority == "Critical":
        st.error(recommendation)
    elif priority == "High":
        st.warning(recommendation)
    elif priority == "Medium":
        st.info(recommendation)
    elif priority == "Low":
        st.success(recommendation)
    else:
        st.success(recommendation)


# ------------------------------------------------------------
# Website hero section
# ------------------------------------------------------------
html_block(
    """
    <div class="roadcare-nav">
        <div class="roadcare-brand">🛣️ ROADCARE AI</div>
        <div class="roadcare-links">
            <div>HOW IT WORKS</div>
            <div>ASSESS ROAD</div>
            <div>REPAIR PRIORITY</div>
        </div>
    </div>
    """
)

html_block(
    """
    <div class="roadcare-hero">
        <div class="roadcare-watermark">ROADCARE AI</div>

        <div class="roadcare-hero-content">
            <div class="roadcare-badge">🟢 Live Road Damage Assessment</div>

            <div class="roadcare-title">
                Rough roads should not wait.<br>
                <span class="roadcare-title-highlight">Let us detect damage and prioritize repairs.</span>
            </div>

            <div class="roadcare-subtitle">
                Upload a clear road-surface image. RoadCare AI validates the upload,
                detects potholes and cracks, estimates severity, and recommends maintenance priority.
            </div>

            <div class="roadcare-actions">
                <div class="roadcare-primary">Go to Road Assessment</div>
                <div class="roadcare-secondary">Potholes · Cracks · Priority Scoring</div>
            </div>
        </div>
    </div>
    """
)

html_block(
    """
    <div class="glass-card">
        <div class="section-title">Upload requirements</div>
        <div class="muted">
            Please upload only clear road-surface inspection images captured from a ground-level
            or vehicle-level view. Satellite images, map screenshots, indoor images, vehicle-only
            images, far-away traffic scenes, or very blurry/night images may give invalid results.
        </div>
    </div>
    """
)


# ------------------------------------------------------------
# Sidebar settings
# ------------------------------------------------------------
with st.sidebar:
    st.header("RoadCare AI Settings")

    weights_path = st.text_input(
        "YOLO weights path",
        value=str(DEFAULT_WEIGHTS),
    )

    confidence_threshold = st.slider(
        "YOLO confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.33,
        step=0.01,
    )

    st.info("Using the fine-tuned RoadCare AI model by default.")

    st.markdown("### Road validator")
    st.markdown(
        f"""
        Validator model:

        `{ROAD_VALIDATOR_WEIGHTS}`

        Required class: `{VALID_ROAD_CLASS}`  
        Minimum validator confidence: `{ROAD_VALIDATOR_THRESHOLD}`
        """
    )

    st.markdown("### Valid upload type")
    st.markdown(
        """
        Upload images where:
        - road surface is clearly visible
        - image is captured from ground-level or vehicle-level view
        - cracks or potholes would be visible if present

        Avoid:
        - satellite or map images
        - indoor/object/person images
        - vehicle-only images
        - very dark, blurry, or far-away road scenes
        """
    )

    st.markdown("### Damage classes")
    st.markdown(
        """
        | Code | Meaning |
        |---|---|
        | D00 | Longitudinal crack |
        | D10 | Transverse crack |
        | D20 | Alligator crack |
        | D40 | Pothole |
        """
    )


# ------------------------------------------------------------
# Model checks
# ------------------------------------------------------------
weights = Path(weights_path)

if not weights.exists():
    st.error(f"YOLO model weights not found: {weights}")
    st.stop()

if not ROAD_VALIDATOR_WEIGHTS.exists():
    st.warning(
        f"Road validator model not found: {ROAD_VALIDATOR_WEIGHTS}. "
        "The app will skip road-image validation and directly run YOLO detection."
    )


# ------------------------------------------------------------
# Image upload
# ------------------------------------------------------------
html_block(
    """
    <div class="glass-card">
        <div class="section-title">Assess road damage</div>
        <div class="muted">
            Upload an image and RoadCare AI will validate it before running damage detection.
        </div>
    </div>
    """
)

uploaded_file = st.file_uploader(
    "Upload a clear road-surface image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is None:
    st.info("Upload a road-surface image to start prediction.")
    st.stop()


# ------------------------------------------------------------
# Load uploaded image
# ------------------------------------------------------------
image = Image.open(uploaded_file).convert("RGB")

col1, col2 = st.columns(2)

with col1:
    html_block(
        """
        <div class="glass-card">
            <div class="section-title">Uploaded road image</div>
        </div>
        """
    )
    st.image(image, width="stretch")


# ------------------------------------------------------------
# Road-image validation
# ------------------------------------------------------------
validator_result = validate_road_image(image)

html_block(
    """
    <div class="glass-card">
        <div class="section-title">Road image validation</div>
    </div>
    """
)

if validator_result["is_valid"]:
    st.success(
        f"Valid road-surface image detected "
        f"({validator_result['predicted_class']}, "
        f"confidence: {validator_result['confidence']:.3f})"
    )
else:
    st.error(
        f"{validator_result['message']} "
        f"Detected class: {validator_result['predicted_class']} "
        f"with confidence {validator_result['confidence']:.3f}."
    )

    st.warning(
        "Please upload a clear road-surface image captured from a ground-level "
        "or vehicle-level view. The road surface should be clearly visible."
    )

    with col2:
        html_block(
            """
            <div class="glass-card">
                <div class="section-title">Detection output</div>
                <div class="muted">
                    YOLO damage detection was not run because the uploaded image failed road-image validation.
                </div>
            </div>
            """
        )

    st.stop()


# ------------------------------------------------------------
# Save temporary image for YOLO inference
# ------------------------------------------------------------
with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
    image.save(temp_file.name)
    temp_image_path = temp_file.name


# ------------------------------------------------------------
# Run YOLO prediction
# ------------------------------------------------------------
model = load_yolo_model(str(weights))

with st.spinner("Running road damage detection..."):
    results = model.predict(
        source=temp_image_path,
        conf=confidence_threshold,
        save=False,
        verbose=False,
    )

result = results[0]

detections, image_width, image_height = extract_detections(result, model)

priority_summary = score_detections(
    detections=detections,
    image_width=image_width,
    image_height=image_height,
)

annotated_image = result.plot()


# ------------------------------------------------------------
# Display prediction image
# ------------------------------------------------------------
with col2:
    html_block(
        """
        <div class="glass-card">
            <div class="section-title">Detection output</div>
        </div>
        """
    )
    st.image(annotated_image, channels="BGR", width="stretch")


# ------------------------------------------------------------
# Maintenance priority summary
# ------------------------------------------------------------
html_block(
    """
    <div class="glass-card">
        <div class="section-title">Maintenance priority summary</div>
    </div>
    """
)

m1, m2, m3 = st.columns(3)

m1.metric("Detected damages", priority_summary["damage_count"])
m2.metric("Overall severity score", priority_summary["overall_score"])
m3.metric("Priority", priority_summary["overall_priority"])

st.write("### Recommendation")
show_recommendation(
    priority_summary["overall_priority"],
    priority_summary["recommendation"],
)


# ------------------------------------------------------------
# Detection details
# ------------------------------------------------------------
if priority_summary["items"]:
    html_block(
        """
        <div class="glass-card">
            <div class="section-title">Detected damage details</div>
            <div class="muted">
                Each row corresponds to one detected road-damage region.
            </div>
        </div>
        """
    )

    df = pd.DataFrame(priority_summary["items"])

    display_columns = [
        "damage_code",
        "damage_name",
        "confidence",
        "area_ratio",
        "severity_score",
        "priority",
        "bbox",
    ]

    existing_columns = [col for col in display_columns if col in df.columns]

    st.dataframe(
        df[existing_columns],
        width="stretch",
    )

else:
    html_block(
        """
        <div class="glass-card">
            <div class="section-title">No visible damage detected</div>
            <div class="muted">
                No road damage was detected above the selected confidence threshold.
                If the image contains very small or faint defects, try lowering the confidence threshold slightly.
            </div>
        </div>
        """
    )