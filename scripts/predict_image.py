from pathlib import Path
import argparse
import json
import sys

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from roadcare_ai.scoring.priority_scoring import score_detections


def parse_args():
    parser = argparse.ArgumentParser(description="Run road damage prediction on one image.")

    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "models" / "weights" / "best.pt"),
        help="Path to trained YOLO weights.",
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input road image.",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "predictions"),
        help="Directory to save prediction output.",
    )

    return parser.parse_args()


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


def main():
    args = parse_args()

    weights_path = Path(args.weights)
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))

    results = model.predict(
        source=str(image_path),
        conf=args.conf,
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

    output_image_path = output_dir / f"{image_path.stem}_prediction.jpg"
    output_json_path = output_dir / f"{image_path.stem}_summary.json"

    cv2.imwrite(str(output_image_path), annotated_image)

    summary = {
        "image": str(image_path),
        "image_width": image_width,
        "image_height": image_height,
        "detections": detections,
        "priority_summary": priority_summary,
        "annotated_image": str(output_image_path),
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nPrediction complete.")
    print(f"Annotated image saved at: {output_image_path}")
    print(f"Summary JSON saved at: {output_json_path}")
    print(f"Overall priority: {priority_summary['overall_priority']}")
    print(f"Recommendation: {priority_summary['recommendation']}")


if __name__ == "__main__":
    main()