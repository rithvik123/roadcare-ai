from pathlib import Path
import argparse
import shutil
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO model for RoadCare AI.")

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO model. Example: yolov8n.pt, yolov8s.pt",
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "data.yaml"),
        help="Path to YOLO data.yaml",
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", type=str, default="roadcare_yolov8n")
    parser.add_argument("--device", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)

    if not data_path.exists():
        raise FileNotFoundError(
            f"data.yaml not found: {data_path}\n"
            f"Run this first: python scripts\\prepare_dataset.py"
        )

    print("Starting YOLO training...")
    print(f"Model: {args.model}")
    print(f"Data: {data_path}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")

    model = YOLO(args.model)

    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=args.name,
        workers=0,       # safer on Windows
        exist_ok=True,
    )

    if args.device is not None:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    best_model_path = PROJECT_ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    target_model_path = PROJECT_ROOT / "models" / "weights" / "best.pt"

    if best_model_path.exists():
        target_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_path, target_model_path)
        print(f"\nBest model copied to: {target_model_path}")
    else:
        print("\nTraining finished, but best.pt was not found at expected location.")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()