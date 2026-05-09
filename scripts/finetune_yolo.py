from pathlib import Path
import argparse
import shutil
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune an already trained YOLO model for RoadCare AI."
    )

    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "models" / "weights" / "roadcare_yolov8s_100_best.pt"),
        help="Path to existing trained YOLO weights.",
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "data.yaml"),
        help="Path to YOLO data.yaml.",
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--name", type=str, default="roadcare_yolov8s_finetune")

    # Gentle fine-tuning settings
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0003)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--erasing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=25)

    return parser.parse_args()


def main():
    args = parse_args()

    weights_path = Path(args.weights)
    data_path = Path(args.data)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_path}")

    print("Starting RoadCare AI fine-tuning...")
    print(f"Weights: {weights_path}")
    print(f"Data: {data_path}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Initial LR: {args.lr0}")
    print(f"Random erasing: {args.erasing}")

    model = YOLO(str(weights_path))

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=args.name,
        workers=0,
        exist_ok=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        erasing=args.erasing,
        patience=args.patience,
    )

    best_model_path = (
        PROJECT_ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    )

    target_model_path = PROJECT_ROOT / "models" / "weights" / f"{args.name}_best.pt"
    default_best_path = PROJECT_ROOT / "models" / "weights" / "best.pt"

    if best_model_path.exists():
        target_model_path.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(best_model_path, target_model_path)
        shutil.copy2(best_model_path, default_best_path)

        print(f"\nFine-tuned model saved at: {target_model_path}")
        print(f"Default best model updated at: {default_best_path}")
    else:
        print("\nFine-tuning finished, but best.pt was not found.")

    print("\nFine-tuning complete.")


if __name__ == "__main__":
    main()