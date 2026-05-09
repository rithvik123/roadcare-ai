from pathlib import Path
import argparse
import json
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "road_validator"
MODEL_OUT = PROJECT_ROOT / "models" / "weights" / "road_validator_mobilenetv2.pt"
CLASS_MAP_OUT = PROJECT_ROOT / "models" / "weights" / "road_validator_class_map.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Train road-surface image validator.")

    parser.add_argument("--data", type=str, default=str(DATA_ROOT))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.20)

    return parser.parse_args()


def build_transforms(imgsz: int):
    train_tfms = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    val_tfms = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return train_tfms, val_tfms


def build_model(num_classes: int):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)

    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)

    return epoch_loss, epoch_acc


def main():
    args = parse_args()

    data_root = Path(args.data)

    if not data_root.exists():
        raise FileNotFoundError(f"Validator dataset folder not found: {data_root}")

    train_tfms, val_tfms = build_transforms(args.imgsz)

    full_dataset = datasets.ImageFolder(
        root=str(data_root),
        transform=train_tfms,
    )

    print("Class mapping:")
    print(full_dataset.class_to_idx)

    num_total = len(full_dataset)
    num_val = int(num_total * args.val_ratio)
    num_train = num_total - num_val

    train_dataset, val_dataset = random_split(
        full_dataset,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(42),
    )

    # Use validation transforms for validation subset.
    val_dataset.dataset = copy.copy(full_dataset)
    val_dataset.dataset.transform = val_tfms

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(num_classes=len(full_dataset.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            print(f"New best validation accuracy: {best_val_acc:.4f}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_name": "mobilenet_v2",
        "model_state_dict": best_state,
        "class_to_idx": full_dataset.class_to_idx,
        "idx_to_class": {v: k for k, v in full_dataset.class_to_idx.items()},
        "imgsz": args.imgsz,
        "best_val_acc": best_val_acc,
    }

    torch.save(checkpoint, MODEL_OUT)

    with open(CLASS_MAP_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_to_idx": full_dataset.class_to_idx,
                "idx_to_class": {v: k for k, v in full_dataset.class_to_idx.items()},
            },
            f,
            indent=4,
        )

    print("\nTraining complete.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Validator model saved at: {MODEL_OUT}")
    print(f"Class map saved at: {CLASS_MAP_OUT}")


if __name__ == "__main__":
    main()