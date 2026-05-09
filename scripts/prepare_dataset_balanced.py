from pathlib import Path
import random
import shutil
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = PROJECT_ROOT / "data" / "processed" / "yolo"
OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "yolo_balanced"
CONFIG_PATH = PROJECT_ROOT / "configs" / "data_balanced.yaml"

RANDOM_SEED = 42

# Keep all damaged images, but only this fraction of empty/no-damage images in train.
BACKGROUND_KEEP_RATIO = 0.35

CLASS_NAMES = {
    0: "D00_longitudinal_crack",
    1: "D10_transverse_crack",
    2: "D20_alligator_crack",
    3: "D40_pothole",
}


def make_dirs():
    for split in ["train", "val", "test"]:
        (OUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def find_image_for_label(split: str, label_path: Path):
    image_dir = SOURCE_ROOT / "images" / split

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        image_path = image_dir / f"{label_path.stem}{ext}"
        if image_path.exists():
            return image_path

    return None


def is_empty_label(label_path: Path):
    return label_path.stat().st_size == 0


def copy_pair(split: str, label_path: Path):
    image_path = find_image_for_label(split, label_path)

    if image_path is None:
        print(f"Warning: image not found for label: {label_path}")
        return False

    target_image_path = OUT_ROOT / "images" / split / image_path.name
    target_label_path = OUT_ROOT / "labels" / split / label_path.name

    shutil.copy2(image_path, target_image_path)
    shutil.copy2(label_path, target_label_path)

    return True


def copy_full_split(split: str):
    label_dir = SOURCE_ROOT / "labels" / split
    labels = sorted(label_dir.glob("*.txt"))

    copied = 0

    for label_path in labels:
        if copy_pair(split, label_path):
            copied += 1

    return copied


def prepare_balanced_train():
    label_dir = SOURCE_ROOT / "labels" / "train"

    all_labels = sorted(label_dir.glob("*.txt"))

    damaged_labels = []
    empty_labels = []

    for label_path in all_labels:
        if is_empty_label(label_path):
            empty_labels.append(label_path)
        else:
            damaged_labels.append(label_path)

    random.seed(RANDOM_SEED)
    random.shuffle(empty_labels)

    keep_empty_count = int(len(empty_labels) * BACKGROUND_KEEP_RATIO)
    selected_empty_labels = empty_labels[:keep_empty_count]

    selected_train_labels = damaged_labels + selected_empty_labels
    random.shuffle(selected_train_labels)

    copied = 0

    for label_path in selected_train_labels:
        if copy_pair("train", label_path):
            copied += 1

    print("Balanced train split created:")
    print(f"  Damaged images kept: {len(damaged_labels)}")
    print(f"  Empty images original: {len(empty_labels)}")
    print(f"  Empty images kept: {len(selected_empty_labels)}")
    print(f"  Total train images copied: {copied}")


def count_split(split: str):
    label_dir = OUT_ROOT / "labels" / split
    image_dir = OUT_ROOT / "images" / split

    labels = sorted(label_dir.glob("*.txt"))
    images = [p for p in image_dir.iterdir() if p.is_file()]

    empty_count = 0
    class_counter = Counter()

    for label_path in labels:
        text = label_path.read_text(encoding="utf-8").strip()

        if not text:
            empty_count += 1
            continue

        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                class_counter[class_id] += 1

    print(f"\nSplit: {split}")
    print(f"  Images: {len(images)}")
    print(f"  Labels: {len(labels)}")
    print(f"  Empty labels: {empty_count}")

    for class_id, class_name in CLASS_NAMES.items():
        print(f"  {class_id} - {class_name}: {class_counter[class_id]}")


def write_data_yaml():
    yaml_text = f"""path: {OUT_ROOT.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: D00_longitudinal_crack
  1: D10_transverse_crack
  2: D20_alligator_crack
  3: D40_pothole
"""

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(yaml_text)


def main():
    print("Creating balanced YOLO dataset...")

    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Source YOLO dataset not found: {SOURCE_ROOT}\n"
            f"Run this first: python scripts\\prepare_dataset.py"
        )

    if OUT_ROOT.exists():
        print(f"Removing old balanced dataset: {OUT_ROOT}")
        shutil.rmtree(OUT_ROOT)

    make_dirs()

    prepare_balanced_train()

    print("\nCopying full validation split...")
    val_count = copy_full_split("val")
    print(f"Validation images copied: {val_count}")

    print("\nCopying full test split...")
    test_count = copy_full_split("test")
    print(f"Test images copied: {test_count}")

    write_data_yaml()

    print("\nFinal balanced dataset summary:")
    count_split("train")
    count_split("val")
    count_split("test")

    print("\nBalanced dataset preparation completed.")
    print(f"Balanced dataset saved at: {OUT_ROOT}")
    print(f"Balanced YOLO config saved at: {CONFIG_PATH}")


if __name__ == "__main__":
    main()