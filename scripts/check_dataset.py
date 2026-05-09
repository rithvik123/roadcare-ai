from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "data" / "processed" / "yolo"

CLASS_NAMES = {
    0: "D00_longitudinal_crack",
    1: "D10_transverse_crack",
    2: "D20_alligator_crack",
    3: "D40_pothole",
}


def count_files(folder: Path):
    if not folder.exists():
        return 0
    return len([p for p in folder.iterdir() if p.is_file()])


def count_labels(label_dir: Path):
    class_counter = Counter()
    empty_files = 0

    if not label_dir.exists():
        return class_counter, empty_files

    for label_file in label_dir.glob("*.txt"):
        text = label_file.read_text(encoding="utf-8").strip()

        if not text:
            empty_files += 1
            continue

        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                class_counter[class_id] += 1

    return class_counter, empty_files


def main():
    print("Checking YOLO dataset...\n")

    for split in ["train", "val", "test"]:
        image_dir = YOLO_ROOT / "images" / split
        label_dir = YOLO_ROOT / "labels" / split

        image_count = count_files(image_dir)
        label_count = count_files(label_dir)
        class_counter, empty_files = count_labels(label_dir)

        print(f"Split: {split}")
        print(f"Images: {image_count}")
        print(f"Labels: {label_count}")
        print(f"Empty label files: {empty_files}")
        print("Class counts:")

        for class_id, class_name in CLASS_NAMES.items():
            print(f"  {class_id} - {class_name}: {class_counter[class_id]}")

        print("-" * 50)


if __name__ == "__main__":
    main()