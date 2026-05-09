from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "RDD2022_India" / "India"

TRAIN_IMAGE_DIR = RAW_ROOT / "train" / "images"
XML_DIR = RAW_ROOT / "train" / "annotations" / "xmls"
TEST_IMAGE_DIR = RAW_ROOT / "test" / "images"

OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "yolo"
CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"

CLASS_MAP = {
    "D00": 0,  # Longitudinal crack
    "D10": 1,  # Transverse crack
    "D20": 2,  # Alligator crack
    "D40": 3,  # Pothole
}

VAL_RATIO = 0.20
RANDOM_SEED = 42
CLEAR_OLD_PROCESSED_DATA = True


def get_image_files(folder: Path):
    """
    Safely collect image files without double-counting on Windows.

    Earlier we used:
        .jpg, .jpeg, .png, .JPG, .JPEG, .PNG

    On Windows, file matching can behave case-insensitively,
    so the same image may be collected twice. This version avoids that.
    """
    valid_exts = {".jpg", ".jpeg", ".png"}
    files = []

    if not folder.exists():
        return files

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in valid_exts:
            files.append(path)

    return sorted(files)


def make_dirs():
    for split in ["train", "val", "test"]:
        (OUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def get_image_size(xml_path: Path, image_path: Path):
    """
    Read image width and height from XML if available.
    If not available, read directly from image file.
    """
    try:
        root = ET.parse(xml_path).getroot()
        size = root.find("size")

        if size is not None:
            width = int(size.find("width").text)
            height = int(size.find("height").text)

            if width > 0 and height > 0:
                return width, height

    except Exception:
        pass

    with Image.open(image_path) as img:
        return img.size


def voc_to_yolo_bbox(xmin, ymin, xmax, ymax, img_w, img_h):
    """
    Convert Pascal VOC bounding box to YOLO format.

    Pascal VOC:
        xmin, ymin, xmax, ymax

    YOLO:
        x_center, y_center, width, height

    All YOLO values are normalized between 0 and 1.
    """
    xmin = max(0, min(float(xmin), img_w))
    xmax = max(0, min(float(xmax), img_w))
    ymin = max(0, min(float(ymin), img_h))
    ymax = max(0, min(float(ymax), img_h))

    box_w = xmax - xmin
    box_h = ymax - ymin

    if box_w <= 0 or box_h <= 0:
        return None

    x_center = xmin + box_w / 2.0
    y_center = ymin + box_h / 2.0

    return (
        x_center / img_w,
        y_center / img_h,
        box_w / img_w,
        box_h / img_h,
    )


def convert_xml_to_yolo(xml_path: Path, image_path: Path):
    """
    Convert one XML annotation file into YOLO label lines.

    If an image has no valid damage annotations,
    this returns an empty list.
    """
    if not xml_path.exists():
        return []

    img_w, img_h = get_image_size(xml_path, image_path)

    root = ET.parse(xml_path).getroot()
    yolo_lines = []

    for obj in root.findall("object"):
        name_tag = obj.find("name")

        if name_tag is None or name_tag.text is None:
            continue

        class_name = name_tag.text.strip()

        if class_name not in CLASS_MAP:
            continue

        bbox = obj.find("bndbox")

        if bbox is None:
            continue

        xmin_tag = bbox.find("xmin")
        ymin_tag = bbox.find("ymin")
        xmax_tag = bbox.find("xmax")
        ymax_tag = bbox.find("ymax")

        if None in [xmin_tag, ymin_tag, xmax_tag, ymax_tag]:
            continue

        class_id = CLASS_MAP[class_name]

        yolo_bbox = voc_to_yolo_bbox(
            xmin=xmin_tag.text,
            ymin=ymin_tag.text,
            xmax=xmax_tag.text,
            ymax=ymax_tag.text,
            img_w=img_w,
            img_h=img_h,
        )

        if yolo_bbox is None:
            continue

        x_center, y_center, box_w, box_h = yolo_bbox

        line = f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
        yolo_lines.append(line)

    return yolo_lines


def copy_image_and_label(image_path: Path, split: str):
    """
    Copy image to YOLO image folder and create corresponding label file.
    """
    target_image_path = OUT_ROOT / "images" / split / image_path.name
    target_label_path = OUT_ROOT / "labels" / split / f"{image_path.stem}.txt"

    shutil.copy2(image_path, target_image_path)

    xml_path = XML_DIR / f"{image_path.stem}.xml"
    yolo_lines = convert_xml_to_yolo(xml_path, image_path)

    with open(target_label_path, "w", encoding="utf-8") as f:
        if yolo_lines:
            f.write("\n".join(yolo_lines))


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


def print_final_counts():
    print("\nFinal processed dataset counts:")

    for split in ["train", "val", "test"]:
        image_dir = OUT_ROOT / "images" / split
        label_dir = OUT_ROOT / "labels" / split

        image_count = len(list(image_dir.glob("*"))) if image_dir.exists() else 0
        label_count = len(list(label_dir.glob("*.txt"))) if label_dir.exists() else 0

        print(f"{split}: {image_count} images, {label_count} labels")


def main():
    print("Preparing RDD2022 India dataset for YOLO...")

    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {RAW_ROOT}")

    if not TRAIN_IMAGE_DIR.exists():
        raise FileNotFoundError(f"Train image folder not found: {TRAIN_IMAGE_DIR}")

    if not XML_DIR.exists():
        raise FileNotFoundError(f"XML annotation folder not found: {XML_DIR}")

    if CLEAR_OLD_PROCESSED_DATA and OUT_ROOT.exists():
        print(f"Removing old processed dataset: {OUT_ROOT}")
        shutil.rmtree(OUT_ROOT)

    make_dirs()

    train_images = get_image_files(TRAIN_IMAGE_DIR)

    if len(train_images) == 0:
        raise RuntimeError(f"No training images found in: {TRAIN_IMAGE_DIR}")

    random.seed(RANDOM_SEED)
    random.shuffle(train_images)

    val_count = int(len(train_images) * VAL_RATIO)

    val_images = train_images[:val_count]
    actual_train_images = train_images[val_count:]

    print(f"Total original train images: {len(train_images)}")
    print(f"New train split: {len(actual_train_images)}")
    print(f"New val split: {len(val_images)}")

    for img_path in tqdm(actual_train_images, desc="Creating train data"):
        copy_image_and_label(img_path, "train")

    for img_path in tqdm(val_images, desc="Creating val data"):
        copy_image_and_label(img_path, "val")

    if TEST_IMAGE_DIR.exists():
        test_images = get_image_files(TEST_IMAGE_DIR)
        print(f"Test images found: {len(test_images)}")

        for img_path in tqdm(test_images, desc="Copying test data"):
            target_image_path = OUT_ROOT / "images" / "test" / img_path.name
            target_label_path = OUT_ROOT / "labels" / "test" / f"{img_path.stem}.txt"

            shutil.copy2(img_path, target_image_path)

            # Test set usually has no annotations.
            # Empty label files are okay.
            with open(target_label_path, "w", encoding="utf-8"):
                pass

    else:
        print(f"Test image folder not found: {TEST_IMAGE_DIR}")

    write_data_yaml()
    print_final_counts()

    print("\nDataset preparation completed.")
    print(f"YOLO dataset saved at: {OUT_ROOT}")
    print(f"YOLO config saved at: {CONFIG_PATH}")


if __name__ == "__main__":
    main()