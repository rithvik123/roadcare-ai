from pathlib import Path
from PIL import Image
from tqdm import tqdm

from torchvision.datasets import Caltech101, CIFAR100, EuroSAT


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"
INVALID_DIR = PROJECT_ROOT / "data" / "road_validator" / "invalid_image"

NUM_CALTECH_IMAGES = 300
NUM_CIFAR_IMAGES = 300
NUM_EUROSAT_IMAGES = 100


def save_pil_image(img: Image.Image, dst_path: Path):
    img = img.convert("RGB")
    img.save(dst_path, quality=95)


def existing_count():
    return len([p for p in INVALID_DIR.iterdir() if p.is_file()])


def copy_caltech_images():
    print("\nDownloading/loading Caltech101 dataset...")

    dataset = Caltech101(
        root=str(EXTERNAL_DATA_DIR),
        target_type="category",
        download=True,
    )

    copied = 0

    print(f"Adding {NUM_CALTECH_IMAGES} Caltech101 object images...")

    for idx in tqdm(range(len(dataset))):
        if copied >= NUM_CALTECH_IMAGES:
            break

        try:
            img, _ = dataset[idx]
            dst = INVALID_DIR / f"caltech_invalid_{copied:05d}.jpg"

            if dst.exists():
                continue

            save_pil_image(img, dst)
            copied += 1

        except Exception as e:
            print(f"Skipping Caltech101 image {idx}: {e}")

    print(f"Caltech101 images added: {copied}")


def copy_cifar100_images():
    print("\nDownloading/loading CIFAR100 dataset...")

    dataset = CIFAR100(
        root=str(EXTERNAL_DATA_DIR),
        train=True,
        download=True,
    )

    copied = 0

    print(f"Adding {NUM_CIFAR_IMAGES} CIFAR100 generic images...")

    for idx in tqdm(range(len(dataset))):
        if copied >= NUM_CIFAR_IMAGES:
            break

        try:
            img, _ = dataset[idx]
            dst = INVALID_DIR / f"cifar100_invalid_{copied:05d}.jpg"

            if dst.exists():
                continue

            save_pil_image(img, dst)
            copied += 1

        except Exception as e:
            print(f"Skipping CIFAR100 image {idx}: {e}")

    print(f"CIFAR100 images added: {copied}")


def copy_eurosat_images():
    print("\nDownloading/loading EuroSAT dataset...")

    dataset = EuroSAT(
        root=str(EXTERNAL_DATA_DIR),
        download=True,
    )

    copied = 0

    print(f"Adding {NUM_EUROSAT_IMAGES} EuroSAT satellite-style images...")

    for idx in tqdm(range(len(dataset))):
        if copied >= NUM_EUROSAT_IMAGES:
            break

        try:
            img, _ = dataset[idx]
            dst = INVALID_DIR / f"eurosat_invalid_{copied:05d}.jpg"

            if dst.exists():
                continue

            save_pil_image(img, dst)
            copied += 1

        except Exception as e:
            print(f"Skipping EuroSAT image {idx}: {e}")

    print(f"EuroSAT images added: {copied}")


def main():
    INVALID_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Adding more generic invalid images for road validator...")
    print(f"Invalid count before: {existing_count()}")

    copy_caltech_images()
    print(f"Invalid count after Caltech101: {existing_count()}")

    copy_cifar100_images()
    print(f"Invalid count after CIFAR100: {existing_count()}")

    copy_eurosat_images()
    print(f"Invalid count after EuroSAT: {existing_count()}")

    print("\nDone.")
    print(f"Final invalid image count: {existing_count()}")
    print(f"Invalid image folder: {INVALID_DIR}")


if __name__ == "__main__":
    main()