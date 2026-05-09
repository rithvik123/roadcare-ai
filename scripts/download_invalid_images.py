from pathlib import Path
import shutil
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"
INVALID_DIR = PROJECT_ROOT / "data" / "road_validator" / "invalid_image"

NUM_INVALID_IMAGES = 1000


def main():
    INVALID_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Oxford-IIIT Pet dataset...")
    dataset = OxfordIIITPet(
        root=str(EXTERNAL_DATA_DIR),
        split="trainval",
        target_types="category",
        download=True,
    )

    image_paths = dataset._images

    print(f"Total pet images found: {len(image_paths)}")
    print(f"Copying first {NUM_INVALID_IMAGES} images to invalid_image folder...")

    copied = 0

    for img_path in tqdm(image_paths[:NUM_INVALID_IMAGES]):
        src = Path(img_path)

        if not src.exists():
            continue

        dst = INVALID_DIR / f"pet_invalid_{copied:05d}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        copied += 1

    print("\nDone.")
    print(f"Invalid images copied: {copied}")
    print(f"Saved at: {INVALID_DIR}")


if __name__ == "__main__":
    main()