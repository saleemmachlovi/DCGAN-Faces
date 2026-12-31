"""
Step 1: make the training set.

Takes 5,000 random face photos out of the downloaded CelebA file, cuts out the
face, shrinks each picture to 64x64 and saves it in data/faces/celeb/.
(The extra "celeb" folder is there because ImageFolder, used in the tutorial,
expects one folder per class.)

Dataset: CelebA, Liu et al. 2015, https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
         For non-commercial research use only.
File:    https://huggingface.co/datasets/tpremoli/CelebA-attrs (validation split)
"""

import io
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).parent
SOURCE = HERE / "data/download/validation-00000-of-00001.parquet"
OUTPUT = HERE / "data/faces/celeb"
NUM_IMAGES = 5000
CROP = 148  # CelebA photos are 178x218; the middle 148x148 is the face
IMAGE_SIZE = 64
SEED = 42


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise SystemExit(f"{OUTPUT} already has pictures in it. Empty it first to start again.")

    file = pq.ParquetFile(SOURCE)
    total = file.metadata.num_rows
    chosen = set(random.Random(SEED).sample(range(total), NUM_IMAGES))
    print(f"The file has {total:,} photos, taking {NUM_IMAGES:,} of them")

    row = saved = 0
    for batch in file.iter_batches(batch_size=500, columns=["image"]):
        for item in batch.column("image"):
            if row in chosen:
                photo = Image.open(io.BytesIO(item["bytes"].as_py())).convert("RGB")
                w, h = photo.size
                left, top = (w - CROP) // 2, (h - CROP) // 2
                face = photo.crop((left, top, left + CROP, top + CROP))
                face = face.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
                face.save(OUTPUT / f"{saved:05d}.png")
                saved += 1
            row += 1
    print(f"Saved {saved:,} faces in {OUTPUT}")


if __name__ == "__main__":
    main()
