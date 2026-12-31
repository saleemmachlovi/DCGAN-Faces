"""
Step 1: make the training set, and a separate test set.

Takes 5,000 random face photos out of the downloaded CelebA file, cuts out the
face, shrinks each picture to 64x64 and saves it in data/faces/celeb/.
(The extra "celeb" folder is there because ImageFolder, used in the tutorial,
expects one folder per class.)

It also saves 1,000 other photos in data/test_faces/celeb/. The model never trains on
these, so they are a fair test for the discriminator.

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
TRAIN_FOLDER = HERE / "data/faces/celeb"
TEST_FOLDER = HERE / "data/test_faces/celeb"
NUM_IMAGES = 5000
NUM_TEST_IMAGES = 1000
CROP = 148  # CelebA photos are 178x218; the middle 148x148 is the face
IMAGE_SIZE = 64
SEED = 42


def cut_out_face(photo):
    w, h = photo.size
    left, top = (w - CROP) // 2, (h - CROP) // 2
    face = photo.crop((left, top, left + CROP, top + CROP))
    return face.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)


def save_faces(file, chosen, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        print(f"{folder} already has pictures in it, so it is left as it is.")
        return
    row = saved = 0
    for batch in file.iter_batches(batch_size=500, columns=["image"]):
        for item in batch.column("image"):
            if row in chosen:
                photo = Image.open(io.BytesIO(item["bytes"].as_py())).convert("RGB")
                cut_out_face(photo).save(folder / f"{saved:05d}.png")
                saved += 1
            row += 1
    print(f"Saved {saved:,} faces in {folder}")


def main():
    file = pq.ParquetFile(SOURCE)
    total = file.metadata.num_rows
    print(f"The file has {total:,} photos")
    train = set(random.Random(SEED).sample(range(total), NUM_IMAGES))
    not_used = [row for row in range(total) if row not in train]
    test = set(random.Random(SEED).sample(not_used, NUM_TEST_IMAGES))
    save_faces(file, train, TRAIN_FOLDER)
    save_faces(file, test, TEST_FOLDER)


if __name__ == "__main__":
    main()
