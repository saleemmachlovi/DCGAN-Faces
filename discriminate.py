"""
Step 5: test the discriminator. Can it tell real photos from generated faces?

    python discriminate.py

It scores 1,000 generated faces, 1,000 real photos the model never saw, and 1,000 of
its training photos. Every score is saved in results/discriminator_scores.csv.
"""

import csv
from pathlib import Path

import torch

from generate import load_generator, new_faces
from model import Discriminator
from train import CHANNELS_IMG, FEATURES_DISC, REAL_LABEL, load_faces

HERE = Path(__file__).parent
RESULTS = HERE / "results"
TEST_FACES = HERE / "data/test_faces"
SCORES_FILE = RESULTS / "discriminator_scores.csv"

# In training the right answer was 0.9 for real photos and 0 for fakes, so the middle is 0.45
CUT_OFF = REAL_LABEL / 2


def load_discriminator(folder=RESULTS):
    disc = Discriminator(CHANNELS_IMG, FEATURES_DISC)
    disc.load_state_dict(torch.load(folder / "discriminator.pt", map_location="cpu"))
    return disc.eval()


@torch.no_grad()
def score(disc, pictures):
    """One number for each picture, from 0 (fake) to 1 (real)."""
    return torch.cat([disc(batch).reshape(-1) for batch in pictures.split(100)])


def says_real(scores):
    return scores >= CUT_OFF


def read_scores(path=SCORES_FILE):
    """The saved scores: {"generated": [...], "new": [...], "training": [...]}"""
    scores = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            scores.setdefault(row["kind"], []).append(float(row["score"]))
    return scores


def percent_correct(scores):
    """How often the discriminator is right for each kind of picture."""
    result = {}
    for kind, values in scores.items():
        real = says_real(torch.tensor(values)).float().mean().item()
        result[kind] = 100 * (1 - real if kind == "generated" else real)
    return result


def main(count=1000):
    if not TEST_FACES.exists():
        raise SystemExit("The real photos are missing. See 'The dataset' in README.md.")
    disc = load_discriminator()
    pictures = {
        "generated": new_faces(load_generator(), count, seed=5),
        "new": load_faces(TEST_FACES)[:count],
        "training": load_faces()[:count],
    }
    scores = {kind: score(disc, images).tolist() for kind, images in pictures.items()}
    with open(SCORES_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "score"])
        writer.writerows([kind, f"{value:.4f}"] for kind, values in scores.items() for value in values)

    correct = percent_correct(read_scores())
    print(f"Generated faces it called fake:      {correct['generated']:.0f}%")
    print(f"New real photos it called real:      {correct['new']:.0f}%")
    print(f"Training photos it called real:      {correct['training']:.0f}%")
    print(f"Correct on new photos and fakes:     {(correct['generated'] + correct['new']) / 2:.0f}%")


if __name__ == "__main__":
    main()
