"""
Step 3: make new faces with the trained generator.

    python generate.py                 64 new faces, different every time
    python generate.py --seed 7        the same 64 faces every time for the same number
    python generate.py --count 16      a different number of faces
    python generate.py --morph         one face slowly turning into another

The pictures are saved in results/.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import save_image

from model import Generator
from train import CHANNELS_IMG, FEATURES_GEN, NOISE_DIM

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def load_generator(folder=RESULTS):
    gen = Generator(NOISE_DIM, CHANNELS_IMG, FEATURES_GEN)
    gen.load_state_dict(torch.load(folder / "generator.pt", map_location="cpu"))
    return gen.eval()


@torch.no_grad()
def new_faces(gen, count, seed=None):
    random = torch.Generator()
    random.manual_seed(seed) if seed is not None else random.seed()
    return gen(torch.randn(count, NOISE_DIM, 1, 1, generator=random))


@torch.no_grad()
def morph(gen, rows=5, steps=8, seed=0):
    """Walk in a straight line between two noise vectors and draw a face at every step."""
    random = torch.Generator()
    random.manual_seed(seed) if seed is not None else random.seed()
    start = torch.randn(rows, NOISE_DIM, 1, 1, generator=random)
    end = torch.randn(rows, NOISE_DIM, 1, 1, generator=random)
    pictures = [gen(start + (end - start) * t) for t in torch.linspace(0, 1, steps)]
    return torch.stack(pictures, dim=1).flatten(0, 1)


def save(pictures, path, nrow=8):
    save_image(pictures, path, nrow=nrow, normalize=True, value_range=(-1, 1))
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--morph", action="store_true")
    parser.add_argument("--open", action="store_true", help="show the picture when it is ready")
    args = parser.parse_args()
    generator = load_generator()
    if args.morph:
        path = RESULTS / "morph.png"
        save(morph(generator, seed=args.seed), path)
    else:
        path = RESULTS / "generated_faces.png"
        save(new_faces(generator, args.count, args.seed), path)
    if args.open:
        picture = Image.open(path)
        picture.resize((picture.width * 2, picture.height * 2), Image.LANCZOS).show()
