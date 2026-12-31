"""
Step 2: train the DCGAN on the 5,000 faces.

    python train.py --demo           a short practice run that shows how training works;
                                     it saves in results/demo and never touches the trained model
    python train.py --resume --epochs 150
                                     carry on from the last checkpoint up to epoch 150
    python train.py --overwrite      train again from the beginning and replace the trained model

The training loop follows the YouTube tutorial by Aladdin Persson
(https://www.youtube.com/watch?v=IZtv9s_Wx9I). What I changed is in the README.
"""

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

from model import Discriminator, Generator, initialize_weights

HERE = Path(__file__).parent

# Hyperparameters (the values from the DCGAN paper and the video)
LEARNING_RATE = 2e-4
BATCH_SIZE = 128
IMAGE_SIZE = 64
CHANNELS_IMG = 3
NOISE_DIM = 100
NUM_EPOCHS = 100
FEATURES_DISC = 64
FEATURES_GEN = 64
REAL_LABEL = 0.9  # label smoothing: "real" is 0.9, not 1, so the discriminator is never too sure
SEED = 42


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA card, for example on Google Colab
    if torch.backends.mps.is_available():
        return torch.device("mps")  # the graphics card in a Mac
    return torch.device("cpu")


def load_faces(folder=HERE / "data/faces"):
    """Read every picture once and keep them in memory, so each epoch is faster."""
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * CHANNELS_IMG, [0.5] * CHANNELS_IMG),  # 0..1 -> -1..1
        ]
    )
    dataset = datasets.ImageFolder(root=str(folder), transform=transform)
    return torch.stack([image for image, _ in dataset])


def random_flip(images):
    """Mirror about half of the pictures, which gives more variety from 5,000 photos."""
    flip = torch.rand(images.size(0), 1, 1, 1, device=images.device) < 0.5
    return torch.where(flip, images.flip(3), images)


def train(epochs=NUM_EPOCHS, resume=False, out=HERE / "results", max_batches=None):
    torch.manual_seed(SEED)
    device = get_device()
    samples, checkpoint_file = out / "samples", out / "checkpoint.pt"
    samples.mkdir(parents=True, exist_ok=True)

    faces = load_faces()
    loader = DataLoader(TensorDataset(faces), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"{len(faces):,} faces, {len(loader)} batches per epoch, training on {device}", flush=True)

    gen = Generator(NOISE_DIM, CHANNELS_IMG, FEATURES_GEN).to(device)
    disc = Discriminator(CHANNELS_IMG, FEATURES_DISC).to(device)
    initialize_weights(gen)
    initialize_weights(disc)
    opt_gen = optim.Adam(gen.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    opt_disc = optim.Adam(disc.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    # The same noise every time, so we can watch the same faces get better
    fixed_noise = torch.randn(64, NOISE_DIM, 1, 1)
    history, start = [], 0

    if resume:
        if not checkpoint_file.exists():
            raise SystemExit("results/checkpoint.pt is missing. It is left out of the USB copy to save space.")
        saved = torch.load(checkpoint_file, map_location="cpu")
        gen.load_state_dict(saved["gen"])
        disc.load_state_dict(saved["disc"])
        opt_gen.load_state_dict(saved["opt_gen"])
        opt_disc.load_state_dict(saved["opt_disc"])
        fixed_noise, history, start = saved["fixed_noise"], saved["history"], saved["epoch"]
        print(f"Carrying on after epoch {start}", flush=True)
    else:
        save_image(faces[:64], out / "real_faces.png", nrow=8, normalize=True, value_range=(-1, 1))
    fixed_noise = fixed_noise.to(device)

    for epoch in range(start + 1, epochs + 1):
        began = time.time()
        gen.train()
        disc.train()
        totals, count = torch.zeros(4), 0
        for batch_idx, (real,) in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
            real = random_flip(real.to(device))
            noise = torch.randn(BATCH_SIZE, NOISE_DIM, 1, 1, device=device)
            fake = gen(noise)

            # Train the Discriminator: max log(D(x)) + log(1 - D(G(z)))
            disc_real = disc(real).reshape(-1)
            loss_disc_real = criterion(disc_real, torch.full_like(disc_real, REAL_LABEL))
            disc_fake = disc(fake.detach()).reshape(-1)
            loss_disc_fake = criterion(disc_fake, torch.zeros_like(disc_fake))
            loss_disc = (loss_disc_real + loss_disc_fake) / 2
            disc.zero_grad()
            loss_disc.backward()
            opt_disc.step()

            # Train the Generator: max log(D(G(z)))
            output = disc(fake).reshape(-1)
            loss_gen = criterion(output, torch.ones_like(output))
            gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            totals += torch.stack(
                [loss_disc, loss_gen, disc_real.mean(), disc_fake.mean()]
            ).detach().cpu()
            count += 1

        d, g, on_real, on_fake = (totals / count).tolist()
        history.append([epoch, d, g, on_real, on_fake])
        print(
            f"Epoch [{epoch}/{epochs}] loss D: {d:.4f}, loss G: {g:.4f}, "
            f"D(real): {on_real:.2f}, D(fake): {on_fake:.2f}, {time.time() - began:.1f}s",
            flush=True,
        )
        if not (d == d and g == g):
            raise SystemExit("The loss is not a number any more, so training has failed.")

        if epoch in (1, 5) or epoch % 10 == 0 or epoch == epochs:
            gen.eval()
            with torch.no_grad():
                pictures = gen(fixed_noise).cpu()
            save_image(pictures, samples / f"epoch_{epoch:03d}.png", nrow=8, normalize=True, value_range=(-1, 1))
            torch.save(
                {
                    "gen": gen.state_dict(), "disc": disc.state_dict(),
                    "opt_gen": opt_gen.state_dict(), "opt_disc": opt_disc.state_dict(),
                    "fixed_noise": fixed_noise.cpu(), "history": history, "epoch": epoch,
                },
                checkpoint_file,
            )
            torch.save(gen.state_dict(), out / "generator.pt")
            torch.save(disc.state_dict(), out / "discriminator.pt")
            with open(out / "losses.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "loss_disc", "loss_gen", "d_real", "d_fake"])
                writer.writerows(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        train(epochs=3, out=HERE / "results/demo", max_batches=8)
        print("Demo finished. The pictures are in results/demo/samples.")
    elif (HERE / "results/generator.pt").exists() and not (args.resume or args.overwrite):
        raise SystemExit(
            "There is already a trained model in the results folder.\n"
            "Use --demo for a short practice run, --resume to train it for longer,\n"
            "or --overwrite to throw it away and train again from the beginning."
        )
    else:
        train(args.epochs, args.resume)
