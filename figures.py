"""
Step 4: make the figures for the report, after training.

    python figures.py

    losses.png          the loss of both networks, epoch by epoch
    discriminator.png   how often the discriminator believes real and fake faces
    progress.png        the same 8 faces at different points in training
    real_vs_fake.png    real faces next to generated ones
    closest_real.png    did the model copy? generated faces next to the nearest real photo
    discriminator_test.png   the scores from discriminate.py: can it tell real from fake?
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import make_grid

from discriminate import CUT_OFF, SCORES_FILE, percent_correct, read_scores
from generate import load_generator, new_faces
from train import load_faces

HERE = Path(__file__).parent
RESULTS = HERE / "results"
BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": INK,
        "axes.titlelocation": "left",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def read_history(folder=RESULTS):
    with open(folder / "losses.csv") as f:
        rows = list(csv.DictReader(f))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def line_chart(epochs, lines, title, ylabel, path, ylim=None, reference=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    if reference:
        value, text = reference
        ax.axhline(value, color=SOFT_INK, lw=1.5, dashes=(4, 2.7), zorder=1)
        ax.annotate(text, (0, value), xytext=(4, 5), textcoords="offset points",
                    xycoords=("axes fraction", "data"), color=SOFT_INK, fontsize=9)
    for (name, values), color in zip(lines.items(), (BLUE, ORANGE)):
        ax.plot(epochs, values, color=color, lw=2, label=name, solid_capstyle="round", zorder=2)
        ax.plot(epochs[-1], values[-1], "o", color=color, ms=8, mec="white", mew=2, zorder=3)
        ax.annotate(f"{values[-1]:.2f}", (epochs[-1], values[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_title(title)
    ax.set_xlabel("Epoch", color=SOFT_INK)
    ax.set_ylabel(ylabel, color=SOFT_INK)
    ax.set_ylim(*(ylim or (0, None)))
    ax.set_xlim(left=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT_INK, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), labelcolor=INK)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


def show(ax, pictures, nrow):
    grid = make_grid(pictures, nrow=nrow, normalize=True, value_range=(-1, 1), pad_value=1)
    ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def first_row(path, count=8, size=64, pad=2):
    """The first row of faces from a saved sample sheet."""
    sheet = to_tensor(Image.open(path)) * 2 - 1
    return torch.stack(
        [sheet[:, pad : pad + size, pad + i * (size + pad) : (i + 1) * (size + pad)] for i in range(count)]
    )


def progress(path, folder=RESULTS, wanted=(1, 5, 10, 30, 60, 100, 150, 200)):
    sheets = {int(p.stem.split("_")[1]): p for p in sorted((folder / "samples").glob("epoch_*.png"))}
    epochs = [e for e in wanted if e in sheets] or list(sheets)
    if max(sheets) not in epochs:
        epochs.append(max(sheets))
    fig, axes = plt.subplots(len(epochs), 1, figsize=(8, 1.02 * len(epochs)), squeeze=False)
    for ax, epoch in zip(axes[:, 0], epochs):
        show(ax, first_row(sheets[epoch]), 8)
        ax.set_ylabel(f"Epoch {epoch}", rotation=0, ha="right", va="center", labelpad=8, color=INK)
    fig.subplots_adjust(hspace=0.03)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


def side_by_side(real, fake, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, pictures, title in zip(axes, (real, fake), ("Real photos", "Made by the generator")):
        show(ax, pictures, 6)
        ax.set_title(title)
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


def nearest_real(fake, real):
    """For each generated face, the training photo (or its mirror image) with the closest pixels."""
    everything = torch.cat([real, real.flip(3)])
    distance = torch.cdist(fake.flatten(1), everything.flatten(1))
    values, index = distance.min(dim=1)
    return everything[index], values


def closest(fake, real, path):
    match, _ = nearest_real(fake, real)
    fig, axes = plt.subplots(2, 1, figsize=(9, 2.5))
    for ax, pictures, text in zip(axes, (fake, match), ("Generated", "Nearest real\nphoto")):
        show(ax, pictures, len(fake))
        ax.set_ylabel(text, rotation=0, ha="right", va="center", labelpad=8, color=INK)
    fig.subplots_adjust(hspace=0.05)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


def score_chart(scores, path):
    """How many pictures got each score. Dark bars are on the correct side of the line."""
    rows = [("generated", "Generated faces", ORANGE), ("new", "Real photos it never saw", BLUE),
            ("training", "Real photos from its training", BLUE)]
    correct = percent_correct(scores)
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 5.6), sharex=True, sharey=True)
    for ax, (kind, name, color) in zip(axes, rows):
        _, edges, bars = ax.hist(scores[kind], bins=20, range=(0, 1), color=color, rwidth=0.92)
        for left, bar in zip(edges, bars):
            said_real = left >= CUT_OFF - 0.001
            bar.set_alpha(1 if said_real == (kind != "generated") else 0.35)
        ax.axvline(CUT_OFF, color=INK, lw=1.5)
        ax.set_title(f"{name}: {correct[kind]:.0f}% correct", fontsize=11, pad=6)
        ax.set_yticks([])
        ax.tick_params(colors=SOFT_INK, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].annotate("says fake  ", (CUT_OFF, 0.9), xycoords=("data", "axes fraction"), ha="right", color=SOFT_INK, fontsize=9)
    axes[0].annotate("  says real", (CUT_OFF, 0.9), xycoords=("data", "axes fraction"), ha="left", color=SOFT_INK, fontsize=9)
    axes[-1].set_xlabel("Discriminator score (0 = fake, 1 = real). Dark bars are correct answers.", color=SOFT_INK)
    axes[-1].set_xlim(0, 1)
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


def main(folder=RESULTS):
    h = read_history(folder)
    line_chart(h["epoch"], {"Discriminator": h["loss_disc"], "Generator": h["loss_gen"]},
               "Loss of both networks", "Loss (BCE)", folder / "losses.png")
    line_chart(h["epoch"], {"Real photos": h["d_real"], "Generated faces": h["d_fake"]},
               "Discriminator score per epoch", "Average score (1 = real)",
               folder / "discriminator.png", ylim=(0, 1), reference=(CUT_OFF, f"{CUT_OFF} = cannot tell"))
    progress(folder / "progress.png", folder)
    gen, real = load_generator(folder), load_faces()
    side_by_side(real[:36], new_faces(gen, 36, seed=1), folder / "real_vs_fake.png")
    closest(new_faces(gen, 10, seed=2), real, folder / "closest_real.png")
    if SCORES_FILE.exists():
        score_chart(read_scores(), folder / "discriminator_test.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # only save the files, do not open windows
    main()
