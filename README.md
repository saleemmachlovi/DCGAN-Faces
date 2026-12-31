# Generating Human Faces with a DCGAN

A deep learning course project. A GAN trained on 5,000 face photos makes new faces of people who do not exist.

![Faces during training](results/progress.png)

## Run it

**Windows:** open `1_SETUP_WINDOWS.bat` once (it needs the internet), then `2_RUN_WINDOWS.bat`. The full steps are in `Run_on_Another_Laptop.pdf`.

**Mac or Linux:**

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py                       # real or fake? the discriminator judges each face
.venv/bin/python generate.py --open           # 64 new faces
.venv/bin/python generate.py --morph --open   # one face turning into another
.venv/bin/python train.py --demo              # a short look at how training works (needs the photos)
```

`DCGAN_Faces.html` shows the finished notebook in any browser, with nothing to install.

## Files

| File | What it does |
|---|---|
| `DCGAN_Faces.ipynb` | The whole project in order, with results |
| `prepare_data.py` | Makes the 5,000 training pictures and 1,000 test pictures from CelebA |
| `model.py` | The generator and the discriminator |
| `train.py` | Trains both networks |
| `generate.py` | Makes new faces with the trained model |
| `discriminate.py` | Tests the discriminator on generated faces and on real photos it never saw |
| `app.py`, `interface.html` | The interface: generate a face or show a real photo, and see the discriminator's score |
| `figures.py` | Makes the charts and comparison pictures |
| `results/` | The trained models, pictures and charts |

## The dataset

The rules of CelebA do not allow sharing its photos, so they are not in the GitHub copy. You do not need them to make new faces. To train the model, or to see real photos in the interface, get them like this:

1. Download `validation-00000-of-00001.parquet` (140 MB) from [this copy on Hugging Face](https://huggingface.co/datasets/tpremoli/CelebA-attrs/tree/main/data).
2. Put it in `data/download/`.
3. Install the reader with `pip install pyarrow==18.1.0`, then run `python prepare_data.py`. It picks the same photos every time.

## Can the discriminator tell real from fake?

![Scores of the discriminator](results/discriminator_test.png)

Pictures with a score of 0.45 or more count as "real". That is the middle between the two training answers, 0 (fake) and 0.9 (real). It catches most generated faces, but it also calls many new real photos "fake". Run `python discriminate.py` to repeat the test.

## Settings

100 epochs, batch size 128, Adam (learning rate 0.0002, beta1 0.5), binary cross-entropy loss, 100 noise values, 64x64 colour images.

## Based on

- **Tutorial:** Aladdin Persson, [DCGAN implementation from scratch](https://www.youtube.com/watch?v=IZtv9s_Wx9I). Code from [Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection), MIT License, Copyright (c) 2020 Aladdin Persson.
- **Paper:** Radford, Metz and Chintala, 2015, [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
- **Dataset:** [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), Liu et al., 2015. For non-commercial research only.

## Changes from the tutorial's published code

1. Trains on 5,000 cropped colour faces from CelebA. The published code uses MNIST by default.
2. Batch normalization is on, as in the paper. It is commented out in the published code.
3. Photos are randomly mirrored for more variety.
4. Label smoothing: real photos get the label 0.9 instead of 1.
5. Runs on NVIDIA cards, Mac graphics cards or a plain processor.
6. Saves checkpoints, and adds result charts and a check for copied photos.
7. A test of the discriminator on photos it never saw, and an interface to try it.
