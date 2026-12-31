"""
The two neural networks of the DCGAN: the Discriminator and the Generator.

Based on the YouTube tutorial "DCGAN implementation from scratch" by Aladdin Persson
    Video: https://www.youtube.com/watch?v=IZtv9s_Wx9I
    Code:  https://github.com/aladdinpersson/Machine-Learning-Collection (MIT License)
Paper: Radford, Metz and Chintala, 2015, https://arxiv.org/abs/1511.06434
"""

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """Looks at a 64x64 picture and answers one question: real (1) or fake (0)?"""

    def __init__(self, channels_img, features_d):
        super().__init__()
        self.disc = nn.Sequential(
            # Input: N x channels_img x 64 x 64
            nn.Conv2d(channels_img, features_d, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.LeakyReLU(0.2),
            self._block(features_d, features_d * 2, 4, 2, 1),  # 16x16
            self._block(features_d * 2, features_d * 4, 4, 2, 1),  # 8x8
            self._block(features_d * 4, features_d * 8, 4, 2, 1),  # 4x4
            nn.Conv2d(features_d * 8, 1, kernel_size=4, stride=2, padding=0),  # 1x1
            nn.Sigmoid(),  # turns the score into a probability between 0 and 1
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.disc(x)


class Generator(nn.Module):
    """Turns 100 random numbers into a 64x64 colour picture."""

    def __init__(self, channels_noise, channels_img, features_g):
        super().__init__()
        self.net = nn.Sequential(
            # Input: N x channels_noise x 1 x 1
            self._block(channels_noise, features_g * 16, 4, 1, 0),  # 4x4
            self._block(features_g * 16, features_g * 8, 4, 2, 1),  # 8x8
            self._block(features_g * 8, features_g * 4, 4, 2, 1),  # 16x16
            self._block(features_g * 4, features_g * 2, 4, 2, 1),  # 32x32
            nn.ConvTranspose2d(features_g * 2, channels_img, kernel_size=4, stride=2, padding=1),
            # Output: N x channels_img x 64 x 64
            nn.Tanh(),  # pixel values between -1 and 1, the same range as the real pictures
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


def initialize_weights(model):
    """Start all weights from a normal distribution (mean 0, std 0.02), as the paper says."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.zeros_(m.bias.data)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def test():
    N, in_channels, H, W = 8, 3, 64, 64
    noise_dim = 100
    disc = Discriminator(in_channels, 8)
    initialize_weights(disc)
    out = disc(torch.randn((N, in_channels, H, W)))
    assert out.shape == (N, 1, 1, 1), "Discriminator shape is wrong"
    assert 0 <= out.min() and out.max() <= 1, "Discriminator must give a probability"
    gen = Generator(noise_dim, in_channels, 8)
    initialize_weights(gen)
    img = gen(torch.randn((N, noise_dim, 1, 1)))
    assert img.shape == (N, in_channels, H, W), "Generator shape is wrong"
    assert img.abs().max() <= 1, "Generator pixels must be between -1 and 1"
    print("Success, tests passed!")


if __name__ == "__main__":
    test()
