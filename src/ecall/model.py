"""The compact RGB reconstruction U-Net from the ECALL experiments."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU())


class ReconstructionNet(nn.Module):
    """A four-level U-Net with a single convolution per encoder stage."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.encoders = nn.ModuleList(
            conv_relu(in_ch, out_ch)
            for in_ch, out_ch in ((3, width), (width, 2 * width), (2 * width, 4 * width), (4 * width, 8 * width))
        )
        self.bottleneck = conv_relu(8 * width, 4 * width)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(ch, ch, kernel_size=2, stride=2) for ch in (4 * width, 2 * width, width)
        )
        self.decoders = nn.ModuleList(
            conv_relu(in_ch, out_ch)
            for in_ch, out_ch in ((8 * width, 2 * width), (4 * width, width), (2 * width, width))
        )
        self.output = nn.Conv2d(width, 3, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        height, width = images.shape[-2:]
        pad_h, pad_w = (-height) % 8, (-width) % 8
        features = F.pad(images, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else images
        skips = []
        for encoder in self.encoders[:-1]:
            features = encoder(features)
            skips.append(features)
            features = F.max_pool2d(features, 2)
        features = self.bottleneck(self.encoders[-1](features))
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            features = decoder(torch.cat((upsample(features), skip), dim=1))
        return (torch.tanh(self.output(features) - 0.5) * 0.5 + 0.5)[..., :height, :width]
