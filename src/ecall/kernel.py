"""The learned shared blur and the harmonic FFT boundary used by ECALL."""

from functools import lru_cache
import math

import numpy as np
from scipy.fft import dstn, idstn
import torch
from torch import nn
from torch.nn import functional as F


def apply_kernel(images: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply the same odd-sized kernel to each NCHW channel with zero padding.

    The stored kernel follows the PyTorch Conv2d correlation convention. All
    true Gaussian kernels in the experiments are symmetric.
    """
    height, width = images.shape[-2:]
    filtered = F.conv2d(
        images.reshape(-1, 1, height, width),
        kernel[None, None],
        padding=(kernel.shape[0] // 2, kernel.shape[1] // 2),
    )
    return filtered.reshape_as(images)


def rgb_to_gray(images: torch.Tensor) -> torch.Tensor:
    return 0.2989 * images[:, :1] + 0.587 * images[:, 1:2] + 0.114 * images[:, 2:3]


class BlurKernel(nn.Module):
    """An unconstrained blur kernel initialized as a bias-free Conv2d."""

    def __init__(self, size: int = 31):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, size))
        nn.init.uniform_(self.weight, -1 / size, 1 / size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return apply_kernel(images, self.weight)


def fft_extent(length: int, kernel_size: int) -> int:
    """Choose the smallest power of 2, 3, 5, or 7 above the archive's threshold."""
    minimum = length + kernel_size + 1
    return min(base ** (int(math.log(minimum, base)) + 1) for base in (2, 3, 5, 7))


@lru_cache(maxsize=16)
def _laplace_eigenvalues(rows: int, cols: int) -> np.ndarray:
    y = np.arange(1, rows - 1)
    x = np.arange(1, cols - 1)
    return (
        2 * np.cos(np.pi * y[:, None] / (rows - 1))
        + 2 * np.cos(np.pi * x[None, :] / (cols - 1))
        - 4
    ).astype(np.float32)


def _fill_harmonic_interior(boundary: np.ndarray) -> None:
    """Solve the discrete Dirichlet problem inside a batch of rectangles."""
    rows, cols = boundary.shape[-2:]
    rhs = np.zeros_like(boundary[..., 1:-1, 1:-1])
    rhs[..., 0, :] -= boundary[..., 0, 1:-1]
    rhs[..., -1, :] -= boundary[..., -1, 1:-1]
    rhs[..., :, 0] -= boundary[..., 1:-1, 0]
    rhs[..., :, -1] -= boundary[..., 1:-1, -1]
    axes = (-2, -1)
    coefficients = dstn(rhs, type=1, axes=axes, norm="ortho")
    coefficients /= _laplace_eigenvalues(rows, cols)
    boundary[..., 1:-1, 1:-1] = idstn(coefficients, type=1, axes=axes, norm="ortho")


def harmonic_boundary(images: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Extend image edges periodically using the Liu–Jia harmonic bridges.

    The vertical strip is sliced using the archived ECALL row convention.
    All dimensions before the final spatial dimensions are batch dimensions.
    """
    height, width = images.shape[-2:]
    extra_h, extra_w = shape[0] - height, shape[1] - width
    leading = images.shape[:-2]

    vertical = np.zeros((*leading, extra_h + 2, width), dtype=images.dtype)
    vertical[..., 0, :] = images[..., -1, :]
    vertical[..., -1, :] = images[..., 0, :]
    along_height = np.linspace(0, 1, extra_h, dtype=images.dtype)
    for side in (0, -1):
        vertical[..., 1:-1, side] = (
            vertical[..., 0, side, None] * (1 - along_height)
            + vertical[..., -1, side, None] * along_height
        )
    _fill_harmonic_interior(vertical)

    horizontal = np.zeros((*leading, height, extra_w + 2), dtype=images.dtype)
    horizontal[..., :, 0] = images[..., :, -1]
    horizontal[..., :, -1] = images[..., :, 0]
    along_width = np.linspace(0, 1, extra_w, dtype=images.dtype)
    for side in (0, -1):
        horizontal[..., side, 1:-1] = (
            horizontal[..., side, 0, None] * (1 - along_width)
            + horizontal[..., side, -1, None] * along_width
        )
    _fill_harmonic_interior(horizontal)

    corner = np.zeros((*leading, extra_h + 2, extra_w + 2), dtype=images.dtype)
    corner[..., 0, :] = horizontal[..., -1, :]
    corner[..., -1, :] = horizontal[..., 0, :]
    corner[..., :, 0] = vertical[..., :, -1]
    corner[..., :, -1] = vertical[..., :, 0]
    _fill_harmonic_interior(corner)

    top = np.concatenate((images, horizontal[..., :, 1:-1]), axis=-1)
    bottom = np.concatenate((vertical[..., :-2, :], corner[..., 1:-1, 1:-1]), axis=-1)
    return np.concatenate((top, bottom), axis=-2)


def calibrated_fft(images: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Match the archived forward extension and its straight-through gradient."""
    extended = harmonic_boundary(images.detach().cpu().numpy(), shape)
    values = torch.from_numpy(extended).to(images.device)
    if images.requires_grad:
        correction = F.pad(
            images - images.detach(),
            (0, shape[1] - images.shape[-1], 0, shape[0] - images.shape[-2]),
        )
        values = values + correction
    return torch.fft.fft2(values)
