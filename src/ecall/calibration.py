"""Fourier moment matching for ECALL's kernel stages."""

import numpy as np
import torch
from torch.nn import functional as F

from .kernel import calibrated_fft, fft_extent, rgb_to_gray


def batch_tensor(stack: np.ndarray, indices, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(stack[indices], dtype=np.float32, copy=True)).to(device)


def chunks(indices: np.ndarray, size: int):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


class FourierCalibration:
    """Compare measured and synthetic grayscale Fourier statistics."""

    def __init__(
        self,
        clean: np.ndarray,
        measured: np.ndarray,
        noise: np.ndarray,
        kernel_size: int,
        chunk_size: int,
        device: torch.device,
        *,
        use_magnitude: bool,
    ):
        self.clean = clean
        self.noise = noise
        self.device = device
        self.chunk_size = chunk_size
        self.shape = tuple(fft_extent(length, kernel_size) for length in clean.shape[-2:])
        self.source_mean = self._gray_mean(clean)
        self.noise_mean = self._gray_mean(noise)
        self.target_mean = calibrated_fft(self._gray_mean(measured), self.shape)[0]
        self.target_magnitude = self._mean_magnitude(measured) if use_magnitude else None

    @torch.no_grad()
    def _gray_mean(self, stack: np.ndarray) -> torch.Tensor:
        result = torch.zeros((1, 1, *stack.shape[-2:]), device=self.device)
        for indices in chunks(np.arange(len(stack)), self.chunk_size):
            result += rgb_to_gray(batch_tensor(stack, indices, self.device)).sum(dim=0, keepdim=True)
        return result / len(stack)

    @torch.no_grad()
    def _mean_magnitude(self, stack: np.ndarray) -> torch.Tensor:
        result = torch.zeros((1, *self.shape), device=self.device)
        for indices in chunks(np.arange(len(stack)), self.chunk_size):
            images = rgb_to_gray(batch_tensor(stack, indices, self.device))
            result += calibrated_fft(images, self.shape).abs().sum(dim=0)
        return result / len(stack)

    def mask(self) -> torch.Tensor:
        indices = torch.randperm(self.shape[0] * self.shape[1], device=self.device)
        mask = torch.zeros_like(indices, dtype=torch.bool)
        mask[indices[: 4 * len(indices) // 5]] = True
        return mask.reshape(self.shape)

    def mean_loss(self, kernel, mask: torch.Tensor) -> torch.Tensor:
        predicted = calibrated_fft(kernel(self.source_mean) + self.noise_mean, self.shape)[0]
        difference = predicted - self.target_mean
        return (mask * difference.real.abs()).mean() + (mask * difference.imag.abs()).mean()

    def _magnitudes(self, kernel, source_indices, noise_indices) -> torch.Tensor:
        clean = rgb_to_gray(batch_tensor(self.clean, source_indices, self.device))
        noise = rgb_to_gray(batch_tensor(self.noise, noise_indices, self.device))
        return calibrated_fft(kernel(clean) + noise, self.shape).abs()

    def backward_magnitude(
        self,
        kernel,
        mask: torch.Tensor,
        rng: np.random.Generator,
        sample_count: int,
        weight: float,
    ) -> float:
        """Backpropagate the magnitude loss in bounded memory.

        The first pass computes the sign of the L1 residual; the second pass
        applies that sign through the batch mean using the same noise draws.
        """
        count = min(sample_count, len(self.clean)) if sample_count else len(self.clean)
        source_indices = rng.choice(len(self.clean), size=count, replace=False)
        noise_indices = rng.integers(len(self.noise), size=count)
        if count <= self.chunk_size:
            estimate = self._magnitudes(kernel, source_indices, noise_indices).mean(dim=0)
            loss = ((estimate - self.target_magnitude).abs() * mask).mean()
            (weight * loss).backward()
            return loss.item()

        with torch.no_grad():
            estimate = torch.zeros_like(self.target_magnitude)
            for indices in chunks(np.arange(count), self.chunk_size):
                estimate += self._magnitudes(kernel, source_indices[indices], noise_indices[indices]).sum(dim=0)
            difference = estimate / count - self.target_magnitude
            gradient = difference.sign() * mask / (count * difference.numel())
            loss = (difference.abs() * mask).mean().item()
        for indices in chunks(np.arange(count), self.chunk_size):
            magnitude = self._magnitudes(kernel, source_indices[indices], noise_indices[indices]).sum(dim=0)
            (weight * (magnitude * gradient).sum()).backward()
        return loss


def backward_supervised_kernel(kernel, clean, blurred, rng, count, chunk_size, device) -> float:
    """Accumulate supervised grayscale kernel gradients over paired samples."""
    count = min(count, len(clean)) if count else len(clean)
    order = rng.choice(len(clean), size=count, replace=False)
    value = 0.0
    for indices in chunks(order, chunk_size):
        target = rgb_to_gray(batch_tensor(blurred, indices, device))
        source = rgb_to_gray(batch_tensor(clean, indices, device))
        loss = F.mse_loss(kernel(source), target) * (len(indices) / count)
        loss.backward()
        value += loss.item()
    return value
