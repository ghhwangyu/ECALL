"""Image metrics shared by training and baseline evaluation."""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


GRAY_METHODS = ("torchvision", "opencv")


def _gray(image, method):
    if method == "torchvision":
        red, green, blue = image
        return np.clip(255.0 * (0.2989 * red + 0.587 * green + 0.114 * blue), 0, 255).astype(np.uint8)
    if method == "opencv":
        red, green, blue = np.rint(255 * image).astype(np.int32)
        return ((9798 * red + 19235 * green + 3735 * blue + 16384) >> 15).astype(np.uint8)
    raise ValueError(f"Unknown grayscale method {method!r}.")


def image_scores(reference, estimate, gray_method="torchvision"):
    """Return RGB PSNR and grayscale SSIM for one pair of CHW RGB images."""
    reference = np.asarray(reference, dtype=np.float32)
    estimate = np.asarray(estimate, dtype=np.float32)
    if reference.ndim != 3 or reference.shape[0] != 3 or reference.shape != estimate.shape:
        raise ValueError("Expected two RGB images of the same shape (3, height, width).")
    if not (np.isfinite(reference).all() and np.isfinite(estimate).all()):
        raise ValueError("Image metrics require finite pixel values.")

    smaller_side = min(reference.shape[1:])
    if smaller_side < 3:
        raise ValueError("SSIM requires images of at least 3 by 3 pixels.")
    window = min(7, smaller_side - (smaller_side + 1) % 2)
    psnr = float("inf") if np.array_equal(reference, estimate) else peak_signal_noise_ratio(
        reference, estimate, data_range=1.0
    )
    ssim = structural_similarity(
        _gray(reference, gray_method), _gray(estimate, gray_method), data_range=255, win_size=window
    )
    return {"psnr_db": float(psnr), "ssim": float(ssim)}
