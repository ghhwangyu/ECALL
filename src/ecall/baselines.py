"""Export baseline data, fit a SelfDeblur-style prior, and evaluate RGB outputs."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .metrics import GRAY_METHODS, image_scores


_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _write_rgb(image, path):
    rgb = np.rint(255 * np.clip(image, 0, 1)).astype(np.uint8)
    result = Image.fromarray(rgb.transpose(1, 2, 0))
    if path.suffix == ".jpg":
        result.save(path, quality=95, subsampling=2)
    else:
        result.save(path)


def _read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0


def _sample_name(index):
    return f"{index:06d}"


def _image_paths(folder):
    files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_TYPES)
    if not files:
        raise ValueError(f"No image files found in {folder}.")
    return files


def _unique_stems(files):
    index = {path.stem.casefold(): path for path in files}
    if len(index) != len(files):
        raise ValueError("Image filenames must have distinct stems within each folder.")
    return index


def _new_output(path):
    path.mkdir(parents=True, exist_ok=False)


def _save_scores(output, scores, extra=None):
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["sample", "psnr_db", "ssim"])
        writer.writeheader()
        writer.writerows(scores)
    psnr = float(np.mean([score["psnr_db"] for score in scores]))
    summary = {
        "images": len(scores),
        "psnr_db": psnr if math.isfinite(psnr) else "inf",
        "ssim": float(np.mean([score["ssim"] for score in scores])),
        **(extra or {}),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


def _export(args):
    from .data import load_dataset

    data = load_dataset(args.data)
    groups = {"test_blurred": data["test_blurred"], "test_clean": data["test_clean"]}
    if args.paired_train:
        groups.update({"paired_blurred": data["train_blurred"], "paired_clean": data["train_blurred_clean"]})
    _new_output(args.output_dir)
    suffix = ".jpg" if args.format == "jpeg" else ".png"
    for group, images in groups.items():
        folder = args.output_dir / group
        folder.mkdir()
        for index, image in enumerate(images):
            _write_rgb(image, folder / (_sample_name(index) + suffix))


def _evaluate(args):
    predictions = _image_paths(args.predictions)
    if args.data is not None:
        from .data import load_dataset

        clean = load_dataset(args.data)["test_clean"]
        names = [_sample_name(index) for index in range(len(clean))]
        references = ((name, clean[index]) for index, name in enumerate(names))
    else:
        files = _image_paths(args.reference_dir)
        names = list(_unique_stems(files))
        references = ((path.stem.casefold(), _read_rgb(path)) for path in files)

    if args.match_order:
        if len(names) != len(predictions):
            raise ValueError("Reference and prediction folders must have the same number of images.")
        by_name = dict(zip(names, predictions))
    else:
        by_name = _unique_stems(predictions)
        missing = sorted(set(names) - by_name.keys())
        extra = sorted(by_name.keys() - set(names))
        if missing or extra:
            raise ValueError(f"Mismatched image stems. Missing {missing[:5]}, extra {extra[:5]}.")

    scores = [
        {"sample": name, **image_scores(clean_image, _read_rgb(by_name[name]), args.gray_method)}
        for name, clean_image in references
    ]
    _new_output(args.output_dir)
    _save_scores(args.output_dir, scores, {"gray_method": args.gray_method})


def _conv_block(in_channels, out_channels, size, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, size, stride=stride, padding=size // 2),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(negative_slope=0.2),
    )


class _NonLocalFeatures(nn.Module):
    """Dot-product attention with spatially reduced keys and values."""

    def __init__(self, width):
        super().__init__()
        channels = max(1, width // 2)
        self.query = nn.Conv2d(width, channels, 1)
        self.key = nn.Conv2d(width, channels, 1)
        self.value = nn.Conv2d(width, channels, 1)
        self.project = nn.Sequential(nn.Conv2d(channels, width, 1), nn.BatchNorm2d(width))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, inputs):
        query = self.query(inputs).flatten(2).transpose(1, 2)
        key = F.max_pool2d(self.key(inputs), 2).flatten(2)
        value = F.max_pool2d(self.value(inputs), 2).flatten(2).transpose(1, 2)
        attention = torch.bmm(query, key) / key.shape[-1]
        pooled = torch.bmm(attention, value).transpose(1, 2)
        return inputs + self.project(pooled.reshape(inputs.shape[0], -1, *inputs.shape[-2:]))


class _PriorScale(nn.Module):
    def __init__(self, in_channels, width, skip_channels, depth, level=0):
        super().__init__()
        self.skip = _conv_block(in_channels, skip_channels, 1)
        self.downsample = _conv_block(in_channels, width, 3, stride=2)
        self.context = _NonLocalFeatures(width) if level >= 2 else nn.Identity()
        self.encode = _conv_block(width, width, 3)
        self.next = _PriorScale(width, width, skip_channels, depth - 1, level + 1) if depth > 1 else nn.Identity()
        self.decode = nn.Sequential(
            nn.BatchNorm2d(width + skip_channels),
            _conv_block(width + skip_channels, width, 3),
            _conv_block(width, width, 1),
        )

    def forward(self, inputs):
        coarse = self.next(self.encode(self.context(self.downsample(inputs))))
        upsampled = F.interpolate(coarse, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return self.decode(torch.cat((self.skip(inputs), upsampled), dim=1))


def _windowed_ssim(first, second, window):
    terms = torch.cat((first, second, first.square(), second.square(), first * second), dim=1)
    channels = terms.shape[1]
    moments = F.conv2d(terms, window.expand(channels, 1, -1, -1), padding=5, groups=channels)
    a, b, aa, bb, ab = moments.chunk(5, dim=1)
    numerator = (2 * a * b + 0.01**2) * (2 * (ab - a * b) + 0.03**2)
    denominator = (a.square() + b.square() + 0.01**2) * (aa - a.square() + bb - b.square() + 0.03**2)
    return (numerator / denominator).mean()


def _fit_selfdeblur(observation, kernel_size, steps, width, device, seed):
    from .kernel import apply_kernel

    torch.manual_seed(seed)
    observed = torch.as_tensor(np.array(observation), device=device).unsqueeze(0)
    height, image_width = observed.shape[-2:]
    depth = min(5, int(math.log2(min(height, image_width))) - 1)
    if depth < 1:
        raise ValueError("SelfDeblur requires images of at least 4 by 4 pixels.")
    skip_channels = max(1, width // 8)
    prior = nn.Sequential(_PriorScale(8, width, skip_channels, depth), nn.Conv2d(width, 3, 1), nn.Sigmoid()).to(device)
    kernel_prior = nn.Sequential(
        nn.Linear(200, 1000), nn.ReLU6(), nn.Linear(1000, kernel_size**2), nn.Softmax(dim=-1)
    ).to(device)
    image_input = 0.1 * torch.rand((1, 8, height, image_width), device=device)
    kernel_input = 0.1 * torch.rand(200, device=device)
    optimizer = torch.optim.Adam(
        [{"params": prior.parameters(), "lr": 0.01}, {"params": kernel_prior.parameters(), "lr": 0.0001}]
    )
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[2000, 3000, 4000], gamma=0.5)
    axis = torch.arange(-5, 6, device=device)
    weights = torch.exp(-axis.square() / (2 * 1.5**2))
    window = torch.outer(weights, weights).view(1, 1, 11, 11) / weights.sum().square()

    for step in range(steps):
        optimizer.zero_grad()
        sharp = prior(image_input + 0.001 * torch.randn_like(image_input))
        kernel = kernel_prior(kernel_input + 0.001 * torch.randn_like(kernel_input)).view(kernel_size, kernel_size)
        blurred = apply_kernel(sharp, kernel)
        loss = F.mse_loss(blurred, observed) if step < 500 else 1 - _windowed_ssim(blurred, observed, window)
        loss.backward()
        optimizer.step()
        schedule.step()

    return sharp.detach().cpu().numpy()[0], kernel.detach().cpu().numpy()


def _selfdeblur(args):
    from .data import load_dataset

    data = load_dataset(args.data)
    clean, blurry = data["test_clean"], data["test_blurred"]
    true_kernel = np.asarray(data["kernel"])
    kernel_size = true_kernel.shape[0]
    if true_kernel.shape != (kernel_size, kernel_size) or kernel_size % 2 == 0:
        raise ValueError("Expected an odd square ground-truth blur kernel.")
    count = min(len(blurry), args.max_samples) if args.max_samples is not None else len(blurry)
    if count <= 0:
        raise ValueError("SelfDeblur requires at least one test image.")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    _new_output(args.output_dir)
    images = args.output_dir / "images"
    images.mkdir()
    kernels = np.empty((count, kernel_size, kernel_size), dtype=np.float32)
    scores = []
    for index in range(count):
        estimate, kernels[index] = _fit_selfdeblur(
            blurry[index], kernel_size, args.steps, args.width, device, args.seed + index
        )
        name = _sample_name(index)
        _write_rgb(estimate, images / f"{name}.png")
        scores.append({"sample": name, **image_scores(clean[index], estimate)})
        print(f"SelfDeblur {index + 1}/{count}", flush=True)

    mean_kernel = kernels.mean(axis=0)
    np.save(args.output_dir / "kernels.npy", kernels, allow_pickle=False)
    np.save(args.output_dir / "mean_kernel.npy", mean_kernel, allow_pickle=False)
    error = float(np.linalg.norm(mean_kernel - true_kernel) / np.linalg.norm(true_kernel))
    _save_scores(args.output_dir, scores, {
        "steps": args.steps,
        "width": args.width,
        "seed": args.seed,
        "kernel_relative_l2": error,
        "kernel_snr_db": -20 * math.log10(error) if error > 0 else "inf",
    })


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export numbered images for an external baseline.")
    export.add_argument("--data", type=Path, required=True, help="Generated ECALL dataset directory.")
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--format", choices=("png", "jpeg"), default="png")
    export.add_argument("--paired-train", action="store_true", help="Also export paired training images.")
    export.set_defaults(run=_export)
    evaluate = commands.add_parser("evaluate", help="Score saved predictions against test targets.")
    reference = evaluate.add_mutually_exclusive_group(required=True)
    reference.add_argument("--data", type=Path, help="Generated ECALL dataset directory.")
    reference.add_argument("--reference-dir", type=Path, help="Directory of sharp reference images.")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--gray-method", choices=GRAY_METHODS, default="torchvision")
    evaluate.add_argument("--match-order", action="store_true", help="Pair sorted filenames instead of matching stems.")
    evaluate.set_defaults(run=_evaluate)
    selfdeblur = commands.add_parser("selfdeblur", help="Fit a separate image and blur prior for each test image.")
    selfdeblur.add_argument("--data", type=Path, required=True)
    selfdeblur.add_argument("--output-dir", type=Path, required=True)
    selfdeblur.add_argument("--steps", type=_positive, default=5000)
    selfdeblur.add_argument("--width", type=_positive, default=128)
    selfdeblur.add_argument("--max-samples", type=_positive)
    selfdeblur.add_argument("--seed", type=int, default=123)
    selfdeblur.add_argument("--device", default="auto", help="PyTorch device or auto.")
    selfdeblur.set_defaults(run=_selfdeblur)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
