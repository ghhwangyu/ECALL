"""Train, evaluate, and apply the ECALL models."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .calibration import FourierCalibration, backward_supervised_kernel, batch_tensor
from .kernel import BlurKernel
from .metrics import image_scores
from .model import ReconstructionNet


METHODS = ("ecall", "ecall-single", "supervised")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def open_stack(directory: Path, name: str) -> np.ndarray:
    path = directory / f"{name}.npy"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Generate an ECALL dataset first.")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        array.ndim != 4
        or array.shape[0] == 0
        or array.shape[1] != 3
        or min(array.shape[-2:]) == 0
        or not np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError(f"{path} must be a nonempty floating-point NCHW RGB stack.")
    return array


def read_reference_kernel(directory: Path) -> np.ndarray | None:
    path = directory / "kernel.npy"
    if not path.is_file():
        return None
    array = np.load(path, allow_pickle=False)
    if (
        array.ndim != 2
        or array.shape[0] != array.shape[1]
        or array.shape[0] % 2 != 1
        or not np.isfinite(array).all()
        or np.linalg.norm(array) == 0
    ):
        raise ValueError(f"Expected a finite nonzero square odd-sized kernel in {path}.")
    return array


@dataclass
class TrainingData:
    clean: np.ndarray
    blurred: np.ndarray
    paired_clean: np.ndarray | None
    noise: np.ndarray | None

    @classmethod
    def read(cls, directory: Path, method: str):
        blurred = open_stack(directory, "train_blurred")
        paired = open_stack(directory, "train_blurred_clean") if method != "ecall" else None
        clean = paired if method == "supervised" else open_stack(directory, "train_clean")
        noise = open_stack(directory, "noise") if method != "supervised" else None
        if paired is not None and paired.shape != blurred.shape:
            raise ValueError("train_blurred_clean.npy must align with train_blurred.npy.")
        if any(stack.shape[1:] != clean.shape[1:] for stack in (blurred, noise) if stack is not None):
            raise ValueError("Training stacks must use the same channel and spatial dimensions.")
        return cls(clean, blurred, paired, noise)


class BatchOrder:
    def __init__(self, size: int, batch_size: int, rng: np.random.Generator):
        self.size = size
        self.batch_size = batch_size
        self.rng = rng
        self.order = np.empty(0, dtype=int)
        self.start = 0

    def take(self) -> np.ndarray:
        if self.start >= len(self.order):
            self.order = self.rng.permutation(self.size)
            self.start = 0
        batch = self.order[self.start : self.start + self.batch_size]
        self.start += len(batch)
        return batch


def report_step(history, phase: str, step: int, steps: int, **losses) -> None:
    if not all(math.isfinite(loss) for loss in losses.values()):
        raise ValueError(f"Nonfinite loss in {phase}, step {step}.")
    total = sum(losses.values())
    history.writerow({"phase": phase, "step": step, "loss": total, **losses})
    if step in (1, steps) or step % 100 == 0:
        print(f"{phase} {step}/{steps}: loss={total:.6g}", flush=True)


def fit_unpaired(args, data, model, kernel, device, rng, history):
    is_single = args.method == "ecall-single"
    if is_single and not 0 <= args.single_index < len(data.blurred):
        raise ValueError("--single-index is outside the measured training stack.")
    if is_single:
        example = slice(args.single_index, args.single_index + 1)
        source, measured = data.paired_clean[example], data.blurred[example]
    else:
        source, measured = data.clean, data.blurred
    if args.kernel_steps or args.joint_steps:
        calibration = FourierCalibration(
            source, measured, data.noise, kernel.weight.shape[0], args.calibration_chunk,
            device, use_magnitude=args.joint_steps > 0
        )
    recon_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    warmup_optimizer = torch.optim.AdamW(kernel.parameters(), lr=1e-3, weight_decay=5)
    for step in range(1, args.kernel_steps + 1):
        warmup_optimizer.zero_grad(set_to_none=True)
        loss = calibration.mean_loss(kernel, calibration.mask())
        loss.backward()
        warmup_optimizer.step()
        report_step(history, "kernel", step, args.kernel_steps, spectral_mean=loss.item())

    kernel_optimizer = torch.optim.AdamW(kernel.parameters(), lr=1e-4, weight_decay=5)
    clean_order = BatchOrder(len(data.clean), args.batch_size, rng)
    measured_order = BatchOrder(len(measured), args.batch_size, rng)
    for step in range(1, args.joint_steps + 1):
        recon_optimizer.zero_grad(set_to_none=True)
        kernel_optimizer.zero_grad(set_to_none=True)
        clean_indices = clean_order.take()
        clean = batch_tensor(data.clean, clean_indices, device)
        noise = batch_tensor(data.noise, rng.integers(len(data.noise), size=len(clean)), device)
        actual = batch_tensor(measured, measured_order.take(), device)
        reverse = F.mse_loss(kernel(model(actual)), actual)
        synthetic = F.mse_loss(model(kernel(clean) + noise), clean)
        mask = calibration.mask()
        spectral_mean = 10 * calibration.mean_loss(kernel, mask)
        (reverse + synthetic + spectral_mean).backward()
        spectral_mag = calibration.backward_magnitude(kernel, mask, rng, args.calibration_samples, 10)
        kernel_optimizer.step()
        recon_optimizer.step()
        report_step(
            history, "joint", step, args.joint_steps, reverse_cycle=reverse.item(),
            synthetic_cycle=synthetic.item(), spectral_mean=spectral_mean.item(),
            spectral_magnitude=10 * spectral_mag,
        )

    kernel.requires_grad_(False)
    for step in range(1, args.refine_steps + 1):
        recon_optimizer.zero_grad(set_to_none=True)
        clean = batch_tensor(data.clean, clean_order.take(), device)
        noise = batch_tensor(data.noise, rng.integers(len(data.noise), size=len(clean)), device)
        loss = F.mse_loss(model(kernel(clean) + noise), clean)
        loss.backward()
        recon_optimizer.step()
        report_step(history, "refine", step, args.refine_steps, synthetic_cycle=loss.item())


def fit_supervised(args, data, model, kernel, device, rng, history):
    recon_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    kernel_optimizer = torch.optim.AdamW(kernel.parameters(), lr=1e-4, weight_decay=5)
    order = BatchOrder(len(data.clean), args.batch_size, rng)
    for step in range(1, args.supervised_steps + 1):
        recon_optimizer.zero_grad(set_to_none=True)
        kernel_optimizer.zero_grad(set_to_none=True)
        indices = order.take()
        blurry = batch_tensor(data.blurred, indices, device)
        clean = batch_tensor(data.paired_clean, indices, device)
        reconstruction = F.mse_loss(model(blurry), clean)
        reconstruction.backward()
        kernel_loss = backward_supervised_kernel(
            kernel, data.paired_clean, data.blurred, rng, args.calibration_samples, args.calibration_chunk, device
        )
        kernel_optimizer.step()
        recon_optimizer.step()
        report_step(
            history, "supervised", step, args.supervised_steps,
            supervised_image=reconstruction.item(), supervised_kernel=kernel_loss,
        )


def save_png(array: np.ndarray, path: Path) -> None:
    pixels = np.rint(np.clip(array, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def read_test_pair(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    clean = open_stack(directory, "test_clean")
    blurred = open_stack(directory, "test_blurred")
    if clean.shape != blurred.shape or min(clean.shape[-2:]) < 3:
        raise ValueError("Test stacks must be paired RGB images of at least 3 by 3 pixels.")
    return clean, blurred


@torch.inference_mode()
def evaluate_dataset(
    model, kernel: np.ndarray, method: str, directory: Path, output: Path, batch_size: int, samples: int, device
) -> None:
    clean, blurred = read_test_pair(directory)
    reference_kernel = read_reference_kernel(directory)
    if reference_kernel is not None and reference_kernel.shape != kernel.shape:
        raise ValueError("Checkpoint kernel and reference kernel have different shapes.")
    model.eval()
    if samples:
        (output / "samples").mkdir()
    reconstructed = np.lib.format.open_memmap(
        output / "reconstructions.npy", mode="w+", dtype=np.float32, shape=clean.shape
    )
    totals = {"psnr_db": 0.0, "ssim": 0.0}
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=("index", *totals))
        writer.writeheader()
        for start in range(0, len(clean), batch_size):
            selection = slice(start, start + batch_size)
            predicted = model(batch_tensor(blurred, selection, device)).cpu().numpy()
            reconstructed[selection] = predicted
            for index, image in enumerate(predicted, start):
                scores = image_scores(clean[index], image)
                writer.writerow({"index": index, **scores})
                for name in totals:
                    totals[name] += scores[name]
                if index < samples:
                    save_png(image, output / "samples" / f"{index:04d}.png")
    reconstructed.flush()
    del reconstructed
    summary = {"method": method, "num_images": len(clean)}
    summary.update({f"mean_{name}": _finite(total / len(clean)) for name, total in totals.items()})
    if reference_kernel is not None:
        difference = kernel - reference_kernel
        relative = float(np.linalg.norm(difference) / np.linalg.norm(reference_kernel))
        mean_estimate = float(np.abs(kernel).mean())
        mean_error = float(np.abs(difference).mean())
        summary["relative_kernel_l2"] = relative
        summary["kernel_snr_db"] = -20 * math.log10(relative) if relative else None
        summary["kernel_snr_archived_db"] = (
            20 * math.log10(mean_estimate / (mean_error + 1e-10)) if mean_estimate else None
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit(args, device: torch.device) -> None:
    data = TrainingData.read(args.data_dir, args.method)
    read_test_pair(args.data_dir)
    reference = read_reference_kernel(args.data_dir)
    kernel = BlurKernel(len(reference) if reference is not None else 31).to(device)
    model = ReconstructionNet(args.width).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    fields = (
        "phase", "step", "loss", "reverse_cycle", "synthetic_cycle",
        "spectral_mean", "spectral_magnitude", "supervised_image", "supervised_kernel",
    )
    with (args.output_dir / "history.csv").open("w", encoding="utf-8", newline="") as out:
        history = csv.DictWriter(out, fieldnames=fields)
        history.writeheader()
        if args.method == "supervised":
            fit_supervised(args, data, model, kernel, device, rng, history)
        else:
            fit_unpaired(args, data, model, kernel, device, rng, history)

    settings = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    (args.output_dir / "config.json").write_text(
        json.dumps({**settings, "resolved_device": str(device)}, indent=2) + "\n", encoding="utf-8"
    )
    kernel_cpu = kernel.weight.detach().cpu()
    torch.save(
        {"model": model.state_dict(), "kernel": kernel_cpu, "width": args.width, "method": args.method},
        args.output_dir / "checkpoint.pt",
    )
    np.save(args.output_dir / "kernel.npy", kernel_cpu.numpy(), allow_pickle=False)
    evaluate_dataset(model, kernel_cpu.numpy(), args.method, args.data_dir, args.output_dir,
                     args.batch_size, args.samples, device)
    print(f"Saved ECALL outputs to {args.output_dir}")


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ReconstructionNet(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["kernel"].numpy(), checkpoint["method"]


@torch.inference_mode()
def predict_images(model, input_path: Path, output: Path, device) -> None:
    paths = sorted(input_path.iterdir()) if input_path.is_dir() else [input_path]
    images = [path for path in paths if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise ValueError(f"No supported image files found at {input_path}.")
    output.mkdir(parents=True, exist_ok=False)
    for index, path in enumerate(images):
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255
        images_tensor = torch.from_numpy(array[None]).to(device)
        result = model(images_tensor)[0].cpu().numpy()
        name = f"{index:04d}-{path.stem}.png" if input_path.is_dir() else f"{path.stem}.png"
        save_png(result, output / name)
    print(f"Saved {len(images)} reconstruction(s) to {output}")


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Fit ECALL, ECALL-Single, or the supervised model.")
    evaluate = commands.add_parser("evaluate", help="Evaluate a saved checkpoint on a dataset.")
    predict = commands.add_parser("predict", help="Reconstruct an image file or a folder of images.")
    for command in (train, evaluate, predict):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--device", default="auto", help="auto, cpu, or a PyTorch device such as cuda:0")
        command.add_argument("--threads", type=nonnegative, default=0, help="CPU threads, 0 leaves PyTorch unchanged")
    for command in (train, evaluate):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--batch-size", type=positive, default=2)
        command.add_argument("--samples", type=nonnegative, default=8, help="Number of test preview PNGs to save")
    for command in (evaluate, predict):
        command.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    train.add_argument("--method", choices=METHODS, default="ecall")
    train.add_argument("--single-index", type=nonnegative, default=0)
    train.add_argument("--width", type=positive, default=64, help="U-Net base channel count")
    train.add_argument("--seed", type=nonnegative, default=13)
    train.add_argument("--kernel-steps", type=nonnegative, default=1_000)
    train.add_argument("--joint-steps", type=nonnegative, default=10_000)
    train.add_argument("--refine-steps", type=nonnegative, default=10_000)
    train.add_argument("--supervised-steps", type=positive, default=30_000)
    train.add_argument("--calibration-samples", type=nonnegative, default=32,
                       help="Examples per magnitude or supervised kernel step, 0 uses all")
    train.add_argument("--calibration-chunk", type=positive, default=8)
    return parser, parser.parse_args(argv)


def main(argv=None) -> None:
    parser, args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    try:
        if args.command == "fit":
            torch.manual_seed(args.seed)
            fit(args, device)
        else:
            model, kernel, method = load_checkpoint(args.checkpoint, device)
            if args.command == "evaluate":
                args.output_dir.mkdir(parents=True, exist_ok=False)
                evaluate_dataset(model, kernel, method, args.data_dir, args.output_dir,
                                 args.batch_size, args.samples, device)
            else:
                predict_images(model, args.input, args.output_dir, device)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"ECALL: {exc}\n")


if __name__ == "__main__":
    main()
