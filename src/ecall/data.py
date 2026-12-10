"""Download source images and generate deterministic ECALL cases."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import convolve1d


DOWNLOADS = {
    "flowers102": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
    "afhq": "https://www.dropbox.com/s/t9l9o3vsx2jai3z/afhq.zip?dl=1",
}
FLOWERS_MD5 = "52808999861908f626f3c1f4e79d11fa"
SIGMAS = {"broad": 0.5, "medium": 1.0, "narrow": 2.0}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ARRAY_ROLES = ("train_clean", "train_blurred_clean", "train_blurred", "test_clean", "test_blurred", "noise")
KERNEL_SIZE = 31


def _archive_image_path(dataset, name):
    """Map each expected image entry to its canonical extraction location."""
    path = PurePosixPath(name)
    parts = path.parts
    if path.is_absolute() or ".." in parts or any(":" in part or "\\" in part for part in parts):
        return None
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    if dataset == "flowers102" and len(parts) >= 2 and parts[-2] == "jpg":
        return Path("jpg", parts[-1])
    if dataset == "afhq" and len(parts) >= 3:
        split, category, filename = parts[-3:]
        if split in {"train", "val"} and category == "cat":
            return Path(split, category, filename)
    return None


def _extract_images(dataset, archive_path, destination):
    paths = set()

    def copy_entry(name, open_entry):
        relative = _archive_image_path(dataset, name)
        if relative is None:
            return
        key = relative.as_posix().casefold()
        if key in paths:
            raise ValueError(f"Duplicate image path in archive: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with open_entry() as source, target.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        paths.add(key)

    if dataset == "flowers102":
        with tarfile.open(archive_path, mode="r|gz") as source:
            for member in source:
                if member.isfile():
                    copy_entry(member.name, lambda: source.extractfile(member))
        if len(paths) != 8189:
            raise ValueError(f"Oxford Flowers102 archive has {len(paths)} images instead of 8189.")
    else:
        with zipfile.ZipFile(archive_path) as source:
            for member in source.infolist():
                mode = (member.external_attr >> 16) & 0o170000
                if not member.is_dir() and mode != 0o120000:
                    copy_entry(member.filename, lambda: source.open(member))
        if len(list((destination / "train" / "cat").glob("*.jpg"))) < 3000:
            raise ValueError("The archive does not contain the AFHQ v1 train/cat JPEG images.")
    return len(paths)


def download_dataset(dataset, output, archive=None):
    """Fetch the official image archive or extract an already downloaded copy."""
    if dataset not in DOWNLOADS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ecall-download-", dir=output.parent) as temporary:
        staging = Path(temporary)
        if archive is None:
            archive = staging / "download"
            print(f"Downloading {dataset} from its publisher.", flush=True)
            request = urllib.request.Request(DOWNLOADS[dataset], headers={"User-Agent": "ECALL-Research/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as file:
                if not response.geturl().startswith("https://"):
                    raise ValueError("The publisher redirected the download away from HTTPS.")
                shutil.copyfileobj(response, file, length=2 * 1024 * 1024)
        archive = Path(archive)
        if dataset == "flowers102":
            digest = hashlib.md5(usedforsecurity=False)
            with archive.open("rb") as source:
                while block := source.read(2 * 1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != FLOWERS_MD5:
                raise ValueError("The Oxford Flowers102 archive does not match the published checksum.")
        extracted = staging / "images"
        extracted.mkdir()
        count = _extract_images(dataset, archive, extracted)
        extracted.rename(output)
    return count


def gaussian_1d(sigma):
    coordinates = np.arange(KERNEL_SIZE, dtype=np.float64) - KERNEL_SIZE // 2
    weights = np.exp(-0.5 * (coordinates / sigma) ** 2)
    return weights / weights.sum()


def _images_in(folder):
    return sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.relative_to(folder).as_posix(),
    )


def _image_splits(input_dir, split, train_count, test_count, seed):
    """Choose independent deblurring training, measurement training, and test images."""
    candidates = [input_dir / "train" / "cat", input_dir / "afhq" / "train" / "cat"]
    if input_dir.name == "train":
        candidates.append(input_dir / "cat")
    elif input_dir.name == "cat" and input_dir.parent.name == "train":
        candidates.append(input_dir)
    cat_root = next((folder for folder in candidates if folder.is_dir()), None)
    archived_dirs = [input_dir / name for name in ("Train2", "Train1", "Test")]
    if split != "random" and all(folder.is_dir() for folder in archived_dirs):
        groups = [_images_in(folder) for folder in archived_dirs]
        counts = (train_count, train_count, test_count)
        if any(len(group) < count for group, count in zip(groups, counts)):
            raise ValueError("The pre-split input has fewer images than requested.")
        selected = [group[:count] for group, count in zip(groups, counts)]
        if len({file.name for group in selected for file in group}) != sum(counts):
            raise ValueError("The pre-split AFHQ source has repeated image names across Train1, Train2, or Test.")
        return (*selected, "pre-split-afhq")

    images = _images_in(cat_root if cat_root is not None else input_dir)
    if split != "random" and cat_root is not None and train_count <= 1000 and test_count <= 1000:
        if len(images) < 2000 + test_count:
            raise ValueError("The AFHQ cat source is too small for the archived split.")
        return (images[1000:1000 + train_count], images[:train_count], images[2000:2000 + test_count],
                "sorted-afhq-train-cat")
    if split == "archive-afhq":
        raise ValueError("The archived split requires an AFHQ train/cat source or Train1, Train2, and Test folders.")
    required = 2 * train_count + test_count
    if len(images) < required:
        raise ValueError(f"Need {required} distinct source files but found {len(images)} in {input_dir}.")
    indices = np.random.default_rng(seed).permutation(len(images))[:required]
    selected = [images[index] for index in indices]
    return selected[:train_count], selected[train_count:2 * train_count], selected[2 * train_count:], "seeded-random"


def _resize_axis(image, size, axis):
    length = image.shape[axis]
    coordinate = (np.arange(size, dtype=np.float32) + 0.5) * (length / size) - 0.5
    coordinate = np.clip(coordinate, 0, length - 1)
    left = coordinate.astype(np.int64)
    right = np.minimum(left + 1, length - 1)
    weights = coordinate - left.astype(np.float32)
    shape = [1] * image.ndim
    shape[axis] = size
    weights = weights.reshape(shape)
    return np.take(image, left, axis=axis) * (1 - weights) + np.take(image, right, axis=axis) * weights


def _load_image(path, size, historical_afhq_resize):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        if historical_afhq_resize and image.size != (size, size):
            # Older torchvision tensor Resize used bilinear sampling without antialiasing.
            rgb = np.asarray(image, dtype=np.float32) / 255.0
            return _resize_axis(_resize_axis(rgb, size, axis=0), size, axis=1).transpose(2, 0, 1)
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _synthetic_image(index, size, seed):
    rng = np.random.default_rng([seed, index])
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / float(size)
    colors = rng.uniform(0.05, 0.95, size=(2, 3, 1, 1)).astype(np.float32)
    image = colors[0] + (colors[1] - colors[0]) * (xx + yy) / 2.0
    for _ in range(4):
        center_x, center_y, radius = rng.uniform((0.0, 0.0, 0.08), (1.0, 1.0, 0.28))
        color = rng.uniform(0.05, 0.95, size=(3, 1)).astype(np.float32)
        mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 < radius ** 2
        image[:, mask] = color
    return np.asarray(image, dtype=np.float32)


def _array_stream(path, shape, stack):
    # Write NumPy arrays one image at a time without mapping or retaining the data in RAM.
    stream = stack.enter_context(path.open("xb"))
    np.lib.format.write_array_header_2_0(
        stream, {"descr": "<f4", "fortran_order": False, "shape": shape}
    )
    return stream


def generate_dataset(output, input_dir=None, *, size=256, blur="broad", noisy=False, profile="archive",
                     train_count=1000, test_count=1000, seed=123, split="auto"):
    """Generate one blur/noise case. Omit input_dir for synthetic smoke images."""
    if size < 8 or min(train_count, test_count) < 1 or seed < 0:
        raise ValueError("Image size must be at least 8, split sizes positive, and seed nonnegative.")
    if blur not in SIGMAS or profile not in {"archive", "paper"} or split not in {"auto", "archive-afhq", "random"}:
        raise ValueError("Unsupported blur, profile, or split.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if input_dir is None:
        clean = list(range(train_count))
        measurement = list(range(train_count, 2 * train_count))
        test = list(range(2 * train_count, 2 * train_count + test_count))
        scheme = "synthetic"
    else:
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        clean, measurement, test, scheme = _image_splits(input_dir, split, train_count, test_count, seed)

    historical_afhq_resize = profile == "archive" and scheme in {"pre-split-afhq", "sorted-afhq-train-cat"}

    def load(source):
        if input_dir is None:
            return _synthetic_image(source, size, seed)
        return _load_image(source, size, historical_afhq_resize)

    def name(source):
        return f"synthetic/{source:06d}" if input_dir is None else source.relative_to(input_dir).as_posix()

    sigma = SIGMAS[blur] * (4 if profile == "archive" else 1)
    noise_fraction = 0.01 if noisy else 0.0
    weights = gaussian_1d(sigma)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 0xEC]).spawn(3)]

    def draw_noise(image, rng):
        scale = noise_fraction * (float(image.max()) if profile == "paper" else 1.0)
        return rng.standard_normal(image.shape, dtype=np.float32) * scale if scale else np.zeros_like(image)

    def observe(image, rng):
        blurred = convolve1d(image, weights, axis=-2, mode="constant", cval=0.0)
        return convolve1d(blurred, weights, axis=-1, mode="constant", cval=0.0) + draw_noise(image, rng)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ecall-generate-", dir=output.parent) as temporary:
        staging = Path(temporary) / "case"
        staging.mkdir()
        with ExitStack() as stack:
            arrays = {role: _array_stream(staging / f"{role}.npy",
                                          (test_count if role.startswith("test_") else train_count, 3, size, size),
                                          stack)
                      for role in ARRAY_ROLES}
            for source in clean:
                image = load(source)
                image.astype("<f4", copy=False).tofile(arrays["train_clean"])
                draw_noise(image, streams[0]).astype("<f4", copy=False).tofile(arrays["noise"])
            for sources, clean_key, blurred_key, rng in (
                (measurement, "train_blurred_clean", "train_blurred", streams[1]),
                (test, "test_clean", "test_blurred", streams[2]),
            ):
                for source in sources:
                    image = load(source)
                    image.astype("<f4", copy=False).tofile(arrays[clean_key])
                    observe(image, rng).astype("<f4", copy=False).tofile(arrays[blurred_key])
        np.save(staging / "kernel.npy", np.outer(weights, weights).astype(np.float32), allow_pickle=False)
        metadata = {
            "format_version": 1, "profile": profile, "blur": blur, "sigma": sigma,
            "kernel_size": KERNEL_SIZE, "boundary": "zero", "size": size, "channels": "RGB",
            "noisy": noisy, "noise_fraction": noise_fraction, "noise_std": noise_fraction,
            "noise_mode": "image_peak" if profile == "paper" else "fixed",
            "seed": seed, "split_scheme": scheme, "train_count": train_count, "test_count": test_count,
        }
        if input_dir is not None:
            metadata["resize"] = "bilinear-no-antialias" if historical_afhq_resize else "pillow-bilinear"
        manifest = {"train_clean": [name(x) for x in clean],
                    "train_blurred": [name(x) for x in measurement], "test": [name(x) for x in test]}
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (staging / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return metadata


def load_dataset(directory):
    """Read generated metadata and memory-map input arrays for training or evaluation."""
    directory = Path(directory)
    with (directory / "metadata.json").open(encoding="utf-8") as file:
        meta = json.load(file)
    if meta.get("format_version") != 1:
        raise ValueError(f"Unsupported ECALL data format in {directory}.")
    result = {"metadata": meta}
    for role in ARRAY_ROLES:
        array = np.load(directory / f"{role}.npy", mmap_mode="r", allow_pickle=False)
        count = meta["test_count"] if role.startswith("test_") else meta["train_count"]
        if array.shape != (count, 3, meta["size"], meta["size"]) or array.dtype != np.float32:
            raise ValueError(f"Invalid shape or data type for {role}.npy in {directory}.")
        result[role] = array
    kernel = np.load(directory / "kernel.npy", allow_pickle=False)
    if kernel.shape != (KERNEL_SIZE, KERNEL_SIZE) or not np.isfinite(kernel).all():
        raise ValueError(f"Invalid reference kernel in {directory}.")
    result["kernel"] = kernel
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download an official dataset and extract source images.")
    download.add_argument("--dataset", choices=tuple(DOWNLOADS), required=True)
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--archive", type=Path, help="Use a local official tar.gz or ZIP instead of downloading.")
    generate = commands.add_parser("generate", help="Create one independent clean, blurred and test split.")
    sources = generate.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input", type=Path, help="Root directory of extracted images.")
    sources.add_argument("--synthetic", action="store_true", help="Generate colored edge phantoms offline.")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--blur", choices=tuple(SIGMAS), default="broad")
    generate.add_argument("--noisy", action="store_true", help="Add Gaussian noise as specified by the profile.")
    generate.add_argument("--profile", choices=("archive", "paper"), default="archive")
    generate.add_argument("--size", type=int, default=256)
    generate.add_argument("--train-count", type=int, default=1000, help="Count in each independent training split.")
    generate.add_argument("--test-count", type=int, default=1000)
    generate.add_argument("--seed", type=int, default=123)
    generate.add_argument("--split", choices=("auto", "archive-afhq", "random"), default="auto")
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            count = download_dataset(args.dataset, args.output, args.archive)
            print(f"Extracted {count} source images into {args.output}.")
        else:
            metadata = generate_dataset(args.output, args.input, size=args.size, blur=args.blur, noisy=args.noisy,
                                        profile=args.profile, train_count=args.train_count, test_count=args.test_count,
                                        seed=args.seed, split=args.split)
            print(f"Wrote {metadata['profile']} {metadata['blur']} case (sigma={metadata['sigma']:g}) to {args.output}.")
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    main()
