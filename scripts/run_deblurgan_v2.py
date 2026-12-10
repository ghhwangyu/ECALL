"""Run an external DeblurGAN-v2 checkout on exported ECALL images."""

import argparse
import glob
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Exported test_blurred folder.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", choices=("png", "jpeg"), default="png")
    args = parser.parse_args()

    checkout = args.checkout.resolve()
    weights = args.weights.resolve()
    images = args.images.resolve()
    output_dir = args.output_dir.resolve()
    if not (checkout / "predict.py").is_file() or not (checkout / "config/config.yaml").is_file():
        parser.error("The checkout must contain predict.py and config/config.yaml.")
    if not weights.is_file() or not images.is_dir():
        parser.error("Provide an existing weights file and exported image folder.")
    if output_dir.exists():
        parser.error(f"The output directory already exists: {output_dir}")
    pattern = os.path.join(glob.escape(str(images)), "*.jpg" if args.format == "jpeg" else "*.png")
    if not glob.glob(pattern):
        parser.error("No input images match the chosen format.")

    sys.path.insert(0, str(checkout))
    os.chdir(checkout)
    from predict import main as predict

    predict(pattern, weights_path=str(weights), out_dir=str(output_dir))


if __name__ == "__main__":
    main()
