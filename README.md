# ECALL for Blind Image Deconvolution

Code accompanying **ECALL: Estimation-calibrated learning for joint deconvolution and kernel inference from unpaired data**, by Markus Haltmeier and Gyeongha Hwang. [Paper](https://doi.org/10.1515/jiip-2025-0007)

ECALL estimates a shared blur kernel by matching Fourier statistics of two independent image collections. It trains the reconstruction network using measured-data consistency and reconstruction of sharp images blurred with the estimated kernel. ECALL-Single uses one paired example alongside the separate sharp collection.

[Archived PSNR, SSIM, and kernel metrics](results/README.md)

## Install

Use Python 3.11 or 3.12. For GPU training, install the PyTorch build for your system before installing the project. [PyTorch installation](https://pytorch.org/get-started/locally/)

~~~sh
python -m venv .venv
~~~

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install from the repository root.

~~~sh
python -m pip install -e .
~~~

## Download the images

~~~sh
python -m ecall.data download --dataset flowers102 --output data/raw/flowers102
python -m ecall.data download --dataset afhq --output data/raw/afhq
~~~

The downloader uses the Oxford VGG image archive and the original AFHQ release associated with StarGAN v2. It verifies the published Oxford archive checksum and extracts the AFHQ cat images used for ECALL. To reuse a local archive, add `--archive PATH` to the download command. You can also point the generator directly to an extracted image folder. AFHQ is distributed by its providers under CC BY-NC 4.0. Dataset images and archives are excluded from Git. [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) · [AFHQ](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)

## Generate an experiment dataset

~~~sh
python -m ecall.data generate --input data/raw/flowers102 --output data/flowers-medium-noisy --blur medium --noisy --profile archive
python -m ecall.data generate --input data/raw/afhq --output data/afhq-medium-noisy --blur medium --noisy --profile archive
~~~

A full case contains three disjoint groups of 1,000 RGB images resized to 256 × 256. One group supplies independent sharp examples, the second is blurred to form the training observations, and the third is held out for evaluation. The data include the reference kernel, test pairs, an independent noise bank, and a manifest of the source images. ECALL's unpaired objective uses the independent sharp group and the blurred observations. ECALL-Single uses one known pair, and supervised training uses the paired originals. Each full case uses about 4.4 GiB for its float32 arrays.

By default, AFHQ follows the archived boundaries on the sorted `train/cat` files. The first 1,000 supply blurry training inputs, the next 1,000 supply the independent sharp inputs, and the next 1,000 are held out. The archive profile uses the old AFHQ tensor resize convention, with small differences possible from JPEG decoding. For Flowers, the original file order could not be recovered, so the generator uses a seeded permutation and saves the selected filenames.

Generate the six conditions per dataset with `--blur broad`, `--blur medium`, or `--blur narrow`. Include `--noisy` for the noisy setting. Use a separate output folder for each case.

| Profile | Gaussian σ in pixels (Broad / Medium / Narrow) | Noise standard deviation with `--noisy` |
| --- | --- | --- |
| `archive` (default) | 2 / 4 / 8 | 0.01 on the 0–1 intensity scale |
| `paper` | 0.5 / 1 / 2 | 1% of the sharp image peak |

Both profiles use a 31 × 31 kernel and zero padding for the image-domain convolution. The pixel widths and noise settings in the archived scripts and in the published text differ, so the selected profile is recorded with the dataset.

## Train and evaluate

~~~sh
python -m ecall.train fit --method ecall --data-dir data/flowers-medium-noisy --output-dir runs/flowers-medium-noisy-ecall
~~~

Use `--method ecall-single` or `--method supervised` for the corresponding comparisons. Each fit writes its checkpoint, estimated kernel, test reconstructions, and PSNR and SSIM. Its summary also reports the paper's L2-based kernel SNR and the archived mean-absolute SNR. Give each run a fresh output directory.

The archived schedule uses 1,000 kernel warm-up updates, 10,000 joint updates, and 10,000 fixed-kernel refinement updates. Supervised training uses 30,000 updates. The fit command uses these schedules by default. The packaged runner uses 32 examples per update for batch-estimated magnitude statistics and for the supervised kernel fit. Pass `--calibration-samples 0` to use the entire applicable training split for those terms.

~~~sh
python -m ecall.train evaluate --checkpoint runs/flowers-medium-noisy-ecall/checkpoint.pt --data-dir data/flowers-medium-noisy --output-dir runs/flowers-medium-noisy-eval
~~~

Use the checkpoint to restore an individual image or an image folder.

~~~sh
python -m ecall.train predict --checkpoint runs/flowers-medium-noisy-ecall/checkpoint.pt --input path/to/blurred-images --output-dir runs/restored
~~~

See [baseline instructions](docs/baselines.md) for SelfDeblur and how to evaluate predictions from DeblurGAN-v2.

## CPU smoke test

Generate a small synthetic case without downloading images, then run each ECALL training phase once.

~~~sh
python -m ecall.data generate --synthetic --output data/demo --size 32 --train-count 4 --test-count 2 --blur medium --noisy
python -m ecall.train fit --method ecall --data-dir data/demo --output-dir runs/demo --kernel-steps 1 --joint-steps 1 --refine-steps 1 --width 2 --calibration-samples 2 --device cpu --threads 1
python -m unittest discover -s tests -v
~~~

## Reproducibility

The archived scores in [results/](results/) preserve the published values and identify the original metric files. Fresh runs use recorded seeds and produce their own metrics. The repository excludes original image files, generated data, and model weights. Use [CITATION.cff](CITATION.cff) to cite the paper.
