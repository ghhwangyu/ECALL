# Baseline runs and evaluation

Use one generated dataset directory per blur and noise condition. All commands on this page use `data/flowers-broad` as an example. See the [main README](../README.md) for data generation.

## SelfDeblur

Fit a separate image and kernel prior to each blurred test image. This implementation uses the archived RGB setup, including a multiscale image prior with non-local blocks at coarse scales, a softmax kernel prior, 500 steps of squared error followed by an SSIM loss, and the 5,000-step schedule. The network is initialized from the supplied seed. The code is an independent PyTorch implementation of the archived protocol. [SelfDeblur reference implementation](https://github.com/csdwren/SelfDeblur)

```bash
python -m ecall.baselines selfdeblur --data data/flowers-broad --output-dir runs/selfdeblur --device cuda
```

For a short CPU check, append `--steps 2 --width 8 --max-samples 1` and change the device to `cpu`. The run writes reconstructed PNGs, all estimated kernels, their mean, per-image scores, and a summary. Ground truth is used for evaluation after each fit.

## DeblurGAN-v2

The ECALL result row is labeled **DeblurGAN**. The archived prediction code and training configuration use DeblurGAN-v2 with the FPN Inception generator. The upstream project provides an inference environment and pretrained checkpoints. Its public GoPro checkpoint gives a new comparison on the generated ECALL images. For a comparison with the archived row, use the checkpoint and configuration from that run. [DeblurGAN-v2](https://github.com/VITA-Group/DeblurGANv2) · [Upstream license](https://github.com/VITA-Group/DeblurGANv2/blob/master/LICENSE)

Export numbered test inputs. To generate the paired training input used by the external code, add `--paired-train` and set its configuration's `files_a` and `files_b` to the corresponding `paired_blurred` and `paired_clean` globs. PNG is the default export. Use `--format jpeg` for a JPEG experiment.

```bash
python -m ecall.baselines export --data data/flowers-broad --output-dir runs/deblurgan-input
```

From the ECALL project root, use the DeblurGAN-v2 Python environment to run the adapter. Set `model.g_name` to the generator matching your checkpoint in the upstream configuration. Upstream inference calls CUDA.

```bash
python scripts/run_deblurgan_v2.py --checkout path/to/DeblurGANv2 --weights path/to/fpn_inception.h5 --images runs/deblurgan-input/test_blurred --output-dir runs/deblurgan-predictions
```

Return to the ECALL environment to score the predictions against the generated reference arrays.

```bash
python -m ecall.baselines evaluate --data data/flowers-broad --predictions runs/deblurgan-predictions --output-dir runs/deblurgan-scores
```

## Scoring saved predictions

The evaluation reports PSNR on RGB and SSIM on grayscale using the mean of per-image scores. The default grayscale conversion follows the archived AFHQ and SelfDeblur evaluation, which converts RGB values to grayscale before truncating to 8 bits. For archived Flowers DeblurGAN JPEG outputs, use `--gray-method opencv` and pass the archived sharp JPEG folder as `--reference-dir` in place of `--data`.

The default matcher pairs filenames by stem, so the reference and prediction may use different extensions. Use `--match-order` for the legacy Flowers script's sorted-file pairing when the folders have the same number of files in the same order. The evaluation writes `metrics.csv` and `summary.json`.
