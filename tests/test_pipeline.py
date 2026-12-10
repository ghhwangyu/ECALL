import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


def run_module(module, *arguments):
    environment = {
        **os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    command = [sys.executable, "-m", f"ecall.{module}", *map(str, arguments)]
    subprocess.run(command, env=environment, check=True, timeout=120)


class PipelineTests(unittest.TestCase):
    def test_generate_and_fit_all_ecall_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            run_module("data", "generate", "--synthetic", "--output", data,
                       "--size", 32, "--train-count", 4, "--test-count", 2,
                       "--blur", "medium", "--noisy", "--profile", "archive")
            arrays = {
                name: np.load(data / f"{name}.npy", allow_pickle=False)
                for name in ("kernel", "train_clean", "train_blurred_clean", "train_blurred",
                             "test_clean", "test_blurred")
            }
            self.assertEqual(arrays["train_clean"].shape, (4, 3, 32, 32))
            self.assertEqual(arrays["train_blurred"].shape, (4, 3, 32, 32))
            self.assertEqual(arrays["test_clean"].shape, (2, 3, 32, 32))
            self.assertTrue(all(np.isfinite(array).all() for array in arrays.values()))
            self.assertFalse(np.array_equal(arrays["train_clean"], arrays["train_blurred_clean"]))
            kernel = arrays["kernel"].squeeze()
            self.assertEqual(kernel.shape, (31, 31))
            self.assertAlmostEqual(float(kernel.sum()), 1.0, places=6)
            self.assertAlmostEqual(float(kernel[15, 16] / kernel[15, 15]),
                                   float(np.exp(-0.5 / 4**2)), places=6)

            for method in ("ecall", "ecall-single", "supervised"):
                with self.subTest(method=method):
                    output = root / method
                    calibration_samples = 0 if method == "ecall" else 2
                    run_module("train", "fit", "--method", method, "--data-dir", data,
                               "--output-dir", output, "--kernel-steps", 1, "--joint-steps", 1,
                               "--refine-steps", 1, "--supervised-steps", 1, "--width", 2,
                               "--batch-size", 2, "--calibration-samples", calibration_samples,
                               "--calibration-chunk", 2, "--device", "cpu", "--threads", 1)
                    self.assertTrue((output / "checkpoint.pt").is_file())
                    self.assertTrue((output / "metrics.csv").is_file())
                    estimate = np.load(output / "kernel.npy", allow_pickle=False).squeeze()
                    self.assertEqual(estimate.shape, (31, 31))
                    self.assertTrue(np.isfinite(estimate).all())
                    reconstruction = np.load(output / "reconstructions.npy", allow_pickle=False)
                    self.assertEqual(reconstruction.shape, (2, 3, 32, 32))
                    self.assertTrue(np.isfinite(reconstruction).all())
                    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["num_images"], 2)
                    self.assertTrue(np.isfinite(summary["mean_psnr_db"]))
                    self.assertTrue(np.isfinite(summary["mean_ssim"]))
