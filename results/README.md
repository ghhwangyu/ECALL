# Published experiments

These files record the Oxford Flowers 102 and AFHQ results from the ECALL article by Markus Haltmeier and Gyeongha Hwang. [Journal article and figures](https://doi.org/10.1515/jiip-2025-0007)

| File | Paper reference | Contents |
| --- | --- | --- |
| [kernel_metrics.csv](kernel_metrics.csv) | Table 1 | Published relative kernel L2 errors and SNRs for 48 cases, with the archived metric exports. |
| [reconstruction_metrics.csv](reconstruction_metrics.csv) | Table 2 | Published and archived SSIM and PSNR for 60 cases, with the source log or saved metric plot. |
| [figure_manifest.csv](figure_manifest.csv) | Figures 6–9 | Archive-relative filenames, dimensions, and SHA-256 checksums of the original reconstruction composites. |

Each metric row identifies a dataset, method, blur condition, and noise condition. The columns `paper_sigma_px` and `archive_sigma_px` record the Gaussian widths stated in the article and used in the scripts, respectively. For Broad, Medium, and Narrow, these are 0.5, 1, and 2 pixels in the paper and 2, 4, and 8 pixels in the archived experiments.

Source paths are relative to the original experiment archive. The reconstruction table preserves the published precision and gives the recorded text-log values alongside it. For AFHQ DeblurGAN, the archived columns give six decimal digits transcribed from the saved metric plots. The supervised AFHQ Narrow noiseless SSIM is 0.6187 in the typeset article and 0.6187420602048619 in the run log. The manifest identifies the figures in the archive and the publisher page provides the published figures.

The archived Table 1 SNR script uses 20 log₁₀ of the ratio of the mean absolute estimate to the mean absolute kernel error. The article defines an L2 ratio with the reference kernel in the numerator. The CSV preserves the reported values.
