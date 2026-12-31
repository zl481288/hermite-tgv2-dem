# hermite-tgv2-dem (v3.1)

Official reproducibility package for:

**Robust prefiltering and density-adaptive Hermite-gradient TGV² reconstruction for DEM interpolation under gross elevation errors**  
*Long Zhao* (ORCID: [0009-0005-6090-8656](https://www.google.com/search?q=https%3A%2F%2Forcid.org%2F0009-0005-6090-8656))  
School of Computer and Information Engineering, Shanghai Polytechnic University, Shanghai, China  
Contact: `le9667566@gmail.com` | Tel.: `+86 176 1006 1703`

---

## Overview

This repository provides the frozen **v3.1** solver, preregistered two-country holdout protocol, evaluation scripts, machine-readable summaries/audits, and figure-generation code for DEM reconstruction under sparse gross elevation errors and canopy-gap voids.

Key components:
1. **Local affine-MAD screening** ($k = 16$ nearest other neighbors, $\sigma = \max(1.4826\,\mathrm{MAD}, 0.12\text{ m})$, $5\sigma$ rejection threshold) with **synchronized elevation and co-located gradient masking**.
2. **Input-only density-adaptive regularization map** ($\sigma = 3$ cells Gaussian smoothing, $\tau_\rho = 0.65$, $\alpha_0(x) \in [0.04, 0.16]$) recomputed strictly from retained observation masks.
3. **Fourier-accelerated ADMM/IRLS solver** (3 IRLS rounds $\times$ 180 ADMM iterations, $\lambda_g = 0.35$, $\alpha_1 = 0.08$, Huber $d_0 = 0.25\text{ m}$) whose coupled surface–slope update reduces to a precomputed $3\times 3$ Hermitian system per wave number ($O(HW \log(HW))$ per iteration).

## Hardware & Software Requirements

- **Hardware:** Standard 64-bit desktop or workstation CPU with $\ge 8\text{ GB}$ RAM (no GPU required).
- **Python:** Python 3.10 or newer.
- **Dependencies:** `numpy`, `scipy`, `rasterio`, `pandas`, `matplotlib`.

Install dependencies:

```bash
pip install numpy scipy rasterio pandas matplotlib
```

## Repository Structure

```text
hermite-tgv2-dem/
├── LICENSE                         # MIT License
├── README.md                       # This file
├── src/                            # Frozen solver & MAD prefilter source
├── scripts/                        # Holdout runner, baseline wrappers & figure scripts
├── provenance/
│   ├── v31_holdout_protocol.json   # Locked protocol, tile URLs, EPSG, bboxes, SHA-256 hashes
│   ├── v31_method_summary.csv      # Pooled & regional method summaries (12 methods)
│   ├── v31_tile_summary.csv        # Tile-mean metrics (15 tiles x 2 conditions)
│   ├── v31_staircase_audit.csv     # Per-cell staircase non-worsening audit (60 cells)
│   ├── v31_decision.json           # Machine-readable preregistered decision record
│   └── V3_1_HOLDOUT_REPORT.md      # Full holdout audit report
└── figures/                        # Publication-ready PDF figures (Fig1–Fig5)
```

## Data Sources

All 15 independent holdout tiles ($256 \times 256$ cells at $2\text{ m}$ spacing) are derived from open public elevation datasets:

- **Switzerland (10 tiles):** Federal Office of Topography swisstopo — [swissALTI3D](https://www.google.com/search?q=https%3A%2F%2Fwww.swisstopo.admin.ch%2F) (`EPSG:2056`).
- **United States (5 tiles):** U.S. Geological Survey — [3D Elevation Program (3DEP)](https://www.google.com/search?q=https%3A%2F%2Fwww.usgs.gov%2F3d-elevation-program) (1 m LiDAR tiles aggregated via exact $2\times 2$ block averaging to $2\text{ m}$ in their native UTM zones).

Exact STAC/TNM download URLs, bounding boxes, EPSG codes, and SHA-256 checksums for every tile are recorded in `provenance/v31_holdout_protocol.json`.

## Reproducing the v3.1 Holdout Benchmark

1. Download the 15 source GeoTIFF tiles listed in `provenance/v31_holdout_protocol.json` into a local data folder (e.g., `./data/v31_tiles/`).
2. Run the frozen v3.1 evaluation script (seeds `42` and `43`, `corrupt_outlier10` and `clean_outlier00`, 60 primary cells, 720 method-cell records; ~25 min total on a standard CPU):

```bash
python scripts/run_v31_holdout.py --data-root ./data/v31_tiles --out-dir ./outputs/v31
```

3. Regenerate manuscript figures (`Fig1`–`Fig5`) from the output summaries:

```bash
python scripts/generate_figures.py --results-dir ./outputs/v31 --fig-dir ./figures
```

## Verified v3.1 Summary Results (15 Holdout Tiles, 30 Cells/Condition)

Under 10% gross elevation outliers (`+2.2 m` bias, $\sigma_z = 0.12\text{ m}$):

| Method | Elev p95 (m) | Slope MAE (°) | D8 (%) | Gap p95 (m) | HC MAE (m) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MAD-prefiltered TGV²** | **0.557** | **2.285** | **75.746** | **2.128** | 0.566 |
| Frozen Huber/L2g TGV² | 0.885 | 3.513 | 70.182 | 2.168 | 0.594 |
| MAD-prefiltered TV1 | 0.725 | 2.870 | 71.410 | 2.265 | **0.552** |
| TPS robust MAD ($k=32$) | 0.959 | 3.338 | 67.937 | 2.347 | 0.708 |
| Ordinary kriging MAD ($k=24$) | 0.857 | 2.951 | 70.415 | 2.629 | 0.757 |
| MAD-TGV² ($\lambda_g=0$ ablation) | 0.733 | 2.704 | 72.522 | 2.173 | 0.709 |

- **Tile-level consistency (vs. Frozen, Robust TPS, Robust OK):** 15/15 favorable tile means for elevation p95, slope MAE, and D8 flow agreement.
- **Documented boundaries:** Clean large-gap p95 remains lower for smooth/robust TPS (`1.545–1.647 m` vs. `2.045 m`), and 4 of 60 cells (3 on the flat Vallée de Joux tile, 1 marginally above tolerance on Cascades/Kittitas) exceeded the strict $10^{-4}$ relative staircase tolerance.

## Citation

If you use this code or protocol, please cite:

```bibtex
@article{zhao2026hermite_tgv2_dem,
  title   = {Robust prefiltering and density-adaptive Hermite-gradient {TGV}$^2$ reconstruction for {DEM} interpolation under gross elevation errors},
  author  = {Zhao, Long},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Submitted manuscript; code version 3.1}
}
```

## License

This project is released under the **MIT License** — see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
