# hermite-tgv2-dem

Reproducible code for the Paper A method: **MAD pre-filtering with synchronized
observation masks, local point-density weighting, and density-adaptive
Hermite/TGV² DEM reconstruction**, evaluated on a sealed Swiss–US fresh-holdout
benchmark.

The repository contains the v3.1 solver, classical baselines, data-acquisition
and validation scripts, statistical audit code, figure-generation code, and the
locked v3.1 result tables. Raw DEM rasters are not redistributed; see
[`data/README.md`](data/README.md).

## Code availability

| Field | Value |
|---|---|
| Program name | `hermite-tgv2-dem` |
| Version | `v3.1.0` |
| License | MIT License for the source code |
| Language | Python 3.10+ |
| Hardware | CPU only; at least 8 GB RAM recommended |
| Dependencies | NumPy, SciPy, Rasterio, pyproj, Requests, Matplotlib |
| Source size | Small Python source tree; locked result arrays are included separately under `results/` |
| Contact | Long Zhao (`le9667566@gmail.com`) |
| Repository | `https://github.com/YOUR_GITHUB_USERNAME/hermite-tgv2-dem` |

The repository URL must be replaced with the public GitHub URL after the
repository is published. A tagged release and optionally a Zenodo DOI should be
used in the manuscript's Code Availability statement.

## Repository layout

```text
hermite-tgv2-dem/
├── run_v31.py                         # portable prepare/run launcher
├── requirements.txt
├── CITATION.cff
├── data/
│   ├── README.md
│   └── historical_rosters/            # v2.2/v2.3 metadata for overlap exclusion
├── results/
│   ├── README.md
│   └── v3.1_locked/                   # sealed tables, JSON audits, logs, plot arrays
└── src/
    ├── hermite_tgv2_dist_adaptive_v1_5.py  # adaptive TGV²-Hermite solver
    ├── hermite_tgv2_2d.py                  # baseline Hermite/TGV² and TV1 solvers
    ├── natural_terrain_bench.py            # DEM loading, sampling, initialization, metrics
    ├── paper_a_local_density_v1_6.py       # local density and spatial weights
    ├── paper_a_fairness_ablation_v2_1.py   # MAD filter, masks, method configurations
    ├── paper_a_classic_baselines_v2_0.py   # robust TPS and ordinary-kriging baselines
    ├── paper_a_alpha_lam_sweep_v1_4.py     # HC masks and shared evaluation utilities
    ├── paper_a_dist_adaptive_v1_5.py       # density-adaptive reconstruction wrapper
    ├── paper_a_v3_0_dev_redescending.py    # frozen metrics and non-inferiority rules
    ├── paper_a_v3_1_fresh_holdout.py       # one-time holdout acquisition and benchmark
    ├── paper_a_blind_download_v2_2.py      # swissALTI3D acquisition/validation
    ├── paper_a_external_usgs_download_v2_3.py # USGS 3DEP acquisition/validation
    └── make_paper_figures_v1.py            # publication figure generation
```

## Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The code was executed with Python 3.12 and recent binary wheels of NumPy, SciPy,
Rasterio, pyproj, Requests, and Matplotlib. Exact original run metadata are in
`results/v3.1_locked/v31_run_audit.json`.

## Quick source check

```bash
python -m compileall -q src run_v31.py
python run_v31.py --help
```

This checks syntax and launcher wiring without downloading DEMs or running the
benchmark.

## Reproducing the v3.1 benchmark

### 1. Optional: acquire and validate fresh tiles

The original workflow separates data preparation from solver execution so that
the zero-overlap and quality-control protocol can be inspected before the holdout
is opened:

```bash
python run_v31.py prepare \
  --data-root data/v3.1_tiles \
  --output-dir results/v3.1_prepared
```

This step queries public swissALTI3D and USGS services and therefore depends on
network availability and the upstream APIs. Because the holdout was a one-time
snapshot, current upstream responses need not reproduce the exact historical
15-tile roster. The locked roster and hashes are in
`results/v3.1_locked/v31_holdout_protocol.json`.

### 2. Exact locked run with the original GeoTIFFs

Place the 15 GeoTIFF files from the sealed v3.1 tile directory in one local
folder, then run:

```bash
python run_v31.py run \
  --protocol results/v3.1_locked/v31_holdout_protocol.json \
  --tile-root /path/to/paper_a_v3_1_fresh_holdout_tiles \
  --output-dir results/v3.1_run
```

The launcher remaps only the tile-directory prefix. The original runner then
checks file sizes and SHA-256 hashes before executing any method. Results are
written to `results/v3.1_run/`; the sealed `results/v3.1_locked/` directory is not
overwritten.

A small smoke test can be requested with `--max-cells 1`, but its output must not
be interpreted as the complete confirmatory benchmark.

### 3. Generate figures

The locked plot arrays are included, so the five figures can be regenerated
without raw GeoTIFFs:

```bash
python src/make_paper_figures_v1.py
```

By default, figures are written to `figures/`. Override locations with:

```bash
PAPER_A_V31_RESULTS=/path/to/results PAPER_A_FIGURE_DIR=/path/to/figures \
  python src/make_paper_figures_v1.py
```

## Mathematical implementation map

- The masked Huber elevation data term and IRLS quadratic weights are implemented
  in the v3.0/v3.1 evaluation path and solver calls.
- The density-dependent gradient weights, auxiliary gradient field, and
  second-order structure-tensor term are implemented in
  `hermite_tgv2_dist_adaptive_v1_5.py`.
- The fixed-weight quadratic subproblems use periodic Fourier diagonalization.
  Each wave number solves a Hermitian \(3\times3\) system for the elevation and
  two Hermite-gradient components.
- The ADMM/IRLS updates, Fourier solves, prox steps, and convergence checks are
  in the same solver module.
- MAD pre-filtering, synchronized observation/gap masks, and the frozen method
  configurations are in `paper_a_fairness_ablation_v2_1.py`.
- Local density estimation and the \(\alpha_0(x)\) map are in
  `paper_a_local_density_v1_6.py`.
- Robust TPS and ordinary-kriging baselines are in
  `paper_a_classic_baselines_v2_0.py`.

The fixed-weight inner systems are positive definite because the Fourier mass
terms include positive data/penalty coefficients. The finite ADMM/IRLS
implementation should not be described as having a global convergence theorem
for the complete non-convex, adaptively weighted problem.

## Locked experimental scope

The v3.1 holdout contains 10 Swiss and 5 US independent 256×256, 2 m tiles,
seeds 42/43, and both `corrupt_outlier10` and `clean_outlier00` conditions. The
pre-registered terminal decision was:

```text
NO_CONFIRMATORY_GO
```

The principal corrupted-condition effects, regional direction consistency,
clean-condition non-inferiority, HC protection, convergence, and runtime checks
passed. The only failed confirmatory gate was the relative staircase-tolerance
criterion on a small number of extremely flat cells; see
`results/v3.1_locked/V3_1_HOLDOUT_DECISION.md` and
`v31_staircase_audit.csv`.

## Publishing to GitHub

After creating an empty public repository named `hermite-tgv2-dem`:

```bash
git init
git branch -M main
git add .
git commit -m "Release v3.1.0 code and locked audit results"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/hermite-tgv2-dem.git
git push -u origin main
```

Then create a `v3.1.0` release. For journal submission, archive that release with
Zenodo and replace the manuscript placeholder repository URL with the public
GitHub release URL or Zenodo DOI.

## License and data terms

The source code is released under the MIT License; see [`LICENSE`](LICENSE).
DEM source data and historical tile metadata remain subject to swisstopo and
USGS data terms and are not relicensed by this repository.
