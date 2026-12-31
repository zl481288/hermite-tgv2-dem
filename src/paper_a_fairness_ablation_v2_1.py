#!/usr/bin/env python3
"""Paper A v2.1 dev-only fairness ablations before blind protocol freeze.

This script does not open blind tiles and does not modify sealed v1.2 or v2.0.

New controls:
  1. Robust local-plane/MAD elevation filtering for TPS and Ordinary Kriging.
     Filtering changes only the interpolation fitting set.  Evaluation masks,
     injected-outlier strata and gap masks remain the original benchmark masks.
  2. Gradient-free Hermite arms (`lam_g=0` plus an empty gradient mask):
     TV1 and frozen density-adaptive TGV2.
  3. Clean condition (`outlier_frac=0`) using the same seeds and RNG stream.

The known synthetic `out_mask` is used only after fitting for filter audit and
reporting; it is never passed to the outlier filter or an interpolator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
TIF_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
OUT_DIR = PROJECT_DIR / "paper_a_fairness_ablation_v2_1"
V20_CELL_CSV = PROJECT_DIR / "paper_a_classic_baselines_v2_0" / "v20_cell_metrics.csv"

sys.path.insert(0, str(SEALED_SRC))
sys.path.insert(0, str(PROJECT_DIR))

from natural_terrain_bench import (  # noqa: E402
    build_robust_init,
    load_geotiff_or_npy_tile,
    sample_natural_dem_observations,
)
from paper_a_alpha_lam_sweep_v1_4 import (  # noqa: E402
    METRICS,
    build_hc_masks,
    compute_strata,
    paired_values,
    parse_stem_list,
    write_csv,
)
from paper_a_dist_adaptive_v1_5 import (  # noqa: E402
    ALPHA1,
    BUDGET,
    CONV_TOL,
    HUBER_D0,
    IRLS_ROUNDS,
    LAM_G,
    SolverConfig,
    solve_hermite_tv1_2d,
)
from hermite_tgv2_dist_adaptive_v1_5 import solve_hermite_tgv2_2d as solve_adaptive_tgv2  # noqa: E402
from paper_a_local_density_v1_6 import CONFIGS as DENSITY_CONFIGS, make_density_alpha_map  # noqa: E402
import paper_a_classic_baselines_v2_0 as v20  # noqa: E402

DEFAULT_TILES = v20.DEFAULT_TILES
SEEDS = v20.SEEDS
OBS_FRAC = v20.OBS_FRAC
GRAD_FRAC = v20.GRAD_FRAC
NOISE_SIGMA = v20.NOISE_SIGMA
STRESS = v20.STRESS
TPS_K = v20.TPS_K
KRIG_K = v20.KRIG_K
FROZEN_DENSITY_ID = v20.FROZEN_DENSITY_ID
SCALAR_ALPHA = 0.04

# Pre-registered GT-free local robust filter.  A local affine surface removes
# first-order terrain slope before computing residuals; each point is tested
# against a MAD scale estimated from its neighboring residuals.  The noise
# floor is the same measurement sigma used by TPS smoothing/kriging in v2.0.
FILTER_K = 16
FILTER_MAD_MULT = 5.0
FILTER_MIN_SIGMA_M = NOISE_SIGMA

CONDITIONS = [
    {"id": "corrupt_outlier10", "outlier_frac": 0.10},
    {"id": "clean_outlier00", "outlier_frac": 0.00},
]

METHOD_ORDER = [
    "Robust_Init",
    "TPS_k32_smooth",
    "TPS_RobustMAD_k32",
    "OrdinaryKriging_k24_exp",
    "OK_RobustMAD_k24",
    "TV1_ValHuber",
    "TV1_lam_g0",
    "TGV2_Scalar_a004",
    "TGV2_Dens_s3_a004_016",
    "TGV2_Dens_lam_g0",
]

HIGHER_BETTER = {"d8_local_flow_match": True}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_mean(xs) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def observation_indices(m0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ii, jj = np.nonzero(m0 > 0.5)
    return ii.astype(np.int64), jj.astype(np.int64)


def local_plane_mad_mask(
    pts: np.ndarray,
    vals: np.ndarray,
    k: int = FILTER_K,
    mad_mult: float = FILTER_MAD_MULT,
    min_sigma: float = FILTER_MIN_SIGMA_M,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return rejected-point mask and robust residual diagnostics.

    For every observed point, fit an affine plane to its k nearest *other*
    observed points.  The query point is at local coordinate (0, 0), so the
    fitted intercept is its slope-detrended local prediction.
    """
    n = len(vals)
    if n < k + 2:
        return np.zeros(n, dtype=bool), {
            "n": int(n), "resid_median_m": 0.0, "robust_sigma_m": 0.0,
            "threshold_m": float("inf"), "n_rejected": 0,
        }

    tree = cKDTree(pts)
    kk = min(k + 1, n)
    _, idx = tree.query(pts, k=kk)
    # First neighbor is the query point itself at zero distance.
    nbr_idx = idx[:, 1:]
    x = pts[nbr_idx, 0] - pts[:, 0, None]
    y = pts[nbr_idx, 1] - pts[:, 1, None]
    z = vals[nbr_idx]

    ones = np.ones_like(x)
    xt = np.stack([ones, x, y], axis=1)  # n,3,k
    xtx = xt @ np.swapaxes(xt, 1, 2)
    xtz = xt @ z[..., None]
    beta = np.linalg.solve(xtx, xtz)[..., 0]
    pred = beta[:, 0]  # intercept in centered coordinates
    resid = vals - pred

    # Local MAD is computed from the k slope-detrended neighbor residuals,
    # excluding the query residual so one gross outlier does not set its own scale.
    nbr_resid = resid[nbr_idx]
    local_med = np.median(nbr_resid, axis=1)
    local_mad = np.median(np.abs(nbr_resid - local_med[:, None]), axis=1)
    local_sigma = np.maximum(1.4826 * local_mad, min_sigma)
    threshold = mad_mult * local_sigma
    reject = np.abs(resid - local_med) > threshold
    return reject, {
        "n": int(n),
        "resid_median_m": float(np.median(resid)),
        "robust_sigma_m": float(np.median(local_sigma)),
        "threshold_m": float(np.median(threshold)),
        "threshold_p90_m": float(np.quantile(threshold, 0.90)),
        "n_rejected": int(np.count_nonzero(reject)),
        "reject_frac": float(np.mean(reject)),
    }


def gradient_free_obs(obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    z = np.zeros_like(obs["gx_obs"])
    mg = np.zeros_like(obs["mg"])
    return {**obs, "gx_obs": z, "gy_obs": z.copy(), "mg": mg}


def solve_tv(obs: Dict[str, np.ndarray], z_init: np.ndarray, dx: float, lam_g: float):
    cfg = SolverConfig(
        dx=dx,
        lam_g=lam_g,
        alpha1=ALPHA1,
        alpha0=0.16,
        irls_rounds=IRLS_ROUNDS,
        admm_iters=BUDGET,
        huber_d0=HUBER_D0,
        use_huber=False,
        use_huber_val=True,
        use_huber_grad=False,
    )
    t0 = time.perf_counter()
    out = solve_hermite_tv1_2d(
        obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"],
        cfg, init_phi=z_init,
    )
    return out, time.perf_counter() - t0


def solve_density_tgv(
    obs: Dict[str, np.ndarray],
    z_init: np.ndarray,
    dx: float,
    alpha_map: np.ndarray,
    alpha_max: float,
    lam_g: float,
):
    cfg = SolverConfig(
        dx=dx,
        lam_g=lam_g,
        alpha1=ALPHA1,
        alpha0=alpha_max,
        irls_rounds=IRLS_ROUNDS,
        admm_iters=BUDGET,
        huber_d0=HUBER_D0,
        use_huber=False,
        use_huber_val=True,
        use_huber_grad=False,
    )
    t0 = time.perf_counter()
    out = solve_adaptive_tgv2(
        obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"],
        cfg, init_phi=z_init, alpha0_map=alpha_map,
    )
    return out, time.perf_counter() - t0


def solve_scalar_tgv(obs, z_init, dx: float, alpha0: float, lam_g: float = LAM_G):
    alpha_map = np.full(z_init.shape, alpha0, dtype=np.float64)
    return solve_density_tgv(obs, z_init, dx, alpha_map, alpha0, lam_g)


def evaluate_row(phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs):
    return v20.evaluate_row(phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs)


def metric_row(
    *,
    condition: str,
    tile: str,
    seed: int,
    method: str,
    runtime: float,
    converged: bool,
    metrics: Dict[str, float],
    strata: Dict[str, float],
    extra: Optional[Dict] = None,
) -> Dict:
    return {
        "condition": condition,
        "tile": tile,
        "seed": seed,
        "budget": BUDGET,
        "method": method,
        "runtime_s": runtime,
        "converged": bool(converged),
        "norm_primal": 0.0,
        "norm_aux": 0.0,
        **metrics,
        **strata,
        **(extra or {}),
    }


def paired_contrast_rows(
    all_rows: List[Dict],
    contrasts: List[Tuple[str, str, str, str]],
) -> List[Dict]:
    """contrasts: (condition, contrast_id, method_a, method_b). Delta=A-B."""
    out: List[Dict] = []
    for condition, cid, a_name, b_name in contrasts:
        cond_rows = [r for r in all_rows if r["condition"] == condition]
        a_rows = [r for r in cond_rows if r["method"] == a_name]
        b_rows = [r for r in cond_rows if r["method"] == b_name]
        for metric in METRICS:
            cmp = paired_values(
                a_rows, b_rows, metric,
                higher_better=HIGHER_BETTER.get(metric, False),
            )
            out.append({
                "condition": condition,
                "contrast": cid,
                "method_a": a_name,
                "method_b": b_name,
                "metric": metric,
                "a_mean": cmp["tgv_mean"],
                "b_mean": cmp["tv_mean"],
                "delta_a_minus_b": cmp["delta_mean"],
                "delta_median": cmp["delta_median"],
                "wins_a": cmp["wins"],
                "n": cmp["n"],
            })
    return out


def build_method_summary(all_rows: List[Dict]) -> List[Dict]:
    summary: List[Dict] = []
    for condition in sorted({r["condition"] for r in all_rows}):
        cond = [r for r in all_rows if r["condition"] == condition]
        tv_full = [r for r in cond if r["method"] == "TV1_ValHuber"]
        dens_full = [r for r in cond if r["method"] == "TGV2_Dens_s3_a004_016"]
        for method in METHOD_ORDER:
            rows = [r for r in cond if r["method"] == method]
            if not rows:
                continue
            item: Dict[str, object] = {
                "condition": condition,
                "method": method,
                "n": len(rows),
                "n_cells": len(rows),
                "runtime_mean_s": finite_mean([r["runtime_s"] for r in rows]),
            }
            for metric in METRICS:
                item[f"{metric}_mean"] = finite_mean([r[metric] for r in rows])
                cmp_tv = paired_values(
                    rows, tv_full, metric,
                    higher_better=HIGHER_BETTER.get(metric, False),
                )
                item[f"{metric}_delta_vs_tv"] = cmp_tv["delta_mean"]
                item[f"{metric}_wins_vs_tv"] = cmp_tv["wins"]
                cmp_d = paired_values(
                    rows, dens_full, metric,
                    higher_better=HIGHER_BETTER.get(metric, False),
                )
                item[f"{metric}_delta_vs_dens"] = cmp_d["delta_mean"]
            summary.append(item)
    return summary


def fmt_delta_wins(s: Dict, metric: str) -> str:
    n_cells = int(s.get("n_cells", s.get("n", 10)))
    return f"{s[f'{metric}_delta_vs_tv']:+.4f} / {int(s[f'{metric}_wins_vs_tv'])}/{n_cells}"


def build_report(
    summary: List[Dict],
    contrasts: List[Dict],
    filter_audit: List[Dict],
    rng_audit: List[Dict],
    replay_audit: Dict,
) -> str:
    lines = [
        "# Paper A v2.1 Fairness and Gradient Ablation Report",
        "",
        "Dev-only 5 tiles × seeds 42/43. No blind tile opened; sealed v1.2 and v2.0 were not modified.",
        "",
        "## 1. Pre-registered controls",
        "",
        f"- Robust filter: local affine plane over k={FILTER_K} other points; each residual is tested "
        f"against the median/MAD of its neighbors, sigma=max(1.4826 MAD, {FILTER_MIN_SIGMA_M:.2f} m), "
        f"reject if |r-local_median|>{FILTER_MAD_MULT:g} sigma.",
        "- Filtering changes only TPS/OK fitting points. Metrics and HC/gap/outlier strata still use the original m0, gap_mask and out_mask.",
        "- Gradient-free Hermite arms use `lam_g=0` and an all-zero `mg`; density alpha maps remain input-mask-only.",
        "- Clean condition uses `outlier_frac=0`; Gaussian noise, random missingness and canopy gaps remain.",
        "",
        "## 2. RNG/common-mask audit",
        "",
    ]
    if rng_audit:
        max_m0 = max(float(x["max_abs_m0_diff"]) for x in rng_audit)
        max_gap = max(float(x["max_abs_gap_diff"]) for x in rng_audit)
        max_mg = max(float(x["max_abs_mg_diff"]) for x in rng_audit)
        max_z = max(float(x["max_clean_z_diff_outside_outmask"]) for x in rng_audit)
        lines += [
            f"- Across {len(rng_audit)} cells, max differences for m0/gap/mg are "
            f"{max_m0:.3e}/{max_gap:.3e}/{max_mg:.3e}.",
            f"- Outside the 10%-condition injected outlier mask, max z_obs difference is {max_z:.3e}.",
            "- Gradient observations at injected outlier pixels intentionally differ because their gradients are also corrupted.",
        ]
    else:
        lines.append("- No RNG audit rows.")

    lines += ["", "## 3. Robust filter audit", "", "| condition | cells | obs/cell mean | rejected/cell | reject frac | true-outlier recall | precision vs injected mask | clean-point false reject |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in sorted({r["condition"] for r in filter_audit}):
        rows = [r for r in filter_audit if r["condition"] == condition]
        lines.append(
            f"| {condition} | {len(rows)} | {finite_mean([r['n'] for r in rows]):.0f} | "
            f"{finite_mean([r['n_rejected'] for r in rows]):.1f} | "
            f"{finite_mean([r['reject_frac'] for r in rows]):.4f} | "
            f"{finite_mean([r['outlier_recall'] for r in rows]):.4f} | "
            f"{finite_mean([r['reject_precision'] for r in rows]):.4f} | "
            f"{finite_mean([r['clean_false_reject_frac'] for r in rows]):.4f} |"
        )

    lines += ["", "## 4. Main paired results versus matched full-gradient TV1", ""]
    for condition in sorted({s["condition"] for s in summary}):
        lines += [
            f"### {condition}",
            "",
            "| method | runtime s | HC mean | HC Δ/wins | Gap p95 mean | Gap Δ/wins | Elev p95 Δ | Slope Δ | Curv Δ | D8 Δ |",
            "|---|---:|---:|---|---:|---|---:|---:|---:|---:|",
        ]
        for s in [x for x in summary if x["condition"] == condition]:
            lines.append(
                f"| {s['method']} | {s['runtime_mean_s']:.3f} | "
                f"{s['ridge_valley_mae_mean']:.4f} | {fmt_delta_wins(s, 'ridge_valley_mae')} | "
                f"{s['gap_p95_mean']:.4f} | {fmt_delta_wins(s, 'gap_p95')} | "
                f"{s['elev_p95_delta_vs_tv']:+.4f} | {s['slope_mae_delta_vs_tv']:+.4f} | "
                f"{s['curv_mae_delta_vs_tv']:+.4f} | {s['d8_local_flow_match_delta_vs_tv']:+.3f} |"
            )
        lines.append("")

    lines += ["## 5. Pre-specified mechanism contrasts", "", "Δ is A−B; for errors negative is better, for D8 positive is better.", ""]
    contrast_ids = []
    for c in contrasts:
        if c["contrast"] not in contrast_ids:
            contrast_ids.append(c["contrast"])
    for condition in sorted({c["condition"] for c in contrasts}):
        lines += [f"### {condition}", ""]
        for cid in contrast_ids:
            crows = [c for c in contrasts if c["condition"] == condition and c["contrast"] == cid]
            if not crows:
                continue
            sample = crows[0]
            lines += [
                f"#### {cid}",
                "",
                f"`{sample['method_a']} - {sample['method_b']}`",
                "",
                "| metric | A mean | B mean | Δ mean | median Δ | A wins |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for c in crows:
                lines.append(
                    f"| {c['metric']} | {c['a_mean']:.4f} | {c['b_mean']:.4f} | "
                    f"{c['delta_a_minus_b']:+.4f} | {c['delta_median']:+.4f} | {c['wins_a']}/{c['n']} |"
                )
            lines.append("")

    lines += [
        "## 6. v2.0 deterministic replay audit",
        "",
        "```json",
        json.dumps(replay_audit, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 7. Interpretation boundary",
        "",
        "These are dev results only. They quantify robustness preprocessing, gradient-observation contribution, and outlier-free behavior; they do not open blind tiles or establish blind generalization.",
        "",
    ]
    return "\n".join(lines)


def audit_v20_replay(rows: List[Dict]) -> Dict:
    if not V20_CELL_CSV.exists():
        return {"status": "skipped_missing_v20_csv", "path": str(V20_CELL_CSV)}
    with V20_CELL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    old_map = {(r["tile"], int(r["seed"]), r["method"]): r for r in old}
    max_diff: Dict[str, float] = {}
    comparisons = 0
    missing = 0
    replay_methods = {
        "Robust_Init", "TPS_k32_smooth", "OrdinaryKriging_k24_exp",
        "TV1_ValHuber", "TGV2_Dens_s3_a004_016",
    }
    for r in rows:
        if r["condition"] != "corrupt_outlier10" or r["method"] not in replay_methods:
            continue
        key = (r["tile"], int(r["seed"]), r["method"])
        if key not in old_map:
            missing += 1
            continue
        comparisons += 1
        for metric in METRICS:
            d = abs(float(r[metric]) - float(old_map[key][metric]))
            max_diff[metric] = max(max_diff.get(metric, 0.0), d)
    overall = max(max_diff.values()) if max_diff else float("nan")
    return {
        "status": "pass" if missing == 0 and np.isfinite(overall) and overall <= 1e-8 else "check",
        "path": str(V20_CELL_CSV),
        "comparison_rows": comparisons,
        "missing_matches": missing,
        "max_abs_metric_diff_by_metric": max_diff,
        "max_abs_metric_diff": overall,
        "tolerance": 1e-8,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=TIF_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tiles", type=str, default=",".join(DEFAULT_TILES))
    ap.add_argument("--seeds", type=str, default=",".join(map(str, SEEDS)))
    ap.add_argument("--blind-tiles", type=str, default="")
    ap.add_argument("--blind-tiles-file", type=Path, default=None)
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    warnings: List[Dict] = []
    dev = parse_stem_list(args.tiles, None, "dev_tiles", warnings)
    blind = parse_stem_list(args.blind_tiles, args.blind_tiles_file, "blind_tiles", warnings)
    overlap = sorted(set(dev) & set(blind))
    if overlap:
        raise ValueError(f"Dev/blind overlap: {overlap}")

    loaded = []
    loaded_meta = []
    for path in sorted(args.data_dir.iterdir()):
        if not (path.is_file() and path.suffix.lower() in (".tif", ".tiff", ".npy")):
            continue
        if path.stem in blind:
            raise ValueError(f"Blind guard violation: {path.stem}")
        if path.stem not in dev:
            continue
        z, vm, dx, meta = load_geotiff_or_npy_tile(path, max_size=256, npy_dx=2.0)
        loaded.append((path.stem, z, vm, dx))
        loaded_meta.append({"stem": path.stem, **meta})
    if len(loaded) != len(dev):
        raise FileNotFoundError(f"Expected {len(dev)} tiles, loaded {len(loaded)}")

    guard = {
        "guard": "strict_exact_stem_v2_1",
        "dev_whitelist": dev,
        "blind_normalized": blind,
        "warnings": warnings,
        "overlap": overlap,
        "loaded_files": loaded_meta,
        "note": "No blind tile opened. Empty blind roster is not blind-isolation certification.",
    }
    (out_dir / "blind_guard_audit.json").write_text(json.dumps(guard, indent=2, ensure_ascii=False), encoding="utf-8")

    hash_files = [
        SEALED_SRC / "run_natural_dem_gonogo.py",
        SEALED_SRC / "natural_terrain_bench.py",
        SEALED_SRC / "hermite_tgv2_2d.py",
        PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4.py",
        PROJECT_DIR / "paper_a_dist_adaptive_v1_5.py",
        PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py",
        PROJECT_DIR / "paper_a_local_density_v1_6.py",
        PROJECT_DIR / "paper_a_classic_baselines_v2_0.py",
        Path(__file__),
    ]
    (out_dir / "source_hashes.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in hash_files}, indent=2), encoding="utf-8"
    )

    params = {
        "conditions": CONDITIONS,
        "obs_frac": OBS_FRAC,
        "grad_frac": GRAD_FRAC,
        "noise_sigma": NOISE_SIGMA,
        "stress": STRESS,
        "lam_g_full": LAM_G,
        "lam_g_gradient_free": 0.0,
        "alpha1": ALPHA1,
        "huber_d0": HUBER_D0,
        "irls_rounds": IRLS_ROUNDS,
        "budget": BUDGET,
        "filter": {
            "method": "local_affine_plane_neighborhood_residual_mad",
            "k_other_neighbors": FILTER_K,
            "mad_multiplier": FILTER_MAD_MULT,
            "min_sigma_m": FILTER_MIN_SIGMA_M,
            "uses_outlier_mask": False,
            "changes_evaluation_mask": False,
        },
        "frozen_density_config": next(c for c in DENSITY_CONFIGS if c["id"] == FROZEN_DENSITY_ID),
        "scalar_alpha": SCALAR_ALPHA,
        "classic_parameters": {
            "tps_k": TPS_K,
            "tps_smoothing": v20.TPS_SMOOTHING,
            "kriging_k": KRIG_K,
            "kriging_range_factor_dx": v20.KRIG_RANGE_FACTOR_DX,
            "kriging_nugget_m2": v20.KRIG_NUGGET if hasattr(v20, "KRIG_NUGGET") else NOISE_SIGMA ** 2,
        },
    }
    (out_dir / "v21_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

    all_rows: List[Dict] = []
    filter_audit: List[Dict] = []
    rng_audit: List[Dict] = []
    cell_count = 0

    for tile, z_gt, valid_mask, dx in loaded:
        for seed in seeds:
            if args.max_cells and cell_count >= args.max_cells:
                break
            cell_count += 1

            # Common-RNG audit before the actual condition loop.
            obs10_audit = sample_natural_dem_observations(
                z_gt, valid_mask, dx=dx, seed=seed, obs_frac=OBS_FRAC,
                grad_frac=GRAD_FRAC, outlier_frac=0.10, noise_sigma=NOISE_SIGMA, stress=STRESS,
            )
            obs00_audit = sample_natural_dem_observations(
                z_gt, valid_mask, dx=dx, seed=seed, obs_frac=OBS_FRAC,
                grad_frac=GRAD_FRAC, outlier_frac=0.00, noise_sigma=NOISE_SIGMA, stress=STRESS,
            )
            clean_out = obs10_audit["out_mask"] <= 0.5
            rng_audit.append({
                "tile": tile,
                "seed": seed,
                "max_abs_m0_diff": float(np.max(np.abs(obs10_audit["m0"] - obs00_audit["m0"]))),
                "max_abs_gap_diff": float(np.max(np.abs(obs10_audit["gap_mask"].astype(float) - obs00_audit["gap_mask"].astype(float)))),
                "max_abs_mg_diff": float(np.max(np.abs(obs10_audit["mg"] - obs00_audit["mg"]))),
                "max_clean_z_diff_outside_outmask": float(np.max(np.abs(
                    obs10_audit["z_obs"][clean_out] - obs00_audit["z_obs"][clean_out]
                ))),
                "n_outliers_10pct": int(np.count_nonzero(obs10_audit["out_mask"])),
                "n_outliers_00pct": int(np.count_nonzero(obs00_audit["out_mask"])),
            })

            for cond in CONDITIONS:
                condition = cond["id"]
                outlier_frac = cond["outlier_frac"]
                print(f"[CELL {cell_count}] {condition} {tile} seed={seed}", flush=True)
                obs = sample_natural_dem_observations(
                    z_gt, valid_mask, dx=dx, seed=seed, obs_frac=OBS_FRAC,
                    grad_frac=GRAD_FRAC, outlier_frac=outlier_frac,
                    noise_sigma=NOISE_SIGMA, stress=STRESS,
                )
                z_init = build_robust_init(obs["z_obs"], obs["m0"])
                layers, signs = build_hc_masks(
                    z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"]
                )
                dist_m = obs["dist_to_obs_m"]
                q = v20.grid_points(z_gt.shape, dx)

                def add(method: str, phi: np.ndarray, runtime: float, converged: bool = True, extra=None):
                    metrics, strata = evaluate_row(
                        phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs
                    )
                    row = metric_row(
                        condition=condition, tile=tile, seed=seed, method=method,
                        runtime=runtime, converged=converged, metrics=metrics,
                        strata=strata, extra=extra,
                    )
                    all_rows.append(row)
                    return row

                add("Robust_Init", z_init, 0.0)

                ii, jj = observation_indices(obs["m0"])
                pts = np.column_stack([jj.astype(np.float64) * dx, ii.astype(np.float64) * dx])
                vals = obs["z_obs"][ii, jj].astype(np.float64)
                reject, fstats = local_plane_mad_mask(pts, vals)
                true_out = obs["out_mask"][ii, jj] > 0.5
                hc_obs = layers["all_high_curv"][ii, jj]
                filter_audit.append({
                    "condition": condition,
                    "tile": tile,
                    "seed": seed,
                    **fstats,
                    "n_true_outliers": int(np.count_nonzero(true_out)),
                    "n_rejected_true_outlier": int(np.count_nonzero(reject & true_out)),
                    "n_rejected_clean": int(np.count_nonzero(reject & ~true_out)),
                    "outlier_recall": float(np.sum(reject & true_out) / max(1, np.sum(true_out))),
                    "reject_precision": float(np.sum(reject & true_out) / max(1, np.sum(reject))),
                    "clean_false_reject_frac": float(np.sum(reject & ~true_out) / max(1, np.sum(~true_out))),
                    "rejected_hc_frac": float(np.sum(reject & hc_obs) / max(1, np.sum(hc_obs))),
                })
                keep = ~reject
                pts_f, vals_f = pts[keep], vals[keep]

                t0 = time.perf_counter()
                phi = v20.interpolate_tps(pts, vals, q, z_gt.shape, dx)
                add("TPS_k32_smooth", phi, time.perf_counter() - t0)

                t0 = time.perf_counter()
                phi = v20.interpolate_tps(pts_f, vals_f, q, z_gt.shape, dx)
                add("TPS_RobustMAD_k32", phi, time.perf_counter() - t0, extra={
                    "filter_n_rejected": int(np.sum(reject)),
                })

                t0 = time.perf_counter()
                phi, kstats = v20.interpolate_ordinary_kriging(pts, vals, q, z_gt.shape, dx)
                add("OrdinaryKriging_k24_exp", phi, time.perf_counter() - t0, extra={
                    f"krig_{k}": v for k, v in kstats.items() if isinstance(v, float)
                })

                t0 = time.perf_counter()
                phi, kstats_f = v20.interpolate_ordinary_kriging(pts_f, vals_f, q, z_gt.shape, dx)
                add("OK_RobustMAD_k24", phi, time.perf_counter() - t0, extra={
                    "filter_n_rejected": int(np.sum(reject)),
                    **{f"krig_{k}": v for k, v in kstats_f.items() if isinstance(v, float)},
                })

                print("    TV1 full gradient", flush=True)
                out, dt = solve_tv(obs, z_init, dx, LAM_G)
                add(
                    "TV1_ValHuber", out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"lam_g": LAM_G, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )

                print("    TV1 gradient-free", flush=True)
                obs0 = gradient_free_obs(obs)
                out, dt = solve_tv(obs0, z_init, dx, 0.0)
                add(
                    "TV1_lam_g0", out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"lam_g": 0.0, "gradient_mask_sum": 0, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )

                print("    TGV scalar a004", flush=True)
                out, dt = solve_scalar_tgv(obs, z_init, dx, SCALAR_ALPHA, LAM_G)
                add(
                    "TGV2_Scalar_a004", out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"lam_g": LAM_G, "alpha0": SCALAR_ALPHA, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )

                dens_cfg = next(c for c in DENSITY_CONFIGS if c["id"] == FROZEN_DENSITY_ID)
                alpha_map, _, _, rho_bar = make_density_alpha_map(obs["m0"], valid_mask, dens_cfg)

                print("    TGV density frozen", flush=True)
                out, dt = solve_density_tgv(obs, z_init, dx, alpha_map, dens_cfg["alpha_max"], LAM_G)
                add(
                    "TGV2_Dens_s3_a004_016", out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"lam_g": LAM_G, "rho_bar": rho_bar, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )

                print("    TGV density gradient-free", flush=True)
                out, dt = solve_density_tgv(obs0, z_init, dx, alpha_map, dens_cfg["alpha_max"], 0.0)
                add(
                    "TGV2_Dens_lam_g0", out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"lam_g": 0.0, "gradient_mask_sum": 0, "rho_bar": rho_bar, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )

            if args.max_cells and cell_count >= args.max_cells:
                break

    write_csv(out_dir / "v21_cell_metrics.csv", all_rows)
    write_csv(out_dir / "v21_filter_audit.csv", filter_audit)
    write_csv(out_dir / "v21_rng_audit.csv", rng_audit)

    summary = build_method_summary(all_rows)
    write_csv(out_dir / "v21_method_summary.csv", summary)

    contrasts_def = []
    for condition in [c["id"] for c in CONDITIONS]:
        contrasts_def += [
            (condition, "robust_filter_TPS", "TPS_RobustMAD_k32", "TPS_k32_smooth"),
            (condition, "robust_filter_OK", "OK_RobustMAD_k24", "OrdinaryKriging_k24_exp"),
            (condition, "gradient_TV_full_minus_zero", "TV1_ValHuber", "TV1_lam_g0"),
            (condition, "gradient_Dens_full_minus_zero", "TGV2_Dens_s3_a004_016", "TGV2_Dens_lam_g0"),
            (condition, "second_order_density_without_gradients", "TGV2_Dens_lam_g0", "TV1_lam_g0"),
            (condition, "frozen_total_vs_TV", "TGV2_Dens_s3_a004_016", "TV1_ValHuber"),
            (condition, "scalar_a004_vs_TV", "TGV2_Scalar_a004", "TV1_ValHuber"),
        ]
    contrasts = paired_contrast_rows(all_rows, contrasts_def)
    write_csv(out_dir / "v21_paired_contrasts.csv", contrasts)

    replay = audit_v20_replay(all_rows)
    (out_dir / "v21_replay_audit.json").write_text(json.dumps(replay, indent=2, ensure_ascii=False), encoding="utf-8")

    report = build_report(summary, contrasts, filter_audit, rng_audit, replay)
    (out_dir / "V2_1_FAIRNESS_ABLATION_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V2_1_FAIRNESS_ABLATION_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
