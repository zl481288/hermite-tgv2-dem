#!/usr/bin/env python3
"""Paper A v2.0 classic DEM interpolation baselines and frozen Hermite arms.

Dev-only, same five tiles/seeds/corruptions/evaluator as v1.2-v1.6. No blind tile is
opened and the sealed v1.2 directory is not modified.

Classic elevation-only baselines:
  * TIN_Linear: Delaunay linear interpolation with nearest fallback outside hull.
  * IDW_k16_p2: local inverse-distance weighting.
  * TPS_k32: local thin-plate spline / biharmonic RBF with measurement-noise smoothing.
  * OK_k24_exp: local ordinary kriging with an exponential covariance and nugget.

Hermite/TGV arms:
  * Robust_Init
  * TV1_ValHuber, lam_g=0.35
  * TGV2 scalar alpha0=0.16 and 0.04
  * TGV2_Dens_s3_a004_016 (frozen v1.6 density-deficit map)

The classic methods intentionally use only m0/z_obs; they do not use Hermite gradients or
Huber robustness. That difference is part of the method comparison.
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
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RBFInterpolator
from scipy.spatial import cKDTree

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
TIF_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
OUT_DIR = PROJECT_DIR / "paper_a_classic_baselines_v2_0"

sys.path.insert(0, str(SEALED_SRC))
sys.path.insert(0, str(PROJECT_DIR))

from natural_terrain_bench import (  # noqa: E402
    build_robust_init,
    evaluate_natural_dem_metrics,
    load_geotiff_or_npy_tile,
    sample_natural_dem_observations,
)
from run_natural_dem_gonogo import evaluate_natural_gonogo_gate  # noqa: E402
from paper_a_alpha_lam_sweep_v1_4 import (  # noqa: E402
    ALPHA1,
    BUDGET,
    CONV_TOL,
    HUBER_D0,
    IRLS_ROUNDS,
    METRICS,
    build_hc_masks,
    compute_strata,
    paired_values,
    parse_stem_list,
    write_csv,
)
from paper_a_dist_adaptive_v1_5 import LAM_G, solve_adaptive, solve_tv  # noqa: E402
from paper_a_local_density_v1_6 import CONFIGS as DENSITY_CONFIGS, make_density_alpha_map  # noqa: E402

DEFAULT_TILES = [
    "swissalti3d_2022_2648-1183_2_2056_5728",
    "swissalti3d_2022_2653-1184_2_2056_5728",
    "swissalti3d_2025_2642-1181_2_2056_5728",
    "swissalti3d_2025_2643-1179_2_2056_5728",
    "swissalti3d_2025_2646-1174_2_2056_5728",
]
SEEDS = [42, 43]
OBS_FRAC = 0.25
GRAD_FRAC = 0.25
OUTLIER_FRAC = 0.10
NOISE_SIGMA = 0.12
STRESS = "canopy_gaps"

IDW_K = 16
IDW_POWER = 2.0
TPS_K = 32
TPS_SMOOTHING = NOISE_SIGMA ** 2
KRIG_K = 24
KRIG_RANGE_FACTOR_DX = 8.0
MIN_PSILL = 0.01
KRIG_CHUNK = 2048

FROZEN_DENSITY_ID = "dens_s3_a004_016"
SCALAR_ALPHAS = [0.16, 0.04]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_mean(xs) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def observation_points(obs: Dict[str, np.ndarray], dx: float) -> Tuple[np.ndarray, np.ndarray]:
    m = obs["m0"] > 0.5
    ii, jj = np.nonzero(m)
    pts = np.column_stack([jj.astype(np.float64) * dx, ii.astype(np.float64) * dx])
    vals = obs["z_obs"][m].astype(np.float64)
    return pts, vals


def grid_points(shape: Tuple[int, int], dx: float) -> np.ndarray:
    h, w = shape
    rr, cc = np.mgrid[0:h, 0:w]
    return np.column_stack([cc.ravel() * dx, rr.ravel() * dx])


def reshape_phi(flat: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    return np.asarray(flat, dtype=np.float64).reshape(shape)


def interpolate_tin(pts: np.ndarray, vals: np.ndarray, q: np.ndarray, shape, dx) -> np.ndarray:
    linear = LinearNDInterpolator(pts, vals, fill_value=np.nan)
    phi = linear(q)
    bad = ~np.isfinite(phi)
    if np.any(bad):
        nearest = NearestNDInterpolator(pts, vals)
        phi[bad] = nearest(q[bad])
    return reshape_phi(phi, shape)


def interpolate_idw(pts: np.ndarray, vals: np.ndarray, q: np.ndarray, shape, dx) -> np.ndarray:
    tree = cKDTree(pts)
    k = min(IDW_K, len(vals))
    dist, idx = tree.query(q, k=k)
    if k == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    zn = vals[idx]
    eps2 = (0.5 * dx) ** 2
    w = 1.0 / (dist ** IDW_POWER + eps2)
    phi = np.sum(w * zn, axis=1) / np.sum(w, axis=1)
    exact = dist[:, 0] <= 1e-10
    if np.any(exact):
        phi[exact] = zn[exact, 0]
    return reshape_phi(phi, shape)


def interpolate_tps(pts: np.ndarray, vals: np.ndarray, q: np.ndarray, shape, dx) -> np.ndarray:
    k = min(TPS_K, len(vals))
    rbf = RBFInterpolator(
        pts,
        vals,
        neighbors=k,
        smoothing=TPS_SMOOTHING,
        kernel="thin_plate_spline",
        degree=1,
    )
    phi = rbf(q)
    bad = ~np.isfinite(phi)
    if np.any(bad):
        nearest = NearestNDInterpolator(pts, vals)
        phi[bad] = nearest(q[bad])
    return reshape_phi(phi, shape)


def estimate_exponential_sill(pts: np.ndarray, vals: np.ndarray, dx: float) -> Dict[str, float]:
    tree = cKDTree(pts)
    dist, idx = tree.query(pts, k=2)
    h0 = float(np.median(dist[:, 1]))
    pair_sq = (vals - vals[idx[:, 1]]) ** 2
    gamma_h0 = 0.5 * float(np.median(pair_sq))
    range_m = KRIG_RANGE_FACTOR_DX * dx
    denom = max(1.0 - np.exp(-h0 / range_m), 1e-6)
    partial_sill = max(gamma_h0 - NOISE_SIGMA ** 2, MIN_PSILL) / denom
    return {
        "nearest_median_distance_m": h0,
        "gamma_h0_m2": gamma_h0,
        "range_m": range_m,
        "nugget_m2": NOISE_SIGMA ** 2,
        "partial_sill_m2": float(partial_sill),
    }


def interpolate_ordinary_kriging(
    pts: np.ndarray,
    vals: np.ndarray,
    q: np.ndarray,
    shape,
    dx: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    stats = estimate_exponential_sill(pts, vals, dx)
    tree = cKDTree(pts)
    k = min(KRIG_K, len(vals))
    range_m = stats["range_m"]
    psill = stats["partial_sill_m2"]
    nugget = stats["nugget_m2"]

    dist_q, idx_q = tree.query(q, k=k)
    if k == 1:
        dist_q = dist_q[:, None]
        idx_q = idx_q[:, None]

    out = np.empty(q.shape[0], dtype=np.float64)
    for start in range(0, q.shape[0], KRIG_CHUNK):
        stop = min(start + KRIG_CHUNK, q.shape[0])
        dq = dist_q[start:stop]
        iq = idx_q[start:stop]
        xn = pts[iq]
        zn = vals[iq]

        diff = xn[:, :, None, :] - xn[:, None, :, :]
        dxx = np.sqrt(np.sum(diff * diff, axis=-1))
        kxx = psill * np.exp(-dxx / range_m)
        diag = np.arange(k)
        kxx[:, diag, diag] += nugget
        jitter = 1e-8 * np.maximum(1.0, np.trace(kxx, axis1=1, axis2=2) / k)
        kxx[:, diag, diag] += jitter[:, None]

        cqx = psill * np.exp(-dq / range_m)
        b_size = stop - start
        system = np.zeros((b_size, k + 1, k + 1), dtype=np.float64)
        system[:, :k, :k] = kxx
        system[:, :k, k] = 1.0
        system[:, k, :k] = 1.0
        rhs = np.zeros((b_size, k + 1), dtype=np.float64)
        rhs[:, :k] = cqx
        rhs[:, k] = 1.0

        sol = np.linalg.solve(system, rhs[..., None])[..., 0]
        weights = sol[:, :k]
        out[start:stop] = np.einsum("qk,qk->q", weights, zn)

    bad = ~np.isfinite(out)
    if np.any(bad):
        nearest = NearestNDInterpolator(pts, vals)
        out[bad] = nearest(q[bad])
    return reshape_phi(out, shape), stats


def solve_scalar_tgv(obs, z_init, dx: float, alpha0: float):
    alpha_map = np.full(z_init.shape, alpha0, dtype=np.float64)
    return solve_adaptive(obs, z_init, dx, alpha_map, alpha0)


def evaluate_row(phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs):
    metrics = evaluate_natural_dem_metrics(
        phi, z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], dist_m
    )
    strata = compute_strata(phi, z_gt, layers, signs)
    return metrics, strata


def build_summary(method_rows: Dict[str, List[Dict]], tv_rows: List[Dict], dens_rows: List[Dict]) -> List[Dict]:
    summary = []
    for method, rows in method_rows.items():
        row: Dict[str, object] = {
            "method": method,
            "n": len(rows),
            "runtime_mean_s": finite_mean([r["runtime_s"] for r in rows]),
        }
        for metric in METRICS:
            cmp = paired_values(rows, tv_rows, metric, higher_better=(metric == "d8_local_flow_match"))
            row[f"{metric}_mean"] = cmp["tgv_mean"]
            row[f"{metric}_tv_delta"] = cmp["delta_mean"]
            row[f"{metric}_tv_wins"] = cmp["wins"]
        dcmp = paired_values(rows, dens_rows, "ridge_valley_mae", higher_better=False)
        gcmp = paired_values(rows, dens_rows, "gap_p95", higher_better=False)
        ocmp = paired_values(rows, dens_rows, "all_signs__other_unobserved__mae", higher_better=False)
        row["hc_delta_vs_dens"] = dcmp["delta_mean"]
        row["gap_delta_vs_dens"] = gcmp["delta_mean"]
        row["other_delta_vs_dens"] = ocmp["delta_mean"]
        for field, short in [
            ("all_signs__other_unobserved__mae", "other_mae"),
            ("all_signs__gap_unobserved__mae", "gap_strata_mae"),
            ("all_signs__obs_clean__mae", "clean_mae"),
            ("all_signs__obs_outlier__mae", "outlier_mae"),
        ]:
            row[short] = finite_mean([r[field] for r in rows])
        summary.append(row)
    return summary


def build_report(summary: List[Dict], gate_results: Dict, kriging_stats: List[Dict]) -> str:
    lines = [
        "# Paper A v2.0 Classic DEM Baselines and Frozen Hermite Arms",
        "",
        "## Protocol",
        "",
        "- 5 explicit dev tiles × seeds 42/43; W180 for Hermite/TV solvers; no blind tile opened.",
        f"- Same perturbations: obs={OBS_FRAC}, grad={GRAD_FRAC}, outliers={OUTLIER_FRAC}, noise={NOISE_SIGMA} m, stress={STRESS}.",
        f"- IDW k={IDW_K}, p={IDW_POWER}; local TPS k={TPS_K}, smoothing={TPS_SMOOTHING:.6g}; OK k={KRIG_K}, range={KRIG_RANGE_FACTOR_DX:g} dx, nugget={NOISE_SIGMA**2:.4f}.",
        "- Classic baselines are elevation-only and do not use gradients or Huber weights.",
        "- `TGV2_Dens_s3_a004_016` is the frozen v1.6 dev arm.",
        "",
        "## Main table",
        "",
        "Δ columns are method minus matched TV1; negative is better except D8. Wins are out of 10 cells.",
        "",
        "| method | runtime s | HC mean | HC Δ/wins | Gap p95 mean | Gap Δ/wins | Elev p95 Δ | Slope Δ | Curv Δ | D8 Δ |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['method']} | {r['runtime_mean_s']:.3f} | "
            f"{r['ridge_valley_mae_mean']:.4f} | {r['ridge_valley_mae_tv_delta']:+.4f}/{r['ridge_valley_mae_tv_wins']} | "
            f"{r['gap_p95_mean']:.4f} | {r['gap_p95_tv_delta']:+.4f}/{r['gap_p95_tv_wins']} | "
            f"{r['elev_p95_tv_delta']:+.4f} | {r['slope_mae_tv_delta']:+.4f} | "
            f"{r['curv_mae_tv_delta']:+.4f} | {r['d8_local_flow_match_tv_delta']:+.3f} |"
        )

    lines += ["", "## Comparison against frozen density TGV", "", "| method | HC Δ vs Dens | Gap Δ vs Dens | other-strata MAE Δ vs Dens |", "|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['method']} | {r['hc_delta_vs_dens']:+.4f} | {r['gap_delta_vs_dens']:+.4f} | {r['other_delta_vs_dens']:+.4f} |")

    lines += ["", "## Sealed gate for Hermite arms", ""]
    for arm, gate in gate_results.items():
        checks = gate.get("checks", {})
        lines.append(
            f"- `{arm}`: **{gate.get('verdict')}**; conv={gate.get('conv_pass')}; "
            f"gap_win={checks.get('gap_p95_win')}; HC_win={checks.get('ridge_valley_win')}; "
            f"elev={checks.get('elev_win')}; geom={checks.get('geom_local_flow_win')}; "
            f"init_core={checks.get('beats_robust_init_core')}."
        )

    if kriging_stats:
        lines += ["", "## Kriging parameter audit (first cell per tile/seed)", "", "| tile | seed | h0 m | gamma(h0) m² | range m | partial sill m² |", "|---|---:|---:|---:|---:|---:|"]
        for s in kriging_stats:
            lines.append(
                f"| {s['tile']} | {s['seed']} | {s['nearest_median_distance_m']:.3f} | "
                f"{s['gamma_h0_m2']:.4f} | {s['range_m']:.2f} | {s['partial_sill_m2']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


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
        "guard": "strict_exact_stem_v2_0",
        "dev_whitelist": dev,
        "blind_normalized": blind,
        "warnings": warnings,
        "overlap": overlap,
        "loaded_files": loaded_meta,
        "note": "No blind tile opened. Empty blind roster is not a blind-isolation certification.",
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
        Path(__file__),
    ]
    (out_dir / "source_hashes.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in hash_files}, indent=2), encoding="utf-8"
    )
    params = {
        "idw_k": IDW_K, "idw_power": IDW_POWER,
        "tps_k": TPS_K, "tps_smoothing": TPS_SMOOTHING,
        "kriging_k": KRIG_K, "kriging_range_factor_dx": KRIG_RANGE_FACTOR_DX,
        "kriging_nugget_m2": NOISE_SIGMA ** 2, "kriging_min_partial_sill": MIN_PSILL,
        "lam_g": LAM_G, "alpha1": ALPHA1, "huber_d0": HUBER_D0,
        "irls_rounds": IRLS_ROUNDS, "budget": BUDGET,
        "frozen_density_config": next(c for c in DENSITY_CONFIGS if c["id"] == FROZEN_DENSITY_ID),
        "scalar_alphas": SCALAR_ALPHAS,
        "classic_use_gradients": False,
        "classic_use_huber": False,
    }
    (out_dir / "baseline_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

    method_rows: Dict[str, List[Dict]] = {}
    init_rows: List[Dict] = []
    tv_rows: List[Dict] = []
    dens_rows: List[Dict] = []
    gate_inputs: Dict[str, List[Tuple[Dict, Dict, Dict]]] = {
        "TGV2_Scalar_a016": [],
        "TGV2_Scalar_a004": [],
        "TGV2_Dens_s3_a004_016": [],
    }
    kriging_audit: List[Dict] = []
    all_rows: List[Dict] = []
    cell_count = 0

    for tile, z_gt, valid_mask, dx in loaded:
        for seed in seeds:
            if args.max_cells and cell_count >= args.max_cells:
                break
            cell_count += 1
            print(f"[CELL {cell_count}] {tile} seed={seed}", flush=True)
            obs = sample_natural_dem_observations(
                z_gt, valid_mask, dx=dx, seed=seed, obs_frac=OBS_FRAC, grad_frac=GRAD_FRAC,
                outlier_frac=OUTLIER_FRAC, noise_sigma=NOISE_SIGMA, stress=STRESS,
            )
            z_init = build_robust_init(obs["z_obs"], obs["m0"])
            layers, signs = build_hc_masks(z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"])
            dist_m = obs["dist_to_obs_m"]
            pts, vals = observation_points(obs, dx)
            q = grid_points(z_gt.shape, dx)

            def add_method(method: str, phi: np.ndarray, runtime: float, converged: bool = True, extra: Optional[Dict] = None):
                metrics, strata = evaluate_row(phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs)
                row = {
                    "tile": tile, "seed": seed, "budget": BUDGET, "method": method,
                    "runtime_s": runtime, "converged": converged,
                    "norm_primal": 0.0, "norm_aux": 0.0,
                    **metrics, **strata, **(extra or {}),
                }
                all_rows.append(row)
                method_rows.setdefault(method, []).append(row)
                return row

            init_row = add_method("Robust_Init", z_init, 0.0)
            init_rows.append(init_row)

            t0 = time.perf_counter(); phi = interpolate_tin(pts, vals, q, z_gt.shape, dx); dt = time.perf_counter() - t0
            add_method("TIN_Linear", phi, dt)

            t0 = time.perf_counter(); phi = interpolate_idw(pts, vals, q, z_gt.shape, dx); dt = time.perf_counter() - t0
            add_method("IDW_k16_p2", phi, dt)

            t0 = time.perf_counter(); phi = interpolate_tps(pts, vals, q, z_gt.shape, dx); dt = time.perf_counter() - t0
            add_method("TPS_k32_smooth", phi, dt)

            t0 = time.perf_counter()
            phi, kstats = interpolate_ordinary_kriging(pts, vals, q, z_gt.shape, dx)
            dt = time.perf_counter() - t0
            kstats.update({"tile": tile, "seed": seed})
            kriging_audit.append(kstats)
            add_method("OrdinaryKriging_k24_exp", phi, dt, extra={f"krig_{k}": v for k, v in kstats.items() if isinstance(v, float)})

            print("  TV1", flush=True)
            tv_out, tv_dt = solve_tv(obs, z_init, dx)
            tv_row = add_method(
                "TV1_ValHuber", tv_out["phi"], tv_dt,
                tv_out["final_norm_primal_max"] <= CONV_TOL and tv_out["final_norm_aux_proxy"] <= CONV_TOL,
                {"norm_primal": tv_out["final_norm_primal_max"], "norm_aux": tv_out["final_norm_aux_proxy"]},
            )
            tv_rows.append(tv_row)

            for alpha in SCALAR_ALPHAS:
                method = f"TGV2_Scalar_a{alpha:g}".replace("a0.16", "a016").replace("a0.04", "a004")
                print(f"  {method}", flush=True)
                out, dt = solve_scalar_tgv(obs, z_init, dx, alpha)
                row = add_method(
                    method, out["phi"], dt,
                    out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    {"alpha0": alpha, "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]},
                )
                gate_inputs[method].append((init_row, tv_row, row))

            dens_cfg = next(c for c in DENSITY_CONFIGS if c["id"] == FROZEN_DENSITY_ID)
            alpha_map, rho_loc, deficit, rho_bar = make_density_alpha_map(obs["m0"], valid_mask, dens_cfg)
            print(f"  {FROZEN_DENSITY_ID}", flush=True)
            out, dt = solve_adaptive(obs, z_init, dx, alpha_map, dens_cfg["alpha_max"])
            dens_row = add_method(
                "TGV2_Dens_s3_a004_016", out["phi"], dt,
                out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                {
                    "alpha0_min": dens_cfg["alpha_min"], "alpha0_max": dens_cfg["alpha_max"],
                    "sigma_px": dens_cfg["sigma_px"], "tau_rho": dens_cfg["tau_rho"], "rho_bar": rho_bar,
                    "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"],
                },
            )
            dens_rows.append(dens_row)
            gate_inputs["TGV2_Dens_s3_a004_016"].append((init_row, tv_row, dens_row))

        if args.max_cells and cell_count >= args.max_cells:
            break

    write_csv(out_dir / "v20_cell_metrics.csv", all_rows)
    summary = build_summary(method_rows, tv_rows, dens_rows)
    write_csv(out_dir / "v20_method_summary.csv", summary)
    write_csv(out_dir / "v20_kriging_parameter_audit.csv", kriging_audit)

    gate_results: Dict[str, Dict] = {}
    n_cells = len(tv_rows)
    for arm, triples in gate_inputs.items():
        gate_rows: List[Dict] = []
        for ir, tr, ar in triples:
            for source, arm_name in [(ir, "Robust_Init"), (tr, "TV1_ValHuber"), (ar, "TGV2_ValHuber")]:
                gate_rows.append({
                    "tile": source["tile"], "seed": source["seed"], "budget": BUDGET,
                    "arm": arm_name, "norm_primal": source["norm_primal"], "norm_aux": source["norm_aux"],
                    "time_s": source["runtime_s"], **{k: source[k] for k in METRICS},
                })
        gate_results[arm] = evaluate_natural_gonogo_gate(gate_rows, [BUDGET], n_cells, mode="geotiff")
    (out_dir / "v20_gate_results.json").write_text(json.dumps(gate_results, indent=2, ensure_ascii=False), encoding="utf-8")

    report = build_report(summary, gate_results, kriging_audit)
    (out_dir / "V2_0_CLASSIC_BASELINES_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V2_0_CLASSIC_BASELINES_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
