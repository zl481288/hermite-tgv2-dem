#!/usr/bin/env python3
"""Paper A v1.6 local observation-density-deficit adaptive alpha0 experiment.

This is the planned final dev mechanism screen after v1.5 showed that a single-point EDT
ramp cannot fully separate random sparse gaps from large canopy-hole rims.

The regularization map uses only the input elevation observation mask m0 and the input
validity mask:

    rho_bar = mean(m0 over valid pixels)
    rho_loc = G_sigma * m0 / rho_bar
    s       = clip(1 - rho_loc / tau_rho, 0, 1)
    alpha0  = alpha_min + (alpha_max - alpha_min) * s

No GT elevation, GT curvature, synthetic gap mask, or evaluation distance enters alpha0.
The solver is the already-audited spatial-alpha map solver from v1.5; sealed v1.2 is not
modified. Only explicit dev tiles are loaded and no blind tile is opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.ndimage import gaussian_filter

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
TIF_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
OUT_DIR = PROJECT_DIR / "paper_a_local_density_v1_6"
V15_SUMMARY = PROJECT_DIR / "paper_a_dist_adaptive_v1_5" / "v15_paired_summary.csv"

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
    DEFAULT_TILES,
    HUBER_D0,
    IRLS_ROUNDS,
    LAM_G,
    METRICS,
    SEEDS,
    deterministic_equivalence_test,
    solve_adaptive,
    solve_tv,
)

TAU_RHO = 0.65
DENSITY_TRUNCATE = 4.0
DIST_BIN_EDGES = [0, 2, 4, 6, 8, 10, 12, 16, 20]
STUBBORN_TILE = "swissalti3d_2025_2646-1174_2_2056_5728"
STUBBORN_SEED = 42

CONFIGS = [
    {"id": "dens_s3_a004_016", "sigma_px": 3.0, "alpha_min": 0.04, "alpha_max": 0.16, "tau_rho": TAU_RHO},
    {"id": "dens_s4_a004_016", "sigma_px": 4.0, "alpha_min": 0.04, "alpha_max": 0.16, "tau_rho": TAU_RHO},
    {"id": "dens_s4_a004_020", "sigma_px": 4.0, "alpha_min": 0.04, "alpha_max": 0.20, "tau_rho": TAU_RHO},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_mean(xs) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def make_density_alpha_map(
    m0: np.ndarray,
    valid_mask: np.ndarray,
    cfg: Dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    valid = np.asarray(valid_mask, dtype=bool)
    m0b = (np.asarray(m0) > 0.5).astype(np.float64)
    rho_bar = float(np.mean(m0b[valid]))
    if not np.isfinite(rho_bar) or rho_bar <= 0.0:
        raise ValueError(f"Invalid global observation density rho_bar={rho_bar}")

    # nearest boundary handling avoids an artificial density deficit at tile borders.
    local_count = gaussian_filter(
        m0b,
        sigma=float(cfg["sigma_px"]),
        mode="nearest",
        truncate=DENSITY_TRUNCATE,
    )
    rho_loc = local_count / rho_bar
    s = np.clip(1.0 - rho_loc / float(cfg["tau_rho"]), 0.0, 1.0)
    alpha_map = float(cfg["alpha_min"]) + (float(cfg["alpha_max"]) - float(cfg["alpha_min"])) * s

    # Outside the supplied valid domain, keep the minimum weight rather than creating a hole signal.
    alpha_map = np.where(valid, alpha_map, float(cfg["alpha_min"]))
    s = np.where(valid, s, 0.0)
    rho_loc = np.where(valid, rho_loc, 1.0)
    return alpha_map.astype(np.float64), rho_loc.astype(np.float64), s.astype(np.float64), rho_bar


def density_region_stats(
    alpha_map: np.ndarray,
    rho_loc: np.ndarray,
    deficit: np.ndarray,
    dist_m: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    n = int(np.count_nonzero(mask))
    if n == 0:
        return {
            "n": 0, "d_mean": float("nan"), "rho_mean": float("nan"), "deficit_mean": float("nan"),
            "alpha_mean": float("nan"), "alpha_min": float("nan"), "alpha_max": float("nan"),
            "frac_inactive": float("nan"), "frac_saturated": float("nan"),
        }
    return {
        "n": n,
        "d_mean": float(np.mean(dist_m[mask])),
        "rho_mean": float(np.mean(rho_loc[mask])),
        "deficit_mean": float(np.mean(deficit[mask])),
        "alpha_mean": float(np.mean(alpha_map[mask])),
        "alpha_min": float(np.min(alpha_map[mask])),
        "alpha_max": float(np.max(alpha_map[mask])),
        "frac_inactive": float(np.mean(deficit[mask] <= 1e-12)),
        "frac_saturated": float(np.mean(deficit[mask] >= 1.0 - 1e-12)),
    }


def build_stubborn_distance_bins(
    dist_m: np.ndarray,
    gap_mask: np.ndarray,
    interior_mask: np.ndarray,
    maps_by_config: Dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> List[Dict]:
    eval_mask = interior_mask & np.asarray(gap_mask, dtype=bool)
    rows: List[Dict] = []
    for lo, hi in zip(DIST_BIN_EDGES[:-1], DIST_BIN_EDGES[1:]):
        b = eval_mask & (dist_m >= lo) & (dist_m < hi)
        if not np.any(b):
            continue
        row = {
            "distance_bin_m": f"[{lo},{hi})",
            "n": int(np.count_nonzero(b)),
            "mean_d_m": float(np.mean(dist_m[b])),
        }
        for cid, (alpha_map, rho_loc, deficit) in maps_by_config.items():
            row[f"{cid}__rho_mean"] = float(np.mean(rho_loc[b]))
            row[f"{cid}__deficit_mean"] = float(np.mean(deficit[b]))
            row[f"{cid}__alpha_mean"] = float(np.mean(alpha_map[b]))
            row[f"{cid}__frac_saturated"] = float(np.mean(deficit[b] >= 1.0 - 1e-12))
        rows.append(row)

    total = {
        "distance_bin_m": "ALL_GAP_EVAL",
        "n": int(np.count_nonzero(eval_mask)),
        "mean_d_m": float(np.mean(dist_m[eval_mask])),
    }
    for cid, (alpha_map, rho_loc, deficit) in maps_by_config.items():
        total[f"{cid}__rho_mean"] = float(np.mean(rho_loc[eval_mask]))
        total[f"{cid}__deficit_mean"] = float(np.mean(deficit[eval_mask]))
        total[f"{cid}__alpha_mean"] = float(np.mean(alpha_map[eval_mask]))
        total[f"{cid}__frac_saturated"] = float(np.mean(deficit[eval_mask] >= 1.0 - 1e-12))
    rows.append(total)
    return rows


def build_report(summary_rows: List[Dict], gate_results: Dict, equiv: Dict, v15_refs: Dict) -> str:
    lines = [
        "# Paper A v1.6 Local Observation-Density Deficit Report",
        "",
        "## 0. Protocol",
        "",
        "- 5 explicit dev tiles × seeds 42/43 × W180; no blind tile opened.",
        f"- Fixed `lam_g={LAM_G}`, `alpha1={ALPHA1}`, `huber_d0={HUBER_D0}`, `irls_rounds={IRLS_ROUNDS}`.",
        f"- Density normalization uses `rho_bar=mean(m0[valid])`; `tau_rho={TAU_RHO}`, Gaussian `mode=nearest`, `truncate={DENSITY_TRUNCATE}`.",
        "- The alpha map is input-mask-only. Synthetic gap masks and GT curvature are used only by evaluators/strata, never by the solver.",
        "- The untouched sealed v1.2 gate is called for every arm. This remains dev-only and is not a blind result.",
        "",
        "## 1. Main matched comparison",
        "",
        "| config | sigma px | alpha range | HC Δ / wins | Gap p95 Δ / wins | other-unobs Δ | Elev p95 | Slope | Curv | D8 | conv | sealed gate |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['id']} | {r['sigma_px']:.1f} | {r['alpha_min']:.2f}-{r['alpha_max']:.2f} | "
            f"{r['ridge_valley_mae_delta']:.4f} / {r['ridge_valley_mae_wins']}/10 | "
            f"{r['gap_p95_delta']:.4f} / {r['gap_p95_wins']}/10 | "
            f"{r['other_mae_delta']:.4f} | {r['elev_p95_wins']}/10 | "
            f"{r['slope_mae_wins']}/10 | {r['curv_mae_wins']}/10 | "
            f"{r['d8_local_flow_match_wins']}/10 | {r['conv_n']}/10 | {r['sealed_gate_verdict']} |"
        )

    lines += [
        "",
        "## 2. Density-map behavior",
        "",
        "`rho` is normalized local observation density; `s` is the clipped deficit; inactive means `s=0` and saturated means `s=1`.",
        "",
        "| config | region | d mean m | rho mean | s mean | alpha mean | s=0 | s=1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        for region, label in [("other", "other unobserved"), ("gap", "gap unobserved"), ("hc", "all high-curv")]:
            lines.append(
                f"| {r['id']} | {label} | {r[f'{region}_d_mean']:.2f} | "
                f"{r[f'{region}_rho_mean']:.3f} | {r[f'{region}_deficit_mean']:.3f} | "
                f"{r[f'{region}_alpha_mean']:.4f} | "
                f"{100*r[f'{region}_frac_inactive']:.1f}% | "
                f"{100*r[f'{region}_frac_saturated']:.1f}% |"
            )

    lines += ["", "## 3. Per-cell Gap p95 paired deltas", "", "| config | tile | seed | gap Δ (TGV-TV) | HC Δ | staircase Δ vs TV |", "|---|---|---:|---:|---:|---:|"]
    for r in summary_rows:
        for cell in r["cell_details"]:
            lines.append(
                f"| {r['id']} | {cell['tile']} | {cell['seed']} | "
                f"{cell['gap_delta']:+.4f} | {cell['hc_delta']:+.4f} | {cell['stair_delta']:+.6f} |"
            )

    lines += ["", "## 4. Sealed gate checks", ""]
    for r in summary_rows:
        g = gate_results[r["id"]]
        lines += [
            f"### {r['id']}",
            "",
            f"- verdict: **{g['verdict']}**; convergence: `{g.get('conv_pass')}`",
            "- checks:",
            "```json",
            json.dumps(g.get("checks", {}), indent=2, ensure_ascii=False),
            "```",
            "",
        ]

    if v15_refs:
        lines += [
            "## 5. v1.5 distance-ramp references",
            "",
            "| config | HC Δ / wins | Gap p95 Δ / wins | other Δ |",
            "|---|---|---|---:|",
        ]
        for label, hit in v15_refs.items():
            lines.append(
                f"| {label} | {float(hit['ridge_valley_mae_delta']):.4f} / {hit['ridge_valley_mae_wins']}/10 | "
                f"{float(hit['gap_p95_delta']):.4f} / {hit['gap_p95_wins']}/10 | "
                f"{float(hit['other_mae_delta']):.4f} |"
            )
        lines.append("")

    lines += [
        "## 6. Solver equivalence",
        "",
        f"Constant-map test versus the v1.5 audited solver: **{'PASS' if equiv['pass_float32_atol_1e-5'] else 'FAIL'}**; "
        f"max phi diff={equiv['max_abs_phi_diff']:.3e}, objective rel diff={equiv['objective_relative_diff']:.3e}.",
        "",
        "## 7. Artifacts",
        "",
        "- `v16_cell_metrics.csv`: per-cell metrics, strata, convergence and density-map summaries.",
        "- `v16_paired_summary.csv`: paired macro metrics and gate verdict.",
        "- `v16_gap_cell_details.csv`: one row per config/cell for Gap, HC and staircase deltas.",
        "- `v16_stubborn_gap_density_bins.csv`: distance-binned density behavior for 2646-1174 seed42.",
        "- `v16_gate_results.json`, `v16_equivalence_test.json`, `blind_guard_audit.json`, `source_hashes.json`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=TIF_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tiles", type=str, default=",".join(DEFAULT_TILES))
    ap.add_argument("--blind-tiles", type=str, default="")
    ap.add_argument("--blind-tiles-file", type=Path, default=None)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    warnings: List[Dict] = []
    dev = parse_stem_list(args.tiles, None, "dev_tiles", warnings)
    blind = parse_stem_list(args.blind_tiles, args.blind_tiles_file, "blind_tiles", warnings)
    overlap = sorted(set(dev) & set(blind))
    if overlap:
        raise ValueError(f"Dev/blind overlap after strict normalization: {overlap}")

    files = sorted(p for p in args.data_dir.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".npy"))
    loaded = []
    loaded_meta = []
    for path in files:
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
        "guard": "strict_exact_stem_v1_6",
        "dev_whitelist": dev,
        "blind_normalized": blind,
        "warnings": warnings,
        "overlap": overlap,
        "loaded_files": loaded_meta,
        "note": "No blind tile opened; empty blind roster is not a cross-period blind-isolation audit.",
    }
    (out_dir / "blind_guard_audit.json").write_text(json.dumps(guard, indent=2, ensure_ascii=False), encoding="utf-8")

    equiv = deterministic_equivalence_test()
    (out_dir / "v16_equivalence_test.json").write_text(json.dumps(equiv, indent=2), encoding="utf-8")

    hash_files = [
        SEALED_SRC / "run_natural_dem_gonogo.py",
        SEALED_SRC / "natural_terrain_bench.py",
        SEALED_SRC / "hermite_tgv2_2d.py",
        PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py",
        PROJECT_DIR / "paper_a_dist_adaptive_v1_5.py",
        PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4.py",
        Path(__file__),
    ]
    (out_dir / "source_hashes.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in hash_files}, indent=2), encoding="utf-8"
    )

    rows: List[Dict] = []
    init_rows: List[Dict] = []
    tv_rows: List[Dict] = []
    adapt_rows: Dict[str, List[Dict]] = {c["id"]: [] for c in CONFIGS}
    cell_details: Dict[str, List[Dict]] = {c["id"]: [] for c in CONFIGS}
    stubborn_bins: List[Dict] = []

    for tile, z_gt, valid_mask, dx in loaded:
        for seed in SEEDS:
            obs = sample_natural_dem_observations(
                z_gt, valid_mask, dx=dx, seed=seed, obs_frac=0.25, grad_frac=0.25,
                outlier_frac=0.10, noise_sigma=0.12, stress="canopy_gaps",
            )
            z_init = build_robust_init(obs["z_obs"], obs["m0"])
            layers, signs = build_hc_masks(z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"])
            dist_m = obs["dist_to_obs_m"]

            maps: Dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            rho_bars = []
            for cfg in CONFIGS:
                alpha_map, rho_loc, deficit, rho_bar = make_density_alpha_map(obs["m0"], valid_mask, cfg)
                maps[cfg["id"]] = (alpha_map, rho_loc, deficit)
                rho_bars.append(rho_bar)

            if tile == STUBBORN_TILE and int(seed) == STUBBORN_SEED:
                h, w = z_gt.shape
                interior = np.zeros((h, w), dtype=bool)
                interior[4:-4, 4:-4] = True
                stubborn_bins = build_stubborn_distance_bins(dist_m, obs["gap_mask"], interior, maps)

            init_metrics = evaluate_natural_dem_metrics(
                z_init, z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], dist_m
            )
            init_strata = compute_strata(z_init, z_gt, layers, signs)
            init_row = {
                "tile": tile, "seed": seed, "budget": BUDGET, "method": "Robust_Init",
                "runtime_s": 0.0, "norm_primal": 0.0, "norm_aux": 0.0, "converged": True,
                **init_metrics, **init_strata,
            }
            rows.append(init_row)
            init_rows.append(init_row)

            print(f"[RUN] {tile} s={seed} TV1 lam={LAM_G}", flush=True)
            tv_out, tv_dt = solve_tv(obs, z_init, dx)
            tv_metrics = evaluate_natural_dem_metrics(
                tv_out["phi"], z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], dist_m
            )
            tv_strata = compute_strata(tv_out["phi"], z_gt, layers, signs)
            tv_row = {
                "tile": tile, "seed": seed, "budget": BUDGET, "method": "TV1_ValHuber",
                "lam_g": LAM_G, "config_id": "matched_tv1", "runtime_s": tv_dt,
                "norm_primal": tv_out["final_norm_primal_max"],
                "norm_aux": tv_out["final_norm_aux_proxy"],
                "converged": tv_out["final_norm_primal_max"] <= CONV_TOL and tv_out["final_norm_aux_proxy"] <= CONV_TOL,
                **tv_metrics, **tv_strata,
            }
            rows.append(tv_row)
            tv_rows.append(tv_row)

            for cfg in CONFIGS:
                cid = cfg["id"]
                alpha_map, rho_loc, deficit = maps[cid]
                print(f"[RUN] {tile} s={seed} {cid}", flush=True)
                out, dt = solve_adaptive(obs, z_init, dx, alpha_map, cfg["alpha_max"])
                metrics = evaluate_natural_dem_metrics(
                    out["phi"], z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], dist_m
                )
                strata = compute_strata(out["phi"], z_gt, layers, signs)

                density_stats: Dict[str, float] = {}
                for region, prefix in [
                    ("all_high_curv", "hc"),
                    ("other_unobserved", "other"),
                    ("gap_unobserved", "gap"),
                ]:
                    st = density_region_stats(alpha_map, rho_loc, deficit, dist_m, layers[region])
                    for k, v in st.items():
                        density_stats[f"{prefix}_{k}"] = v

                row = {
                    "tile": tile, "seed": seed, "budget": BUDGET,
                    "method": "TGV2_LocalDensityAdapt", "gate_arm": "TGV2_ValHuber",
                    "lam_g": LAM_G, "config_id": cid,
                    "sigma_px": cfg["sigma_px"], "tau_rho": cfg["tau_rho"],
                    "rho_bar": rho_bars[0],
                    "alpha_min": cfg["alpha_min"], "alpha_max": cfg["alpha_max"],
                    "runtime_s": dt,
                    "norm_primal": out["final_norm_primal_max"],
                    "norm_aux": out["final_norm_aux_proxy"],
                    "final_obj": out["final_obj"],
                    "converged": out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    **metrics, **strata, **density_stats,
                }
                rows.append(row)
                adapt_rows[cid].append(row)
                cell_details[cid].append({
                    "tile": tile,
                    "seed": seed,
                    "gap_delta": float(metrics["gap_p95"] - tv_metrics["gap_p95"]),
                    "hc_delta": float(metrics["ridge_valley_mae"] - tv_metrics["ridge_valley_mae"]),
                    "stair_delta": float(metrics["staircase_idx"] - tv_metrics["staircase_idx"]),
                    "tgv_gap_p95": float(metrics["gap_p95"]),
                    "tv_gap_p95": float(tv_metrics["gap_p95"]),
                    "tgv_hc_mae": float(metrics["ridge_valley_mae"]),
                    "tv_hc_mae": float(tv_metrics["ridge_valley_mae"]),
                })

    write_csv(out_dir / "v16_cell_metrics.csv", rows)

    summary_rows: List[Dict] = []
    gate_results: Dict[str, Dict] = {}
    detail_rows: List[Dict] = []

    for cfg in CONFIGS:
        cid = cfg["id"]
        arows = adapt_rows[cid]
        summary: Dict = {
            "id": cid,
            "sigma_px": cfg["sigma_px"],
            "tau_rho": cfg["tau_rho"],
            "alpha_min": cfg["alpha_min"],
            "alpha_max": cfg["alpha_max"],
            "rho_bar": finite_mean([r["rho_bar"] for r in arows]),
            "n": len(arows),
            "conv_n": sum(bool(r["converged"]) for r in arows),
            "runtime_mean_s": finite_mean([r["runtime_s"] for r in arows]),
        }
        for prefix in ["hc", "other", "gap"]:
            for field in ["d_mean", "rho_mean", "deficit_mean", "alpha_mean", "frac_inactive", "frac_saturated"]:
                summary[f"{prefix}_{field}"] = finite_mean([r[f"{prefix}_{field}"] for r in arows])

        for metric in METRICS:
            cmp = paired_values(arows, tv_rows, metric, higher_better=(metric == "d8_local_flow_match"))
            summary[f"{metric}_tgv_mean"] = cmp["tgv_mean"]
            summary[f"{metric}_tv_mean"] = cmp["tv_mean"]
            summary[f"{metric}_delta"] = cmp["delta_mean"]
            summary[f"{metric}_wins"] = cmp["wins"]
            summary[f"{metric}_all_win"] = cmp["all_win"]

        other_cmp = paired_values(arows, tv_rows, "all_signs__other_unobserved__mae", higher_better=False)
        summary["other_mae_delta"] = other_cmp["delta_mean"]
        summary["other_mae_wins"] = other_cmp["wins"]

        gate_rows: List[Dict] = []
        for ir, tr, ar in zip(init_rows, tv_rows, arows):
            for source, arm in [(ir, "Robust_Init"), (tr, "TV1_ValHuber"), (ar, "TGV2_ValHuber")]:
                gate_rows.append({
                    "tile": source["tile"], "seed": source["seed"], "budget": BUDGET,
                    "arm": arm, "norm_primal": source["norm_primal"], "norm_aux": source["norm_aux"],
                    "time_s": source["runtime_s"], **{k: source[k] for k in METRICS},
                })
        gate = evaluate_natural_gonogo_gate(gate_rows, [BUDGET], len(loaded) * len(SEEDS), mode="geotiff")
        gate_results[cid] = gate
        summary["sealed_gate_verdict"] = gate["verdict"]
        summary["sealed_full_gate_pass"] = gate["verdict"] == "GO_NATURAL_DEM_DEV_FULL"
        summary["cell_details"] = cell_details[cid]
        summary_rows.append(summary)

        for d in cell_details[cid]:
            detail_rows.append({"config_id": cid, **d})

    # CSV writer cannot serialize nested cell_details; write summary without that key.
    flat_summary = [{k: v for k, v in r.items() if k != "cell_details"} for r in summary_rows]
    write_csv(out_dir / "v16_paired_summary.csv", flat_summary)
    write_csv(out_dir / "v16_gap_cell_details.csv", detail_rows)
    if stubborn_bins:
        write_csv(out_dir / "v16_stubborn_gap_density_bins.csv", stubborn_bins)
    (out_dir / "v16_gate_results.json").write_text(
        json.dumps(gate_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    v15_refs: Dict[str, Dict] = {}
    if V15_SUMMARY.exists():
        old = list(csv.DictReader(V15_SUMMARY.open(encoding="utf-8-sig")))
        for label, cid in [
            ("v1.5 d4-10 a.04-.16", "ramp_dx2_5_a004_016"),
            ("v1.5 d4-10 a.04-.20", "ramp_dx2_5_a004_020"),
        ]:
            hit = next((r for r in old if r["id"] == cid), None)
            if hit:
                v15_refs[label] = hit

    report = build_report(summary_rows, gate_results, equiv, v15_refs)
    (out_dir / "V1_6_LOCAL_DENSITY_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V1_6_LOCAL_DENSITY_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
