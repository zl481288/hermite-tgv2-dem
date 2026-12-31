#!/usr/bin/env python3
"""Paper A v1.5 observation-distance-adaptive alpha0 dev experiment.

Independent from sealed v1.2:
  * uses hermite_tgv2_dist_adaptive_v1_5.py, a copied solver with a spatial alpha0 map;
  * regenerates the same 5 dev tiles/seeds/perturbations;
  * compares 4 distance-ramp configurations with matched lam_g=0.35 TV1_ValHuber;
  * invokes the untouched sealed v1.2 natural-DEM gate;
  * writes only to paper_a_dist_adaptive_v1_5/.

No blind tile is opened. The distance map is computed solely from the observation mask via
the benchmark EDT distance and therefore uses no ground-truth values.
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

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
TIF_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
OUT_DIR = PROJECT_DIR / "paper_a_dist_adaptive_v1_5"
V14_SUMMARY = PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4" / "v14_paired_summary.csv"

DEFAULT_TILES = [
    "swissalti3d_2022_2648-1183_2_2056_5728",
    "swissalti3d_2022_2653-1184_2_2056_5728",
    "swissalti3d_2025_2642-1181_2_2056_5728",
    "swissalti3d_2025_2643-1179_2_2056_5728",
    "swissalti3d_2025_2646-1174_2_2056_5728",
]
SEEDS = [42, 43]
BUDGET = 180
LAM_G = 0.35
ALPHA1 = 0.08
HUBER_D0 = 0.25
IRLS_ROUNDS = 3
CONV_TOL = 1e-2

# d thresholds are factors of dx; alpha values are dimensionless TGV weights.
CONFIGS = [
    {
        "id": "ramp_dx1_4_a004_016",
        "alpha_min": 0.04,
        "alpha_max": 0.16,
        "d_lo_factor": 1.0,
        "d_hi_factor": 4.0,
    },
    {
        "id": "ramp_dx1p5_4_a004_016",
        "alpha_min": 0.04,
        "alpha_max": 0.16,
        "d_lo_factor": 1.5,
        "d_hi_factor": 4.0,
    },
    {
        "id": "ramp_dx2_5_a004_016",
        "alpha_min": 0.04,
        "alpha_max": 0.16,
        "d_lo_factor": 2.0,
        "d_hi_factor": 5.0,
    },
    {
        "id": "ramp_dx2_5_a004_020",
        "alpha_min": 0.04,
        "alpha_max": 0.20,
        "d_lo_factor": 2.0,
        "d_hi_factor": 5.0,
    },
]

METRICS = [
    "elev_mae", "elev_p95", "gap_p95", "ridge_valley_mae",
    "slope_mae", "curv_mae", "staircase_idx", "d8_local_flow_match",
]

sys.path.insert(0, str(SEALED_SRC))
sys.path.insert(0, str(PROJECT_DIR))

from hermite_tgv2_dist_adaptive_v1_5 import (  # noqa: E402
    SolverConfig,
    solve_hermite_tgv2_2d as solve_adaptive_tgv2,
    solve_hermite_tv1_2d,
)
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_mean(xs) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def make_distance_alpha_map(dist_m: np.ndarray, dx: float, cfg: Dict) -> Tuple[np.ndarray, float, float]:
    d_lo = cfg["d_lo_factor"] * dx
    d_hi = cfg["d_hi_factor"] * dx
    if d_hi <= d_lo:
        raise ValueError(f"Invalid distance ramp for {cfg['id']}: {d_lo=} {d_hi=}")
    u = np.clip((dist_m - d_lo) / (d_hi - d_lo), 0.0, 1.0)
    alpha_map = cfg["alpha_min"] + (cfg["alpha_max"] - cfg["alpha_min"]) * u
    return np.asarray(alpha_map, dtype=np.float64), d_lo, d_hi


def map_region_stats(alpha_map: np.ndarray, dist_m: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(np.count_nonzero(mask))
    if n == 0:
        return {"n": 0, "alpha_mean": float("nan"), "alpha_min": float("nan"),
                "alpha_max": float("nan"), "d_mean": float("nan"), "frac_at_min": float("nan"),
                "frac_at_max": float("nan")}
    a = alpha_map[mask]
    d = dist_m[mask]
    return {
        "n": n,
        "alpha_mean": float(np.mean(a)),
        "alpha_min": float(np.min(a)),
        "alpha_max": float(np.max(a)),
        "d_mean": float(np.mean(d)),
        "frac_at_min": float(np.mean(a <= np.min(alpha_map) + 1e-12)),
        "frac_at_max": float(np.mean(a >= np.max(alpha_map) - 1e-12)),
    }


def solve_tv(obs, z_init, dx: float):
    cfg = SolverConfig(
        dx=dx, lam_g=LAM_G, alpha1=ALPHA1, alpha0=0.16,
        irls_rounds=IRLS_ROUNDS, admm_iters=BUDGET, huber_d0=HUBER_D0,
        use_huber=False, use_huber_val=True, use_huber_grad=False,
    )
    t0 = time.perf_counter()
    out = solve_hermite_tv1_2d(
        obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"], cfg, init_phi=z_init
    )
    return out, time.perf_counter() - t0


def solve_adaptive(obs, z_init, dx: float, alpha_map: np.ndarray, alpha_max: float):
    cfg = SolverConfig(
        dx=dx, lam_g=LAM_G, alpha1=ALPHA1, alpha0=alpha_max,
        irls_rounds=IRLS_ROUNDS, admm_iters=BUDGET, huber_d0=HUBER_D0,
        use_huber=False, use_huber_val=True, use_huber_grad=False,
    )
    t0 = time.perf_counter()
    out = solve_adaptive_tgv2(
        obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"], cfg,
        init_phi=z_init, alpha0_map=alpha_map,
    )
    return out, time.perf_counter() - t0


def deterministic_equivalence_test() -> Dict[str, float]:
    from hermite_tgv2_2d import SolverConfig as SealedConfig, solve_hermite_tgv2_2d as sealed_solve

    rng = np.random.default_rng(20261230)
    n = 32
    z_gt = np.cumsum(rng.normal(0, 0.15, (n, n)), axis=0) + 0.03 * np.arange(n)[None, :]
    m0 = (rng.random((n, n)) < 0.45).astype(float)
    mg = (rng.random((n, n)) < 0.45).astype(float)
    noise = rng.normal(0, 0.05, (n, n))
    z_obs = z_gt + noise
    gx = np.gradient(z_gt, 2.0)[1] + rng.normal(0, 0.02, (n, n))
    gy = np.gradient(z_gt, 2.0)[0] + rng.normal(0, 0.02, (n, n))
    common = dict(
        dx=2.0, lam_g=LAM_G, alpha1=ALPHA1, alpha0=0.11,
        irls_rounds=1, admm_iters=12, huber_d0=HUBER_D0,
        use_huber=False, use_huber_val=True, use_huber_grad=False,
    )
    a = sealed_solve(z_obs, m0, gx, gy, mg, SealedConfig(**common))
    b = solve_adaptive_tgv2(
        z_obs, m0, gx, gy, mg, SolverConfig(**common),
        alpha0_map=np.full((n, n), 0.11),
    )
    phi_diff = float(np.max(np.abs(a["phi"].astype(np.float64) - b["phi"].astype(np.float64))))
    obj_rel = abs(a["final_obj"] - b["final_obj"]) / max(1e-12, abs(a["final_obj"]))
    result = {
        "pass_float32_atol_1e-5": bool(phi_diff <= 1e-5 and obj_rel <= 1e-8),
        "max_abs_phi_diff": phi_diff,
        "objective_relative_diff": float(obj_rel),
        "sealed_final_obj": float(a["final_obj"]),
        "adaptive_constant_map_final_obj": float(b["final_obj"]),
    }
    if not result["pass_float32_atol_1e-5"]:
        raise AssertionError(f"Constant alpha0 map diverges from scalar solver: {result}")
    return result


def build_report(summary_rows: List[Dict], gate_results: Dict, equiv: Dict, v14_refs: Dict) -> str:
    lines = [
        "# Paper A v1.5 Observation-Distance-Adaptive TGV2 Dev Report",
        "",
        "## 0. Protocol",
        "",
        "- 5 explicit dev tiles × seeds 42/43 × W180; no blind tile opened.",
        f"- Fixed `lam_g={LAM_G}`, `alpha1={ALPHA1}`, `huber_d0={HUBER_D0}`, `irls_rounds={IRLS_ROUNDS}`.",
        "- Each adaptive arm is paired with a TV1_ValHuber baseline at the same `lam_g`.",
        "- `alpha0(d)` uses only EDT distance from elevation observations; no GT-derived mask enters regularization.",
        "- Sealed v1.2 gate code is called unchanged. This remains dev-only and is not a blind result.",
        "",
        "## 1. Main matched comparison",
        "",
        "| config | d lo/hi (m) | alpha range | HC Δ / wins | Gap p95 Δ / wins | other-unobs Δ | Elev p95 wins | Slope wins | Curv wins | D8 wins | conv | sealed gate |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['id']} | {r['d_lo_m']:.1f}/{r['d_hi_m']:.1f} | "
            f"{r['alpha_min']:.2f}-{r['alpha_max']:.2f} | "
            f"{r['ridge_valley_mae_delta']:.4f} / {r['ridge_valley_mae_wins']}/10 | "
            f"{r['gap_p95_delta']:.4f} / {r['gap_p95_wins']}/10 | "
            f"{r['other_mae_delta']:.4f} | {r['elev_p95_wins']}/10 | "
            f"{r['slope_mae_wins']}/10 | {r['curv_mae_wins']}/10 | "
            f"{r['d8_local_flow_match_wins']}/10 | {r['conv_n']}/10 | {r['sealed_gate_verdict']} |"
        )

    lines += [
        "",
        "## 2. Distance-map behavior inside high-curvature strata",
        "",
        "| config | mean d other/gap (m) | mean alpha0 other/gap | at max other/gap |",
        "|---|---|---|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['id']} | {r['other_d_mean']:.2f} / {r['gap_d_mean']:.2f} | "
            f"{r['other_alpha_mean']:.4f} / {r['gap_alpha_mean']:.4f} | "
            f"{100*r['other_frac_at_max']:.1f}% / {100*r['gap_frac_at_max']:.1f}% |"
        )

    lines += ["", "## 3. Sealed gate checks", ""]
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

    if v14_refs:
        lines += [
            "## 4. v1.4 scalar references (same dev protocol)",
            "",
            "| config | HC Δ / wins | Gap p95 Δ / wins | other Δ |",
            "|---|---|---|---:|",
        ]
        for label, r in v14_refs.items():
            lines.append(
                f"| {label} | {float(r['ridge_valley_mae_delta']):.4f} / {r['ridge_valley_mae_wins']}/10 | "
                f"{float(r['gap_p95_delta']):.4f} / {r['gap_p95_wins']}/10 | "
                f"{float(r['other_mae_delta']):.4f} |"
            )
        lines.append("")

    lines += [
        "## 5. Solver equivalence audit",
        "",
        f"Constant-map vs sealed scalar solver deterministic test: **{'PASS' if equiv['pass_float32_atol_1e-5'] else 'FAIL'}**; "
        f"max phi diff={equiv['max_abs_phi_diff']:.3e}, objective rel diff={equiv['objective_relative_diff']:.3e}.",
        "",
        "## 6. Artifacts",
        "",
        "- `v15_cell_metrics.csv`: per-cell metrics, strata and alpha-map statistics.",
        "- `v15_paired_summary.csv`: paired deltas/wins and map summaries.",
        "- `v15_gate_results.json`: untouched sealed gate output.",
        "- `blind_guard_audit.json`, `source_hashes.json`, `v15_equivalence_test.json`.",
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
        "guard": "strict_exact_stem_v1_5",
        "dev_whitelist": dev,
        "blind_normalized": blind,
        "warnings": warnings,
        "overlap": overlap,
        "loaded_files": loaded_meta,
        "note": "No blind tile opened; empty blind roster is not a cross-region blind certification.",
    }
    (out_dir / "blind_guard_audit.json").write_text(json.dumps(guard, indent=2, ensure_ascii=False), encoding="utf-8")

    equiv = deterministic_equivalence_test()
    (out_dir / "v15_equivalence_test.json").write_text(json.dumps(equiv, indent=2), encoding="utf-8")

    (out_dir / "source_hashes.json").write_text(json.dumps({
        str(SEALED_SRC / "run_natural_dem_gonogo.py"): sha256_file(SEALED_SRC / "run_natural_dem_gonogo.py"),
        str(SEALED_SRC / "natural_terrain_bench.py"): sha256_file(SEALED_SRC / "natural_terrain_bench.py"),
        str(SEALED_SRC / "hermite_tgv2_2d.py"): sha256_file(SEALED_SRC / "hermite_tgv2_2d.py"),
        str(PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py"): sha256_file(PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py"),
        str(Path(__file__)): sha256_file(Path(__file__)),
    }, indent=2), encoding="utf-8")

    rows: List[Dict] = []
    init_rows: List[Dict] = []
    tv_rows: List[Dict] = []
    adapt_rows: Dict[str, List[Dict]] = {c["id"]: [] for c in CONFIGS}

    for tile, z_gt, valid_mask, dx in loaded:
        for seed in SEEDS:
            obs = sample_natural_dem_observations(
                z_gt, valid_mask, dx=dx, seed=seed, obs_frac=0.25, grad_frac=0.25,
                outlier_frac=0.10, noise_sigma=0.12, stress="canopy_gaps",
            )
            z_init = build_robust_init(obs["z_obs"], obs["m0"])
            layers, signs = build_hc_masks(z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"])
            dist_m = obs["dist_to_obs_m"]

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
                "lam_g": LAM_G, "config_id": "matched_tv1",
                "runtime_s": tv_dt,
                "norm_primal": tv_out["final_norm_primal_max"],
                "norm_aux": tv_out["final_norm_aux_proxy"],
                "converged": tv_out["final_norm_primal_max"] <= CONV_TOL and tv_out["final_norm_aux_proxy"] <= CONV_TOL,
                **tv_metrics, **tv_strata,
            }
            rows.append(tv_row)
            tv_rows.append(tv_row)

            for cfg in CONFIGS:
                alpha_map, d_lo, d_hi = make_distance_alpha_map(dist_m, dx, cfg)
                print(f"[RUN] {tile} s={seed} {cfg['id']}", flush=True)
                out, dt = solve_adaptive(obs, z_init, dx, alpha_map, cfg["alpha_max"])
                metrics = evaluate_natural_dem_metrics(
                    out["phi"], z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], dist_m
                )
                strata = compute_strata(out["phi"], z_gt, layers, signs)
                map_stats = {}
                for region in ["all_high_curv", "other_unobserved", "gap_unobserved"]:
                    st = map_region_stats(alpha_map, dist_m, layers[region])
                    prefix = {"all_high_curv": "hc", "other_unobserved": "other", "gap_unobserved": "gap"}[region]
                    for k, v in st.items():
                        map_stats[f"{prefix}_{k}"] = v

                row = {
                    "tile": tile, "seed": seed, "budget": BUDGET,
                    "method": "TGV2_DistAdapt", "gate_arm": "TGV2_ValHuber",
                    "lam_g": LAM_G, "config_id": cfg["id"],
                    "alpha_min": cfg["alpha_min"], "alpha_max": cfg["alpha_max"],
                    "d_lo_m": d_lo, "d_hi_m": d_hi,
                    "runtime_s": dt,
                    "norm_primal": out["final_norm_primal_max"],
                    "norm_aux": out["final_norm_aux_proxy"],
                    "final_obj": out["final_obj"],
                    "converged": out["final_norm_primal_max"] <= CONV_TOL and out["final_norm_aux_proxy"] <= CONV_TOL,
                    **metrics, **strata, **map_stats,
                }
                rows.append(row)
                adapt_rows[cfg["id"]].append(row)

    write_csv(out_dir / "v15_cell_metrics.csv", rows)

    summary_rows: List[Dict] = []
    gate_results: Dict[str, Dict] = {}
    for cfg in CONFIGS:
        cid = cfg["id"]
        arows = adapt_rows[cid]
        summary: Dict = {
            "id": cid,
            "alpha_min": cfg["alpha_min"],
            "alpha_max": cfg["alpha_max"],
            "d_lo_m": cfg["d_lo_factor"] * 2.0,
            "d_hi_m": cfg["d_hi_factor"] * 2.0,
            "n": len(arows),
            "conv_n": sum(bool(r["converged"]) for r in arows),
            "runtime_mean_s": finite_mean([r["runtime_s"] for r in arows]),
            "other_alpha_mean": finite_mean([r["other_alpha_mean"] for r in arows]),
            "gap_alpha_mean": finite_mean([r["gap_alpha_mean"] for r in arows]),
            "other_d_mean": finite_mean([r["other_d_mean"] for r in arows]),
            "gap_d_mean": finite_mean([r["gap_d_mean"] for r in arows]),
            "other_frac_at_max": finite_mean([r["other_frac_at_max"] for r in arows]),
            "gap_frac_at_max": finite_mean([r["gap_frac_at_max"] for r in arows]),
        }
        for metric in METRICS:
            cmp = paired_values(arows, tv_rows, metric, higher_better=(metric == "d8_local_flow_match"))
            summary[f"{metric}_tgv_mean"] = cmp["tgv_mean"]
            summary[f"{metric}_tv_mean"] = cmp["tv_mean"]
            summary[f"{metric}_delta"] = cmp["delta_mean"]
            summary[f"{metric}_wins"] = cmp["wins"]
            summary[f"{metric}_all_win"] = cmp["all_win"]

        other_cmp = paired_values(
            arows, tv_rows, "all_signs__other_unobserved__mae", higher_better=False
        )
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
        requested = all(summary[f"{m}_all_win"] for m in [
            "ridge_valley_mae", "elev_p95", "gap_p95", "slope_mae", "curv_mae", "d8_local_flow_match"
        ])
        summary["requested_allwin_pass"] = bool(
            summary["conv_n"] == 10 and requested and summary["ridge_valley_mae_delta"] < 0
        )
        summary_rows.append(summary)

    write_csv(out_dir / "v15_paired_summary.csv", summary_rows)
    (out_dir / "v15_gate_results.json").write_text(
        json.dumps(gate_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    v14_refs: Dict[str, Dict] = {}
    if V14_SUMMARY.exists():
        old = list(csv.DictReader(V14_SUMMARY.open(encoding="utf-8-sig")))
        for label, lam, alpha in [("v14 scalar 0.04", "0.35", "0.04"), ("v14 scalar 0.16", "0.35", "0.16")]:
            hit = next((r for r in old if r["lam_g"] == lam and r["alpha0"] == alpha), None)
            if hit:
                # v14 used a transformed strata key.
                hit["other_mae_delta"] = hit.get("other_unobserved__mae_delta", "")
                v14_refs[label] = hit

    report = build_report(summary_rows, gate_results, equiv, v14_refs)
    (out_dir / "V1_5_DISTANCE_ADAPTIVE_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V1_5_DISTANCE_ADAPTIVE_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
