#!/usr/bin/env python3
"""Paper A natural-DEM dev-only alpha0/lam_g sweep (v1.4).

Read-only with respect to the sealed v1.2 directory.  This script:
  * regenerates the exact five dev tiles / seeds / perturbations used by v1.2-v1.3;
  * runs TGV2_ValHuber for alpha0 in {0.04,0.08,0.12,0.16} at lam_g in {0.35,0.60};
  * compares every TGV2 configuration with a TV1_ValHuber baseline at the SAME lam_g;
  * keeps Robust_Init and invokes the sealed v1.2 full gate unchanged;
  * records high-curvature layer/signed-bias diagnostics and ADMM convergence;
  * uses strict stem normalization for dev/blind tile guards.

This is a dev-only mechanism screen.  It does not open held-out blind tiles and does not
modify sealed v1.2 code or results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
TIF_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
OUT_DIR = PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4"

DEFAULT_TILES = [
    "swissalti3d_2022_2648-1183_2_2056_5728",
    "swissalti3d_2022_2653-1184_2_2056_5728",
    "swissalti3d_2025_2642-1181_2_2056_5728",
    "swissalti3d_2025_2643-1179_2_2056_5728",
    "swissalti3d_2025_2646-1174_2_2056_5728",
]
DEFAULT_SEEDS = [42, 43]
DEFAULT_ALPHAS = [0.04, 0.08, 0.12, 0.16]
DEFAULT_LAMS = [0.35, 0.60]
BUDGET = 180

OBS_FRAC = 0.25
GRAD_FRAC = 0.25
OUTLIER_FRAC = 0.10
NOISE_SIGMA = 0.12
STRESS = "canopy_gaps"
ALPHA1 = 0.08
HUBER_D0 = 0.25
IRLS_ROUNDS = 3
CONV_TOL = 1.0e-2

METRICS = [
    "elev_mae",
    "elev_p95",
    "gap_p95",
    "ridge_valley_mae",
    "slope_mae",
    "curv_mae",
    "staircase_idx",
    "d8_local_flow_match",
]
LOWER_BETTER = {
    "elev_mae": True,
    "elev_p95": True,
    "gap_p95": True,
    "ridge_valley_mae": True,
    "slope_mae": True,
    "curv_mae": True,
    "staircase_idx": True,
    "d8_local_flow_match": False,
}

# v1.3 deterministic replay anchors for alpha0=0.16, lam_g=0.35.
EXPECTED_V13 = {
    "TGV2": {
        "elev_mae": 0.2979333731684054,
        "elev_p95": 1.1386938476562496,
        "gap_p95": 3.362709960937498,
        "ridge_valley_mae": 0.8102643646202046,
        "slope_mae": 3.2350393913491793,
        "curv_mae": 0.0745039442699484,
        "d8_local_flow_match": 74.40501466382072,
    },
    "TV1": {
        "elev_mae": 0.3735999717672707,
        "elev_p95": 1.4488803100585934,
        "gap_p95": 3.769383850097654,
        "ridge_valley_mae": 0.7593555100898486,
        "slope_mae": 4.23881203127907,
        "curv_mae": 0.08356022555671794,
        "d8_local_flow_match": 70.72817985785393,
    },
}

sys.path.insert(0, str(SEALED_SRC))
from hermite_tgv2_2d import SolverConfig, solve_hermite_tgv2_2d, solve_hermite_tv1_2d  # noqa: E402
from natural_terrain_bench import (  # noqa: E402
    build_robust_init,
    evaluate_natural_dem_metrics,
    load_geotiff_or_npy_tile,
    sample_natural_dem_observations,
    _central_grad_and_curv,
)
from run_natural_dem_gonogo import evaluate_natural_gonogo_gate  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def parse_stem_token(raw: object, source: str, warnings: List[str]) -> str:
    """Normalize one pasted tile token to an exact file stem, failing closed on ambiguity.

    Accepts bare stems, paths, and .tif/.tiff/.npy filenames.  A trailing all-digit paste
    artifact such as ``foo.tif 1179756`` is removed and audited.  Any other internal text
    raises rather than silently producing a stem that cannot match.
    """
    s = str(raw).strip().strip('"').strip("'")
    if not s:
        return ""

    actions: List[str] = []
    parts = s.split()
    if len(parts) > 1:
        if all(re.fullmatch(r"\d+", p) for p in parts[1:]):
            actions.append("removed_trailing_numeric_metadata")
            s = parts[0]
        else:
            raise ValueError(
                f"Malformed tile stem in {source}: {s!r}. Expected one stem/filename per "
                "comma/newline entry; use --blind-tiles-file for a clean roster."
            )

    p = Path(s)
    if str(p.parent) not in (".", ""):
        actions.append("took_basename_from_path")
    name = p.name
    for ext in (".tif", ".tiff", ".npy"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            actions.append("removed_image_extension")
            break

    if actions:
        warnings.append({
            "source": source,
            "original": str(raw).strip(),
            "normalized": name,
            "actions": actions,
        })

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(
            f"Normalized tile stem {name!r} from {source} contains unsupported characters."
        )
    return name


def parse_stem_list(
    value: Optional[str],
    file_path: Optional[Path],
    source_name: str,
    warnings: List[Dict],
) -> List[str]:
    tokens: List[str] = []
    if value:
        tokens.extend(re.split(r"[,\n;]+", value))
    if file_path is not None:
        text = file_path.read_text(encoding="utf-8-sig")
        tokens.extend(re.split(r"[,\n;]+", text))
    stems = [parse_stem_token(t, source_name, warnings) for t in tokens]
    return sorted(set(s for s in stems if s))


def guard_self_test() -> None:
    warnings: List[Dict] = []
    cases = [
        ("swissalti3d_2025_2643-1179_2_2056_5728.tif", "swissalti3d_2025_2643-1179_2_2056_5728"),
        (r"C:\data\swissalti3d_2025_2643-1179_2_2056_5728.tif", "swissalti3d_2025_2643-1179_2_2056_5728"),
        ("swissalti3d_2022_2648-1183_2_2056_5728.tif 1179756", "swissalti3d_2022_2648-1183_2_2056_5728"),
    ]
    for raw, expected in cases:
        got = parse_stem_token(raw, "self_test", warnings)
        assert got == expected, (raw, got, expected)
    try:
        parse_stem_token("foo.tif unexpected text", "self_test", warnings)
    except ValueError:
        pass
    else:
        raise AssertionError("Ambiguous non-numeric trailing token must fail closed.")
    print(json.dumps({"guard_self_test": "PASS", "warnings": warnings}, indent=2))


def build_hc_masks(
    z_gt: np.ndarray,
    valid_mask: np.ndarray,
    dx: float,
    m0: np.ndarray,
    out_mask: np.ndarray,
    gap_mask: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    h, w = z_gt.shape
    border = 4
    interior = np.zeros((h, w), dtype=bool)
    interior[border : h - border, border : w - border] = True
    eval_v5 = interior & binary_erosion(
        valid_mask, structure=np.ones((5, 5), dtype=bool), border_value=False
    )
    _, _, curv = _central_grad_and_curv(z_gt, dx)
    threshold = float(np.percentile(np.abs(curv[eval_v5]), 90))
    hc = eval_v5 & (np.abs(curv) >= threshold)

    m0b = m0 > 0.5
    outb = np.asarray(out_mask, dtype=bool)
    gapb = np.asarray(gap_mask, dtype=bool)
    layers = {
        "all_high_curv": hc,
        "obs_clean": hc & m0b & ~outb,
        "obs_outlier": hc & outb,
        "gap_unobserved": hc & gapb & ~m0b,
        "other_unobserved": hc & ~m0b & ~gapb,
    }
    signs = {
        "all_signs": hc,
        "curv_positive": hc & (curv > 0.0),
        "curv_negative": hc & (curv < 0.0),
    }
    return layers, signs


def mask_stats(err: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(np.count_nonzero(mask))
    if n == 0:
        return {"n": 0, "mae": float("nan"), "bias_mean": float("nan"), "abs_bias": float("nan")}
    signed = err[mask]
    bias = float(np.mean(signed))
    return {
        "n": n,
        "mae": float(np.mean(np.abs(signed))),
        "bias_mean": bias,
        "abs_bias": abs(bias),
    }


def compute_strata(
    phi: np.ndarray,
    z_gt: np.ndarray,
    layers: Dict[str, np.ndarray],
    signs: Dict[str, np.ndarray],
) -> Dict[str, float]:
    err = phi - z_gt
    out: Dict[str, float] = {}
    for sign_name, sign_mask in signs.items():
        for layer_name, layer_mask in layers.items():
            st = mask_stats(err, sign_mask & layer_mask)
            prefix = f"{sign_name}__{layer_name}"
            out[f"{prefix}__n"] = st["n"]
            out[f"{prefix}__mae"] = st["mae"]
            out[f"{prefix}__bias"] = st["bias_mean"]
            out[f"{prefix}__abs_bias"] = st["abs_bias"]
    return out


def solve_method(
    family: str,
    obs: Dict[str, np.ndarray],
    z_init: np.ndarray,
    dx: float,
    lam_g: float,
    alpha0: float,
) -> Tuple[np.ndarray, Dict, float]:
    cfg = SolverConfig(
        dx=dx,
        lam_g=lam_g,
        alpha1=ALPHA1,
        alpha0=alpha0,
        irls_rounds=IRLS_ROUNDS,
        admm_iters=BUDGET,
        huber_d0=HUBER_D0,
        use_huber=False,
        use_huber_val=True,
        use_huber_grad=False,
    )
    t0 = time.perf_counter()
    if family == "tv1":
        solver_out = solve_hermite_tv1_2d(
            obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"], cfg, init_phi=z_init
        )
    elif family == "tgv2":
        solver_out = solve_hermite_tgv2_2d(
            obs["z_obs"], obs["m0"], obs["gx_obs"], obs["gy_obs"], obs["mg"], cfg, init_phi=z_init
        )
    else:
        raise ValueError(f"Unknown family: {family}")
    runtime = time.perf_counter() - t0
    return np.asarray(solver_out["phi"], dtype=np.float64), solver_out, runtime


def paired_values(
    rows: List[Dict],
    tv_rows: List[Dict],
    field: str,
    higher_better: bool = False,
) -> Dict[str, float]:
    tv_map = {(r["tile"], int(r["seed"])): r for r in tv_rows}
    keys = sorted((r["tile"], int(r["seed"])) for r in rows)
    a_vals: List[float] = []
    b_vals: List[float] = []
    for key in keys:
        if key not in tv_map:
            raise KeyError(f"Missing matched TV baseline for {key}")
        a_vals.append(float(next(r for r in rows if (r["tile"], int(r["seed"])) == key)[field]))
        b_vals.append(float(tv_map[key][field]))
    deltas = [a - b for a, b in zip(a_vals, b_vals)]
    if higher_better:
        wins = sum(d > 1e-12 for d in deltas)
    else:
        wins = sum(d < -1e-12 for d in deltas)
    return {
        "tgv_mean": finite_mean(a_vals),
        "tv_mean": finite_mean(b_vals),
        "delta_mean": finite_mean(deltas),
        "delta_median": float(np.median(deltas)) if deltas else float("nan"),
        "wins": int(wins),
        "n": len(deltas),
        "all_win": bool(wins == len(deltas)),
    }


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(x: float, nd: int = 4) -> str:
    if x is None or not np.isfinite(float(x)):
        return "NA"
    return f"{float(x):.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper A v1.4 dev-only alpha0/lam_g sweep")
    ap.add_argument("--data-dir", type=Path, default=TIF_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tiles", type=str, default=",".join(DEFAULT_TILES))
    ap.add_argument("--blind-tiles", type=str, default="")
    ap.add_argument("--blind-tiles-file", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--alphas", type=str, default=",".join(map(str, DEFAULT_ALPHAS)))
    ap.add_argument("--lams", type=str, default=",".join(map(str, DEFAULT_LAMS)))
    ap.add_argument("--guard-self-test", action="store_true")
    args = ap.parse_args()

    if args.guard_self_test:
        guard_self_test()
        return

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    guard_warnings: List[Dict] = []
    dev_whitelist = parse_stem_list(args.tiles, None, "dev_tiles", guard_warnings)
    blind_set = parse_stem_list(args.blind_tiles, args.blind_tiles_file, "blind_tiles", guard_warnings)
    overlap = sorted(set(dev_whitelist) & set(blind_set))
    if overlap:
        raise ValueError(f"Dev/Blind guard overlap after strict stem normalization: {overlap}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    alphas = [float(s.strip()) for s in args.alphas.split(",") if s.strip()]
    lams = [float(s.strip()) for s in args.lams.split(",") if s.strip()]

    available_files = sorted(
        p for p in args.data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".npy")
    )
    loaded: List[Tuple[str, np.ndarray, np.ndarray, float, Dict]] = []
    loaded_files: List[Dict] = []
    for path in available_files:
        stem = path.stem
        if stem in blind_set:
            raise ValueError(f"Strict blind guard violation: {stem} ({path})")
        if stem not in dev_whitelist:
            continue
        z_gt, valid_mask, dx, meta = load_geotiff_or_npy_tile(path, max_size=256, npy_dx=2.0)
        loaded.append((stem, z_gt, valid_mask, dx, meta))
        loaded_files.append({"stem": stem, "path": str(path), **meta})

    missing = sorted(set(dev_whitelist) - {x[0] for x in loaded})
    if missing:
        raise FileNotFoundError(f"Dev whitelist tiles not found: {missing}")
    if len(loaded) != len(dev_whitelist):
        raise RuntimeError(f"Expected {len(dev_whitelist)} tiles, loaded {len(loaded)}")

    guard_audit = {
        "guard": "strict_exact_stem_v1_4",
        "sealed_v1_2_directory_modified": False,
        "data_dir": str(args.data_dir),
        "dev_whitelist": dev_whitelist,
        "blind_tiles_normalized": blind_set,
        "blind_tiles_file": str(args.blind_tiles_file) if args.blind_tiles_file else None,
        "normalization_warnings": guard_warnings,
        "dev_blind_overlap": overlap,
        "loaded_files": loaded_files,
        "note": "No blind tile was opened. Empty blind roster means this run cannot certify unseen-tile isolation; it only loads the explicit dev whitelist.",
    }
    (out_dir / "blind_guard_audit.json").write_text(
        json.dumps(guard_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    (out_dir / "source_hashes.json").write_text(
        json.dumps(
            {
                str(SEALED_SRC / "run_natural_dem_gonogo.py"): sha256_file(SEALED_SRC / "run_natural_dem_gonogo.py"),
                str(SEALED_SRC / "natural_terrain_bench.py"): sha256_file(SEALED_SRC / "natural_terrain_bench.py"),
                str(SEALED_SRC / "hermite_tgv2_2d.py"): sha256_file(SEALED_SRC / "hermite_tgv2_2d.py"),
                str(Path(__file__)): sha256_file(Path(__file__)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows: List[Dict] = []
    init_rows: List[Dict] = []
    tv_by_lam: Dict[float, List[Dict]] = {lam: [] for lam in lams}
    tgv_by_config: Dict[Tuple[float, float], List[Dict]] = {
        (lam, alpha): [] for lam in lams for alpha in alphas
    }

    for tile, z_gt, valid_mask, dx, _ in loaded:
        for seed in seeds:
            obs = sample_natural_dem_observations(
                z_gt,
                valid_mask,
                dx=dx,
                seed=seed,
                obs_frac=OBS_FRAC,
                grad_frac=GRAD_FRAC,
                outlier_frac=OUTLIER_FRAC,
                noise_sigma=NOISE_SIGMA,
                stress=STRESS,
            )
            z_init = build_robust_init(obs["z_obs"], obs["m0"])
            layers, signs = build_hc_masks(
                z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"]
            )

            init_metrics = evaluate_natural_dem_metrics(
                z_init, z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], obs["dist_to_obs_m"]
            )
            init_strata = compute_strata(z_init, z_gt, layers, signs)
            init_row = {
                "tile": tile,
                "seed": seed,
                "budget": BUDGET,
                "family": "init",
                "method": "Robust_Init",
                "lam_g": "",
                "alpha0": "",
                "runtime_s": 0.0,
                "norm_primal": 0.0,
                "norm_aux": 0.0,
                "converged": True,
                **init_metrics,
                **init_strata,
            }
            rows.append(init_row)
            init_rows.append(init_row)

            for lam in lams:
                print(f"[RUN] {tile} s={seed} TV1 lam={lam}", flush=True)
                phi_tv, out_tv, dt_tv = solve_method("tv1", obs, z_init, dx, lam, ALPHA1)
                metrics_tv = evaluate_natural_dem_metrics(
                    phi_tv, z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], obs["dist_to_obs_m"]
                )
                strata_tv = compute_strata(phi_tv, z_gt, layers, signs)
                tv_row = {
                    "tile": tile,
                    "seed": seed,
                    "budget": BUDGET,
                    "family": "tv1",
                    "method": "TV1_ValHuber",
                    "lam_g": lam,
                    "alpha0": "",
                    "runtime_s": dt_tv,
                    "norm_primal": float(out_tv.get("final_norm_primal_max", np.nan)),
                    "norm_aux": float(out_tv.get("final_norm_aux_proxy", np.nan)),
                    "converged": bool(
                        out_tv.get("final_norm_primal_max", np.inf) <= CONV_TOL
                        and out_tv.get("final_norm_aux_proxy", np.inf) <= CONV_TOL
                    ),
                    **metrics_tv,
                    **strata_tv,
                }
                rows.append(tv_row)
                tv_by_lam[lam].append(tv_row)

                for alpha in alphas:
                    print(f"[RUN] {tile} s={seed} TGV2 lam={lam} alpha0={alpha}", flush=True)
                    phi, solver_out, dt = solve_method("tgv2", obs, z_init, dx, lam, alpha)
                    metrics = evaluate_natural_dem_metrics(
                        phi, z_gt, valid_mask, dx, obs["m0"], obs["gap_mask"], obs["dist_to_obs_m"]
                    )
                    strata = compute_strata(phi, z_gt, layers, signs)
                    row = {
                        "tile": tile,
                        "seed": seed,
                        "budget": BUDGET,
                        "family": "tgv2",
                        "method": "TGV2_ValHuber",
                        "lam_g": lam,
                        "alpha0": alpha,
                        "runtime_s": dt,
                        "norm_primal": float(solver_out.get("final_norm_primal_max", np.nan)),
                        "norm_aux": float(solver_out.get("final_norm_aux_proxy", np.nan)),
                        "converged": bool(
                            solver_out.get("final_norm_primal_max", np.inf) <= CONV_TOL
                            and solver_out.get("final_norm_aux_proxy", np.inf) <= CONV_TOL
                        ),
                        **metrics,
                        **strata,
                    }
                    rows.append(row)
                    tgv_by_config[(lam, alpha)].append(row)

    write_csv(out_dir / "v14_cell_metrics.csv", rows)

    summary_rows: List[Dict] = []
    gate_results: Dict[str, Dict] = {}

    for lam in lams:
        tv_rows = tv_by_lam[lam]
        for alpha in alphas:
            tgv_rows = tgv_by_config[(lam, alpha)]
            summary: Dict[str, object] = {
                "lam_g": lam,
                "alpha0": alpha,
                "alpha0_over_alpha1_m": alpha / ALPHA1,
                "n": len(tgv_rows),
                "conv_n": int(sum(bool(r["converged"]) for r in tgv_rows)),
                "tv_conv_n": int(sum(bool(r["converged"]) for r in tv_rows)),
                "runtime_mean_s": finite_mean([r["runtime_s"] for r in tgv_rows]),
                "tv_runtime_mean_s": finite_mean([r["runtime_s"] for r in tv_rows]),
            }

            for metric in METRICS:
                cmp = paired_values(tgv_rows, tv_rows, metric, higher_better=(metric == "d8_local_flow_match"))
                summary[f"{metric}_tgv_mean"] = cmp["tgv_mean"]
                summary[f"{metric}_tv_mean"] = cmp["tv_mean"]
                summary[f"{metric}_delta"] = cmp["delta_mean"]
                summary[f"{metric}_delta_median"] = cmp["delta_median"]
                summary[f"{metric}_wins"] = cmp["wins"]
                summary[f"{metric}_all_win"] = cmp["all_win"]

            strata_fields = [
                "all_signs__other_unobserved__mae",
                "all_signs__gap_unobserved__mae",
                "all_signs__obs_clean__mae",
                "all_signs__obs_outlier__mae",
                "curv_negative__other_unobserved__abs_bias",
                "curv_positive__other_unobserved__abs_bias",
                "curv_negative__all_high_curv__bias",
                "curv_positive__all_high_curv__bias",
            ]
            for field in strata_fields:
                cmp = paired_values(tgv_rows, tv_rows, field, higher_better=False)
                short = field.replace("all_signs__", "").replace("curv_negative__", "neg_").replace("curv_positive__", "pos_")
                summary[f"{short}_tgv"] = cmp["tgv_mean"]
                summary[f"{short}_tv"] = cmp["tv_mean"]
                summary[f"{short}_delta"] = cmp["delta_mean"]
                summary[f"{short}_wins_abs_or_mae"] = cmp["wins"]

            # Invoke the sealed gate unchanged using arm names it recognizes.
            gate_rows: List[Dict] = []
            for init_r, tv_r, tgv_r in zip(init_rows, tv_rows, tgv_rows):
                for source, arm in [
                    (init_r, "Robust_Init"),
                    (tv_r, "TV1_ValHuber"),
                    (tgv_r, "TGV2_ValHuber"),
                ]:
                    gate_rows.append({
                        "tile": source["tile"],
                        "seed": source["seed"],
                        "budget": BUDGET,
                        "arm": arm,
                        "norm_primal": source["norm_primal"],
                        "norm_aux": source["norm_aux"],
                        "time_s": source["runtime_s"],
                        **{k: source[k] for k in METRICS if k in source},
                    })
            gate = evaluate_natural_gonogo_gate(
                gate_rows, [BUDGET], n_expected_pairs=len(loaded) * len(seeds), mode="geotiff"
            )
            key = f"lam{lam:g}__alpha0_{alpha:g}"
            gate_results[key] = gate
            summary["sealed_gate_verdict"] = gate["verdict"]
            summary["sealed_full_gate_pass"] = gate["verdict"] == "GO_NATURAL_DEM_DEV_FULL"
            summary["sealed_conv_pass"] = gate.get("conv_pass", False)

            requested_metrics = ["elev_p95", "gap_p95", "slope_mae", "curv_mae", "d8_local_flow_match"]
            requested_allwin = all(bool(summary[f"{m}_all_win"]) for m in requested_metrics)
            hc_mean_recovered = float(summary["ridge_valley_mae_delta"]) < 0.0
            hc_strict_10_10 = int(summary["ridge_valley_mae_wins"]) == len(tgv_rows)
            conv_pass = int(summary["conv_n"]) == len(tgv_rows) and int(summary["tv_conv_n"]) == len(tv_rows)
            summary["hc_mean_recovered"] = hc_mean_recovered
            summary["hc_strict_10_10"] = hc_strict_10_10
            summary["requested_primary_allwin"] = requested_allwin
            summary["requested_strict_dev_screen_pass"] = bool(
                conv_pass and hc_mean_recovered and hc_strict_10_10 and requested_allwin
            )
            summary_rows.append(summary)

    write_csv(out_dir / "v14_paired_summary.csv", summary_rows)
    (out_dir / "v14_gate_results.json").write_text(
        json.dumps(gate_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Deterministic replay sanity for the original lam=.35 alpha=.16 point.
    sanity: Dict[str, Dict] = {}
    replay = next((r for r in summary_rows if r["lam_g"] == 0.35 and r["alpha0"] == 0.16), None)
    if replay is not None:
        for family, expected in EXPECTED_V13.items():
            sanity[family] = {}
            prefix = "tgv" if family == "TGV2" else "tv"
            for metric, exp_val in expected.items():
                got = float(replay[f"{metric}_{prefix}_mean"])
                sanity[family][metric] = {
                    "expected": exp_val,
                    "replayed": got,
                    "abs_error": abs(got - exp_val),
                    "match_0p002": abs(got - exp_val) <= 0.002,
                }
    (out_dir / "v14_replay_sanity.json").write_text(
        json.dumps(sanity, indent=2), encoding="utf-8"
    )

    report = build_report(summary_rows, guard_audit, sanity)
    (out_dir / "V1_4_ALPHA_LAM_SWEEP_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V1_4_ALPHA_LAM_SWEEP_REPORT.md'}", flush=True)


def build_report(summary_rows: List[Dict], guard: Dict, sanity: Dict) -> str:
    lines = [
        "# Paper A v1.4 Dev-only `alpha0 × lam_g` matched-TV sweep",
        "",
        "## 0. Scope",
        "",
        "- 5 块显式 dev whitelist × seeds 42/43 × W180；未打开 blind tiles。",
        f"- `alpha1={ALPHA1}`，`huber_d0={HUBER_D0}`，`irls_rounds={IRLS_ROUNDS}`；每个 TGV2 配置均与同 `lam_g` 的 `TV1_ValHuber` 配对。",
        "- 本结果是 dev 机制筛查与参数选择，不构成盲测或跨区域结论。",
        f"- Strict stem guard：`{guard['guard']}`；blind roster 为空：`{len(guard['blind_tiles_normalized']) == 0}`。空 roster 不代表已完成盲测隔离审计，只表示本轮没有传入/打开 blind tile。",
        "",
        "## 1. 主网格",
        "",
        "Δ 均为 TGV2−matched TV1；误差指标负值更好，D8 正值更好。胜场为 10 个配对 cell 中 TGV2 更优数量。",
        "",
        "| lam_g | alpha0 | alpha0/alpha1 | HC MAE Δ | HC wins | other-unobs Δ | gap p95 Δ | Elev p95 Δ | Slope Δ | Curv Δ | D8 Δ | conv | sealed gate | strict screen |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in summary_rows:
        lines.append(
            "| {lam} | {a} | {ratio:.2f} | {hc} | {hcw}/10 | {other} | {gap} | {p95} | {slope} | {curv} | {d8} | {conv}/10 | {gate} | {screen} |".format(
                lam=fmt(float(r["lam_g"]), 2),
                a=fmt(float(r["alpha0"]), 2),
                ratio=float(r["alpha0_over_alpha1_m"]),
                hc=fmt(float(r["ridge_valley_mae_delta"])),
                hcw=int(r["ridge_valley_mae_wins"]),
                other=fmt(float(r["other_unobserved__mae_delta"])),
                gap=fmt(float(r["gap_p95_delta"])),
                p95=fmt(float(r["elev_p95_delta"])),
                slope=fmt(float(r["slope_mae_delta"])),
                curv=fmt(float(r["curv_mae_delta"])),
                d8=fmt(float(r["d8_local_flow_match_delta"]), 2),
                conv=int(r["conv_n"]),
                gate="PASS" if r["sealed_full_gate_pass"] else str(r["sealed_gate_verdict"]),
                screen="PASS" if r["requested_strict_dev_screen_pass"] else "NO",
            )
        )

    lines += [
        "",
        "## 2. 高曲率幅度压缩诊断字段",
        "",
        "| lam_g | alpha0 | neg-HC bias TGV/TV | pos-HC bias TGV/TV | other\\|bias\\| Δ neg/pos | clean MAE Δ | outlier MAE Δ |",
        "|---:|---:|---|---|---:|---:|---:|",
    ]
    for r in summary_rows:
        neg_bias = f"{fmt(float(r['neg_all_high_curv__bias_tgv']))} / {fmt(float(r['neg_all_high_curv__bias_tv']))}"
        pos_bias = f"{fmt(float(r['pos_all_high_curv__bias_tgv']))} / {fmt(float(r['pos_all_high_curv__bias_tv']))}"
        lines.append(
            f"| {fmt(float(r['lam_g']),2)} | {fmt(float(r['alpha0']),2)} | {neg_bias} | {pos_bias} | "
            f"{fmt(float(r['neg_other_unobserved__abs_bias_delta']))} / "
            f"{fmt(float(r['pos_other_unobserved__abs_bias_delta']))} | "
            f"{fmt(float(r['obs_clean__mae_delta']))} | "
            f"{fmt(float(r['obs_outlier__mae_delta']))} |"
        )

    passing = [r for r in summary_rows if r["requested_strict_dev_screen_pass"]]
    sealed_pass = [r for r in summary_rows if r["sealed_full_gate_pass"]]
    hc_recovered = [r for r in summary_rows if r["hc_mean_recovered"]]
    lines += [
        "",
        "## 3. 筛查判定",
        "",
        f"- HC 平均误差翻正（Δ<0）的配置数：**{len(hc_recovered)}/{len(summary_rows)}**。",
        f"- 满足本轮严格 screen（HC 均值改善、HC 10/10、指定核心指标全部 10/10、W180 全收敛）的配置数：**{len(passing)}**。",
        f"- 触发未修改 sealed v1.2 full gate `GO_NATURAL_DEM_DEV_FULL` 的配置数：**{len(sealed_pass)}**。",
        "",
    ]
    if passing:
        lines.append("严格 screen 通过配置：")
        for r in passing:
            lines.append(
                f"- `lam_g={r['lam_g']}, alpha0={r['alpha0']}`: HC Δ={fmt(float(r['ridge_valley_mae_delta']))}, "
                f"wins={int(r['ridge_valley_mae_wins'])}/10, sealed gate={r['sealed_gate_verdict']}。"
            )
    else:
        lines.append("没有配置同时满足所有严格条件；不应宣称 dev full GO。请查看 `v14_paired_summary.csv` 中的帕累托边界。")

    ok = all(
        v["match_0p002"]
        for family in sanity.values()
        for v in family.values()
    ) if sanity else False
    lines += [
        "",
        "## 4. 封板点回放",
        "",
        f"原始 `lam_g=0.35, alpha0=0.16` 对 v1.3 锚点：**{'PASS' if ok else 'CHECK'}**（容差 0.002）。",
        "",
        "## 5. 审计产物",
        "",
        "- `v14_cell_metrics.csv`：每个 tile/seed/method 的标准指标、分层误差、bias、残差和耗时。",
        "- `v14_paired_summary.csv`：每个参数组的 macro、配对差、胜场、gate 判定。",
        "- `v14_gate_results.json`：直接调用 sealed v1.2 gate 的完整返回。",
        "- `blind_guard_audit.json`：dev whitelist、blind 规范化和粘贴污染处理记录。",
        "- `source_hashes.json`：sealed solver/bench/runner 与本脚本哈希。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
