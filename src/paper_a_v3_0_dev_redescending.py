#!/usr/bin/env python3
"""Paper A v3.0-dev: pre-registered robust observation-assimilation diagnostic.

DEV ONLY.  This script never opens v2.2 blind tiles or v2.3 USGS tiles and never
writes to sealed v1.2/v2.0/v2.1/v2.2/v2.3 directories.  It reuses the frozen
sampling, MAD filter, metrics, density map, FFT/TGV ADMM kernel and classic
baseline implementations; only IRLS observation weights and an explicitly
diagnostic oracle mask are varied.

Locked matrix:
  Frozen_Huber_L2g
  MAD_Prefilter_TGV
  Z_Tukey_L2g
  Z_Huber_GradHuber
  Joint_Tukey
  Joint_Cauchy
  OracleMask_Diagnostic
  TPS_RobustMAD_k32 / OK_RobustMAD_k24 reference rows
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
DATA_DIR = Path(r"C:\Users\le966\Desktop\work\1225")
DEFAULT_OUT_DIR = PROJECT_DIR / "paper_a_v3_0_dev_redescending"
V21_CELL_CSV = PROJECT_DIR / "paper_a_fairness_ablation_v2_1" / "v21_cell_metrics.csv"

sys.path.insert(0, str(SEALED_SRC))
sys.path.insert(0, str(PROJECT_DIR))

from natural_terrain_bench import build_robust_init, load_geotiff_or_npy_tile  # noqa: E402
from paper_a_alpha_lam_sweep_v1_4 import (  # noqa: E402
    METRICS,
    build_hc_masks,
    paired_values,
)
import paper_a_classic_baselines_v2_0 as v20  # noqa: E402
import paper_a_fairness_ablation_v2_1 as v21  # noqa: E402
from paper_a_local_density_v1_6 import CONFIGS as DENSITY_CONFIGS, make_density_alpha_map  # noqa: E402
import hermite_tgv2_dist_adaptive_v1_5 as hmod  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen protocol constants (not tuned in this script)
# ---------------------------------------------------------------------------
TILES = list(v20.DEFAULT_TILES)
SEEDS = list(v20.SEEDS)
CONDITIONS = [
    {"id": "corrupt_outlier10", "outlier_frac": 0.10},
    {"id": "clean_outlier00", "outlier_frac": 0.00},
]

FROZEN_METHOD = "Frozen_Huber_L2g"
MAD_TGV_METHOD = "MAD_Prefilter_TGV"
ORACLE_METHOD = "OracleMask_Diagnostic"
CANDIDATE_METHODS = [
    MAD_TGV_METHOD,
    "Z_Tukey_L2g",
    "Z_Huber_GradHuber",
    "Joint_Tukey",
    "Joint_Cauchy",
]
TGV_METHOD_ORDER = [
    FROZEN_METHOD,
    MAD_TGV_METHOD,
    "Z_Tukey_L2g",
    "Z_Huber_GradHuber",
    "Joint_Tukey",
    "Joint_Cauchy",
    ORACLE_METHOD,
]
METHOD_ORDER = TGV_METHOD_ORDER + ["TPS_RobustMAD_k32", "OK_RobustMAD_k24"]

# User-locked robust-scale / efficiency constants.
Z_SCALE_FLOOR_M = 0.12
G_SCALE_FLOOR = 0.05  # dimensionless dz/dx
TUKEY_C = 4.685
HUBER_C = 1.345
CAUCHY_C = 2.385
FROZEN_HUBER_D0 = v21.HUBER_D0  # 0.25 m, exact v2.1 first-round/frozen threshold

LOW_WEIGHT_PRIMARY = 0.10
LOW_WEIGHT_SECONDARY = 0.50

# Pre-registered non-inferiority margins.  These are gate tolerances, not model
# hyperparameters; they were fixed before inspecting v3.0-dev outputs.
MARGINS = {
    "elev_p95_m": 0.020,
    "slope_mae_deg": 0.100,
    "d8_pp": 0.500,
    "gap_p95_m": 0.050,
    "ridge_valley_mae_m": 0.020,
    "staircase": 1e-4,
    "runtime_ratio": 1.25,
    "runtime_abs_s": 1.0,
    "hc_clean_low_weight_frac_max": 0.050,
    "hc_clean_low_weight_increase_pp": 0.020,
}
MIN_CELL_DIRECTION_WINS = 8
MIN_TILE_DIRECTION_WINS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = {}
            for k in keys:
                v = row.get(k, "")
                if isinstance(v, (np.floating, float)):
                    v = float(v)
                    if not np.isfinite(v):
                        v = ""
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, np.bool_):
                    v = bool(v)
                out[k] = v
            w.writerow(out)


def finite_mean(xs) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def robust_mad_scale(residual: np.ndarray, floor: float) -> float:
    r = np.asarray(residual, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float(floor)
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    return float(max(1.4826 * mad, floor))


def _irls_weights(
    residual: np.ndarray,
    base_mask: np.ndarray,
    kind: str,
    scale_floor: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return IRLS weights and locked scale constants.

    kind: l2 | huber_frozen | huber_scaled | tukey | cauchy
    """
    base = (base_mask > 0.5).astype(np.float64)
    r = np.abs(np.asarray(residual, dtype=np.float64))
    finite = np.isfinite(r)
    r = np.where(finite, r, 1e12)
    scale = robust_mad_scale(r[base > 0.5], scale_floor)

    if kind == "l2":
        w = base.copy()
        threshold = float("inf")
        c_mult = 0.0
    elif kind == "huber_frozen":
        threshold = FROZEN_HUBER_D0
        w = base * threshold / np.maximum(threshold, r)
        c_mult = 0.0
    elif kind == "huber_scaled":
        c_mult = HUBER_C
        threshold = HUBER_C * scale
        w = base * threshold / np.maximum(threshold, r)
    elif kind == "tukey":
        c_mult = TUKEY_C
        threshold = TUKEY_C * scale
        u = np.clip(r / max(threshold, 1e-12), 0.0, 1.0)
        w = base * (1.0 - u * u) ** 2
        w = np.where(r <= threshold, w, 0.0)
    elif kind == "cauchy":
        c_mult = CAUCHY_C
        threshold = CAUCHY_C * scale
        w = base / (1.0 + (r / max(threshold, 1e-12)) ** 2)
    else:
        raise ValueError(f"Unknown robust weight kind: {kind}")

    w = np.where(finite, w, 0.0)
    info = {
        "scale": float(scale),
        "threshold": float(threshold),
        "constant": float(c_mult),
        "zero_frac_on_mask": float(np.mean(w[base > 0.5] <= 1e-12)) if np.any(base > 0.5) else 0.0,
    }
    return w.astype(np.float64), info


def _channel_policy(method: str, round_no: int) -> Tuple[str, str]:
    """Return (z_kind, gradient_kind) for a 1-based IRLS round.

    Round 1 is always the convex warm start: fixed-threshold Huber on values
    and L2 gradient coupling.  Rounds 2-3 switch only for the requested arm.
    """
    if method in {FROZEN_METHOD, MAD_TGV_METHOD, ORACLE_METHOD}:
        return "huber_frozen", "l2"

    if round_no == 1:
        return "huber_frozen", "l2"

    if method == "Z_Tukey_L2g":
        return "tukey", "l2"
    if method == "Z_Huber_GradHuber":
        return "huber_frozen", "huber_scaled"
    if method == "Joint_Tukey":
        return "tukey", "tukey"
    if method == "Joint_Cauchy":
        return "cauchy", "cauchy"
    raise ValueError(f"Unknown v3.0 method: {method}")


def solve_custom_tgv2(
    obs: Dict[str, np.ndarray],
    z_init: np.ndarray,
    dx: float,
    alpha_map: np.ndarray,
    method: str,
    lam_g: float,
    alpha1: float,
    alpha_max: float,
    irls_rounds: int,
    admm_iters: int,
):
    """TGV2 ADMM loop copied from the frozen v1.5 spectral implementation.

    The Fourier 3x3 inverse, primal/dual updates and rho constants are unchanged.
    Only the outer IRLS weight recomputation is generalized.
    """
    t0 = time.perf_counter()
    cfg = hmod.SolverConfig(
        dx=dx,
        lam_g=lam_g,
        alpha1=alpha1,
        alpha0=alpha_max,
        irls_rounds=irls_rounds,
        admm_iters=admm_iters,
        huber_d0=FROZEN_HUBER_D0,
        use_huber=False,
        use_huber_val=True,
        use_huber_grad=False,
    )
    _, iter_plan = hmod._validate_and_split_budget(cfg.admm_iters, cfg.irls_rounds, True)

    y_obs = obs["z_obs"]
    m0 = obs["m0"]
    gx_obs = obs["gx_obs"]
    gy_obs = obs["gy_obs"]
    mg = obs["mg"]

    H0, W0 = y_obs.shape
    pad = int(cfg.pad)
    sl = (slice(pad, pad + H0), slice(pad, pad + W0))
    z_shift, y_p, m0_p, gx_p, gy_p, mg_p = hmod._pad_inputs(
        y_obs, m0, gx_obs, gy_obs, mg, pad
    )
    H, W = y_p.shape
    A_inv, _, _, dx_c, dy_c = hmod._precompute_3x3_spectral_inv(H, W, cfg)

    alpha_inner = np.asarray(alpha_map, dtype=np.float64)
    if alpha_inner.shape != (H0, W0):
        raise ValueError("alpha_map shape mismatch")
    alpha0_weight_p = np.pad(alpha_inner, pad, mode="edge")

    phi = np.pad((z_init - z_shift).astype(np.float64), pad, mode="edge")
    vx = np.zeros((H, W), dtype=np.float64)
    vy = np.zeros((H, W), dtype=np.float64)

    u0 = phi.copy()
    ugx = vx.copy()
    ugy = vy.copy()
    px, py = hmod.grad_fwd(phi, cfg.dx)
    px -= vx
    py -= vy
    qxx, qyy, qxy = hmod.sym_grad_fwd(vx, vy, cfg.dx)

    du0 = np.zeros_like(phi)
    dugx = np.zeros_like(vx)
    dugy = np.zeros_like(vy)
    dpx = np.zeros_like(px)
    dpy = np.zeros_like(py)
    dqxx = np.zeros_like(qxx)
    dqyy = np.zeros_like(qyy)
    dqxy = np.zeros_like(qxy)

    tau_p = cfg.alpha1 / cfg.rho_1
    tau_q = alpha0_weight_p / cfg.rho_0
    diag: List[Dict[str, float]] = []
    scale_history: List[Dict[str, float]] = []
    total_executed = 0

    def recompute_weights(round_no: int, phi_cur: np.ndarray, vx_cur: np.ndarray, vy_cur: np.ndarray):
        z_kind, g_kind = _channel_policy(method, round_no)
        rz = np.abs(phi_cur - y_p)
        rg = np.hypot(vx_cur - gx_p, vy_cur - gy_p)
        w_z, z_info = _irls_weights(rz, m0_p, z_kind, Z_SCALE_FLOOR_M)
        w_g, g_info = _irls_weights(rg, mg_p, g_kind, G_SCALE_FLOOR)
        info = {
            "round": int(round_no),
            "z_kind": z_kind,
            "g_kind": g_kind,
            **{f"z_{k}": v for k, v in z_info.items()},
            **{f"g_{k}": v for k, v in g_info.items()},
        }
        return w_z, w_g, info

    w0, wg, init_scale = recompute_weights(1, phi, vx, vy)
    scale_history.append(init_scale)

    for r, n_it in enumerate(iter_plan):
        denom0 = w0 + cfg.rho_d
        denom_g = cfg.lam_g * wg + cfg.rho_g
        wy0 = w0 * y_p
        wgx = cfg.lam_g * wg * gx_p
        wgy = cfg.lam_g * wg * gy_p

        for it_local in range(1, n_it + 1):
            u0_prev, ugx_prev, ugy_prev = u0.copy(), ugx.copy(), ugy.copy()
            px_prev, py_prev = px.copy(), py.copy()
            qxx_prev, qyy_prev, qxy_prev = qxx.copy(), qyy.copy(), qxy.copy()

            u0 = (wy0 + cfg.rho_d * (phi + du0)) / denom0
            ugx = (wgx + cfg.rho_g * (vx + dugx)) / denom_g
            ugy = (wgy + cfg.rho_g * (vy + dugy)) / denom_g

            gphi_x, gphi_y = hmod.grad_fwd(phi, cfg.dx)
            tx = gphi_x - vx + dpx
            ty = gphi_y - vy + dpy
            tn = np.hypot(tx, ty)
            sc_p = np.maximum(0.0, 1.0 - tau_p / np.maximum(tn, 1e-12))
            px, py = tx * sc_p, ty * sc_p

            exx, eyy, exy = hmod.sym_grad_fwd(vx, vy, cfg.dx)
            sxx, syy, sxy = exx + dqxx, eyy + dqyy, exy + dqxy
            sn = np.sqrt(sxx * sxx + syy * syy + 2.0 * sxy * sxy)
            sc_q = np.maximum(0.0, 1.0 - tau_q / np.maximum(sn, 1e-12))
            qxx, qyy, qxy = sxx * sc_q, syy * sc_q, sxy * sc_q

            b0 = cfg.rho_d * np.fft.rfft2(u0 - du0) + cfg.rho_1 * (
                dx_c * np.fft.rfft2(px - dpx) + dy_c * np.fft.rfft2(py - dpy)
            )
            b1 = (
                cfg.rho_g * np.fft.rfft2(ugx - dugx)
                - cfg.rho_1 * np.fft.rfft2(px - dpx)
                + cfg.rho_0 * (dx_c * np.fft.rfft2(qxx - dqxx) + dy_c * np.fft.rfft2(qxy - dqxy))
            )
            b2 = (
                cfg.rho_g * np.fft.rfft2(ugy - dugy)
                - cfg.rho_1 * np.fft.rfft2(py - dpy)
                + cfg.rho_0 * (dy_c * np.fft.rfft2(qyy - dqyy) + dx_c * np.fft.rfft2(qxy - dqxy))
            )

            phi = np.fft.irfft2(
                A_inv[..., 0, 0] * b0 + A_inv[..., 0, 1] * b1 + A_inv[..., 0, 2] * b2,
                s=(H, W),
            )
            vx = np.fft.irfft2(
                A_inv[..., 1, 0] * b0 + A_inv[..., 1, 1] * b1 + A_inv[..., 1, 2] * b2,
                s=(H, W),
            )
            vy = np.fft.irfft2(
                A_inv[..., 2, 0] * b0 + A_inv[..., 2, 1] * b1 + A_inv[..., 2, 2] * b2,
                s=(H, W),
            )

            du0 += phi - u0
            dugx += vx - ugx
            dugy += vy - ugy
            gphi_x, gphi_y = hmod.grad_fwd(phi, cfg.dx)
            dpx += (gphi_x - vx) - px
            dpy += (gphi_y - vy) - py
            exx, eyy, exy = hmod.sym_grad_fwd(vx, vy, cfg.dx)
            dqxx += exx - qxx
            dqyy += eyy - qyy
            dqxy += exy - qxy

            total_executed += 1
            if it_local == n_it:
                last_d = hmod.compute_tgv2_diagnostics(
                    phi, vx, vy, u0, ugx, ugy, px, py, qxx, qyy, qxy,
                    u0_prev, ugx_prev, ugy_prev, px_prev, py_prev,
                    qxx_prev, qyy_prev, qxy_prev, sl, cfg,
                )
                diag.append({"round": r + 1, "cum_iters": total_executed, **last_d})

        next_round = min(r + 2, cfg.irls_rounds)
        w0, wg, scale_info = recompute_weights(next_round, phi, vx, vy)
        if r < cfg.irls_rounds - 1:
            scale_history.append(scale_info)
        else:
            scale_history.append(scale_info)

    last = diag[-1]
    return {
        "phi": (phi[sl] + z_shift).astype(np.float32),
        "vx": vx[sl].astype(np.float32),
        "vy": vy[sl].astype(np.float32),
        "w0": w0[sl].astype(np.float32),
        "wg": wg[sl].astype(np.float32),
        "diag": diag,
        "scale_history": scale_history,
        "runtime_s": float(time.perf_counter() - t0),
        "final_norm_primal_max": float(last["norm_primal_max"]),
        "final_norm_aux_proxy": float(last["norm_aux_proxy"]),
        "final_norm_res_u0": float(last["norm_res_u0"]),
        "final_norm_res_ug": float(last["norm_res_ug"]),
        "final_norm_res_p": float(last["norm_res_p"]),
        "final_norm_res_q": float(last["norm_res_q"]),
    }


def weight_stratum_stats(w: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    m = np.asarray(mask, dtype=bool)
    n = int(np.count_nonzero(m))
    if n == 0:
        return {
            "n": 0,
            "mean_weight": float("nan"),
            "zero_frac": float("nan"),
            "low01_frac": float("nan"),
            "low50_frac": float("nan"),
        }
    x = np.asarray(w, dtype=np.float64)[m]
    return {
        "n": n,
        "mean_weight": float(np.mean(x)),
        "zero_frac": float(np.mean(x <= 1e-12)),
        "low01_frac": float(np.mean(x < LOW_WEIGHT_PRIMARY)),
        "low50_frac": float(np.mean(x < LOW_WEIGHT_SECONDARY)),
    }


def make_weight_audit_row(
    *,
    condition: str,
    tile: str,
    seed: int,
    method: str,
    obs: Dict[str, np.ndarray],
    hc: np.ndarray,
    w0: Optional[np.ndarray],
    wg: Optional[np.ndarray],
    mad_stats: Optional[Dict] = None,
    mad_reject_grid: Optional[np.ndarray] = None,
) -> Dict:
    m0 = obs["m0"] > 0.5
    mg = obs["mg"] > 0.5
    out = obs["out_mask"] > 0.5
    hc = hc.astype(bool)

    row: Dict[str, object] = {
        "condition": condition,
        "tile": tile,
        "seed": seed,
        "method": method,
        "low_weight_threshold_01": LOW_WEIGHT_PRIMARY,
        "low_weight_threshold_50": LOW_WEIGHT_SECONDARY,
    }

    if w0 is not None:
        z_all_clean = weight_stratum_stats(w0, m0 & ~out)
        z_out = weight_stratum_stats(w0, m0 & out)
        z_hc_clean = weight_stratum_stats(w0, hc & m0 & ~out)
        row.update({f"z_clean_{k}": v for k, v in z_all_clean.items()})
        row.update({f"z_outlier_{k}": v for k, v in z_out.items()})
        row.update({f"hc_z_clean_{k}": v for k, v in z_hc_clean.items()})

    if wg is not None:
        g_all_clean = weight_stratum_stats(wg, mg & ~out)
        g_out = weight_stratum_stats(wg, mg & out)
        g_hc_clean = weight_stratum_stats(wg, hc & mg & ~out)
        row.update({f"g_clean_{k}": v for k, v in g_all_clean.items()})
        row.update({f"g_outlier_{k}": v for k, v in g_out.items()})
        row.update({f"hc_g_clean_{k}": v for k, v in g_hc_clean.items()})

    if mad_stats is not None:
        true_out_points = out[m0]
        reject = mad_reject_grid[m0] if mad_reject_grid is not None else np.zeros(np.count_nonzero(m0), bool)
        hc_obs = hc[m0]
        row.update({
            "mad_n": mad_stats.get("n"),
            "mad_n_rejected": mad_stats.get("n_rejected"),
            "mad_reject_frac": mad_stats.get("reject_frac"),
            "mad_sigma_median": mad_stats.get("robust_sigma_m"),
            "mad_threshold_median": mad_stats.get("threshold_m"),
            "mad_outlier_recall": float(np.sum(reject & true_out_points) / max(1, np.sum(true_out_points))),
            "mad_reject_precision": float(np.sum(reject & true_out_points) / max(1, np.sum(reject))),
            "mad_clean_false_reject_frac": float(
                np.sum(reject & ~true_out_points) / max(1, np.sum(~true_out_points))
            ),
            "mad_hc_clean_reject_frac": float(
                np.sum(reject & hc_obs & ~true_out_points)
                / max(1, np.sum(hc_obs & ~true_out_points))
            ),
        })
    return row


def load_tiles(data_dir: Path) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    loaded = []
    wanted = set(TILES)
    for path in sorted(data_dir.iterdir()):
        if not (path.is_file() and path.suffix.lower() in {".tif", ".tiff", ".npy"}):
            continue
        if path.stem not in wanted:
            continue
        z, vm, dx, _ = load_geotiff_or_npy_tile(path, max_size=256, npy_dx=2.0)
        loaded.append((path.stem, z, vm, dx))
    if len(loaded) != len(TILES):
        raise FileNotFoundError(f"Expected {len(TILES)} dev tiles, found {len(loaded)}")
    return loaded


def frozen_parity_self_test(loaded, dens_cfg) -> Dict:
    tile, z_gt, valid_mask, dx = loaded[0]
    obs = sample_obs(z_gt, valid_mask, dx, 42, 0.10)
    z_init = build_robust_init(obs["z_obs"], obs["m0"])
    alpha_map, _, _, _ = make_density_alpha_map(obs["m0"], valid_mask, dens_cfg)

    ref, dt_ref = v21.solve_density_tgv(
        obs, z_init, dx, alpha_map, dens_cfg["alpha_max"], v21.LAM_G
    )
    new = solve_custom_tgv2(
        obs, z_init, dx, alpha_map, FROZEN_METHOD,
        v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET,
    )
    diff = float(np.max(np.abs(np.asarray(ref["phi"], dtype=np.float64) - new["phi"])))
    result = {
        "tile": tile,
        "seed": 42,
        "condition": "corrupt_outlier10",
        "max_abs_phi_diff": diff,
        "reference_runtime_s": dt_ref,
        "custom_runtime_s": new["runtime_s"],
        "pass_exact_zero": diff == 0.0,
        "pass_tol_1e-12": diff <= 1e-12,
    }
    if not result["pass_tol_1e-12"]:
        raise RuntimeError(f"Frozen solver parity failed: {diff}")
    return result


def sample_obs(z_gt, valid_mask, dx, seed, outlier_frac):
    from natural_terrain_bench import sample_natural_dem_observations
    return sample_natural_dem_observations(
        z_gt, valid_mask, dx=dx, seed=seed,
        obs_frac=v21.OBS_FRAC, grad_frac=v21.GRAD_FRAC,
        outlier_frac=outlier_frac, noise_sigma=v21.NOISE_SIGMA, stress=v21.STRESS,
    )


def metric_cell_row(condition, tile, seed, method, runtime, converged, metrics, strata, extra=None):
    row = {
        "condition": condition,
        "tile": tile,
        "seed": int(seed),
        "method": method,
        "runtime_s": float(runtime),
        "converged": bool(converged),
        "norm_primal": (extra or {}).get("norm_primal", 0.0),
        "norm_aux": (extra or {}).get("norm_aux", 0.0),
    }
    for k in METRICS:
        row[k] = float(metrics[k])
    for k, v in strata.items():
        row[k] = float(v) if isinstance(v, (int, float, np.number)) else v
    if extra:
        for k, v in extra.items():
            if k not in {"norm_primal", "norm_aux"}:
                row[k] = v
    return row


def paired_contrast_rows(rows: List[Dict], contrasts: List[Tuple[str, str, str, str]]) -> List[Dict]:
    out = []
    for condition, cid, a, b in contrasts:
        a_rows = [r for r in rows if r["condition"] == condition and r["method"] == a]
        b_rows = [r for r in rows if r["condition"] == condition and r["method"] == b]
        for metric in METRICS:
            higher = metric == "d8_local_flow_match"
            cmp = paired_values(a_rows, b_rows, metric, higher_better=higher)
            out.append({
                "condition": condition,
                "contrast": cid,
                "method_a": a,
                "method_b": b,
                "metric": metric,
                "a_mean": cmp["tgv_mean"],
                "b_mean": cmp["tv_mean"],
                "delta_a_minus_b": cmp["delta_mean"],
                "delta_median": cmp["delta_median"],
                "wins_a": cmp["wins"],
                "n": cmp["n"],
            })
    return out


def build_method_summary(rows: List[Dict]) -> List[Dict]:
    summary = []
    for condition in sorted({r["condition"] for r in rows}):
        cond = [r for r in rows if r["condition"] == condition]
        frozen = [r for r in cond if r["method"] == FROZEN_METHOD]
        for method in METHOD_ORDER:
            mrows = [r for r in cond if r["method"] == method]
            if not mrows:
                continue
            item = {
                "condition": condition,
                "method": method,
                "n": len(mrows),
                "runtime_mean_s": finite_mean([r["runtime_s"] for r in mrows]),
                "converged_count": int(sum(bool(r["converged"]) for r in mrows)),
            }
            for metric in METRICS:
                item[f"{metric}_mean"] = finite_mean([r[metric] for r in mrows])
                cmp = paired_values(
                    mrows, frozen, metric,
                    higher_better=(metric == "d8_local_flow_match"),
                )
                item[f"{metric}_delta_vs_frozen"] = cmp["delta_mean"]
                item[f"{metric}_wins_vs_frozen"] = cmp["wins"]
            summary.append(item)
    return summary


def build_tile_summary(rows: List[Dict]) -> List[Dict]:
    out = []
    keys = sorted({(r["condition"], r["tile"], r["method"]) for r in rows})
    for condition, tile, method in keys:
        rs = [r for r in rows if r["condition"] == condition and r["tile"] == tile and r["method"] == method]
        item = {"condition": condition, "tile": tile, "method": method, "n_seeds": len(rs)}
        for metric in METRICS:
            item[f"{metric}_tile_mean"] = finite_mean([r[metric] for r in rs])
        out.append(item)
    return out


def build_rng_audit(loaded) -> List[Dict]:
    audit = []
    for tile, z_gt, vm, dx in loaded:
        for seed in SEEDS:
            a = sample_obs(z_gt, vm, dx, seed, 0.10)
            b = sample_obs(z_gt, vm, dx, seed, 0.00)
            clean = a["out_mask"] <= 0.5
            audit.append({
                "tile": tile,
                "seed": seed,
                "max_abs_m0_diff": float(np.max(np.abs(a["m0"] - b["m0"]))),
                "max_abs_mg_diff": float(np.max(np.abs(a["mg"] - b["mg"]))),
                "max_abs_gap_diff": float(np.max(np.abs(a["gap_mask"].astype(float) - b["gap_mask"].astype(float)))),
                "max_clean_z_diff_outside_outmask": float(np.max(np.abs(a["z_obs"][clean] - b["z_obs"][clean]))),
                "n_outliers_10pct": int(np.sum(a["out_mask"])),
                "n_outliers_00pct": 0,
            })
    return audit


def staircase_audit(rows: List[Dict]) -> List[Dict]:
    out = []
    for condition in [c["id"] for c in CONDITIONS]:
        frozen = {(r["tile"], int(r["seed"])): r for r in rows
                  if r["condition"] == condition and r["method"] == FROZEN_METHOD}
        for method in TGV_METHOD_ORDER:
            if method == FROZEN_METHOD:
                continue
            for r in [x for x in rows if x["condition"] == condition and x["method"] == method]:
                f = frozen[(r["tile"], int(r["seed"]))]
                delta = float(r["staircase_idx"] - f["staircase_idx"])
                out.append({
                    "condition": condition,
                    "tile": r["tile"],
                    "seed": r["seed"],
                    "method": method,
                    "frozen_staircase": float(f["staircase_idx"]),
                    "candidate_staircase": float(r["staircase_idx"]),
                    "delta_candidate_minus_frozen": delta,
                    "strict_nonworse": bool(delta <= 0.0),
                    "tol_1e4_nonworse": bool(delta <= MARGINS["staircase"]),
                })
    return out


def _direction(delta: float, higher_better: bool) -> bool:
    return delta > 0 if higher_better else delta < 0


def evaluate_gates(rows: List[Dict], weight_audit: List[Dict], stair: List[Dict]) -> Dict:
    gates: Dict[str, object] = {
        "reference": FROZEN_METHOD,
        "margins": MARGINS,
        "minimum_cell_wins": MIN_CELL_DIRECTION_WINS,
        "minimum_tile_wins": MIN_TILE_DIRECTION_WINS,
        "arms": {},
    }
    primary = [
        ("slope_mae", False, "slope_mae_deg"),
        ("d8_local_flow_match", True, "d8_pp"),
        ("elev_p95", False, "elev_p95_m"),
    ]
    protect = [
        ("elev_p95", False, "elev_p95_m"),
        ("slope_mae", False, "slope_mae_deg"),
        ("d8_local_flow_match", True, "d8_pp"),
        ("gap_p95", False, "gap_p95_m"),
        ("ridge_valley_mae", False, "ridge_valley_mae_m"),
    ]

    for method in CANDIDATE_METHODS + [ORACLE_METHOD]:
        arm: Dict[str, object] = {"diagnostic_only": method == ORACLE_METHOD}
        all_pass = True
        for condition in [c["id"] for c in CONDITIONS]:
            cand = [r for r in rows if r["condition"] == condition and r["method"] == method]
            ref = [r for r in rows if r["condition"] == condition and r["method"] == FROZEN_METHOD]
            keys = sorted({(r["tile"], int(r["seed"])) for r in cand})
            ref_map = {(r["tile"], int(r["seed"])): r for r in ref}
            cell_deltas: Dict[str, List[float]] = {}
            tile_deltas: Dict[str, List[float]] = {}
            for metric, _, _ in primary + protect:
                ds = []
                by_tile: Dict[str, List[float]] = {}
                for tile, seed in keys:
                    cr = next(r for r in cand if r["tile"] == tile and int(r["seed"]) == seed)
                    rr = ref_map[(tile, seed)]
                    d = float(cr[metric] - rr[metric])
                    ds.append(d)
                    by_tile.setdefault(tile, []).append(d)
                cell_deltas[metric] = ds
                tile_deltas[metric] = [float(np.mean(v)) for v in by_tile.values()]

            if condition == "corrupt_outlier10":
                metric_gates = {}
                eff_pass = True
                for metric, higher, _ in primary:
                    ds = cell_deltas[metric]
                    tds = tile_deltas[metric]
                    wins = sum(_direction(d, higher) for d in ds)
                    tile_wins = sum(_direction(d, higher) for d in tds)
                    mean_d = finite_mean(ds)
                    p = (
                        np.isfinite(mean_d)
                        and _direction(mean_d, higher)
                        and wins >= MIN_CELL_DIRECTION_WINS
                        and tile_wins >= MIN_TILE_DIRECTION_WINS
                    )
                    eff_pass &= p
                    metric_gates[metric] = {
                        "mean_delta": mean_d,
                        "cell_favorable": f"{wins}/{len(ds)}",
                        "tile_mean_favorable": f"{tile_wins}/{len(tds)}",
                        "pass": bool(p),
                    }
                arm["corrupt_efficacy"] = {"pass": bool(eff_pass), "metrics": metric_gates}
                all_pass &= eff_pass

            # Clean protection is the primary non-regression gate; also report corrupt.
            prot = {}
            prot_pass = True
            eval_condition = "clean_outlier00"
            if condition == eval_condition:
                for metric, higher, margin_key in protect:
                    ds = cell_deltas[metric]
                    margin = MARGINS[margin_key]
                    if higher:
                        cell_ok = [d >= -margin for d in ds]
                        mean_ok = finite_mean(ds) >= -margin
                    else:
                        cell_ok = [d <= margin for d in ds]
                        mean_ok = finite_mean(ds) <= margin
                    cell_pass_count = int(sum(cell_ok))
                    p = mean_ok and cell_pass_count >= MIN_CELL_DIRECTION_WINS
                    prot_pass &= p
                    prot[metric] = {
                        "mean_delta": finite_mean(ds),
                        "margin": margin,
                        "cells_within_margin": f"{cell_pass_count}/{len(ds)}",
                        "pass": bool(p),
                    }
                arm["clean_noninferiority"] = {"pass": bool(prot_pass), "metrics": prot}
                all_pass &= prot_pass

            # Convergence and runtime by condition.
            conv_c = sum(bool(r["converged"]) for r in cand)
            conv_r = sum(bool(r["converged"]) for r in ref)
            rt_c = finite_mean([r["runtime_s"] for r in cand])
            rt_r = finite_mean([r["runtime_s"] for r in ref])
            conv_pass = conv_c >= min(conv_r, 9) and conv_c >= conv_r
            runtime_pass = rt_c <= MARGINS["runtime_ratio"] * rt_r and rt_c <= rt_r + MARGINS["runtime_abs_s"]
            arm[f"{condition}_numerics_runtime"] = {
                "candidate_converged": f"{conv_c}/{len(cand)}",
                "frozen_converged": f"{conv_r}/{len(ref)}",
                "candidate_runtime_mean_s": rt_c,
                "frozen_runtime_mean_s": rt_r,
                "runtime_ratio": rt_c / max(rt_r, 1e-9),
                "convergence_pass": bool(conv_pass),
                "runtime_pass": bool(runtime_pass),
            }
            all_pass &= conv_pass and runtime_pass

        # Staircase all-cell tolerance in both conditions.
        srows = [s for s in stair if s["method"] == method]
        strict_n = sum(bool(s["strict_nonworse"]) for s in srows)
        tol_n = sum(bool(s["tol_1e4_nonworse"]) for s in srows)
        max_delta = max(float(s["delta_candidate_minus_frozen"]) for s in srows)
        stair_pass = tol_n == len(srows)
        arm["staircase"] = {
            "strict_nonworse_cells": f"{strict_n}/{len(srows)}",
            "tol_1e4_nonworse_cells": f"{tol_n}/{len(srows)}",
            "max_delta": max_delta,
            "pass": bool(stair_pass),
        }
        all_pass &= stair_pass

        # HC clean low-weight injury audit (clean condition).
        wa = [w for w in weight_audit if w["method"] == method and w["condition"] == "clean_outlier00"]
        wf = [w for w in weight_audit if w["method"] == FROZEN_METHOD and w["condition"] == "clean_outlier00"]
        if wa and any(w.get("hc_z_clean_n") for w in wa):
            hc_z_low = finite_mean([w.get("hc_z_clean_low01_frac") for w in wa])
            hc_z_low_f = finite_mean([w.get("hc_z_clean_low01_frac") for w in wf])
            hc_z_increase_pp = 100.0 * (hc_z_low - hc_z_low_f)
            hc_z_pass = (
                hc_z_low <= MARGINS["hc_clean_low_weight_frac_max"]
                and hc_z_increase_pp <= 100.0 * MARGINS["hc_clean_low_weight_increase_pp"]
            )

            hc_g_low = finite_mean([w.get("hc_g_clean_low01_frac") for w in wa])
            hc_g_low_f = finite_mean([w.get("hc_g_clean_low01_frac") for w in wf])
            hc_g_increase_pp = 100.0 * (hc_g_low - hc_g_low_f)
            # Gradient masks are independent; a method with no gradient IRLS still
            # has unit weights and therefore a zero increase.
            hc_g_pass = (
                not np.isfinite(hc_g_low)
                or (
                    hc_g_low <= MARGINS["hc_clean_low_weight_frac_max"]
                    and hc_g_increase_pp <= 100.0 * MARGINS["hc_clean_low_weight_increase_pp"]
                )
            )
            hc_w_pass = hc_z_pass and hc_g_pass
            arm["hc_weight_protection"] = {
                "hc_z_clean_low01_frac": hc_z_low,
                "frozen_hc_z_clean_low01_frac": hc_z_low_f,
                "hc_z_increase_pp": hc_z_increase_pp,
                "hc_g_clean_low01_frac": hc_g_low,
                "frozen_hc_g_clean_low01_frac": hc_g_low_f,
                "hc_g_increase_pp": hc_g_increase_pp,
                "z_pass": bool(hc_z_pass),
                "gradient_pass": bool(hc_g_pass),
                "pass": bool(hc_w_pass),
            }
            all_pass &= hc_w_pass

        if method == ORACLE_METHOD:
            arm["decision"] = "DIAGNOSTIC_CEILING_NOT_SELECTABLE"
            arm["go"] = False
        else:
            arm["go"] = bool(all_pass)
            arm["decision"] = "GO_DEV_CANDIDATE" if all_pass else "NO_GO_DEV_GATE"
        gates["arms"][method] = arm
    return gates


def build_report(
    *,
    summary: List[Dict],
    contrasts: List[Dict],
    tile_summary: List[Dict],
    rng_audit: List[Dict],
    weight_audit: List[Dict],
    stair: List[Dict],
    gates: Dict,
    parity: Dict,
    v21_parity: Dict,
    elapsed_s: float,
) -> str:
    L = []
    L += [
        "# V3.0-dev Robust Observation Assimilation Report",
        "",
        "**DEV ONLY.** Five original Swiss development tiles × seeds 42/43 × two conditions "
        "(corrupt 10% injected outliers and clean 0% injected outliers); 20 cells per method. "
        "v2.2 blind tiles and v2.3 USGS external tiles were not opened or used for threshold selection.",
        "",
        "## 1. Locked implementation and parity",
        "",
        f"- IRLS rounds: {v21.IRLS_ROUNDS}; ADMM budget: {v21.BUDGET}; convergence tolerance: {v21.CONV_TOL}.",
        f"- Value scale floor: {Z_SCALE_FLOOR_M:.2f} m; gradient scale floor: {G_SCALE_FLOOR:.2f}.",
        f"- Efficiency constants: Tukey c={TUKEY_C}s, Huber d={HUBER_C}s, Cauchy c={CAUCHY_C}s.",
        "- Round 1 is the convex warm start: fixed-threshold Huber values (`d0=0.25 m`) and L2 gradient coupling; switched channels use rounds 2-3 only.",
        "- The 3×3 spectral Fourier inverse, rho/ADMM updates, density map and TGV² regularization were not changed.",
        f"- Exact custom-kernel Frozen parity max abs phi diff: `{parity['max_abs_phi_diff']:.3e}` "
        f"({'PASS' if parity['pass_tol_1e-12'] else 'FAIL'}).",
        f"- Frozen metrics versus archived v2.1 CSV max diff: `{v21_parity.get('max_abs_metric_diff', float('nan')):.3e}` "
        f"over {v21_parity.get('comparison_rows', 0)} matched rows.",
        "",
        "## 2. RNG/common-mask audit",
        "",
    ]
    if rng_audit:
        L += [
            f"- max m0/mg/gap differences: "
            f"{max(x['max_abs_m0_diff'] for x in rng_audit):.3e}/"
            f"{max(x['max_abs_mg_diff'] for x in rng_audit):.3e}/"
            f"{max(x['max_abs_gap_diff'] for x in rng_audit):.3e}.",
            f"- max clean z difference outside injected mask: "
            f"{max(x['max_clean_z_diff_outside_outmask'] for x in rng_audit):.3e}.",
        ]

    L += ["", "## 3. Aggregate method summary", ""]
    for condition in ["corrupt_outlier10", "clean_outlier00"]:
        L += [f"### {condition}", "",
              "| method | runtime s | conv | Elev p95 | Δ vs Frozen | Slope | Δ | D8 | Δ | Gap p95 | Δ | HC MAE | Δ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in [x for x in summary if x["condition"] == condition]:
            L.append(
                f"| {s['method']} | {s['runtime_mean_s']:.3f} | {s['converged_count']}/10 | "
                f"{s['elev_p95_mean']:.4f} | {s['elev_p95_delta_vs_frozen']:+.4f} ({s['elev_p95_wins_vs_frozen']}/10) | "
                f"{s['slope_mae_mean']:.4f} | {s['slope_mae_delta_vs_frozen']:+.4f} ({s['slope_mae_wins_vs_frozen']}/10) | "
                f"{s['d8_local_flow_match_mean']:.3f} | {s['d8_local_flow_match_delta_vs_frozen']:+.3f} ({s['d8_local_flow_match_wins_vs_frozen']}/10) | "
                f"{s['gap_p95_mean']:.4f} | {s['gap_p95_delta_vs_frozen']:+.4f} | "
                f"{s['ridge_valley_mae_mean']:.4f} | {s['ridge_valley_mae_delta_vs_frozen']:+.4f} |"
            )
        L.append("")

    L += ["## 4. Robust-weight and HC injury audit", "",
          "Means across cells. `low01` means effective IRLS weight ratio < 0.10; for binary MAD/oracle masks this equals rejection.",
          "",
          "| condition | method | z outlier mean w | z outlier low01 | z clean low01 | HC clean z n | HC clean low01 | HC clean low50 | g outlier mean w | HC clean g low01 | MAD recall | MAD HC clean reject |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in ["corrupt_outlier10", "clean_outlier00"]:
        for method in TGV_METHOD_ORDER:
            ws = [w for w in weight_audit if w["condition"] == condition and w["method"] == method]
            if not ws:
                continue
            def m(key):
                return finite_mean([w.get(key) for w in ws if w.get(key) is not None])
            L.append(
                f"| {condition} | {method} | {m('z_outlier_mean_weight'):.3f} | "
                f"{m('z_outlier_low01_frac'):.3f} | {m('z_clean_low01_frac'):.4f} | "
                f"{m('hc_z_clean_n'):.0f} | {m('hc_z_clean_low01_frac'):.4f} | "
                f"{m('hc_z_clean_low50_frac'):.4f} | {m('g_outlier_mean_weight'):.3f} | "
                f"{m('hc_g_clean_low01_frac'):.4f} | {m('mad_outlier_recall'):.3f} | "
                f"{m('mad_hc_clean_reject_frac'):.4f} |"
            )
    L.append("")

    L += ["## 5. Pre-registered gates", "",
          "Efficacy requires favorable mean plus at least 8/10 cells and 5/5 tile means for Slope, D8 and Elev p95 in the corrupt condition. "
          "Clean/Gap/HC/staircase/numerical/runtime margins are recorded in `v30_gate_results.json`.",
          ""]
    for method, arm in gates["arms"].items():
        L += [f"### {method}", "", f"**Decision: `{arm['decision']}`**", ""]
        if "corrupt_efficacy" in arm:
            ce = arm["corrupt_efficacy"]
            L.append(f"- Corrupt efficacy pass: **{ce['pass']}**")
            for metric, d in ce["metrics"].items():
                L.append(
                    f"  - {metric}: mean Δ={d['mean_delta']:+.4f}, "
                    f"cells {d['cell_favorable']}, tiles {d['tile_mean_favorable']}, pass={d['pass']}"
                )
        if "clean_noninferiority" in arm:
            cn = arm["clean_noninferiority"]
            L.append(f"- Clean non-inferiority pass: **{cn['pass']}**")
            for metric, d in cn["metrics"].items():
                L.append(f"  - {metric}: mean Δ={d['mean_delta']:+.4f}, margin={d['margin']}, cells {d['cells_within_margin']}")
        for key in ["corrupt_outlier10_numerics_runtime", "clean_outlier00_numerics_runtime", "staircase", "hc_weight_protection"]:
            if key in arm:
                L.append(f"- {key}: `{json.dumps(arm[key], ensure_ascii=False)}`")
        L.append("")

    L += [
        "## 6. Interpretation boundary",
        "",
        "- This is a dev-only mechanism diagnostic with nested seeds; 10 cells are not 10 independent landforms.",
        "- OracleMask_Diagnostic uses the hidden injected mask and is an upper-bound diagnostic, not a deployable method.",
        "- No threshold was selected from v2.2 blind or v2.3 external results. Any GO candidate still requires a newly sampled, untouched holdout before paper claims.",
        f"- Total runtime: {elapsed_s:.1f} s.",
        "",
    ]
    return "\n".join(L)


def build_decision(gates: Dict, elapsed_s: float) -> str:
    go = [m for m, a in gates["arms"].items() if a.get("go")]
    lines = [
        "# V3.0-dev Decision",
        "",
        f"Total runtime: {elapsed_s:.1f} s.",
        "",
    ]
    if go:
        lines += ["## GO candidates", ""]
        for m in go:
            lines.append(f"- `{m}` passed all locked dev gates. This does not authorize a blind/external claim; freeze the implementation and acquire a new holdout.")
    else:
        lines += [
            "## NO-GO for replacing the frozen v2.1/v2.2/v2.3 solver",
            "",
            "No pre-registered deployable robust-assimilation arm passed all efficacy and protection gates.",
            "The sealed v2.2/v2.3 results remain the paper evidence base; this dev experiment should be reported as a bounded ablation/negative result.",
        ]
    lines += ["", "## Arm decisions", ""]
    for m, a in gates["arms"].items():
        lines.append(f"- `{m}`: **{a['decision']}**")
    lines.append("")
    return "\n".join(lines)


def compare_v21(rows: List[Dict]) -> Dict:
    if not V21_CELL_CSV.exists():
        return {"status": "missing_v21_csv", "path": str(V21_CELL_CSV)}
    with V21_CELL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    old_map = {(r["tile"], int(r["seed"]), r["condition"]): r
               for r in old if r["method"] == "TGV2_Dens_s3_a004_016"}
    max_by_metric: Dict[str, float] = {}
    comparisons = 0
    detail = []
    for r in rows:
        if r["method"] != FROZEN_METHOD:
            continue
        key = (r["tile"], int(r["seed"]), r["condition"])
        if key not in old_map:
            continue
        comparisons += 1
        o = old_map[key]
        row_diff = {}
        for metric in METRICS:
            d = abs(float(r[metric]) - float(o[metric]))
            max_by_metric[metric] = max(max_by_metric.get(metric, 0.0), d)
            row_diff[metric] = d
        detail.append({
            "condition": r["condition"], "tile": r["tile"], "seed": r["seed"],
            **{f"max_abs_{k}": v for k, v in row_diff.items()},
        })
    overall = max(max_by_metric.values()) if max_by_metric else float("nan")
    return {
        "status": "ok",
        "comparison_rows": comparisons,
        "max_abs_metric_diff": overall,
        "max_abs_diff_by_metric": max_by_metric,
        "detail": detail,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    loaded = load_tiles(DATA_DIR)
    dens_cfg = next(c for c in DENSITY_CONFIGS if c["id"] == v20.FROZEN_DENSITY_ID)

    parity = {"status": "skipped"}
    if not args.skip_parity:
        print("[PARITY] exact Frozen custom-kernel self-test", flush=True)
        parity = frozen_parity_self_test(loaded, dens_cfg)
        write_csv(out_dir / "v30_frozen_parity_detail.csv", [parity])

    rng_audit = build_rng_audit(loaded)
    write_csv(out_dir / "v30_rng_audit.csv", rng_audit)

    rows: List[Dict] = []
    weight_audit: List[Dict] = []
    cell_count = 0

    for tile, z_gt, valid_mask, dx in loaded:
        for seed in SEEDS:
            for cond in CONDITIONS:
                if args.max_cells and cell_count >= args.max_cells:
                    break
                cell_count += 1
                condition = cond["id"]
                print(f"[CELL {cell_count}] {condition} {tile} seed={seed}", flush=True)

                obs = sample_obs(z_gt, valid_mask, dx, seed, cond["outlier_frac"])
                z_init = build_robust_init(obs["z_obs"], obs["m0"])
                layers, signs = build_hc_masks(
                    z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"]
                )
                hc = layers["all_high_curv"]
                dist_m = obs["dist_to_obs_m"]
                q = v20.grid_points(z_gt.shape, dx)

                ii, jj = v21.observation_indices(obs["m0"])
                pts = np.column_stack([jj.astype(np.float64) * dx, ii.astype(np.float64) * dx])
                vals = obs["z_obs"][ii, jj].astype(np.float64)
                reject, mad_stats = v21.local_plane_mad_mask(pts, vals)
                reject_grid = np.zeros(z_gt.shape, dtype=bool)
                reject_grid[ii[reject], jj[reject]] = True
                keep = ~reject

                def add(method, phi, runtime, converged=True, extra=None):
                    metrics, strata = v21.evaluate_row(
                        phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs
                    )
                    row = metric_cell_row(
                        condition=condition, tile=tile, seed=seed, method=method,
                        runtime=runtime, converged=converged, metrics=metrics,
                        strata=strata, extra=extra,
                    )
                    rows.append(row)
                    return row

                # Reference robust classic baselines, exactly v2.0/v2.1.
                t0 = time.perf_counter()
                phi_tps = v20.interpolate_tps(pts[keep], vals[keep], q, z_gt.shape, dx)
                add("TPS_RobustMAD_k32", phi_tps, time.perf_counter() - t0, True,
                    {"filter_n_rejected": int(np.sum(reject))})

                t0 = time.perf_counter()
                phi_ok, kstats = v20.interpolate_ordinary_kriging(
                    pts[keep], vals[keep], q, z_gt.shape, dx
                )
                add("OK_RobustMAD_k24", phi_ok, time.perf_counter() - t0, True,
                    {"filter_n_rejected": int(np.sum(reject)),
                     **{f"krig_{k}": v for k, v in kstats.items() if isinstance(v, float)}})

                alpha_original, _, _, rho_bar = make_density_alpha_map(
                    obs["m0"], valid_mask, dens_cfg
                )

                # Exact frozen arm via archived v2.1 wrapper.
                print("    Frozen_Huber_L2g", flush=True)
                out, dt = v21.solve_density_tgv(
                    obs, z_init, dx, alpha_original, dens_cfg["alpha_max"], v21.LAM_G
                )
                add(FROZEN_METHOD, out["phi"], dt,
                    out["final_norm_primal_max"] <= v21.CONV_TOL
                    and out["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"rho_bar": rho_bar, "norm_primal": out["final_norm_primal_max"],
                     "norm_aux": out["final_norm_aux_proxy"]})
                weight_audit.append(make_weight_audit_row(
                    condition=condition, tile=tile, seed=seed, method=FROZEN_METHOD,
                    obs=obs, hc=hc, w0=np.asarray(out["w0"]), wg=np.asarray(out["wg"]),
                ))

                # MAD-prefiltered observations; density EDT is recomputed from the
                # same filtered input mask because it is an input-only mask feature.
                obs_mad = {**obs, "m0": obs["m0"].copy(), "mg": obs["mg"].copy()}
                obs_mad["m0"][reject_grid] = 0.0
                obs_mad["mg"][reject_grid] = 0.0
                alpha_mad, _, _, rho_bar_mad = make_density_alpha_map(
                    obs_mad["m0"], valid_mask, dens_cfg
                )
                print("    MAD_Prefilter_TGV", flush=True)
                out = solve_custom_tgv2(
                    obs_mad, z_init, dx, alpha_mad, MAD_TGV_METHOD,
                    v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET,
                )
                add(MAD_TGV_METHOD, out["phi"], out["runtime_s"],
                    out["final_norm_primal_max"] <= v21.CONV_TOL
                    and out["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"rho_bar": rho_bar_mad, "norm_primal": out["final_norm_primal_max"],
                     "norm_aux": out["final_norm_aux_proxy"],
                     "filter_n_rejected": int(np.sum(reject))})
                weight_audit.append(make_weight_audit_row(
                    condition=condition, tile=tile, seed=seed, method=MAD_TGV_METHOD,
                    obs=obs, hc=hc, w0=out["w0"], wg=out["wg"],
                    mad_stats=mad_stats, mad_reject_grid=reject_grid,
                ))

                # Hidden-mask oracle diagnostic: removed points use zero weights;
                # retained points use the same frozen Huber/L2 schedule.
                obs_oracle = {**obs, "m0": obs["m0"].copy(), "mg": obs["mg"].copy()}
                outb = obs["out_mask"] > 0.5
                obs_oracle["m0"][outb] = 0.0
                obs_oracle["mg"][outb] = 0.0
                alpha_oracle, _, _, rho_bar_oracle = make_density_alpha_map(
                    obs_oracle["m0"], valid_mask, dens_cfg
                )
                print("    OracleMask_Diagnostic", flush=True)
                out = solve_custom_tgv2(
                    obs_oracle, z_init, dx, alpha_oracle, ORACLE_METHOD,
                    v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET,
                )
                add(ORACLE_METHOD, out["phi"], out["runtime_s"],
                    out["final_norm_primal_max"] <= v21.CONV_TOL
                    and out["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"diagnostic_uses_true_outlier_mask": True, "rho_bar": rho_bar_oracle,
                     "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]})
                weight_audit.append(make_weight_audit_row(
                    condition=condition, tile=tile, seed=seed, method=ORACLE_METHOD,
                    obs=obs, hc=hc, w0=out["w0"], wg=out["wg"],
                ))

                for method in ["Z_Tukey_L2g", "Z_Huber_GradHuber", "Joint_Tukey", "Joint_Cauchy"]:
                    print(f"    {method}", flush=True)
                    out = solve_custom_tgv2(
                        obs, z_init, dx, alpha_original, method,
                        v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET,
                    )
                    final_scale = out["scale_history"][-1]
                    add(method, out["phi"], out["runtime_s"],
                        out["final_norm_primal_max"] <= v21.CONV_TOL
                        and out["final_norm_aux_proxy"] <= v21.CONV_TOL,
                        {
                            "rho_bar": rho_bar,
                            "norm_primal": out["final_norm_primal_max"],
                            "norm_aux": out["final_norm_aux_proxy"],
                            "final_z_scale": final_scale.get("z_scale"),
                            "final_z_threshold": final_scale.get("z_threshold"),
                            "final_g_scale": final_scale.get("g_scale"),
                            "final_g_threshold": final_scale.get("g_threshold"),
                        })
                    weight_audit.append(make_weight_audit_row(
                        condition=condition, tile=tile, seed=seed, method=method,
                        obs=obs, hc=hc, w0=out["w0"], wg=out["wg"],
                    ))

            if args.max_cells and cell_count >= args.max_cells:
                break
        if args.max_cells and cell_count >= args.max_cells:
            break

    elapsed = time.perf_counter() - started

    if args.max_cells:
        # Smoke run: write only raw outputs under the supplied temporary dir.
        write_csv(out_dir / "smoke_cell_metrics.csv", rows)
        write_csv(out_dir / "smoke_weight_audit.csv", weight_audit)
        print(f"[SMOKE DONE] {len(rows)} rows in {elapsed:.1f}s -> {out_dir}", flush=True)
        return

    summary = build_method_summary(rows)
    tile_summary = build_tile_summary(rows)
    contrasts_def = []
    for condition in [c["id"] for c in CONDITIONS]:
        for method in CANDIDATE_METHODS + [ORACLE_METHOD]:
            contrasts_def.append((condition, f"{method}_minus_Frozen", method, FROZEN_METHOD))
            contrasts_def.append((condition, f"{method}_minus_TPSRobust", method, "TPS_RobustMAD_k32"))
            contrasts_def.append((condition, f"{method}_minus_OKRobust", method, "OK_RobustMAD_k24"))
    contrasts = paired_contrast_rows(rows, contrasts_def)
    stair = staircase_audit(rows)
    gates = evaluate_gates(rows, weight_audit, stair)
    v21_parity = compare_v21(rows)

    write_csv(out_dir / "v30_cell_metrics.csv", rows)
    write_csv(out_dir / "v30_method_summary.csv", summary)
    write_csv(out_dir / "v30_tile_summary.csv", tile_summary)
    write_csv(out_dir / "v30_paired_contrasts.csv", contrasts)
    write_csv(out_dir / "v30_weight_filter_audit.csv", weight_audit)
    write_csv(out_dir / "v30_staircase_audit.csv", stair)
    write_csv(out_dir / "v30_frozen_parity_detail.csv", v21_parity.get("detail", []))

    params = {
        "protocol": "v3.0-dev robust observation assimilation",
        "tiles": TILES,
        "seeds": SEEDS,
        "conditions": CONDITIONS,
        "n_cells_per_method": 20,
        "frozen_sampling": {
            "obs_frac": v21.OBS_FRAC, "grad_frac": v21.GRAD_FRAC,
            "noise_sigma": v21.NOISE_SIGMA, "stress": v21.STRESS,
            "outlier_bias_m": 2.2,
        },
        "filter": {"k": v21.FILTER_K, "mad_multiplier": v21.FILTER_MAD_MULT,
                   "min_sigma_m": v21.FILTER_MIN_SIGMA_M},
        "irls_rounds": v21.IRLS_ROUNDS,
        "admm_iters": v21.BUDGET,
        "conv_tol": v21.CONV_TOL,
        "scales": {"z_floor_m": Z_SCALE_FLOOR_M, "g_floor": G_SCALE_FLOOR,
                   "tukey_c": TUKEY_C, "huber_c": HUBER_C, "cauchy_c": CAUCHY_C,
                   "frozen_huber_d0_m": FROZEN_HUBER_D0},
        "low_weight_audit": {"primary": LOW_WEIGHT_PRIMARY, "secondary": LOW_WEIGHT_SECONDARY},
        "gate_margins": MARGINS,
        "parity": parity,
        "v21_metric_parity": {k: v for k, v in v21_parity.items() if k != "detail"},
        "elapsed_s": elapsed,
    }
    (out_dir / "v30_parameters.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "v30_gate_results.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False), encoding="utf-8")

    source_files = [
        Path(__file__),
        PROJECT_DIR / "paper_a_fairness_ablation_v2_1.py",
        PROJECT_DIR / "paper_a_classic_baselines_v2_0.py",
        PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4.py",
        PROJECT_DIR / "paper_a_dist_adaptive_v1_5.py",
        PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py",
        PROJECT_DIR / "paper_a_local_density_v1_6.py",
        SEALED_SRC / "natural_terrain_bench.py",
    ]
    (out_dir / "source_hashes.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in source_files}, indent=2),
        encoding="utf-8",
    )

    report = build_report(
        summary=summary, contrasts=contrasts, tile_summary=tile_summary,
        rng_audit=rng_audit, weight_audit=weight_audit, stair=stair,
        gates=gates, parity=parity, v21_parity=v21_parity, elapsed_s=elapsed,
    )
    (out_dir / "V3_0_DEV_REPORT.md").write_text(report, encoding="utf-8")
    decision = build_decision(gates, elapsed)
    (out_dir / "V3_0_DEV_DECISION.md").write_text(decision, encoding="utf-8")
    print(f"[DONE] {out_dir / 'V3_0_DEV_REPORT.md'}", flush=True)
    print(f"[DECISION] {out_dir / 'V3_0_DEV_DECISION.md'}", flush=True)


if __name__ == "__main__":
    main()
