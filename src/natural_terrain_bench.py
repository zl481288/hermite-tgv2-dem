#!/usr/bin/env python3
"""Natural Continuous Terrain DEM Benchmark & Geomorphometric Metrics (v1.2).

Supports:
  1. `synth_natural`: 4 analytical continuous natural landform archetypes for mechanism & code
     verification ONLY (cannot issue real-world GO verdicts).
  2. `geotiff`: Real bare-earth LiDAR DTM tiles (.tif/.tiff via strict rasterio with projected
     metric CRS + square pixel verification, or .npy with explicit `--dx`), preserving exact
     `valid_mask` so original NoData/NaN pixels are NEVER fabricated as ground truth or sampled.

Evaluates:
  - Elevation: MAE, RMSE, p95, Gap_MAE / Gap_p95, Ridge/Valley MAE & p95 (top-10% |curv_gt| structure)
  - 1st-order (valid 3x3): Slope MAE (deg), Slope p95 (deg), Aspect MAE (deg), Staircase Index
  - 2nd-order (valid 5x5): Curvature MAE (1/m)
  - Local Flow (valid 3x3): D8 Local Flow Dir Match (%) — strictly local steepest-descent agreement,
    not a full watershed/hydrological network certificate.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import binary_erosion, distance_transform_edt, median_filter


DEFAULT_SYNTH_TILES = (
    "alpine_ridge_valley",
    "fluvial_canyon_terrace",
    "glacial_cirque_drumlin",
    "landslide_scarp_fan",
)


def make_natural_terrain_tile(name: str, H: int = 192, W: int = 192, dx: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a continuous synthetic natural terrain DEM (meters) and all-True valid_mask."""
    y = np.arange(H, dtype=np.float64) * dx
    x = np.arange(W, dtype=np.float64) * dx
    X, Y = np.meshgrid(x, y)
    Lx = max((W - 1) * dx, 1.0)
    Ly = max((H - 1) * dx, 1.0)
    u = (X - 0.5 * Lx) / (0.5 * Lx)
    v = (Y - 0.5 * Ly) / (0.5 * Ly)

    if name == "alpine_ridge_valley":
        valley_x = 0.22 * np.sin(2.4 * v)
        d_val = np.sqrt((u - valley_x) ** 2 + 0.015)
        z_valley = 28.0 * d_val + 8.0 * (u - valley_x)
        z_spurs = 6.5 * np.exp(-((v - 0.35) ** 2) / 0.12) * np.sin(3.5 * u + 0.4)
        z_spurs += 5.0 * np.exp(-((v + 0.45) ** 2) / 0.10) * np.cos(2.8 * u - 0.3)
        z_tilt = -9.0 * v
        z = 120.0 + z_valley + z_spurs + z_tilt
    elif name == "fluvial_canyon_terrace":
        river_x = 0.28 * np.sin(2.8 * v + 0.3)
        dist = np.abs(u - river_x)
        t1 = 7.5 * (0.5 * (1.0 + np.tanh((dist - 0.22) / 0.055)))
        t2 = 11.0 * (0.5 * (1.0 + np.tanh((dist - 0.52) / 0.075)))
        wall = 18.0 * np.maximum(dist - 0.65, 0.0) ** 1.35
        slope_down = -6.0 * v + 2.5 * np.sin(1.8 * u) * np.cos(1.5 * v)
        z = 80.0 + t1 + t2 + wall + slope_down
    elif name == "glacial_cirque_drumlin":
        r_cirque = np.sqrt((u + 0.10) ** 2 + (v + 0.35) ** 2 + 0.04)
        z_cirque = 26.0 * (1.0 - np.exp(-1.6 * r_cirque ** 2)) * (0.5 * (1.0 - np.tanh((v - 0.15) / 0.25)))
        d1 = 9.0 * np.exp(-(((u + 0.35) / 0.22) ** 2 + ((v - 0.35) / 0.42) ** 2))
        d2 = 7.5 * np.exp(-(((u - 0.30) / 0.20) ** 2 + ((v - 0.45) / 0.38) ** 2))
        d3 = 5.5 * np.exp(-(((u - 0.02) / 0.18) ** 2 + ((v - 0.60) / 0.30) ** 2))
        z_base = 100.0 - 12.0 * v + 4.0 * u ** 2
        z = z_base + z_cirque + d1 + d2 + d3
    elif name == "landslide_scarp_fan":
        arc = (u ** 2) * 0.55 - 0.25
        scarp = 16.0 * (0.5 * (1.0 - np.tanh((v - arc) / 0.065)))
        r_fan = np.sqrt(u ** 2 + (v - 0.25) ** 2 + 0.05)
        fan = 11.0 * np.exp(-1.4 * r_fan) + 1.8 * np.sin(6.0 * u) * np.cos(5.0 * v) * np.exp(-1.5 * r_fan)
        z_slope = -10.0 * v + 4.5 * (u ** 2)
        z = 90.0 + scarp + fan + z_slope
    else:
        raise ValueError(f"Unknown synthetic natural terrain tile: '{name}'. Available: {DEFAULT_SYNTH_TILES}")

    return np.ascontiguousarray(z, dtype=np.float64), np.ones((H, W), dtype=bool)


def load_geotiff_or_npy_tile(
    path: Path,
    max_size: int = 256,
    npy_dx: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """Load a real bare-earth DTM tile (.tif/.tiff via strict rasterio, or .npy with explicit npy_dx).

    Returns `(z_fill_for_solver, valid_mask, dx_m, meta_info)`:
      - `valid_mask` marks ONLY genuine finite non-NoData pixels from the source file.
      - `z_fill_for_solver` fills invalid pixels ONLY for internal grid array safety; invalid pixels
        are strictly excluded from observation sampling AND all ground-truth evaluation metrics.
    """
    suf = path.suffix.lower()
    meta_info: Dict = {"source": str(path)}

    if suf in (".tif", ".tiff"):
        try:
            import rasterio  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Formal GeoTIFF evaluation requires `rasterio` to verify CRS, metric units, "
                "pixel resolution, and NoData masks (no silent fallback to tifffile/PIL). "
                "Install via: pip install rasterio"
            ) from exc

        with rasterio.open(path) as src:
            raw = src.read(1).astype(np.float64)
            crs = src.crs
            if crs is None:
                raise ValueError(f"GeoTIFF has no CRS metadata (cannot verify metric units): {path}")
            if crs.is_geographic:
                raise ValueError(
                    f"GeoTIFF '{path}' uses geographic (degree) CRS '{crs}'; reproject to a meter-based projected CRS (e.g. UTM) first."
                )
            unit_name, unit_factor = crs.linear_units_factor
            if unit_factor is None or abs(float(unit_factor) - 1.0) > 1.0e-4:
                raise ValueError(
                    f"GeoTIFF '{path}' uses non-meter projected linear units '{unit_name}' "
                    f"(factor={unit_factor} m/unit). Reproject to a meter-based CRS (e.g. UTM) to avoid horizontal/vertical unit mixing."
                )
            dx = float(abs(src.transform.a))
            dy = float(abs(src.transform.e))
            if dx <= 0.0 or dy <= 0.0:
                raise ValueError(f"Invalid pixel resolution in {path}: dx={dx}, dy={dy}")
            if abs(dx - dy) / max(dx, dy) > 1.0e-3:
                raise ValueError(f"Non-square pixels in {path}: dx={dx:.6f}, dy={dy:.6f} (isotropic solver requires square grid).")
            valid_mask = np.isfinite(raw)
            if src.nodata is not None and np.isfinite(src.nodata):
                valid_mask &= (raw != float(src.nodata))
            gdal_mask = src.read_masks(1)
            valid_mask &= (gdal_mask > 0)
            meta_info.update({
                "crs": str(crs),
                "linear_units": str(unit_name),
                "linear_units_factor": float(unit_factor),
                "dx": dx, "dy": dy, "nodata": src.nodata,
            })
    elif suf == ".npy":
        if npy_dx is None or float(npy_dx) <= 0.0:
            raise ValueError(f"Loading .npy tile '{path}' requires explicit positive --dx (never silently assumed).")
        raw = np.asarray(np.load(path), dtype=np.float64)
        dx = float(npy_dx)
        valid_mask = np.isfinite(raw)
        meta_info.update({"crs": "npy_explicit_dx", "dx": dx, "dy": dx, "nodata": "NaN"})
    else:
        raise ValueError(f"Unsupported DEM format: {path.suffix} (use .tif, .tiff, or .npy)")

    if raw.ndim != 2:
        raise ValueError(f"Expected 2D DEM grid in {path}, got shape {raw.shape}")
    if not np.any(valid_mask):
        raise ValueError(f"DEM tile has zero valid finite pixels: {path}")

    H, W = raw.shape
    if H > max_size or W > max_size:
        r0 = max(0, (H - max_size) // 2)
        c0 = max(0, (W - max_size) // 2)
        raw = raw[r0 : r0 + min(H, max_size), c0 : c0 + min(W, max_size)]
        valid_mask = valid_mask[r0 : r0 + min(H, max_size), c0 : c0 + min(W, max_size)]
    if not np.any(valid_mask):
        raise ValueError(f"DEM tile has zero valid pixels after center-cropping to {raw.shape}: {path}")

    # Internal-only nearest fill for array finiteness; valid_mask strictly gates sampling & metrics
    if np.all(valid_mask):
        z_fill = raw.copy()
    else:
        _, idx = distance_transform_edt(~valid_mask, return_indices=True)
        z_fill = raw[tuple(idx)]

    meta_info["shape"] = list(z_fill.shape)
    meta_info["valid_frac"] = float(np.mean(valid_mask))
    return np.ascontiguousarray(z_fill, dtype=np.float64), np.ascontiguousarray(valid_mask, dtype=bool), dx, meta_info


def sample_natural_dem_observations(
    z_gt: np.ndarray,
    valid_mask: np.ndarray,
    dx: float,
    seed: int = 42,
    obs_frac: float = 0.25,
    grad_frac: float = 0.25,
    outlier_frac: float = 0.10,
    noise_sigma: float = 0.12,
    outlier_bias_m: float = 2.2,
    stress: str = "canopy_gaps",
) -> Dict[str, np.ndarray]:
    """Generate sparse noisy elevation + gradient observations strictly on valid_mask pixels."""
    rng = np.random.default_rng(seed)
    H, W = z_gt.shape
    vm = np.asarray(valid_mask, dtype=bool)
    # Forward-difference gradient at (r,c) requires (r,c), (r,c+1), (r+1,c) all valid
    vm_grad = vm.copy()
    vm_grad[:, :-1] &= vm[:, 1:]
    vm_grad[:-1, :] &= vm[1:, :]
    vm_grad[:, -1] = False
    vm_grad[-1, :] = False

    m0 = ((rng.random((H, W)) < obs_frac) & vm).astype(np.float64)
    mg = ((rng.random((H, W)) < grad_frac) & vm_grad).astype(np.float64)
    gap_mask = np.zeros((H, W), dtype=bool)

    if stress == "canopy_gaps":
        n_gaps = 10
        yy, xx = np.ogrid[:H, :W]
        for _ in range(n_gaps):
            cy = int(rng.integers(14, max(H - 14, 15)))
            cx = int(rng.integers(14, max(W - 14, 15)))
            rad = float(rng.uniform(5.0, 9.5))
            g = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2
            gap_mask |= g
        # Gap evaluation mask only counts genuine valid terrain pixels inside carved canopy gaps
        gap_mask &= vm
        m0[gap_mask] = 0.0
        mg[gap_mask] = 0.0
    elif stress != "random":
        raise ValueError(f"Unknown stress mode '{stress}' (use 'canopy_gaps' or 'random')")

    z_obs = z_gt + rng.normal(0.0, noise_sigma, size=(H, W))
    out_mask = (m0 > 0.5) & (rng.random((H, W)) < outlier_frac)
    signs = np.where(rng.random((H, W)) < 0.80, 1.0, -1.0)
    z_obs = np.where(
        out_mask,
        z_obs + signs * rng.uniform(0.6 * outlier_bias_m, 1.4 * outlier_bias_m, size=(H, W)),
        z_obs,
    )

    gx_gt = np.zeros_like(z_gt)
    gy_gt = np.zeros_like(z_gt)
    gx_gt[:, :-1] = (z_gt[:, 1:] - z_gt[:, :-1]) / dx
    gy_gt[:-1, :] = (z_gt[1:, :] - z_gt[:-1, :]) / dx

    grad_sigma = noise_sigma / max(dx, 0.25) * 0.85
    gx_obs = gx_gt + rng.normal(0.0, grad_sigma, size=(H, W))
    gy_obs = gy_gt + rng.normal(0.0, grad_sigma, size=(H, W))
    gx_obs = np.where(out_mask, gx_obs + rng.normal(0.0, 1.2, size=(H, W)), gx_obs)
    gy_obs = np.where(out_mask, gy_obs + rng.normal(0.0, 1.2, size=(H, W)), gy_obs)

    dist_to_obs_m = distance_transform_edt(m0 < 0.5) * dx

    return {
        "z_obs": z_obs,
        "gx_obs": gx_obs,
        "gy_obs": gy_obs,
        "m0": m0,
        "mg": mg,
        "out_mask": out_mask,
        "gap_mask": gap_mask,
        "valid_mask": vm,
        "dist_to_obs_m": dist_to_obs_m,
    }


def build_robust_init(z_obs: np.ndarray, m0: np.ndarray) -> np.ndarray:
    """Fast robust initialization: linear interpolation on observed pixels + 3x3 median filter."""
    H, W = z_obs.shape
    obs_y, obs_x = np.nonzero(m0 > 0.5)
    if len(obs_y) < 4:
        return np.full((H, W), float(np.nanmedian(z_obs)), dtype=np.float64)
    vals = z_obs[obs_y, obs_x]
    pts = np.column_stack([obs_y.astype(np.float64), obs_x.astype(np.float64)])
    yy, xx = np.mgrid[:H, :W]
    lin = LinearNDInterpolator(pts, vals)
    z0 = lin(yy, xx)
    nan_m = ~np.isfinite(z0)
    if np.any(nan_m):
        nn = NearestNDInterpolator(pts, vals)
        z0[nan_m] = nn(yy[nan_m], xx[nan_m])
    return median_filter(np.asarray(z0, dtype=np.float64), size=3)


def _central_grad_and_curv(z: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dz_dx, dz_dy, laplacian_curv) via 2nd-order central differences."""
    dz_dy, dz_dx = np.gradient(z, dx, dx)
    d2z_dy2 = np.gradient(dz_dy, dx, axis=0)
    d2z_dx2 = np.gradient(dz_dx, dx, axis=1)
    curv = d2z_dx2 + d2z_dy2
    return dz_dx, dz_dy, curv


def _d8_flow_dir(z: np.ndarray, dx: float) -> np.ndarray:
    """Compute local 8-neighbor steepest-descent direction in {0..7} (or -1 for flat/pit)."""
    H, W = z.shape
    offsets = [
        (-1, -1, np.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, np.sqrt(2.0)),
        (0, -1, 1.0),                         (0, 1, 1.0),
        (1, -1, np.sqrt(2.0)),  (1, 0, 1.0),  (1, 1, np.sqrt(2.0)),
    ]
    best_drop = np.zeros((H, W), dtype=np.float64)
    best_dir = np.full((H, W), -1, dtype=np.int32)
    z_pad = np.pad(z, 1, mode="edge")
    for k, (dr, dc, dist_f) in enumerate(offsets):
        nbr = z_pad[1 + dr : 1 + dr + H, 1 + dc : 1 + dc + W]
        drop = (z - nbr) / (dist_f * dx)
        better = drop > best_drop
        best_drop = np.where(better, drop, best_drop)
        best_dir = np.where(better, k, best_dir)
    return best_dir


def evaluate_natural_dem_metrics(
    z_hat: np.ndarray,
    z_gt: np.ndarray,
    valid_mask: np.ndarray,
    dx: float,
    m0: np.ndarray,
    gap_mask: np.ndarray,
    dist_to_obs_m: np.ndarray,
    border: int = 4,
) -> Dict[str, float]:
    """Compute elevation, canopy-gap, ridge/valley, slope, aspect, curvature, staircasing, and local D8 metrics.

    Strictly excludes original invalid/NoData pixels AND invalid stencil neighborhoods:
      - Elevation / Gap: `interior & valid_mask`
      - Slope / Aspect / Staircase / D8 local flow: `interior & valid_3x3`
      - Curvature / Ridge-Valley mask: `interior & valid_5x5`
    """
    H, W = z_gt.shape
    vm = np.asarray(valid_mask, dtype=bool)
    interior = np.zeros((H, W), dtype=bool)
    interior[border : H - border, border : W - border] = True

    eval_v1 = interior & vm
    eval_v3 = interior & binary_erosion(vm, structure=np.ones((3, 3), dtype=bool), border_value=False)
    eval_v5 = interior & binary_erosion(vm, structure=np.ones((5, 5), dtype=bool), border_value=False)

    err = np.abs(z_hat - z_gt)
    unobs = eval_v1 & (m0 < 0.5)
    eval_gap = (eval_v1 & gap_mask) if np.any(eval_v1 & gap_mask) else (eval_v1 & (dist_to_obs_m >= 2.0 * dx))

    elev_mae = float(np.mean(err[eval_v1])) if np.any(eval_v1) else float("nan")
    elev_rmse = float(np.sqrt(np.mean((z_hat[eval_v1] - z_gt[eval_v1]) ** 2))) if np.any(eval_v1) else float("nan")
    elev_p95 = float(np.percentile(err[eval_v1], 95)) if np.any(eval_v1) else float("nan")
    unobs_mae = float(np.mean(err[unobs])) if np.any(unobs) else elev_mae
    gap_mae = float(np.mean(err[eval_gap])) if np.any(eval_gap) else float("nan")
    gap_p95 = float(np.percentile(err[eval_gap], 95)) if np.any(eval_gap) else float("nan")

    gx_gt, gy_gt, curv_gt = _central_grad_and_curv(z_gt, dx)
    gx_h, gy_h, curv_h = _central_grad_and_curv(z_hat, dx)

    slope_gt = np.degrees(np.arctan(np.hypot(gx_gt, gy_gt)))
    slope_h = np.degrees(np.arctan(np.hypot(gx_h, gy_h)))
    slope_err = np.abs(slope_h - slope_gt)

    slope_mae = float(np.mean(slope_err[eval_v3])) if np.any(eval_v3) else float("nan")
    slope_p95 = float(np.percentile(slope_err[eval_v3], 95)) if np.any(eval_v3) else float("nan")

    sloped_5 = eval_v3 & (slope_gt >= 5.0)
    if np.any(sloped_5):
        asp_gt = np.degrees(np.arctan2(gy_gt[sloped_5], gx_gt[sloped_5]))
        asp_h = np.degrees(np.arctan2(gy_h[sloped_5], gx_h[sloped_5]))
        diff = np.abs((asp_h - asp_gt + 180.0) % 360.0 - 180.0)
        aspect_mae = float(np.mean(diff))
        staircase_idx = float(np.mean(slope_h[sloped_5] < 1.0))
    else:
        aspect_mae = float("nan")
        staircase_idx = float("nan")

    curv_mae = float(np.mean(np.abs(curv_h[eval_v5] - curv_gt[eval_v5]))) if np.any(eval_v5) else float("nan")

    # Ridge/Valley structural error: top-10% |curv_gt| pixels on valid 5x5 interior (sharp ridges & valley thalwegs)
    if np.any(eval_v5):
        abs_c = np.abs(curv_gt[eval_v5])
        c_thr = float(np.percentile(abs_c, 90))
        rv_mask = eval_v5 & (np.abs(curv_gt) >= c_thr)
        ridge_valley_mae = float(np.mean(err[rv_mask])) if np.any(rv_mask) else float("nan")
        ridge_valley_p95 = float(np.percentile(err[rv_mask], 95)) if np.any(rv_mask) else float("nan")
    else:
        ridge_valley_mae = float("nan")
        ridge_valley_p95 = float("nan")

    sloped_3 = eval_v3 & (slope_gt >= 3.0)
    if np.any(sloped_3):
        d8_gt = _d8_flow_dir(z_gt, dx)
        d8_h = _d8_flow_dir(z_hat, dx)
        d8_local_match = float(np.mean(d8_h[sloped_3] == d8_gt[sloped_3])) * 100.0
    else:
        d8_local_match = float("nan")

    return {
        "valid_frac": float(np.mean(vm)),
        "elev_mae": elev_mae,
        "elev_rmse": elev_rmse,
        "elev_p95": elev_p95,
        "unobs_mae": unobs_mae,
        "gap_mae": gap_mae,
        "gap_p95": gap_p95,
        "gap_n": int(np.sum(eval_gap)),
        "ridge_valley_mae": ridge_valley_mae,
        "ridge_valley_p95": ridge_valley_p95,
        "slope_mae": slope_mae,
        "slope_p95": slope_p95,
        "aspect_mae": aspect_mae,
        "curv_mae": curv_mae,
        "staircase_idx": staircase_idx,
        "d8_local_flow_match": d8_local_match,
    }
