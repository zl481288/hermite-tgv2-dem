#!/usr/bin/env python3
"""Paper A v3.1 one-time fresh-holdout terminal evaluation.

This script is intentionally separate from all sealed experiments.  It reads
historical rosters only to exclude their tiles, writes only to a new work-tile
directory and a new v3.1 output directory, and never modifies v1.2/v2.x/v3.0.

Modes
-----
prepare : discover/download/validate fresh CH + US tiles and write/validate
          v31_holdout_protocol.json.  No solver is run.
run     : validate the frozen protocol again, then run the locked methods.
all     : prepare followed by run (not used by the locked workflow; the operator
          must inspect zero-overlap output before `run`).

The confirmatory unit is the tile mean (two nested seeds); cell-level win rates
are reported as secondary paired diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import rasterio
from rasterio.windows import Window

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
HOLDOUT_TILE_DIR = Path(r"C:\Users\le966\Desktop\work\paper_a_v3_1_fresh_holdout_tiles")
OUT_DIR = PROJECT_DIR / "paper_a_v3_1_fresh_holdout"
V22_ROSTER = Path(r"C:\Users\le966\Desktop\work\paper_a_blind_tiles\blind_roster_v2_2.json")
V23_ROSTER = Path(r"C:\Users\le966\Desktop\work\paper_a_external_usgs3dep\external_roster_v2_3.json")

sys.path.insert(0, str(SEALED_SRC))
sys.path.insert(0, str(PROJECT_DIR))

from natural_terrain_bench import build_robust_init, load_geotiff_or_npy_tile  # noqa: E402
from paper_a_alpha_lam_sweep_v1_4 import build_hc_masks  # noqa: E402
import paper_a_classic_baselines_v2_0 as v20  # noqa: E402
import paper_a_fairness_ablation_v2_1 as v21  # noqa: E402
import paper_a_v3_0_dev_redescending as v30  # noqa: E402
import paper_a_blind_download_v2_2 as dl22  # noqa: E402
import paper_a_external_usgs_download_v2_3 as dl23  # noqa: E402

# ---------------------------------------------------------------------------
# Locked protocol
# ---------------------------------------------------------------------------
SEEDS = [42, 43]
CONDITIONS = [
    {"id": "corrupt_outlier10", "outlier_frac": 0.10},
    {"id": "clean_outlier00", "outlier_frac": 0.00},
]
N_CH_TILES = 10
N_US_TILES = 5

FROZEN = "Frozen_Huber_L2g"
MAD_TGV = "MAD_Prefilter_TGV"
MAD_TV1 = "MAD_Prefilter_TV1"
TV1 = "TV1_ValHuber"
MAD_LAMG0 = "MAD_Prefilter_TGV_lam_g0"
TPS_R = "TPS_RobustMAD_k32"
OK_R = "OK_RobustMAD_k24"
TPS_U = "TPS_k32_smooth"
OK_U = "OrdinaryKriging_k24_exp"
TIN = "TIN_Linear"
IDW = "IDW_k16_p2"
INIT = "Robust_Init"

METHOD_ORDER = [
    MAD_TGV,
    FROZEN,
    MAD_TV1,
    TV1,
    MAD_LAMG0,
    TPS_R,
    OK_R,
    TPS_U,
    OK_U,
    TIN,
    IDW,
    INIT,
]
PLOT_METHODS = [FROZEN, MAD_TGV, MAD_TV1, TV1, MAD_LAMG0, TPS_R, OK_R]
PRIMARY_REFERENCES = [FROZEN, MAD_TV1, TPS_R, OK_R]
METRICS = list(v30.METRICS)
HIGHER_BETTER = {"d8_local_flow_match"}

# Same non-inferiority margins frozen before v3.0-dev.  They are not retuned on
# v3.1 because v3.1 is an untouched holdout.
MARGINS = {
    "elev_p95_m": 0.020,
    "slope_mae_deg": 0.100,
    "d8_pp": 0.500,
    "gap_p95_m": 0.050,
    "ridge_valley_mae_m": 0.020,
    "staircase": 1e-4,
    "hc_clean_reject_max": 0.050,
}
HOLDOUT_CELL_WIN_FRAC = 0.80
HOLDOUT_TILE_WIN_FRAC = 0.80

SWISS_SITES = [
    {"site": "Jungfrau_Lauterbrunnen_alpine", "lat": 46.585, "lon": 7.908,
     "landform": "high Alpine massif, glacial valley and steep rock slopes"},
    {"site": "Val_d_Anniviers_alpine_valley", "lat": 46.180, "lon": 7.580,
     "landform": "dry inner-Alpine valley and mountain ridges"},
    {"site": "Vallee_de_Joux_Jura_valley", "lat": 46.610, "lon": 6.250,
     "landform": "Jura folded valley, forested slopes and pasture ridges"},
    {"site": "Napf_forealpine_dissected_hills", "lat": 47.020, "lon": 7.950,
     "landform": "forested pre-Alpine molasse hills and dissected drainages"},
    {"site": "Gruyere_Pays_dEnhaut_foothills", "lat": 46.450, "lon": 7.100,
     "landform": "pre-Alpine ridge-and-valley terrain"},
    {"site": "Rheinwald_alpine_pass_region", "lat": 46.520, "lon": 9.200,
     "landform": "high Alpine pass, valley floor and tributary gullies"},
    {"site": "Davos_alpine_basin", "lat": 46.800, "lon": 9.850,
     "landform": "high Alpine basin with forested valley sides"},
    {"site": "Val_Mustair_eastern_alpine_valley", "lat": 46.630, "lon": 10.350,
     "landform": "inner-Alpine valley and steep tributary slopes"},
    {"site": "Chasseral_Jura_crest", "lat": 47.130, "lon": 7.050,
     "landform": "Jura anticlinal crest and long forested ridge"},
    {"site": "Entlebuch_forealpine_hills", "lat": 46.950, "lon": 8.100,
     "landform": "dissected fore-Alpine hills, moors and forested valleys"},
]

US_SITES = [
    {"site": "White_Mountains_New_Hampshire", "lat": 44.120, "lon": -71.300,
     "region": "New_England", "landform": "glaciated crystalline mountains and forested valleys"},
    {"site": "Gallatin_Range_Northern_Rockies_MT", "lat": 45.450, "lon": -111.050,
     "region": "Northern_Rockies", "landform": "Northern Rockies fault-block range and intermontane valley"},
    {"site": "Cascades_Kittitas_Washington", "lat": 47.390, "lon": -121.420,
     "region": "Washington_Cascades", "landform": "Cascade forested volcanic slopes and incised valleys"},
    {"site": "Wasatch_Range_Utah", "lat": 40.550, "lon": -111.620,
     "region": "Utah_Wasatch", "landform": "steep normal-fault mountain front and alluvial valleys"},
    {"site": "Allegheny_Plateau_Pennsylvania", "lat": 40.250, "lon": -78.450,
     "region": "Pennsylvania_Allegheny_Plateau", "landform": "dissected Appalachian Plateau forested hills"},
]

SPATIAL_RE = re.compile(r"_(\d{4}-\d{4})_")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: List[Dict]) -> None:
    v30.write_csv(path, rows)


def finite_mean(xs) -> float:
    return v30.finite_mean(xs)


def spatial_key(stem: str) -> str:
    m = SPATIAL_RE.search(stem)
    return m.group(1) if m else ""


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def output_center_bounds(crs_epsg: int, center_x: float, center_y: float, size_m: float = 512.0):
    h = size_m / 2.0
    return [center_x - h, center_y - h, center_x + h, center_y + h]


def bbox_overlap(a: List[float], b: List[float], tol_m: float = 1.0) -> bool:
    return not (a[2] + tol_m < b[0] or b[2] + tol_m < a[0] or
                a[3] + tol_m < b[1] or b[3] + tol_m < a[1])


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def historical_exclusions() -> Dict[str, object]:
    dev_stems = list(v20.DEFAULT_TILES)
    v22 = load_json(V22_ROSTER)
    v23 = load_json(V23_ROSTER)
    v22_tiles = v22.get("tiles", [])
    v23_tiles = v23.get("tiles", [])
    v22_stems = [t["stem"] for t in v22_tiles]
    v23_stems = [t["stem"] for t in v23_tiles]
    ch_keys = sorted({spatial_key(s) for s in dev_stems + v22_stems if spatial_key(s)})

    us_windows = []
    for t in v23_tiles:
        epsg = t.get("epsg")
        cx = t.get("selected_center_x_m")
        cy = t.get("selected_center_y_m")
        if epsg is not None and cx is not None and cy is not None:
            us_windows.append({
                "stem": t["stem"], "epsg": int(epsg),
                "requested_lon": float(t["requested_lon"]),
                "requested_lat": float(t["requested_lat"]),
                "center": [float(cx), float(cy)],
                "bbox": output_center_bounds(int(epsg), float(cx), float(cy)),
            })

    return {
        "dev_stems": dev_stems,
        "v22_stems": v22_stems,
        "v23_stems": v23_stems,
        "all_stems": sorted(set(dev_stems + v22_stems + v23_stems)),
        "ch_spatial_keys": ch_keys,
        "us_windows": us_windows,
        "v23_tiles": v23_tiles,
    }


def raster_center_window_info(path: Path) -> Dict[str, object]:
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 2056:
            raise ValueError(f"Expected EPSG:2056, got {src.crs}")
        if abs(abs(float(src.transform.a)) - 2.0) > 1e-6:
            raise ValueError("Expected 2 m pixels")
        h, w = src.height, src.width
        r0, c0 = (h - 256) // 2, (w - 256) // 2
        win = Window(c0, r0, 256, 256)
        left, bottom, right, top = src.window_bounds(win)
        return {
            "epsg": 2056,
            "source_shape": [h, w],
            "output_window_px": [256, 256],
            "output_bbox": [float(left), float(bottom), float(right), float(top)],
            "output_center_x": float((left + right) / 2),
            "output_center_y": float((bottom + top) / 2),
            "transform": [float(x) for x in src.window_transform(win)[:6]],
        }


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare_swiss(excl: Dict[str, object], tile_dir: Path) -> List[Dict]:
    tile_dir.mkdir(parents=True, exist_ok=True)
    used_keys = set(excl["ch_spatial_keys"])
    used_stems = set(excl["all_stems"])
    records: List[Dict] = []

    for site in SWISS_SITES:
        accepted = None
        attempts: List[Dict] = []
        for radius in (0.012, 0.020, 0.032, 0.050, 0.080):
            try:
                candidates = dl22.query_candidates(site["lon"], site["lat"], radius)
            except Exception as exc:  # network radius failure is retryable
                attempts.append({"radius_deg": radius, "stage": "stac", "error": repr(exc)})
                continue

            for cand in candidates:
                stem = cand["stem"]
                skey = cand["spatial_key"]
                if stem in used_stems or skey in used_keys:
                    continue
                dest = tile_dir / cand["filename"]
                if not dest.exists():
                    print(f"[CH DOWNLOAD] {site['site']} r={radius:.3f} {cand['filename']}", flush=True)
                    try:
                        dl22.download_file(cand["href"], dest)
                    except Exception as exc:
                        attempts.append({"stem": stem, "stage": "download", "error": repr(exc)})
                        if dest.exists():
                            dest.unlink()
                        continue
                else:
                    print(f"[CH CACHED] {dest.name}", flush=True)

                ok, stats, _, _ = dl22.validate_tile(dest)
                if not ok:
                    attempts.append({"stem": stem, "stage": "validate", "validation": stats})
                    reject_dir = tile_dir / ".invalid_candidates"
                    reject_dir.mkdir(exist_ok=True)
                    try:
                        dest.rename(reject_dir / dest.name)
                    except Exception:
                        pass
                    continue

                winfo = raster_center_window_info(dest)
                rec = {
                    "region": "Switzerland",
                    "site": site["site"],
                    "landform": site["landform"],
                    "requested_lon": site["lon"],
                    "requested_lat": site["lat"],
                    "search_radius_deg": radius,
                    "stem": stem,
                    "spatial_key": skey,
                    "acquisition_year": cand["year"],
                    "file": str(dest),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "stac_href": cand["href"],
                    "stac_bbox_wgs84": cand.get("bbox"),
                    **winfo,
                    "validation": stats,
                    "relief_p95_p5_m": stats.get("relief_p95_p5_m"),
                    "slope_p95_deg": stats.get("slope_p95_deg"),
                }
                accepted = rec
                used_keys.add(skey)
                used_stems.add(stem)
                break
            if accepted is not None:
                break

        if accepted is None:
            raise RuntimeError(f"No valid fresh Swiss tile for {site['site']}; attempts={attempts[-6:]}")
        records.append(accepted)
        print(f"[CH ACCEPT] {accepted['site']} -> {accepted['stem']} "
              f"relief={accepted['relief_p95_p5_m']:.1f} m", flush=True)

    if len(records) != N_CH_TILES or len({r["stem"] for r in records}) != N_CH_TILES:
        raise RuntimeError("Swiss roster must contain 10 unique tiles")
    return records


def write_us_geotiff(acq: Dict, dest: Path) -> None:
    z2 = acq["z2"]
    profile = {
        "driver": "GTiff", "height": dl23.OUT_SIZE, "width": dl23.OUT_SIZE, "count": 1,
        "dtype": "float32", "crs": acq["crs"], "transform": acq["out_transform"],
        "nodata": None, "compress": "deflate", "predictor": 2, "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(z2[None, :, :])


def prepare_us(excl: Dict[str, object], tile_dir: Path) -> List[Dict]:
    tile_dir.mkdir(parents=True, exist_ok=True)
    old_stems = set(excl["all_stems"])
    old_windows = excl["us_windows"]
    records: List[Dict] = []

    for site in US_SITES:
        lon, lat = float(site["lon"]), float(site["lat"])
        items = dl23.ordered_items(dl23.tnm_query(lon, lat), lon, lat)
        if not items:
            raise RuntimeError(f"TNM returned no items for {site['site']}")

        acq = None
        chosen = None
        selection_log: List[Dict] = []
        for idx, item in enumerate(items[:12]):
            try:
                candidate = dl23.acquire_for_item(item, lon, lat)
            except Exception as exc:
                selection_log.append({
                    "item_index": idx, "title": item.get("title"),
                    "status": "open_or_validate_error", "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            if candidate is None:
                selection_log.append({"item_index": idx, "title": item.get("title"),
                                       "status": "no_complete_512_window"})
                continue
            acq, chosen = candidate, item
            selection_log.append({"item_index": idx, "title": item.get("title"),
                                  "url": dl23.source_url(item), "status": "selected"})
            break

        if acq is None or chosen is None:
            raise RuntimeError(f"No complete USGS window for {site['site']}; log={selection_log}")

        sel = acq["selected"]
        epsg = int(acq["epsg"])
        cx, cy = float(sel["center_x"]), float(sel["center_y"])
        stem = (
            f"usgs3dep_{site['site']}_epsg{epsg}_x{int(round(cx))}_y{int(round(cy))}_2m"
        )
        if stem in old_stems:
            raise RuntimeError(f"US stem unexpectedly overlaps history: {stem}")

        bbox = output_center_bounds(epsg, cx, cy)
        for old in old_windows:
            if old["epsg"] == epsg and bbox_overlap(bbox, old["bbox"]):
                raise RuntimeError(f"US output bbox overlaps {old['stem']}")

        dest = tile_dir / f"{stem}.tif"
        if not dest.exists():
            write_us_geotiff(acq, dest)
        else:
            print(f"[US CACHED] {dest.name}", flush=True)

        with rasterio.open(dest) as src:
            valid_shape = [src.height, src.width]
            valid_dx = abs(float(src.transform.a))
            valid_dy = abs(float(src.transform.e))
            valid_epsg = src.crs.to_epsg()

        if valid_shape != [256, 256] or abs(valid_dx - 2.0) > 1e-6 or abs(valid_dy - 2.0) > 1e-6:
            raise RuntimeError(f"Written US tile failed shape/resolution validation: {dest}")

        min_req_dist_km = min(
            haversine_km(lon, lat, float(o["requested_lon"]), float(o["requested_lat"]))
            for o in old_windows
        ) if old_windows else float("nan")

        rec = {
            "region": "United_States",
            "us_region": site["region"],
            "site": site["site"],
            "landform": site["landform"],
            "requested_lon": lon,
            "requested_lat": lat,
            "stem": stem,
            "file": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "source_title": chosen.get("title"),
            "source_id": chosen.get("sourceId"),
            "source_url": dl23.source_url(chosen),
            "epsg": epsg,
            "selected_center_x_m": cx,
            "selected_center_y_m": cy,
            "output_bbox": bbox,
            "selection_reason": sel["candidate_reason"],
            "offset_easting_m": float(sel.get("offset_easting_m", 0.0) or 0.0),
            "offset_northing_m": float(sel.get("offset_northing_m", 0.0) or 0.0),
            "min_requested_center_distance_to_v23_km": min_req_dist_km,
            "downsampling": "exact 2x2 mean of 1 m samples",
            "shape": [256, 256],
            "dx": 2.0,
            "dy": 2.0,
            "valid_frac": 1.0,
            "stats_2m": acq["stats2"],
            "relief_p95_p5_m": acq["stats2"].get("relief_p95_p5_m"),
            "slope_p95_deg": acq["stats2"].get("slope_p95_deg"),
            "product_selection_log": selection_log,
        }
        records.append(rec)
        print(f"[US ACCEPT] {rec['site']} -> {stem} relief={rec['relief_p95_p5_m']:.1f} m", flush=True)

    if len(records) != N_US_TILES or len({r["stem"] for r in records}) != N_US_TILES:
        raise RuntimeError("US roster must contain 5 unique tiles")
    return records


def validate_zero_overlap(ch: List[Dict], us: List[Dict], excl: Dict[str, object]) -> Dict:
    all_new = ch + us
    new_stems = [r["stem"] for r in all_new]
    if len(new_stems) != len(set(new_stems)):
        raise RuntimeError("Duplicate new stems")

    exact_overlap = sorted(set(new_stems) & set(excl["all_stems"]))
    if exact_overlap:
        raise RuntimeError(f"Exact stem overlap with sealed history: {exact_overlap}")

    new_ch_keys = [r["spatial_key"] for r in ch]
    spatial_overlap = sorted(set(new_ch_keys) & set(excl["ch_spatial_keys"]))
    if spatial_overlap:
        raise RuntimeError(f"Swiss spatial-grid overlap: {spatial_overlap}")

    # All Swiss keys must be unique; US windows are in different CRS/regions and
    # are checked against same-EPSG v2.3 output windows during acquisition.
    if len(new_ch_keys) != len(set(new_ch_keys)):
        raise RuntimeError("Duplicate Swiss spatial keys")

    us_bbox_overlaps = []
    for r in us:
        for old in excl["us_windows"]:
            if int(r["epsg"]) == old["epsg"] and bbox_overlap(r["output_bbox"], old["bbox"]):
                us_bbox_overlaps.append({"new": r["stem"], "old": old["stem"]})
    if us_bbox_overlaps:
        raise RuntimeError(f"US output bbox overlap: {us_bbox_overlaps}")

    # Final load-level validation.
    for r in all_new:
        z, valid, dx, meta = load_geotiff_or_npy_tile(Path(r["file"]), max_size=256, npy_dx=2.0)
        if z.shape != (256, 256) or dx != 2.0 or float(np.mean(valid)) != 1.0:
            raise RuntimeError(f"Final loader validation failed: {r['stem']} {z.shape} {dx} {meta}")
        r["final_loader_meta"] = {k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                                  for k, v in (meta or {}).items()}

    return {
        "exact_stem_overlap": exact_overlap,
        "swiss_spatial_key_overlap": spatial_overlap,
        "us_output_bbox_overlap": us_bbox_overlaps,
        "new_stems": new_stems,
        "new_swiss_spatial_keys": new_ch_keys,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def prepare_protocol() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excl = historical_exclusions()
    ch = prepare_swiss(excl, HOLDOUT_TILE_DIR)
    us = prepare_us(excl, HOLDOUT_TILE_DIR)  # same new tile root; subfolders are not needed
    overlap = validate_zero_overlap(ch, us, excl)

    protocol = {
        "schema": "paper_a_v3_1_fresh_holdout_protocol",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LOCKED_BEFORE_SOLVER",
        "zero_overlap_validated": True,
        "data_root": str(HOLDOUT_TILE_DIR),
        "output_dir": str(OUT_DIR),
        "seeds": SEEDS,
        "conditions": CONDITIONS,
        "n_swiss_tiles": N_CH_TILES,
        "n_us_tiles": N_US_TILES,
        "n_cells_per_condition": (N_CH_TILES + N_US_TILES) * len(SEEDS),
        "statistical_unit": "tile mean over seeds 42/43; cells are nested paired observations",
        "sampling": {
            "obs_frac": v21.OBS_FRAC,
            "grad_frac": v21.GRAD_FRAC,
            "noise_sigma": v21.NOISE_SIGMA,
            "stress": v21.STRESS,
            "outlier_bias_m": 2.2,
        },
        "filter": {
            "method": "local_affine_plane_neighborhood_residual_mad",
            "k": v21.FILTER_K,
            "mad_multiplier": v21.FILTER_MAD_MULT,
            "min_sigma_m": v21.FILTER_MIN_SIGMA_M,
            "uses_true_outlier_mask": False,
            "changes_evaluation_mask": False,
        },
        "solver": {
            "irls_rounds": v21.IRLS_ROUNDS,
            "admm_iters": v21.BUDGET,
            "conv_tol": v21.CONV_TOL,
            "lam_g": v21.LAM_G,
            "alpha1": v21.ALPHA1,
            "huber_d0_m": v21.HUBER_D0,
            "density_config": next(c for c in v21.DENSITY_CONFIGS if c["id"] == v20.FROZEN_DENSITY_ID),
            "density_alpha_range": [0.04, 0.16],
            "spectral_kernel": "unchanged 3x3 Fourier inverse; no L1/L2 transition; no over-relaxation",
        },
        "methods": METHOD_ORDER,
        "primary_contrasts": [
            {"a": MAD_TGV, "b": FROZEN},
            {"a": MAD_TGV, "b": MAD_TV1},
            {"a": MAD_TGV, "b": TPS_R},
            {"a": MAD_TGV, "b": OK_R},
        ],
        "metrics": METRICS,
        "higher_better_metrics": sorted(HIGHER_BETTER),
        "margins": MARGINS,
        "holdout_win_fractions": {
            "cell_min_favorable_frac": HOLDOUT_CELL_WIN_FRAC,
            "tile_min_favorable_frac": HOLDOUT_TILE_WIN_FRAC,
        },
        "plot_export": {"n_swiss": 2, "n_us": 2, "seed": 42, "condition": "corrupt_outlier10",
                        "methods": PLOT_METHODS},
        "historical_exclusion_counts": {
            "dev": len(excl["dev_stems"]),
            "v22": len(excl["v22_stems"]),
            "v23": len(excl["v23_stems"]),
            "unique_stems": len(excl["all_stems"]),
            "swiss_spatial_keys": len(excl["ch_spatial_keys"]),
            "us_windows": len(excl["us_windows"]),
        },
        "overlap_check": overlap,
        "swiss_tiles": ch,
        "us_tiles": us,
    }
    path = OUT_DIR / "v31_holdout_protocol.json"
    path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    # Also keep a read-only acquisition copy beside the raw tiles.
    shutil.copy2(path, HOLDOUT_TILE_DIR / "v31_holdout_protocol.json")
    print(f"[PROTOCOL] {path}", flush=True)
    print("[ZERO-OVERLAP] exact=[] swiss_spatial=[] us_bbox=[]", flush=True)
    return path


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def load_protocol() -> Dict:
    path = OUT_DIR / "v31_holdout_protocol.json"
    if not path.exists():
        raise FileNotFoundError("Run `prepare` first; v31_holdout_protocol.json is missing")
    p = load_json(path)
    if not p.get("zero_overlap_validated"):
        raise RuntimeError("Protocol zero-overlap validation is false")
    # Re-validate files and hashes before opening the holdout.
    for t in p["swiss_tiles"] + p["us_tiles"]:
        f = Path(t["file"])
        if not f.exists() or f.stat().st_size != int(t["bytes"]):
            raise RuntimeError(f"Tile missing or size changed: {f}")
        if sha256_file(f) != t["sha256"]:
            raise RuntimeError(f"Tile SHA-256 changed after protocol lock: {f}")
    return p


def region_of(tile: str, protocol: Dict) -> str:
    for t in protocol["swiss_tiles"]:
        if t["stem"] == tile:
            return "Switzerland"
    for t in protocol["us_tiles"]:
        if t["stem"] == tile:
            return "United_States"
    return "Unknown"


def site_of(tile: str, protocol: Dict) -> str:
    for t in protocol["swiss_tiles"] + protocol["us_tiles"]:
        if t["stem"] == tile:
            return t["site"]
    return tile


def is_higher(metric: str) -> bool:
    return metric in HIGHER_BETTER


def favorable(delta: float, metric: str) -> bool:
    if not np.isfinite(delta):
        return False
    return delta > 0 if is_higher(metric) else delta < 0


def paired_cell_and_tile(
    rows: List[Dict], a: str, b: str, metric: str,
    condition: str, region: str = "ALL",
) -> Dict:
    ar = [r for r in rows if r["condition"] == condition and r["method"] == a]
    br = [r for r in rows if r["condition"] == condition and r["method"] == b]
    if region != "ALL":
        ar = [r for r in ar if r.get("region") == region]
        br = [r for r in br if r.get("region") == region]
    bmap = {(r["tile"], int(r["seed"])): r for r in br}
    keys = sorted({(r["tile"], int(r["seed"])) for r in ar})
    ds = []
    for tile, seed in keys:
        ra = next(r for r in ar if r["tile"] == tile and int(r["seed"]) == seed)
        rb = bmap[(tile, seed)]
        ds.append(float(ra[metric]) - float(rb[metric]))

    by_tile: Dict[str, List[float]] = {}
    for (tile, _), d in zip(keys, ds):
        by_tile.setdefault(tile, []).append(d)
    tds = [float(np.mean(v)) for v in by_tile.values()]
    higher = is_higher(metric)
    return {
        "condition": condition,
        "region": region,
        "method_a": a,
        "method_b": b,
        "metric": metric,
        "n_cells": len(ds),
        "n_tiles": len(tds),
        "a_cell_mean": finite_mean([next(r for r in ar if (r["tile"], int(r["seed"])) == k)[metric] for k in keys]),
        "b_cell_mean": finite_mean([bmap[k][metric] for k in keys]),
        "delta_mean": finite_mean(ds),
        "delta_median": float(np.median(ds)) if ds else float("nan"),
        "cell_favorable": int(sum(favorable(d, metric) for d in ds)),
        "cell_favorable_frac": float(np.mean([favorable(d, metric) for d in ds])) if ds else float("nan"),
        "tile_delta_mean": finite_mean(tds),
        "tile_delta_median": float(np.median(tds)) if tds else float("nan"),
        "tile_favorable": int(sum(favorable(d, metric) for d in tds)),
        "tile_favorable_frac": float(np.mean([favorable(d, metric) for d in tds])) if tds else float("nan"),
    }


def build_summary(rows: List[Dict], protocol: Dict) -> List[Dict]:
    out = []
    for region in ["ALL", "Switzerland", "United_States"]:
        for condition in [c["id"] for c in CONDITIONS]:
            for method in METHOD_ORDER:
                rs = [r for r in rows if r["condition"] == condition and r["method"] == method]
                if region != "ALL":
                    rs = [r for r in rs if r.get("region") == region]
                if not rs:
                    continue
                item = {
                    "region": region,
                    "condition": condition,
                    "method": method,
                    "n_cells": len(rs),
                    "n_tiles": len({r["tile"] for r in rs}),
                    "runtime_mean_s": finite_mean([r["runtime_s"] for r in rs]),
                    "runtime_median_s": float(np.median([r["runtime_s"] for r in rs])),
                    "converged_count": int(sum(bool(r["converged"]) for r in rs)),
                }
                for m in METRICS:
                    item[f"{m}_mean"] = finite_mean([r[m] for r in rs])
                    item[f"{m}_median"] = float(np.median([r[m] for r in rs]))
                out.append(item)
    return out


def build_tile_summary(rows: List[Dict]) -> List[Dict]:
    out = []
    keys = sorted({(r.get("region"), r["condition"], r["tile"], r["method"]) for r in rows})
    for region, condition, tile, method in keys:
        rs = [r for r in rows if r.get("region") == region and r["condition"] == condition
              and r["tile"] == tile and r["method"] == method]
        item = {"region": region, "condition": condition, "tile": tile, "method": method,
                "n_seeds": len(rs)}
        for m in METRICS:
            item[f"{m}_tile_mean"] = finite_mean([r[m] for r in rs])
        out.append(item)
    return out


def build_contrasts(rows: List[Dict]) -> List[Dict]:
    out = []
    for condition in [c["id"] for c in CONDITIONS]:
        for region in ["ALL", "Switzerland", "United_States"]:
            for b in PRIMARY_REFERENCES:
                for metric in METRICS:
                    out.append(paired_cell_and_tile(rows, MAD_TGV, b, metric, condition, region))
    return out


def staircase_audit(rows: List[Dict]) -> List[Dict]:
    out = []
    for condition in [c["id"] for c in CONDITIONS]:
        ref = {(r["tile"], int(r["seed"])): r for r in rows
               if r["condition"] == condition and r["method"] == FROZEN}
        for method in [MAD_TGV, MAD_TV1, MAD_LAMG0]:
            for r in [x for x in rows if x["condition"] == condition and x["method"] == method]:
                f = ref[(r["tile"], int(r["seed"]))]
                d = float(r["staircase_idx"] - f["staircase_idx"])
                out.append({
                    "condition": condition, "region": r.get("region"), "tile": r["tile"],
                    "seed": r["seed"], "method": method,
                    "frozen_staircase_idx": float(f["staircase_idx"]),
                    "candidate_staircase_idx": float(r["staircase_idx"]),
                    "delta": d,
                    "strict_nonworse": bool(d <= 0.0),
                    "tol_1e4_nonworse": bool(d <= MARGINS["staircase"]),
                })
    return out


def evaluate_holdout(rows: List[Dict], mad_audit: List[Dict], stairs: List[Dict]) -> Dict:
    result = {
        "reference": FROZEN,
        "candidate": MAD_TGV,
        "win_fractions": HOLDOUT_CELL_WIN_FRAC,
        "margins": MARGINS,
        "primary_corrupt": {},
        "clean_noninferiority": {},
        "regional_direction": {},
        "staircase": {},
        "mad_filter": {},
        "runtime_convergence": {},
    }
    primary = [("slope_mae", "slope_mae_deg"),
               ("d8_local_flow_match", "d8_pp"),
               ("elev_p95", "elev_p95_m")]
    protect = [("elev_p95", "elev_p95_m"), ("slope_mae", "slope_mae_deg"),
               ("d8_local_flow_match", "d8_pp"), ("gap_p95", "gap_p95_m"),
               ("ridge_valley_mae", "ridge_valley_mae_m")]

    for metric, _ in primary:
        p = paired_cell_and_tile(rows, MAD_TGV, FROZEN, metric, "corrupt_outlier10", "ALL")
        ch = paired_cell_and_tile(rows, MAD_TGV, FROZEN, metric, "corrupt_outlier10", "Switzerland")
        us = paired_cell_and_tile(rows, MAD_TGV, FROZEN, metric, "corrupt_outlier10", "United_States")
        p["pass_pooled_replication_rule"] = bool(
            favorable(p["delta_mean"], metric)
            and p["cell_favorable_frac"] >= HOLDOUT_CELL_WIN_FRAC
            and p["tile_favorable_frac"] >= HOLDOUT_TILE_WIN_FRAC
        )
        result["primary_corrupt"][metric] = p
        result["regional_direction"][metric] = {
            "Switzerland_mean_delta": ch["delta_mean"],
            "Switzerland_tile_favorable": f"{ch['tile_favorable']}/{ch['n_tiles']}",
            "United_States_mean_delta": us["delta_mean"],
            "United_States_tile_favorable": f"{us['tile_favorable']}/{us['n_tiles']}",
            "both_regions_mean_favorable": bool(
                favorable(ch["delta_mean"], metric) and favorable(us["delta_mean"], metric)
            ),
        }

    for metric, margin_key in protect:
        ds = []
        cell_ok = []
        for r in [x for x in rows if x["condition"] == "clean_outlier00" and x["method"] == MAD_TGV]:
            f = next(x for x in rows if x["condition"] == "clean_outlier00"
                     and x["method"] == FROZEN and x["tile"] == r["tile"]
                     and int(x["seed"]) == int(r["seed"]))
            d = float(r[metric] - f[metric])
            ds.append(d)
            margin = MARGINS[margin_key]
            cell_ok.append(d >= -margin if is_higher(metric) else d <= margin)
        mean_d = finite_mean(ds)
        mean_ok = mean_d >= -MARGINS[margin_key] if is_higher(metric) else mean_d <= MARGINS[margin_key]
        result["clean_noninferiority"][metric] = {
            "mean_delta": mean_d,
            "margin": MARGINS[margin_key],
            "cells_within_margin": f"{sum(cell_ok)}/{len(cell_ok)}",
            "cell_frac_within_margin": float(np.mean(cell_ok)) if cell_ok else float("nan"),
            "pass": bool(mean_ok and np.mean(cell_ok) >= HOLDOUT_CELL_WIN_FRAC),
        }

    sm = [s for s in stairs if s["method"] == MAD_TGV]
    result["staircase"] = {
        "strict_nonworse": f"{sum(s['strict_nonworse'] for s in sm)}/{len(sm)}",
        "tol_1e4_nonworse": f"{sum(s['tol_1e4_nonworse'] for s in sm)}/{len(sm)}",
        "max_delta": max([float(s["delta"]) for s in sm], default=float("nan")),
        "pass": all(s["tol_1e4_nonworse"] for s in sm),
    }

    corrupt_mad = [x for x in mad_audit if x["condition"] == "corrupt_outlier10"]
    clean_mad = [x for x in mad_audit if x["condition"] == "clean_outlier00"]
    result["mad_filter"] = {
        "corrupt_recall_mean": finite_mean([x.get("mad_outlier_recall") for x in corrupt_mad]),
        "corrupt_precision_mean": finite_mean([x.get("mad_reject_precision") for x in corrupt_mad]),
        "corrupt_clean_false_reject_mean": finite_mean([x.get("mad_clean_false_reject_frac") for x in corrupt_mad]),
        "corrupt_hc_clean_reject_mean": finite_mean([x.get("mad_hc_clean_reject_frac") for x in corrupt_mad]),
        "clean_clean_false_reject_mean": finite_mean([x.get("mad_clean_false_reject_frac") for x in clean_mad]),
        "clean_hc_clean_reject_mean": finite_mean([x.get("mad_hc_clean_reject_frac") for x in clean_mad]),
        "hc_protection_pass": bool(
            finite_mean([x.get("mad_hc_clean_reject_frac") for x in clean_mad]) <= MARGINS["hc_clean_reject_max"]
        ),
    }

    for condition in [c["id"] for c in CONDITIONS]:
        cr = [r for r in rows if r["condition"] == condition and r["method"] == MAD_TGV]
        fr = [r for r in rows if r["condition"] == condition and r["method"] == FROZEN]
        result["runtime_convergence"][condition] = {
            "mad_converged": f"{sum(bool(r['converged']) for r in cr)}/{len(cr)}",
            "frozen_converged": f"{sum(bool(r['converged']) for r in fr)}/{len(fr)}",
            "mad_runtime_mean_s": finite_mean([r["runtime_s"] for r in cr]),
            "frozen_runtime_mean_s": finite_mean([r["runtime_s"] for r in fr]),
        }

    primary_pass = all(v["pass_pooled_replication_rule"] for v in result["primary_corrupt"].values())
    clean_pass = all(v["pass"] for v in result["clean_noninferiority"].values())
    numeric_pass = (
        result["staircase"]["pass"]
        and result["mad_filter"]["hc_protection_pass"]
        and all("/" in v["mad_converged"] and v["mad_converged"].split("/")[0] == v["mad_converged"].split("/")[1]
                for v in result["runtime_convergence"].values())
    )
    both_regions = all(v["both_regions_mean_favorable"] for v in result["regional_direction"].values())
    result["pooled_confirmatory_pass"] = bool(primary_pass and clean_pass and numeric_pass)
    result["cross_region_direction_consistent"] = bool(both_regions)
    if result["pooled_confirmatory_pass"] and both_regions:
        result["decision"] = "CONFIRMATORY_HOLDOUT_GO_WITH_REGIONAL_CONSISTENCY"
    elif result["pooled_confirmatory_pass"]:
        result["decision"] = "POOLED_GO_BUT_REGIONAL_HETEROGENEITY_REPORTED"
    else:
        result["decision"] = "NO_CONFIRMATORY_GO"
    return result


def build_report(protocol: Dict, summary: List[Dict], contrasts: List[Dict],
                 tile_summary: List[Dict], mad: List[Dict], rng: List[Dict],
                 stairs: List[Dict], decision: Dict, parity: Dict, elapsed_s: float) -> str:
    L = [
        "# V3.1 Fresh-Holdout Terminal Evaluation Report",
        "",
        "**ONE-TIME FRESH HOLDOUT.** 10 unseen Swiss tiles and 5 unseen USGS 3DEP regions; "
        "seeds 42/43; corrupt 10% and clean 0% conditions. Historical Dev/v2.2/v2.3 tiles were "
        "excluded by stem, Swiss 1-km grid key and same-projection US output-window overlap.",
        "",
        "## 1. Protocol integrity",
        "",
        f"- Swiss tiles: {protocol['n_swiss_tiles']}; US tiles: {protocol['n_us_tiles']}; "
        f"{protocol['n_cells_per_condition']} cells/method/condition.",
        f"- Exact stem overlap: `{protocol['overlap_check']['exact_stem_overlap']}`; "
        f"Swiss spatial overlap: `{protocol['overlap_check']['swiss_spatial_key_overlap']}`; "
        f"US bbox overlap: `{protocol['overlap_check']['us_output_bbox_overlap']}`.",
        f"- Frozen-kernel first-cell parity max phi diff: `{parity.get('max_abs_phi_diff', float('nan')):.3e}`.",
        f"- Total solver runtime: {elapsed_s:.1f} s.",
        "",
        "## 2. Holdout tiles",
        "",
        "| region | site | stem | relief p95-p5 m | slope p95 deg |",
        "|---|---|---|---:|---:|",
    ]
    for t in protocol["swiss_tiles"] + protocol["us_tiles"]:
        L.append(f"| {t['region']} | {t['site']} | `{t['stem']}` | "
                 f"{t.get('relief_p95_p5_m', float('nan')):.1f} | {t.get('slope_p95_deg', float('nan')):.1f} |")

    L += ["", "## 3. RNG/common-mask audit", ""]
    if rng:
        L += [
            f"- max m0/mg/gap differences: "
            f"{max(x['max_abs_m0_diff'] for x in rng):.3e}/"
            f"{max(x['max_abs_mg_diff'] for x in rng):.3e}/"
            f"{max(x['max_abs_gap_diff'] for x in rng):.3e}.",
            f"- max clean z difference outside injected mask: "
            f"{max(x['max_clean_z_diff_outside_outmask'] for x in rng):.3e}.",
        ]

    for condition in ["corrupt_outlier10", "clean_outlier00"]:
        L += ["", f"## 4. Method summary — {condition} (ALL pooled cells)", "",
              "| method | conv | runtime s | Elev p95 | Slope | D8 | Gap p95 | HC MAE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in [x for x in summary if x["region"] == "ALL" and x["condition"] == condition]:
            L.append(
                f"| {s['method']} | {s['converged_count']}/{s['n_cells']} | "
                f"{s['runtime_mean_s']:.3f} | {s['elev_p95_mean']:.4f} | "
                f"{s['slope_mae_mean']:.4f} | {s['d8_local_flow_match_mean']:.3f} | "
                f"{s['gap_p95_mean']:.4f} | {s['ridge_valley_mae_mean']:.4f} |"
            )

    L += ["", "## 5. MAD prefilter audit", "",
          "| condition | recall | precision | clean false reject | HC clean reject |",
          "|---|---:|---:|---:|---:|"]
    for condition in ["corrupt_outlier10", "clean_outlier00"]:
        rs = [x for x in mad if x["condition"] == condition]
        L.append(
            f"| {condition} | {finite_mean([x.get('mad_outlier_recall') for x in rs]):.4f} | "
            f"{finite_mean([x.get('mad_reject_precision') for x in rs]):.4f} | "
            f"{finite_mean([x.get('mad_clean_false_reject_frac') for x in rs]):.5f} | "
            f"{finite_mean([x.get('mad_hc_clean_reject_frac') for x in rs]):.5f} |"
        )

    L += ["", "## 6. Primary paired contrasts: MAD_Prefilter_TGV minus Frozen", "",
          "| region | metric | mean Δ | median Δ | cell wins | tile-mean wins |",
          "|---|---|---:|---:|---:|---:|"]
    for region in ["ALL", "Switzerland", "United_States"]:
        for metric in ["slope_mae", "d8_local_flow_match", "elev_p95"]:
            c = next(x for x in contrasts if x["condition"] == "corrupt_outlier10"
                     and x["region"] == region and x["method_b"] == FROZEN and x["metric"] == metric)
            L.append(
                f"| {region} | {metric} | {c['delta_mean']:+.4f} | {c['delta_median']:+.4f} | "
                f"{c['cell_favorable']}/{c['n_cells']} | {c['tile_favorable']}/{c['n_tiles']} |"
            )

    L += ["", "## 7. Comparator contrasts (corrupt, ALL)", "",
          "| reference | metric | mean Δ | median Δ | cell wins | tile wins |",
          "|---|---|---:|---:|---:|---:|"]
    for b in [MAD_TV1, TPS_R, OK_R]:
        for metric in ["slope_mae", "d8_local_flow_match", "elev_p95", "gap_p95", "ridge_valley_mae"]:
            c = next(x for x in contrasts if x["condition"] == "corrupt_outlier10"
                     and x["region"] == "ALL" and x["method_b"] == b and x["metric"] == metric)
            L.append(
                f"| {b} | {metric} | {c['delta_mean']:+.4f} | {c['delta_median']:+.4f} | "
                f"{c['cell_favorable']}/{c['n_cells']} | {c['tile_favorable']}/{c['n_tiles']} |"
            )

    L += ["", "## 8. Locked decision diagnostics", "",
          f"**Decision: `{decision['decision']}`**", "",
          "```json", json.dumps(decision, indent=2, ensure_ascii=False), "```", "",
          "## 9. Interpretation boundary", "",
          "- Tile means, not nested seeds, are the independent-landform summary unit.",
          "- This is a one-time holdout; no threshold, filter, solver or site was selected after viewing these outputs.",
          "- US and CH regional results are reported separately because pooled cells are not independent geographic replicates.",
          "- TPS/OK remain strong baselines, especially for large-gap smooth extrapolation; no all-metric SOTA claim is implied.",
          ""]
    return "\n".join(L)


def build_decision(decision: Dict, elapsed_s: float) -> str:
    return "\n".join([
        "# V3.1 Holdout Decision",
        "",
        f"Runtime: {elapsed_s:.1f} s.",
        "",
        f"## `{decision['decision']}`",
        "",
        f"- Pooled confirmatory pass: **{decision['pooled_confirmatory_pass']}**",
        f"- Cross-region mean-direction consistency: **{decision['cross_region_direction_consistent']}**",
        f"- MAD HC clean rejection: {decision['mad_filter']['clean_hc_clean_reject_mean']:.4f}",
        f"- Staircase tolerance audit: {decision['staircase']['tol_1e4_nonworse']} cells within 1e-4.",
        "",
        "See `v31_decision.json` and `V3_1_HOLDOUT_REPORT.md` for metric-level values.",
        "",
    ])


def run_evaluation(protocol: Dict, max_cells: int = 0, out_dir: Optional[Path] = None) -> None:
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "saved_dems_for_plots"
    plot_dir.mkdir(exist_ok=True)
    dens_cfg = next(c for c in v21.DENSITY_CONFIGS if c["id"] == v20.FROZEN_DENSITY_ID)

    all_rows: List[Dict] = []
    mad_rows: List[Dict] = []
    rng_rows: List[Dict] = []
    weight_rows: List[Dict] = []
    parity: Dict = {"status": "not_run"}
    started = time.perf_counter()
    cell_count = 0

    tiles = [(t["stem"], Path(t["file"]), t["region"], t["site"]) for t in protocol["swiss_tiles"] + protocol["us_tiles"]]
    plot_stems = set([t["stem"] for t in protocol["swiss_tiles"][:2]] +
                     [t["stem"] for t in protocol["us_tiles"][:2]])

    def persist():
        write_csv(out_dir / "v31_cell_metrics.csv", all_rows)
        write_csv(out_dir / "v31_mad_filter_audit.csv", mad_rows)
        write_csv(out_dir / "v31_rng_audit.csv", rng_rows)
        write_csv(out_dir / "v31_solver_weight_audit.csv", weight_rows)

    for tile, path, region, site in tiles:
        z_gt, valid_mask, dx, _ = load_geotiff_or_npy_tile(path, max_size=256, npy_dx=2.0)
        for seed in SEEDS:
            obs10 = v30.sample_obs(z_gt, valid_mask, dx, seed, 0.10)
            obs00 = v30.sample_obs(z_gt, valid_mask, dx, seed, 0.00)
            clean10 = obs10["out_mask"] <= 0.5
            rng_rows.append({
                "region": region, "tile": tile, "seed": seed,
                "max_abs_m0_diff": float(np.max(np.abs(obs10["m0"] - obs00["m0"]))),
                "max_abs_mg_diff": float(np.max(np.abs(obs10["mg"] - obs00["mg"]))),
                "max_abs_gap_diff": float(np.max(np.abs(obs10["gap_mask"].astype(float) - obs00["gap_mask"].astype(float)))),
                "max_clean_z_diff_outside_outmask": float(np.max(np.abs(obs10["z_obs"][clean10] - obs00["z_obs"][clean10]))),
                "n_outliers_10pct": int(np.sum(obs10["out_mask"])),
            })

            for cond in CONDITIONS:
                if max_cells and cell_count >= max_cells:
                    persist()
                    print("[SMOKE STOP]", flush=True)
                    return
                cell_count += 1
                condition = cond["id"]
                print(f"[CELL {cell_count}] {region} {condition} {tile} seed={seed}", flush=True)

                obs = v30.sample_obs(z_gt, valid_mask, dx, seed, cond["outlier_frac"])
                z_init = build_robust_init(obs["z_obs"], obs["m0"])
                layers, signs = build_hc_masks(
                    z_gt, valid_mask, dx, obs["m0"], obs["out_mask"], obs["gap_mask"])
                hc = layers["all_high_curv"]
                dist_m = obs["dist_to_obs_m"]
                q = v20.grid_points(z_gt.shape, dx)
                phi_store: Dict[str, np.ndarray] = {}

                def add(method: str, phi, runtime: float, converged: bool = True, extra=None):
                    metrics, strata = v21.evaluate_row(
                        phi, z_gt, valid_mask, dx, obs, dist_m, layers, signs)
                    row = v21.metric_row(
                        condition=condition, tile=tile, seed=seed, method=method,
                        runtime=runtime, converged=converged, metrics=metrics,
                        strata=strata, extra=extra or {})
                    row["region"] = region
                    row["site"] = site
                    all_rows.append(row)
                    phi_store[method] = np.asarray(phi, dtype=np.float32)
                    return row

                ii, jj = v21.observation_indices(obs["m0"])
                pts = np.column_stack([jj.astype(np.float64) * dx, ii.astype(np.float64) * dx])
                vals = obs["z_obs"][ii, jj].astype(np.float64)
                reject, fstats = v21.local_plane_mad_mask(pts, vals)
                reject_grid = np.zeros(z_gt.shape, dtype=bool)
                reject_grid[ii[reject], jj[reject]] = True
                keep = ~reject

                mad_audit = v30.make_weight_audit_row(
                    condition=condition, tile=tile, seed=seed,
                    method="MAD_Prefilter_shared", obs=obs, hc=hc,
                    w0=None, wg=None, mad_stats=fstats, mad_reject_grid=reject_grid)
                mad_audit.update({"region": region, "site": site})
                mad_rows.append(mad_audit)

                obs_mad = {**obs, "m0": obs["m0"].copy(), "mg": obs["mg"].copy()}
                obs_mad["m0"][reject_grid] = 0.0
                obs_mad["mg"][reject_grid] = 0.0
                alpha_orig, _, _, rho_orig = v21.make_density_alpha_map(
                    obs["m0"], valid_mask, dens_cfg)
                alpha_mad, _, _, rho_mad = v21.make_density_alpha_map(
                    obs_mad["m0"], valid_mask, dens_cfg)

                # Deterministic classic/interpolation baselines.
                add(INIT, z_init, 0.0)

                t0 = time.perf_counter()
                add(TIN, v20.interpolate_tin(pts, vals, q, z_gt.shape, dx), time.perf_counter() - t0)
                t0 = time.perf_counter()
                add(IDW, v20.interpolate_idw(pts, vals, q, z_gt.shape, dx), time.perf_counter() - t0)
                t0 = time.perf_counter()
                add(TPS_U, v20.interpolate_tps(pts, vals, q, z_gt.shape, dx), time.perf_counter() - t0)
                t0 = time.perf_counter()
                add(TPS_R, v20.interpolate_tps(pts[keep], vals[keep], q, z_gt.shape, dx),
                    time.perf_counter() - t0, {"filter_n_rejected": int(np.sum(reject))})

                t0 = time.perf_counter()
                phi, kstats = v20.interpolate_ordinary_kriging(pts, vals, q, z_gt.shape, dx)
                add(OK_U, phi, time.perf_counter() - t0,
                    {f"krig_{k}": v for k, v in kstats.items() if isinstance(v, float)})
                t0 = time.perf_counter()
                phi, kstats_f = v20.interpolate_ordinary_kriging(pts[keep], vals[keep], q, z_gt.shape, dx)
                add(OK_R, phi, time.perf_counter() - t0,
                    {"filter_n_rejected": int(np.sum(reject)),
                     **{f"krig_{k}": v for k, v in kstats_f.items() if isinstance(v, float)}})

                # Original frozen variational arms.
                print(f"    {FROZEN}", flush=True)
                out = v30.solve_custom_tgv2(
                    obs, z_init, dx, alpha_orig, FROZEN,
                    v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET)
                conv = out["final_norm_primal_max"] <= v21.CONV_TOL and out["final_norm_aux_proxy"] <= v21.CONV_TOL
                add(FROZEN, out["phi"], out["runtime_s"], conv,
                    {"rho_bar": rho_orig, "norm_primal": out["final_norm_primal_max"],
                     "norm_aux": out["final_norm_aux_proxy"]})
                wr = v30.make_weight_audit_row(condition=condition, tile=tile, seed=seed,
                                               method=FROZEN, obs=obs, hc=hc,
                                               w0=out["w0"], wg=out["wg"])
                wr.update({"region": region})
                weight_rows.append(wr)

                print(f"    {TV1}", flush=True)
                out_tv, dt_tv = v21.solve_tv(obs, z_init, dx, v21.LAM_G)
                add(TV1, out_tv["phi"], dt_tv,
                    out_tv["final_norm_primal_max"] <= v21.CONV_TOL and out_tv["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"lam_g": v21.LAM_G, "norm_primal": out_tv["final_norm_primal_max"],
                     "norm_aux": out_tv["final_norm_aux_proxy"]})

                # Shared-MAD variational arms.
                print(f"    {MAD_TGV}", flush=True)
                out = v30.solve_custom_tgv2(
                    obs_mad, z_init, dx, alpha_mad, MAD_TGV,
                    v21.LAM_G, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET)
                conv = out["final_norm_primal_max"] <= v21.CONV_TOL and out["final_norm_aux_proxy"] <= v21.CONV_TOL
                add(MAD_TGV, out["phi"], out["runtime_s"], conv,
                    {"rho_bar": rho_mad, "filter_n_rejected": int(np.sum(reject)),
                     "norm_primal": out["final_norm_primal_max"], "norm_aux": out["final_norm_aux_proxy"]})
                wr = v30.make_weight_audit_row(condition=condition, tile=tile, seed=seed,
                                               method=MAD_TGV, obs=obs, hc=hc,
                                               w0=out["w0"], wg=out["wg"],
                                               mad_stats=fstats, mad_reject_grid=reject_grid)
                wr.update({"region": region})
                weight_rows.append(wr)

                print(f"    {MAD_TV1}", flush=True)
                out_mtv, dt_mtv = v21.solve_tv(obs_mad, z_init, dx, v21.LAM_G)
                add(MAD_TV1, out_mtv["phi"], dt_mtv,
                    out_mtv["final_norm_primal_max"] <= v21.CONV_TOL and out_mtv["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"filter_n_rejected": int(np.sum(reject)), "lam_g": v21.LAM_G,
                     "norm_primal": out_mtv["final_norm_primal_max"], "norm_aux": out_mtv["final_norm_aux_proxy"]})

                print(f"    {MAD_LAMG0}", flush=True)
                out_g0 = v30.solve_custom_tgv2(
                    obs_mad, z_init, dx, alpha_mad, FROZEN,
                    0.0, v21.ALPHA1, dens_cfg["alpha_max"], v21.IRLS_ROUNDS, v21.BUDGET)
                add(MAD_LAMG0, out_g0["phi"], out_g0["runtime_s"],
                    out_g0["final_norm_primal_max"] <= v21.CONV_TOL and out_g0["final_norm_aux_proxy"] <= v21.CONV_TOL,
                    {"lam_g": 0.0, "rho_bar": rho_mad, "filter_n_rejected": int(np.sum(reject)),
                     "norm_primal": out_g0["final_norm_primal_max"], "norm_aux": out_g0["final_norm_aux_proxy"]})

                # One-time kernel parity on the first executed corrupt cell.
                if parity.get("status") == "not_run" and condition == "corrupt_outlier10":
                    ref, ref_dt = v21.solve_density_tgv(
                        obs, z_init, dx, alpha_orig, dens_cfg["alpha_max"], v21.LAM_G)
                    diff = float(np.max(np.abs(np.asarray(ref["phi"], dtype=np.float64) -
                                               np.asarray(phi_store[FROZEN], dtype=np.float64))))
                    parity = {
                        "status": "ok" if diff <= 1e-6 else "fail",
                        "tile": tile, "seed": seed, "max_abs_phi_diff": diff,
                        "reference_runtime_s": ref_dt,
                    }
                    if diff > 1e-6:
                        raise RuntimeError(f"Frozen kernel parity failed on fresh holdout: {diff}")

                if (condition == "corrupt_outlier10" and seed == 42 and tile in plot_stems):
                    sdir = plot_dir / f"{region}_{tile}"
                    sdir.mkdir(parents=True, exist_ok=True)
                    np.save(sdir / "z_gt.npy", z_gt.astype(np.float32))
                    np.save(sdir / "valid_mask.npy", valid_mask)
                    np.save(sdir / "m0.npy", obs["m0"].astype(np.float32))
                    np.save(sdir / "gap_mask.npy", obs["gap_mask"])
                    np.save(sdir / "out_mask.npy", obs["out_mask"])
                    for m in PLOT_METHODS:
                        np.save(sdir / f"{m}.npy", phi_store[m])
                    (sdir / "plot_metadata.json").write_text(json.dumps({
                        "region": region, "site": site, "tile": tile, "seed": seed,
                        "condition": condition, "dx": dx, "shape": list(z_gt.shape),
                        "methods": PLOT_METHODS,
                    }, indent=2), encoding="utf-8")

            persist()

    elapsed = time.perf_counter() - started
    summary = build_summary(all_rows, protocol)
    tile_summary = build_tile_summary(all_rows)
    contrasts = build_contrasts(all_rows)
    stairs = staircase_audit(all_rows)
    decision = evaluate_holdout(all_rows, mad_rows, stairs)

    write_csv(out_dir / "v31_method_summary.csv", summary)
    write_csv(out_dir / "v31_tile_summary.csv", tile_summary)
    write_csv(out_dir / "v31_paired_contrasts.csv", contrasts)
    write_csv(out_dir / "v31_staircase_audit.csv", stairs)
    (out_dir / "v31_kernel_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    (out_dir / "v31_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "v31_run_audit.json").write_text(json.dumps({
        "elapsed_s": elapsed,
        "n_rows": len(all_rows),
        "n_cells_per_condition": protocol["n_cells_per_condition"],
        "plot_stems": sorted(plot_stems),
        "protocol_sha256": sha256_file(OUT_DIR / "v31_holdout_protocol.json"),
    }, indent=2), encoding="utf-8")

    report = build_report(protocol, summary, contrasts, tile_summary, mad_rows,
                          rng_rows, stairs, decision, parity, elapsed)
    (out_dir / "V3_1_HOLDOUT_REPORT.md").write_text(report, encoding="utf-8")
    (out_dir / "V3_1_HOLDOUT_DECISION.md").write_text(build_decision(decision, elapsed), encoding="utf-8")

    source_files = [
        Path(__file__),
        PROJECT_DIR / "paper_a_v3_0_dev_redescending.py",
        PROJECT_DIR / "paper_a_fairness_ablation_v2_1.py",
        PROJECT_DIR / "paper_a_classic_baselines_v2_0.py",
        PROJECT_DIR / "paper_a_blind_download_v2_2.py",
        PROJECT_DIR / "paper_a_external_usgs_download_v2_3.py",
        PROJECT_DIR / "paper_a_alpha_lam_sweep_v1_4.py",
        PROJECT_DIR / "paper_a_local_density_v1_6.py",
        PROJECT_DIR / "paper_a_dist_adaptive_v1_5.py",
        PROJECT_DIR / "hermite_tgv2_dist_adaptive_v1_5.py",
        SEALED_SRC / "natural_terrain_bench.py",
    ]
    (out_dir / "source_hashes.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in source_files if p.exists()}, indent=2),
        encoding="utf-8")
    print(f"[DONE] {out_dir / 'V3_1_HOLDOUT_REPORT.md'} elapsed={elapsed:.1f}s", flush=True)
    print(f"[DECISION] {decision['decision']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "run", "all"], nargs="?", default="prepare")
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.mode in {"prepare", "all"}:
        prepare_protocol()
    if args.mode in {"run", "all"}:
        protocol = load_protocol()
        run_evaluation(protocol, max_cells=args.max_cells, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
