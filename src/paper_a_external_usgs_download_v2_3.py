#!/usr/bin/env python3
"""Download five USGS 3DEP 1 m COG windows and average them to 2 m v2.3 tiles.

The script only performs deterministic data acquisition/quality control. It does
not run a solver or choose windows based on reconstruction performance.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import Window

OUT_DIR = Path(r"C:\Users\le966\Desktop\work\paper_a_external_usgs3dep")
ROSTER_PATH = OUT_DIR / "external_roster_v2_3.json"
API_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
DATASET = "Digital Elevation Model (DEM) 1 meter"
WINDOW_1M = 512
OUT_SIZE = 256

SITES = [
    {"site": "Appalachian_forested_ridge", "requested_lon": -82.28, "requested_lat": 35.76,
     "landform": "forested Appalachian ridge"},
    {"site": "Colorado_Rockies_valley", "requested_lon": -105.62, "requested_lat": 40.32,
     "landform": "Colorado Rockies valley"},
    {"site": "Oregon_Coast_Range_forest", "requested_lon": -123.62, "requested_lat": 44.54,
     "nominal_lon": -123.62, "nominal_lat": 44.52,
     "coordinate_adjustment": (
         "Nominal point was about 176 m south of available 1 m product coverage and the "
         "adjacent southern query returned no complete tile; moved 0.02 deg north within the "
         "same Oregon Coast Range forest landform."
     ),
     "landform": "steep Oregon Coast Range forest slope"},
    {"site": "Sierra_Nevada_slope", "requested_lon": -119.55, "requested_lat": 37.82,
     "landform": "Sierra Nevada mountain slope"},
    {"site": "Ozark_dissected_hills", "requested_lon": -93.35, "requested_lat": 35.95,
     "landform": "dissected Ozark forested hills"},
]

SEARCH_OFFSETS_M = [
    (0, 0),
    (250, 0), (-250, 0), (0, 250), (0, -250),
    (250, 250), (250, -250), (-250, 250), (-250, -250),
    (500, 0), (-500, 0), (0, 500), (0, -500),
    (500, 500), (500, -500), (-500, 500), (-500, -500),
    (750, 0), (-750, 0), (0, 750), (0, -750),
    (1000, 0), (-1000, 0), (0, 1000), (0, -1000),
    (1000, 1000), (1000, -1000), (-1000, 1000), (-1000, -1000),
    (1500, 0), (-1500, 0), (0, 1500), (0, -1500),
    (2000, 0), (-2000, 0), (0, 2000), (0, -2000),
    (3000, 0), (-3000, 0), (0, 3000), (0, -3000),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tnm_query(lon: float, lat: float, half_deg: float = 0.08) -> List[Dict]:
    params = {
        "datasets": DATASET,
        "bbox": f"{lon-half_deg},{lat-half_deg},{lon+half_deg},{lat+half_deg}",
        "prodFormats": "GeoTIFF",
        "outputFormat": "JSON",
        "max": 50,
    }
    r = requests.get(API_URL, params=params, timeout=60)
    r.raise_for_status()
    return (r.json() or {}).get("items", []) or []


def ordered_items(items: List[Dict], lon: float, lat: float) -> List[Dict]:
    """Exact-bbox products first, then nearest bbox centers.

    TNM can list multiple acquisitions for one tile; one product may contain a
    nodata hole while another acquisition is complete.
    """
    containing: List[Dict] = []
    other: List[Tuple[float, Dict]] = []
    for it in items:
        b = it.get("boundingBox") or {}
        try:
            inside = (float(b["minX"]) <= lon <= float(b["maxX"]) and
                      float(b["minY"]) <= lat <= float(b["maxY"]))
            cx = 0.5 * (float(b["minX"]) + float(b["maxX"]))
            cy = 0.5 * (float(b["minY"]) + float(b["maxY"]))
            dist = math.hypot(cx - lon, cy - lat)
        except Exception:
            inside, dist = False, float("inf")
        if inside:
            containing.append(it)
        else:
            other.append((dist, it))
    other.sort(key=lambda x: x[0])
    return containing + [it for _, it in other]


def terrain_stats(z: np.ndarray, dx: float) -> Dict[str, float]:
    zf = np.asarray(z, dtype=np.float64)
    gy, gx = np.gradient(zf, dx, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {
        "z_min": float(np.min(zf)),
        "z_max": float(np.max(zf)),
        "z_mean": float(np.mean(zf)),
        "relief_p95_p5_m": float(np.percentile(zf, 95) - np.percentile(zf, 5)),
        "slope_p50_deg": float(np.percentile(slope, 50)),
        "slope_p95_deg": float(np.percentile(slope, 95)),
        "slope_max_deg": float(np.max(slope)),
    }


def read_valid_window(
    ds: rasterio.DatasetReader, center_row: int, center_col: int
) -> Optional[Tuple[np.ndarray, Window, float]]:
    half = WINDOW_1M // 2
    r0 = int(round(center_row - half))
    c0 = int(round(center_col - half))
    if r0 < 0 or c0 < 0 or r0 + WINDOW_1M > ds.height or c0 + WINDOW_1M > ds.width:
        return None
    win = Window(c0, r0, WINDOW_1M, WINDOW_1M)
    raw = ds.read(1, window=win).astype(np.float64)
    mask = ds.read_masks(1, window=win)
    valid = np.isfinite(raw) & (mask > 0)
    if ds.nodata is not None and math.isfinite(float(ds.nodata)):
        valid &= raw != float(ds.nodata)
    if raw.shape != (WINDOW_1M, WINDOW_1M) or float(np.mean(valid)) != 1.0:
        return None
    return raw, win, 1.0


def average_2x2(raw1m: np.ndarray) -> np.ndarray:
    if raw1m.shape != (WINDOW_1M, WINDOW_1M):
        raise ValueError(raw1m.shape)
    return raw1m.reshape(OUT_SIZE, 2, OUT_SIZE, 2).mean(axis=(1, 3)).astype(np.float32)


def source_url(item: Dict) -> str:
    url = item.get("downloadURL") or ""
    if not url.lower().endswith((".tif", ".tiff")):
        urls = item.get("urls") or {}
        url = urls.get("TIFF") or urls.get("GeoTIFF") or url
    if not url:
        raise RuntimeError("No GeoTIFF download URL")
    return url


def acquire_for_item(item: Dict, lon: float, lat: float) -> Optional[Dict]:
    url = source_url(item)
    attempts: List[Dict] = []
    with rasterio.Env(GDAL_HTTP_TIMEOUT="60", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open("/vsicurl/" + url) as ds:
            if ds.crs is None or ds.crs.is_geographic:
                raise ValueError(f"Source CRS is not projected metric: {ds.crs}")
            units = str(ds.crs.linear_units)
            try:
                unit_factor = float(ds.crs.linear_units_factor[1])
            except Exception:
                unit_factor = 1.0
            if abs(unit_factor - 1.0) > 1e-4 or units.lower() not in {"metre", "meter", "m"}:
                raise ValueError(f"Source CRS units are not metres: {units}, factor={unit_factor}")
            dx, dy = abs(float(ds.transform.a)), abs(float(ds.transform.e))
            if not (0.9 <= dx <= 1.1 and 0.9 <= dy <= 1.1 and abs(dx - dy) < 1e-3):
                raise ValueError(f"Expected ~1 m square pixels, got dx={dx}, dy={dy}")

            transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
            req_x, req_y = transformer.transform(lon, lat)
            req_row, req_col = ds.index(req_x, req_y)
            half = WINDOW_1M // 2
            clamped_row = min(max(int(req_row), half), ds.height - half)
            clamped_col = min(max(int(req_col), half), ds.width - half)

            candidates: List[Tuple[str, int, int, float, float]] = [
                ("clamped_nearest_complete_window", clamped_row, clamped_col, float("nan"), float("nan"))
            ]
            seen = {(clamped_row, clamped_col)}
            for ox, oy in SEARCH_OFFSETS_M:
                x = req_x + ox
                y = req_y + oy
                row, col = ds.index(x, y)
                if (row, col) in seen:
                    continue
                seen.add((row, col))
                candidates.append(("projected_offset_search", int(row), int(col), x, y))

            selected = None
            for reason, row, col, opt_x, opt_y in candidates:
                found = read_valid_window(ds, row, col)
                attempts.append({
                    "candidate_reason": reason,
                    "center_row": int(row),
                    "center_col": int(col),
                    "offset_easting_m": None if not math.isfinite(opt_x) else opt_x - req_x,
                    "offset_northing_m": None if not math.isfinite(opt_y) else opt_y - req_y,
                    "success": found is not None,
                })
                if found is None:
                    continue
                raw, win, valid_frac = found
                center_x, center_y = ds.xy(row, col, offset="center")
                selected = {
                    "raw1m": raw,
                    "window": win,
                    "valid_frac": valid_frac,
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "center_row": int(row),
                    "center_col": int(col),
                    "offset_easting_m": float(center_x - req_x),
                    "offset_northing_m": float(center_y - req_y),
                    "candidate_reason": reason,
                }
                break

            if selected is None:
                return None

            z2 = average_2x2(selected["raw1m"])
            stats1 = terrain_stats(selected["raw1m"], 1.0)
            stats2 = terrain_stats(z2, 2.0)
            left, top = ds.transform * (selected["window"].col_off, selected["window"].row_off)
            out_transform = rasterio.Affine(2.0 * dx, 0.0, left, 0.0, -2.0 * dy, top)
            return {
                "url": url,
                "units": units,
                "unit_factor": unit_factor,
                "dx": dx,
                "dy": dy,
                "crs": ds.crs,
                "epsg": ds.crs.to_epsg(),
                "raster_shape": [ds.height, ds.width],
                "req_x": req_x,
                "req_y": req_y,
                "req_row": int(req_row),
                "req_col": int(req_col),
                "selected": selected,
                "z2": z2,
                "stats1": stats1,
                "stats2": stats2,
                "out_transform": out_transform,
                "attempts": attempts,
            }


def download_site(site_req: Dict, out_dir: Path) -> Dict:
    lon = float(site_req["requested_lon"])
    lat = float(site_req["requested_lat"])
    items = ordered_items(tnm_query(lon, lat), lon, lat)
    if not items:
        raise RuntimeError(f"TNM returned no items for {site_req['site']}")

    acquisition = None
    chosen_item = None
    item_log = []
    for idx, item in enumerate(items[:10]):
        title = item.get("title")
        try:
            acquisition = acquire_for_item(item, lon, lat)
        except Exception as exc:  # try alternate acquisition/product at same area
            item_log.append({"item_index": idx, "title": title, "url": item.get("downloadURL"),
                             "status": "open_or_validate_error", "error": f"{type(exc).__name__}: {exc}"})
            continue
        if acquisition is None:
            item_log.append({"item_index": idx, "title": title, "url": item.get("downloadURL"),
                             "status": "no_complete_512_window"})
            continue
        chosen_item = item
        item_log.append({"item_index": idx, "title": title, "url": acquisition["url"],
                         "status": "selected"})
        break

    if acquisition is None or chosen_item is None:
        raise RuntimeError(f"No valid complete 512x512 window for {site_req['site']}; log={item_log}")

    sel = acquisition["selected"]
    z2 = acquisition["z2"]
    epsg = acquisition["epsg"]
    stem = (
        f"usgs3dep_{site_req['site']}_epsg{epsg}_"
        f"x{int(round(sel['center_x']))}_y{int(round(sel['center_y']))}_2m"
    )
    out_path = out_dir / f"{stem}.tif"
    profile = {
        "driver": "GTiff", "height": OUT_SIZE, "width": OUT_SIZE, "count": 1,
        "dtype": "float32", "crs": acquisition["crs"], "transform": acquisition["out_transform"],
        "nodata": None, "compress": "deflate", "predictor": 2, "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(z2[None, :, :])

    return {
        "site": site_req["site"],
        "landform": site_req["landform"],
        "requested_lon": lon,
        "requested_lat": lat,
        "nominal_requested_lon": float(site_req.get("nominal_lon", lon)),
        "nominal_requested_lat": float(site_req.get("nominal_lat", lat)),
        "coordinate_adjustment": site_req.get("coordinate_adjustment", ""),
        "requested_projected_x_m": acquisition["req_x"],
        "requested_projected_y_m": acquisition["req_y"],
        "requested_source_row": acquisition["req_row"],
        "requested_source_col": acquisition["req_col"],
        "selection_reason": sel["candidate_reason"],
        "product_selection_log": item_log,
        "source_title": chosen_item.get("title"),
        "source_id": chosen_item.get("sourceId"),
        "source_url": acquisition["url"],
        "source_meta_url": chosen_item.get("metaUrl"),
        "source_publication_date": chosen_item.get("publicationDate"),
        "source_last_updated": chosen_item.get("lastUpdated"),
        "source_native_crs": str(acquisition["crs"]),
        "epsg": epsg,
        "linear_units": acquisition["units"],
        "linear_unit_factor": acquisition["unit_factor"],
        "source_dx_m": acquisition["dx"],
        "source_dy_m": acquisition["dy"],
        "source_raster_shape": acquisition["raster_shape"],
        "source_window_1m": {
            "col_off": int(sel["window"].col_off), "row_off": int(sel["window"].row_off),
            "width": WINDOW_1M, "height": WINDOW_1M,
        },
        "selected_center_x_m": sel["center_x"],
        "selected_center_y_m": sel["center_y"],
        "selected_center_row": sel["center_row"],
        "selected_center_col": sel["center_col"],
        "offset_from_requested_easting_m": sel["offset_easting_m"],
        "offset_from_requested_northing_m": sel["offset_northing_m"],
        "center_valid_frac_1m": sel["valid_frac"],
        "downsampling": "exact_nonoverlapping_2x2_block_mean",
        "dx": 2.0 * acquisition["dx"],
        "dy": 2.0 * acquisition["dy"],
        "shape": [OUT_SIZE, OUT_SIZE],
        "valid_frac": 1.0,
        "stats_1m": acquisition["stats1"],
        "relief_p95_p5_m": acquisition["stats2"]["relief_p95_p5_m"],
        "slope_p95_deg": acquisition["stats2"]["slope_p95_deg"],
        "stats_2m": acquisition["stats2"],
        "stem": stem,
        "file": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "window_search_attempts": acquisition["attempts"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tiles = []
    for req in SITES:
        print(f"[USGS] {req['site']}", flush=True)
        info = download_site(req, OUT_DIR)
        print(
            f"  -> {info['stem']} relief={info['relief_p95_p5_m']:.1f} m "
            f"slope95={info['slope_p95_deg']:.1f} deg "
            f"offset=({info['offset_from_requested_easting_m']:.0f},"
            f"{info['offset_from_requested_northing_m']:.0f}) m "
            f"sha={info['sha256'][:12]}",
            flush=True,
        )
        tiles.append(info)

    stems = [t["stem"] for t in tiles]
    if len(stems) != 5 or len(set(stems)) != 5:
        raise RuntimeError("Expected five unique external stems")
    roster = {
        "schema": "paper_a_external_usgs3dep_roster_v2_3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_api": API_URL,
        "dataset": DATASET,
        "access": "public unauthenticated USGS National Map TNM Access API + S3 COG range reads",
        "selection_policy": (
            "User-specified natural landform coordinates; complete valid center preferred. "
            "If outside source bounds or nodata, deterministically clamp/search projected windows "
            "and alternate TNM acquisitions. No reconstruction metric was used in selection."
        ),
        "land_cover_note": (
            "Coordinates were preselected as natural landforms. The DEM-only acquisition process "
            "does not claim an independent building/water mask; avoidance relies on preselected "
            "natural-region coordinates and complete bare-earth DEM coverage."
        ),
        "n_tiles": 5,
        "target_output": {"size": OUT_SIZE, "dx_m": 2.0, "dy_m": 2.0, "method": "2x2 mean"},
        "tiles": tiles,
    }
    ROSTER_PATH.write_text(json.dumps(roster, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {ROSTER_PATH}", flush=True)


if __name__ == "__main__":
    main()
