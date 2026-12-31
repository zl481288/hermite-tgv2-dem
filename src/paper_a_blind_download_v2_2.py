#!/usr/bin/env python3
"""Download and hard-validate Paper A v2.2 blind swissALTI3D tiles.

This script only writes to the new blind directory.  It never reads or writes
the sealed v1.2 directory and never writes into the dev data directory.

Selection is spatial and pre-registered from ten broad Swiss landform regions.
The five dev 1-km tile coordinates are excluded regardless of acquisition year,
which is stricter than exact-stem exclusion.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

PROJECT_DIR = Path(r"C:\Users\le966\Doubao\chats\2026-12-30\new-chat-10")
SEALED_SRC = Path(r"C:\Users\le966\Desktop\work\1224\DEM_NaturalTerrain_TGV2_GoNoGo_v1_2")
BLIND_DIR = Path(r"C:\Users\le966\Desktop\work\paper_a_blind_tiles")
ROSTER_PATH = BLIND_DIR / "blind_roster_v2_2.json"
API_ITEMS = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"

sys.path.insert(0, str(SEALED_SRC))
from natural_terrain_bench import load_geotiff_or_npy_tile  # noqa: E402

DEV_STEMS = [
    "swissalti3d_2022_2648-1183_2_2056_5728",
    "swissalti3d_2022_2653-1184_2_2056_5728",
    "swissalti3d_2025_2642-1181_2_2056_5728",
    "swissalti3d_2025_2643-1179_2_2056_5728",
    "swissalti3d_2025_2646-1174_2_2056_5728",
]
DEV_SPATIAL_KEYS = {re.search(r"_(\d{4}-\d{4})_", s).group(1) for s in DEV_STEMS}

# Coordinates are broad landform-region search centres (WGS84), not selected
# result tiles.  They intentionally avoid the Brienz/Interlaken development belt.
SITES = [
    {"site": "Zermatt_alpine_ridge", "lat": 46.0207, "lon": 7.7491},
    {"site": "Upper_Engadin_high_valley", "lat": 46.4978, "lon": 9.8386},
    {"site": "Verzasca_steep_valley", "lat": 46.2586, "lon": 8.8406},
    {"site": "Creux_du_Van_Jura_ridge", "lat": 46.9336, "lon": 6.7236},
    {"site": "Alpstein_limestone_ridge", "lat": 47.2478, "lon": 9.4269},
    {"site": "Emmental_forealpine_hills", "lat": 46.9508, "lon": 7.7489},
    {"site": "Gotthard_alpine_pass", "lat": 46.6556, "lon": 8.5614},
    {"site": "Glarus_steep_alpine_valley", "lat": 47.0404, "lon": 9.0679},
    {"site": "Diablerets_alpine_massif", "lat": 46.3536, "lon": 7.1586},
    {"site": "Toggenburg_forealpine_hills", "lat": 47.2047, "lon": 9.1028},
]

ASSET_RE = re.compile(r"(swissalti3d_(\d{4})_(\d{4}-\d{4})_2_2056_5728\.tif)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def point_feature_distance(feature: Dict, lon: float, lat: float) -> float:
    bbox = feature.get("bbox")
    if bbox and len(bbox) == 4:
        cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
        cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
    else:
        coords = feature.get("geometry", {}).get("coordinates", [[[]]])[0]
        cx = float(np.mean([p[0] for p in coords]))
        cy = float(np.mean([p[1] for p in coords]))
    return math.hypot(cx - lon, cy - lat)


def query_candidates(lon: float, lat: float, radius_deg: float) -> List[Dict]:
    bbox = (
        f"{lon - radius_deg:.6f},{lat - radius_deg:.6f},"
        f"{lon + radius_deg:.6f},{lat + radius_deg:.6f}"
    )
    r = requests.get(API_ITEMS, params={"bbox": bbox, "limit": 200}, timeout=60)
    r.raise_for_status()
    features = r.json().get("features", [])

    latest: Dict[str, Tuple[Dict, str, str, int]] = {}
    for feature in features:
        for asset_key, asset in feature.get("assets", {}).items():
            m = ASSET_RE.search(asset_key)
            if not m:
                continue
            filename, year, spatial = m.group(1), int(m.group(2)), m.group(3)
            href = asset.get("href")
            if not href:
                continue
            old = latest.get(spatial)
            if old is None or year > old[3]:
                latest[spatial] = (feature, filename, href, year)

    candidates = []
    for spatial, (feature, filename, href, year) in latest.items():
        if spatial in DEV_SPATIAL_KEYS:
            continue
        candidates.append({
            "spatial_key": spatial,
            "year": year,
            "stem": filename[:-4],
            "filename": filename,
            "href": href,
            "distance": point_feature_distance(feature, lon, lat),
            "bbox": feature.get("bbox"),
        })
    candidates.sort(key=lambda c: (c["distance"], -c["year"]))
    return candidates


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)


def validate_tile(path: Path) -> Tuple[bool, Dict, Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        import rasterio  # local import; loader performs strict checks

        with rasterio.open(path) as src:
            epsg = src.crs.to_epsg() if src.crs is not None else None
            if epsg != 2056:
                return False, {"reason": f"EPSG={epsg}"}, None, None
            if abs(abs(float(src.transform.a)) - 2.0) > 1e-6:
                return False, {"reason": f"dx={src.transform.a}"}, None, None
            if abs(abs(float(src.transform.e)) - 2.0) > 1e-6:
                return False, {"reason": f"dy={src.transform.e}"}, None, None
            source_shape = [src.height, src.width]

        z, valid, dx, meta = load_geotiff_or_npy_tile(path, max_size=256, npy_dx=2.0)
        if dx != 2.0 or z.shape != (256, 256):
            return False, {"reason": f"dx/shape {dx}/{z.shape}", **meta}, None, None
        if float(np.mean(valid)) != 1.0:
            return False, {"reason": "center_valid_frac<1", **meta}, None, None

        gy, gx = np.gradient(z, dx)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        relief = float(np.percentile(z, 95) - np.percentile(z, 5))
        stats = {
            **meta,
            "epsg": epsg,
            "source_shape": source_shape,
            "center_shape": list(z.shape),
            "center_valid_frac": float(np.mean(valid)),
            "elevation_min_m": float(np.min(z)),
            "elevation_max_m": float(np.max(z)),
            "relief_p95_p5_m": relief,
            "slope_p95_deg": float(np.percentile(slope, 95)),
        }
        return True, stats, z, valid
    except Exception as exc:  # validation failure is a candidate rejection, not fatal
        return False, {"reason": repr(exc)}, None, None


def main() -> None:
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    existing_stems = {p.stem for p in BLIND_DIR.glob("*.tif")}
    used_spatial = {
        m.group(1) for s in existing_stems
        if (m := re.search(r"_(\d{4}-\d{4})_", s))
    }
    roster: List[Dict] = []
    failures: List[Dict] = []
    all_attempts: List[Dict] = []

    for site in SITES:
        accepted = None
        for radius in (0.012, 0.020, 0.032, 0.050):
            try:
                candidates = query_candidates(site["lon"], site["lat"], radius)
            except Exception as exc:
                failures.append({"site": site["site"], "radius": radius, "stage": "stac", "error": repr(exc)})
                continue

            for cand in candidates:
                if cand["spatial_key"] in used_spatial:
                    continue
                dest = BLIND_DIR / cand["filename"]
                if not dest.exists():
                    print(f"[DOWNLOAD] {site['site']} r={radius:.3f} {cand['filename']}", flush=True)
                    try:
                        download_file(cand["href"], dest)
                    except Exception as exc:
                        failures.append({"site": site["site"], "candidate": cand["stem"], "stage": "download", "error": repr(exc)})
                        if dest.exists():
                            dest.unlink()
                        continue
                else:
                    print(f"[CACHED] {dest.name}", flush=True)

                ok, stats, _, _ = validate_tile(dest)
                all_attempts.append({
                    "site": site["site"],
                    "stem": cand["stem"], "spatial_key": cand["spatial_key"],
                    "radius_deg": radius, "ok": ok, "validation": stats,
                })
                if not ok:
                    print(f"[REJECT] {cand['stem']}: {stats.get('reason')}", flush=True)
                    # Keep invalid download out of the formal tile directory.
                    reject_dir = BLIND_DIR / ".invalid_candidates"
                    reject_dir.mkdir(exist_ok=True)
                    try:
                        dest.rename(reject_dir / dest.name)
                    except Exception:
                        pass
                    continue

                accepted = {
                    "site": site["site"],
                    "requested_center_wgs84": [site["lon"], site["lat"]],
                    "search_radius_deg": radius,
                    "stem": cand["stem"],
                    "spatial_key": cand["spatial_key"],
                    "acquisition_year": cand["year"],
                    "file": str(dest),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "stac_href": cand["href"],
                    "stac_bbox_wgs84": cand["bbox"],
                    **stats,
                }
                used_spatial.add(cand["spatial_key"])
                break
            if accepted is not None:
                break

        if accepted is None:
            raise RuntimeError(f"No valid blind tile found for {site['site']}; failures={failures[-5:]}; attempts={all_attempts[-5:]}")
        roster.append(accepted)
        print(f"[ACCEPT] {accepted['site']} -> {accepted['stem']} relief={accepted['relief_p95_p5_m']:.1f} m", flush=True)

    stems = [r["stem"] for r in roster]
    if len(stems) != 10 or len(set(stems)) != 10:
        raise RuntimeError("Roster must contain exactly 10 unique stems")
    overlap_exact = sorted(set(stems) & set(DEV_STEMS))
    overlap_spatial = sorted({r["spatial_key"] for r in roster} & DEV_SPATIAL_KEYS)
    if overlap_exact or overlap_spatial:
        raise RuntimeError(f"Dev overlap exact={overlap_exact} spatial={overlap_spatial}")

    # Highest robust relief first for offline plot export selection.
    ranked = sorted(roster, key=lambda r: r["relief_p95_p5_m"], reverse=True)
    payload = {
        "schema": "paper_a_blind_roster_v2_2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "swisstopo public STAC ch.swisstopo.swissalti3d",
        "selection_rule": "one latest valid 2m EPSG:2056 256x256-center-crop tile per dispersed site; dev spatial keys excluded; nearest valid replacement within expanding radius",
        "dev_stems_excluded": DEV_STEMS,
        "dev_spatial_keys_excluded": sorted(DEV_SPATIAL_KEYS),
        "overlap_exact_stems": overlap_exact,
        "overlap_spatial_keys": overlap_spatial,
        "n_tiles": len(roster),
        "plot_top3_relief_stems": [r["stem"] for r in ranked[:3]],
        "tiles": roster,
        "validation_attempts": all_attempts,
        "download_failures": failures,
    }
    ROSTER_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {ROSTER_PATH}", flush=True)


if __name__ == "__main__":
    main()
