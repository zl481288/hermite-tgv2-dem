#!/usr/bin/env python3
"""Portable command-line launcher for the sealed Paper A v3.1 workflow.

The scientific modules under ``src/`` retain their original constants and
algorithm code.  This launcher only redirects filesystem locations to this
repository and optionally remaps a locked protocol to a local tile directory.

Examples
--------
Download/validate a fresh set of holdout tiles:

    python run_v31.py prepare \\
        --data-root data/v3.1_tiles \\
        --output-dir results/v3.1_prepared

Run a newly prepared protocol:

    python run_v31.py run \\
        --protocol results/v3.1_prepared/v31_holdout_protocol.json \\
        --tile-root data/v3.1_tiles \\
        --output-dir results/v3.1_run

Re-run against the locked protocol and the original 15 GeoTIFF tiles:

    python run_v31.py run \\
        --protocol results/v3.1_locked/v31_holdout_protocol.json \\
        --tile-root /path/to/paper_a_v3_1_fresh_holdout_tiles \\
        --output-dir results/v3.1_run
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import paper_a_v3_1_fresh_holdout as v31  # noqa: E402

HISTORICAL_DIR = ROOT / "data" / "historical_rosters"
DEFAULT_DATA_ROOT = ROOT / "data" / "v3.1_tiles"
DEFAULT_PREPARED_DIR = ROOT / "results" / "v3.1_prepared"
DEFAULT_RUN_DIR = ROOT / "results" / "v3.1_run"
LOCKED_PROTOCOL = ROOT / "results" / "v3.1_locked" / "v31_holdout_protocol.json"


def configure(data_root: Path, output_dir: Path) -> None:
    """Point the original v3.1 module at repository-local paths."""
    data_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    v31.PROJECT_DIR = SRC
    v31.SEALED_SRC = SRC
    v31.HOLDOUT_TILE_DIR = data_root
    v31.OUT_DIR = output_dir
    v31.V22_ROSTER = HISTORICAL_DIR / "blind_roster_v2_2.json"
    v31.V23_ROSTER = HISTORICAL_DIR / "external_roster_v2_3.json"


def install_protocol(
    protocol_path: Path,
    output_dir: Path,
    tile_root: Path | None,
) -> Path:
    """Copy the selected protocol into the run directory and remap tile paths.

    Tile SHA-256 validation is still performed by the original
    :func:`v31.load_protocol`; this function only changes directory prefixes.
    """
    protocol_path = protocol_path.resolve()
    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol not found: {protocol_path}")

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    if tile_root is not None:
        tile_root = tile_root.expanduser().resolve()
        for tile in protocol.get("swiss_tiles", []) + protocol.get("us_tiles", []):
            original_name = Path(str(tile["file"])).name
            candidate = tile_root / original_name
            if candidate.exists():
                tile["file"] = str(candidate)
            else:
                print(f"[WARN] Tile not found under {tile_root}: {original_name}",
                      file=sys.stderr)

    output_dir.mkdir(parents=True, exist_ok=True)
    installed = output_dir / "v31_holdout_protocol.json"
    installed.write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return installed


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper A v3.1 reproducibility launcher")
    sub = parser.add_subparsers(dest="mode", required=True)

    prepare = sub.add_parser("prepare", help="download and validate fresh holdout tiles")
    prepare.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    prepare.add_argument("--output-dir", type=Path, default=DEFAULT_PREPARED_DIR)

    run = sub.add_parser("run", help="run the locked benchmark")
    run.add_argument("--protocol", type=Path, default=LOCKED_PROTOCOL)
    run.add_argument("--tile-root", type=Path, default=None,
                     help="directory containing the 15 protocol GeoTIFF files")
    run.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR)
    run.add_argument("--max-cells", type=int, default=0,
                     help="optional smoke-test limit; 0 means all cells")

    args = parser.parse_args()

    if args.mode == "prepare":
        configure(args.data_root.resolve(), args.output_dir.resolve())
        v31.prepare_protocol()
        return

    output_dir = args.output_dir.resolve()
    configure(DEFAULT_DATA_ROOT, output_dir)
    installed_protocol = install_protocol(
        args.protocol,
        output_dir,
        args.tile_root.resolve() if args.tile_root else None,
    )
    v31.OUT_DIR = output_dir
    protocol = v31.load_protocol()
    v31.run_evaluation(
        protocol,
        max_cells=args.max_cells,
        out_dir=output_dir,
    )
    print(f"[DONE] Results written to {output_dir}", flush=True)
    print(f"[PROTOCOL] {installed_protocol}", flush=True)


if __name__ == "__main__":
    main()
