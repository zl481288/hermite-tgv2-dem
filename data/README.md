# Data directory

Raw DEM tiles are **not** stored in this Git repository.

## Historical exclusion rosters

`historical_rosters/` contains the small v2.2 and v2.3 tile metadata rosters used
by the v3.1 holdout code to exclude development, blind-evaluation, and external
USGS windows. These JSON files contain acquisition metadata, spatial identifiers,
source references, and bounding boxes; they do not contain raster DEM arrays.

## v3.1 raw tiles for exact recomputation

The locked v3.1 protocol in
`../results/v3.1_locked/v31_holdout_protocol.json` records:

- the 15 selected Swiss/US tile identities and source metadata;
- file sizes and SHA-256 hashes;
- coordinate reference systems, transforms, and output windows;
- seeds, corruption conditions, margins, and statistical rules.

For an exact benchmark rerun, obtain the 15 source GeoTIFFs described by that
protocol and place them in one local directory, for example:

```text
data/v3.1_tiles/
```

Then pass that directory to `run_v31.py run --tile-root`. The launcher remaps only
the directory prefix; the original runner still verifies every file size and
SHA-256 hash before opening the holdout.

## Data sources

- Swiss digital elevation model: **swissALTI3D**, Federal Office of Topography
  swisstopo, accessed through the public geo.admin.ch STAC API.
- United States elevation data: **USGS 3D Elevation Program (3DEP)** 1 m DEM
  products, accessed through The National Map services.

Source-data licensing and attribution terms remain with the original data
providers and are separate from this repository's MIT code license.
