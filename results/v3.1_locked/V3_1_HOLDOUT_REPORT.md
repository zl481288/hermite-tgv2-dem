# V3.1 Fresh-Holdout Terminal Evaluation Report

**ONE-TIME FRESH HOLDOUT.** 10 unseen Swiss tiles and 5 unseen USGS 3DEP regions; seeds 42/43; corrupt 10% and clean 0% conditions. Historical Dev/v2.2/v2.3 tiles were excluded by stem, Swiss 1-km grid key and same-projection US output-window overlap.

## 1. Protocol integrity

- Swiss tiles: 10; US tiles: 5; 30 cells/method/condition.
- Exact stem overlap: `[]`; Swiss spatial overlap: `[]`; US bbox overlap: `[]`.
- Frozen-kernel first-cell parity max phi diff: `0.000e+00`.
- Total solver runtime: 1500.2 s.

## 2. Holdout tiles

| region | site | stem | relief p95-p5 m | slope p95 deg |
|---|---|---|---:|---:|
| Switzerland | Jungfrau_Lauterbrunnen_alpine | `swissalti3d_2025_2635-1159_2_2056_5728` | 437.4 | 66.4 |
| Switzerland | Val_d_Anniviers_alpine_valley | `swissalti3d_2024_2610-1114_2_2056_5728` | 230.4 | 43.9 |
| Switzerland | Vallee_de_Joux_Jura_valley | `swissalti3d_2021_2508-1162_2_2056_5728` | 17.7 | 13.6 |
| Switzerland | Napf_forealpine_dissected_hills | `swissalti3d_2022_2638-1207_2_2056_5728` | 144.2 | 45.2 |
| Switzerland | Gruyere_Pays_dEnhaut_foothills | `swissalti3d_2021_2573-1144_2_2056_5728` | 130.2 | 43.5 |
| Switzerland | Rheinwald_alpine_pass_region | `swissalti3d_2023_2735-1153_2_2056_5728` | 164.2 | 49.6 |
| Switzerland | Davos_alpine_basin | `swissalti3d_2023_2784-1186_2_2056_5728` | 110.2 | 38.7 |
| Switzerland | Val_Mustair_eastern_alpine_valley | `swissalti3d_2023_2822-1168_2_2056_5728` | 230.4 | 40.0 |
| Switzerland | Chasseral_Jura_crest | `swissalti3d_2025_2570-1219_2_2056_5728` | 139.5 | 23.0 |
| Switzerland | Entlebuch_forealpine_hills | `swissalti3d_2022_2650-1200_2_2056_5728` | 135.6 | 39.9 |
| United_States | White_Mountains_New_Hampshire | `usgs3dep_White_Mountains_New_Hampshire_epsg26919_x315971_y4887773_2m` | 220.5 | 39.8 |
| United_States | Gallatin_Range_Northern_Rockies_MT | `usgs3dep_Gallatin_Range_Northern_Rockies_MT_epsg26912_x495090_y5032943_2m` | 111.9 | 34.3 |
| United_States | Cascades_Kittitas_Washington | `usgs3dep_Cascades_Kittitas_Washington_epsg26910_x619242_y5249716_2m` | 31.6 | 20.1 |
| United_States | Wasatch_Range_Utah | `usgs3dep_Wasatch_Range_Utah_epsg26912_x447504_y4488990_2m` | 265.7 | 51.1 |
| United_States | Allegheny_Plateau_Pennsylvania | `usgs3dep_Allegheny_Plateau_Pennsylvania_epsg26917_x716883_y4458625_2m` | 115.7 | 24.6 |

## 3. RNG/common-mask audit

- max m0/mg/gap differences: 0.000e+00/0.000e+00/0.000e+00.
- max clean z difference outside injected mask: 0.000e+00.

## 4. Method summary — corrupt_outlier10 (ALL pooled cells)

| method | conv | runtime s | Elev p95 | Slope | D8 | Gap p95 | HC MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAD_Prefilter_TGV | 30/30 | 3.685 | 0.5566 | 2.2853 | 75.746 | 2.1282 | 0.5665 |
| Frozen_Huber_L2g | 30/30 | 3.692 | 0.8848 | 3.5128 | 70.182 | 2.1676 | 0.5936 |
| MAD_Prefilter_TV1 | 30/30 | 1.438 | 0.7254 | 2.8697 | 71.410 | 2.2646 | 0.5525 |
| TV1_ValHuber | 30/30 | 1.449 | 1.0622 | 4.1694 | 65.577 | 2.3019 | 0.5815 |
| MAD_Prefilter_TGV_lam_g0 | 30/30 | 3.622 | 0.7329 | 2.7043 | 72.522 | 2.1733 | 0.7094 |
| TPS_RobustMAD_k32 | 30/30 | 2.394 | 0.9591 | 3.3376 | 67.937 | 2.3474 | 0.7084 |
| OK_RobustMAD_k24 | 30/30 | 2.394 | 0.8573 | 2.9511 | 70.415 | 2.6291 | 0.7574 |
| TPS_k32_smooth | 30/30 | 2.324 | 1.7534 | 6.0261 | 56.028 | 3.1745 | 0.7974 |
| OrdinaryKriging_k24_exp | 30/30 | 2.436 | 1.3566 | 4.6021 | 61.187 | 2.7001 | 0.7978 |
| TIN_Linear | 30/30 | 0.550 | 1.5568 | 5.2512 | 60.046 | 2.6324 | 0.8332 |
| IDW_k16_p2 | 30/30 | 0.136 | 1.5453 | 5.7291 | 52.606 | 4.5576 | 1.0770 |
| Robust_Init | 30/30 | 0.000 | 1.1620 | 4.1882 | 62.983 | 2.5652 | 0.8371 |

## 4. Method summary — clean_outlier00 (ALL pooled cells)

| method | conv | runtime s | Elev p95 | Slope | D8 | Gap p95 | HC MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAD_Prefilter_TGV | 30/30 | 3.573 | 0.3737 | 1.7632 | 78.383 | 2.0453 | 0.5083 |
| Frozen_Huber_L2g | 30/30 | 3.639 | 0.3699 | 1.7550 | 78.421 | 2.0435 | 0.5032 |
| MAD_Prefilter_TV1 | 30/30 | 1.397 | 0.4938 | 2.1688 | 74.497 | 2.1607 | 0.4878 |
| TV1_ValHuber | 30/30 | 1.366 | 0.4906 | 2.1626 | 74.541 | 2.1589 | 0.4827 |
| MAD_Prefilter_TGV_lam_g0 | 30/30 | 3.503 | 0.4833 | 2.0895 | 75.727 | 2.0847 | 0.6421 |
| TPS_RobustMAD_k32 | 30/30 | 2.457 | 0.5002 | 2.2898 | 73.263 | 1.6473 | 0.5977 |
| OK_RobustMAD_k24 | 30/30 | 2.421 | 0.5591 | 2.3018 | 74.116 | 2.5644 | 0.6935 |
| TPS_k32_smooth | 30/30 | 2.290 | 0.4972 | 2.2825 | 73.286 | 1.5446 | 0.5911 |
| OrdinaryKriging_k24_exp | 30/30 | 2.549 | 0.5525 | 2.2894 | 74.175 | 2.5357 | 0.6844 |
| TIN_Linear | 30/30 | 0.564 | 0.5488 | 2.4118 | 71.335 | 2.2713 | 0.6944 |
| IDW_k16_p2 | 30/30 | 0.134 | 1.1216 | 4.2628 | 59.284 | 4.5259 | 0.9996 |
| Robust_Init | 30/30 | 0.000 | 0.5655 | 2.3861 | 72.773 | 2.2590 | 0.7450 |

## 5. MAD prefilter audit

| condition | recall | precision | clean false reject | HC clean reject |
|---|---:|---:|---:|---:|
| corrupt_outlier10 | 0.6487 | 0.9819 | 0.00111 | 0.00599 |
| clean_outlier00 | 0.0000 | 0.0000 | 0.00187 | 0.01080 |

## 6. Primary paired contrasts: MAD_Prefilter_TGV minus Frozen

| region | metric | mean Δ | median Δ | cell wins | tile-mean wins |
|---|---|---:|---:|---:|---:|
| ALL | slope_mae | -1.2275 | -1.1274 | 30/30 | 15/15 |
| ALL | d8_local_flow_match | +5.5641 | +5.5222 | 30/30 | 15/15 |
| ALL | elev_p95 | -0.3281 | -0.3326 | 30/30 | 15/15 |
| Switzerland | slope_mae | -1.1413 | -1.0772 | 20/20 | 10/10 |
| Switzerland | d8_local_flow_match | +5.0091 | +5.1669 | 20/20 | 10/10 |
| Switzerland | elev_p95 | -0.3015 | -0.3193 | 20/20 | 10/10 |
| United_States | slope_mae | -1.4001 | -1.4837 | 10/10 | 5/5 |
| United_States | d8_local_flow_match | +6.6741 | +5.5738 | 10/10 | 5/5 |
| United_States | elev_p95 | -0.3814 | -0.3642 | 10/10 | 5/5 |

## 7. Comparator contrasts (corrupt, ALL)

| reference | metric | mean Δ | median Δ | cell wins | tile wins |
|---|---|---:|---:|---:|---:|
| MAD_Prefilter_TV1 | slope_mae | -0.5844 | -0.5886 | 30/30 | 15/15 |
| MAD_Prefilter_TV1 | d8_local_flow_match | +4.3363 | +3.8609 | 30/30 | 15/15 |
| MAD_Prefilter_TV1 | elev_p95 | -0.1687 | -0.1652 | 30/30 | 15/15 |
| MAD_Prefilter_TV1 | gap_p95 | -0.1364 | -0.1225 | 24/30 | 14/15 |
| MAD_Prefilter_TV1 | ridge_valley_mae | +0.0140 | -0.0472 | 26/30 | 13/15 |
| TPS_RobustMAD_k32 | slope_mae | -1.0523 | -0.9482 | 30/30 | 15/15 |
| TPS_RobustMAD_k32 | d8_local_flow_match | +7.8090 | +7.6657 | 30/30 | 15/15 |
| TPS_RobustMAD_k32 | elev_p95 | -0.4025 | -0.3958 | 30/30 | 15/15 |
| TPS_RobustMAD_k32 | gap_p95 | -0.2191 | -0.3929 | 20/30 | 11/15 |
| TPS_RobustMAD_k32 | ridge_valley_mae | -0.1420 | -0.0970 | 30/30 | 15/15 |
| OK_RobustMAD_k24 | slope_mae | -0.6658 | -0.6598 | 30/30 | 15/15 |
| OK_RobustMAD_k24 | d8_local_flow_match | +5.3312 | +5.0816 | 30/30 | 15/15 |
| OK_RobustMAD_k24 | elev_p95 | -0.3007 | -0.3076 | 30/30 | 15/15 |
| OK_RobustMAD_k24 | gap_p95 | -0.5009 | -0.7986 | 27/30 | 13/15 |
| OK_RobustMAD_k24 | ridge_valley_mae | -0.1909 | -0.1187 | 30/30 | 15/15 |

## 8. Locked decision diagnostics

**Decision: `NO_CONFIRMATORY_GO`**

```json
{
  "reference": "Frozen_Huber_L2g",
  "candidate": "MAD_Prefilter_TGV",
  "win_fractions": 0.8,
  "margins": {
    "elev_p95_m": 0.02,
    "slope_mae_deg": 0.1,
    "d8_pp": 0.5,
    "gap_p95_m": 0.05,
    "ridge_valley_mae_m": 0.02,
    "staircase": 0.0001,
    "hc_clean_reject_max": 0.05
  },
  "primary_corrupt": {
    "slope_mae": {
      "condition": "corrupt_outlier10",
      "region": "ALL",
      "method_a": "MAD_Prefilter_TGV",
      "method_b": "Frozen_Huber_L2g",
      "metric": "slope_mae",
      "n_cells": 30,
      "n_tiles": 15,
      "a_cell_mean": 2.2852875684351246,
      "b_cell_mean": 3.512829563706551,
      "delta_mean": -1.2275419952714266,
      "delta_median": -1.127388769580817,
      "cell_favorable": 30,
      "cell_favorable_frac": 1.0,
      "tile_delta_mean": -1.2275419952714266,
      "tile_delta_median": -1.127388769580817,
      "tile_favorable": 15,
      "tile_favorable_frac": 1.0,
      "pass_pooled_replication_rule": true
    },
    "d8_local_flow_match": {
      "condition": "corrupt_outlier10",
      "region": "ALL",
      "method_a": "MAD_Prefilter_TGV",
      "method_b": "Frozen_Huber_L2g",
      "metric": "d8_local_flow_match",
      "n_cells": 30,
      "n_tiles": 15,
      "a_cell_mean": 75.74630816220231,
      "b_cell_mean": 70.18223032520058,
      "delta_mean": 5.564077837001747,
      "delta_median": 5.522191528838761,
      "cell_favorable": 30,
      "cell_favorable_frac": 1.0,
      "tile_delta_mean": 5.564077837001747,
      "tile_delta_median": 5.524097757818346,
      "tile_favorable": 15,
      "tile_favorable_frac": 1.0,
      "pass_pooled_replication_rule": true
    },
    "elev_p95": {
      "condition": "corrupt_outlier10",
      "region": "ALL",
      "method_a": "MAD_Prefilter_TGV",
      "method_b": "Frozen_Huber_L2g",
      "metric": "elev_p95",
      "n_cells": 30,
      "n_tiles": 15,
      "a_cell_mean": 0.5566255187988279,
      "b_cell_mean": 0.8847702026367187,
      "delta_mean": -0.3281446838378905,
      "delta_median": -0.33258361816406223,
      "cell_favorable": 30,
      "cell_favorable_frac": 1.0,
      "tile_delta_mean": -0.3281446838378905,
      "tile_delta_median": -0.33636474609375,
      "tile_favorable": 15,
      "tile_favorable_frac": 1.0,
      "pass_pooled_replication_rule": true
    }
  },
  "clean_noninferiority": {
    "elev_p95": {
      "mean_delta": 0.0037592569986979315,
      "margin": 0.02,
      "cells_within_margin": "30/30",
      "cell_frac_within_margin": 1.0,
      "pass": true
    },
    "slope_mae": {
      "mean_delta": 0.008219605526056991,
      "margin": 0.1,
      "cells_within_margin": "30/30",
      "cell_frac_within_margin": 1.0,
      "pass": true
    },
    "d8_local_flow_match": {
      "mean_delta": -0.03806332975063972,
      "margin": 0.5,
      "cells_within_margin": "30/30",
      "cell_frac_within_margin": 1.0,
      "pass": true
    },
    "gap_p95": {
      "mean_delta": 0.0018391927083334333,
      "margin": 0.05,
      "cells_within_margin": "30/30",
      "cell_frac_within_margin": 1.0,
      "pass": true
    },
    "ridge_valley_mae": {
      "mean_delta": 0.0050672886987811,
      "margin": 0.02,
      "cells_within_margin": "29/30",
      "cell_frac_within_margin": 0.9666666666666667,
      "pass": true
    }
  },
  "regional_direction": {
    "slope_mae": {
      "Switzerland_mean_delta": -1.1412776629556702,
      "Switzerland_tile_favorable": "10/10",
      "United_States_mean_delta": -1.4000706599029389,
      "United_States_tile_favorable": "5/5",
      "both_regions_mean_favorable": true
    },
    "d8_local_flow_match": {
      "Switzerland_mean_delta": 5.009074906065385,
      "Switzerland_tile_favorable": "10/10",
      "United_States_mean_delta": 6.674083698874469,
      "United_States_tile_favorable": "5/5",
      "both_regions_mean_favorable": true
    },
    "elev_p95": {
      "Switzerland_mean_delta": -0.3015205383300781,
      "Switzerland_tile_favorable": "10/10",
      "United_States_mean_delta": -0.3813929748535154,
      "United_States_tile_favorable": "5/5",
      "both_regions_mean_favorable": true
    }
  },
  "staircase": {
    "strict_nonworse": "56/60",
    "tol_1e4_nonworse": "56/60",
    "max_delta": 0.004332278916242609,
    "pass": false
  },
  "mad_filter": {
    "corrupt_recall_mean": 0.6486856588057547,
    "corrupt_precision_mean": 0.9819135281070217,
    "corrupt_clean_false_reject_mean": 0.001111498693888501,
    "corrupt_hc_clean_reject_mean": 0.005991489474915253,
    "clean_clean_false_reject_mean": 0.0018718602718708068,
    "clean_hc_clean_reject_mean": 0.010804564951828978,
    "hc_protection_pass": true
  },
  "runtime_convergence": {
    "corrupt_outlier10": {
      "mad_converged": "30/30",
      "frozen_converged": "30/30",
      "mad_runtime_mean_s": 3.6848762733337934,
      "frozen_runtime_mean_s": 3.691635193332816
    },
    "clean_outlier00": {
      "mad_converged": "30/30",
      "frozen_converged": "30/30",
      "mad_runtime_mean_s": 3.5728702299990496,
      "frozen_runtime_mean_s": 3.63937411000079
    }
  },
  "pooled_confirmatory_pass": false,
  "cross_region_direction_consistent": true,
  "decision": "NO_CONFIRMATORY_GO"
}
```

## 9. Interpretation boundary

- Tile means, not nested seeds, are the independent-landform summary unit.
- This is a one-time holdout; no threshold, filter, solver or site was selected after viewing these outputs.
- US and CH regional results are reported separately because pooled cells are not independent geographic replicates.
- TPS/OK remain strong baselines, especially for large-gap smooth extrapolation; no all-metric SOTA claim is implied.
