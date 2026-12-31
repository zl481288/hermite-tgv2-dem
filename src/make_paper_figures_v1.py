#!/usr/bin/env python3
"""Publication figures for the sealed Paper A v3.1 fresh-holdout run.

This script is read-only with respect to all historical result directories.
It reads v3.1 CSV/JSON/NPY artifacts and writes 300-DPI PNG/PDF figures into
the adjacent figure directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get(
    "PAPER_A_V31_RESULTS",
    REPO_ROOT / "results" / "v3.1_locked",
))
PLOTS = DATA / "saved_dems_for_plots"
OUT = Path(os.environ.get("PAPER_A_FIGURE_DIR", REPO_ROOT / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CH = "#0072B2"
US = "#D55E00"
MAD = "#009E73"
FROZEN = "#CC79A7"
TV = "#7A5195"
TPS = "#E69F00"
OK = "#56B4E9"
GREY = "#666666"
RED = "#C44E52"
LIGHT = "#F2F2F2"


def fnum(x, default=np.nan):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def read_csv(name):
    with (DATA / name).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_fig(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def short_site(site: str) -> str:
    s = site
    repl = {
        "Jungfrau_Lauterbrunnen_alpine": "Jungfrau",
        "Val_d_Anniviers_alpine_valley": "Anniviers",
        "Vallee_de_Joux_Jura_valley": "Vallée de Joux",
        "Napf_forealpine_dissected_hills": "Napf",
        "Gruyere_Pays_dEnhaut_foothills": "Gruyère",
        "Rheinwald_alpine_pass_region": "Rheinwald",
        "Davos_alpine_basin": "Davos",
        "Val_Mustair_eastern_alpine_valley": "Val Müstair",
        "Chasseral_Jura_crest": "Chasseral",
        "Entlebuch_forealpine_hills": "Entlebuch",
        "White_Mountains_New_Hampshire": "White Mts.",
        "Gallatin_Range_Northern_Rockies_MT": "Gallatin",
        "Cascades_Kittitas_Washington": "Cascades",
        "Wasatch_Range_Utah": "Wasatch",
        "Allegheny_Plateau_Pennsylvania": "Allegheny",
    }
    if s in repl:
        return repl[s]
    return s.replace("_", " ")[:18]


def hillshade(z, dx=2.0):
    z = np.asarray(z, dtype=float)
    fill = np.nanmean(z[np.isfinite(z)]) if np.any(np.isfinite(z)) else 0.0
    z = np.where(np.isfinite(z), z, fill)
    gy, gx = np.gradient(z, dx, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = math.radians(315.0)
    alt = math.radians(45.0)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


# Load sealed tabular artifacts.
protocol = json.loads((DATA / "v31_holdout_protocol.json").read_text(encoding="utf-8"))
decision = json.loads((DATA / "v31_decision.json").read_text(encoding="utf-8"))
cells = read_csv("v31_cell_metrics.csv")
tiles = read_csv("v31_tile_summary.csv")
contrasts = read_csv("v31_paired_contrasts.csv")
mad_audit = read_csv("v31_mad_filter_audit.csv")
stair = read_csv("v31_staircase_audit.csv")
summary = read_csv("v31_method_summary.csv")

site_by_stem = {}
for t in protocol["swiss_tiles"] + protocol["us_tiles"]:
    site_by_stem[t["stem"]] = short_site(t["site"])


# ---------------------------------------------------------------------------
# Figure 1: sampling design, geographic spread and geomorphic range.
# ---------------------------------------------------------------------------
def fig1_study_design():
    all_sites = []
    for t in protocol["swiss_tiles"]:
        all_sites.append(("Switzerland", short_site(t["site"]), fnum(t["requested_lon"]),
                          fnum(t["requested_lat"]), fnum(t["slope_p95_deg"]), t["stem"]))
    for t in protocol["us_tiles"]:
        all_sites.append(("United States", short_site(t["site"]), fnum(t["requested_lon"]),
                          fnum(t["requested_lat"]), fnum(t["slope_p95_deg"]), t["stem"]))
    ranked = sorted(all_sites, key=lambda x: -x[4])
    rank_by_stem = {x[5]: i + 1 for i, x in enumerate(ranked)}

    fig = plt.figure(figsize=(13.4, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.42], height_ratios=[1, 1],
                          left=0.07, right=0.965, top=0.90, bottom=0.16,
                          hspace=0.48, wspace=0.34)
    ax_ch = fig.add_subplot(gs[0, 0])
    ax_us = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[:, 1])

    norm = plt.Normalize(vmin=10, vmax=70)
    cmap = plt.get_cmap("YlOrBr")
    sc = None
    for ax, region, title in [
        (ax_ch, "Switzerland", "Swiss holdout (n=10)"),
        (ax_us, "United States", "US cross-region holdout (n=5)"),
    ]:
        rows = [x for x in all_sites if x[0] == region]
        lons = [x[2] for x in rows]
        lats = [x[3] for x in rows]
        slopes = [x[4] for x in rows]
        sc = ax.scatter(lons, lats, c=slopes, cmap=cmap, norm=norm, s=82,
                        edgecolor="black", linewidth=0.55, zorder=3)
        ax.set_aspect(1.0 / math.cos(math.radians(float(np.mean(lats)))))
        for _, _, lon, lat, _, stem in rows:
            ax.text(lon, lat, str(rank_by_stem[stem]), ha="center", va="center",
                    fontsize=6.8, color="black", zorder=4)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(True, ls=":", lw=0.5, alpha=0.55)
        ax.margins(0.16)

    cax = fig.add_axes([0.075, 0.075, 0.34, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("P95 terrain slope (°)", fontsize=7.8)
    cb.ax.tick_params(labelsize=7)

    y = np.arange(len(ranked))[::-1]
    colors = [CH if x[0] == "Switzerland" else US for x in ranked]
    ax_bar.barh(y, [x[4] for x in ranked], color=colors, alpha=0.88, edgecolor="white")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([f"{i+1:2d}. {x[1]}" for i, x in enumerate(ranked)])
    ax_bar.set_xlabel("P95 terrain slope (°)")
    ax_bar.set_title("Geomorphic diversity of independent tiles", fontweight="bold")
    ax_bar.grid(axis="x", ls=":", lw=0.5, alpha=0.55)
    for yi, x in zip(y, ranked):
        ax_bar.text(x[4] + 0.8, yi, f"{x[4]:.1f}", va="center", fontsize=7)
    ax_bar.set_xlim(0, max(x[4] for x in ranked) * 1.15)
    legend_items = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=CH, markersize=8, label="Switzerland"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=US, markersize=8, label="United States"),
    ]
    ax_bar.legend(handles=legend_items, loc="lower right", frameon=False)

    zero = protocol["overlap_check"]
    txt = (
        "Locked before solving: exact stem overlap "
        f"{zero['exact_stem_overlap']}; Swiss 1-km overlap "
        f"{zero['swiss_spatial_key_overlap']}; US bbox overlap "
        f"{zero['us_output_bbox_overlap']}.  Seeds 42/43, 256×256 at 2 m, 30 cells/condition."
    )
    fig.text(0.07, 0.018, txt, fontsize=7.5, color=GREY, wrap=True)
    fig.suptitle("Fig. 1  Independent Swiss–US holdout sampling and zero-overlap audit",
                 fontweight="bold", fontsize=11.5, y=0.965)
    return save_fig(fig, "Fig1_study_design_zero_overlap")


# ---------------------------------------------------------------------------
# Figure 2: locked robust observation-assimilation workflow.
# ---------------------------------------------------------------------------
def fig2_workflow():
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#333333", title_size=8.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=1.4",
                           fc=fc, ec=ec, lw=1.0)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 4.2, title, ha="center", va="top",
                fontweight="bold", fontsize=title_size)
        ax.text(x + w / 2, y + h - 10.2, body, ha="center", va="top", fontsize=7.5,
                linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                    mutation_scale=13, lw=1.2, color=color))

    box(2, 58, 17, 25, "Sparse Hermite inputs",
        "z at m0 = 25%\ngradients at mg = 25%\nσz = 0.12 m\n10% +2.2 m outliers\ncanopy gaps", "#EAF3F8")
    box(23, 58, 18, 25, "Local geometric screen",
        "k = 16 local affine planes\nσ = max(1.4826 MAD, 0.12 m)\nreject if residual > 5σ\nno injected mask used", "#E7F5EF")
    box(45, 58, 17, 25, "Synchronized masking",
        "reject z and co-located g\nzero m0 and mg weights\nrecompute EDT density map\nfrom filtered masks", "#E7F5EF")
    box(66, 58, 18, 25, "Frozen TGV²–Hermite",
        "3 IRLS rounds · W180 ADMM\nHuber hot start d0 = 0.25 m\ngradient term remains L2\nfixed α, λg=0.35, FFT kernel", "#F3EAF6")
    box(87, 58, 11, 25, "DEM + audits",
        "Elev./slope\nD8/HC/gap\nstaircase\nruntime", "#FFF3D9")

    for x in [19, 41, 62, 84]:
        arrow(x, 70.5, x + 4, 70.5)

    box(12, 15, 34, 25, "Locked evaluation units",
        "15 unseen tiles × seeds 42/43\ncorrupt 10% and clean 0% conditions\ntile means = independent landform units\ncells = nested paired observations", "#F7F7F7", "#777777")
    box(54, 15, 34, 25, "Diagnostic boundary",
        "Tukey/Cauchy/Joint redescenders and Oracle mask\nwere v3.0-dev diagnostics only.\nThey are not tuned or selected on v3.1 holdout.", "#FBEAEA", RED)
    arrow(50, 58, 31, 40, "#777777")
    arrow(75, 58, 71, 40, "#777777")

    ax.text(50, 92, "Fig. 2  Deployed v3.1 candidate: geometry-based MAD screening before a frozen convex solver",
            ha="center", fontweight="bold", fontsize=11)
    ax.text(50, 5, "No threshold, regularizer, density parameter, or gate tolerance was changed after opening the holdout.",
            ha="center", fontsize=8, color=GREY, style="italic")
    return save_fig(fig, "Fig2_mad_prefilter_tgv_workflow")


# ---------------------------------------------------------------------------
# Figure 3: paired corrupt-condition improvements.
# ---------------------------------------------------------------------------
def fig3_paired():
    metric_specs = [
        ("slope_mae_tile_mean", "Slope MAE (°)", "lower"),
        ("d8_local_flow_match_tile_mean", "D8 agreement (%)", "higher"),
        ("elev_p95_tile_mean", "Elevation p95 error (m)", "lower"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0), gridspec_kw={"height_ratios": [1.25, 1.0]})
    cond = "corrupt_outlier10"

    for col, (key, ylabel, direction) in enumerate(metric_specs):
        ax = axes[0, col]
        axd = axes[1, col]
        for region, color in [("Switzerland", CH), ("United_States", US)]:
            rr = [r for r in tiles if r["condition"] == cond and r["region"] == region]
            tile_names = sorted(set(r["tile"] for r in rr))
            deltas = []
            for tile in tile_names:
                def val(method):
                    hit = [r for r in rr if r["tile"] == tile and r["method"] == method]
                    return fnum(hit[0][key]) if hit else np.nan
                frozen = val("Frozen_Huber_L2g")
                mad = val("MAD_Prefilter_TGV")
                if np.isfinite(frozen) and np.isfinite(mad):
                    ax.plot([0, 1], [frozen, mad], color=color, alpha=0.34, lw=0.9, zorder=1)
                    deltas.append(mad - frozen)
            if deltas:
                ax.plot([0, 1], [np.mean([fnum([r for r in rr if r["method"]=="Frozen_Huber_L2g"][i][key]) for i in range(len([r for r in rr if r["method"]=="Frozen_Huber_L2g"]))]),
                                 np.mean([fnum([r for r in rr if r["method"]=="MAD_Prefilter_TGV"][i][key]) for i in range(len([r for r in rr if r["method"]=="MAD_Prefilter_TGV"]))])],
                        color=color, lw=3.0, marker="o", ms=6, zorder=4)
                xj = (0 if region == "Switzerland" else 1) + np.linspace(-0.055, 0.055, len(deltas))
                axd.scatter(xj, deltas, color=color, s=22, alpha=0.78, edgecolor="white", linewidth=0.35)
                axd.scatter([0 if region == "Switzerland" else 1], [np.mean(deltas)], color=color,
                            marker="D", s=58, edgecolor="black", linewidth=0.45, zorder=5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Frozen\nHuber+L2g", "MAD prefilter\n+ TGV²"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
        ax.set_title(ylabel, fontweight="bold")

        axd.axhline(0, color="black", lw=0.8)
        axd.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
        axd.set_xticks([0, 1])
        axd.set_xticklabels(["CH", "US"])
        axd.set_ylabel("MAD − Frozen")
        if direction == "lower":
            axd.invert_yaxis()
            win = "favorable Δ < 0"
        else:
            win = "favorable Δ > 0"
        axd.text(0.5, 0.96, win, transform=axd.transAxes, ha="center", va="top",
                 fontsize=7.2, color=GREY)

    handles = [
        Line2D([0], [0], color=CH, lw=2.5, marker="o", label="Swiss mean trajectory"),
        Line2D([0], [0], color=US, lw=2.5, marker="o", label="US mean trajectory"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#555555", markersize=6, label="Regional mean Δ"),
    ]
    axes[0, 0].legend(handles=handles, frameon=False, loc="upper right")
    fig.suptitle("Fig. 3  Corrupt-condition paired replication on 15 unseen tiles (seeds 42/43)",
                 fontweight="bold", fontsize=11, y=0.995)
    fig.text(0.5, 0.006,
             "Slope MAE, D8 agreement and elevation p95 improved for 30/30 cells and 15/15 tile means in both Switzerland and the United States.",
             ha="center", fontsize=8.2)
    fig.tight_layout(rect=[0, 0.025, 1, 0.97])
    return save_fig(fig, "Fig3_corrupt_paired_tile_effects")


# ---------------------------------------------------------------------------
# Figure 4: representative spatial error maps.
# ---------------------------------------------------------------------------
def cell_value(tile, seed, method, metric):
    hit = [r for r in cells if r["tile"] == tile and str(r["seed"]) == str(seed)
           and r["condition"] == "corrupt_outlier10" and r["method"] == method]
    return fnum(hit[0][metric]) if hit else np.nan


def load_array(site_dir, name):
    return np.load(PLOTS / site_dir / f"{name}.npy")


def fig4_error_maps():
    site_dirs = [
        ("Switzerland_swissalti3d_2025_2635-1159_2_2056_5728", "Jungfrau–Lauterbrunnen, CH"),
        ("United_States_usgs3dep_White_Mountains_New_Hampshire_epsg26919_x315971_y4887773_2m", "White Mountains, NH, US"),
    ]
    methods = [
        ("Frozen_Huber_L2g", "Frozen Huber+L2g", FROZEN),
        ("MAD_Prefilter_TGV", "MAD+TGV²", MAD),
        ("TPS_RobustMAD_k32", "Robust TPS k32", TPS),
        ("OK_RobustMAD_k24", "Robust OK k24", OK),
    ]
    fig, axes = plt.subplots(
        2, 7, figsize=(13.6, 5.7),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1, 0.035], "wspace": 0.10, "hspace": 0.16},
    )
    for row, (dirname, row_title) in enumerate(site_dirs):
        zgt = load_array(dirname, "z_gt")
        m0 = load_array(dirname, "m0")
        hs = hillshade(zgt)
        axes[row, 0].imshow(hs, cmap="gray", vmin=0.15, vmax=0.95)
        axes[row, 1].imshow(hs, cmap="gray", vmin=0.15, vmax=0.95)
        axes[row, 1].imshow(np.ma.masked_invalid(m0), cmap="terrain", alpha=0.68)
        if row == 0:
            axes[row, 0].set_title("Reference hillshade", fontweight="bold")
            axes[row, 1].set_title("Sparse z observations", fontweight="bold")

        errs = {}
        all_err = []
        for method, _, _ in methods:
            z = load_array(dirname, method)
            err = np.abs(z - zgt)
            errs[method] = err
            all_err.append(err[np.isfinite(err)])
        vmax = max(float(np.nanpercentile(np.concatenate(all_err), 97.5)), 0.35)

        im = None
        for col, (method, title, color) in enumerate(methods, start=2):
            im = axes[row, col].imshow(errs[method], cmap="magma", vmin=0, vmax=vmax)
            if row == 0:
                axes[row, col].set_title(title, color=color, fontweight="bold")
            tile = json.loads((PLOTS / dirname / "plot_metadata.json").read_text())["tile"]
            s = cell_value(tile, 42, method, "slope_mae")
            d = cell_value(tile, 42, method, "d8_local_flow_match")
            e = cell_value(tile, 42, method, "elev_p95")
            txt = f"Slope {s:.2f}°\nD8 {d:.1f}%\nE95 {e:.2f} m"
            axes[row, col].text(0.035, 0.035, txt, transform=axes[row, col].transAxes,
                                fontsize=6.7, color="white", va="bottom", ha="left",
                                bbox=dict(boxstyle="round,pad=0.28", fc="black", alpha=0.50, ec="none"))
        for col in range(6):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(row_title, fontweight="bold", labelpad=8)
        cax = axes[row, 6]
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("|error| (m)", fontsize=7)
        cb.ax.tick_params(labelsize=6.8)

    fig.suptitle("Fig. 4  Representative corrupt-condition reconstructions (seed 42; common error scale within each row)",
                 fontweight="bold", fontsize=11, y=0.99)
    fig.subplots_adjust(left=0.055, right=0.965, top=0.90, bottom=0.03)
    return save_fig(fig, "Fig4_representative_error_maps")


# ---------------------------------------------------------------------------
# Figure 5: mechanism audit, noninferiority, staircase boundary and ablations.
# ---------------------------------------------------------------------------
def fig5_audit():
    fig = plt.figure(figsize=(13.4, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.34)

    # A: MAD audit.
    ax = fig.add_subplot(gs[0, 0])
    mf = decision["mad_filter"]
    labels = ["Recall\n(corrupt)", "Precision\n(corrupt)", "Clean FPR\n(corrupt)", "HC FPR\n(corrupt)",
              "Clean FPR\n(clean)", "HC FPR\n(clean)"]
    vals = [mf["corrupt_recall_mean"], mf["corrupt_precision_mean"],
            mf["corrupt_clean_false_reject_mean"], mf["corrupt_hc_clean_reject_mean"],
            mf["clean_clean_false_reject_mean"], mf["clean_hc_clean_reject_mean"]]
    cols = [MAD, MAD, OK, TPS, OK, TPS]
    ax.bar(np.arange(len(vals)), vals, color=cols, alpha=0.86, edgecolor="white")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fraction")
    ax.set_title("A. MAD screening audit", fontweight="bold")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.025, f"{v:.3f}", ha="center", fontsize=6.8)
    ax.text(0.98, 0.96, "Clean precision undefined:\nno true outliers in clean arm",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.7, color=GREY)

    # B: clean noninferiority margin usage.
    ax = fig.add_subplot(gs[0, 1])
    ni = decision["clean_noninferiority"]
    specs = [
        ("Elev p95", ni["elev_p95"]["mean_delta"], decision["margins"]["elev_p95_m"], 1),
        ("Slope", ni["slope_mae"]["mean_delta"], decision["margins"]["slope_mae_deg"], 1),
        ("D8", ni["d8_local_flow_match"]["mean_delta"], decision["margins"]["d8_pp"], -1),
        ("Gap p95", ni["gap_p95"]["mean_delta"], decision["margins"]["gap_p95_m"], 1),
        ("HC MAE", ni["ridge_valley_mae"]["mean_delta"], decision["margins"]["ridge_valley_mae_m"], 1),
    ]
    usage = []
    for _, delta, margin, direction in specs:
        degradation = delta if direction == 1 else -delta
        usage.append(max(degradation, 0) / margin * 100)
    y = np.arange(len(specs))[::-1]
    ax.barh(y, usage, color=[MAD if u < 100 else RED for u in usage], alpha=0.86)
    ax.axvline(100, color=RED, ls="--", lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in specs])
    ax.set_xlabel("Observed degradation as % of locked margin")
    ax.set_xlim(0, 112)
    ax.set_title("B. Clean-condition noninferiority", fontweight="bold")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.55)
    for yi, u, (_, delta, margin, _) in zip(y, usage, specs):
        ax.text(u + 2, yi, f"{u:.0f}%  (Δ={delta:+.4g})", va="center", fontsize=6.8)

    # C: staircase gate.
    ax = fig.add_subplot(gs[0, 2])
    sm = [r for r in stair if r["method"] == "MAD_Prefilter_TGV"]
    srows = sorted(sm, key=lambda r: fnum(r["delta"]))
    deltas = [fnum(r["delta"]) for r in srows]
    colors = [RED if d > 1e-4 else "#777777" for d in deltas]
    ranks = np.arange(1, len(deltas) + 1)
    ax.scatter(ranks, deltas, c=colors, s=18, alpha=0.85)
    ax.axhline(1e-4, color=RED, ls="--", lw=1.1, label="locked tolerance 1e-4")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("Cells sorted by Δ staircase index")
    ax.set_ylabel("MAD − Frozen")
    ax.set_title("C. Staircase gate: 56/60 within tolerance", fontweight="bold")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
    ax.legend(frameon=False, loc="upper left")
    annotation_offsets = {
        ("swissalti3d_2021_2508-1162_2_2056_5728", "42", "corrupt_outlier10"): (-8, 10),
        ("swissalti3d_2021_2508-1162_2_2056_5728", "43", "corrupt_outlier10"): (-10, 8),
        ("swissalti3d_2021_2508-1162_2_2056_5728", "42", "clean_outlier00"): (-12, -16),
        ("usgs3dep_Cascades_Kittitas_Washington_epsg26910_x619242_y5249716_2m", "43", "clean_outlier00"): (-10, 12),
    }
    for rank, r in zip(ranks, srows):
        d = fnum(r["delta"])
        if d <= 1e-4:
            continue
        label = site_by_stem.get(r["tile"], r["tile"][:12])
        if "Cascades" in label:
            label = "Cascades"
        cond_short = "corrupt" if r["condition"] == "corrupt_outlier10" else "clean"
        dx, dy = annotation_offsets.get((r["tile"], str(r["seed"]), r["condition"]), (4, 4))
        ax.annotate(f"{label}, {cond_short} s{r['seed']}", xy=(rank, d),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=RED,
                    arrowprops=dict(arrowstyle="-", color=RED, lw=0.55, alpha=0.8))

    # D: clean gap boundary.
    ax = fig.add_subplot(gs[1, 0])
    gap_methods = [
        ("MAD_Prefilter_TGV", "MAD\nTGV²", MAD),
        ("Frozen_Huber_L2g", "Frozen", FROZEN),
        ("MAD_Prefilter_TV1", "MAD\nTV1", TV),
        ("TPS_RobustMAD_k32", "Robust\nTPS", TPS),
        ("TPS_k32_smooth", "TPS\nsmooth", "#B8860B"),
        ("OK_RobustMAD_k24", "Robust\nOK", OK),
    ]
    vals = []
    for method, _, _ in gap_methods:
        hit = [r for r in summary if r["region"] == "ALL" and r["condition"] == "clean_outlier00"
               and r["method"] == method]
        vals.append(fnum(hit[0]["gap_p95_mean"]) if hit else np.nan)
    ax.bar(np.arange(len(vals)), vals, color=[c for _, _, c in gap_methods], alpha=0.86)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels([x[1] for x in gap_methods], fontsize=6.8)
    ax.set_ylabel("Clean Gap p95 (m)")
    ax.set_title("D. Large-gap boundary: TPS remains stronger", fontweight="bold")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.035, f"{v:.2f}", ha="center", fontsize=6.8)

    # E: Hermite gradient ablation.
    ax = fig.add_subplot(gs[1, 1])
    conds = [("corrupt_outlier10", "Corrupt"), ("clean_outlier00", "Clean")]
    x = np.arange(2)
    width = 0.34
    full, no_g = [], []
    for cond, _ in conds:
        for method, bucket in [("MAD_Prefilter_TGV", full), ("MAD_Prefilter_TGV_lam_g0", no_g)]:
            hit = [r for r in summary if r["region"] == "ALL" and r["condition"] == cond
                   and r["method"] == method]
            bucket.append(fnum(hit[0]["ridge_valley_mae_mean"]) if hit else np.nan)
    ax.bar(x - width / 2, full, width, label="Full λg=0.35", color=MAD, alpha=0.88)
    ax.bar(x + width / 2, no_g, width, label="λg=0 ablation", color="#999999", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in conds])
    ax.set_ylabel("HC ridge/valley MAE (m)")
    ax.set_title("E. Hermite gradient contribution", fontweight="bold")
    ax.set_ylim(0, 0.82)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.55)
    for xi, a, b in zip(x, full, no_g):
        ax.text(xi - width / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=6.8)
        ax.text(xi + width / 2, b + 0.01, f"{b:.3f}", ha="center", fontsize=6.8)

    # F: tile-win heatmap against comparators.
    ax = fig.add_subplot(gs[1, 2])
    comps = [
        ("Frozen_Huber_L2g", "Frozen"),
        ("MAD_Prefilter_TV1", "MAD-TV1"),
        ("TPS_RobustMAD_k32", "Robust TPS"),
        ("OK_RobustMAD_k24", "Robust OK"),
    ]
    metrics = [
        ("elev_p95", "Elev p95"),
        ("slope_mae", "Slope"),
        ("d8_local_flow_match", "D8"),
        ("gap_p95", "Gap p95"),
        ("ridge_valley_mae", "HC MAE"),
    ]
    mat = np.full((len(comps), len(metrics)), np.nan)
    for i, (b, _) in enumerate(comps):
        for j, (metric, _) in enumerate(metrics):
            hit = [r for r in contrasts if r["condition"] == "corrupt_outlier10"
                   and r["region"] == "ALL" and r["method_a"] == "MAD_Prefilter_TGV"
                   and r["method_b"] == b and r["metric"] == metric]
            if hit:
                mat[i, j] = fnum(hit[0]["tile_favorable_frac"]) * 100
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([m[1] for m in metrics], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(comps)))
    ax.set_yticklabels([c[1] for c in comps])
    ax.set_title("F. Corrupt tile-mean win rate (%)", fontweight="bold")
    for i in range(len(comps)):
        for j in range(len(metrics)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.0f}", ha="center", va="center",
                        fontsize=7.2, color="black")
    cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
    cb.set_label("% favorable tiles", fontsize=7)

    fig.suptitle("Fig. 5  Mechanism audit, pre-registered boundaries, and comparator robustness",
                 fontweight="bold", fontsize=11.5, y=0.985)
    fig.text(0.5, 0.012,
             "Automated pooled decision: NO_CONFIRMATORY_GO because staircase tolerance was 56/60; "
             "primary efficacy, regional direction, clean noninferiority, HC protection, convergence and runtime gates passed.",
             ha="center", fontsize=8.0, color=RED)
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    return save_fig(fig, "Fig5_mechanism_audit_and_boundaries")


def main():
    outputs = []
    outputs += list(fig1_study_design())
    outputs += list(fig2_workflow())
    outputs += list(fig3_paired())
    outputs += list(fig4_error_maps())
    outputs += list(fig5_audit())

    manifest = {
        "script": str(Path(__file__).resolve()),
        "data_dir": str(DATA),
        "outputs": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in outputs],
        "inputs": {},
    }
    for name in [
        "v31_decision.json", "v31_cell_metrics.csv", "v31_tile_summary.csv",
        "v31_paired_contrasts.csv", "v31_method_summary.csv", "v31_mad_filter_audit.csv",
        "v31_staircase_audit.csv", "v31_holdout_protocol.json",
    ]:
        p = DATA / name
        manifest["inputs"][name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    for d in sorted(PLOTS.iterdir()):
        if d.is_dir():
            manifest["inputs"][f"saved_dems_for_plots/{d.name}"] = {
                "files": sorted(p.name for p in d.iterdir() if p.is_file())
            }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("FIGURE_BUILD_OK")
    for p in outputs:
        print(p)


if __name__ == "__main__":
    main()
