"""
Demo: the whole method on Milwaukee, from the processed inputs to the map.

    python run_demo.py                          # the run of the article: 1,000 simulations
    python run_demo.py --n-samples 20           # quick test

Steps:
    1. calibration of lambda (noise floor, prior sweep, ABC);
    2. perceived service availability U_i and perceived inequality D over the
       homes of the urban center, and the map of U_i over the sub-units of the
       city.
Outputs in output/: calibration.csv, summary.json and three figures, drawn
with the style of the article (Supplementary Fig. 11a, Fig. 3a, Fig. 4a).
"""

import argparse
import json
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap, Normalize

from awareness.availability import availability, by_subunit, inequality
from awareness.calibration import (CENTRES, EDGES, abc, density, histogram,
                                   noise_floor, prior_sweep)
from awareness.model import choice_sets

# Seed of the calibration of Milwaukee in the article: with it, the demo
# repeats the same 1,000 simulations. It serves only to reproduce the results
# exactly; it is not part of the model
ARTICLE_SEED = 214874192

parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
parser.add_argument("--data-dir", default="data")
parser.add_argument("--city", default="Milwaukee")
parser.add_argument("--n-samples", type=int, default=1000)
parser.add_argument("--seed", type=int, default=ARTICLE_SEED)
parser.add_argument("--out-dir", default="output")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)


def out(name):
    return os.path.join(args.out_dir, name)


# Inputs ---------------------------------------------------------------------
buildings = pd.read_csv(os.path.join(args.data_dir, "buildings.csv"))
potential_file = os.path.join(args.data_dir, "potential_paths.parquet")
potential = pd.read_parquet(potential_file)
# rows of each block (row group) of the file: the model takes the order of the
# categories of each home from them, as the runs of the article did
meta = pq.ParquetFile(potential_file).metadata
blocks = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
empirical = pd.read_csv(os.path.join(args.data_dir, "empirical_paths.csv"))
subunits = gpd.read_file(os.path.join(args.data_dir, "subunits.gpkg"))
print(f"𖤝 {args.city}: {len(buildings):,} buildings, {len(potential):,} potential links, "
      f"{len(empirical):,} empirical paths")

# 1. Calibration ---------------------------------------------------------------
batches = choice_sets(buildings, potential, blocks)
observed = histogram(empirical["length_m"])
floor = noise_floor(observed, len(empirical))
sweep = prior_sweep(batches, empirical["length_m"], n_sims=args.n_samples, seed=args.seed)
summary, accepted = abc(sweep, floor)
sweep["accepted"] = sweep.index.isin(accepted.index)
sweep.drop(columns="counts").to_csv(out("calibration.csv"), index=False)
lam = summary["lambda"]
print(f"𖤝 lambda = {lam:.2f} (90% interval {summary['lambda_p05']:.2f}-"
      f"{summary['lambda_p95']:.2f}), {summary['n_accepted']} accepted simulations")
print(f"܀ minimum JSD {summary['jsd_min']:.4f}, noise floor {floor:.4f}")

# 2. Perceived availability, inequality and map ---------------------------------
homes = buildings.loc[buildings["type"] == "residential", "build_id"]
U = availability(potential, lam, homes=homes)
summary["D"] = inequality(U["U"])
print(f"𖤝 D = {summary['D']:.2f}")

# map: homes and services inside the sub-units, mean U per sub-unit minus the
# median sub-unit
points = gpd.GeoDataFrame(buildings, crs=4326,
                          geometry=gpd.points_from_xy(buildings["lon"], buildings["lat"]))
points = gpd.sjoin(points, subunits.to_crs(4326)[["subunit_id", "geometry"]],
                   predicate="within").drop_duplicates("build_id")
inside = points.set_index("build_id")["subunit_id"]
is_home = points["type"] == "residential"
U_map = availability(potential, lam, homes=points.loc[is_home, "build_id"],
                     services=points.loc[~is_home, "build_id"])
units = subunits.merge(by_subunit(U_map["U"], inside[U_map.index]).rename("U_rel"),
                       left_on="subunit_id", right_index=True)

with open(out("summary.json"), "w") as f:
    json.dump({"city": args.city, "seed": args.seed, "n_samples": args.n_samples,
               **{k: round(v, 6) if isinstance(v, float) else v
                  for k, v in summary.items()}}, f, indent=2)


# Style of the figures of the article -------------------------------------------
MM = 1 / 25.4                     # one millimeter, in inches
FONT = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
             if f in {x.name for x in font_manager.fontManager.ttflist}), "DejaVu Sans")
FONT_RC = {"font.family": "sans-serif", "font.sans-serif": [FONT],
           "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT,
           "mathtext.bf": f"{FONT}:bold", "mathtext.cal": FONT, "mathtext.sf": FONT,
           "pdf.fonttype": 42}
# Supplementary Fig. 11 (lambda against JSD)
SI_RC = {**FONT_RC, "mathtext.default": "regular",
          "font.size": 6, "axes.labelsize": 6,
          "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
          "axes.linewidth": 0.8,
          "xtick.major.width": 0.8, "ytick.major.width": 0.8,
          "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
          "xtick.major.size": 2.5, "ytick.major.size": 2.5,
          "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
          "lines.linewidth": 0.9, "legend.frameon": False,
          "axes.spines.top": False, "axes.spines.right": False}
# Fig. 3 (path lengths) and Fig. 4 (maps)
FIG3_RC = {**FONT_RC, "axes.linewidth": 0.8, "text.usetex": False}
MAP_RC = {**FONT_RC, "hatch.linewidth": 0.3}
MAP_DARK = "#333333"
DIVERGING = LinearSegmentedColormap.from_list(
    "c_diverging", [MAP_DARK, "white", "cornflowerblue"], N=256)


def place(fig, x_mm, y_mm, w_mm, h_mm):
    """An axes placed in millimeters, measured from the bottom left corner."""
    W, H = fig.get_figwidth() / MM, fig.get_figheight() / MM
    return fig.add_axes([x_mm / W, y_mm / H, w_mm / W, h_mm / H])


def save(fig, name):
    fig.savefig(out(name), dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Figure 1: JSD against lambda, as panel a of Supplementary Fig. 11 -------------
# every simulation in grey, the accepted ones in blue, the acceptance threshold
# (dashed horizontal), the calibrated lambda (dashed vertical) and its 90%
# interval (grey band)
with plt.rc_context(SI_RC):
    fig = plt.figure(figsize=(91 * MM, 62 * MM))
    ax = place(fig, 12, 10, 75, 48)                  # the 75 x 48 mm panel of Supplementary Fig. 11
    ax.axvspan(summary["lambda_p05"], summary["lambda_p95"], color="0.9",
               linewidth=0, zorder=1)
    ax.scatter(sweep["lambda"], sweep["jsd"], s=4, color="0.5", alpha=0.35,
               linewidth=0, zorder=2)
    ax.scatter(accepted["lambda"], accepted["jsd"], s=4, color="cornflowerblue",
               linewidth=0, alpha=0.9, zorder=3)
    ax.axhline(summary["jsd_min"] + floor, color="black", ls="--", lw=0.8, zorder=4)
    ax.axvline(lam, color="black", ls="--", lw=0.8, zorder=4)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("JSD, mass (bits)")
    save(fig, "calibration.png")

# Figure 2: path lengths, as one panel of Fig. 3a --------------------------------
# probability density of the data (FSQ) and median of the accepted simulations,
# with their central 90% (band)
model = np.stack([density(c) for c in accepted["counts"]])
model_median = np.median(model, axis=0)
data = density(observed)
# y axis: the one the ten panels of Fig. 3a share (0.3 x the smallest value of
# the data and 2 x the largest value of data and model, over the ten cities).
# None = the same rule on this city alone
FIG3_YLIM = (2.645068092170209e-09, 0.0005282742944277037)
with plt.rc_context(FIG3_RC):
    fig = plt.figure(figsize=(47 * MM, 46 * MM))
    ax = place(fig, 14, 10, 29.7, 32.4)              # one panel of the 4 x 4 grid of Fig. 3
    ax.scatter(CENTRES[data > 0], data[data > 0], s=8, marker="o", facecolor="black",
               edgecolor="white", linewidth=0.3, alpha=0.9, zorder=5, label="FSQ")
    ax.scatter(CENTRES, model_median, s=8, marker="o", color="cornflowerblue",
               edgecolor="white", linewidth=0.3, alpha=0.9, zorder=4, label="Model")
    ax.fill_between(CENTRES, np.percentile(model, 5, axis=0),
                    np.percentile(model, 95, axis=0), color="cornflowerblue",
                    alpha=0.18, linewidth=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(float(EDGES[0]) * 0.9, float(EDGES[-1]) * 1.1)
    ax.set_ylim(FIG3_YLIM or (float(data[data > 0].min()) * 0.3,
                              float(max(data.max(), model_median.max())) * 2.0))
    ax.tick_params(axis="both", which="major", direction="out", length=3, width=0.6,
                   labelsize=6)
    ax.tick_params(axis="both", which="minor", direction="out", length=1.5, width=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Path length (m)", fontsize=7)
    ax.set_ylabel("Probability", fontsize=7)
    ax.text(1.02, 0.95, f"{args.city}\n" + r"$\lambda$" + f" = {lam:.2f}",
            transform=ax.transAxes, fontsize=5.5, va="top", ha="right")
    ax.legend(loc="lower left", frameon=False, prop={"family": "sans-serif", "size": 6})
    save(fig, "path_lengths.png")

# Figure 3: map of the perceived availability, as one map of Fig. 4a -------------
# mean U_i of the homes of every sub-unit minus the median sub-unit (0, white;
# above, blue; below, dark grey). Only the sub-units with homes are drawn; the
# outline is their union.


def nice_limit(x):
    """x rounded up to 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of 10."""
    p = 10 ** np.floor(np.log10(x))
    return next(m * p for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * p >= x)


units = units.to_crs(units.estimate_utm_crs())       # meters
outline = gpd.GeoSeries([units.geometry.make_valid().union_all().buffer(0)], crs=units.crs)
# scale of the colors: 95th percentile of |value| over the sub-units, rounded
# up (in the article over the six cities of Fig. 4a: +-15)
MAP_LIMIT = nice_limit(np.nanpercentile(np.abs(units["U_rel"]), 95))
print(f"܀ map scale ±{MAP_LIMIT:g}, {(np.abs(units['U_rel']) > MAP_LIMIT).mean():.0%} "
      f"of the sub-units beyond it")

CELL_W_MM, CELL_H_MM = 60.0, 75.0       # the cell of the map
NAME_MM = 3.0                           # top band of the cell: the name of the city
NAME_LIFT_MM = 2.5                      # the name, this far above the top of the city
BAR_LIFT_MM = 3.8                       # the scale bar, this far above the bottom of the city
MAP_PAD = 0.01                          # white around the map, share of its extent
MAPS_LEFT_MM, TOP_MM, BOTTOM_MM = 17.0, 4.0, 3.0
CBAR_X_MM, CBAR_W_MM, CBAR_FRAC = 6.0, 1.2, 0.4    # colorbar: left edge, thickness, height
CBAR_MINOR = 6                          # minor intervals between 0 and +-limit
CBAR_LABEL = "Perceived service availability relative to the median sub-unit"

with plt.rc_context(MAP_RC):
    W, H = MAPS_LEFT_MM + CELL_W_MM + 2, BOTTOM_MM + CELL_H_MM + TOP_MM
    fig = plt.figure(figsize=(W * MM, H * MM))
    map_h = CELL_H_MM - NAME_MM
    ax = place(fig, MAPS_LEFT_MM, BOTTOM_MM, CELL_W_MM, map_h)
    units.plot(column="U_rel", cmap=DIVERGING, vmin=-MAP_LIMIT, vmax=MAP_LIMIT,
               edgecolor="black", linewidth=0.25,
               missing_kwds={"facecolor": "white", "edgecolor": "black",
                             "hatch": "//////", "linewidth": 0.25}, ax=ax)
    outline.boundary.plot(ax=ax, color="black", linewidth=0.35, zorder=5)
    ax.set_axis_off()

    # the center of the city at the center of the axes, the whole city inside
    bx0, by0, bx1, by1 = outline.total_bounds
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    shape = map_h / CELL_W_MM
    half_w = max((bx1 - bx0) / 2, (by1 - by0) / 2 / shape) * (1 + MAP_PAD)
    ax.set_xlim(cx - half_w, cx + half_w)
    ax.set_ylim(cy - half_w * shape, cy + half_w * shape)
    ax.set_aspect("equal", adjustable="datalim")     # meters the same on x and y

    # where the city ends up on the figure, in mm
    ax.apply_aspect()
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    box = ax.get_position()
    left_mm = W * (box.x0 + (bx0 - xmin) / (xmax - xmin) * box.width)
    top_mm = H * (box.y0 + (by1 - ymin) / (ymax - ymin) * box.height)
    bottom_mm = H * (box.y0 + (by0 - ymin) / (ymax - ymin) * box.height)
    m_per_mm = (xmax - xmin) / (box.width * W)

    # name of the city, centered above it
    fig.text((MAPS_LEFT_MM + CELL_W_MM / 2) / W, (top_mm + NAME_LIFT_MM) / H, args.city,
             fontsize=6.0, ha="center", va="baseline")
    # scale bar: 1, 2, 5, 10, 20 or 50 km, about 20% of the map. In Fig. 4a it
    # is at the top left of the city; the top left of Milwaukee is built up, so
    # here it is at the bottom left, which is empty
    bar_km = min([1, 2, 5, 10, 20, 50], key=lambda s: abs(s - (xmax - xmin) / 1000 * 0.20))
    bar_mm = bar_km * 1000 / m_per_mm
    y_bar = bottom_mm + BAR_LIFT_MM
    fig.add_artist(plt.Line2D([left_mm / W, (left_mm + bar_mm) / W], [y_bar / H, y_bar / H],
                              transform=fig.transFigure, color="black", linewidth=0.8))
    fig.text((left_mm + bar_mm / 2) / W, (y_bar + 0.8) / H, f"{bar_km} km",
             fontsize=5.0, ha="center", va="baseline")

    # the color scale, vertical, on the left of the map and centered on it
    cb_h = CBAR_FRAC * CELL_H_MM
    cax = place(fig, CBAR_X_MM, BOTTOM_MM + CELL_H_MM / 2 - cb_h / 2, CBAR_W_MM, cb_h)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=Normalize(-MAP_LIMIT, MAP_LIMIT))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical", ticklocation="right",
                        extend="both", extendfrac=0.03)
    cbar.outline.set_visible(False)
    cbar.set_ticks([-MAP_LIMIT, 0, MAP_LIMIT])
    cbar.ax.yaxis.set_minor_locator(ticker.FixedLocator(
        np.linspace(-MAP_LIMIT, MAP_LIMIT, 2 * CBAR_MINOR + 1)))
    cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{x:g}".replace("-", "\u2212")))          # true minus sign
    cbar.ax.tick_params(which="major", labelsize=5, width=0.6, length=2.5, pad=1)
    cbar.ax.tick_params(which="minor", width=0.4, length=1.5)
    cbar.set_label(CBAR_LABEL, fontsize=6, labelpad=2)
    cbar.ax.yaxis.set_label_position("left")
    save(fig, "perceived_availability_map.png")

print(f"𖤝 outputs written to {args.out_dir}/")
