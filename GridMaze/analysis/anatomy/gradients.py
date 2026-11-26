"""
Distance-to-goal vs place-direction encoding as a function of anatomical position.

Joins the neGLM per-cell readouts to Allen-CCF voxel coordinates pulled from clusters.metrics, plots
them as AP x DV maps (pooled across subjects), and tests for a planar gradient with per-subject
regression + an across-subject Hotelling's T^2. Two readouts (both keyed by cluster_unique_ID, reusing
neGLM.variance_explained_null): continuous unique variance (CPD) and boolean significant tuning.

Also compares both readouts between PL and ACC (ACAd + ACAv): per-subject area means, paired across subjects.
Anatomical sampling is uneven (few ACC cells in some subjects, MOs in one), so these results are descriptive.

Anatomy convention (from anatomy.tracts view geometry): voxel.x -> AP, voxel.y -> DV (larger = more
ventral), voxel.z -> ML (larger = more lateral); coords are in um. ML barely varies within a subject
(fixed probe wall position), so maps and stats use the AP x DV plane and ML only to pick the atlas slab.

@peterdoohan
"""

# %% Imports
import re
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy import stats
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from statsmodels.stats.multitest import multipletests

from GridMaze.analysis.core import convert
from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.neGLM import variance_explained_null as ven

# %% Global variables
ALLEN_ATLAS_RESOLUTION = 25  # um per voxel
FEATURES = ("distance_to_goal", "place_direction")
FEATURE_CMAPS = {"distance_to_goal": "Blues", "place_direction": "Reds"}  # sequential colormaps for the 2D maps

# %% Cell tables (anatomy + encoding readouts)


def get_anatomy_df():
    """Per-cell anatomy indexed by cluster_unique_ID (single units only).

    Columns: subject_ID, AP, DV, ML (um, Allen CCF), region (acronym, layer stripped). One row per
    (cell, session), matching the neGLM CPD index.
    """
    sessions = gs.get_maze_sessions(with_data=["cluster_metrics"], must_have_data=True)
    if not isinstance(sessions, list):
        sessions = [sessions]
    rows = []
    for session in sessions:
        su = session.cluster_metrics[session.cluster_metrics.single_unit]
        uids = convert.cluster_IDs2scluster_unique_IDs(session.session_info, su.cluster_ID.to_numpy())
        region = su[("region", "acronym")].astype(str).str.replace(r"([A-Za-z]+).*", r"\1", regex=True)
        rows.append(
            pd.DataFrame(
                {
                    "cluster_unique_ID": uids,
                    "subject_ID": session.subject_ID,
                    "AP": su[("voxel", "x")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "DV": su[("voxel", "y")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "ML": su[("voxel", "z")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "region": region.to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).set_index("cluster_unique_ID")


def get_cpd_cell_df(cpd_df=None, anatomy_df=None, r2_thres=0.075, outlier_thres=90):
    """Per-cell continuous readout: unique variance (CPD %) per feature + anatomy.

    Adds selectivity_diff = distance_to_goal - place_direction (>0 => distance-preferring).
    """
    if cpd_df is None:
        cpd_df = ven.get_cpd_df(ven.load_data(), r2_thres=r2_thres, outlier_thres=outlier_thres)
    if anatomy_df is None:
        anatomy_df = get_anatomy_df()
    cpd = cpd_df.reset_index().set_index("cluster_unique_ID")[list(FEATURES)]
    df = anatomy_df.join(cpd, how="inner")
    df["selectivity_diff"] = df[FEATURES[0]] - df[FEATURES[1]]
    return df


def get_tuned_cell_df(tuned_df=None, anatomy_df=None, r2_thres=0.075, alpha=0.01, mc_method=None,
                      base="all_single_units"):
    """Per-cell thresholded readout: boolean significant tuning per feature + anatomy.

    `base` sets the fraction-tuned denominator: "all_single_units" (default) keeps every unit, counting
    R2-gate failures as untuned (fractions over all recorded units); "well_fit" keeps only cells past
    the full-model R2 >= r2_thres gate (matches the CPD maps' population).
    """
    if tuned_df is None:
        tuned_df = ven.get_feature_tuned_df(ven.load_data(), r2_thres=r2_thres, alpha=alpha, mc_method=mc_method)
    if anatomy_df is None:
        anatomy_df = get_anatomy_df()
    tuned = tuned_df.reset_index().set_index("cluster_unique_ID")[list(FEATURES)]
    if base == "well_fit":
        return anatomy_df.join(tuned, how="inner")
    if base == "all_single_units":
        df = anatomy_df.join(tuned, how="left")
        for feature in FEATURES:  # absent/untested cells -> untuned
            df[feature] = df[feature].eq(True)
        return df
    raise ValueError(f"Invalid base: {base!r} (use 'all_single_units' or 'well_fit')")


# %% 2D maps (AP x DV, pooled across subjects in Allen-CCF space)


def get_2d_grid(cell_df, metric, bin_um=100, min_cells=10, min_subjects=1):
    """Bin pooled cells into AP x DV bins (um) and reduce `metric` per bin.

    Returns dict with: mean (NaN where n<min_cells or n_subjects<min_subjects), count, nsubj grids
    (shape [n_AP_bins, n_DV_bins]) and the ap_edges / dv_edges. `metric` is any cell_df column --
    a CPD column, selectivity_diff, or a boolean tuning column (mean => fraction tuned).
    """
    ap_edges = _um_edges(cell_df["AP"], bin_um)
    dv_edges = _um_edges(cell_df["DV"], bin_um)
    ai = np.clip(np.digitize(cell_df["AP"], ap_edges) - 1, 0, len(ap_edges) - 2)
    di = np.clip(np.digitize(cell_df["DV"], dv_edges) - 1, 0, len(dv_edges) - 2)
    g = pd.DataFrame(
        {"ai": ai, "di": di, "val": cell_df[metric].astype(float).to_numpy(), "subj": cell_df["subject_ID"].to_numpy()}
    )
    agg = g.groupby(["ai", "di"]).agg(mean=("val", "mean"), n=("val", "size"), nsubj=("subj", "nunique"))
    shape = (len(ap_edges) - 1, len(dv_edges) - 1)
    mean_grid, count_grid, subj_grid = np.full(shape, np.nan), np.zeros(shape), np.zeros(shape)
    for (ai_, di_), r in agg.iterrows():
        count_grid[ai_, di_], subj_grid[ai_, di_] = r["n"], r["nsubj"]
        if r["n"] >= min_cells and r["nsubj"] >= min_subjects:
            mean_grid[ai_, di_] = r["mean"]
    return {"mean": mean_grid, "count": count_grid, "nsubj": subj_grid, "ap_edges": ap_edges, "dv_edges": dv_edges}


def _um_edges(x, bin_um):
    lo = np.floor(np.min(x) / bin_um) * bin_um
    hi = np.ceil(np.max(x) / bin_um) * bin_um
    return np.arange(lo, hi + bin_um, bin_um)


def _smooth_grid(grid, sigma):
    """NaN-aware Gaussian smoothing of a 2D map: redistributes within covered bins, keeps empty empty.

    Normalised convolution (smooth value*mask and mask, then divide) so NaN bins don't bleed in and
    no values are extrapolated beyond the recorded footprint. sigma is in bins.
    """
    from scipy.ndimage import gaussian_filter

    valid = np.isfinite(grid)
    num = gaussian_filter(np.where(valid, grid, 0.0), sigma=sigma)
    den = gaussian_filter(valid.astype(float), sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~valid] = np.nan
    return out


def _draw_map(ax, grid, label, cmap, vmin=None, vmax=None, scale_bar=True, title=None):
    """pcolormesh an AP x DV grid: dorsal up, posterior left, equal aspect, no ticks/spines.

    Orientation is conveyed by a 200 um scale bar (in place of axes) and the region overlay; the
    colorbar is shrunk to 50% with its border removed. `title` adds a brief subtitle above the panel.
    """
    mesh = ax.pcolormesh(grid["ap_edges"], grid["dv_edges"], grid["mean"].T, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.invert_yaxis()  # DV small = dorsal -> top, ventral -> bottom
    ax.invert_xaxis()  # AP large = posterior -> left, anterior -> right
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if scale_bar:
        _add_scale_bar(ax)
    if title:
        ax.set_title(title, fontsize=9)
    cbar = ax.figure.colorbar(mesh, ax=ax, shrink=0.5)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label(label, fontsize=8)
    return mesh


def _add_scale_bar(ax, length_um=200, color="k"):
    """Anchored scale bar (lower-left), robust to the inverted axes."""
    bar = AnchoredSizeBar(ax.transData, length_um, f"{length_um} um", loc="lower left", frameon=False,
                          color=color, size_vertical=6, sep=2, borderpad=0.4, fontproperties=FontProperties(size=7))
    ax.add_artist(bar)


def plot_2d_map(cell_df=None, metric="selectivity_diff", bin_um=100, min_cells=10, min_subjects=1,
                cmap=None, center=None, smooth=0, show_regions=False, ax=None):
    """Single AP x DV map of mean `metric`. Diverging+centred for selectivity_diff, sequential else.

    smooth>0 applies NaN-aware Gaussian smoothing (sigma in bins) for nicer visualisation.
    show_regions overlays Allen region boundaries at the median ML of `cell_df` (see overlay_regions).
    """
    if cell_df is None:
        cell_df = get_cpd_cell_df()
    grid = get_2d_grid(cell_df, metric, bin_um, min_cells, min_subjects)
    if smooth:
        grid["mean"] = _smooth_grid(grid["mean"], smooth)
    diverging = center is not None or metric == "selectivity_diff"
    if center is None and diverging:
        center = 0.0
    if cmap is None:
        cmap = "RdBu" if diverging else FEATURE_CMAPS.get(metric, "rocket_r")  # RdBu: distance(+)=blue, place(-)=red
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3.2))
    if diverging:
        span = np.nanmax(np.abs(grid["mean"] - center))
        _draw_map(ax, grid, metric, cmap, vmin=center - span, vmax=center + span, title=metric)
    else:
        _draw_map(ax, grid, metric, cmap, title=metric)
    if show_regions:
        overlay_regions(ax, cell_df=cell_df)
    return ax


def plot_2d_summary(tuned_cell_df=None, bin_um=100, min_cells=10, min_subjects=2, smooth=0.5, show_regions=True,
                    fig=None):
    """AP x DV 2x2 panel grid of fraction tuned: distance-to-goal | place-direction (shared scale), their difference
    (distance - place) and cell-count coverage.

    Raise min_subjects to blank single-subject bins; smooth is the Gaussian sigma (in bins) applied to the metric
    panels (coverage stays raw).
    """
    if tuned_cell_df is None:
        tuned_cell_df = get_tuned_cell_df()
    f_dist, f_place = FEATURES
    # per-cell difference, so its bin mean is fraction distance-tuned - fraction place-tuned
    tuned_diff = tuned_cell_df[f_dist].astype(int) - tuned_cell_df[f_place].astype(int)
    tuned_cell_df = tuned_cell_df.assign(tuned_diff=tuned_diff)
    if fig is None:
        fig = plt.figure(figsize=(8, 7))
    axes = fig.subplots(2, 2)
    kw = dict(bin_um=bin_um, min_cells=min_cells, min_subjects=min_subjects)

    def grid(metric):  # bin + optionally smooth (coverage panel below stays raw)
        g = get_2d_grid(tuned_cell_df, metric, **kw)
        if smooth:
            g["mean"] = _smooth_grid(g["mean"], smooth)
        return g

    g_dist, g_place = grid(f_dist), grid(f_place)
    vmax = np.nanmax([np.nanmax(g_dist["mean"]), np.nanmax(g_place["mean"])])  # shared fraction-tuned scale
    _draw_map(axes[0, 0], g_dist, "fraction tuned", FEATURE_CMAPS[f_dist], vmin=0, vmax=vmax,
              title="distance-to-goal tuned")
    _draw_map(axes[0, 1], g_place, "fraction tuned", FEATURE_CMAPS[f_place], vmin=0, vmax=vmax,
              title="place-direction tuned")
    g_diff = grid("tuned_diff")
    span = np.nanmax(np.abs(g_diff["mean"]))
    _draw_map(axes[1, 0], g_diff, "dist - place (fraction)", "RdBu", vmin=-span, vmax=span,
              title="difference (dist - place)")
    coverage = get_2d_grid(tuned_cell_df, f_dist, bin_um=bin_um, min_cells=0, min_subjects=0)
    coverage["mean"] = np.where(coverage["count"] > 0, coverage["count"], np.nan)
    _draw_map(axes[1, 1], coverage, "cells / bin", "Greys", title="cell counts")
    if show_regions:
        ml = float(np.median(tuned_cell_df["ML"]))
        for i, ax in enumerate(axes.flat):
            overlay_regions(ax, ml_um=ml, label=(i == 3))  # label only on the cell-counts panel
    fig.tight_layout()
    return fig


# %% Region boundaries (Allen atlas, sagittal slab onto the AP x DV plane)


@lru_cache(maxsize=2)
def _load_atlas(atlas_name="allen_mouse_25um"):
    from brainglobe_atlasapi import BrainGlobeAtlas

    return BrainGlobeAtlas(atlas_name)


@lru_cache(maxsize=16)
def _region_slab(atlas_name, ml_vox):
    """(AP x DV) grid of layer-stripped region acronyms at a fixed ML voxel (sagittal slab)."""
    atlas = _load_atlas(atlas_name)
    slab = atlas.annotation[:, :, ml_vox]
    uniq, inv = np.unique(slab, return_inverse=True)
    lookup = []
    for sid in uniq:
        try:
            lookup.append(re.sub(r"([A-Za-z]+).*", r"\1", atlas.structures[int(sid)]["acronym"]) if sid else "")
        except KeyError:
            lookup.append("")
    return np.array(lookup, dtype=object)[inv].reshape(slab.shape)


def overlay_regions(ax, ml_um=None, cell_df=None, regions=("MOs", "ACAd", "ACAv", "PL", "ILA", "ORBm", "DP"),
                    atlas_name="allen_mouse_25um", color="k", lw=1.0, label=True, fontsize=7, smooth=1.5):
    """Contour Allen region boundaries onto an AP x DV map at a sagittal slab (fixed ML).

    ml_um defaults to the median ML of `cell_df` (the pooled recordings). Because the maps collapse
    over ML, boundaries are a single-slab approximation -- pass a different ml_um to check sensitivity.
    regions="present" auto-draws every region group in the plotted window. Preserves the axis limits.
    `smooth` is the Gaussian sigma (in voxels) applied to each region mask before contouring, to round
    the voxel staircase; set 0 for the raw voxel boundary.
    """
    from scipy.ndimage import gaussian_filter

    res = _load_atlas(atlas_name).resolution[0]
    if ml_um is None:
        cell_df = get_cpd_cell_df() if cell_df is None else cell_df
        ml_um = float(np.median(cell_df["ML"]))
    region_grid = _region_slab(atlas_name, int(round(ml_um / res)))

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    (x0, x1), (y0, y1) = sorted(xlim), sorted(ylim)
    ap_um = np.arange(region_grid.shape[0]) * res
    dv_um = np.arange(region_grid.shape[1]) * res
    AP, DV = np.meshgrid(ap_um, dv_um, indexing="ij")
    in_window = (AP >= x0) & (AP <= x1) & (DV >= y0) & (DV <= y1)
    region_list = [r for r in np.unique(region_grid[in_window]) if r] if regions == "present" else regions
    for region in region_list:
        mask = region_grid == region
        if (mask & in_window).sum() < 3:
            continue
        field = gaussian_filter(mask.astype(float), sigma=smooth) if smooth else mask.astype(float)
        ax.contour(AP, DV, field, levels=[0.5], colors=color, linewidths=lw)
        if label:
            ap_idx, dv_idx = np.where(mask & in_window)
            ax.text(AP[ap_idx, dv_idx].mean(), DV[ap_idx, dv_idx].mean(), region, color=color,
                    fontsize=fontsize, ha="center", va="center", fontweight="bold")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return ax


# %% Planar gradient stats (random effects: subject = unit of replication)


def gradient_stats(cpd_cell_df=None, tuned_cell_df=None, min_cells=20, print_stats=True):
    """Test each readout for a planar AP x DV gradient (random effects: subject).

    Per subject, fit metric ~ AP + DV; across subjects, a one-sample Hotelling's T^2 on the per-subject
    (b_AP, b_DV) vectors tests for a consistent gradient, with one-sample t-tests on each slope. Reports
    mean slopes (%/mm; prob/mm for fraction-tuned), gradient magnitude + direction, and FDR-corrected
    Hotelling p. One row per (readout, target). Returns the summary df.
    """
    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    specs = [
        ("CPD%", cpd_cell_df, "distance_to_goal"),
        ("CPD%", cpd_cell_df, "place_direction"),
        ("CPD%", cpd_cell_df, "selectivity_diff"),
        ("frac_tuned", tuned_cell_df, "distance_to_goal"),
        ("frac_tuned", tuned_cell_df, "place_direction"),
    ]
    out = pd.DataFrame([_planar_gradient(df, target, readout, min_cells) for readout, df, target in specs])
    valid = out["hotelling_p"].notna()
    out["hotelling_p_fdr"] = np.nan
    if valid.any():
        out.loc[valid, "hotelling_p_fdr"] = multipletests(out.loc[valid, "hotelling_p"].values, method="fdr_bh")[1]
    if print_stats:
        print("[Planar AP x DV gradient | per-subject regression + across-subject Hotelling T^2]")
        print("  slopes in %/mm (prob/mm for fraction-tuned); random effects across subjects")
        print(out.round(4).to_string(index=False))
    return out


def _planar_gradient(cell_df, target, readout, min_cells):
    """Per-subject planar regression of `target` on AP & DV, summarised across subjects."""
    row = dict(readout=readout, target=target, n_subj=0, b_AP_per_mm=np.nan, b_DV_per_mm=np.nan,
               b_AP_p=np.nan, b_DV_p=np.nan, grad_mag_per_mm=np.nan, direction="",
               hotelling_F=np.nan, hotelling_p=np.nan)
    slopes = []  # per-subject [b_AP, b_DV] in target-units / um
    for _, sub in cell_df.groupby("subject_ID"):
        if len(sub) < min_cells or sub["AP"].nunique() < 2 or sub["DV"].nunique() < 2:
            continue
        design = np.column_stack([np.ones(len(sub)), sub["AP"], sub["DV"]])
        beta, *_ = np.linalg.lstsq(design, sub[target].astype(float), rcond=None)
        slopes.append(beta[1:3])
    slopes = np.asarray(slopes)
    row["n_subj"] = len(slopes)
    if len(slopes) < 3:
        return row
    mean_slope = slopes.mean(axis=0)
    _, b_AP_p = stats.ttest_1samp(slopes[:, 0], 0)
    _, b_DV_p = stats.ttest_1samp(slopes[:, 1], 0)
    hotelling_F, hotelling_p = _hotelling_onesample(slopes)
    row.update(
        b_AP_per_mm=mean_slope[0] * 1000,
        b_DV_per_mm=mean_slope[1] * 1000,
        b_AP_p=b_AP_p,
        b_DV_p=b_DV_p,
        grad_mag_per_mm=float(np.hypot(*mean_slope)) * 1000,
        direction=f"{'post' if mean_slope[0] > 0 else 'ant'}-{'vent' if mean_slope[1] > 0 else 'dors'}",
        hotelling_F=hotelling_F,
        hotelling_p=hotelling_p,
    )
    return row


def _hotelling_onesample(X):
    """One-sample Hotelling's T^2 test that the mean of the rows of X (n x p) is the zero vector."""
    n, p = X.shape
    if n <= p:
        return np.nan, np.nan
    mean = X.mean(axis=0)
    S = np.cov(X, rowvar=False)
    t2 = n * mean @ np.linalg.pinv(S) @ mean
    f_stat = (n - p) / (p * (n - 1)) * t2
    return float(f_stat), float(stats.f.sf(f_stat, p, n - p))


# %% Region comparison (random effects: subject = unit of replication)


def get_region_df(cell_df, areas={"PL": "PL", "ACAd": "ACC", "ACAv": "ACC"}, min_cells=20):
    """Per-subject mean of each readout in each area, from either cell table (CPD %, or boolean tuning -> fraction
    tuned). `areas` maps layer-stripped regions onto the compared areas; regions left out (e.g. MOs, recorded in one
    subject) are dropped. Means over fewer than min_cells cells are set to NaN.
    Returns df [subjects x ((features..., n_cells), area)]
    """
    df = cell_df.assign(area=cell_df["region"].map(areas)).dropna(subset=["area"])
    grouped = df.groupby(["subject_ID", "area"])
    region_df = grouped[list(FEATURES)].mean().astype(float)
    region_df["n_cells"] = grouped.size()
    region_df.loc[region_df["n_cells"] < min_cells, list(FEATURES)] = np.nan  # too few cells for a stable mean
    return region_df.unstack("area")


def plot_region_comparison(cell_df=None, areas={"PL": "PL", "ACAd": "ACC", "ACAv": "ACC"}, min_cells=20,
                           ylabel="unique var (%)", colors=("royalblue", "crimson"), subject_line_color="grey",
                           subject_line_alpha=0.4, print_stats=True, axes=None):
    """One panel per feature: each subject's area means (grey lines) with mean ± SEM across subjects.

    Only subjects with >= min_cells cells in every area are plotted and tested. Defaults to the CPD cell table; pass
    the tuned cell table (and ylabel) for fraction tuned. Prints a paired t-test across subjects for each feature
    (first area minus second area). Returns axes.
    """
    if cell_df is None:
        cell_df = get_cpd_cell_df()
    region_df = get_region_df(cell_df, areas=areas, min_cells=min_cells)
    area_order = list(dict.fromkeys(areas.values()))  # e.g. ["PL", "ACC"]
    a, b = area_order[:2]
    x = np.arange(len(area_order))
    if axes is None:
        _, axes = plt.subplots(1, len(FEATURES), figsize=(2.8, 2.5), sharey=True)
    stats_rows = []
    for ax, feature, color in zip(axes, FEATURES, colors):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="k", linestyle="--", alpha=0.5)
        subject_means = region_df[feature][area_order].dropna()  # subjects x areas
        for _, means in subject_means.iterrows():
            ax.plot(x, means.to_numpy(), color=subject_line_color, alpha=subject_line_alpha, lw=1.5)
        ax.errorbar(x, subject_means.mean(), yerr=subject_means.sem(), fmt="o", color=color, ms=7, lw=2.5)
        ax.set_xticks(x, area_order)
        ax.set_xlim(-0.4, len(area_order) - 0.6)
        ax.set_title(feature.replace("_", "-"), fontsize=9)
        # paired t-test across subjects
        diff = subject_means[a] - subject_means[b]
        t_stat, p_val = stats.ttest_rel(subject_means[a], subject_means[b])
        stats_rows.append({"feature": feature, "n_subj": len(diff), a: subject_means[a].mean(),
                           b: subject_means[b].mean(), f"{a}-{b}": diff.mean(), "sd": diff.std(), "t": t_stat,
                           "p": p_val})
    axes[0].set_ylabel(ylabel)
    if print_stats:
        print(f"[{a} vs {b} | per-subject area means (min {min_cells} cells), paired t-test across subjects]")
        print(pd.DataFrame(stats_rows).round(4).to_string(index=False))
    return axes
