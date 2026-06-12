"""
Distance-to-goal vs place-direction neural encoding as a function of estimated anatomical position.

Joins the neGLM per-cell encoding readouts to Allen-CCF voxel coordinates (AP/DV/ML) pulled from
clusters.metrics, then tests for anatomical gradients. Two encoding readouts are supported, both
keyed by cluster_unique_ID and both reusing the machinery in neGLM.variance_explained_null:

  - continuous : per-cell unique variance (CPD, = unique Poisson D% from the dropped-feature models)
  - thresholded: per-cell boolean significant tuning to each feature (one-sided t-test of CPD > 0)

Anatomy convention (confirmed from the view geometry in anatomy.tracts):
  voxel.x -> AP (anterior-posterior),  voxel.y -> DV (dorsoventral; larger = more ventral),
  voxel.z -> ML (mediolateral; larger = more lateral).  Coords are returned in um (x25um voxels).

NB: within a subject the probe sits at a near-fixed mediolateral wall position, so ML barely varies
within subject (it is effectively a between-subject variable) while AP and DV vary meaningfully.
The per-subject (random-effects) gradient tests therefore carry ML with a near-zero within-subject
range -- inspect `within_subj_range_um` before trusting the ML rows, and use the pooled view for ML.

@peterdoohan
"""

# %% Imports
import re
import json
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

# %% Global Variables
from GridMaze.paths import EXPERIMENT_INFO_PATH

ALLEN_ATLAS_RESOLUTION = 25  # um per voxel
AXES = ["AP", "DV", "ML"]  # voxel.x, voxel.y, voxel.z
FEATURES = ("distance_to_goal", "place_direction")
TARGET_COLOURS = {"distance_to_goal": "crimson", "place_direction": "royalblue", "selectivity_diff": "0.3"}
FEATURE_CMAPS = {"distance_to_goal": "Blues", "place_direction": "Reds"}  # 2D-map sequential colormaps

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as input_file:
    SUBJECT_IDS = json.load(input_file)

# %% Anatomy lookup


def get_anatomy_df():
    """Per-cell anatomy table indexed by cluster_unique_ID (single units only).

    Columns: subject_ID, AP, DV, ML (all um, Allen CCF), region (acronym with layer stripped),
    layer (raw token, e.g. "5", "6a", "2/3"), layer_group ("L2/3"/"L5"/"L6"), depth_class
    ("superficial"/"deep"). One row per (cell, session) -- matching the neGLM CPD index.
    """
    sessions = gs.get_maze_sessions(with_data=["cluster_metrics"], must_have_data=True)
    if not isinstance(sessions, list):
        sessions = [sessions]
    rows = []
    for session in sessions:
        cm = session.cluster_metrics
        su = cm[cm.single_unit]
        uids = convert.cluster_IDs2scluster_unique_IDs(session.session_info, su.cluster_ID.to_numpy())
        acronym = su[("region", "acronym")].astype(str)
        region = acronym.str.replace(r"([A-Za-z]+).*", r"\1", regex=True)  # "ACAd5" -> "ACAd"
        layer = acronym.str.extract(r"[A-Za-z]+(.*)$")[0].fillna("")  # "ACAd5" -> "5", "PL2/3" -> "2/3"
        layer_group = layer.map(_layer_group)
        rows.append(
            pd.DataFrame(
                {
                    "cluster_unique_ID": uids,
                    "subject_ID": session.subject_ID,
                    "AP": su[("voxel", "x")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "DV": su[("voxel", "y")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "ML": su[("voxel", "z")].to_numpy() * ALLEN_ATLAS_RESOLUTION,
                    "region": region.to_numpy(),
                    "layer": layer.to_numpy(),
                    "layer_group": layer_group.to_numpy(),
                    "depth_class": layer_group.map(_depth_class).to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).set_index("cluster_unique_ID")


def _layer_group(layer):
    """Map a raw layer token ("5", "6a", "2/3") to an mPFC layer group (agranular: no L1/L4)."""
    if not layer:
        return np.nan
    head = layer[0]
    if head in "123":
        return "L2/3"
    if head == "5":
        return "L5"
    if head == "6":
        return "L6"
    return np.nan


def _depth_class(layer_group):
    if layer_group == "L2/3":
        return "superficial"
    if layer_group in ("L5", "L6"):
        return "deep"
    return np.nan


# %% Encoding readouts joined to anatomy


def get_cpd_cell_df(cpd_df=None, anatomy_df=None, r2_thres=0.075, outlier_thres=90):
    """Per-cell continuous readout: unique variance (CPD %) for each feature + anatomy.

    Adds `selectivity_diff` = distance_to_goal - place_direction (CPD %, >0 => distance-preferring).
    """
    if cpd_df is None:
        cpd_df = ven.get_cpd_df(ven.load_data(), r2_thres=r2_thres, outlier_thres=outlier_thres)
    if anatomy_df is None:
        anatomy_df = get_anatomy_df()
    cpd = cpd_df.reset_index().set_index("cluster_unique_ID")[list(FEATURES)]
    df = anatomy_df.join(cpd, how="inner")
    df["selectivity_diff"] = df[FEATURES[0]] - df[FEATURES[1]]
    return df


def get_tuned_cell_df(tuned_df=None, anatomy_df=None, r2_thres=0.075, alpha=0.01, mc_method=None, base="all_single_units"):
    """Per-cell thresholded readout: boolean significant tuning to each feature + anatomy.

    `base` sets the denominator for any fraction-tuned readout:
      - "all_single_units" (default): every single unit is kept; cells that fail the R2 fit gate (or
        are otherwise untested) are counted as untuned (False). Fractions are over all recorded units.
      - "well_fit": only cells passing the full-model R2 >= r2_thres gate (matches the CPD maps'
        population). Fractions are over well-fit cells only.
    """
    if tuned_df is None:
        tuned_df = ven.get_feature_tuned_df(ven.load_data(), r2_thres=r2_thres, alpha=alpha, mc_method=mc_method)
    if anatomy_df is None:
        anatomy_df = get_anatomy_df()
    tuned = tuned_df.reset_index().set_index("cluster_unique_ID")[list(FEATURES)]
    if base == "well_fit":
        return anatomy_df.join(tuned, how="inner")
    elif base == "all_single_units":
        df = anatomy_df.join(tuned, how="left")
        for feature in FEATURES:  # absent/untested cells -> untuned (avoids fillna object-downcast)
            df[feature] = df[feature].eq(True)
        return df
    raise ValueError(f"Invalid base: {base!r} (use 'all_single_units' or 'well_fit')")


# %% Gradient statistics (random effects: subject = unit of replication)


def cpd_gradient_stats(
    cell_df=None,
    method="spearman",
    targets=("distance_to_goal", "place_direction", "selectivity_diff"),
    min_cells=10,
    print_stats=True,
):
    """For each (axis, target): per-subject corr(coord, encoding), then one-sample t across subjects.

    `selectivity_diff` is the headline -- a non-zero slope means the *balance* between distance and
    place encoding shifts along that anatomical axis.  p-values FDR-corrected across all rows.
    """
    if cell_df is None:
        cell_df = get_cpd_cell_df()
    ranges = _within_subject_ranges(cell_df)
    results = []
    for axis in AXES:
        for target in targets:
            rs = _per_subject_corr(cell_df, axis, target, method, min_cells)
            results.append({"axis": axis, "target": target, **_aggregate(rs), "within_subj_range_um": ranges[axis]})
    out = _fdr(pd.DataFrame(results))
    if print_stats:
        print(f"[CPD gradient | {method} corr, random-effects across subjects]")
        print(out.round(4).to_string(index=False))
    return out


def tuned_gradient_stats(cell_df=None, min_cells=10, print_stats=True):
    """Per-subject point-biserial corr(axis position, P(tuned)) for each feature; t across subjects.

    Positive r => cells tuned to that feature sit at larger coordinate values (more posterior /
    ventral / lateral).  p-values FDR-corrected across all rows.
    """
    if cell_df is None:
        cell_df = get_tuned_cell_df()
    ranges = _within_subject_ranges(cell_df)
    results = []
    for axis in AXES:
        for feature in FEATURES:
            rs = []
            for _, sub in cell_df.groupby("subject_ID"):
                if sub[axis].std() == 0 or len(sub) < min_cells or sub[feature].nunique() < 2:
                    continue
                rs.append(stats.pointbiserialr(sub[feature].astype(int), sub[axis])[0])
            results.append(
                {"feature": feature, "axis": axis, **_aggregate(np.asarray(rs)), "within_subj_range_um": ranges[axis]}
            )
    out = _fdr(pd.DataFrame(results))
    if print_stats:
        print("[Thresholded gradient | point-biserial corr(position, P(tuned)), random-effects]")
        print(out.round(4).to_string(index=False))
    return out


def tuned_selectivity_contrast(cell_df=None, min_group=3, print_stats=True):
    """Among single-feature cells, mean anatomical-position difference (distance-only - place-only).

    Per subject: mean(axis | distance-tuned-only) - mean(axis | place-tuned-only), in um; then a
    one-sample t across subjects.  Direct test of whether the two cell classes are anatomically
    segregated along each axis.  p-values FDR-corrected across axes.
    """
    if cell_df is None:
        cell_df = get_tuned_cell_df()
    f_dist, f_place = FEATURES
    results = []
    for axis in AXES:
        diffs = []
        for _, sub in cell_df.groupby("subject_ID"):
            only_dist = sub[sub[f_dist] & ~sub[f_place]][axis]
            only_place = sub[sub[f_place] & ~sub[f_dist]][axis]
            if len(only_dist) < min_group or len(only_place) < min_group:
                continue
            diffs.append(only_dist.mean() - only_place.mean())
        agg = _aggregate(np.asarray(diffs))
        results.append({"axis": axis, "n_subj": agg["n_subj"], "mean_pos_diff_um": agg["mean"], "sem": agg["sem"], "t": agg["t"], "p": agg["p"]})
    out = _fdr(pd.DataFrame(results))
    if print_stats:
        print("[Thresholded selectivity contrast | distance-only minus place-only position (um)]")
        print(out.round(3).to_string(index=False))
    return out


def region_summary(cpd_cell_df=None, tuned_cell_df=None, min_cells=10, print_stats=True):
    """Per-region (PL/ACAv/ACAd/MOs) mean CPD and fraction tuned for each feature, for interpretation."""
    if cpd_cell_df is None:
        cpd_cell_df = get_cpd_cell_df()
    if tuned_cell_df is None:
        tuned_cell_df = get_tuned_cell_df()
    n = cpd_cell_df.groupby("region").size()
    keep = n[n >= min_cells].index
    cpd = cpd_cell_df[cpd_cell_df.region.isin(keep)].groupby("region")[list(FEATURES)].mean().add_suffix("_cpd%")
    frac = tuned_cell_df[tuned_cell_df.region.isin(keep)].groupby("region")[list(FEATURES)].mean().add_suffix("_frac_tuned")
    out = pd.concat([n.rename("n_cells"), cpd, frac], axis=1).loc[keep]
    if print_stats:
        print("[Per-region summary]")
        print(out.round(3).to_string())
    return out


def layer_stats(
    cpd_cell_df=None,
    tuned_cell_df=None,
    region=None,
    contrasts=(("superficial", "deep"), ("L5", "L6")),
    print_stats=True,
):
    """Pooled cell-level layer comparison: CPD (Mann-Whitney U) and fraction tuned (two-proportion z).

    DESCRIPTIVE ONLY. Layer is severely subject-confounded (L2/3 = subject m8 only), so a
    superficial-vs-deep difference cannot be separated from subject identity -- check `n_subj_a` /
    `n_subj_b`: if either ~1 the contrast is between-subject, not between-layer. Restrict to a region
    (e.g. region="PL") to control region; use layer_subject_stats for the within-subject L5/L6 test.
    p-values FDR-corrected across all rows.
    """
    from statsmodels.stats.proportion import proportions_ztest

    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    cpd = cpd_cell_df if region is None else cpd_cell_df[cpd_cell_df.region == region]
    tuned = tuned_cell_df if region is None else tuned_cell_df[tuned_cell_df.region == region]

    rows = []
    for a, b in contrasts:
        col = _layer_col(a)
        for feature in FEATURES:
            ca, cb = cpd[cpd[col] == a], cpd[cpd[col] == b]
            ta, tb = tuned[tuned[col] == a], tuned[tuned[col] == b]
            if min(len(ca), len(cb)) == 0:
                continue
            _, p_cpd = stats.mannwhitneyu(ca[feature], cb[feature])
            _, p_tuned = proportions_ztest(
                [int(ta[feature].sum()), int(tb[feature].sum())], [len(ta), len(tb)]
            )
            rows.append(
                {"contrast": f"{a} vs {b}", "feature": feature, "readout": "CPD%",
                 "val_a": ca[feature].median(), "val_b": cb[feature].median(), "p": p_cpd,
                 "n_a": len(ca), "n_b": len(cb), "n_subj_a": ca.subject_ID.nunique(), "n_subj_b": cb.subject_ID.nunique()}
            )
            rows.append(
                {"contrast": f"{a} vs {b}", "feature": feature, "readout": "frac_tuned",
                 "val_a": ta[feature].mean(), "val_b": tb[feature].mean(), "p": p_tuned,
                 "n_a": len(ta), "n_b": len(tb), "n_subj_a": ta.subject_ID.nunique(), "n_subj_b": tb.subject_ID.nunique()}
            )
    out = _fdr(pd.DataFrame(rows))
    if print_stats:
        print(f"[Layer comparison | pooled cell-level, region={region or 'all'}]  (a = first group, b = second)")
        print("  subject x layer_group (confound check):")
        print(pd.crosstab(cpd.subject_ID, cpd.layer_group).to_string().replace("\n", "\n  "))
        print(out.round(4).to_string(index=False))
    return out


def layer_subject_stats(cpd_cell_df=None, tuned_cell_df=None, groups=("L5", "L6"), min_cells=10, print_stats=True):
    """Within-subject layer contrast (default L5 vs L6) -- the only layer test with paired structure.

    Per subject that has >= min_cells in BOTH groups: mean CPD and fraction tuned per group; then a
    paired t-test across those subjects. Reports n_subj (the pairs available). L2/3 has no within-
    subject pair so it cannot be tested this way.
    """
    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    a, b = groups
    rows = []
    for readout, df in (("CPD%", cpd_cell_df), ("frac_tuned", tuned_cell_df)):
        for feature in FEATURES:
            pa, pb = [], []
            for _, sub in df.groupby("subject_ID"):
                ga, gb = sub[sub.layer_group == a][feature], sub[sub.layer_group == b][feature]
                if len(ga) < min_cells or len(gb) < min_cells:
                    continue
                pa.append(ga.mean())
                pb.append(gb.mean())
            n = len(pa)
            t, p = stats.ttest_rel(pa, pb) if n >= 2 else (np.nan, np.nan)
            rows.append({"readout": readout, "feature": feature, f"mean_{a}": np.mean(pa) if n else np.nan,
                         f"mean_{b}": np.mean(pb) if n else np.nan, "t": t, "p": p, "n_subj": n})
    out = pd.DataFrame(rows)
    if print_stats:
        print(f"[Within-subject {a} vs {b} | paired t across subjects with >= {min_cells} cells in both]")
        print(out.round(4).to_string(index=False))
    return out


def plane_gradient_stats(cpd_cell_df=None, tuned_cell_df=None, min_cells=20, bin_um=100,
                         min_bin_cells=10, n_perms=1000, seed=0, print_stats=True):
    """Test for a planar AP x DV gradient in each encoding readout (random effects: subject).

    Option 1 -- per-subject planar regression `metric ~ AP + DV`: one-sample t-tests on each slope
    (b_AP_p, b_DV_p) and a one-sample Hotelling's T^2 on the per-subject (b_AP, b_DV) vectors
    (hotelling_F/p) testing for any non-zero mean gradient; reports the mean gradient magnitude
    (grad_mag_per_mm) and `direction` (where the metric increases).
    Option 2 -- within-subject permutation null (shuffle the metric within each subject, preserving
    each subject's spatial sampling): perm_grad_p on the magnitude of the mean gradient vector, and
    Moran's I of the binned map (moran_I) with moran_p for any spatial autocorrelation.
    Slopes are in %/mm (prob/mm for fraction-tuned). One row per (readout, target); hotelling/perm/
    moran p-values are FDR-corrected across rows. Returns the summary df.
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
    rows = [
        _plane_gradient_one(df, target, readout, min_cells, bin_um, min_bin_cells, n_perms, seed + i)
        for i, (readout, df, target) in enumerate(specs)
    ]
    out = pd.DataFrame(rows)
    for col in ("hotelling_p", "perm_grad_p", "moran_p"):
        valid = out[col].notna()
        out[col + "_fdr"] = np.nan
        if valid.any():
            out.loc[valid, col + "_fdr"] = multipletests(out.loc[valid, col].values, method="fdr_bh")[1]
    if print_stats:
        print("[Planar AP x DV gradient | per-subject regression + Hotelling T^2 & within-subject perm null]")
        print(f"  random effects across subjects; slopes %/mm (prob/mm for frac); n_perms={n_perms}")
        cols = ["readout", "target", "n_subj", "b_AP_per_mm", "b_DV_per_mm", "b_AP_p", "b_DV_p",
                "grad_mag_per_mm", "direction", "hotelling_F", "hotelling_p", "hotelling_p_fdr",
                "perm_grad_p", "moran_I", "moran_p", "moran_p_fdr"]
        print(out[cols].round(4).to_string(index=False))
    return out


def _plane_gradient_one(cell_df, target, readout, min_cells, bin_um, min_bin_cells, n_perms, seed):
    ap, dv = cell_df["AP"].to_numpy(), cell_df["DV"].to_numpy()
    y = cell_df[target].astype(float).to_numpy()
    subj = cell_df["subject_ID"].to_numpy()
    groups = [np.where(subj == s)[0] for s in pd.unique(subj)]
    # qualifying subjects for the per-subject regression (enough cells + AP & DV spread)
    qual = []
    for g in groups:
        if len(g) < min_cells or np.ptp(ap[g]) == 0 or np.ptp(dv[g]) == 0:
            continue
        qual.append((g, np.linalg.pinv(np.column_stack([np.ones(len(g)), ap[g], dv[g]]))))
    base = dict(readout=readout, target=target, n_subj=len(qual), b_AP_per_mm=np.nan, b_DV_per_mm=np.nan,
                b_AP_p=np.nan, b_DV_p=np.nan, grad_mag_per_mm=np.nan, direction="", hotelling_F=np.nan,
                hotelling_p=np.nan, perm_grad_p=np.nan, moran_I=np.nan, moran_p=np.nan)
    if len(qual) < 3:
        return base

    def slopes_of(yv):  # per-subject [b_AP, b_DV] in metric-units / um
        return np.array([(Xpinv @ yv[g])[1:3] for g, Xpinv in qual])

    slopes = slopes_of(y)
    mean_vec = slopes.mean(0)
    grad_mag = float(np.hypot(*mean_vec))
    _, b_AP_p = stats.ttest_1samp(slopes[:, 0], 0)
    _, b_DV_p = stats.ttest_1samp(slopes[:, 1], 0)
    hot_F, hot_p = _hotelling_onesample(slopes)

    # binned map (same binning as get_2d_grid) for Moran's I
    ap_edges, dv_edges = _um_edges(ap, bin_um), _um_edges(dv, bin_um)
    ai = np.clip(np.digitize(ap, ap_edges) - 1, 0, len(ap_edges) - 2)
    di = np.clip(np.digitize(dv, dv_edges) - 1, 0, len(dv_edges) - 2)
    shape = (len(ap_edges) - 1, len(dv_edges) - 1)
    obs_moran = _morans_I(_bin_mean(ai, di, y, shape, min_bin_cells))

    # within-subject permutation null (one shuffle drives both statistics)
    rng = np.random.default_rng(seed)
    null_grad, null_moran = np.empty(n_perms), np.empty(n_perms)
    for k in range(n_perms):
        yp = y.copy()
        for g in groups:
            yp[g] = rng.permutation(yp[g])
        null_grad[k] = np.hypot(*slopes_of(yp).mean(0))
        null_moran[k] = _morans_I(_bin_mean(ai, di, yp, shape, min_bin_cells))
    perm_grad_p = (np.sum(null_grad >= grad_mag) + 1) / (n_perms + 1)
    moran_p = (np.nansum(null_moran >= obs_moran) + 1) / (n_perms + 1) if np.isfinite(obs_moran) else np.nan

    base.update(b_AP_per_mm=mean_vec[0] * 1000, b_DV_per_mm=mean_vec[1] * 1000, b_AP_p=b_AP_p, b_DV_p=b_DV_p,
                grad_mag_per_mm=grad_mag * 1000, hotelling_F=hot_F, hotelling_p=hot_p,
                direction=f"{'post' if mean_vec[0] > 0 else 'ant'}-{'vent' if mean_vec[1] > 0 else 'dors'}",
                perm_grad_p=perm_grad_p, moran_I=obs_moran, moran_p=moran_p)
    return base


# %% Helpers


def _per_subject_corr(cell_df, axis, target, method, min_cells):
    rs = []
    for _, sub in cell_df.groupby("subject_ID"):
        if sub[axis].std() == 0 or len(sub) < min_cells:
            continue
        if method == "spearman":
            r = stats.spearmanr(sub[axis], sub[target])[0]
        elif method == "pearson":
            r = stats.pearsonr(sub[axis], sub[target])[0]
        else:
            raise ValueError(f"Invalid method: {method}")
        rs.append(r)
    return np.asarray(rs)


def _aggregate(values):
    """Mean +/- SEM and one-sample t-test (vs 0) over a per-subject vector."""
    values = values[~np.isnan(values)]
    n = len(values)
    if n < 2:
        return {"n_subj": n, "mean": np.nan, "sem": np.nan, "t": np.nan, "p": np.nan}
    t, p = stats.ttest_1samp(values, 0)
    return {"n_subj": n, "mean": values.mean(), "sem": values.std(ddof=1) / np.sqrt(n), "t": t, "p": p}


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


def _bin_mean(ai, di, y, shape, min_cells):
    """Per-bin mean of y on a 2D grid (NaN where fewer than min_cells); matches get_2d_grid binning."""
    sums, counts = np.zeros(shape), np.zeros(shape)
    np.add.at(sums, (ai, di), y)
    np.add.at(counts, (ai, di), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts >= min_cells, sums / counts, np.nan)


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


def _morans_I(grid):
    """Queen-adjacency (8-neighbour) Moran's I over the finite bins of a 2D grid (NaN = empty)."""
    mask = np.isfinite(grid)
    idx = np.argwhere(mask)
    if len(idx) < 3:
        return np.nan
    vals = grid[mask]
    z = vals - vals.mean()
    pos = {(r, c): i for i, (r, c) in enumerate(idx)}
    num, w = 0.0, 0
    for (r, c), i in pos.items():
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = pos.get((r + dr, c + dc))
                if j is not None:
                    num += z[i] * z[j]
                    w += 1
    denom = (z ** 2).sum()
    return float((len(z) / w) * (num / denom)) if w and denom else np.nan


def _layer_col(value):
    """Which anatomy column a contrast value lives in."""
    if value in ("superficial", "deep"):
        return "depth_class"
    if value in ("L2/3", "L5", "L6"):
        return "layer_group"
    raise ValueError(f"Unknown layer contrast value: {value}")


def _within_subject_ranges(cell_df):
    """Mean across subjects of (max - min) coordinate, um. Flags axes with no within-subject spread."""
    return {axis: cell_df.groupby("subject_ID")[axis].agg(lambda x: x.max() - x.min()).mean() for axis in AXES}


def _fdr(stats_df, method="fdr_bh"):
    valid = stats_df["p"].notna()
    stats_df["p_fdr"] = np.nan
    if valid.any():
        stats_df.loc[valid, "p_fdr"] = multipletests(stats_df.loc[valid, "p"].values, method=method)[1]
    return stats_df


# %% Plotting (draws to axes; never saves)


def plot_cpd_gradient(cell_df=None, targets=FEATURES, n_bins=6, axes=None):
    """Binned mean CPD (+/- SEM) vs each anatomical axis; one line per target, one subplot per axis.

    Pool-across-cells descriptive view. Pass targets=("selectivity_diff",) for the distance-vs-place
    balance, or the default (both features) to see each gradient. Use plot_subject_gradient for the
    per-subject (random-effects) version behind cpd_gradient_stats.
    """
    if cell_df is None:
        cell_df = get_cpd_cell_df()
    if isinstance(targets, str):
        targets = (targets,)
    if axes is None:
        _, axes = plt.subplots(1, len(AXES), figsize=(3 * len(AXES), 2.6), sharey=True)
    for ax, axis in zip(np.atleast_1d(axes), AXES):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="k", linestyle="--", alpha=0.4)
        bins = pd.qcut(cell_df[axis], q=n_bins, duplicates="drop")
        centres = cell_df.groupby(bins, observed=True)[axis].mean()
        for target in targets:
            grouped = cell_df.groupby(bins, observed=True)[target]
            ax.errorbar(centres, grouped.mean(), yerr=grouped.sem(), marker="o", lw=1.5,
                        color=TARGET_COLOURS.get(target), label=target)
        ax.set_xlabel(f"{axis} (um)")
    np.atleast_1d(axes)[0].set_ylabel("unique variance (%)")
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    return axes


def plot_subject_gradient(cell_df=None, axis="DV", targets=FEATURES, n_bins=6, axes=None):
    """Per-subject binned CPD vs one axis (faint lines) + across-subject mean (bold), one panel/target.

    This is the visual behind cpd_gradient_stats: each grey line is one subject's gradient, the bold
    line is the random-effects mean. Defaults to DV, the axis carrying the suggestive place effect.
    """
    if cell_df is None:
        cell_df = get_cpd_cell_df()
    if isinstance(targets, str):
        targets = (targets,)
    if axes is None:
        _, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets), 2.8), sharex=True)
    edges = np.linspace(cell_df[axis].min(), cell_df[axis].max(), n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    for ax, target in zip(np.atleast_1d(axes), targets):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="k", linestyle="--", alpha=0.3)
        curves = []
        for _, sub in cell_df.groupby("subject_ID"):
            binned = sub.groupby(pd.cut(sub[axis], edges, include_lowest=True), observed=False)[target].mean()
            ax.plot(centres, binned.to_numpy(), color="grey", alpha=0.4, lw=1)
            curves.append(binned.to_numpy())
        ax.plot(centres, np.nanmean(np.vstack(curves), axis=0), color=TARGET_COLOURS.get(target, "C3"), lw=2.5)
        ax.set_title(target, fontsize=9)
        ax.set_xlabel(f"{axis} (um)")
    np.atleast_1d(axes)[0].set_ylabel("unique variance (%)")
    return axes


def plot_region_summary(cpd_cell_df=None, tuned_cell_df=None, min_cells=10, regions=("PL", "ACAv", "ACAd", "MOs"), axes=None):
    """Grouped bars: per-region mean CPD (left) and fraction tuned (right), distance vs place."""
    if cpd_cell_df is None:
        cpd_cell_df = get_cpd_cell_df()
    if tuned_cell_df is None:
        tuned_cell_df = get_tuned_cell_df()
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(7, 3))
    n = cpd_cell_df.groupby("region").size()
    order = [r for r in regions if r in n.index and n[r] >= min_cells]
    colours = dict(zip(FEATURES, ("crimson", "royalblue")))
    panels = [
        ("mean unique variance (%)", cpd_cell_df.groupby("region")[list(FEATURES)].mean()),
        ("fraction tuned", tuned_cell_df.groupby("region")[list(FEATURES)].mean()),
    ]
    x = np.arange(len(order))
    for ax, (ylabel, table) in zip(np.atleast_1d(axes), panels):
        ax.spines[["top", "right"]].set_visible(False)
        for i, feature in enumerate(FEATURES):
            ax.bar(x + (i - 0.5) * 0.4, table.loc[order, feature], width=0.4, color=colours[feature], alpha=0.8, label=feature)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}\n(n={n[r]})" for r in order], fontsize=8)
        ax.set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    return axes


def plot_layers(cpd_cell_df=None, tuned_cell_df=None, region=None, order=("L2/3", "L5", "L6"), axes=None):
    """Grouped bars by layer group: mean CPD (left) and fraction tuned (right), distance vs place.

    Pass region="PL" to view layers within one region (the only region with L2/3 sampled). x-labels
    carry per-layer cell counts -- watch for groups with cells from a single subject (see layer_stats).
    """
    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    cpd = cpd_cell_df if region is None else cpd_cell_df[cpd_cell_df.region == region]
    tuned = tuned_cell_df if region is None else tuned_cell_df[tuned_cell_df.region == region]
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(7, 3))
    n = cpd.groupby("layer_group").size()
    groups = [g for g in order if g in n.index]
    colours = dict(zip(FEATURES, ("crimson", "royalblue")))
    panels = [
        ("mean unique variance (%)", cpd.groupby("layer_group")[list(FEATURES)].mean()),
        ("fraction tuned", tuned.groupby("layer_group")[list(FEATURES)].mean()),
    ]
    x = np.arange(len(groups))
    for ax, (ylabel, table) in zip(np.atleast_1d(axes), panels):
        ax.spines[["top", "right"]].set_visible(False)
        for i, feature in enumerate(FEATURES):
            ax.bar(x + (i - 0.5) * 0.4, table.loc[groups, feature], width=0.4, color=colours[feature], alpha=0.8, label=feature)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={int(n[g])})" for g in groups], fontsize=8)
        ax.set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    np.atleast_1d(axes)[0].figure.suptitle(f"layers (region={region or 'all'})", fontsize=9)
    return axes


def plot_tuned_gradient(cell_df=None, n_bins=6, axes=None):
    """Fraction of cells tuned to each feature vs each anatomical axis, one subplot per axis."""
    if cell_df is None:
        cell_df = get_tuned_cell_df()
    if axes is None:
        _, axes = plt.subplots(1, len(AXES), figsize=(3 * len(AXES), 2.6), sharey=True)
    colours = dict(zip(FEATURES, ("crimson", "royalblue")))
    for ax, axis in zip(np.atleast_1d(axes), AXES):
        ax.spines[["top", "right"]].set_visible(False)
        bins = pd.qcut(cell_df[axis], q=n_bins, duplicates="drop")
        centres = cell_df.groupby(bins, observed=True)[axis].mean()
        for feature in FEATURES:
            frac = cell_df.groupby(bins, observed=True)[feature].mean()
            ax.plot(centres, frac, marker="o", lw=1.5, color=colours[feature], label=feature)
        ax.set_xlabel(f"{axis} (um)")
    np.atleast_1d(axes)[0].set_ylabel("fraction tuned")
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    return axes


def plot_summary(cpd_cell_df=None, tuned_cell_df=None, dv_axis="DV", fig=None):
    """One figure stacking every gradient plot -- the visual counterpart of summary().

    Rows: region bars (CPD | fraction tuned) -> CPD vs AP/DV/ML -> tuned-fraction vs AP/DV/ML ->
    per-subject view along `dv_axis`. Builds the cell tables itself if not supplied.
    """
    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    if fig is None:
        fig = plt.figure(figsize=(10, 11))
    grid = fig.add_gridspec(4, 6, hspace=0.7, wspace=0.55)
    row0 = [fig.add_subplot(grid[0, 0:3]), fig.add_subplot(grid[0, 3:6])]
    row1 = [fig.add_subplot(grid[1, c : c + 2]) for c in (0, 2, 4)]
    row2 = [fig.add_subplot(grid[2, c : c + 2]) for c in (0, 2, 4)]
    row3 = [fig.add_subplot(grid[3, 0:3]), fig.add_subplot(grid[3, 3:6])]

    plot_region_summary(cpd_cell_df, tuned_cell_df, axes=row0)
    plot_cpd_gradient(cpd_cell_df, axes=row1)
    plot_tuned_gradient(tuned_cell_df, axes=row2)
    plot_subject_gradient(cpd_cell_df, axis=dv_axis, axes=row3)

    row0[0].set_title("region: unique variance", fontsize=9, fontweight="bold")
    row0[1].set_title("region: fraction tuned", fontsize=9, fontweight="bold")
    row1[0].set_title("CPD vs anatomy (pooled)", fontsize=9, fontweight="bold", loc="left")
    row2[0].set_title("fraction tuned vs anatomy", fontsize=9, fontweight="bold", loc="left")
    for ax in row3:
        ax.set_title(f"{ax.get_title()} ({dv_axis}, per subject)", fontsize=9)
    fig.suptitle("distance-to-goal vs place-direction encoding along anatomy", fontweight="bold")
    return fig


# %% 2D anatomical maps (AP x DV, pooled across subjects in Allen-CCF space)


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


def plot_2d_summary(cpd_cell_df=None, tuned_cell_df=None, bin_um=100, min_cells=10, min_subjects=2,
                    smooth=0.5, show_regions=True, fig=None):
    """AP x DV panel grid: distance & place CPD (shared scale), selectivity_diff, fraction tuned, coverage.

    Top row = unique variance (distance | place | distance-minus-place). Bottom row = fraction tuned
    (distance | place) + cell-count coverage. Raise min_subjects (e.g. 2) to blank single-subject bins.
    """
    if cpd_cell_df is None or tuned_cell_df is None:
        anatomy_df = get_anatomy_df()
        cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df) if cpd_cell_df is None else cpd_cell_df
        tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df) if tuned_cell_df is None else tuned_cell_df
    if fig is None:
        fig = plt.figure(figsize=(12, 7))
    axes = fig.subplots(2, 3)
    kw = dict(bin_um=bin_um, min_cells=min_cells, min_subjects=min_subjects)

    def grid(df, metric):  # bin + optionally smooth (coverage panel below stays raw)
        g = get_2d_grid(df, metric, **kw)
        if smooth:
            g["mean"] = _smooth_grid(g["mean"], smooth)
        return g

    f_dist, f_place = FEATURES
    cmap_dist, cmap_place = FEATURE_CMAPS[f_dist], FEATURE_CMAPS[f_place]
    g_dist, g_place = grid(cpd_cell_df, f_dist), grid(cpd_cell_df, f_place)
    cpd_vmax = np.nanmax([np.nanmax(g_dist["mean"]), np.nanmax(g_place["mean"])])  # shared CPD scale
    _draw_map(axes[0, 0], g_dist, "unique var (%)", cmap_dist, vmin=0, vmax=cpd_vmax, title="distance-to-goal CPD")
    _draw_map(axes[0, 1], g_place, "unique var (%)", cmap_place, vmin=0, vmax=cpd_vmax, title="place-direction CPD")
    g_sel = grid(cpd_cell_df, "selectivity_diff")
    sel_span = np.nanmax(np.abs(g_sel["mean"]))
    _draw_map(axes[0, 2], g_sel, "dist - place (%)", "RdBu", vmin=-sel_span, vmax=sel_span,
              title="selectivity (dist - place)")

    _draw_map(axes[1, 0], grid(tuned_cell_df, f_dist), "fraction tuned", cmap_dist, title="distance-to-goal tuned")
    _draw_map(axes[1, 1], grid(tuned_cell_df, f_place), "fraction tuned", cmap_place, title="place-direction tuned")
    coverage = get_2d_grid(tuned_cell_df, f_dist, bin_um=bin_um, min_cells=0, min_subjects=0)
    coverage["mean"] = np.where(coverage["count"] > 0, coverage["count"], np.nan)
    _draw_map(axes[1, 2], coverage, "cells / bin", "Greys", title="cell counts")
    if show_regions:
        ml = float(np.median(cpd_cell_df["ML"]))
        for i, ax in enumerate(axes.flat):
            overlay_regions(ax, ml_um=ml, label=(i == 5))  # label only on the cell-counts panel
    fig.tight_layout()
    return fig


# %% Allen-atlas region boundaries on the AP x DV plane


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


# %% Run everything


def summary():
    """Build both cell tables once and print all gradient statistics."""
    anatomy_df = get_anatomy_df()
    cpd_cell_df = get_cpd_cell_df(anatomy_df=anatomy_df)
    tuned_cell_df = get_tuned_cell_df(anatomy_df=anatomy_df)
    print(f"n single-unit-sessions with anatomy: {len(anatomy_df)}")
    print(f"  in CPD readout: {len(cpd_cell_df)} | in thresholded readout: {len(tuned_cell_df)}\n")
    cpd_gradient_stats(cpd_cell_df)
    print()
    tuned_gradient_stats(tuned_cell_df)
    print()
    tuned_selectivity_contrast(tuned_cell_df)
    print()
    region_summary(cpd_cell_df, tuned_cell_df)
    return cpd_cell_df, tuned_cell_df
