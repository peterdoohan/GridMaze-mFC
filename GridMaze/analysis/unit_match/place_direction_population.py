"""
Do neurons matched across mazes keep their tuning to maze structure when the structure moves? Going from maze_1 to
maze_2, about half the dead ends and decision points move, so some place-directions keep their location but change
their structural role (e.g. a corridor that led to a dead end now leads to a junction). For each matched neuron we fit
its maze A place-direction map with rule-generated structural features (maze/structural_features.py), then predict its
maze B map two ways on the place-directions shared by both mazes:
    - allocentric: its maze A rate at the same place-direction (its map kept in place)
    - new role: its maze A structural weights applied to maze B's features (its structural tuning on the new layout)
A pooled regression of maze B maps on both predictions asks whether structural tuning is re-expressed on the new
layout (new role weight), over and above allocentric carry-over. Significance comes from a bootstrap over animals,
with neuron identity shuffled within animal as the null. The rooms maze is left out: its towers inside rooms have 3-4
exits without being real decision points, and it has no dead ends.
In this file: matched maps (tracked neurons), the transfer regression, bootstrap statistics and plotting.
Cell-level remapping (cross-maze map correlations) is in place_direction.py.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import networkx as nx
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import zscore
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests

from GridMaze.maze import representations as mr
from GridMaze.maze import plotting as mp
from GridMaze.maze import structural_features as sf
from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import filter as filt
from GridMaze.analysis.neGLM import get_input_data as gid
from GridMaze.analysis.place_direction import bases as pdb
from GridMaze.analysis.unit_match import get_across_maze_matches as umm

# %% Matched maps


def get_matched_maps_df(maze_pair=("maze_1", "maze_2"), min_split_half_corr=0.3):
    """
    Place-direction maps of neurons matched across a maze pair. UnitMatch pairs single units across every pair of
    valid days (get_across_maze_matches.py), so one neuron can appear in many pairs. Pairs where both units pass the
    place-direction split-half filter are joined into tracks (connected components of the match graph), tracks with
    two clusters from the same session (likely merges) are dropped, and each track's maps are averaged over its
    clusters in each maze. Maps come from the cached heatmaps in place_direction/bases.py (same filters as the paper's
    place-direction heatmaps, single units only), with unvisited place-directions filled with the map mean.
    Returns df [tracks x (maze, maze_position, direction)], index (subject_ID, track), each track named by its first
    maze A cluster.
    """
    maze_A, maze_B = maze_pair
    heatmaps = {maze: pdb.get_pd_heatmaps_df(maze) for maze in maze_pair}
    maps_by_maze = {maze: heatmaps[maze].drop(columns=pdb.METADATA_COLS, level=0) for maze in maze_pair}
    rows, index = [], []
    for subject_ID in sorted(heatmaps[maze_A][("subject_ID", "")].unique()):
        matches = umm.get_cross_maze_matches(
            subject_ID,
            maze_pair,
            single_units=True,
            tuning_metric="place_direction",
            min_split_half_corr=min_split_half_corr,
        )
        if matches is None:
            continue
        matches = [(a, b) for a, b in matches if a in heatmaps[maze_A].index and b in heatmaps[maze_B].index]
        match_graph = nx.Graph([((maze_A, a), (maze_B, b)) for a, b in matches])
        for track in nx.connected_components(match_graph):
            clusters = {maze: sorted(c for m, c in track if m == maze) for maze in maze_pair}
            # two clusters from the same session are likely a merge of two neurons
            sessions = pd.concat([heatmaps[maze].loc[clusters[maze], ("session_name", "")] for maze in maze_pair])
            if sessions.duplicated().any():
                continue
            maps = [maps_by_maze[maze].loc[clusters[maze]].mean() for maze in maze_pair]
            maps = [m.fillna(m.mean()) for m in maps]
            rows.append(pd.concat(maps, keys=maze_pair))
            index.append((subject_ID, clusters[maze_A][0]))
    matched_maps_df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["subject_ID", "track"]))
    matched_maps_df.columns.names = ["maze", "maze_position", "direction"]
    return matched_maps_df.sort_index(axis=1)


# %% Speed maps


def get_speed_maps_df(subject_IDs, maze_pair=("maze_1", "maze_2")):
    """
    Mean running speed at each place-direction for each animal and maze, over the days used for unit matching
    (umm.MAZE_PAIR2VALID_DAYS), with the frame filters of the place-direction heatmaps (navigation, moving, not at goal,
    within 30 steps of goal). Speed comes from the smoothed centroid position (neGLM/get_input_data.py). Sessions are
    loaded one at a time (serially: importing the preprocessing code in parallel workers clashes on a temp file).
    Unvisited place-directions are filled with the map mean.
    Returns df [animals x (maze, maze_position, direction)], index subject_ID.
    """
    valid_days = umm.MAZE_PAIR2VALID_DAYS[f"{maze_pair[0]}.{maze_pair[1]}"]
    rows = []
    for subject_ID in subject_IDs:
        maps = []
        for maze in maze_pair:
            speed_sums = []
            for day_on_maze in valid_days[maze]:
                try:
                    session = gs.get_maze_sessions(
                        subject_IDs=[subject_ID],
                        maze_names=[maze],
                        days_on_maze=[day_on_maze],
                        with_data=["navigation_df"],
                    )
                except FileNotFoundError:  # no session on this day
                    continue
                navigation_df = session.navigation_df.copy()
                navigation_df[("speed", "")] = gid._get_smoothed_movement_variables(navigation_df)[0]
                navigation_df = filt.filter_navigation_rates_df(navigation_df, max_steps_to_goal=30)
                position = navigation_df[("maze_position", "simple")]
                direction = navigation_df[("cardinal_movement_direction", "")]
                speed_sums.append(navigation_df[("speed", "")].groupby([position, direction]).agg(["sum", "count"]))
            total = pd.concat(speed_sums).groupby(level=[0, 1]).sum()
            simple_maze = mr.get_simple_maze(maze)
            place_directions = pd.MultiIndex.from_tuples(sorted(mr.get_maze_place_direction_pairs(simple_maze)))
            speed_map = (total["sum"] / total["count"]).reindex(place_directions)
            maps.append(speed_map.fillna(speed_map.mean()))
        rows.append(pd.concat(maps, keys=maze_pair))
    speed_maps_df = pd.DataFrame(rows, index=pd.Index(subject_IDs, name="subject_ID"))
    speed_maps_df.columns.names = ["maze", "maze_position", "direction"]
    return speed_maps_df


# %% Transfer regression


def _get_covariates_df(maze, place_directions, subject_ID, heading_position_covariates=False, speed_maps_df=None):
    """
    Nuisance covariates over place_directions of one maze: heading and position (sf.get_heading_position_df) and/or
    the animal's speed map. Returns df [place-directions x covariates], no columns if neither is used.
    """
    covariates = []
    if heading_position_covariates:
        covariates.append(sf.get_heading_position_df(mr.get_simple_maze(maze)).loc[place_directions])
    if speed_maps_df is not None:
        covariates.append(speed_maps_df.loc[subject_ID, maze].loc[place_directions].rename("speed"))
    return pd.concat(covariates, axis=1) if covariates else pd.DataFrame(index=place_directions)


def get_structural_maps_df(
    matched_maps_df,
    maze_A="maze_1",
    maze_B="maze_2",
    length_scale=1.5,
    alpha=1.0,
    heading_position_covariates=False,
    speed_maps_df=None,
    by_feature=False,
):
    """
    Structural part of each matched neuron's tuning: ridge weights (alpha) of its z-scored maze A map on structural
    features (standardised with maze A's mean and sd, features present in both mazes), applied to the features of both
    mazes. The maze A columns are the structural fit, the maze B columns the same tuning on the new layout. Covariates
    (heading and position, and/or each animal's speed map from get_speed_maps_df) are also in the fit and left out of
    the maps; fits are run per animal because speed maps differ between animals. With by_feature, each feature's part
    of the maps (its weight x its standardised values) is returned separately; the parts sum to the maps.
    Returns df [neurons x (maze, maze_position, direction)], same layout as matched_maps_df, with (landmark, flow) as
    extra leading column levels if by_feature.
    """
    maps = {maze: matched_maps_df[maze] for maze in (maze_A, maze_B)}
    features = {
        maze: sf.get_structural_features_df(mr.get_simple_maze(maze), length_scale).loc[maps[maze].columns]
        for maze in maps
    }
    keep = features[maze_A].columns[(features[maze_A].std() > 0) & (features[maze_B].std() > 0)]
    mean, sd = features[maze_A][keep].mean(), features[maze_A][keep].std()
    X_A = (features[maze_A][keep] - mean) / sd
    Z_A = zscore(maps[maze_A].values, axis=1)
    subjects = matched_maps_df.index.get_level_values("subject_ID")
    weights = np.zeros((len(matched_maps_df), len(keep)))
    for subject_ID in subjects.unique():
        covariates = _get_covariates_df(maze_A, X_A.index, subject_ID, heading_position_covariates, speed_maps_df)
        X = pd.concat([X_A, (covariates - covariates.mean()) / covariates.std()], axis=1)
        rows = subjects == subject_ID
        weights[rows] = Ridge(alpha=alpha).fit(X.values, Z_A[rows].T).coef_[:, : len(keep)]
    standardised = {maze: (features[maze][keep] - mean) / sd for maze in maps}
    if by_feature:  # each feature's weight x its standardised values, per maze -> [neurons x place-directions]
        structural_maps = {
            (*feature, maze): pd.DataFrame(
                np.outer(weights[:, k], standardised[maze][feature]), columns=maps[maze].columns
            )
            for k, feature in enumerate(keep)
            for maze in maps
        }
        structural_maps_df = pd.concat(structural_maps, axis=1)
        structural_maps_df.columns.names = ["landmark", "flow", "maze", "maze_position", "direction"]
    else:  # weights x standardised features of each maze -> [neurons x place-directions]
        structural_maps_df = pd.concat([standardised[maze] @ weights.T for maze in maps], keys=list(maps)).T
        structural_maps_df.columns.names = ["maze", "maze_position", "direction"]
    structural_maps_df.index = matched_maps_df.index
    return structural_maps_df


def get_transfer_df(
    matched_maps_df,
    maze_A="maze_1",
    maze_B="maze_2",
    heading_position_covariates=False,
    speed_maps_df=None,
    split=None,
    **kwargs,
):
    """
    Allocentric and new role predictions of each matched neuron's maze B map, on the place-directions shared by both
    mazes (see module docstring). Allocentric is the z-scored maze A map, new role the maze B columns of
    get_structural_maps_df (kwargs: length_scale, alpha). Covariates (heading and position, and/or the animal's speed
    map) are also in the structural fit, and are regressed out of maze B firing and predictions per neuron. Firing and
    predictions are then z-scored per neuron over the shared place-directions. With split, the new role prediction is
    replaced by its parts: "features" gives one part per structural feature (new_role.<landmark>.<flow>), "pairs" joins
    the towards/away and cw/ccw features of each landmark (new_role.<landmark>.towards/away or .cw/ccw). Parts are
    centred and scaled by the sd of their sum, so they add up to the z-scored new role prediction (equal weights on all
    parts = the unsplit model).
    Returns df [neurons x shared place-directions (long)] with columns firing, allocentric and new_role (or its parts),
    index (subject_ID, track, maze_position, direction).
    """
    structural_maps_df = get_structural_maps_df(
        matched_maps_df,
        maze_A,
        maze_B,
        heading_position_covariates=heading_position_covariates,
        speed_maps_df=speed_maps_df,
        by_feature=split is not None,
        **kwargs,
    )
    Z = {
        maze: pd.DataFrame(zscore(matched_maps_df[maze].values, axis=1), columns=matched_maps_df[maze].columns)
        for maze in (maze_A, maze_B)
    }
    shared = Z[maze_A].columns.intersection(Z[maze_B].columns)
    columns = {
        "firing": Z[maze_B][shared].to_numpy(copy=True),
        "allocentric": Z[maze_A][shared].to_numpy(copy=True),
    }
    if split is not None:
        if split not in ("features", "pairs"):
            raise ValueError(f"split must be None, 'features' or 'pairs'; got {split!r}")
        feature_order = structural_maps_df.columns.droplevel([2, 3, 4]).unique()
        structural_maps_df = structural_maps_df.sort_index(axis=1)  # sorted columns for fast lookups
        for landmark, flow in feature_order:
            if split == "features":
                name = f"new_role.{landmark}.{flow}"
            else:  # pairs: towards/away and cw/ccw of the same landmark together
                name = f"new_role.{landmark}." + ("towards/away" if flow in ("towards", "away") else "cw/ccw")
            part = structural_maps_df[(landmark, flow, maze_B)][shared].to_numpy(copy=True)
            columns[name] = columns[name] + part if name in columns else part
    else:
        columns["new_role"] = structural_maps_df[maze_B][shared].to_numpy(copy=True)
    # regress covariates out of each neuron's firing and predictions (per animal, as speed maps differ)
    subjects = matched_maps_df.index.get_level_values("subject_ID")
    for subject_ID in subjects.unique():
        covariates = _get_covariates_df(maze_B, shared, subject_ID, heading_position_covariates, speed_maps_df)
        if covariates.shape[1] == 0:
            continue
        covariates = np.column_stack([np.ones(len(shared)), covariates.values])
        residualiser = np.eye(len(shared)) - covariates @ np.linalg.pinv(covariates)
        rows = subjects == subject_ID
        for M in columns.values():
            M[rows] = M[rows] @ residualiser.T
    index = pd.MultiIndex.from_tuples(
        [(*neuron, *place_direction) for neuron in matched_maps_df.index for place_direction in shared],
        names=["subject_ID", "track", "maze_position", "direction"],
    )
    parts = [name for name in columns if name.startswith("new_role.")]
    parts_sd = sum(columns[name] for name in parts).std(axis=1, keepdims=True) if parts else None
    values = {
        name: (M - M.mean(axis=1, keepdims=True)) / parts_sd if name in parts else zscore(M, axis=1)
        for name, M in columns.items()
    }
    return pd.DataFrame({name: M.ravel() for name, M in values.items()}, index=index)


def fit_transfer_regression(transfer_df, predictors=None):
    """
    Pooled OLS (with intercept) of maze B firing on the predictions (default: every column but firing), over all neurons
    and place-directions.
    """
    predictors = [c for c in transfer_df.columns if c != "firing"] if predictors is None else list(predictors)
    X = np.column_stack([np.ones(len(transfer_df)), transfer_df[predictors].values])
    betas = np.linalg.lstsq(X, transfer_df.firing.values, rcond=None)[0][1:]
    return pd.Series(betas, index=predictors)


# %% Statistics


def get_bootstrap_df(matched_maps_df, n_bootstraps=10_000, seed=0, **transfer_kwargs):
    """
    Bootstrap over animals of the transfer regression betas, averaged over both directions (maze_1 -> maze_2 and
    maze_2 -> maze_1). Each sample draws animals with replacement, pools their neurons (repeats included) and fits
    fit_transfer_regression. Its paired null refits the same sample with maze B firing shuffled across neurons within
    each animal copy. transfer_kwargs go to get_transfer_df (e.g. heading_position_covariates).
    Returns df [bootstraps x (condition, predictor)], condition real or shuffled.
    """
    rng = np.random.default_rng(seed)
    directions = [("maze_1", "maze_2"), ("maze_2", "maze_1")]
    transfer_dfs = [get_transfer_df(matched_maps_df, *direction, **transfer_kwargs) for direction in directions]
    animals = matched_maps_df.index.get_level_values("subject_ID").unique()
    n_states = len(transfer_dfs[0]) // len(matched_maps_df)  # shared place-directions per neuron
    by_animal = [
        {animal: df.xs(animal, level="subject_ID", drop_level=False) for animal in animals} for df in transfer_dfs
    ]
    rows = []
    for _ in range(n_bootstraps):
        drawn = rng.choice(animals, size=len(animals), replace=True)
        real, shuffled = [], []
        for animal_dfs in by_animal:
            sample_df = pd.concat([animal_dfs[animal] for animal in drawn])
            real.append(fit_transfer_regression(sample_df))
            # null: shuffle maze B firing across neurons within each animal copy
            firing = [animal_dfs[animal].firing.values.reshape(-1, n_states) for animal in drawn]
            shuffled_firing = np.concatenate([f[rng.permutation(len(f))].ravel() for f in firing])
            shuffled.append(fit_transfer_regression(sample_df.assign(firing=shuffled_firing)))
        rows.append([*np.mean(real, axis=0), *np.mean(shuffled, axis=0)])
    predictors = list(real[0].index)
    columns = pd.MultiIndex.from_product([["real", "shuffled"], predictors], names=["condition", "predictor"])
    return pd.DataFrame(rows, columns=columns).rename_axis("bootstrap")


def get_bootstrap_stats(bootstrap_df, interval=95):
    """
    Per predictor: median and interval of real betas, median shuffled beta, and the paired difference real - shuffled
    with its median, interval and one-sided p (fraction of bootstraps with difference <= 0). p_bh is p with
    Benjamini-Hochberg correction across the new role predictors (structural features), NaN for allocentric.
    Returns df [predictors x stats].
    """
    real, shuffled = bootstrap_df["real"], bootstrap_df["shuffled"]
    difference = real - shuffled
    low, high = (100 - interval) / 200, 1 - (100 - interval) / 200
    stats_df = pd.DataFrame(
        {
            "real_median": real.median(),
            "real_low": real.quantile(low),
            "real_high": real.quantile(high),
            "shuffled_median": shuffled.median(),
            "difference_median": difference.median(),
            "difference_low": difference.quantile(low),
            "difference_high": difference.quantile(high),
            "p": (difference <= 0).mean(),
        }
    )
    structural = [predictor for predictor in stats_df.index if predictor.startswith("new_role")]
    stats_df["p_bh"] = np.nan
    stats_df.loc[structural, "p_bh"] = multipletests(stats_df.loc[structural, "p"], method="fdr_bh")[1]
    return stats_df


# %% Plotting


def plot_example_neuron(matched_maps_df, track, maze_A="maze_1", maze_B="maze_2", cmap="Reds", axes=None, **kwargs):
    """
    One matched neuron (track name from matched_maps_df): observed maze A map, its structural fit, observed maze B map
    and the same structural tuning on maze B's layout (new role prediction). kwargs go to get_structural_maps_df.
    """
    if axes is None:
        f, axes = plt.subplots(1, 4, figsize=(24, 6))
    observed = matched_maps_df.xs(track, level="track").iloc[0]
    structural = get_structural_maps_df(matched_maps_df, maze_A, maze_B, **kwargs).xs(track, level="track").iloc[0]
    panels = [
        (maze_A, observed, "observed"),
        (maze_A, structural, "structural fit"),
        (maze_B, observed, "observed"),
        (maze_B, structural, "new role prediction"),
    ]
    for ax, (maze, values, label) in zip(axes, panels):
        mp.plot_directed_heatmap(
            mr.get_simple_maze(maze),
            values[maze].copy(),
            ax,
            colormap=cmap,
            allow_negative=True,
            colorbar=False,
            silhouette_node_size=500,
            silhouette_edge_size=10,
            star_base_length=0.045,
            max_point_length=0.03,
        )
        ax.set_title(f"{maze.replace('_', ' ')} {label}")
    return axes


def _set_predictor_labels(ax, predictors):
    """
    Readable x tick labels for regression predictors: new_role -> structural feature, its parts by feature name (e.g.
    new_role.dead_end.towards -> dead end towards).
    """
    labels = [
        "structural feature" if p == "new_role" else p.replace("new_role.", "").replace(".", " ").replace("_", " ")
        for p in predictors
    ]
    ax.set_xticks(range(len(predictors)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(-0.5, len(predictors) - 0.5)


def plot_bootstrap_betas(bootstrap_df, colors=("darkorange", "grey"), dodge=0.3, star_height=1.0, ax=None):
    """
    Bootstrap regression weights, real vs shuffled, in the style of structure_rsa.plot_structure_RSA_summary: means
    with 95% bootstrap intervals, and stars for the paired test of real against shuffled (p_bh for structural
    predictors, p for allocentric; * < 0.05, ** < 0.01, *** < 0.001), all at star_height (fraction of the axes height,
    so stars line up across panels).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    predictors = list(bootstrap_df["real"].columns)
    sns.pointplot(
        data=bootstrap_df.melt(value_name="beta"),
        x="predictor",
        y="beta",
        hue="condition",
        order=predictors,
        hue_order=["real", "shuffled"],
        palette=list(colors),
        estimator="mean",
        errorbar=("pi", 95),
        dodge=dodge,
        markers="o",
        linestyle="none",
        err_kws={"linewidth": 2},
        markeredgewidth=0,
        ax=ax,
    )
    stats_df = get_bootstrap_stats(bootstrap_df)
    for i, predictor in enumerate(predictors):
        p = stats_df.loc[predictor, "p_bh"] if predictor.startswith("new_role") else stats_df.loc[predictor, "p"]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(i - dodge / 2, star_height, stars, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
    _set_predictor_labels(ax, predictors)
    ax.set_xlabel("")
    ax.set_ylabel("regression weight")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return ax


def plot_direction_betas(matched_maps_df, colors=("royalblue", "darkviolet"), ax=None, **transfer_kwargs):
    """Full-data regression weights for each direction (maze_1 -> maze_2 and maze_2 -> maze_1)."""
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    for j, ((maze_A, maze_B), color) in enumerate(zip([("maze_1", "maze_2"), ("maze_2", "maze_1")], colors)):
        betas = fit_transfer_regression(get_transfer_df(matched_maps_df, maze_A, maze_B, **transfer_kwargs))
        label = f"{maze_A} → {maze_B}".replace("_", " ")
        ax.scatter(np.arange(len(betas)) + (j - 0.5) * 0.3, betas.values, color=color, s=20, label=label)
    _set_predictor_labels(ax, betas.index)
    ax.set_ylabel("regression weight")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    return ax


def plot_structural_remapping_figure(matched_maps_df, bootstrap_df, split_bootstrap_df, example_tracks):
    """
    Example neurons (one row of maps each) above the bootstrap regression weights of the main model (allocentric + new
    role) and of a model with the new role prediction split into structural feature parts (get_bootstrap_df with
    split).
    """
    n_rows = len(example_tracks) + 1
    f = plt.figure(figsize=(24, 6 * n_rows))
    gs = GridSpec(n_rows, 4, figure=f)
    for row, track in enumerate(example_tracks):
        plot_example_neuron(matched_maps_df, track, axes=[f.add_subplot(gs[row, col]) for col in range(4)])
    plot_bootstrap_betas(bootstrap_df, ax=f.add_subplot(gs[-1, 0]))
    plot_bootstrap_betas(split_bootstrap_df, ax=f.add_subplot(gs[-1, 1:]))
    return f


# %% Temporary checks (development only)


def get_neuron_betas_df(matched_maps_df, maze_A="maze_1", maze_B="maze_2", **transfer_kwargs):
    """Per-neuron transfer regression weights, to help pick example neurons. Returns df [neurons x predictors]."""
    transfer_df = get_transfer_df(matched_maps_df, maze_A, maze_B, **transfer_kwargs)
    neuron_betas_df = transfer_df.groupby(level=["subject_ID", "track"]).apply(fit_transfer_regression)
    return neuron_betas_df.sort_values("new_role", ascending=False)
