"""
Is the Figure 5 distance to goal tuning (population_tuning.py) explained by place-direction or running speed? Both
co-vary with distance to goal (e.g. animals slow down near the goal). Per neuron we fit a Poisson GLM of 0.2 s spike
counts on place-direction and speed only, then recompute the Figure 5 tuning curves as observed / held-out predicted
spike counts, keeping the Figure 5 neurons and row order. Variance shared with distance to goal all goes to
place-direction and speed, so this is a conservative version of the neGLM unique variance heatmap
(neGLM/tuning_summaries.py).
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.linear_model import PoissonRegressor
from threadpoolctl import threadpool_limits

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import get_clusters as gc
from GridMaze.analysis.core import filter as filt
from GridMaze.analysis.core import downsample as ds
from GridMaze.analysis.core import convert
from GridMaze.analysis.place_direction import bases as pdb
from GridMaze.analysis.place_direction import decision_encoding as dec
from GridMaze.analysis.distance_to_goal import distributions as dd
from GridMaze.analysis.distance_to_goal import population_tuning as pt
from GridMaze.analysis.distance_to_goal import learning as ln
from GridMaze.analysis.neGLM import get_input_data as gid

# %% Session data


def get_session_df(session, resolution=0.2, max_steps_to_goal=30):
    """
    Navigation bins (`resolution` s) within `max_steps_to_goal` of the goal (as Figure 5), with single unit spike
    counts, place-direction, distance to goal and speed. Copy of the core of
    place_direction.decision_encoding._build_navigation_spikes_df, except speed is recomputed from the smoothed
    centroid position (as neGLM/get_input_data.py) and only navigation bins are kept.
    Returns df [bins x columns], spike counts under ("spike_count", cluster_unique_ID).
    """
    navigation_df = session.navigation_df.copy()
    speed, _, _ = gid._get_smoothed_movement_variables(navigation_df)
    navigation_df[("speed", "")] = speed
    # single units only
    spike_counts_df = session.navigation_spike_counts_df.reset_index(drop=True)
    single_units = gc.filter_clusters(
        session.cluster_metrics, session.session_info, return_unique_IDs=True, single_units=True, multi_units=False
    )
    spike_counts_df = spike_counts_df[spike_counts_df.columns[spike_counts_df.spike_count.columns.isin(single_units)]]
    # bin (distance and steps to goal and speed are averaged within bins, other variables taken from the middle)
    nav_df, spikes_df = ds.downsample_nav_spikes_data(
        navigation_df,
        spike_counts_df,
        resolution=resolution,
        distance_metrics=[("steps_to_goal", "future"), ("distance_to_goal", "geodesic")],
    )
    df = pd.concat([nav_df, spikes_df], axis=1)
    df[("place_direction", "")] = df.maze_position.simple + "_" + df.cardinal_movement_direction
    df = filt.filter_navigation_rates_df(
        df, navigation_only=True, moving_only=False, exclude_time_at_goal=False, max_steps_to_goal=max_steps_to_goal
    )
    return df.reset_index(drop=True)


def get_distance_bins(max_distance_pct=0.85, bin_spacing=0.05):
    """Figure 5 distance to goal bins (as population_tuning._get_session_distance_tuning). Returns pd.IntervalIndex."""
    metric = ("distance_to_goal", "geodesic")
    max_distance = dd.get_distance_percentile(metric, max_distance_pct)
    return convert._get_distance_bins("uniform", int(max_distance / bin_spacing), metric, max_distance)


# %% Residual distance to goal tuning


def get_session_residual_tuning_df(
    session,
    resolution=0.2,
    n_pd_bases=20,
    n_speed_bases=5,
    max_speed_pct=0.95,
    n_folds=10,
    alpha=1e-1,
    residual="ratio",
    min_split_half_corr=0.5,
    random_state=0,
):
    """
    Distance to goal tuning of one session's Figure 5 neurons with place-direction and speed regressed out.
    Per neuron, a Poisson GLM of spike counts on place-direction bases (PCs from other same-maze sessions,
    place_direction/bases.py) and Gaussian speed bases (centres from 0 to the `max_speed_pct` speed percentile, faster
    bins clipped) is fit under trial-wise k-fold CV, with standardised columns and a fixed alpha (as
    distance_to_goal/learning.py). Held-out predictions are compared with observed counts in each Figure 5 distance
    bin: residual="ratio" gives sum(y) / sum(mu) (1 = fully explained), "difference" gives (sum(y) - sum(mu)) / time
    in Hz. The session needs navigation_df, navigation_spike_counts_df, cluster_metrics and
    cluster_distance_tuning_metrics loaded.
    Returns df [Figure 5 neurons x (tuning fit metrics, distance_to_goal bins)], as pt.get_population_tuning_df.
    """
    session_df = get_session_df(session, resolution=resolution)
    # Figure 5 neurons (as pt.get_population_tuning_df + pt.plot_distance_tunned_heatmap)
    metrics_df = session.cluster_distance_tuning_metrics
    if metrics_df.index.name == "cluster_unique_ID":
        metrics_df = metrics_df.reset_index()
    metrics_df = metrics_df[
        metrics_df.single_unit
        & metrics_df.split_half_corr.value.gt(min_split_half_corr)
        & metrics_df[("gamma_4p_cv", "sig")].astype(bool)
        & metrics_df.cluster_unique_ID.isin(session_df.spike_count.columns)
    ].reset_index(drop=True)
    if metrics_df.empty:
        return None
    Y = session_df.spike_count[metrics_df.cluster_unique_ID].values
    # design matrix: place-direction bases + Gaussian speed bases, standardised
    simple_maze = session.simple_maze()
    bases_df = pdb.get_session_pd_bases(session, n_bases=n_pd_bases, dim_red="pca")
    pd_onehot = convert.place_direction2onehot(session_df.place_direction.values.astype(str), simple_maze)
    X_pd = dec._project_onehot_onto_bases(pd_onehot, simple_maze, bases_df)
    max_speed = session_df.speed.quantile(max_speed_pct)
    speed_centres = np.linspace(0, max_speed, n_speed_bases)
    speed = np.minimum(session_df.speed.values, max_speed)[:, None]
    X_speed = np.exp(-0.5 * ((speed - speed_centres) / (speed_centres[1] - speed_centres[0])) ** 2)
    X = ln._standardize_columns(np.hstack([X_pd, X_speed]), np.ones(len(session_df), dtype=bool))
    # held-out predictions (trial-wise k-fold CV)
    trials = session_df.trial.values
    unique_trials = np.unique(trials)
    rng = np.random.default_rng(random_state)
    mu = np.zeros(Y.shape)
    # 1 BLAS thread (~40x faster for these small fits), silence harmless sklearn Poisson log-link warnings
    with threadpool_limits(limits=1), np.errstate(divide="ignore", invalid="ignore"):
        for test_trials in np.array_split(rng.permutation(unique_trials), min(n_folds, len(unique_trials))):
            test = np.isin(trials, test_trials)
            for i in range(Y.shape[1]):
                model = PoissonRegressor(alpha=alpha, max_iter=1000).fit(X[~test], Y[~test, i])
                mu[test, i] = model.predict(X[test])
    # residual tuning in the Figure 5 distance bins (distances past the last bin are dropped, as Figure 5)
    bins = get_distance_bins()
    distance_bin = pd.cut(session_df[("distance_to_goal", "geodesic")], bins=bins).cat.codes.values
    keep = distance_bin >= 0
    observed = pd.DataFrame(Y[keep]).groupby(distance_bin[keep]).sum()  # distance bins x neurons
    predicted = pd.DataFrame(mu[keep]).groupby(distance_bin[keep]).sum()
    if residual == "ratio":
        curves = observed / predicted
    elif residual == "difference":
        curves = (observed - predicted).div(np.bincount(distance_bin[keep]) * resolution, axis=0)
    else:
        raise ValueError(f"Unknown residual: {residual}")
    curves = curves.reindex(range(len(bins))).T
    curves.columns = pd.MultiIndex.from_product([["distance_to_goal"], bins.mid])
    return pd.concat([metrics_df, curves], axis=1)


def _safe_session_residual_tuning(session, **session_kwargs):
    """Load one session's data and run get_session_residual_tuning_df, returning None on error."""
    try:
        session = gs.get_maze_sessions(
            subject_IDs=[session.subject_ID],
            maze_names=[session.maze_name],
            days_on_maze=[session.day_on_maze],
            with_data=[
                "navigation_df",
                "navigation_spike_counts_df",
                "cluster_metrics",
                "cluster_distance_tuning_metrics",
            ],
        )
        return get_session_residual_tuning_df(session, **session_kwargs)
    except Exception as e:
        print(f"Error processing {session.name}: {e!r}")
        return None


def get_residual_tuning_df(sessions=None, n_jobs=4, **session_kwargs):
    """
    Residual distance to goal tuning of the Figure 5 neurons across sessions (default: all maze sessions, as Figure 5).
    `sessions` are listed without data and each worker loads one, so at most `n_jobs` sessions are in memory.
    `session_kwargs` are passed to get_session_residual_tuning_df.
    Returns df [Figure 5 neurons x (tuning fit metrics, distance_to_goal bins)], as pt.get_population_tuning_df.
    """
    if sessions is None:
        sessions = gs.get_maze_sessions(subject_IDs="all", maze_names="all", days_on_maze="all", with_data=[])
    dfs = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_safe_session_residual_tuning)(session, **session_kwargs) for session in sessions
    )
    return pd.concat([df for df in dfs if df is not None], ignore_index=True)


# %% Plotting


def plot_residual_heatmaps(residual_tuning_df, v_range=(-1.5, 2.5), axes=None):
    """
    Figure 5 heatmaps (positively | negatively tuned neurons, Figure 5 row order) of the residual distance to goal
    tuning, smoothed and z-scored per neuron as pt.plot_distance_tunned_heatmap.
    """
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(6, 5))
    for ax, sign in zip(axes, ["pos", "neg"]):
        pt.plot_distance_tunned_heatmap(residual_tuning_df, sign=sign, cmap="coolwarm", v_range=v_range, ax=ax)
        ax.collections[0].colorbar.set_label("Residual (z-score)")
    return axes


# %% Temporary checks (development only)


def plot_speed_distribution(session_df, max_speed_pct=0.95, ax=None):
    """Recomputed speed of one session's bins, with the `max_speed_pct` percentile (last speed basis) marked."""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 2.5))
    ax.spines[["top", "right"]].set_visible(False)
    ax.hist(session_df.speed, bins=np.linspace(0, session_df.speed.quantile(0.995), 80), histtype="step", color="k")
    ax.axvline(ds.MOVEMENT_THRESHOLD, color="tab:blue", ls="--", lw=1, label="movement threshold")
    max_speed = session_df.speed.quantile(max_speed_pct)
    ax.axvline(max_speed, color="tab:red", ls="--", lw=1, label=f"{max_speed_pct:.0%} ({max_speed:.2f} m/s)")
    ax.set_xlabel("Speed (m/s)")
    ax.set_ylabel("Bins")
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_speed_by_distance(session_df, ax=None):
    """Mean recomputed speed of one session against distance to goal, in the Figure 5 distance bins."""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 2.5))
    ax.spines[["top", "right"]].set_visible(False)
    bins = get_distance_bins()
    distance_bin = pd.cut(session_df[("distance_to_goal", "geodesic")], bins=bins).cat.codes.values
    speed = session_df.speed.groupby(distance_bin).mean().drop(-1, errors="ignore")
    ax.plot(bins.mid[speed.index], speed.values, color="k")
    ax.set_xlabel("Distance to goal (m)")
    ax.set_ylabel("Speed (m/s)")
    return ax
