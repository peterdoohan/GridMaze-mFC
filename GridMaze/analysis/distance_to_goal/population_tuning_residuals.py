"""
Is the distance to goal tuning in the population heatmaps (population_tuning.py) explained by place-direction or
running speed? Both co-vary with distance to goal (e.g. animals slow down near the goal). We take the distance-tuned
neurons from those heatmaps (single units with split-half tuning curve correlation > 0.5 and a significant
cross-validated gamma fit), fit each a Poisson GLM of 0.2 s spike counts on place-direction and speed only, then
recompute their tuning curves as observed / held-out predicted spike counts and plot them in the original row order.
Variance shared with distance to goal all goes to place-direction and speed, so this is a conservative version of the
neGLM unique variance heatmap (neGLM/tuning_summaries.py). The numbers of place-direction and speed bases are chosen
from the held-out deviance explained over a grid of basis counts on a subset of sessions (get_basis_sweep_df).
@peterdoohan
"""

# %% Imports
import itertools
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
from GridMaze.paths import RESULTS_PATH

# %% Session data


def get_session_df(session, resolution=0.2, max_steps_to_goal=30):
    """
    Navigation bins (`resolution` s) within `max_steps_to_goal` of the goal (as pt._get_session_distance_tuning), with
    single unit spike counts, place-direction, distance to goal and speed. Copy of the core of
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
    """Population tuning distance to goal bins (as pt._get_session_distance_tuning). Returns pd.IntervalIndex."""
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
    Distance to goal tuning of one session's distance-tuned neurons (split-half correlation > `min_split_half_corr` and
    a significant cross-validated gamma fit, as the population_tuning.py heatmaps) with place-direction and speed
    regressed out. Per neuron, a Poisson GLM of spike counts on place-direction bases (`n_pd_bases` PCs from other
    same-maze sessions, place_direction/bases.py, or None for one column per place-direction as the neGLM) and Gaussian
    speed bases (centres from 0 to the `max_speed_pct` speed percentile, faster bins clipped) is fit under trial-wise
    k-fold CV, with standardised columns and a fixed alpha (as distance_to_goal/learning.py). Held-out predictions give
    the deviance explained relative to the training-fold mean count (covariate_d2), and are compared with observed
    counts in each distance bin (get_distance_bins): residual="ratio" gives sum(y) / sum(mu) (1 = fully explained),
    "difference" gives (sum(y) - sum(mu)) / time in Hz. The session needs navigation_df, navigation_spike_counts_df,
    cluster_metrics and cluster_distance_tuning_metrics loaded.
    Returns df [distance-tuned neurons x (tuning fit metrics, covariate_d2, distance_to_goal bins)], as
    pt.get_population_tuning_df.
    """
    session_df = get_session_df(session, resolution=resolution)
    # distance-tuned neurons (as pt.get_population_tuning_df + pt.plot_distance_tunned_heatmap)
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
    pd_onehot = convert.place_direction2onehot(session_df.place_direction.values.astype(str), simple_maze)
    if n_pd_bases is None:
        X_pd = pd_onehot
    else:
        bases_df = pdb.get_session_pd_bases(session, n_bases=n_pd_bases, dim_red="pca")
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
    mu_null = np.zeros(Y.shape)  # training-fold mean count, the null model for held-out deviance explained
    # 1 BLAS thread: these fits are small and multi-threaded BLAS makes them ~75x slower (joblib workers already get
    # 1 thread each, but direct calls from a notebook do not)
    with threadpool_limits(limits=1):
        for test_trials in np.array_split(rng.permutation(unique_trials), min(n_folds, len(unique_trials))):
            test = np.isin(trials, test_trials)
            mu_null[test] = Y[~test].mean(axis=0)
            for i in range(Y.shape[1]):
                model = PoissonRegressor(alpha=alpha, max_iter=1000).fit(X[~test], Y[~test, i])
                mu[test, i] = model.predict(X[test])
    # held-out deviance explained by place-direction and speed
    null_deviance = dec._unit_poisson_deviance(Y, mu_null).sum(axis=0)
    metrics_df[("covariate_d2", "value")] = 1 - dec._unit_poisson_deviance(Y, mu).sum(axis=0) / null_deviance
    # residual tuning per distance bin (distances past the last bin are dropped, as pt._get_session_distance_tuning)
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


def get_residual_tuning_df(sessions=None, n_jobs=4, **session_kwargs):
    """
    Residual distance to goal tuning of the distance-tuned neurons across sessions (default: all maze sessions, as
    pt.get_population_tuning_df(late_sessions=False)). `sessions` are listed without data and each worker loads one, so
    at most `n_jobs` sessions are in memory. Sessions that raise an error are printed and skipped. `session_kwargs` are
    passed to get_session_residual_tuning_df.
    Returns df [distance-tuned neurons x (tuning fit metrics, distance_to_goal bins)], as pt.get_population_tuning_df.
    """
    if sessions is None:
        sessions = gs.get_maze_sessions(subject_IDs="all", maze_names="all", days_on_maze="all", with_data=[])

    def _process_session(session):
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

    dfs = Parallel(n_jobs=n_jobs, verbose=10)(delayed(_process_session)(session) for session in sessions)
    return pd.concat([df for df in dfs if df is not None], ignore_index=True)


# %% Plotting


def plot_residual_heatmaps(residual_tuning_df, v_range=(-1.5, 2.5), axes=None):
    """
    Population heatmaps (positively | negatively tuned neurons) of the residual distance to goal tuning, with the same
    neurons, row order (peak of the original gamma fit), smoothing and z-scoring as pt.plot_distance_tunned_heatmap.
    """
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(6, 5))
    for ax, sign in zip(axes, ["pos", "neg"]):
        pt.plot_distance_tunned_heatmap(residual_tuning_df, sign=sign, cmap="coolwarm", v_range=v_range, ax=ax)
        ax.collections[0].colorbar.set_label("Residual (z-score)")
    return axes


# %% Basis function sweep


def get_basis_sweep_df(
    n_pd_bases=(10, 20, 40, None),
    n_speed_bases=(3, 5, 10),
    alphas=(0.1, 1),
    n_sessions=12,
    random_state=0,
    n_jobs=4,
    save=False,
):
    """
    Held-out deviance explained by the place-direction + speed GLM (and the residual tuning) for each combination of
    `n_pd_bases` (None = one-hot over all place-directions), `n_speed_bases` and GLM `alphas` (the best alpha depends
    on the number of bases), on `n_sessions` randomly drawn maze sessions, to choose the settings for
    get_residual_tuning_df. Loads the saved df unless save=True, which recomputes and saves it.
    Returns df [distance-tuned neurons x settings, (pd_bases, n_speed_bases, alpha, tuning fit metrics, covariate_d2,
    distance_to_goal bins)].
    """
    save_path = RESULTS_PATH / "distance_to_goal" / "residual_tuning_basis_sweep.parquet"
    if not save and save_path.exists():
        print(f"Loading from {save_path}")
        basis_sweep_df = pd.read_parquet(save_path)
        return basis_sweep_df.rename(columns={b: float(b) for b in basis_sweep_df.distance_to_goal.columns}, level=1)
    sessions = gs.get_maze_sessions(subject_IDs="all", maze_names="all", days_on_maze="all", with_data=[])
    session_idx = np.random.default_rng(random_state).choice(len(sessions), n_sessions, replace=False)
    sessions = [sessions[i] for i in session_idx]
    dfs = []
    for n_pd, n_speed, alpha in itertools.product(n_pd_bases, n_speed_bases, alphas):
        df = get_residual_tuning_df(sessions, n_jobs=n_jobs, n_pd_bases=n_pd, n_speed_bases=n_speed, alpha=alpha)
        df.insert(0, ("pd_bases", ""), "onehot" if n_pd is None else f"pca{n_pd}")
        df.insert(1, ("n_speed_bases", ""), n_speed)
        df.insert(2, ("alpha", ""), alpha)
        dfs.append(df)
    basis_sweep_df = pd.concat(dfs, ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        basis_sweep_df.rename(columns=str, level=1).to_parquet(save_path)  # parquet needs string column names
        print(f"Saved to {save_path}")
    return basis_sweep_df


def plot_basis_sweep(basis_sweep_df, alpha="best", ax=None):
    """
    Held-out deviance explained by the place-direction + speed GLM for each place-direction basis setting, one line per
    number of speed bases, at GLM `alpha` or, for "best", the alpha with the highest mean for each setting. Mean over
    distance-tuned neurons, with within-neuron SEM (each neuron's mean over settings removed), as all settings are fit
    to the same neurons.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 2.5))
    ax.spines[["top", "right"]].set_visible(False)
    df = pd.DataFrame(
        {
            "neuron": basis_sweep_df.cluster_unique_ID,
            "pd_bases": basis_sweep_df.pd_bases,
            "n_speed_bases": basis_sweep_df.n_speed_bases,
            "alpha": basis_sweep_df.alpha,
            "d2": basis_sweep_df.covariate_d2.value,
        }
    )
    df["d2_within"] = df.d2 - df.groupby("neuron").d2.transform("mean") + df.d2.mean()
    summary = df.groupby(["n_speed_bases", "pd_bases", "alpha"]).agg(mean=("d2", "mean"), sem=("d2_within", "sem"))
    if alpha == "best":
        summary = summary.loc[summary.groupby(level=["n_speed_bases", "pd_bases"])["mean"].idxmax()]
    else:
        summary = summary.xs(alpha, level="alpha", drop_level=False)
    summary = summary.droplevel("alpha")
    pd_order = df.pd_bases.unique()  # grid order of get_basis_sweep_df
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.9, df.n_speed_bases.nunique()))
    for (n_speed, speed_df), color in zip(summary.groupby(level="n_speed_bases"), colors):
        speed_df = speed_df.droplevel("n_speed_bases").reindex(pd_order)
        x = np.arange(len(pd_order))
        ax.errorbar(x, speed_df["mean"], yerr=speed_df["sem"], color=color, marker="o", ms=3, label=n_speed)
    ax.set_xticks(np.arange(len(pd_order)))
    ax.set_xticklabels(pd_order)
    ax.set_xlabel("Place-direction bases")
    ax.set_ylabel("Held-out deviance explained")
    ax.legend(title="Speed bases", fontsize=7, title_fontsize=7, frameon=False)
    return ax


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
    """Mean recomputed speed of one session against distance to goal, in the population tuning distance bins."""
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
