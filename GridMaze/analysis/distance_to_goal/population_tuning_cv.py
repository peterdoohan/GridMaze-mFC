"""
Cross-validated version of the population distance to goal heatmap (population_tuning.py). The main heatmap orders
neurons by tuning curves fit to all trials and plots those same curves, so trial noise can add to the diagonal. Here,
on each iteration, every session's trials are split randomly in half: all distance-tuned neurons are ordered by the
peak of their smoothed tuning curve from one half, and their z-scored curve from the other half is stacked in that
order. Averaging these heatmaps over many iterations keeps the structure that holds in held-out trials and averages
the rest out. Rows of the average are rank positions in the population, not single neurons (averaging per neuron
would use every trial for both ordering and plotting again). Per-trial tuning curves are computed once and cached, so
the iterations are cheap matrix products.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.distance_to_goal import population_tuning as pt
from GridMaze.paths import RESULTS_PATH

# %% Per-trial tuning curves


def get_trial_tuning_df(sessions=None, bin_spacing=0.05, n_jobs=4, min_split_half_corr=0.5, save=False):
    """
    Per-trial distance to goal tuning of the distance-tuned neurons (single units with split-half correlation >
    `min_split_half_corr` and a significant cross-validated gamma fit, as the population_tuning.py heatmap): each
    trial's mean firing rate in each distance bin it visits (bins of about `bin_spacing` m), as
    pt._get_session_distance_tuning before the average over trials. Default sessions: all maze sessions, listed without
    data and loaded one per worker. Loads the saved df (one file per `bin_spacing`) unless save=True, which recomputes
    and saves it.
    Returns df [neurons x trials x visited distance bins, (session, trial, cluster_unique_ID, firing_rate,
    distance_to_goal)], with distance_to_goal the bin centre (m).
    """
    save_path = RESULTS_PATH / "distance_to_goal" / f"population_trial_tuning_{bin_spacing}m.parquet"
    if not save and save_path.exists():
        print(f"Loading from {save_path}")
        return pd.read_parquet(save_path)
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
                    "navigation_spike_rates_df",
                    "cluster_metrics",
                    "cluster_distance_tuning_metrics",
                ],
            )
            # distance-tuned neurons (as pt.get_population_tuning_df + pt.plot_distance_tunned_heatmap)
            metrics_df = session.cluster_distance_tuning_metrics
            if metrics_df.index.name == "cluster_unique_ID":
                metrics_df = metrics_df.reset_index()
            neurons = metrics_df.cluster_unique_ID[
                metrics_df.single_unit
                & metrics_df.split_half_corr.value.gt(min_split_half_corr)
                & metrics_df[("gamma_4p_cv", "sig")].astype(bool)
            ]
            trial_rates = pt._get_session_distance_tuning(
                session, bin_spacing=bin_spacing, return_as="trial_av_rates"
            ).firing_rate
            trial_rates = trial_rates[trial_rates.columns[trial_rates.columns.isin(neurons)]]
            if trial_rates.empty:
                return None
            # long format, distance bins as bin centres
            df = trial_rates.melt(ignore_index=False, var_name="cluster_unique_ID", value_name="firing_rate")
            df = df.reset_index()
            df["distance_to_goal"] = pd.IntervalIndex(df.pop("distance_bin")).mid
            df.insert(0, "session", session.name)
            return df.astype({"trial": int, "firing_rate": np.float32})
        except Exception as e:
            print(f"Error processing {session.name}: {e!r}")
            return None

    dfs = Parallel(n_jobs=n_jobs, verbose=10)(delayed(_process_session)(session) for session in sessions)
    trial_tuning_df = pd.concat([df for df in dfs if df is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        trial_tuning_df.to_parquet(save_path)
        print(f"Saved to {save_path}")
    return trial_tuning_df


# %% Cross-validated heatmap


def get_cv_heatmap(trial_tuning_df, n_iterations=1000, smooth_SD=2, min_trials=10, chunk_size=50, random_state=0):
    """
    Population heatmap averaged over `n_iterations` random split halves of each session's trials (sessions with at
    least `min_trials` trials, so each half has enough trials to cover the distance bins). In each half, a
    neuron's tuning curve is its per-trial rates averaged over the half's trials that visit each distance bin (as
    pt._get_session_distance_tuning), smoothed by `smooth_SD` bins. All neurons are ordered by the peak of their curve
    from one half (ties broken at random) and their z-scored curve from the other half is stacked in that order.
    Iterations run in chunks of `chunk_size` as matrix products.
    Returns df [rank positions x distance_to_goal bins] of mean z-scored firing rate.
    """
    distances = np.sort(trial_tuning_df.distance_to_goal.unique())
    # per session: rates [trials, bins x neurons] (0 where a trial does not visit a bin) and visits [trials, bins]
    session_arrays = []
    for _, session_df in trial_tuning_df.groupby("session"):
        if session_df.trial.nunique() < min_trials:
            continue
        rates = session_df.pivot(index="trial", columns=["distance_to_goal", "cluster_unique_ID"], values="firing_rate")
        rates = rates.reindex(columns=pd.MultiIndex.from_product([distances, session_df.cluster_unique_ID.unique()]))
        visits = rates.notna().values.reshape(len(rates), len(distances), -1)[:, :, 0]
        session_arrays.append((rates.fillna(0).values, visits.astype(float)))
    n_neurons = sum(rates.shape[1] for rates, _ in session_arrays) // len(distances)
    rng = np.random.default_rng(random_state)
    heatmap_sum = np.zeros((n_neurons, len(distances)))
    for chunk in np.array_split(np.arange(n_iterations), np.ceil(n_iterations / chunk_size)):
        n = len(chunk)
        # split each session's trials in half (n iterations at once), tuning curves of both halves
        halves = [[], []]  # ordering half, plotted half
        for rates, visits in session_arrays:
            in_half = rng.random((n, len(visits))).argsort(axis=1) < len(visits) // 2
            for curves, mask in zip(halves, [in_half, ~in_half]):
                rate_sums = (mask @ rates).reshape(n, len(distances), -1)
                n_visits = np.broadcast_to((mask @ visits)[:, :, None], rate_sums.shape)
                curves.append(np.divide(rate_sums, n_visits, out=np.full(rate_sums.shape, np.nan), where=n_visits > 0))
        ordering, plotted = [np.concatenate(curves, axis=2) for curves in halves]  # [iterations, bins, neurons]
        # smooth along distance, skipping bins a half never visits (normalised convolution, = gaussian_filter1d if none)
        ordering, plotted = [
            gaussian_filter1d(np.nan_to_num(c), smooth_SD, axis=1)
            / gaussian_filter1d(np.isfinite(c).astype(float), smooth_SD, axis=1)
            for c in (ordering, plotted)
        ]
        # order by the peak of the ordering half, stack the z-scored plotted half
        order = np.argsort(ordering.argmax(axis=1) + rng.random((n, n_neurons)), axis=1)
        z = (plotted - plotted.mean(axis=1, keepdims=True)) / plotted.std(axis=1, keepdims=True)
        heatmap_sum += np.take_along_axis(z, order[:, None, :], axis=2).sum(axis=0).T
    return pd.DataFrame(heatmap_sum / n_iterations, columns=distances).rename_axis(index="rank")


# %% Plotting


def plot_cv_heatmap(cv_heatmap_df, cmap="coolwarm", v_range=(-1.5, 2.5), ax=None):
    """Cross-validated population heatmap (get_cv_heatmap), styled as pt.plot_distance_tunned_heatmap."""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 5))
    sns.heatmap(
        cv_heatmap_df.values,
        cmap=cmap,
        vmin=v_range[0],
        vmax=v_range[1],
        ax=ax,
        cbar_kws={"label": "Firing rate (mean z-score)", "shrink": 0.5},
    )
    y_tick = len(cv_heatmap_df) // 10 * 10
    ax.set_yticks([y_tick])
    ax.set_yticklabels([f"{y_tick}"], rotation=90)
    ax.set_ylabel("Neurons (ranked by held-out peak)", labelpad=-10)
    # x ticks every 0.25 m (heatmap cell i spans bin i)
    bin_width = np.diff(cv_heatmap_df.columns.values).mean()
    distance_ticks = np.arange(0, len(cv_heatmap_df.columns) * bin_width, 0.25)
    ax.set_xticks(distance_ticks / bin_width)
    ax.set_xticklabels(distance_ticks, rotation=0)
    ax.set_xlabel("Distance to goal \n (path-length) (m)")
    return ax
