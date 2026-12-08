"""
Past and future egocentric choices on the left-right decision axis.

Before each tower entry, population activity separates upcoming left and right turns along a left-right decision
axis. The axis starts to separate about 2 s before entry, while towers are only ~0.75 s apart, so activity before a
decision overlaps the run-up to the next ones and the aftermath of the previous ones. Here we regress the held-out
projection onto this axis, aligned to free decisions, on the egocentric choices made at the surrounding tower entries
(n-3 to n+3), to ask how far back and ahead the axis carries choices. Goal side (whether the goal lies to
the left or right of the arrival heading) can be added as a regressor.

This file: input data with the choice sequence around each decision, held-out left-right projection, regression of
the projection on the choices, and plots. Related analyses: distance_scale.py (scaling of the same axis with distance
to goal) and theta_integrator.py (theta-paced dynamics along the axis).

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import get_clusters as gc
from GridMaze.maze import representations as mr

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "egocentric_action" / "future_choice_regression"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

FRAME_RATE = 60  # Hz

# %% Input data


def get_input_data(
    session,
    window=(-2.5, 2.5),  # s from tower entry
    time_bin=0.1,  # s
    actions=["turn_left", "turn_right", "go_forward"],
    lags=[-3, -2, -1, 1, 2, 3],  # neighbouring choices before (-) and after (+) the event
    neighbours="all",  # "all": every labelled tower entry (free, forced, go back); "free": free choices only
    choice_coding={"turn_left": 0.5, "go_forward": 0, "go_back": 0, "turn_right": -0.5},
    include_multi_units=True,
):
    """
    Tower-entry aligned spike counts, summed in time bins around each entry, with the egocentric choices made at the
    surrounding tower entries of the same trial. Copy of the core of distance_scale.get_input_data (same events, tower
    and arrival heading), without the distances to goal.
    Events are frames labelled with an egocentric action in actions during navigation (the frame of entry into the
    tower where the action is made); events whose window runs outside the session are dropped. Neighbouring choices
    are taken within the trial from every labelled tower entry (neighbours="all": free or forced, go back included,
    so lag +1 is the next tower) or from free choices only (neighbours="free": lag +1 is the next free choice, forced
    entries in between are skipped). Each choice is coded in the egocentric frame at its own tower
    (choice_coding: left +1/2, right -1/2, forward and go back 0); a neighbour outside the trial is coded 0 and flagged.
    Columns:
        event info: event, trial, action, free (choice degree > 2), tower, heading (arrival direction), goal,
            goal_side (+1/2 goal to the left of the arrival heading, -1/2 right, 0 straight ahead or behind),
            time (bin centre, s)
        choice (n-3, ..., n, ..., n+3): coded choice at the event (n) and its neighbours
        has_choice (n-3, ...): the neighbour exists in the trial
        free_choice (n-3, ...): the neighbour exists and was a free choice (choice degree > 2), else forced or missing
        entry_time (n-3, ...): time of the neighbour's tower entry relative to the event (s), NaN if missing
        spike_count (cluster_unique_ID): spikes in the time bin
    Returns df [n_events x n_time_bins rows, columns above]
    """
    # load
    navigation_df = session.navigation_df
    spike_counts_df = session.navigation_spike_counts_df.reset_index(drop=True)
    assert len(navigation_df) == len(spike_counts_df)

    # filter to selected clusters (cluster_unique_ID is level 1 of the spike count columns)
    keep_clusters = gc.filter_clusters(
        session.cluster_metrics,
        session.session_info,
        return_unique_IDs=True,
        single_units=True,
        multi_units=include_multi_units,
    )
    spike_counts_df = spike_counts_df.loc[:, spike_counts_df.columns.get_level_values(1).isin(keep_clusters)]

    # tower entry events with a full window inside the session
    bin_frames = int(round(time_bin * FRAME_RATE))
    n_time_bins = int(round((window[1] - window[0]) / time_bin))
    first_frame = int(round(window[0] * FRAME_RATE))
    in_navigation = navigation_df.trial_phase.eq("navigation")
    is_event = navigation_df.action.basic.isin(actions) & in_navigation
    event_frames = np.flatnonzero(is_event.to_numpy())
    in_session = (event_frames + first_frame >= 0) & (
        event_frames + first_frame + n_time_bins * bin_frames <= len(navigation_df)
    )
    event_frames = event_frames[in_session]
    frame_idx = (event_frames[:, None] + first_frame + np.arange(n_time_bins * bin_frames)).reshape(
        len(event_frames), n_time_bins, bin_frames
    )  # [n_events, n_time_bins, bin_frames]

    # sum spike counts over the frames in each time bin
    spike_counts = spike_counts_df.to_numpy()
    binned_counts = sum(spike_counts[frame_idx[:, :, j]] for j in range(bin_frames))  # [n_events, n_bins, n_clusters]
    bin_centres = window[0] + time_bin * (np.arange(n_time_bins) + 0.5)

    # arrival heading = direction from the previously visited tower (towers sequence as in get_navigation_df actions)
    positions = navigation_df.maze_position.simple.to_numpy()
    tower_frames = np.flatnonzero([isinstance(p, str) and "-" not in p for p in positions])  # bridges are "A1-A2"
    towers = positions[tower_frames]
    entry_frames = tower_frames[np.r_[True, towers[1:] != towers[:-1]]]  # first frame in each newly visited tower
    previous_tower = dict(zip(entry_frames[1:], positions[entry_frames[:-1]]))
    step2heading = {(0, 1): "N", (1, 0): "E", (0, -1): "S", (-1, 0): "W"}  # (column letter, row number) steps
    heading = [
        step2heading[(ord(t[0]) - ord(p[0]), int(t[1:]) - int(p[1:]))]
        for t, p in zip(positions[event_frames], [previous_tower[f] for f in event_frames])
    ]

    # goal side: sign of the cross product of the arrival step and the tower-to-goal vector, in maze graph coordinates
    # (same frame as get_navigation_df's turn labels, where a left turn is anticlockwise)
    event_df = navigation_df.iloc[event_frames]
    label2coord = mr.get_maze_label2coord(session.simple_maze())
    tower_xy = np.array([label2coord[t] for t in event_df.maze_position.simple])
    previous_xy = np.array([label2coord[previous_tower[f]] for f in event_frames])
    goal_xy = np.array([label2coord[g] for g in event_df.goal])
    step, to_goal = tower_xy - previous_xy, goal_xy - tower_xy
    goal_side = 0.5 * np.sign(step[:, 0] * to_goal[:, 1] - step[:, 1] * to_goal[:, 0])

    # choice sequence: labelled tower entries during navigation (all, or free choices only), neighbours within trial
    is_free = navigation_df.action.choice_degree.astype(float).gt(2)
    in_sequence = navigation_df.action.basic.notna() & in_navigation & (is_free if neighbours == "free" else True)
    labelled_frames = np.flatnonzero(in_sequence.to_numpy())
    labelled_trials = navigation_df.trial.to_numpy()[labelled_frames]
    labelled_choices = navigation_df.action.basic.map(choice_coding).to_numpy(float)[labelled_frames]
    labelled_free = is_free.to_numpy()[labelled_frames]
    event_trials = event_df.trial.to_numpy()
    # sequence position of each event: entries before it, and whether it is itself in the sequence (forced events are
    # not with neighbours="free")
    n_before = np.searchsorted(labelled_frames, event_frames)
    in_list = labelled_frames[np.minimum(n_before, len(labelled_frames) - 1)] == event_frames
    sequence_columns = {("choice", "n"): event_df.action.basic.map(choice_coding).to_numpy(float)}
    for lag in lags:
        name = f"n{lag:+d}"
        position = n_before + lag if lag < 0 else n_before + lag - 1 + in_list  # step over the event if in the list
        idx = np.clip(position, 0, len(labelled_frames) - 1)
        exists = (position >= 0) & (position < len(labelled_frames)) & (labelled_trials[idx] == event_trials)
        sequence_columns[("choice", name)] = np.where(exists, labelled_choices[idx], 0.0)
        sequence_columns[("has_choice", name)] = exists
        sequence_columns[("free_choice", name)] = exists & labelled_free[idx]
        entry_time = (labelled_frames[idx] - event_frames) / FRAME_RATE
        sequence_columns[("entry_time", name)] = np.where(exists, entry_time, np.nan)

    # event info and choice sequence
    info_df = pd.DataFrame(
        {
            ("event", ""): np.arange(len(event_frames)),
            ("trial", ""): event_df.trial.to_numpy(),
            ("action", ""): event_df.action.basic.to_numpy(),
            ("free", ""): event_df.action.choice_degree.gt(2).to_numpy(),
            ("tower", ""): event_df.maze_position.simple.to_numpy(),
            ("heading", ""): heading,
            ("goal", ""): event_df.goal.to_numpy(),
            ("goal_side", ""): goal_side,
            **sequence_columns,
        }
    )
    info_df = info_df.loc[info_df.index.repeat(n_time_bins)].reset_index(drop=True)
    info_df[("time", "")] = np.tile(bin_centres, len(event_frames))

    # combine into one df, rows = event x time bin
    n_rows = len(event_frames) * n_time_bins
    counts_df = pd.DataFrame(binned_counts.reshape(n_rows, -1).astype(np.int16), columns=spike_counts_df.columns)
    return pd.concat([info_df, counts_df], axis=1)


# %% Left-right projection


def get_session_projection_df(
    input_df,
    n_folds=5,
    axis_window=(-1, 0),  # s from tower entry
    remove_place_axis=True,
    seed=0,
):
    """
    Held-out projection of population activity onto the left-right decision axis, for free decisions (left, right and
    forward). Copy of the core of distance_scale.get_session_projection_df, without the steps-to-goal filter.
    Trials are split into folds. For each fold, clusters are z-scored on the training decisions, tower x heading means
    are subtracted (remove_place_axis), and the axis is the unit-norm difference between mean left and right turn
    activity over axis_window. Held-out decisions are projected onto the axis at every time bin, without place removal
    (place is handled downstream). Neighbouring choices are in the same trial, so in the same held-out fold. The
    projection is divided by its trial-to-trial SD: deviation from the tower x heading x action mean, pooled over
    decisions and time bins, so left - right differences are in d′ units.
    Columns: event info, choice sequence (with free flags) and goal side (as in get_input_data), time, projection (d′)
    Returns df [n_free_events x n_time_bins rows, columns above]
    """
    # free decisions
    input_df = input_df[input_df[("free", "")].to_numpy()]
    time_bins = np.unique(input_df[("time", "")])
    info_columns = [c for c in input_df.columns if c[0] not in ["spike_count", "time"]]
    events_df = input_df[info_columns].iloc[:: len(time_bins)].reset_index(drop=True)  # rows are event-major
    counts = input_df.spike_count.to_numpy(float).reshape(len(events_df), len(time_bins), -1)  # [events, bins, units]
    action = events_df[("action", "")].to_numpy()
    place = (events_df[("tower", "")] + "_" + events_df[("heading", "")]).to_numpy()

    # assign trials to folds
    trials = events_df[("trial", "")].unique()
    shuffled_trials = np.random.default_rng(seed).permutation(trials)
    trial2fold = {t: i for i, fold in enumerate(np.array_split(shuffled_trials, n_folds)) for t in fold}
    folds = events_df[("trial", "")].map(trial2fold).to_numpy()

    # fit the axis on training decisions, project held-out decisions
    in_window = (time_bins >= axis_window[0]) & (time_bins < axis_window[1])
    projection = np.full((len(events_df), len(time_bins)), np.nan)
    for fold in range(n_folds):
        train, test = folds != fold, folds == fold
        # z-score clusters on training decisions
        mean, sd = counts[train].mean(axis=(0, 1)), counts[train].std(axis=(0, 1))
        z = (counts[:, :, sd > 0] - mean[sd > 0]) / sd[sd > 0]
        # subtract tower x heading means (training decisions)
        z_train = z[train]
        if remove_place_axis:
            for p in np.unique(place[train]):
                z_train[place[train] == p] -= z_train[place[train] == p].mean(axis=0)
        # axis = mean left - mean right over the axis window
        left, right = action[train] == "turn_left", action[train] == "turn_right"
        axis = z_train[left][:, in_window].mean(axis=(0, 1)) - z_train[right][:, in_window].mean(axis=(0, 1))
        projection[test] = z[test] @ (axis / np.linalg.norm(axis))

    # trial-to-trial SD: deviation from the tower x heading x action mean, pooled over decisions and time bins
    group = place + "_" + action
    group_mean = pd.DataFrame(projection).groupby(group).transform("mean").to_numpy()
    n_groups = len(np.unique(group))
    noise_sd = np.sqrt(np.sum((projection - group_mean) ** 2) / ((len(events_df) - n_groups) * len(time_bins)))

    # one row per decision x time bin
    projection_df = events_df.loc[events_df.index.repeat(len(time_bins))].reset_index(drop=True)
    projection_df[("time", "")] = np.tile(time_bins, len(events_df))
    projection_df[("projection", "")] = (projection / noise_sd).ravel()
    return projection_df


# %% Across sessions


def get_projection_df(
    maze_names=["maze_1", "maze_2"],
    days_on_maze="late",
    window=(-2.5, 2.5),  # s from tower entry
    neighbours="all",  # "all" tower entries or "free" choices only (get_input_data)
    include_multi_units=True,
    n_folds=5,
    axis_window=(-1, 0),  # s from tower entry
    remove_place_axis=True,
    n_jobs=8,
    save=False,
    verbose=True,
):
    """
    Populate (or load cached) held-out left-right projections of free decisions, with their choice sequences, for
    every session (see get_input_data and get_session_projection_df for the settings). Copy of the core of
    distance_scale.get_projection_df. Each combination of settings is cached in its own file, named by all of them.
    Returns df [n_free_events x n_time_bins rows (all sessions), (subject_ID, maze_name, day_on_maze, n_clusters,
    get_session_projection_df columns)]
    """

    def _process_session(session, input_kwargs, projection_kwargs):
        try:
            input_df = get_input_data(session, **input_kwargs)
            projection_df = get_session_projection_df(input_df, **projection_kwargs)
        except Exception as e:
            print(f"Failed to process session {session.name}: {e}")
            return None
        session_info = {
            ("subject_ID", ""): session.subject_ID,
            ("maze_name", ""): session.maze_name,
            ("day_on_maze", ""): session.day_on_maze,
            ("n_clusters", ""): input_df.spike_count.shape[1],
        }
        return pd.concat([pd.DataFrame(session_info, index=projection_df.index), projection_df], axis=1)

    input_kwargs = {"window": window, "neighbours": neighbours, "include_multi_units": include_multi_units}
    projection_kwargs = {"n_folds": n_folds, "axis_window": axis_window, "remove_place_axis": remove_place_axis}
    settings = {"maze_names": maze_names, "days_on_maze": days_on_maze, **input_kwargs, **projection_kwargs}
    label = "_".join(f"{k}-{'+'.join(map(str, v)) if isinstance(v, (list, tuple)) else v}" for k, v in settings.items())
    save_path = RESULTS_DIR / f"projection_{label}.parquet"
    if save_path.exists() and not save:
        if verbose:
            print(f"Loading cached results from {save_path}")
        return pd.read_parquet(save_path)

    rows = []
    for subject_ID in SUBJECT_IDS:
        for maze_name in maze_names:
            if verbose:
                print(f"Loading sessions for {subject_ID} - {maze_name}")
            sessions = gs.get_maze_sessions(
                subject_IDs=[subject_ID],
                maze_names=[maze_name],
                days_on_maze=days_on_maze,
                with_data=["navigation_df", "navigation_spike_counts_df", "cluster_metrics"],
                must_have_data=True,
            )
            sessions = sessions if isinstance(sessions, list) else [sessions]  # one session is not returned as a list
            rows += Parallel(n_jobs=n_jobs)(
                delayed(_process_session)(s, input_kwargs, projection_kwargs) for s in sessions
            )
    projection_df = pd.concat([r for r in rows if r is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        projection_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}")
    return projection_df


# %% Choice regression


def get_decision_data(
    projection_df,
    regressors=[
        "choice_n-3",
        "choice_n-2",
        "choice_n-1",
        "choice_n",
        "choice_n+1",
        "choice_n+2",
        "choice_n+3",
    ],  # and/or "goal_side"
    decisions="all",  # "all", "go_forward" or "turns" (left or right at n)
    complete_sequences_only=False,  # drop decisions with a neighbour outside the trial
):
    """
    Decision-level data for the choice regression: one row per free decision with its regressors, and the held-out
    projection at every time bin. Choices are coded as in get_input_data (left +1/2, right -1/2, forward and go back
    0, missing neighbour 0), so each weight is a left - right separation in d′. With decisions="go_forward", choice_n
    is constant and is left out.
    Returns
        info_df [n_decisions rows, (subject_ID, session, trial, event, action, place)]
        X_df [n_decisions rows, one column per regressor]
        signal [n_decisions, n_time_bins] projection (d′)
        time_bins [n_time_bins] bin centres (s from tower entry)
    """
    # one row per decision (rows are event-major within each session)
    time_bins = np.unique(projection_df[("time", "")])
    events_df = projection_df.iloc[:: len(time_bins)].reset_index(drop=True)
    assert (events_df[("time", "")] == time_bins[0]).all()
    signal = projection_df[("projection", "")].to_numpy().reshape(len(events_df), len(time_bins))

    # select decisions
    keep = np.ones(len(events_df), dtype=bool)
    if decisions == "go_forward":
        keep &= (events_df[("action", "")] == "go_forward").to_numpy()
        regressors = [r for r in regressors if r != "choice_n"]
    elif decisions == "turns":
        keep &= events_df[("action", "")].isin(["turn_left", "turn_right"]).to_numpy()
    if complete_sequences_only:
        keep &= events_df["has_choice"].all(axis=1).to_numpy()
    events_df, signal = events_df[keep].reset_index(drop=True), signal[keep]

    # regressors
    X = {}
    for regressor in regressors:
        if regressor == "goal_side":
            X[regressor] = events_df[("goal_side", "")].to_numpy()
            continue
        X[regressor] = events_df[("choice", regressor.split("_")[1])].to_numpy()

    info_df = pd.DataFrame(
        {
            "subject_ID": events_df[("subject_ID", "")],
            "session": events_df[("maze_name", "")] + "_" + events_df[("day_on_maze", "")].astype(str),
            "trial": events_df[("trial", "")],
            "event": events_df[("event", "")],
            "action": events_df[("action", "")],
            "place": events_df[("tower", "")] + "_" + events_df[("heading", "")],
        }
    )
    return info_df, pd.DataFrame(X), signal, time_bins


def _get_groups(info_df, estimator):
    """Intercept group of each decision: session (pooled) or session x tower x heading (within_place)."""
    group_columns = {"pooled": ["session"], "within_place": ["session", "place"]}[estimator]
    return info_df[group_columns].astype(str).agg("_".join, axis=1).to_numpy()


def _demean(X, groups):
    """Subtract group means from X [n] or [n, k] (equivalent to fitting an intercept per group)."""
    X_df = pd.DataFrame(X)
    return (X_df - X_df.groupby(groups).transform("mean")).to_numpy().reshape(X.shape)


def get_regression_df(
    projection_df,
    regressors=[
        "choice_n-3",
        "choice_n-2",
        "choice_n-1",
        "choice_n",
        "choice_n+1",
        "choice_n+2",
        "choice_n+3",
    ],  # and/or "goal_side"
    decisions="all",  # "all", "go_forward" or "turns"
    complete_sequences_only=False,
    estimator="within_place",  # "pooled" (session intercepts) or "within_place" (session x tower x heading)
):
    """
    Regression of the held-out left-right projection on past, current and future choices (get_decision_data for the
    regressors and decision selection). Per subject (sessions pooled) and time bin, OLS of the projection on the
    regressors with an intercept per group (estimator), fitted by subtracting group means. Weights are left - right
    separations in d′.
    Returns df [n_subjects x n_time_bins x n_regressors rows, (subject_ID, time, regressor, beta, n_decisions)]
    """
    info_df, X_df, signal, time_bins = get_decision_data(
        projection_df, regressors, decisions, complete_sequences_only
    )
    rows = []
    for subject_ID in info_df.subject_ID.unique():
        is_subject = (info_df.subject_ID == subject_ID).to_numpy()
        groups = _get_groups(info_df[is_subject], estimator)
        X = _demean(X_df.to_numpy(float)[is_subject], groups)
        Y = _demean(signal[is_subject], groups)
        betas = np.linalg.lstsq(X, Y, rcond=None)[0]  # [n_regressors, n_time_bins], all time bins at once
        for regressor, beta in zip(X_df.columns, betas):
            rows.append(
                pd.DataFrame(
                    {
                        "subject_ID": subject_ID,
                        "time": time_bins,
                        "regressor": regressor,
                        "beta": beta,
                        "n_decisions": is_subject.sum(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def get_window_stats_df(
    regression_df,
    windows=[(-2, -1), (-1, -0.4), (-0.4, 0), (0, 1), (1, 2)],  # s from tower entry
    alternative="greater",  # one-sample t-test against 0: "greater" or "two-sided"
    correction="fdr_bh",  # across regressors within each window (statsmodels multipletests method), None = off
):
    """
    Across subjects: weight of each regressor averaged over the time bins in each window (equal to the weight fitted
    to the window-averaged signal, as the regressors do not change over time), tested against 0 with a one-sample
    t-test across subjects, p-values corrected across regressors within each window.
    Returns df [n_windows x n_regressors rows, (window, regressor, mean, sem, t, p, p_corrected, n_positive,
    n_subjects)]
    """
    rows = []
    for window in windows:
        in_window = regression_df.time.ge(window[0]) & regression_df.time.lt(window[1])
        beta = regression_df[in_window].groupby(["subject_ID", "regressor"], sort=False).beta.mean().unstack()
        for regressor, b in beta.items():
            t = stats.ttest_1samp(b, 0, alternative=alternative)
            rows.append(
                {
                    "window": window,
                    "regressor": regressor,
                    "mean": b.mean(),
                    "sem": stats.sem(b),
                    "t": t.statistic,
                    "p": t.pvalue,
                    "n_positive": (b > 0).sum(),
                    "n_subjects": len(b),
                }
            )
    stats_df = pd.DataFrame(rows)
    stats_df["p_corrected"] = stats_df.p
    if correction is not None:
        for window, df in stats_df.groupby("window", sort=False):
            stats_df.loc[df.index, "p_corrected"] = multipletests(df.p, method=correction)[1]
    return stats_df


def print_regression_stats(
    regression_df,
    windows=[(-2, -1), (-1, -0.4), (-0.4, 0), (0, 1), (1, 2)],  # s from tower entry
    alternative="greater",
    correction="fdr_bh",
):
    """Print get_window_stats_df: weights (mean ± SEM), t-test and corrected p for each regressor and window."""
    stats_df = get_window_stats_df(regression_df, windows, alternative, correction)
    n = stats_df.n_subjects.iloc[0]
    print(f"weights (d′), mean ± SEM, n = {n} subjects, {alternative} t-test, p corrected: {correction}")
    for regressor, df in stats_df.groupby("regressor", sort=False):
        print(f"{regressor}:")
        for _, row in df.iterrows():
            window, mean, sem = row["window"], row["mean"], row["sem"]
            print(f"    {window[0]} to {window[1]} s: {mean:+.3f} ± {sem:.3f}, t({n - 1}) = {row['t']:.2f}, ", end="")
            print(f"p = {row['p']:.4f}, p corrected = {row['p_corrected']:.4f}, {row['n_positive']}/{n} positive")


# %% Plotting


def plot_regression_weights(
    regression_df,
    cmap="managua",  # diverging: past on the low side, future on the high side, current choice (n) black
    smooth_SD=1,  # time bins, display only
    upsample=10,
    legend=True,
    ax=None,
):
    """
    Weight of each choice regressor over time from entry n (get_regression_df), mean ± SEM across subjects. Colours
    diverge from black (n) towards the past and future, paler for choices further away; goal side grey. Each
    subject's curve is linearly upsampled and Gaussian smoothed
    (smooth_SD time bins; copy of the core of theta_integrator._smooth_upsample).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2.6, 1.8))
    regressors = regression_df.regressor.unique()
    lags = {r: int(r.split("_")[1][1:] or 0) for r in regressors if r.startswith("choice")}
    max_lag = max(abs(lag) for lag in lags.values())
    for regressor in regressors:
        if regressor in lags:
            lag = lags[regressor]
            distance = 0.15 + 0.35 * (abs(lag) - 1) / max(max_lag - 1, 1)  # from the centre of the colour map
            color = "k" if lag == 0 else plt.get_cmap(cmap)(0.5 + np.sign(lag) * distance)
            label = regressor.replace("choice_", "")
        else:
            color, label = "grey", regressor.replace("_", " ")
        beta = regression_df[regression_df.regressor == regressor]
        beta = beta.pivot(index="subject_ID", columns="time", values="beta")  # [subjects, time bins]
        time_bins = beta.columns.to_numpy()
        fine_times = np.linspace(time_bins[0], time_bins[-1], (len(time_bins) - 1) * upsample + 1)
        smooth = interp1d(time_bins, beta.to_numpy(), axis=1)(fine_times)
        smooth = gaussian_filter1d(smooth, smooth_SD * upsample, axis=1, mode="nearest")
        mean, sem = smooth.mean(axis=0), stats.sem(smooth, axis=0)
        ax.fill_between(fine_times, mean - sem, mean + sem, color=color, alpha=0.15, lw=0)
        ax.plot(fine_times, mean, color=color, lw=1.2, label=label)
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time from tower entry n (s)")
    ax.set_ylabel("left - right weight (d′)")
    if legend:
        ax.legend(frameon=False, fontsize="x-small", ncol=2, handlelength=1.5, columnspacing=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_window_weights(
    regression_df,
    window=(-0.8, -0.4),  # s from tower entry, before turn movement starts
    cmap="managua",
    alternative="greater",  # as get_window_stats_df
    correction="fdr_bh",
    alpha=0.05,
    ax=None,
):
    """
    Weight of each choice regressor averaged over window (get_regression_df), against the choice's position relative
    to n: one grey dot per subject, mean ± SEM across subjects in the colours of plot_regression_weights, * where
    the weight differs from 0 across subjects (get_window_stats_df: one-sided t-test, BH-corrected across choices,
    p < alpha).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(1, 1.8))
    in_window = regression_df.time.ge(window[0]) & regression_df.time.lt(window[1])
    choice_df = regression_df[in_window & regression_df.regressor.str.startswith("choice")]
    beta = choice_df.groupby(["subject_ID", "regressor"]).beta.mean().unstack()  # [subjects, regressors]
    lags = np.array([int(r.split("_")[1][1:] or 0) for r in beta.columns])
    beta = beta.iloc[:, np.argsort(lags)]
    lags = np.sort(lags)
    choices_df = regression_df[regression_df.regressor.isin(beta.columns)]  # correct across choices only
    stats_df = get_window_stats_df(choices_df, [window], alternative, correction)
    p_corrected = stats_df.set_index("regressor").p_corrected[beta.columns].to_numpy()
    max_lag = max(abs(lags))
    ax.scatter(np.repeat(lags, len(beta)), beta.to_numpy().T.ravel(), color="silver", s=4, lw=0, zorder=1)
    for lag, b, p in zip(lags, beta.T.to_numpy(), p_corrected):
        distance = 0.15 + 0.35 * (abs(lag) - 1) / max(max_lag - 1, 1)
        color = "k" if lag == 0 else plt.get_cmap(cmap)(0.5 + np.sign(lag) * distance)
        ax.errorbar(lag, b.mean(), stats.sem(b), color=color, marker="o", ms=3.2, lw=0.9, zorder=2)
        if p < alpha:
            above = b.mean() > 0
            y = b.mean() + stats.sem(b) if above else b.mean() - stats.sem(b)
            ax.text(lag, y, "*", ha="center", va="bottom" if above else "top")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(lags, [f"{lag:+d}" if lag else "n" for lag in lags])
    ax.set_xlabel("choice relative to n")
    ax.set_ylabel(f"left - right weight (d′)\n{window[0]:g} to {window[1]:g} s")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


# %% Plotting: summary


def plot_summary(
    neighbours=["all", "free"],  # one row each: "all" tower entries, "free" choices only (get_input_data)
    window=(-0.8, -0.4),  # s from tower entry, before turn movement starts
    fontsize=6,
):
    """
    Summary of the choice regression (default settings, cached projections from get_projection_df), one row per
    neighbour definition (A, B, ...): left, weights of past, current and future choices over time from tower entry n
    (plot_regression_weights), with the pre-turn window shaded; right, weights in the pre-turn window with one-sided,
    BH-corrected t-tests across subjects (plot_window_weights). The right panel shares the left panel's y axis, and
    its colours are the key for the left panel.
    Returns the figure
    """
    rc = {
        "font.size": fontsize,
        "axes.titlesize": fontsize + 0.5,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 0.5,
        "ytick.labelsize": fontsize - 0.5,
        "legend.fontsize": fontsize - 0.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
    labels = {"all": "neighbours: all tower entries", "free": "neighbours: free choices only"}
    n_rows = len(neighbours)
    with plt.rc_context(rc):
        f = plt.figure(figsize=(3.6, 0.3 + 1.75 * n_rows))
        grid = f.add_gridspec(
            n_rows, 2, width_ratios=[1.9, 1], left=0.13, right=0.97, bottom=0.25 / n_rows, top=1 - 0.17 / n_rows,
            wspace=0.3, hspace=0.6,
        )
        rows = []
        for i, n in enumerate(neighbours):
            regression_df = get_regression_df(get_projection_df(neighbours=n, verbose=False))
            ax_time = f.add_subplot(grid[i, 0])
            ax_window = f.add_subplot(grid[i, 1], sharey=ax_time)
            plot_regression_weights(regression_df, legend=False, ax=ax_time)
            ax_time.axvspan(*window, color="0.92", lw=0, zorder=0)
            plot_window_weights(regression_df, window=window, ax=ax_window)
            ax_window.set_ylabel("")
            ax_window.tick_params(labelleft=False)
            ax_window.set_title(f"{window[0]:g} to {window[1]:g} s")
            rows.append((ax_time, chr(ord("A") + i), labels[n]))
        # same y axis in every row
        y_lims = np.array([ax.get_ylim() for ax, _, _ in rows])
        for ax, _, _ in rows:
            ax.set_ylim(y_lims[:, 0].min(), y_lims[:, 1].max())
            ax.set_yticks([0, 0.5, 1, 1.5])
        # row letters and titles at the left edge of the rows (tick labels included)
        f.canvas.draw()
        x0 = min(ax.get_tightbbox().transformed(f.transFigure.inverted()).x0 for ax, _, _ in rows)
        for ax, letter, title in rows:
            y = ax.get_position().y1 + 0.055 / n_rows  # level with the window panel title
            f.text(x0, y, letter, fontsize=fontsize + 3, fontweight="bold", va="baseline")
            f.text(x0 + 0.045, y, title, fontsize=fontsize + 0.5, va="baseline")
        n_subjects = regression_df.subject_ID.nunique()
        f.text(0.005, 0.005, f"mean ± SEM across n = {n_subjects} subjects", fontsize=fontsize - 0.5, color="0.4")
    return f
