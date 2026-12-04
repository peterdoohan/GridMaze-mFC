"""
Scaling of the left-right decision axis with distance to goal.

Before each tower entry, population activity separates upcoming left and right turns along a left-right decision
axis. Here we ask whether this separation is larger closer to the goal, as expected if the axis integrates evidence
for the goal-directed turn that grows as the goal gets nearer, and which distance metric (decision points, steps,
geodesic, euclidean, ...) best accounts for the scaling.

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from itertools import combinations
from joblib import Parallel, delayed
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import get_clusters as gc
from GridMaze.maze import representations as mr

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "egocentric_action" / "distance_scale"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

FRAME_RATE = 60  # Hz

# %% Input data


def get_input_data(
    session,
    window=(-2, 1),  # s from tower entry
    time_bin=0.1,  # s
    actions=["turn_left", "turn_right", "go_forward"],
    include_multi_units=True,
):
    """
    Tower-entry aligned spike counts, summed in time bins around each entry, with the distance to goal at entry.
    Copy of the core of theta_integrator.get_input_data (same events, tower and arrival heading), without theta phase.
    Events are frames labelled with an egocentric action during navigation (the frame of entry into the tower where
    the action is made); events whose window runs outside the session are dropped. Windows of nearby events overlap.
    Columns:
        event info: event, trial, action, free (choice degree > 2), tower, heading (arrival direction), goal,
            time (bin centre, s)
        distance to goal at the entry frame:
            distance_to_goal (geodesic, euclidean, manhattan, future): as in navigation_df (m)
            steps_to_goal (geodesic, future): towers on the shortest path to the goal / on the path taken to the goal
            progress_to_goal (path_length, time): fraction of the trial's path / time still to go, as in navigation_df
            decision_points_to_goal: towers with > 2 bridges on the shortest path to the goal, counting the entered
                tower but not the goal (fewest over equally short paths)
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
    is_event = navigation_df.action.basic.isin(actions) & navigation_df.trial_phase.eq("navigation")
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

    # decision points to goal: towers with > 2 bridges on the shortest path from the entered tower (counted) to the
    # goal (not counted)
    event_df = navigation_df.iloc[event_frames]
    simple_maze = session.simple_maze()
    label2coord = mr.get_maze_label2coord(simple_maze)
    tower_goal2decision_points = {}
    for tower, goal in set(zip(event_df.maze_position.simple, event_df.goal)):
        shortest_paths = nx.all_shortest_paths(simple_maze, label2coord[tower], label2coord[goal])
        tower_goal2decision_points[(tower, goal)] = min(
            sum(simple_maze.degree(t) > 2 for t in path[:-1]) for path in shortest_paths
        )

    # event info and distances to goal at entry
    info_df = pd.DataFrame(
        {
            ("event", ""): np.arange(len(event_frames)),
            ("trial", ""): event_df.trial.to_numpy(),
            ("action", ""): event_df.action.basic.to_numpy(),
            ("free", ""): event_df.action.choice_degree.gt(2).to_numpy(),
            ("tower", ""): event_df.maze_position.simple.to_numpy(),
            ("heading", ""): heading,
            ("goal", ""): event_df.goal.to_numpy(),
            **{("distance_to_goal", m): event_df.distance_to_goal[m].to_numpy() for m in event_df.distance_to_goal},
            **{  # navigation_df counts bridges too
                ("steps_to_goal", m): event_df.steps_to_goal[m].to_numpy() / 2 for m in ["geodesic", "future"]
            },
            **{("progress_to_goal", m): event_df.progress_to_goal[m].to_numpy() for m in event_df.progress_to_goal},
            ("decision_points_to_goal", ""): [
                tower_goal2decision_points[k] for k in zip(event_df.maze_position.simple, event_df.goal)
            ],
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
    min_steps_to_goal=2,  # towers
    remove_place_axis=True,
    seed=0,
):
    """
    Held-out projection of population activity onto the left-right decision axis, for free decisions.
    Trials are split into folds (as in theta_integrator.get_event_data). For each fold, clusters are z-scored on the
    training decisions, tower x heading means are subtracted (remove_place_axis), and the axis is the unit-norm
    difference between mean left and right turn activity over axis_window. Held-out decisions are projected onto the
    axis at every time bin, without place removal (place is handled downstream). The projection is divided by its
    trial-to-trial SD: deviation from the tower x heading x action mean, pooled over decisions and time bins, so
    left - right differences are in d′ units.
    Columns: event info and distances to goal (as in get_input_data), time, projection (d′)
    Returns df [n_free_events x n_time_bins rows, columns above]
    """
    # free decisions away from the goal
    keep = input_df[("free", "")] & (input_df[("steps_to_goal", "geodesic")] >= min_steps_to_goal)
    input_df = input_df[keep.to_numpy()]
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
    include_multi_units=True,
    n_folds=5,
    axis_window=(-1, 0),  # s from tower entry
    min_steps_to_goal=2,  # towers
    remove_place_axis=True,
    n_jobs=8,
    save=False,
    verbose=True,
):
    """
    Populate (or load cached) held-out left-right projections of free decisions for every session (see
    get_session_projection_df for the settings). Each combination of settings is cached in its own file, named by all
    of them.
    Returns df [n_free_events x n_time_bins rows (all sessions), (subject_ID, maze_name, day_on_maze, n_clusters,
    get_session_projection_df columns)]
    """

    def _process_session(session, include_multi_units, projection_kwargs):
        try:
            input_df = get_input_data(session, include_multi_units=include_multi_units)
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

    projection_kwargs = {
        "n_folds": n_folds,
        "axis_window": axis_window,
        "min_steps_to_goal": min_steps_to_goal,
        "remove_place_axis": remove_place_axis,
    }
    settings = {
        "maze_names": maze_names,
        "days_on_maze": days_on_maze,
        "include_multi_units": include_multi_units,
        **projection_kwargs,
    }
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
                delayed(_process_session)(s, include_multi_units, projection_kwargs) for s in sessions
            )
    projection_df = pd.concat([r for r in rows if r is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        projection_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}")
    return projection_df


# %% Separation by distance to goal


def get_decision_df(projection_df, signal_window=(-0.8, 0)):
    """
    One row per left or right decision, with signal = mean projection over signal_window (s from tower entry), the
    decision info and its distances to goal. Distance columns are named "level_0.level_1" (e.g.
    distance_to_goal.geodesic, decision_points_to_goal). signal_window=None keeps one row per decision x time bin.
    Returns df [n_decisions (x n_time_bins) rows, (subject_ID, session, trial, event, time, action, place, distance
    columns, signal)]
    """
    is_lr = projection_df[("action", "")].isin(["turn_left", "turn_right"])
    time = projection_df[("time", "")]
    in_window = time.ge(signal_window[0]) & time.lt(signal_window[1]) if signal_window is not None else True
    df = projection_df[is_lr & in_window]
    distance_levels = ["distance_to_goal", "steps_to_goal", "progress_to_goal", "decision_points_to_goal"]
    distance_columns = [c for c in df.columns if c[0] in distance_levels]
    decision_df = pd.DataFrame(
        {
            "subject_ID": df[("subject_ID", "")],
            "session": df[("maze_name", "")] + "_" + df[("day_on_maze", "")].astype(str),
            "trial": df[("trial", "")],
            "event": df[("event", "")],
            "time": df[("time", "")] if signal_window is None else np.nan,
            "action": df[("action", "")],
            "place": df[("tower", "")] + "_" + df[("heading", "")],
            **{".".join(filter(None, c)): df[c] for c in distance_columns},
            "signal": df[("projection", "")],
        }
    ).reset_index(drop=True)
    if signal_window is None:
        return decision_df
    info_columns = [c for c in decision_df.columns if c not in ["subject_ID", "session", "event", "time", "signal"]]
    return (
        decision_df.groupby(["subject_ID", "session", "event", "time"], dropna=False)
        .agg({**{c: "first" for c in info_columns}, "signal": "mean"})
        .reset_index()
    )


def _get_groups(decision_df, estimator):
    """Intercept group of each decision: session (pooled), x place (within_place), x action (within_place_action)."""
    group_columns = {
        "pooled": ["session"],
        "within_place": ["session", "place"],
        "within_place_action": ["session", "place", "action"],
    }[estimator]
    return decision_df[group_columns].astype(str).agg("_".join, axis=1).to_numpy()


def _demean(X, groups):
    """Subtract group means from X [n] or [n, k] (equivalent to fitting an intercept per group)."""
    X_df = pd.DataFrame(X)
    return (X_df - X_df.groupby(groups).transform("mean")).to_numpy().reshape(X.shape)


def get_separation_df(
    projection_df,
    distance="decision_points_to_goal",  # get_decision_df distance column, e.g. "distance_to_goal.geodesic"
    bin_edges=[1, 2, 3, 4, 5, np.inf],  # bins [1, 2), [2, 3), ..., [5, inf)
    estimator="within_place",  # "pooled", "within_place" or "within_place_action"
    signal_window=(-0.8, 0),  # s from tower entry; None fits each time bin separately
):
    """
    Left - right separation (d′) of the held-out projection in each distance-to-goal bin, per subject.
    Each left or right decision gets one signal (get_decision_df). Per subject (sessions pooled), the signal is
    regressed on side (+1/2 left, -1/2 right) x distance bin, with an intercept per group:
        pooled: session; within_place: session x tower x heading (left vs right at the same place and heading);
        within_place_action: session x tower x heading x action (same place, heading and turn, different distances).
    Intercepts are fitted by subtracting group means. With within_place_action the turn is fixed within a group, so
    only differences between bins are identified: separation is relative to the farthest bin (set to 0).
    Returns df [n_subjects x n_bins (x n_time_bins) rows, (subject_ID, distance_bin (lower edge), time (if
    signal_window is None), separation, n_decisions)]
    """
    decision_df = get_decision_df(projection_df, signal_window)
    decision_df["bin"] = pd.cut(decision_df[distance], bin_edges, right=False, labels=False)
    decision_df = decision_df.dropna(subset="bin")

    # per subject (and time bin): regress signal on side x distance bin, intercept per group
    rows = []
    for (subject_ID, t), g in decision_df.groupby(["subject_ID", "time"], dropna=False):
        side = np.where(g.action == "turn_left", 0.5, -0.5)
        X = side[:, None] * (g.bin.to_numpy()[:, None] == np.arange(len(bin_edges) - 1))  # [n_decisions, n_bins]
        if estimator == "within_place_action":
            X = X[:, :-1]  # farthest bin is the reference
        groups = _get_groups(g, estimator)
        separation = np.linalg.lstsq(_demean(X, groups), _demean(g.signal.to_numpy(), groups), rcond=None)[0]
        if estimator == "within_place_action":
            separation = np.append(separation, 0.0)
        n_decisions = np.bincount(g.bin.astype(int), minlength=len(bin_edges) - 1)
        separation[n_decisions == 0] = np.nan
        rows.append(
            pd.DataFrame(
                {
                    "subject_ID": subject_ID,
                    "distance_bin": bin_edges[:-1],
                    "time": t,
                    "separation": separation,
                    "n_decisions": n_decisions,
                }
            )
        )
    separation_df = pd.concat(rows, ignore_index=True)
    return separation_df.drop(columns="time") if signal_window is not None else separation_df


def get_quantile_separation_df(
    projection_df,
    distance="distance_to_goal.future",  # get_decision_df distance column
    n_quantiles=3,  # per subject (3 = tertiles): near = lowest, far = highest, mid in between
    signal_window=None,  # None = every time bin, as for plot_turn_divergence
):
    """
    Within-place left - right separation (get_separation_df) in per-subject quantile bins of distance to goal, over
    that subject's free left and right decisions (sessions pooled; a decision on a cut point goes to the nearer bin).
    Every bin has its own side x bin regressor.
    Returns df [n_subjects x n_quantiles (x n_time_bins) rows, (subject_ID, group (near, mid..., far), time,
    separation (d′), n_decisions, near_edge (upper cut of near, m), far_edge (lower cut of far, m))]
    """
    labels = ["near"] + (["mid"] if n_quantiles == 3 else [f"mid{i}" for i in range(1, n_quantiles - 1)]) + ["far"]
    decision_df = get_decision_df(projection_df)
    subject_dfs = []
    for subject_ID, g in decision_df.groupby("subject_ID"):
        cuts = g[distance].quantile(np.arange(1, n_quantiles) / n_quantiles).to_numpy()
        bin_edges = [-np.inf, *(cuts + 1e-9), np.inf]  # bins are [lower, upper), so near is <= the first cut
        subject_df = get_separation_df(
            projection_df[projection_df[("subject_ID", "")] == subject_ID],
            distance=distance,
            bin_edges=bin_edges,
            signal_window=signal_window,
        )
        subject_df["group"] = subject_df.distance_bin.map(dict(zip(bin_edges[:-1], labels)))
        subject_dfs.append(subject_df.drop(columns="distance_bin").assign(near_edge=cuts[0], far_edge=cuts[-1]))
    return pd.concat(subject_dfs, ignore_index=True)


def print_separation_stats(separation_df):
    """
    Across subjects: separation in each distance bin (mean ± SEM) and first minus last bin (paired t-test).
    Use get_separation_df with signal_window set (one time window), e.g. bin_edges=[1, 3, np.inf] for near vs far.
    """
    separation = separation_df.pivot(index="subject_ID", columns="distance_bin", values="separation")
    n = len(separation)
    for distance_bin, s in separation.items():
        print(f"distance bin from {distance_bin}: {s.mean():.2f} ± {stats.sem(s):.2f}")
    diff = separation.iloc[:, 0] - separation.iloc[:, -1]
    t = stats.ttest_1samp(diff, 0)
    print(f"first - last bin: {diff.mean():.2f} ± {stats.sem(diff):.2f} (mean ± SEM, n = {n} subjects), ", end="")
    print(f"t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.4f}, {(diff > 0).sum()}/{n} subjects positive")


# %% Distance metric comparison


def get_metric_comparison_df(
    projection_df,
    metrics=[
        "decision_points_to_goal",
        "steps_to_goal.geodesic",
        "steps_to_goal.future",
        "distance_to_goal.geodesic",
        "distance_to_goal.euclidean",
        "distance_to_goal.manhattan",
        "distance_to_goal.future",
        "progress_to_goal.path_length",
        "progress_to_goal.time",
    ],
    encoding="rank",  # "rank" or "bins"
    n_bins=4,  # for encoding="bins"
    estimator="within_place",  # intercept groups, as in get_separation_df
    signal_window=(-0.8, 0),  # s from tower entry
    n_folds=5,
    n_repeats=5,
    seed=0,
):
    """
    Which distance metric best accounts for the scaling of left - right separation, by cross-validated regression
    (the regression counterpart of distance_to_goal.distance_metrics pairwise CPDs).
    Per subject, the signal of each left or right decision (get_decision_df) is modelled as
        signal = group intercept + side x (b0 + f(metric_1) + f(metric_2)), side = +1/2 left, -1/2 right,
    with f = z-scored within-subject percentile (encoding="rank") or equal-count bin indicators, first bin the
    reference (encoding="bins"). Trials are split into folds; models are fit on training trials and their squared error
    summed over held-out decisions (intercepts refit within each set), averaged over n_repeats fold assignments.
    Unique contribution of metric_1 beyond metric_2: CPD_1 = 100 x (RSS without metric_1 - RSS full) / RSS without
    metric_1 (and vice versa); metric_2 = "none" gives each metric alone against the model with no scaling.
    Returns df [n_subjects x (n_metrics + n_metric_pairs) rows, (subject_ID, metric_1, metric_2, CPD_1, CPD_2)]
    """
    decision_df = get_decision_df(projection_df, signal_window).dropna(subset=metrics)
    models = [()] + [(m,) for m in metrics] + list(combinations(metrics, 2))
    rows = []
    for subject_ID, g in decision_df.groupby("subject_ID"):
        y = g.signal.to_numpy()
        side = np.where(g.action == "turn_left", 0.5, -0.5)
        groups = _get_groups(g, estimator)

        # design matrix: side (overall separation; absorbed by the intercepts if the turn is fixed within groups) and
        # side x f(metric) for each metric
        columns = {"side": [0]} if estimator != "within_place_action" else {"side": []}
        blocks = [side[:, None]] if estimator != "within_place_action" else []
        for metric in metrics:
            percentile = stats.rankdata(g[metric]) / len(g)  # ties share a percentile
            if encoding == "rank":
                f = stats.zscore(percentile)[:, None]
            else:
                bins = np.minimum((percentile * n_bins).astype(int), n_bins - 1)
                f = (bins[:, None] == np.arange(1, n_bins)).astype(float)
            n_columns = sum(b.shape[1] for b in blocks)
            columns[metric] = list(range(n_columns, n_columns + f.shape[1]))
            blocks.append(side[:, None] * f)
        X = np.column_stack(blocks)

        # cross-validated squared error of each model, folds over trials
        trial_IDs = (g.session + "_" + g.trial.astype(str)).to_numpy()
        trials = np.unique(trial_IDs)
        rss = {model: 0.0 for model in models}
        for repeat in range(n_repeats):
            shuffled_trials = np.random.default_rng(seed + repeat).permutation(trials)
            trial2fold = {t: i for i, fold in enumerate(np.array_split(shuffled_trials, n_folds)) for t in fold}
            folds = np.array([trial2fold[t] for t in trial_IDs])
            for fold in range(n_folds):
                train, test = folds != fold, folds == fold
                y_train, y_test = _demean(y[train], groups[train]), _demean(y[test], groups[test])
                X_train, X_test = _demean(X[train], groups[train]), _demean(X[test], groups[test])
                for model in models:
                    model_columns = columns["side"] + [c for m in model for c in columns[m]]
                    if model_columns:
                        beta = np.linalg.lstsq(X_train[:, model_columns], y_train, rcond=None)[0]
                        residual = y_test - X_test[:, model_columns] @ beta
                    else:
                        residual = y_test
                    rss[model] += np.sum(residual**2) / n_repeats

        # unique contributions
        for metric in metrics:
            CPD = 100 * (rss[()] - rss[(metric,)]) / rss[()]
            rows.append(
                {"subject_ID": subject_ID, "metric_1": metric, "metric_2": "none", "CPD_1": CPD, "CPD_2": np.nan}
            )
        for metric_1, metric_2 in combinations(metrics, 2):
            full = rss[(metric_1, metric_2)]
            rows.append(
                {
                    "subject_ID": subject_ID,
                    "metric_1": metric_1,
                    "metric_2": metric_2,
                    "CPD_1": 100 * (rss[(metric_2,)] - full) / rss[(metric_2,)],
                    "CPD_2": 100 * (rss[(metric_1,)] - full) / rss[(metric_1,)],
                }
            )
    return pd.DataFrame(rows)


def print_metric_comparison_stats(metric_comparison_df):
    """
    Across subjects: each metric alone (CPD vs no scaling, t-test against 0), and for each pair the difference in
    unique contribution CPD_1 - CPD_2 (paired t-test).
    """
    single_df = metric_comparison_df[metric_comparison_df.metric_2 == "none"]
    n = single_df.subject_ID.nunique()
    print(f"each metric alone, CPD (%) vs no scaling, mean ± SEM, n = {n} subjects:")
    CPDs = single_df.pivot(index="subject_ID", columns="metric_1", values="CPD_1")
    for metric, CPD in CPDs[CPDs.mean().sort_values(ascending=False).index].items():
        t = stats.ttest_1samp(CPD, 0)
        print(f"    {metric}: {CPD.mean():.2f} ± {stats.sem(CPD):.2f}, ", end="")
        print(f"t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.4f}")
    print("pairs, unique CPD (%) of metric_1 | metric_2, difference (paired t-test):")
    pair_df = metric_comparison_df[metric_comparison_df.metric_2 != "none"]
    for (metric_1, metric_2), df in pair_df.groupby(["metric_1", "metric_2"], sort=False):
        diff = (df.CPD_1 - df.CPD_2).to_numpy()
        t = stats.ttest_1samp(diff, 0)
        print(f"    {metric_1} vs {metric_2}: {df.CPD_1.mean():.2f} | {df.CPD_2.mean():.2f}, ", end="")
        print(f"diff {diff.mean():+.2f} ± {stats.sem(diff):.2f}, p = {t.pvalue:.4f}, {(diff > 0).sum()}/{n}")


# %% Plotting


def _bin_labels(distance_bins):
    """Labels for bins given by their lower edges, last bin open-ended: e.g. [1, 3] -> ["1-2", "3+"] for counts."""
    labels = []
    for lower, upper in zip(distance_bins[:-1], distance_bins[1:]):
        is_count = float(lower).is_integer() and float(upper).is_integer()
        top = upper - 1 if is_count else upper
        labels.append(f"{lower:g}" if top == lower else f"{lower:g}-{top:g}")
    return labels + [f"{distance_bins[-1]:g}+"]


def plot_separation_by_distance(separation_df, xlabel="decision points to goal", color="darkviolet", ax=None):
    """
    Left - right separation in each distance bin (get_separation_df with signal_window set): one grey line per
    subject, mean ± SEM across subjects.
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 2))
    separation = separation_df.pivot(index="subject_ID", columns="distance_bin", values="separation")
    x = np.arange(separation.shape[1])
    ax.plot(x, separation.to_numpy().T, color="silver", lw=0.8, zorder=1)
    ax.errorbar(x, separation.mean(), separation.sem(), color=color, marker="o", ms=3, lw=1.5, zorder=2)
    ax.set_xticks(x, _bin_labels(separation.columns.to_numpy()))
    ax.set_xlabel(xlabel)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("left - right separation (d′)")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_separation_timecourse(separation_df, legend_title="decision points to goal", cmap="Purples_r", ax=None):
    """
    Left - right separation over time from tower entry (get_separation_df with signal_window=None), one line per
    distance bin (dark = nearest), mean ± SEM across subjects.
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 2))
    distance_bins = np.sort(separation_df.distance_bin.unique())
    colors = plt.get_cmap(cmap)(np.linspace(0.1, 0.6, len(distance_bins)))
    for distance_bin, label, color in zip(distance_bins, _bin_labels(distance_bins), colors):
        bin_df = separation_df[separation_df.distance_bin == distance_bin]
        separation = bin_df.pivot(index="subject_ID", columns="time", values="separation")
        times, mean, sem = separation.columns.to_numpy(), separation.mean(), separation.sem()
        ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=0.3, lw=0)
        ax.plot(times, mean, color=color, lw=1.5, label=label)
    ax.axvline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time from tower entry (s)")
    ax.set_ylabel("left - right separation (d′)")
    ax.legend(frameon=False, fontsize=6, title=legend_title, title_fontsize=6, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


# %% Plotting: summary


def plot_turn_divergence(
    quantile_separation_df,
    colors={"turn_left": "royalblue", "turn_right": "crimson"},  # as theta_integrator ACTION_COLORS
    group_styles={"near": (0, 1.5, "near"), "far": (0.55, 0.9, "far")},  # group: (mix with white, line width, label)
    legend_title="future distance to goal",
    smooth_SD=1,  # time bins, display only
    upsample=10,
    ax=None,
):
    """
    For display: left and right curves over time from tower entry are + and - half the within-place left - right
    separation (get_quantile_separation_df with signal_window=None), so they are mirror images about 0 by
    construction; near (full colour) and far from the goal (pale). Mean ± SEM across subjects of separation / 2.
    Each subject's curve is linearly upsampled and Gaussian smoothed (smooth_SD time bins; copy of the core of
    theta_integrator._smooth_upsample).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 1.6))
    for group, (light, lw, label) in group_styles.items():
        group_df = quantile_separation_df[quantile_separation_df.group == group]
        half = group_df.pivot(index="subject_ID", columns="time", values="separation") / 2  # [subjects, time bins]
        time_bins = half.columns.to_numpy()
        fine_times = np.linspace(time_bins[0], time_bins[-1], (len(time_bins) - 1) * upsample + 1)
        smooth = interp1d(time_bins, half.to_numpy(), axis=1)(fine_times)
        smooth = gaussian_filter1d(smooth, smooth_SD * upsample, axis=1, mode="nearest")
        mean, sem = smooth.mean(axis=0), stats.sem(smooth, axis=0)
        for action, sign in zip(colors, [1, -1]):
            color = (1 - light) * np.array(to_rgb(colors[action])) + light
            ax.fill_between(fine_times, sign * mean - sem, sign * mean + sem, color=color, alpha=0.15, lw=0)
            ax.plot(fine_times, sign * mean, color=color, lw=lw, zorder=3 - light)  # near on top
        ax.plot([], [], color=str(0.15 + 0.85 * light), lw=lw, label=label)  # grey lightness key
    ax.axvline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.axhline(0, color="k", lw=0.5)
    for action, y, va in [("turn_left", 0.97, "top"), ("turn_right", 0.03, "bottom")]:
        ax.text(0.04, y, action.split("_")[-1], transform=ax.transAxes, color=colors[action], fontweight="bold", va=va)
    ax.legend(
        title=legend_title,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=2,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.4,
        borderaxespad=0,
        title_fontsize="small",
        fontsize="small",
    )
    ax.set_xticks([-2, -1, 0, 1])
    ax.set_xlabel("time from tower entry (s)")
    ax.set_ylabel("left-right axis (d′)")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_separation_by_future_distance(
    projection_df,
    distance="distance_to_goal.future",
    bin_edges=[0, 0.5, 0.75, 1, 1.5, 2.5, np.inf],  # m, >= 200 decisions per bin in every subject
    color="darkviolet",  # left - right separation
    xlabel="future distance to goal (m)",
    ax=None,
):
    """
    Left - right separation (within-place, get_separation_df, -0.8..0 s) in bins of distance to goal, mean ± SEM
    across subjects (shaded). x = median distance of the decisions in each bin, mean across subjects (log axis, as
    distances are skewed).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(1.8, 1.6))
    separation_df = get_separation_df(projection_df, distance=distance, bin_edges=bin_edges)
    separation = separation_df.pivot(index="subject_ID", columns="distance_bin", values="separation")
    decision_df = get_decision_df(projection_df)
    decision_df["bin"] = pd.cut(decision_df[distance], bin_edges, right=False, labels=bin_edges[:-1])
    x = decision_df.groupby(["subject_ID", "bin"], observed=True)[distance].median().unstack().mean()
    mean, sem = separation.mean(), separation.sem()
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
    ax.plot(x, mean, color=color, lw=1.2, marker="o", ms=2.5)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("left - right separation (d′)")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_metric_heatmap(
    metric_comparison_df,
    labels={
        "distance_to_goal.future": "future",
        "distance_to_goal.geodesic": "geodesic",
        "distance_to_goal.euclidean": "euclidean",
        "distance_to_goal.manhattan": "manhattan",
    },
    colors=["0.7", "0.15"],  # significant cells, grey to near black (non-significant cells are paler)
    alpha=0.05,
    ax=None,
):
    """
    Pairwise unique contributions (get_metric_comparison_df): cell (row, column) = cross-validated CPD (%) of the row
    metric beyond the column metric, mean across subjects; coloured only if > 0 across subjects (one-sample t-test,
    one-sided, p < alpha), otherwise pale grey. Diagonal blank.
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(1.8, 1.6))
    metrics = list(labels)
    pair_df = metric_comparison_df[metric_comparison_df.metric_2 != "none"]
    both_ways_df = pd.concat(
        [
            pair_df.rename(columns={"metric_1": "row", "metric_2": "column", "CPD_1": "CPD"}),
            pair_df.rename(columns={"metric_2": "row", "metric_1": "column", "CPD_2": "CPD"}),
        ],
        ignore_index=True,
    )
    CPD = both_ways_df.groupby(["row", "column"]).CPD
    mean = CPD.mean().unstack().reindex(index=metrics, columns=metrics)
    p = CPD.apply(lambda c: stats.ttest_1samp(c, 0, alternative="greater").pvalue)
    p = p.unstack().reindex(index=metrics, columns=metrics)
    n = len(metrics)
    grey = LinearSegmentedColormap.from_list("", ["0.94"] * 2)
    ax.imshow(np.where(np.eye(n, dtype=bool), np.nan, 1), cmap=grey, vmin=0, vmax=1)  # grey off-diagonal cells
    image = ax.imshow(mean.where(p < alpha), cmap=LinearSegmentedColormap.from_list("", colors), vmin=0)
    cbar = ax.figure.colorbar(image, ax=ax, shrink=0.8, aspect=15, pad=0.1)
    cbar.set_label("unique CPD of row\nbeyond column (%)")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=2)
    ax.set_xticks(range(n), [labels[m] for m in metrics], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), [labels[m] for m in metrics])
    ax.tick_params(length=0)
    # white lines between cells
    ax.set_xticks(np.arange(1, n) - 0.5, minor=True)
    ax.set_yticks(np.arange(1, n) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    return ax


def plot_summary(projection_df, quantile_separation_df, metric_comparison_df, fontsize=6):
    """
    One-row summary: A left and right turns diverge more near than far from the goal (plot_turn_divergence),
    B left - right separation vs future distance to goal (plot_separation_by_future_distance), C pairwise unique
    contributions of four distance metrics (plot_metric_heatmap).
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
    with plt.rc_context(rc):
        f = plt.figure(figsize=(5.6, 2))
        grid = f.add_gridspec(
            1, 3, width_ratios=[1.35, 1.1, 1.45], left=0.1, right=0.93, bottom=0.25, top=0.8, wspace=0.5
        )
        ax_A, ax_B, ax_C = f.add_subplot(grid[0]), f.add_subplot(grid[1]), f.add_subplot(grid[2])
        edges = quantile_separation_df.groupby("subject_ID")[["near_edge", "far_edge"]].first().mean()  # m
        group_styles = {
            "near": (0, 1.5, f"near (≤ {edges.near_edge:.1f} m)"),
            "far": (0.55, 0.9, f"far (> {edges.far_edge:.1f} m)"),
        }
        plot_turn_divergence(quantile_separation_df, group_styles=group_styles, ax=ax_A)
        plot_separation_by_future_distance(projection_df, ax=ax_B)
        plot_metric_heatmap(metric_comparison_df, ax=ax_C)
        # panel letters and titles at each panel's left edge (tick labels included)
        f.canvas.draw()
        panels = [
            (ax_A, "A", "turns diverge more near the goal"),
            (ax_B, "B", "scaling with distance"),
            (ax_C, "C", "path vs straight-line distance"),
        ]
        for ax, letter, title in panels:
            x0 = ax.get_tightbbox().transformed(f.transFigure.inverted()).x0
            f.text(x0, 0.93, letter, fontsize=fontsize + 3, fontweight="bold", va="baseline")
            f.text(x0 + 0.023, 0.93, title, fontsize=fontsize + 0.5, va="baseline")
        n = projection_df[("subject_ID", "")].nunique()
        f.text(0.005, 0.01, f"mean ± SEM across n = {n} subjects", fontsize=fontsize - 0.5, color="0.4")
    return f
