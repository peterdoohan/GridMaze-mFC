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
from joblib import Parallel, delayed
from scipy import stats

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
    trial-to-trial SD: deviation from the tower x heading x action mean, pooled over decisions and time bins.
    Columns: event info and distances to goal (as in get_input_data), time, projection (trial-to-trial SDs)
    Returns df [n_free_events x n_time_bins rows, columns above]
    """
    # free decisions away from the goal
    keep = input_df[("free", "")] & (input_df[("steps_to_goal", "geodesic")] >= min_steps_to_goal)
    input_df = input_df[keep.to_numpy()]
    time_bins = np.unique(input_df[("time", "")])
    info_columns = [c for c in input_df.columns if c[0] not in ["spike_count", "time"]]
    events_df = input_df[info_columns].iloc[:: len(time_bins)].reset_index(drop=True)  # rows are event-major
    counts = input_df.spike_count.to_numpy(float).reshape(len(events_df), len(time_bins), -1)  # [events, bins, clusters]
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


def get_separation_df(
    projection_df,
    distance="decision_points_to_goal",  # column of projection_df, e.g. ("distance_to_goal", "geodesic")
    bin_edges=[1, 2, 3, 4, 5, np.inf],  # bins [1, 2), [2, 3), ..., [5, inf)
    estimator="within_place",  # "pooled", "within_place" or "within_place_action"
    signal_window=(-0.8, 0),  # s from tower entry; None fits each time bin separately
):
    """
    Left - right separation of the held-out projection in each distance-to-goal bin, per subject.
    Each left or right decision gets one signal (mean projection over signal_window). Per subject (sessions pooled),
    the signal is regressed on side (+1/2 left, -1/2 right) x distance bin, with an intercept per group:
        pooled: session; within_place: session x tower x heading (left vs right at the same place and heading);
        within_place_action: session x tower x heading x action (same place, heading and turn, different distances).
    Intercepts are fitted by subtracting group means. With within_place_action the turn is fixed within a group, so
    only differences between bins are identified: separation is relative to the farthest bin (set to 0).
    Returns df [n_subjects x n_bins (x n_time_bins) rows, (subject_ID, distance_bin (lower edge), time (if
    signal_window is None), separation, n_decisions)]
    """
    # one signal per left or right decision (per time bin if signal_window is None)
    is_lr = projection_df[("action", "")].isin(["turn_left", "turn_right"])
    time = projection_df[("time", "")]
    in_window = time.ge(signal_window[0]) & time.lt(signal_window[1]) if signal_window is not None else True
    df = projection_df[is_lr & in_window]
    decisions_df = pd.DataFrame(
        {
            "subject_ID": df[("subject_ID", "")],
            "session": df[("maze_name", "")] + "_" + df[("day_on_maze", "")].astype(str),
            "event": df[("event", "")],
            "time": df[("time", "")] if signal_window is None else np.nan,
            "action": df[("action", "")],
            "place": df[("tower", "")] + "_" + df[("heading", "")],
            "distance": df[distance],
            "signal": df[("projection", "")],
        }
    )
    decisions_df = (
        decisions_df.groupby(["subject_ID", "session", "event", "time"], dropna=False)
        .agg({"action": "first", "place": "first", "distance": "first", "signal": "mean"})
        .reset_index()
    )
    decisions_df["bin"] = pd.cut(decisions_df.distance, bin_edges, right=False, labels=False)
    decisions_df = decisions_df.dropna(subset="bin")
    group_columns = {
        "pooled": ["session"],
        "within_place": ["session", "place"],
        "within_place_action": ["session", "place", "action"],
    }[estimator]

    # per subject (and time bin): regress signal on side x distance bin, intercept per group
    rows = []
    for (subject_ID, t), g in decisions_df.groupby(["subject_ID", "time"], dropna=False):
        side = np.where(g.action == "turn_left", 0.5, -0.5)
        X = side[:, None] * (g.bin.to_numpy()[:, None] == np.arange(len(bin_edges) - 1))  # [n_decisions, n_bins]
        if estimator == "within_place_action":
            X = X[:, :-1]  # farthest bin is the reference
        groups = g[group_columns].astype(str).agg("_".join, axis=1).to_numpy()
        yX = pd.DataFrame(np.column_stack([g.signal, X]))
        yX = (yX - yX.groupby(groups).transform("mean")).to_numpy()  # subtract group means = group intercepts
        separation = np.linalg.lstsq(yX[:, 1:], yX[:, 0], rcond=None)[0]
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


# %% Plotting


def _bin_labels(distance_bins):
    """Labels for bins given by their lower edges, last bin open-ended: e.g. [1, 3] -> ["1-2", "3+"] for counts."""
    labels = []
    for lower, upper in zip(distance_bins[:-1], distance_bins[1:]):
        is_count = float(lower).is_integer() and float(upper).is_integer()
        top = upper - 1 if is_count else upper
        labels.append(f"{lower:g}" if top == lower else f"{lower:g}-{top:g}")
    return labels + [f"{distance_bins[-1]:g}+"]


def plot_separation_by_distance(separation_df, xlabel="decision points to goal", color="k", ax=None):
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
    ax.set_ylabel("left - right separation\n(trial-to-trial SD)")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_separation_timecourse(separation_df, legend_title="decision points to goal", cmap="GnBu_r", ax=None):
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
    ax.set_ylabel("left - right separation\n(trial-to-trial SD)")
    ax.legend(frameon=False, fontsize=6, title=legend_title, title_fontsize=6, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    return ax
