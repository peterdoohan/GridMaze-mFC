"""
How far into the future and past can we decode the animal's place from mFC activity, beyond what it is doing now,
and is the past decoded better than the future? A rebuild of future_decoding.py that treats past and future decoders
identically. In the original, past looked better decoded than future because of asymmetries in the analysis:
    1. A place-direction is a place plus the direction of the move made when leaving it. So the current
       place-direction gives away the next place but not the previous one, and a future place-direction label reaches
       one place further ahead than a past one reaches back. Here the labels are the places n visits ahead or behind,
       and the baseline is the current place-direction plus the previous place, so past and future are mirror images.
       Fitting the same decoders without the previous place (previous_place=False) brings back a past > future
       asymmetry.
    2. Steps are counted when the place changes. Tracking jitter across a place boundary that is too brief to show up
       in the 0.2 s bins can flip the direction mid-visit, and the original counted each flip as a step.
    3. Past and future decoders at each offset are trained and tested on the same samples (both labels defined) with
       the same trial folds, so their predictions pair sample by sample. The original trained each decoder on the
       samples where its own label existed, with new unseeded folds.
As the original, bins are kept within 30 steps of the goal along the path the animal went on to take, so the analysis
covers goal-directed navigation rather than off task behaviour.
Decoding gain = held-out decoding with spikes minus without, at decision points (as the original: future decoding
where the next visit is a junction, past decoding where the previous visit is one). Decoding is scored per sample by
accuracy (is the most likely place the true one?) or by the predicted probability of the true place, which also counts
shifts in probability that do not change the most likely place, so is less noisy (stats and plots: `metric`).
In this file: input data (visits and labels), session decoding, the cross-session driver, past vs future stats and
plots, and how predictable the past and future labels are from behaviour alone (label entropy and
predictability).
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import ttest_1samp, ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import downsample as ds
from GridMaze.maze import representations as mr
from GridMaze.maze import plotting as mp
from GridMaze.paths import RESULTS_PATH

# %% Global Variables

RESULTS_DIR = RESULTS_PATH / "place_direction"  # results saved as future_decoding2*.parquet (see get_decoding_df)

# %% Input data


def get_input_df(session, max_offset=12, max_steps_to_goal=30, resolution=0.2, min_spikes=300):
    """
    Navigation bins (`resolution` s) with spike counts (single and multi units with >= `min_spikes` spikes in the kept
    bins), labelled with the place of the visit n visits ahead ("future") or behind ("past") for n <= `max_offset`, and
    the time to it (lag, s: until it starts for future, since it ended for past). A visit is a run of bins in one place;
    time at the goal or outside navigation ends the sequence, as in future_decoding.get_past_and_future_states. A
    visit's place-direction (also given to all its bins) takes the direction of its last bin, i.e. the move to the
    next visit. Bins are kept if the previous and next visits exist and they are within `max_steps_to_goal` steps of the
    goal along the path the animal went on to take (steps_to_goal "future", as the original), to exclude off task
    behaviour.
    Returns df [bins x columns], spike counts under ("spike_count", cluster_unique_ID) and labels under
    (f"{mode}_place", n) and (f"{mode}_lag", n).
    """
    df = session.get_navigation_activity_df(type="spikes", cluster_kwargs={"multi_units": True})
    df = ds.downsample_navigation_activity_df(df, resolution=resolution)
    df[("place_direction", "")] = df.maze_position.simple + "_" + df.cardinal_movement_direction
    # visits: runs of bins in one place during navigation, within segments that end at the goal
    place, trial, time = df.maze_position.simple.values, df.trial.values, df.time.values
    idx = np.flatnonzero((df.trial_phase == "navigation").values & (df.maze_position.simple != df.goal).values)
    new_segment = np.r_[True, (np.diff(idx) > 1) | (trial[idx][1:] != trial[idx][:-1])]
    new_visit = new_segment | np.r_[True, place[idx][1:] != place[idx][:-1]]
    visit = np.full(len(df), -1)
    visit[idx] = np.cumsum(new_visit) - 1
    visits_df = pd.DataFrame(
        {
            "segment": np.cumsum(new_segment)[new_visit],
            "place": place[idx][new_visit],
            "place_direction": pd.Series(df.place_direction.values[idx]).groupby(visit[idx]).last().values,
            "start": pd.Series(time[idx]).groupby(visit[idx]).min().values - resolution / 2,
            "end": pd.Series(time[idx]).groupby(visit[idx]).max().values + resolution / 2,
        }
    )
    df.loc[idx, ("place_direction", "")] = visits_df.place_direction.values[visit[idx]]
    # labels: the visit n ahead or behind in the same segment
    labels = {}
    for mode, sign in [("future", 1), ("past", -1)]:
        for n in range(1, max_offset + 1):
            target = visit + sign * n
            valid = (visit >= 0) & (target >= 0) & (target < len(visits_df))
            valid[valid] = visits_df.segment.values[target[valid]] == visits_df.segment.values[visit[valid]]
            target = np.where(valid, target, 0)
            labels[(f"{mode}_place", n)] = np.where(valid, visits_df.place.values[target], None)
            lag = visits_df.start.values[target] - time if mode == "future" else time - visits_df.end.values[target]
            labels[(f"{mode}_lag", n)] = np.where(valid, lag, np.nan)
    df = pd.concat([df, pd.DataFrame(labels, index=df.index)], axis=1)
    # filter bins and clusters
    keep = df[("past_place", 1)].notna() & df[("future_place", 1)].notna()
    keep &= df[("steps_to_goal", "future")].lt(max_steps_to_goal)
    df = df[keep.values].reset_index(drop=True)
    spikes = df.spike_count
    df = df.drop(columns=spikes.columns[spikes.sum(axis=0) < min_spikes], level=1)
    # is the previous / next visit a junction (>= 3 neighbours)? Defines the decision point test set
    simple_maze = session.simple_maze()
    coord2label = mr.get_maze_coord2label(simple_maze)
    junctions = [coord2label[node] for node in simple_maze.nodes if simple_maze.degree(node) >= 3]
    df[("previous_is_junction", "")] = df[("past_place", 1)].isin(junctions)
    df[("next_is_junction", "")] = df[("future_place", 1)].isin(junctions)
    return df


# %% Decision points


def get_decision_nodes(simple_maze, exclude_dead_end_arms=False):
    """
    Labels of the towers where the animal chooses between routes: towers with >= 3 neighbours or, with
    `exclude_dead_end_arms`, towers with >= 3 arms that do not end in a dead end (following the arm through towers
    with 2 neighbours reaches a tower with 1 neighbour before any other junction). So a 3-way junction with a dead-end
    arm, which is a corridor for the routes through it, is not a decision node.
    Returns list of tower labels.
    """
    coord2label = mr.get_maze_coord2label(simple_maze)
    decision_nodes = []
    for node in simple_maze.nodes:
        arms = list(simple_maze.neighbors(node))
        if exclude_dead_end_arms:
            open_arms = []
            for arm in arms:
                previous, current = node, arm
                while simple_maze.degree(current) == 2:
                    previous, current = current, next(n for n in simple_maze.neighbors(current) if n != previous)
                if simple_maze.degree(current) != 1:
                    open_arms.append(arm)
            arms = open_arms
        if len(arms) >= 3:
            decision_nodes.append(coord2label[node])
    return decision_nodes


def get_decision_place_directions(simple_maze, mode="future", exclude_dead_end_arms=False):
    """
    Place-directions of the decision point test set: bridges heading into a decision node (mode="future") or away from
    one (mode="past"), with decision nodes from get_decision_nodes (as future_decoding.get_decision_points, edges only).
    Returns set of (bridge label, direction) tuples.
    """
    coord2label = mr.get_maze_coord2label(simple_maze)
    decision_nodes = set(get_decision_nodes(simple_maze, exclude_dead_end_arms))
    directions = {(1, 0): "E", (-1, 0): "W", (0, 1): "N", (0, -1): "S"}
    place_directions = set()
    for bridge in simple_maze.edges:
        for start, end in [bridge, bridge[::-1]]:
            if coord2label[end if mode == "future" else start] in decision_nodes:
                place_directions.add((coord2label[bridge], directions[tuple(np.array(end) - np.array(start))]))
    return place_directions


def plot_decision_points(maze_name, mode="future", exclude_dead_end_arms=False, ax=None):
    """
    Decision point place-directions (get_decision_place_directions) in black on the maze, with the decision nodes
    (get_decision_nodes) outlined in orange.
    """
    simple_maze = mr.get_simple_maze(maze_name)
    place_directions = get_decision_place_directions(simple_maze, mode, exclude_dead_end_arms)
    values = pd.Series(1.0, index=pd.MultiIndex.from_tuples(sorted(place_directions)))
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(4, 4))
    decision_nodes = get_decision_nodes(simple_maze, exclude_dead_end_arms)
    mp.plot_directed_heatmap(
        simple_maze, values, ax=ax, colormap="Greys", colorbar=False, highlight_nodes=decision_nodes,
        highlight_color="tab:orange",
    )
    ax.set_title(f"{maze_name}, {mode}{', no dead-end junctions' if exclude_dead_end_arms else ''}", fontsize=8)
    return ax


# %% Session decoding


def get_session_decoding_df(
    session, previous_place=True, sqrt_spikes=True, spike_weight=0.3, max_offset=12, n_folds=10, C=1, seed=0, n_jobs=-1
):
    """
    Past and future decoding for one session. For each offset n (visits) and mode, a logistic regression (class
    balanced, standardised columns) predicts the place n visits away under trial-wise k-fold CV, from the baseline
    alone and with spike counts (square-rooted if `sqrt_spikes`, as the original). Standardised spike columns are
    multiplied by `spike_weight`, so their L2 penalty is 1 / spike_weight ** 2 times the baseline's (0.3: ~11x; the
    original's spikes_reg_weight was applied before standardising, so had no effect). spike_weight, C and n_folds were
    chosen by held-out accuracy on 12 sessions (one per mouse and maze). The baseline is the one-hot current
    place-direction plus the previous place (previous_place=False: current place-direction only, as the original,
    which brings back the past > future asymmetry). Past and future decoders at each offset use the same samples (both
    labels defined) and the same trial folds (drawn once per session, `seed`), so runs with and without the previous
    place pair sample by sample. Offsets run in parallel over `n_jobs`.
    Returns df [test samples x (sample info, mode, offset, label, lag, correct_baseline, correct_spikes, p_true_baseline,
    p_true_spikes)], one row per sample, mode and offset; p_true_* = held-out predicted probability of the true label (0
    if the label is missing from the training folds).
    """
    input_df = get_input_df(session, max_offset=max_offset)
    baseline = [pd.get_dummies(input_df.place_direction).values]
    if previous_place:
        baseline.append(pd.get_dummies(input_df[("past_place", 1)]).values)
    baseline = np.hstack(baseline).astype(float)
    spikes = np.sqrt(input_df.spike_count.values) if sqrt_spikes else input_df.spike_count.values
    X_feature_sets = {"baseline": baseline, "spikes": np.hstack([baseline, spikes])}
    # multiplies standardised columns: 1 for the baseline, spike_weight for spikes
    column_weights = {
        "baseline": np.ones(baseline.shape[1]),
        "spikes": np.r_[np.ones(baseline.shape[1]), np.full(spikes.shape[1], spike_weight)],
    }
    # trial folds, shared by all decoders
    trials = input_df.trial.unique()
    trial2fold = dict(zip(np.random.default_rng(seed).permutation(trials), np.arange(len(trials)) % n_folds))
    info_df = pd.DataFrame(
        {
            "time": input_df.time.values,
            "trial": input_df.trial.values,
            "fold": input_df.trial.map(trial2fold).values,
            "place_direction": input_df.place_direction.values,
            "previous_is_junction": input_df.previous_is_junction.values,
            "next_is_junction": input_df.next_is_junction.values,
            "steps_to_goal": input_df[("steps_to_goal", "future")].values,
        }
    )
    modes = ["future", "past"]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_decode_offset)(
            n,
            {mode: input_df[(f"{mode}_place", n)].values for mode in modes},
            {mode: input_df[(f"{mode}_lag", n)].values for mode in modes},
            X_feature_sets,
            column_weights,
            info_df,
            n_folds,
            C,
        )
        for n in range(1, max_offset + 1)
    )
    return pd.concat(results, ignore_index=True)


def _decode_offset(n, mode2labels, mode2lags, X_feature_sets, column_weights, info_df, n_folds, C):
    """Past and future decoding at offset n on their shared samples (see get_session_decoding_df). Returns df."""
    pool = pd.notna(mode2labels["future"]) & pd.notna(mode2labels["past"])
    fold = info_df.fold.values[pool]
    dfs = []
    # 1 BLAS thread: small fits are much slower multi-threaded (joblib workers already get 1, notebook calls do not)
    with threadpool_limits(limits=1):
        for mode, y in mode2labels.items():
            y = y[pool]
            df = info_df[pool].assign(mode=mode, offset=n, label=y, lag=mode2lags[mode][pool])
            for feature_set, X in X_feature_sets.items():
                X = X[pool]
                correct = np.zeros(len(y), dtype=np.int8)
                p_true = np.zeros(len(y), dtype=np.float32)
                for f in range(n_folds):
                    train, test = fold != f, fold == f
                    if not test.any():  # at long offsets, all of a fold's trials can be too short to have both labels
                        continue
                    scaler = StandardScaler().fit(X[train])
                    weights = column_weights[feature_set]
                    # tol 1e-3 (sklearn default 1e-4): ~3x faster, held-out accuracy within 0.005 in tests
                    model = LogisticRegression(C=C, class_weight="balanced", tol=1e-3, max_iter=10_000)
                    model.fit(scaler.transform(X[train]) * weights, y[train])
                    proba = model.predict_proba(scaler.transform(X[test]) * weights)
                    correct[test] = model.classes_[proba.argmax(axis=1)] == y[test]
                    true_class = pd.Index(model.classes_).get_indexer(y[test])  # -1: label missing from training folds
                    p_true[test] = np.where(true_class >= 0, proba[np.arange(len(y[test])), true_class], 0)
                df[f"correct_{feature_set}"] = correct
                df[f"p_true_{feature_set}"] = p_true
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


# %% Cross-session decoding


def get_decoding_df(sessions=None, save=False, n_jobs=-1, **params):
    """
    get_session_decoding_df across sessions (default: late maze_1 and maze_2 sessions, as the original), loading one
    session at a time; `params` go to get_session_decoding_df (e.g. previous_place=False). Results live in
    RESULTS_DIR, in a file named by the params passed (none: future_decoding2.parquet; previous_place=False:
    future_decoding2_previous_place-False.parquet): loaded if it exists and save=False, else computed (and saved if
    save=True). Sessions that raise an error are printed and skipped. Each bin's previous and next place (its past and
    future labels one visit away) are added as columns, for the decision point test sets.
    Returns df [test samples x columns], as get_session_decoding_df plus subject_ID, maze_name, day_on_maze,
    previous_place and next_place.
    """
    file_name = "future_decoding2" + "".join(f"_{key}-{value}" for key, value in sorted(params.items()))
    save_path = RESULTS_DIR / f"{file_name}.parquet"
    if save_path.exists() and not save:
        return _add_neighbouring_places(pd.read_parquet(save_path))
    if sessions is None:
        sessions = gs.get_maze_sessions(maze_names=["maze_1", "maze_2"], days_on_maze="late", with_data=[])
    dfs = []
    for session in sessions:
        try:
            session = gs.get_maze_sessions(
                subject_IDs=[session.subject_ID],
                maze_names=[session.maze_name],
                days_on_maze=[session.day_on_maze],
                with_data=["navigation_df", "navigation_spike_counts_df", "cluster_metrics"],
            )
            df = get_session_decoding_df(session, n_jobs=n_jobs, **params)
            df["subject_ID"], df["maze_name"] = session.subject_ID, session.maze_name
            df["day_on_maze"] = session.day_on_maze
            dfs.append(df)
            print(f"{session.name}: {len(df):,} rows", flush=True)
        except Exception as e:
            print(f"Error processing {session.name}: {e!r}")
    decoding_df = pd.concat(dfs, ignore_index=True)
    if save:
        decoding_df.to_parquet(save_path)
    return _add_neighbouring_places(decoding_df)


def _add_neighbouring_places(decoding_df):
    """Adds each bin's previous and next place (its past / future label one visit away, defined for every bin)."""
    keys = ["subject_ID", "maze_name", "day_on_maze", "time"]
    for mode, column in [("past", "previous_place"), ("future", "next_place")]:
        places_df = decoding_df.loc[(decoding_df["mode"] == mode) & (decoding_df.offset == 1), keys + ["label"]]
        decoding_df = decoding_df.merge(places_df.rename(columns={"label": column}), on=keys, how="left")
    return decoding_df


# %% Past vs future


def _filter_test_set(df, test_set):
    """Rows in `test_set`: "junction", "junction_no_dead_ends", "both_junctions" or "all" (see get_subject_decoding)."""
    if test_set == "junction":
        return df[np.where(df["mode"] == "future", df.next_is_junction, df.previous_is_junction)]
    if test_set == "junction_no_dead_ends":
        decision_nodes = [
            (maze_name, node)
            for maze_name in df.maze_name.unique()
            for node in get_decision_nodes(mr.get_simple_maze(maze_name), exclude_dead_end_arms=True)
        ]
        next_is_node = pd.MultiIndex.from_arrays([df.maze_name, df.next_place]).isin(decision_nodes)
        previous_is_node = pd.MultiIndex.from_arrays([df.maze_name, df.previous_place]).isin(decision_nodes)
        return df[np.where(df["mode"] == "future", next_is_node, previous_is_node)]
    if test_set == "both_junctions":
        return df[df.next_is_junction & df.previous_is_junction]
    if test_set == "all":
        return df
    raise ValueError(f"Unknown test_set: {test_set}.")


def get_subject_decoding(
    decoding_df, measure="gain", metric="accuracy", test_set="junction", x="offset", min_offset=2
):
    """
    Decoding `measure` per subject, mode and x (offset, or lag rounded to 0.5 s): "gain" (decoding with spikes minus
    without), "spikes" (with spikes) or "baseline" (without), scored by `metric`: "accuracy" (correct_* columns) or
    "probability" (predicted probability of the true place, p_true_* columns). Samples are pooled over sessions, as
    future_decoding.plot_future_decoding_summary. test_set: "junction" (decision points: future, the next visit is a
    junction; past, the previous visit is one), "junction_no_dead_ends" (the same with junctions that have a dead-end
    arm excluded, get_decision_nodes), "both_junctions" (both, so the same samples for past and future) or "all".
    Returns series [(subject_ID, mode, x)].
    """
    df = _filter_test_set(decoding_df[decoding_df.offset >= min_offset], test_set)
    column = {"accuracy": "correct", "probability": "p_true"}[metric]
    if measure == "gain":
        values = df[f"{column}_spikes"].astype(float) - df[f"{column}_baseline"].astype(float)
    else:
        values = df[f"{column}_{measure}"].astype(float)
    x_values = df.offset if x == "offset" else (df.lag * 2).round() / 2
    return values.groupby([df.subject_ID, df["mode"], x_values.rename(x)]).mean()


def _get_subject_values(decoding_df, measure, metric, test_set, x, min_offset, previous_place=True):
    """
    Per subject `measure` and its axis label: decoding measures scored by `metric` (get_subject_decoding) or
    behavioural ones, which ignore `metric` ("entropy": get_label_entropy, "predictability": get_label_predictability,
    with the baseline state including the previous place if `previous_place`, to match the decoding run).
    """
    if measure in ["entropy", "predictability"]:
        if x != "offset":
            raise ValueError("Behavioural measures are only computed against offset.")
        if measure == "entropy":
            entropy = get_label_entropy(decoding_df, test_set, min_offset, previous_place).entropy
            return entropy, "label entropy given\nbaseline state (bits)"
        predictability = get_label_predictability(decoding_df, test_set, min_offset, previous_place)
        return predictability, "behavioural predictability\n(most likely place)"
    metric_label = {"accuracy": "accuracy", "probability": "p(true place)"}[metric]
    y_labels = {
        "gain": f"decoding gain\n({metric_label})",
        "spikes": f"decoding {metric_label}\n(with spikes)",
        "baseline": f"decoding {metric_label}\n(baseline only)",
    }
    values = get_subject_decoding(decoding_df, measure, metric, test_set, x=x, min_offset=min_offset)
    return values, y_labels[measure]


def get_past_vs_future_stats(
    decoding_df, measure="gain", metric="accuracy", test_set="junction", min_offset=2, previous_place=True
):
    """
    Paired t-tests across subjects of past vs future `measure` ("gain", "spikes", "baseline": get_subject_decoding,
    scored by `metric`; "entropy", "predictability": behavioural, see _get_subject_values) at each offset >=
    `min_offset` (BH-FDR corrected across offsets) and of the mean over offsets ("mean" row).
    Returns df [offsets + "mean" x (past, future, difference, n_past_higher, n_subjects, t, p, p_fdr)].
    """
    values = _get_subject_values(decoding_df, measure, metric, test_set, "offset", min_offset, previous_place)[0]
    values = values.unstack("mode")
    groups = [(n, g.droplevel("offset")) for n, g in values.groupby("offset")]
    groups += [("mean", values.groupby("subject_ID").mean())]
    stats = {}
    for key, g in groups:
        t, p = ttest_rel(g.past, g.future)
        stats[key] = {
            "past": g.past.mean(),
            "future": g.future.mean(),
            "difference": (g.past - g.future).mean(),
            "n_past_higher": (g.past > g.future).sum(),
            "n_subjects": len(g),
            "t": t,
            "p": p,
        }
    stats_df = pd.DataFrame(stats).T
    per_offset = stats_df.index != "mean"
    stats_df.loc[per_offset, "p_fdr"] = multipletests(stats_df.p[per_offset].astype(float), method="fdr_bh")[1]
    return stats_df


def get_gain_vs_zero_stats(decoding_df, metric="accuracy", test_set="junction", min_offset=2):
    """
    One-sided one-sample t-tests across subjects of decoding gain (get_subject_decoding, scored by `metric`) > 0 at
    each offset >= `min_offset` (spikes are expected to add information, not remove it), for past and future
    separately (BH-FDR corrected across offsets within each mode).
    Returns df [(mode, offset) x (gain, n_positive, n_subjects, t, p, p_fdr)].
    """
    gain = get_subject_decoding(decoding_df, "gain", metric, test_set, min_offset=min_offset)
    stats = {}
    for (mode, n), g in gain.groupby(["mode", "offset"]):
        t, p = ttest_1samp(g, 0, alternative="greater")
        stats[(mode, n)] = {"gain": g.mean(), "n_positive": (g > 0).sum(), "n_subjects": len(g), "t": t, "p": p}
    stats_df = pd.DataFrame(stats).T.rename_axis(["mode", "offset"])
    p_fdr = stats_df.groupby("mode").p.transform(lambda p: multipletests(p.astype(float), method="fdr_bh")[1])
    return stats_df.assign(p_fdr=p_fdr)


def _star_points(ax, x_values, y_values, p_values, color="k", above=True):
    """Stars (* p < 0.05, ** p < 0.01, *** p < 0.001) just above (or below) each point with a significant p value."""
    for x, y, p in zip(x_values, y_values, p_values):
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        if stars:
            offset, va = ((0, 1), "bottom") if above else ((0, -1), "top")
            ax.annotate(
                stars, (x, y), xytext=offset, textcoords="offset points", ha="center", va=va, fontsize=7, color=color
            )


def plot_past_vs_future(
    decoding_df,
    measure="gain",
    metric="accuracy",
    test_set="junction",
    x="offset",
    min_offset=2,
    max_lag=6,
    colors=("grey", "darkred"),
    ax=None,
):
    """
    Past (negative x) and future `measure` scored by `metric` ("accuracy" or "probability" of the true place; mean +-
    SEM across subjects, _get_subject_values), against offset in towers
    (2 visits = 1 tower, as future_decoding.plot_future_decoding_summary) or lag (s, up to `max_lag`). For gain against
    offset, stars mark gain above 0 (get_gain_vs_zero_stats: one-sided, BH-FDR corrected across offsets within each
    mode).
    """
    values, y_label = _get_subject_values(decoding_df, measure, metric, test_set, x, min_offset)
    if measure == "gain" and x == "offset":
        p_fdr = get_gain_vs_zero_stats(decoding_df, metric, test_set, min_offset).p_fdr.astype(float)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3.5, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color="k", linestyle="--", alpha=0.5)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    for mode, color, sign in [("past", colors[0], -1), ("future", colors[1], 1)]:
        subject_values = values.xs(mode, level="mode").unstack("subject_ID")
        x_values = subject_values.index.values / 2 if x == "offset" else subject_values.index.values
        keep = x_values <= max_lag if x == "lag" else np.ones(len(x_values), dtype=bool)
        mean, sem = subject_values.mean(axis=1).values[keep], subject_values.sem(axis=1).values[keep]
        ax.plot(sign * x_values[keep], mean, color=color, lw=2, label=mode)
        ax.fill_between(sign * x_values[keep], mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0)
        if measure == "gain" and x == "offset":
            mode_p = p_fdr.xs(mode, level="mode").reindex(subject_values.index).values
            _star_points(ax, sign * x_values, mean + sem, mode_p, color=color)
    ax.set_xlabel("towers in past / future" if x == "offset" else "time to past / future visit (s)")
    ax.set_ylabel(y_label)
    return ax


def plot_past_and_future_decoding(
    decoding_df, metric="accuracy", test_set="junction", min_offset=2, colors=("grey", "darkred"), ax=None
):
    """
    Decoding (`metric`: "accuracy" or "probability" of the true place) with spikes (solid) and of the baseline alone
    (dashed) for past (negative x) and future visits against offset in towers (mean +- SEM across subjects), with stars
    above both points at offsets where decoding with spikes differs between past and future (get_past_vs_future_stats,
    paired t-test across subjects, BH-FDR corrected across offsets).
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3.5, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color="k", linestyle="--", alpha=0.5)
    top = {}  # highest mean + SEM of the spikes model at each offset, for the stars
    for measure, line_style, suffix in [("spikes", "-", ""), ("baseline", "--", " (baseline)")]:
        values = get_subject_decoding(decoding_df, measure, metric, test_set, min_offset=min_offset)
        for mode, color, sign in [("past", colors[0], -1), ("future", colors[1], 1)]:
            subject_values = values.xs(mode, level="mode").unstack("subject_ID")
            towers = subject_values.index.values / 2
            mean, sem = subject_values.mean(axis=1).values, subject_values.sem(axis=1).values
            ax.plot(sign * towers, mean, color=color, ls=line_style, lw=1.5, label=mode + suffix)
            ax.fill_between(sign * towers, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0)
            if measure == "spikes":
                top[mode] = pd.Series(mean + sem, index=subject_values.index)
    p_fdr = get_past_vs_future_stats(decoding_df, "spikes", metric, test_set, min_offset).p_fdr.drop("mean")
    p_fdr = p_fdr.astype(float)
    y_top = np.maximum(top["past"], top["future"]).reindex(p_fdr.index).values
    towers = p_fdr.index.values.astype(float) / 2
    for sign in [-1, 1]:
        _star_points(ax, sign * towers, y_top, p_fdr.values)
    ax.set_xlabel("towers in past / future")
    ax.set_ylabel({"accuracy": "decoding accuracy", "probability": "decoding p(true place)"}[metric])
    ax.legend(fontsize=7, frameon=False, loc="lower center")
    return ax


def plot_past_minus_future(
    decoding_df,
    measure="gain",
    metric="accuracy",
    test_set="junction",
    min_offset=2,
    previous_place=True,
    color="k",
    ax=None,
):
    """
    Past minus future `measure` (decoding measures scored by `metric`, see _get_subject_values; mean +- SEM across
    subjects of the per subject difference) against distance in towers,
    with stars where get_past_vs_future_stats finds a difference (paired t-test, BH-FDR corrected across offsets).
    `previous_place` sets the baseline state of the behavioural measures (match the decoding run).
    """
    values = _get_subject_values(decoding_df, measure, metric, test_set, "offset", min_offset, previous_place)[0]
    difference = (values.xs("past", level="mode") - values.xs("future", level="mode")).unstack("subject_ID")
    p_fdr = get_past_vs_future_stats(decoding_df, measure, metric, test_set, min_offset, previous_place).p_fdr
    p_fdr = p_fdr.drop("mean")
    towers = difference.index.values / 2
    mean, sem = difference.mean(axis=1).values, difference.sem(axis=1).values
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    ax.plot(towers, mean, color=color, lw=1.5)
    ax.fill_between(towers, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0)
    p_values = p_fdr.reindex(difference.index).values.astype(float)
    _star_points(ax, towers, mean + sem, np.where(mean >= 0, p_values, 1), color=color)
    _star_points(ax, towers, mean - sem, np.where(mean < 0, p_values, 1), color=color, above=False)
    ax.set_xlabel("towers from current place")
    metric_label = {"accuracy": "accuracy", "probability": "p(true place)"}[metric]
    y_labels = {
        "gain": f"past - future gain\n({metric_label})",
        "spikes": f"past - future, with spikes\n({metric_label})",
        "baseline": f"past - future, baseline\n({metric_label})",
        "entropy": "past - future\nlabel entropy (bits)",
        "predictability": "past - future\nbehavioural predictability",
    }
    ax.set_ylabel(y_labels[measure])
    return ax



# %% Behavioural predictability


def _get_label_state_df(decoding_df, min_offset, previous_place):
    """Rows at offsets >= `min_offset` with each bin's baseline state: its place-direction, plus its previous place
    (get_decoding_df) if `previous_place`."""
    df = decoding_df[decoding_df.offset >= min_offset]
    if not previous_place:
        return df.assign(state=df.place_direction.astype(str).values)
    return df.assign(state=(df.place_direction.astype(str) + "|" + df.previous_place.astype(str)).values)


def get_label_entropy(decoding_df, test_set="junction", min_offset=2, previous_place=True):
    """
    How uncertain the decoded labels are given behaviour alone: entropy (bits) of the place n visits ahead or behind
    given the baseline state (current place-direction, and previous place if `previous_place`, to match the decoding
    run), on the same test samples as get_subject_decoding. Computed per session, as the decoders are fit within
    sessions, with the Miller-Madow bias correction ((number of labels seen in a state - 1) / (2 * samples * ln 2),
    summed over states), then averaged per subject. Perplexity (2 ** entropy) is the effective number of equally likely
    places.
    Returns df [(subject_ID, mode, offset) x (entropy, perplexity)].
    """
    df = _filter_test_set(_get_label_state_df(decoding_df, min_offset, previous_place), test_set)
    # conditional entropy H(label | state) per session, mode and offset: sum of -p(state, label) log2 p(label | state)
    keys = ["subject_ID", "maze_name", "day_on_maze", "mode", "offset"]
    counts_df = df.groupby(keys + ["state", "label"]).size().rename("n").reset_index()
    n_state = counts_df.groupby(keys + ["state"]).n.transform("sum")
    n_total = counts_df.groupby(keys).n.transform("sum")
    counts_df["plug_in"] = -(counts_df.n / n_total) * np.log2(counts_df.n / n_state)
    labels_per_state = counts_df.groupby(keys + ["state"]).size()
    bias = (labels_per_state - 1).groupby(keys).sum() / (2 * counts_df.groupby(keys).n.sum() * np.log(2))
    entropy = (counts_df.groupby(keys).plug_in.sum() + bias).groupby(["subject_ID", "mode", "offset"]).mean()
    return pd.DataFrame({"entropy": entropy, "perplexity": 2**entropy})


def get_label_predictability(decoding_df, test_set="junction", min_offset=2, previous_place=True):
    """
    How predictable the decoded labels are from behaviour alone, scored like the decoders: held-out accuracy of
    predicting each sample's label as the most common label for its baseline state (current place-direction, and
    previous place if `previous_place`) among the session's samples in the other trial folds (the decoders' folds).
    Scored on the same test samples as get_subject_decoding (samples whose state never occurs in the other folds are
    skipped) and pooled per subject.
    Returns series [(subject_ID, mode, offset)].
    """
    df = _get_label_state_df(decoding_df, min_offset, previous_place)
    keys = ["subject_ID", "maze_name", "day_on_maze", "mode", "offset", "state"]
    # label counts per state over the session and in each fold: training counts = session minus fold
    total_df = df.groupby(keys + ["label"]).size().rename("n_total").reset_index()
    fold_df = df.groupby(keys + ["fold", "label"]).size().rename("n_fold").reset_index()
    counts_df = df[keys + ["fold"]].drop_duplicates().merge(total_df, on=keys)
    counts_df = counts_df.merge(fold_df, on=keys + ["fold", "label"], how="left").fillna({"n_fold": 0})
    counts_df["n_train"] = counts_df.n_total - counts_df.n_fold
    counts_df = counts_df[counts_df.n_train > 0]
    predicted_df = counts_df.loc[counts_df.groupby(keys + ["fold"]).n_train.idxmax(), keys + ["fold", "label"]]
    df = _filter_test_set(df, test_set).merge(predicted_df.rename(columns={"label": "predicted"}), on=keys + ["fold"])
    correct = (df.label == df.predicted).astype(float)
    return correct.groupby([df.subject_ID, df["mode"], df.offset]).mean()

# %%
