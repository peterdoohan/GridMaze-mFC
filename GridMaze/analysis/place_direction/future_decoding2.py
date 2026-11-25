"""
How far into the future and past can we decode the animal's place from mFC activity, beyond what it is doing now,
and is the past decoded better than the future? A rebuild of future_decoding.py that treats past and future decoders
identically. In the original, past looked better decoded than future because of asymmetries in the analysis:
    1. A place-direction is a place plus the direction of the move made when leaving it. So the current
       place-direction gives away the next place but not the previous one, and a future place-direction label reaches
       one place further ahead than a past one reaches back. Here the labels are the places n visits ahead or behind,
       and the baseline is the current place-direction plus the previous place, so past and future are mirror images.
       The same decoders are also fit without the previous place, which brings back a past > future asymmetry
       (previous_place=False in the stats and plots).
    2. Steps are counted when the place changes. Tracking jitter across a place boundary that is too brief to show up
       in the 0.2 s bins can flip the direction mid-visit, and the original counted each flip as a step.
    3. Past and future decoders at each offset are trained and tested on the same samples (both labels defined) with
       the same trial folds, so their predictions pair sample by sample. The original trained each decoder on the
       samples where its own label existed, with new unseeded folds.
    4. Bins are kept within 30 shortest path (geodesic) steps of the goal. The original used the steps the animal went
       on to take, a selection on the future.
Decoding gain = held-out accuracy with spikes minus without, at decision points (as the original: future decoding
where the next visit is a junction, past decoding where the previous visit is one).
In this file: input data (visits and labels), session decoding, the cross-session driver, and past vs future stats and
plots.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import downsample as ds
from GridMaze.maze import representations as mr
from GridMaze.paths import RESULTS_PATH

# %% Global Variables

RESULTS_DIR = RESULTS_PATH / "place_direction"  # results saved as future_decoding2(_raw_spikes).parquet

# %% Input data


def get_input_df(session, max_offset=12, max_steps_to_goal=30, resolution=0.2, min_spikes=300):
    """
    Navigation bins (`resolution` s) with spike counts (single and multi units with >= `min_spikes` spikes in the kept
    bins), labelled with the place of the visit n visits ahead ("future") or behind ("past") for n <= `max_offset`, and
    the time to it (lag, s: until it starts for future, since it ended for past). A visit is a run of bins in one place;
    time at the goal or outside navigation ends the sequence, as in future_decoding.get_past_and_future_states. A
    visit's place-direction (also given to all its bins) takes the direction of its last bin, i.e. the move to the
    next visit. Bins are kept if the previous and next visits exist and they are within `max_steps_to_goal` geodesic
    steps of the goal.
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
    keep &= df[("steps_to_goal", "geodesic")].lt(max_steps_to_goal)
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


# %% Session decoding


def get_session_decoding_df(session, sqrt_spikes=True, max_offset=12, n_folds=5, C=1, seed=0, n_jobs=-1):
    """
    Past and future decoding for one session. For each offset n (visits) and mode, a logistic regression (class
    balanced, standardised columns) predicts the place n visits away under trial-wise k-fold CV, from the baseline
    (one-hot current place-direction and previous place) alone and with spike counts (square-rooted if `sqrt_spikes`,
    as the original). Each is also fit without the previous place (current place-direction only, as the original
    baseline), the control that brings back the past > future asymmetry. Past and future decoders at each offset use
    the same samples (both labels defined) and the same trial folds (drawn once per session, `seed`). Offsets run in
    parallel over `n_jobs`.
    Returns df [test samples x (sample info, mode, offset, label, lag, correct_baseline, correct_spikes,
    correct_baseline_no_previous_place, correct_spikes_no_previous_place)], one row per sample, mode and offset.
    """
    input_df = get_input_df(session, max_offset=max_offset)
    current = pd.get_dummies(input_df.place_direction).values.astype(float)
    previous = pd.get_dummies(input_df[("past_place", 1)]).values.astype(float)
    spikes = np.sqrt(input_df.spike_count.values) if sqrt_spikes else input_df.spike_count.values
    X_feature_sets = {
        "baseline": np.hstack([current, previous]),
        "spikes": np.hstack([current, previous, spikes]),
        "baseline_no_previous_place": current,
        "spikes_no_previous_place": np.hstack([current, spikes]),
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
            "steps_to_goal": input_df[("steps_to_goal", "geodesic")].values,
        }
    )
    modes = ["future", "past"]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_decode_offset)(
            n,
            {mode: input_df[(f"{mode}_place", n)].values for mode in modes},
            {mode: input_df[(f"{mode}_lag", n)].values for mode in modes},
            X_feature_sets,
            info_df,
            n_folds,
            C,
        )
        for n in range(1, max_offset + 1)
    )
    return pd.concat(results, ignore_index=True)


def _decode_offset(n, mode2labels, mode2lags, X_feature_sets, info_df, n_folds, C):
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
                for f in range(n_folds):
                    train, test = fold != f, fold == f
                    scaler = StandardScaler().fit(X[train])
                    # tol 1e-3 (sklearn default 1e-4): ~3x faster, held-out accuracy within 0.005 in tests
                    model = LogisticRegression(C=C, class_weight="balanced", tol=1e-3, max_iter=10_000)
                    model.fit(scaler.transform(X[train]), y[train])
                    correct[test] = model.predict(scaler.transform(X[test])) == y[test]
                df[f"correct_{feature_set}"] = correct
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


# %% Cross-session decoding


def get_decoding_df(sessions=None, sqrt_spikes=True, save=False, n_jobs=-1):
    """
    get_session_decoding_df across sessions (default: late maze_1 and maze_2 sessions, as the original), loading one
    session at a time. Results live in RESULTS_DIR / "future_decoding2.parquet" ("future_decoding2_raw_spikes.parquet"
    if not `sqrt_spikes`): loaded if it exists and save=False, else computed (and saved if save=True). Sessions that
    raise an error are printed and skipped.
    Returns df [test samples x columns], as get_session_decoding_df plus subject_ID, maze_name and day_on_maze.
    """
    save_path = RESULTS_DIR / ("future_decoding2.parquet" if sqrt_spikes else "future_decoding2_raw_spikes.parquet")
    if save_path.exists() and not save:
        return pd.read_parquet(save_path)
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
            df = get_session_decoding_df(session, sqrt_spikes=sqrt_spikes, n_jobs=n_jobs)
            df["subject_ID"], df["maze_name"] = session.subject_ID, session.maze_name
            df["day_on_maze"] = session.day_on_maze
            dfs.append(df)
        except Exception as e:
            print(f"Error processing {session.name}: {e!r}")
    decoding_df = pd.concat(dfs, ignore_index=True)
    if save:
        decoding_df.to_parquet(save_path)
    return decoding_df


# %% Past vs future


def get_subject_gain(decoding_df, previous_place=True, test_set="junction", x="offset", min_offset=2):
    """
    Decoding gain (accuracy with spikes minus without) per subject, mode and x: offset, or lag rounded to 0.5 s, with
    the baseline including the previous place (previous_place=True) or not (the original baseline). Samples are pooled
    over sessions, as future_decoding.plot_future_decoding_summary. test_set: "junction" (decision points: future, the
    next visit is a junction; past, the previous visit is one), "both_junctions" (both, so the same samples for past
    and future) or "all".
    Returns series [(subject_ID, mode, x)].
    """
    df = decoding_df[decoding_df.offset >= min_offset]
    if test_set == "junction":
        df = df[np.where(df["mode"] == "future", df.next_is_junction, df.previous_is_junction)]
    elif test_set == "both_junctions":
        df = df[df.next_is_junction & df.previous_is_junction]
    elif test_set != "all":
        raise ValueError(f"Unknown test_set: {test_set}. Must be 'junction', 'both_junctions' or 'all'.")
    suffix = "" if previous_place else "_no_previous_place"
    gain = df[f"correct_spikes{suffix}"] - df[f"correct_baseline{suffix}"]
    x_values = df.offset if x == "offset" else (df.lag * 2).round() / 2
    return gain.groupby([df.subject_ID, df["mode"], x_values.rename(x)]).mean()


def get_past_vs_future_stats(decoding_df, previous_place=True, test_set="junction", min_offset=2):
    """
    Paired t-tests across subjects of past vs future decoding gain (get_subject_gain) at each offset >= `min_offset`
    (BH-FDR corrected across offsets) and of the mean over offsets ("mean" row).
    Returns df [offsets + "mean" x (past, future, difference, n_past_higher, n_subjects, t, p, p_fdr)].
    """
    gain = get_subject_gain(decoding_df, previous_place, test_set, x="offset", min_offset=min_offset).unstack("mode")
    groups = [(n, g.droplevel("offset")) for n, g in gain.groupby("offset")]
    groups += [("mean", gain.groupby("subject_ID").mean())]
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


def plot_past_vs_future(
    decoding_df,
    previous_place=True,
    test_set="junction",
    x="offset",
    min_offset=2,
    max_lag=6,
    colors=("grey", "darkred"),
    ax=None,
):
    """
    Decoding gain (mean +- SEM across subjects, get_subject_gain) for past (negative x) and future visits, against
    offset in towers (2 visits = 1 tower, as future_decoding.plot_future_decoding_summary) or lag (s, up to `max_lag`).
    """
    gain = get_subject_gain(decoding_df, previous_place, test_set, x=x, min_offset=min_offset)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3.5, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color="k", linestyle="--", alpha=0.5)
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    for mode, color, sign in [("past", colors[0], -1), ("future", colors[1], 1)]:
        subject_gain = gain.xs(mode, level="mode").unstack("subject_ID")
        x_values = subject_gain.index.values / 2 if x == "offset" else subject_gain.index.values
        keep = x_values <= max_lag if x == "lag" else np.ones(len(x_values), dtype=bool)
        mean, sem = subject_gain.mean(axis=1).values[keep], subject_gain.sem(axis=1).values[keep]
        ax.plot(sign * x_values[keep], mean, color=color, lw=2, label=mode)
        ax.fill_between(sign * x_values[keep], mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0)
    ax.set_xlabel("towers in past / future" if x == "offset" else "time to past / future visit (s)")
    ax.set_ylabel("decoding gain\n(accuracy)")
    return ax


# %%
