"""
Library for distance-to-goal representation, theta-mod *posterior-aligned* decoding.

Posterior-aligned variant of `distance_to_goal_decoder.py`. Same phase-agnostic decoder,
training and CV; the output representation changes. Instead of collapsing each per-sample,
per-theta-phase posterior to a scalar predicted distance (and a signed error), we keep the
posterior and re-centre it on the sample's true distance bin, storing a +/- k-bin window
(default k=3 -> 7 offsets, -12..+12 cm), with NaN where the window runs past the [0, 0.8] m
decode range. Averaging these aligned posteriors across many samples gives a high-SNR
(theta-phase x offset) probability surface; the theta bias curve is the center-of-mass (COM)
of the per-(subject, phase) averaged aligned distribution.

Why this can beat the scalar-error version: COM of the averaged windowed distribution is the
same estimand as the old weighted error in the full-window limit. The gain comes from
(a) windowing to +/- k bins (discarding far-field decoder-confusion mass that inflates the old
full-range error), and (b) phase-matched NaN edge handling -- the NaN support mask depends only
on the true bin, so it is identical across phases and cancels under across-phase mean-subtraction.

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.theta_mod import theta_utils as tmu
from GridMaze.analysis.theta_mod import distance_to_goal_decoder as dgd

# %% Global Variables
from GridMaze.paths import EXPERIMENT_INFO_PATH, RESULTS_PATH

RESULTS_DIR = RESULTS_PATH / "theta_mod"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

MAZE_NAMES = ["maze_1", "maze_2", "rooms_maze"]
FRAME_RATE = 60


# %% Session-level decoder


def get_session_theta_mod_distance_prob(
    session,
    C=1,
    sqrt_spikes=True,
    normalise_X=True,
    include_multi_units=True,
    max_steps_to_goal=30,
    resolution=0.1,
    sum_spike_window=0.4,
    max_distance=0.8,
    bin_spacing=0.04,
    verbose=False,
):
    """Leave-one-trial-out CV: for each held-out trial, train a phase-agnostic distance decoder on
    all other trials' mean spike counts, then test on the held-out trial's spikes at each theta
    phase. For each (test sample, theta phase) store the FULL posterior re-centred on the sample's
    true distance bin (aligned_p_* columns in cm), NaN beyond the [0, max_distance] decode range.
    Windowing to +/- k bins is deferred to readout (see _compute_com_bias / plot_* k_bins arg).

    Returns a long df (one row per sample x theta_phase) with MultiIndex columns: behavioural
    metadata as (name, "") and the 2*n_global_bins-1 aligned-probability columns under top-level
    "aligned_p" with the cm offset as the sub-level, so `df.aligned_p` selects the whole window.
    """
    # 1. load + bin (identical to the scalar-error version)
    input_df = dgd.get_input_data(
        session,
        include_multi_units=include_multi_units,
        max_steps_to_goal=max_steps_to_goal,
        resolution=resolution,
        sum_spike_window=sum_spike_window,
        max_distance=max_distance,
        bin_spacing=bin_spacing,
    )
    theta_phases = input_df.spike_count.columns.get_level_values(1).unique().astype(float)

    # fixed global distance grid + full re-centred offset axis (derived from the binning params)
    n_global_bins = int(max_distance / bin_spacing)
    global_mids = (np.arange(n_global_bins) + 0.5) * bin_spacing
    k_full = n_global_bins - 1  # widest offset any sample can take when re-centred on its true bin
    offset_cm = (np.arange(-k_full, k_full + 1) * bin_spacing * 100).astype(int)
    # cm sub-level labels for the ("aligned_p", <cm>) columns; kept as str so the MultiIndex
    # round-trips cleanly through parquet (integer sub-levels get coerced to str and don't match).
    offset_labels = [f"{o:+d}" for o in offset_cm]

    # 2. leave-one-trial-out CV: train on phase-avg (global-bin targets), test per phase
    trial_col = input_df[("trial", "", "")]
    results = []
    for test_trial in trial_col.dropna().unique():
        if verbose:
            print(f"held-out trial {test_trial}")
        train_df = input_df[trial_col != test_trial]
        test_df = input_df[trial_col == test_trial]

        # fit phase-agnostic decoder on GLOBAL bin ids
        X_train = dgd._prepare_X(train_df, phase=None, sqrt=sqrt_spikes)
        scaler = StandardScaler().fit(X_train) if normalise_X else None
        if scaler is not None:
            X_train = scaler.transform(X_train)
        y_train = get_global_bin_id(train_df[("distance_bin_mid", "", "")].to_numpy(), bin_spacing)
        decoder = LogisticRegression(C=C, random_state=0, max_iter=10_000, class_weight="balanced").fit(
            X_train, y_train
        )

        # phase-agnostic baseline MAE on held-out samples (for the max_baseline_mae filter)
        X_test_mean = dgd._prepare_X(test_df, phase=None, sqrt=sqrt_spikes)
        if scaler is not None:
            X_test_mean = scaler.transform(X_test_mean)
        y_test_global = get_global_bin_id(test_df[("distance_bin_mid", "", "")].to_numpy(), bin_spacing)
        true_dist = global_mids[y_test_global]
        full_mean = _scatter_to_global(decoder.predict_proba(X_test_mean), decoder.classes_, n_global_bins)
        baseline_pred_dist = full_mean.dot(global_mids)  # weighted (expected) distance
        fold_baseline_mae = float(np.mean(np.abs(baseline_pred_dist - true_dist)))

        # per-test-sample behavioural metadata (MultiIndex columns: (name, "")); mirrors scalar version
        res_base = pd.DataFrame(
            {
                ("time", ""): test_df[("time", "", "")].to_numpy(),
                ("trial", ""): test_df[("trial", "", "")].to_numpy(),
                ("trial_unique_ID", ""): test_df[("trial_unique_ID", "", "")].to_numpy(),
                ("distance_to_goal", ""): test_df[("distance_to_goal", "geodesic", "")].to_numpy(),
                ("distance_bin_mid", ""): test_df[("distance_bin_mid", "", "")].to_numpy().astype(float),
                ("speed", ""): test_df[("speed", "", "")].to_numpy(),
            },
            index=test_df.index,
        )
        res_base[("fold_baseline_mae", "")] = fold_baseline_mae

        # test at each theta phase: aligned posterior window
        for phase in theta_phases:
            X_phase = dgd._prepare_X(test_df, phase=phase, sqrt=sqrt_spikes)
            if scaler is not None:
                X_phase = scaler.transform(X_phase)
            full = _scatter_to_global(decoder.predict_proba(X_phase), decoder.classes_, n_global_bins)
            window = _align_posterior(full, y_test_global, k_full, n_global_bins)  # (n, 2*k_full+1)
            res = res_base.copy()
            res[("theta_phase", "")] = float(phase)
            for j, lbl in enumerate(offset_labels):
                res[("aligned_p", lbl)] = window[:, j]
            results.append(res)

    return pd.concat(results).reset_index(drop=True)


# %% Grid / alignment helpers


def get_global_bin_id(distance_bin_mid, bin_spacing):
    """Integer index (0..n_bins-1) of each distance on the fixed `bin_spacing` grid.

    Bin mids are exact (i+0.5)*bin_spacing values, so floor(mid / bin_spacing) is FP-safe and
    recovers the 0-indexed bin. This replaces the original's compact `distance_bin_id` (a position
    in *observed* mids), which would distort integer-offset alignment when a session skips interior
    distance bins.
    """
    return np.floor(np.asarray(distance_bin_mid, dtype=float) / bin_spacing).astype(int)


def _scatter_to_global(proba, classes, n_bins):
    """Scatter a (n_samples, n_classes) posterior into a full (n_samples, n_bins) global grid.

    `classes` = `decoder.classes_` (ascending global ids in [0, n_bins)). Absent classes -> 0.
    Needed because a fold's training data may lack some global bins, so `predict_proba` returns
    fewer than n_bins columns.
    """
    full = np.zeros((proba.shape[0], n_bins), dtype=float)
    full[:, classes] = proba
    return full


def _align_posterior(proba_full, true_global_bin, k, n_bins):
    """Re-centre each full global posterior on its true bin -> (n_samples, 2k+1) window.

    Q[i, o] = proba_full[i, true_global_bin[i] + offset] for offset in [-k..+k], NaN where the
    source bin falls outside [0, n_bins). The `in_range` mask is a pure function of
    `true_global_bin` (never of the probabilities), so the NaN support is identical across theta
    phases -- the invariant that lets cross-phase averaging use a matched support set.
    """
    offsets = np.arange(-k, k + 1)
    src = true_global_bin[:, None] + offsets[None, :]  # (n, 2k+1)
    in_range = (src >= 0) & (src < n_bins)
    rows = np.arange(proba_full.shape[0])[:, None]
    Q = proba_full[rows, np.clip(src, 0, n_bins - 1)]
    return np.where(in_range, Q, np.nan)


# %% Cross-session runner


def get_theta_mod_distance_prob_df(verbose=True, C=1, n_jobs=-1, save=False):
    """Run the session-level aligned-posterior decoder across all subjects x mazes and concat.

    Sessions are loaded and processed per (subject, maze) so memory stays bounded. `n_jobs=False`
    runs them one at a time; otherwise sessions within each (subject, maze) run on `n_jobs` parallel
    workers. Cached to parquet. Pass `save=True` to force rerun and overwrite the cache.
    """
    save_path = RESULTS_DIR / "theta_mod_distance_prob_df.parquet"
    if save_path.exists() and not save:
        return pd.read_parquet(save_path)

    def _process_session(session):
        if verbose:
            print(session.name)
        try:
            res = get_session_theta_mod_distance_prob(session, verbose=False, C=C)
            res[("subject_ID", "")] = session.subject_ID
            res[("maze_name", "")] = session.maze_name
            res[("day_on_maze", "")] = session.day_on_maze
            res[("late_session", "")] = session.late_session
            return res
        except Exception as e:
            if verbose:
                print(f"Error processing {session.name}: {e}")
            return None

    dfs = []
    for subject in SUBJECT_IDS:
        for maze_name in MAZE_NAMES:
            sessions = gs.get_maze_sessions(
                subject_IDs=[subject],
                maze_names=[maze_name],
                days_on_maze="all",
                with_data=["navigation_df", "navigation_theta_spike_counts_df", "cluster_metrics", "trials_df"],
                must_have_data=True,
            )
            if not sessions:
                continue
            if n_jobs is False:
                session_dfs = [_process_session(s) for s in sessions]
            else:
                session_dfs = Parallel(n_jobs=n_jobs)(delayed(_process_session)(s) for s in sessions)
            dfs.extend([d for d in session_dfs if d is not None])

    summary_df = pd.concat(dfs).reset_index(drop=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_parquet(save_path)
    return summary_df


# %% Readout + plotting


SESSION_KEYS = [("subject_ID", ""), ("maze_name", ""), ("day_on_maze", "")]


def _filter_summary_df(
    summary_df,
    distance_to_goal=None,
    speed_range=None,
    maze_names=None,
    max_baseline_mae=None,
    late_sessions=False,
):
    """Plot-time filters on the MultiIndex summary df (behavioural metadata lives under (name, "")).

    - distance_to_goal / speed_range: (lo, hi) ranges (inclusive `.between`).
    - maze_names: iterable of maze names to keep.
    - max_baseline_mae: drop sessions whose mean per-fold phase-agnostic MAE exceeds this threshold.
    """
    df = summary_df
    if maze_names is not None:
        df = df[df[("maze_name", "")].isin(maze_names)]
    if late_sessions:
        df = df[df[("late_session", "")]]
    if distance_to_goal is not None:
        lo, hi = distance_to_goal
        df = df[df[("distance_to_goal", "")].between(lo, hi)]
    if speed_range is not None:
        df = df[df[("speed", "")].between(*speed_range)]
    if max_baseline_mae is not None:
        keep = _sessions_below_baseline_mae(df, max_baseline_mae=max_baseline_mae)
        row_keys = zip(*(df[k] for k in SESSION_KEYS))
        df = df[[k in keep for k in row_keys]]
    return df.reset_index(drop=True)


def _sessions_below_baseline_mae(df, max_baseline_mae):
    """Set of (subject, maze, day) keys whose mean per-trial baseline MAE is at or below the threshold."""
    group_cols = [df[k] for k in SESSION_KEYS]
    per_trial = df[("fold_baseline_mae", "")].groupby(group_cols + [df[("trial", "")]]).first()
    session_mae = per_trial.groupby(level=[0, 1, 2]).mean()
    return set(session_mae[session_mae <= max_baseline_mae].index)


def _aligned_window(df, k_bins):
    """Aligned-posterior sub-frame restricted to +/- k_bins around the true bin (None -> full).

    Far-field mass has a long lever arm in the COM, so windowing localises the estimate to the
    theta-sweep scale; k_bins=None recovers the full distribution (COM == old weighted error).
    """
    aligned = df["aligned_p"]  # columns = cm offset labels
    if k_bins is None:
        return aligned
    offset_cm = aligned.columns.to_numpy().astype(int)
    step = np.abs(offset_cm[offset_cm != 0]).min()  # cm per bin
    return aligned.iloc[:, np.abs(offset_cm) <= k_bins * step]


def _compute_com_bias(filtered_df, k_bins=3):
    """Center-of-mass bias curve from the averaged aligned distribution.

    Averages raw aligned probs per (subject, theta_phase) (nanmean over samples, no per-sample
    renormalisation) within +/- k_bins, takes the COM in cm, and mean-subtracts across phases per
    subject. Returns a df rows=subjects, cols=theta_phase (cm), ready for tmu.plot_decoding_bias.
    """
    aligned = _aligned_window(filtered_df, k_bins)
    grp = aligned.groupby([filtered_df[("subject_ID", "")], filtered_df[("theta_phase", "")]]).mean()
    offset_cm = grp.columns.to_numpy().astype(int)
    Q = grp.to_numpy()
    com_cm = np.nansum(Q * offset_cm, axis=1) / np.nansum(Q, axis=1)
    com = pd.Series(com_cm, index=grp.index).unstack(0).T  # rows=subject, cols=theta_phase
    return com.sub(com.mean(axis=1), axis=0)  # mean-subtract per subject across phases


def plot_theta_mod_distance_prob(
    summary_df,
    k_bins=None,
    late_sessions=False,
    distance_to_goal=None,
    speed_range=None,
    maze_names=None,
    max_baseline_mae=0.25,
    color="darkblue",
    label=None,
    print_stats=True,
    ax=None,
):
    """Per-subject COM-of-aligned-posterior bias along theta phase, in cm (COM over +/- k_bins).

    Sign convention: +ve bias = decoder mass shifted further from the goal (past).
    """
    df = _filter_summary_df(
        summary_df,
        distance_to_goal=distance_to_goal,
        speed_range=speed_range,
        maze_names=maze_names,
        max_baseline_mae=max_baseline_mae,
        late_sessions=late_sessions,
    )
    bias = _compute_com_bias(df, k_bins=k_bins)
    tmu.plot_decoding_bias(
        bias,
        color=color,
        label=label,
        ylabel="distance-to-goal\n decoding bias (cm)",
        print_stats=print_stats,
        ax=ax,
    )


def plot_session_bias(session_df, k_bins=3, color="darkblue", ax=None):
    """Quick COM theta-bias curve for one session (output of get_session_theta_mod_distance_prob)."""
    aligned = _aligned_window(session_df, k_bins)
    grp = aligned.groupby(session_df[("theta_phase", "")]).mean()  # phase x cm (nanmean)
    offset_cm = grp.columns.to_numpy().astype(int)
    Q = grp.to_numpy()
    com = np.nansum(Q * offset_cm, axis=1) / np.nansum(Q, axis=1)
    com = com - com.mean()  # mean-subtract across phases
    phases = grp.index.to_numpy().astype(float)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2, 2))
    ax.axhline(0, color="k", ls="--", alpha=0.5)
    ax.plot(phases, com, color=color)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(np.arange(-np.pi, np.pi + 0.1, np.pi / 2))
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.set_xlabel("theta phase")
    ax.set_ylabel("decoding bias (cm)")
    return ax


# %%
