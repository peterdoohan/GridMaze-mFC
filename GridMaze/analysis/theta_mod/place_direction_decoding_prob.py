"""
Library for place representation, theta-mod *posterior-aligned* decoding (trajectory-linearised).

Aligned-posterior variant of `place_direction_decoding.py`. Same phase-agnostic place decoder, but
instead of collapsing each per-(sample, theta-phase) posterior to a scalar trajectory error, we keep
the posterior sampled along the animal's past/future trajectory envelope (+/- envelope state-transition
steps; step coords [+k..0..-k], past = +ve, ~STEP_DISTANCE m/step) and store the RAW per-step
probabilities. NaN marks off-trajectory steps (near trial start/end); 0.0 marks on-trajectory steps
whose place label was absent from the fold's training classes. Windowing + per-sample renormalisation
and the center-of-mass (COM) bias readout are deferred to plot time.

Unlike the distance decoder, the posterior is over the whole 2-D maze and the envelope linearises only
the on-trajectory slice -> there is no "full distribution that sums to 1", so the envelope IS the window
and we renormalise within the window at readout.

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
from GridMaze.analysis.place_direction import future_decoding as fd
from GridMaze.analysis.theta_mod import place_direction_decoding as pdd  # get_input_data, _prepare_X, STEP_DISTANCE
from GridMaze.analysis.theta_mod import distance_to_goal_decoding_prob as dpp  # distance reference overlay
from GridMaze.analysis.theta_mod import theta_utils as tmu
from GridMaze.maze import representations as mr

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "theta_mod"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

MAZE_NAMES = ["maze_1", "maze_2", "rooms_maze"]
FRAME_RATE = 60
STEP_DISTANCE = pdd.STEP_DISTANCE  # m per trajectory (state-transition) step

SESSION_KEYS = [("subject_ID", ""), ("maze_name", ""), ("day_on_maze", "")]


# %% Session-level decoder


def get_session_theta_mod_place_prob(
    session,
    C=1,
    sqrt_spikes=True,
    normalise_X=True,
    include_multi_units=True,
    max_steps_to_goal=30,
    sum_spike_window=0.4,
    resolution=0.1,
    envelope=4,
    verbose=False,
):
    """Leave-one-trial-out CV: for each held-out trial, train a phase-agnostic PLACE decoder
    (maze_position.simple) on all other trials' mean spike counts, then test on the held-out trial's
    spikes at each theta phase. For each (test sample, theta phase) store the decoder posterior sampled
    along the animal's trajectory envelope (aligned_p_* columns in cm; past = +ve), NaN for off-trajectory
    steps and 0.0 for on-trajectory steps absent from training. Renorm + COM are deferred to readout.

    Returns a long df (one row per sample x theta_phase) with MultiIndex columns: behavioural metadata
    as (name, "") and the 2*envelope+1 aligned-probability columns under top-level "aligned_p" with the
    cm offset as the sub-level, so `df.aligned_p` selects the whole trajectory window.
    """
    # 1. load + envelope (keep incomplete-envelope samples; off-trajectory steps -> NaN later)
    input_df = pdd.get_input_data(
        session,
        include_multi_units=include_multi_units,
        max_steps_to_goal=max_steps_to_goal,
        resolution=resolution,
        sum_spike_window=sum_spike_window,
        envelope=envelope,
        state_type="place",
    )
    theta_phases = input_df.spike_count.columns.get_level_values(1).unique().astype(float)

    # trajectory offset axis (fixed by envelope + STEP_DISTANCE; past = +ve). cm sub-levels kept as
    # str so the MultiIndex round-trips cleanly through parquet.
    step_coords = np.arange(envelope, -envelope - 1, -1)
    offset_cm = (step_coords * STEP_DISTANCE * 100).round().astype(int)
    offset_labels = [f"{o:+d}" for o in offset_cm]

    # 2. leave-one-trial-out CV: train phase-agnostic place decoder, test per phase
    trial_col = input_df[("trial", "", "")]
    results = []
    for test_trial in trial_col.dropna().unique():
        if verbose:
            print(f"held-out trial {test_trial}")
        train_df = input_df[trial_col != test_trial]
        test_df = input_df[trial_col == test_trial]

        # fit phase-agnostic decoder on place labels
        X_train = pdd._prepare_X(train_df, phase=None, sqrt=sqrt_spikes)
        scaler = StandardScaler().fit(X_train) if normalise_X else None
        if scaler is not None:
            X_train = scaler.transform(X_train)
        Y_train = train_df.maze_position.simple.values
        decoder = LogisticRegression(C=C, random_state=0, max_iter=10_000, class_weight="balanced").fit(
            X_train, Y_train
        )

        # phase-agnostic decoder quality on held-out samples (for the min_chance_ratio filter)
        X_test_mean = pdd._prepare_X(test_df, phase=None, sqrt=sqrt_spikes)
        if scaler is not None:
            X_test_mean = scaler.transform(X_test_mean)
        fold_accuracy = decoder.score(X_test_mean, test_df.maze_position.simple.values)
        fold_n_classes = len(decoder.classes_)
        all_envelope_defined = _all_envelope_defined(test_df, decoder.classes_, envelope)

        # per-test-sample behavioural metadata (MultiIndex columns: (name, ""))
        res_base = pd.DataFrame(
            {
                ("time", ""): test_df[("time", "", "")].to_numpy(),
                ("trial", ""): test_df[("trial", "", "")].to_numpy(),
                ("trial_unique_ID", ""): test_df[("trial_unique_ID", "", "")].to_numpy(),
                ("place_direction", ""): test_df[("place_direction", "", "")].to_numpy(),
                ("distance_to_goal", ""): test_df[("distance_to_goal", "geodesic", "")].to_numpy(),
                ("all_envelope_defined", ""): all_envelope_defined,
            },
            index=test_df.index,
        )
        res_base[("fold", "")] = test_trial  # the LOTO held-out trial is the fold
        res_base[("fold_accuracy", "")] = fold_accuracy
        res_base[("fold_n_classes", "")] = fold_n_classes

        # test at each theta phase: per-step aligned posterior along the trajectory
        for phase in theta_phases:
            X_phase = pdd._prepare_X(test_df, phase=phase, sqrt=sqrt_spikes)
            if scaler is not None:
                X_phase = scaler.transform(X_phase)
            Yprob = decoder.predict_proba(X_phase)
            window = _get_aligned_window(Yprob, test_df, decoder.classes_, envelope)
            res = res_base.copy()
            res[("theta_phase", "")] = float(phase)
            for j, lbl in enumerate(offset_labels):
                res[("aligned_p", lbl)] = window[:, j]
            results.append(res)

    return pd.concat(results).reset_index(drop=True)


# %% Trajectory-alignment helpers


def _envelope_labels(test_df, envelope):
    """(n_samples, 2*envelope+1) object array of place labels along the trajectory.

    Column order = step coords [+envelope, ..., +1, 0, -1, ..., -envelope] (past = +ve). Off-trajectory
    cells (near trial start/end) are None (from fd.get_past_and_future_states).
    """
    past = test_df["past"].droplevel(level=1, axis=1)
    future = test_df["future"].droplevel(level=1, axis=1)
    past_labels = np.stack([past[i].to_numpy() for i in range(envelope, 0, -1)], axis=1)
    center = test_df.maze_position.simple.to_numpy().reshape(-1, 1)
    future_labels = np.stack([future[i].to_numpy() for i in range(1, envelope + 1)], axis=1)
    return np.concatenate([past_labels, center, future_labels], axis=1).astype(object)


def _label_columns(labels, decoder_classes):
    """Map each label cell to its decoder-class column (-1 if the label is not a training class)."""
    col_idx = np.full(labels.shape, -1, dtype=np.int64)
    for j, c in enumerate(decoder_classes):
        col_idx[labels == c] = j  # `== c` is safe (c is a real str label, never None)
    return col_idx


def _get_aligned_window(Yprob, test_df, decoder_classes, envelope):
    """Per-step decoder probability along the trajectory -> (n_samples, 2*envelope+1), raw probs.

    NaN for off-trajectory steps (label is None); 0.0 for on-trajectory steps whose label was absent
    from the training classes (decoder genuinely cannot represent it). The NaN mask depends only on the
    sample's trajectory position, never on theta phase -> identical across phases (cancels under the
    across-phase mean-subtraction at readout).
    """
    labels = _envelope_labels(test_df, envelope)
    off_traj = pd.isnull(labels)  # object-array-safe; do NOT use `== None`
    col_idx = _label_columns(labels, decoder_classes)
    n = Yprob.shape[0]
    Yprob_ext = np.hstack([Yprob, np.zeros((n, 1))])  # sentinel 0-column at index -1
    window = Yprob_ext[np.arange(n)[:, None], col_idx].astype(float)  # absent-class & off-traj -> 0.0
    window[off_traj] = np.nan  # off-traj -> NaN; absent-class stays 0.0
    return window


def _all_envelope_defined(test_df, decoder_classes, envelope):
    """(n_samples,) bool: every ON-trajectory envelope step was a training class (off-traj exempt).

    Phase-independent (labels + training classes only). Trajectory-edge samples are NOT flagged False
    merely for having off-trajectory steps.
    """
    labels = _envelope_labels(test_df, envelope)
    off_traj = pd.isnull(labels)
    is_class = _label_columns(labels, decoder_classes) >= 0
    return (off_traj | is_class).all(axis=1)


# %% Cross-session runner


def get_theta_mod_place_prob_df(verbose=True, C=1, n_jobs=-1, save=False):
    """Run the session-level aligned-posterior place decoder across all subjects x mazes and concat.

    Sessions are loaded and processed per (subject, maze) so memory stays bounded. `n_jobs=False` runs
    them one at a time; otherwise sessions within each (subject, maze) run on `n_jobs` parallel workers.
    Cached to parquet. Pass `save=True` to force rerun and overwrite the cache.
    """
    save_path = RESULTS_DIR / "theta_mod_place_prob_df.parquet"
    if save_path.exists() and not save:
        return pd.read_parquet(save_path)

    def _process_session(session):
        if verbose:
            print(session.name)
        try:
            res = get_session_theta_mod_place_prob(session, verbose=False, C=C)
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


def _aligned_window(df, k_steps=None):
    """Aligned sub-frame restricted to +/- k_steps along the trajectory (None -> full envelope)."""
    aligned = df["aligned_p"]
    if k_steps is None:
        return aligned
    offset_cm = aligned.columns.to_numpy().astype(int)
    step = np.abs(offset_cm[offset_cm != 0]).min()  # cm per step
    return aligned.iloc[:, np.abs(offset_cm) <= k_steps * step]


def _renorm_window(df, k_steps):
    """Windowed aligned probs renormalised per sample (sum over non-NaN steps -> 1); drops empty rows.

    Returns (norm_df, valid_mask, offset_cm). Renorm (not raw) is the place default because the envelope
    is only the on-trajectory slice of a maze-wide posterior, so per-sample windowed mass < 1 and varies.
    """
    aligned = _aligned_window(df, k_steps)
    offset_cm = aligned.columns.to_numpy().astype(int)
    P = aligned.to_numpy(dtype=float)  # NaN off-traj, 0.0 absent-class
    row_mass = np.nansum(P, axis=1)
    valid = row_mass > 0  # drop all-NaN / all-zero windows
    with np.errstate(invalid="ignore", divide="ignore"):
        Pn = P[valid] / row_mass[valid, None]
    norm = pd.DataFrame(Pn, columns=aligned.columns, index=aligned.index[valid])
    return norm, valid, offset_cm


def _compute_com_bias(filtered_df, k_steps=None):
    """COM bias curve from the trajectory-aligned posterior (renorm-within-window, then avg, then COM).

    Per sample, renormalise the windowed envelope probs to sum to 1 (over non-NaN steps); average the
    renormalised distributions across all of a subject's samples per theta phase; take the COM in cm;
    mean-subtract across phases per subject. Returns rows=subject x cols=theta_phase (cm).
    """
    norm, valid, offset_cm = _renorm_window(filtered_df, k_steps)
    subj = filtered_df[("subject_ID", "")].to_numpy()[valid]
    phase = filtered_df[("theta_phase", "")].to_numpy()[valid]
    grp = norm.groupby([subj, phase]).mean()  # nanmean of renormed probs per (subject, phase)
    Q = grp.to_numpy()
    com_cm = np.nansum(Q * offset_cm, axis=1) / np.nansum(Q, axis=1)
    com = pd.Series(com_cm, index=grp.index).unstack(0).T  # rows=subject, cols=theta_phase
    return com.sub(com.mean(axis=1), axis=0)


def plot_theta_mod_place_prob(
    summary_df,
    k_steps=None,
    plot_distance_ref=True,
    late_sessions=False,
    distance_to_goal=None,
    decision_points=False,
    all_envelope_defined=True,
    min_chance_ratio=2,
    maze_names=None,
    color="darkred",
    ref_color="darkblue",
    label=None,
    print_stats=True,
    ax=None,
):
    """Per-subject COM-of-trajectory-aligned-posterior bias along theta phase, in cm.

    Sign convention: +ve bias = decoder mass shifted toward the past (further from the goal).
    With plot_distance_ref, overlays the (scaled) distance-prob reference sinusoid and reports the
    place-vs-distance theta offset.
    """
    df = _filter_summary_df(
        summary_df,
        distance_to_goal=distance_to_goal,
        decision_points=decision_points,
        all_envelope_defined=all_envelope_defined,
        min_chance_ratio=min_chance_ratio,
        maze_names=maze_names,
        late_sessions=late_sessions,
    )
    place_bias = _compute_com_bias(df, k_steps=k_steps)
    tmu.plot_decoding_bias(
        place_bias,
        color=color,
        label=label,
        ylabel="decoding bias (cm)",
        print_stats=print_stats,
        ax=ax,
    )

    if plot_distance_ref:
        if ax is None:
            ax = plt.gca()
        distance_df = dpp.get_theta_mod_distance_prob_df()
        distance_df = dpp._filter_summary_df(
            distance_df,
            distance_to_goal=distance_to_goal,
            maze_names=maze_names,
            late_sessions=late_sessions,
        )
        dist_bias = dpp._compute_com_bias(distance_df, k_bins=None)  # full-window distance COM
        phases = dist_bias.columns.values.astype(float)
        dist_fit = tmu.fit_sinusoid(phases, dist_bias.mean().values, fit_constant=True, return_as="params")
        place_fit = tmu.fit_sinusoid(phases, place_bias.mean().values, fit_constant=True, return_as="params")
        _x = np.linspace(-np.pi, np.pi, 100)
        scale = place_fit["A"] / dist_fit["A"] if dist_fit["A"] > 0 else 1.0
        _y = scale * dist_fit["A"] * np.sin(_x + dist_fit["phi"])
        ax.plot(_x, _y, color=ref_color, alpha=0.4, linewidth=1.5, label="distance (ref.)")
        if print_stats:
            print("place vs distance offset:")
            tmu.test_theta_offset(dist_bias, place_bias)


def plot_session_bias(session_df, k_steps=None, color="darkred", ax=None):
    """Quick COM trajectory-bias curve for one session (renorm within window)."""
    norm, valid, offset_cm = _renorm_window(session_df, k_steps)
    phase = session_df[("theta_phase", "")].to_numpy()[valid]
    grp = norm.groupby(phase).mean()  # phase x cm (nanmean of renormed probs)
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


def plot_phase_offset_surface(
    summary_df,
    k_steps=None,
    late_sessions=False,
    distance_to_goal=None,
    decision_points=False,
    all_envelope_defined=True,
    min_chance_ratio=2,
    maze_names=None,
    cmap="viridis",
    ax=None,
):
    """2D theta-phase x trajectory-offset surface of the averaged (renormalised) aligned posterior.

    A bright band at offset 0 is the expected sanity signal; theta modulation appears as a small
    phase-dependent vertical shift of that band.
    """
    df = _filter_summary_df(
        summary_df,
        distance_to_goal=distance_to_goal,
        decision_points=decision_points,
        all_envelope_defined=all_envelope_defined,
        min_chance_ratio=min_chance_ratio,
        maze_names=maze_names,
        late_sessions=late_sessions,
    )
    norm, valid, _ = _renorm_window(df, k_steps)
    subj = df[("subject_ID", "")].to_numpy()[valid]
    phase = df[("theta_phase", "")].to_numpy()[valid]
    per_sp = norm.groupby([subj, phase]).mean()  # (subject, phase) x offset
    surf = per_sp.groupby(level=1).mean()  # average across subjects -> phase x offset
    offset_cm = surf.columns.to_numpy().astype(int)
    order = np.argsort(offset_cm)  # ascending offset for the y-axis
    offset_cm = offset_cm[order]
    phases = surf.index.to_numpy().astype(float)
    Z = surf.to_numpy()[:, order].T  # (offset, phase)

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(3, 2))
    pc = ax.pcolormesh(phases, offset_cm, Z, cmap=cmap, shading="nearest")
    ax.axhline(0, color="w", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlabel("theta phase")
    ax.set_ylabel("offset from true (cm)")
    ax.set_xticks(np.arange(-np.pi, np.pi + 0.1, np.pi / 2))
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.figure.colorbar(pc, ax=ax, label="P(place | spikes)")
    return ax


# %% Filters


def _filter_summary_df(
    summary_df,
    distance_to_goal=None,
    decision_points=False,
    all_envelope_defined=True,
    min_chance_ratio=2.0,
    maze_names=None,
    late_sessions=False,
):
    """Plot-time filters on the MultiIndex summary df (behavioural metadata under (name, "")).

    - distance_to_goal / : (lo, hi) in metres (geodesic), inclusive `.between`.
    - decision_points: False | "future" | "past" (drops rooms_maze).
    - all_envelope_defined: keep only samples whose on-trajectory envelope steps were all decodable.
    - min_chance_ratio: drop sessions whose mean per-fold accuracy is below min_chance_ratio x chance.
    - maze_names: iterable of maze names to keep.
    """
    df = summary_df
    if maze_names is not None:
        df = df[df[("maze_name", "")].isin(maze_names)]
    if late_sessions:
        df = df[df[("late_session", "")]]
    if all_envelope_defined:
        df = df[df[("all_envelope_defined", "")]]
    if distance_to_goal is not None:
        lo, hi = distance_to_goal
        df = df[df[("distance_to_goal", "")].between(lo, hi)]
    if decision_points:
        df = _filter_decision_points(df, decision_points=decision_points)
    if min_chance_ratio is not None:
        keep = _sessions_above_chance(df, min_chance_ratio=min_chance_ratio)
        row_keys = zip(*(df[k] for k in SESSION_KEYS))
        df = df[[k in keep for k in row_keys]]
    return df.reset_index(drop=True)


def _filter_decision_points(summary_df, decision_points="future"):
    """Restrict to decision-point place_directions; drops rooms_maze (no decision points defined)."""
    dfs = []
    for maze_name in ["maze_1", "maze_2"]:
        maze_df = summary_df[summary_df[("maze_name", "")] == maze_name]
        simple_maze = mr.get_simple_maze(maze_name)
        if decision_points == "future":
            dps = fd.get_decision_points(
                simple_maze, mode="future", edges_only=True, node_only=False, return_as="strings", plot=False
            )
        elif decision_points == "past":
            dps = fd.get_decision_points(
                simple_maze, mode="past", edges_only=False, node_only=True, return_as="strings", plot=False
            )
        else:
            raise ValueError(f"decision_points must be False, 'future', or 'past'. Got {decision_points!r}.")
        dfs.append(maze_df[maze_df[("place_direction", "")].isin(dps)])
    return pd.concat(dfs, axis=0)


def _sessions_above_chance(df, min_chance_ratio=2.0):
    """Set of (subject, maze, day) keys whose mean per-fold chance-ratio (accuracy x n_classes) >= threshold."""
    fold_key_cols = SESSION_KEYS + [("fold", "")]
    per_fold = df.groupby([df[k] for k in fold_key_cols])[[("fold_accuracy", ""), ("fold_n_classes", "")]].first()
    chance_ratio = per_fold[("fold_accuracy", "")] * per_fold[("fold_n_classes", "")]
    session_ratio = chance_ratio.groupby(level=[0, 1, 2]).mean()
    return set(session_ratio[session_ratio >= min_chance_ratio].index)


# %%
