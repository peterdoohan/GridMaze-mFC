"""
Lagged place / distance-to-goal decoding-bias correlation — within-theta lead/lag.

Established results this builds on:
  - the per-sample signed decoding BIAS of the place-direction code and the
    distance-to-goal code are positively correlated (decoding_bias_corr.py, "v2");
  - each code's bias is theta-phase modulated, and the two modulation profiles are
    phase-offset (decoding_offsets.py, Δφ) — but Δφ is read off *averaged* profiles
    and so cannot say which code LEADS within theta.

This module asks the direction question. The two codes live in DISJOINT neuron
pools (dbc.get_tuned_neurons), so we can shift the raw spike timestamps of ONE
pool by a continuous lag τ relative to the other, re-bin from the low-level
processed data, decode at each τ with decoders FROZEN at τ=0, and read the per-
sample place↔distance bias correlation r(τ). The offset τ* that best aligns the
two codes — and the asymmetry of r(τ) — indicates the direction of interaction.

Mechanism (per τ): recompute the shifted pool's per-frame spike counts from
session.spike_times / spike_clusters (mirroring
processing/get_navigation_spike_dfs.get_navigation_spike_counts), splice them
into a copy of the frame-level counts, then run the *unchanged*
dbc.get_input_data → 50 ms downsample → decode path. Decoders are trained ONCE
per LOO fold at τ=0; only the shifted pool's test-time spikes move across τ. The
other pool's read-out is τ-invariant.

TAU SIGN CONVENTION (locked; verified against a delayed-copy ground truth + the V3 known-lag test):
  positive τ  = shifted pool DELAYED (spikes moved later → its read-out reflects its EARLIER content).
  τ* > 0      = the shifted pool had to be DELAYED to best align ⇒ it was running ahead ⇒ shifted pool LEADS.
  For condition="distance" (distance shifted, place fixed):  τ* > 0  ⇒  distance LEADS place;   τ* < 0  ⇒  place leads distance.
  decoding_offsets.py uses Δφ = φ_place − φ_dist with Δφ < 0 ⇒ distance leads — the SAME physical
  direction as τ* > 0 here, but the OPPOSITE numeric sign (distance-leads is τ>0 yet Δφ<0).
  Magnitude conversion: |Δφ| = 2π · f_theta · |τ|  (f_theta = 8.5 Hz).

Scope (deliberate): raw r(τ)/A(τ) profiles only. Shuffle/surrogate null models are
DEFERRED (revisit if raw results look promising) — seams are noted below.
Speed/displacement residualisation stays in the primary estimator (it is a
regression already used in v2, not a deferred control). No figures are written to
the repo; summaries print to stdout.
"""

# %% Imports
import copy
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr, ttest_1samp

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import convert
from GridMaze.analysis.theta_mod import decoding_bias_corr as dbc

# %% Global Variables
RESULTS_DIR = dbc.RESULTS_DIR
SUBJECT_IDS = dbc.SUBJECT_IDS
FRAME_RATE = 60  # Hz (native video / spike-count frame rate)
THETA_FREQ_HZ = 8.5  # for τ ↔ Δφ conversion (matches decoding_offsets)

TAU_SIGN_CONVENTION = (
    "positive tau = shifted pool DELAYED (spikes moved later -> read-out reflects its EARLIER content); "
    "tau* > 0 => shifted pool had to be DELAYED to align => it was running ahead => shifted pool LEADS the "
    "fixed pool. For condition='distance', tau* > 0 => distance leads place (note: same direction as "
    "decoding_offsets Delta-phi<0, opposite numeric sign)."
)


# %% τ ↔ Δφ


def _tau_to_dphi(tau_sec, theta_freq_hz=THETA_FREQ_HZ):
    """Relative time lag (s) → theta phase offset (rad)."""
    return 2 * np.pi * theta_freq_hz * tau_sec


def _dphi_to_tau(dphi_rad, theta_freq_hz=THETA_FREQ_HZ):
    """Theta phase offset (rad) → relative time lag (s)."""
    return dphi_rad / (2 * np.pi * theta_freq_hz)


# %% fast-timescale re-binning (lives here; never touches the cached parquet)


def _load_raw_spikes(session):
    """Raw spike times/clusters and the frame-time grid for a session.

    frame_times come from `navigation_df[('time','')]`, which is assigned directly
    from `trajectories_df.time` (get_navigation_df.py) and indexes the cached
    `navigation_spike_counts_df` — so a τ=0 re-bin reproduces that df.
    """
    spike_times = np.asarray(session.spike_times).reshape(-1)
    spike_clusters = np.asarray(session.spike_clusters).reshape(-1)
    frame_times = session.navigation_df[("time", "")].to_numpy().astype(float)
    return spike_times, spike_clusters, frame_times


def _trial_span_per_frame(session, frame_times):
    """Per-frame (t_min, t_max) of the frame's trial — for the optional clamp.

    Returns two (n_frames,) arrays; frames whose trial is NaN get NaN bounds.
    Used to drop spikes whose SHIFTED time would leave their source trial
    (prevents coherent cross-trial leakage of the shifted population).
    """
    nav = session.navigation_df
    trials = nav[("trial", "")].to_numpy()
    times = nav[("time", "")].to_numpy().astype(float)
    tmin_per_frame = np.full(len(frame_times), np.nan)
    tmax_per_frame = np.full(len(frame_times), np.nan)
    valid = ~pd.isna(trials)
    for tr in np.unique(trials[valid]):
        m = trials == tr
        lo, hi = times[m].min(), times[m].max()
        tmin_per_frame[m] = lo
        tmax_per_frame[m] = hi
    return tmin_per_frame, tmax_per_frame


def _rebin_pool_counts(spike_times, spike_clusters, frame_times, pool_cuids, tau_sec, clamp=None):
    """Per-frame spike counts for `pool_cuids` with their timestamps shifted by τ.

    Mirrors processing/get_navigation_spike_dfs.get_navigation_spike_counts exactly:
    frame_rate = round(n / span), start_frame_times = frame_times − 1/(2·frame_rate),
    counts = diff(searchsorted(shifted_spikes, start_frame_times), prepend=cumsum[0]).
    The `prepend=cumsum[0]` (NOT 0) reproduces the canonical frame-0 semantics.

    `clamp` (optional (tmin_per_frame, tmax_per_frame)): drop spikes whose shifted
    time leaves their source trial's span. With clamp=None the re-bin is identical
    to the canonical counter at τ=0 (used by the V1/V2 acceptance gates).

    Returns {cluster_unique_ID: counts (n_frames,) int}.
    """
    n_frames = len(frame_times)
    frame_rate = round(n_frames / (frame_times[-1] - frame_times[0]))
    start_frame_times = frame_times - 1 / (2 * frame_rate)

    raw_ids = convert.cluster_unique_IDs2cluster_IDs(list(pool_cuids))  # parses 'cluster<N>' -> int N
    out = {}
    for cuid, raw_id in zip(pool_cuids, np.atleast_1d(raw_ids)):
        cst = spike_times[spike_clusters == raw_id]  # globally sorted; subset stays sorted
        shifted = cst + tau_sec
        if clamp is not None:
            tmin_pf, tmax_pf = clamp
            src_frame = np.clip(np.searchsorted(frame_times, cst, side="right") - 1, 0, n_frames - 1)
            lo, hi = tmin_pf[src_frame], tmax_pf[src_frame]
            keep = np.isfinite(lo) & (shifted >= lo) & (shifted <= hi)
            shifted = shifted[keep]
        cumsum = np.searchsorted(shifted, start_frame_times)
        counts = np.diff(cumsum, prepend=cumsum[0]).astype(np.int32)
        out[cuid] = counts
    return out


def _modified_spike_counts_df(session, shifted_cuids, tau_sec, raw, clamp):
    """Copy of `session.navigation_spike_counts_df` with ONLY the shifted pool's
    columns overwritten by τ-shifted re-binned counts. Column set/order/index are
    preserved, so the unchanged dbc.get_input_data path stays valid.
    """
    spike_times, spike_clusters, frame_times = raw
    counts = _rebin_pool_counts(spike_times, spike_clusters, frame_times, shifted_cuids, tau_sec, clamp=clamp)
    modified = session.navigation_spike_counts_df.copy()
    for cuid, vals in counts.items():
        modified[("spike_count", cuid)] = vals  # positional assign (n_frames aligned)
    return modified


def _input_df_at_tau(session, shifted_cuids, tau_sec, raw, clamp, resolution, envelope, max_steps_to_goal):
    """dbc.get_input_data run on a session whose shifted-pool frame counts are τ-shifted.

    Reuses dbc.get_input_data UNCHANGED via a shallow session copy (all other
    attributes shared by reference, read-only). Guarantees identical nav/label
    columns, downsample, filtering and row set as the τ=0 base — only the shifted
    pool's spike_count values differ.
    """
    session_tau = copy.copy(session)
    session_tau.navigation_spike_counts_df = _modified_spike_counts_df(session, shifted_cuids, tau_sec, raw, clamp)
    return dbc.get_input_data(
        session_tau, resolution=resolution, envelope=envelope, max_steps_to_goal=max_steps_to_goal
    )


# %% session-level frozen-decoder τ sweep


def get_session_lagged_corr_df(
    session,
    distance_tuned=None,
    place_tuned=None,
    tau_frames_grid=None,
    conditions=("distance", "place", "both_fwd", "both_back"),
    tau_true_frames=0,
    clamp_to_trial=False,
    resolution=0.05,
    envelope=1,
    max_steps_to_goal=16,
    min_rate=0.5,
    min_steps=1,
    mincount=15,
    min_neurons=5,
    min_trial_samples=2,
    C=1e-1,
    normalise_X=True,
    include_center=True,
    multi_bin_K=0,
    good_session_chance_mult=2.0,
    verbose=False,
):
    """Per-(sample, τ, condition) place/distance signed-bias df for one session.

    All `conditions` are computed in ONE pass that shares a single set of frozen
    (τ=0) decoders, the identical LOO-by-trial outer folds, and the identical inner
    reg-validation split — so any difference between conditions is the shift
    manipulation, not CV variance. Each condition applies a (place_shift, dist_shift)
    recipe to the swept τ:
        distance  : (0,  τ)   place fixed, distance shifted   → relative lag +τ
        place     : (τ,  0)   distance fixed, place shifted    → relative lag −τ
        both_fwd  : (τ,  τ)   both shifted together (forward)  → relative lag  0
        both_back : (−τ, −τ)  both shifted together (back)     → relative lag  0
    The co-shift controls hold the relative lag at zero while applying the same
    behavioural slide, so r_both(τ) is the slide-only baseline. By construction
    both_fwd(τ) == both_back(−τ) (a free symmetry check). Returns long-form (one row
    per test sample × τ × condition), or None if the session lacks usable data.

    `tau_true_frames`: known-lag injection applied to the DISTANCE pool's timestamps
    (a known distance-vs-place lag for V3); the recovered r_dist peak should move by
    ≈ −tau_true_frames while the co-shift baseline stays ~flat. Default 0.
    """
    if multi_bin_K and multi_bin_K > 0:
        raise NotImplementedError("multi_bin_K>0 not supported in the lagged pipeline (default 0).")
    valid_conditions = ("distance", "place", "both_fwd", "both_back")
    conditions = tuple(conditions)
    bad = [c for c in conditions if c not in valid_conditions]
    if bad:
        raise ValueError(f"unknown condition(s) {bad}; choose from {valid_conditions}")
    if distance_tuned is None or place_tuned is None:
        distance_tuned, place_tuned = dbc.get_tuned_neurons()
    if tau_frames_grid is None:
        tau_frames_grid = np.arange(-14, 15)
    tau_frames_grid = np.asarray(tau_frames_grid, dtype=int)

    # (place_shift, dist_shift) per condition, as a function of the swept τ
    shift_recipes = {
        "distance": lambda tf: (0, tf),
        "place": lambda tf: (tf, 0),
        "both_fwd": lambda tf: (tf, tf),
        "both_back": lambda tf: (-tf, -tf),
    }
    # every per-pool shift we must re-bin (the grid plus its negation, for both_back)
    needed_taus = set()
    for tf in tau_frames_grid.tolist():
        for cond in conditions:
            ps, ds = shift_recipes[cond](int(tf))
            needed_taus.add(ps)
            needed_taus.add(ds)
    needed_taus = sorted(needed_taus)

    if verbose:
        print(f"{session.name}: building base input (τ=0) ...")
    base_input_df = dbc.get_input_data(
        session, resolution=resolution, envelope=envelope, max_steps_to_goal=max_steps_to_goal
    )
    if len(base_input_df) == 0:
        return None

    # ---- τ-invariant sample arrays / labels / masks (mirror decoding_bias_corr) ----
    locs = base_input_df.maze_position.simple.to_numpy()
    dists_f = base_input_df.steps_to_goal.future.astype(float).to_numpy()
    trial = base_input_df[("trial", "")].to_numpy().astype(int)
    next_dist = base_input_df[("future_dist", 1)].astype(float).to_numpy()
    dirs = np.sign(dists_f - next_dist)
    displacement = base_input_df[("displacement", "")].astype(float).to_numpy()
    speed = (
        base_input_df[("speed", "")].astype(float).to_numpy()
        if ("speed", "") in base_input_df.columns
        else np.full(len(base_input_df), np.nan)
    )
    head_direction = (
        base_input_df[("head_direction", "")].astype(float).to_numpy()
        if ("head_direction", "") in base_input_df.columns
        else np.full(len(base_input_df), np.nan)
    )

    spikes0 = base_input_df.spike_count.to_numpy()
    units_all = np.array(base_input_df.spike_count.columns)
    keep_units = np.where(spikes0.mean(0) / resolution > min_rate)[0]
    units = units_all[keep_units]
    loc_mask = np.array([u in place_tuned for u in units])
    dist_mask = np.array([u in distance_tuned for u in units])
    n_place_neurons = int(loc_mask.sum())
    n_dist_neurons = int(dist_mask.sum())
    if n_place_neurons < min_neurons or n_dist_neurons < min_neurons:
        if verbose:
            print(f"  skipping: {n_place_neurons} place / {n_dist_neurons} distance tuned (min {min_neurons})")
        return None

    valid_dist = ~np.isnan(dists_f)
    dists_int = np.where(valid_dist, dists_f, 0).astype(int)
    cond_steps = valid_dist & (dists_int >= min_steps) & (dists_int <= max_steps_to_goal)
    unique_locs, loc_counts = np.unique(locs[cond_steps], return_counts=True)
    keep_locs = unique_locs[loc_counts > mincount]
    cond_loc_class = np.isin(locs, keep_locs)
    unique_dists, dist_counts = np.unique(dists_int[cond_steps], return_counts=True)
    keep_dists = unique_dists[dist_counts > mincount]
    cond_dist_class = np.isin(dists_int, keep_dists)
    place_train_pool = cond_steps & cond_loc_class
    dist_train_pool = cond_steps & cond_dist_class
    test_pool = cond_steps & cond_loc_class & cond_dist_class
    if place_train_pool.sum() == 0 or dist_train_pool.sum() == 0 or test_pool.sum() == 0:
        return None

    place_chance = 1.0 / len(np.unique(locs[place_train_pool]))
    dist_chance = 1.0 / len(np.unique(dists_int[dist_train_pool]))

    # ---- pre-compute per-τ shifted feature matrices for BOTH pools ----
    # place pool shifted by τ; distance pool shifted by τ + tau_true_frames (V3 lag).
    session_cuids = set(session.navigation_spike_counts_df.columns.get_level_values(1))
    place_cuids = [c for c in place_tuned if c in session_cuids]
    dist_cuids = [c for c in distance_tuned if c in session_cuids]
    raw = _load_raw_spikes(session)
    clamp = _trial_span_per_frame(session, raw[2]) if clamp_to_trial else None

    def _shift_matrix(cuids, mask, net_frames):
        if net_frames == 0 and not clamp_to_trial:
            spikes_tau = spikes0
        else:
            input_df_tau = _input_df_at_tau(
                session, cuids, net_frames / FRAME_RATE, raw, clamp, resolution, envelope, max_steps_to_goal
            )
            spikes_tau = input_df_tau.spike_count.to_numpy()
        return np.sqrt(spikes_tau[:, keep_units])[:, mask]

    X_place_by_tau = {tf: _shift_matrix(place_cuids, loc_mask, tf) for tf in needed_taus}
    X_dist_by_tau = {tf: _shift_matrix(dist_cuids, dist_mask, tf + int(tau_true_frames)) for tf in needed_taus}
    # decoders are frozen at τ=0 (place unshifted; distance shifted only by the V3 lag)
    X_place_train0 = X_place_by_tau[0]
    X_dist_train0 = X_dist_by_tau[0]

    def _tf(scaler, X):
        return scaler.transform(X) if scaler is not None else X

    # ---- LOO over trials; ONE place + ONE distance decoder per fold (shared) ----
    test_trial_ids, tcounts = np.unique(trial[test_pool], return_counts=True)
    test_trials = test_trial_ids[tcounts >= min_trial_samples]

    place_acc_by_tau = {tf: [] for tf in needed_taus}
    dist_acc_by_tau = {tf: [] for tf in needed_taus}
    records = []
    for test_trial in test_trials:
        train_place = (trial != test_trial) & place_train_pool
        train_dist = (trial != test_trial) & dist_train_pool
        test_mask = (trial == test_trial) & test_pool
        if train_place.sum() == 0 or train_dist.sum() == 0 or test_mask.sum() == 0:
            continue
        if len(np.unique(locs[train_place])) < 2 or len(np.unique(dists_int[train_dist])) < 2:
            continue

        # C selected once per pool per fold (shared across ALL conditions)
        if C == "opt":
            C_place = dbc._get_opt_C_loo(
                X_place_train0[train_place], locs[train_place], trial[train_place], normalise_X=normalise_X
            )
            C_dist = dbc._get_opt_C_loo(
                X_dist_train0[train_dist], dists_int[train_dist], trial[train_dist], normalise_X=normalise_X
            )
        else:
            C_place = C_dist = float(C)

        scaler_place = StandardScaler().fit(X_place_train0[train_place]) if normalise_X else None
        scaler_dist = StandardScaler().fit(X_dist_train0[train_dist]) if normalise_X else None
        clf_place = LogisticRegression(C=C_place, class_weight="balanced", max_iter=10_000, random_state=0).fit(
            _tf(scaler_place, X_place_train0[train_place]), locs[train_place]
        )
        clf_dist = LogisticRegression(C=C_dist, class_weight="balanced", max_iter=10_000, random_state=0).fit(
            _tf(scaler_dist, X_dist_train0[train_dist]), dists_int[train_dist]
        )

        outer_place = (trial == test_trial) & place_train_pool
        outer_dist = (trial == test_trial) & dist_train_pool

        test_idx = np.where(test_mask)[0]
        test_df = base_input_df.iloc[test_idx]
        sample_uid = np.array([f"{session.name}:{i}" for i in test_idx])

        # each pool's read-out, computed once per shift τ (then reused across conditions)
        pe = {}  # place:    tf -> (signed_error_place, all_envelope_defined_place, max_p)
        de = {}  # distance: tf -> (signed_error_dist,  all_envelope_defined_dist,  max_p)
        for tf in needed_taus:
            Xp = X_place_by_tau[tf]
            Yp = clf_place.predict_proba(_tf(scaler_place, Xp[test_idx]))
            perr = dbc._get_trajectory_error_place(
                Yp, test_df, clf_place.classes_, envelope, include_center=include_center
            )
            pe[tf] = (perr["signed_error_place"], perr["all_envelope_defined_place"], Yp.max(axis=1))
            if outer_place.sum() > 0:
                place_acc_by_tau[tf].append(clf_place.score(_tf(scaler_place, Xp[outer_place]), locs[outer_place]))

            Xd = X_dist_by_tau[tf]
            Yd = clf_dist.predict_proba(_tf(scaler_dist, Xd[test_idx]))
            derr = dbc._get_trajectory_error_dist(
                Yd, test_df, clf_dist.classes_, envelope, include_center=include_center
            )
            de[tf] = (derr["signed_error_dist"], derr["all_envelope_defined_dist"], Yd.max(axis=1))
            if outer_dist.sum() > 0:
                dist_acc_by_tau[tf].append(clf_dist.score(_tf(scaler_dist, Xd[outer_dist]), dists_int[outer_dist]))

        # recombine per-pool read-outs into each condition (no extra decoder calls)
        for cond in conditions:
            recipe = shift_recipes[cond]
            for tf in tau_frames_grid:
                tf = int(tf)
                ps, ds = recipe(tf)
                se_p, def_p, mp_p = pe[ps]
                se_d, def_d, mp_d = de[ds]
                records.append(
                    pd.DataFrame(
                        {
                            "sample_uid": sample_uid,
                            "trial": trial[test_idx].astype(int),
                            "loc": locs[test_idx],
                            "dist_cur": dists_int[test_idx],
                            "dirs": dirs[test_idx],
                            "displacement": displacement[test_idx],
                            "speed": speed[test_idx],
                            "head_direction": head_direction[test_idx],
                            "tau_frames": tf,
                            "tau_sec": tf / FRAME_RATE,
                            "condition": cond,
                            "place_shift_frames": ps,
                            "dist_shift_frames": ds,
                            "signed_error_place": se_p,
                            "all_envelope_defined_place": def_p,
                            "signed_error_dist": se_d,
                            "all_envelope_defined_dist": def_d,
                            "max_p_loc": mp_p,
                            "max_p_dist": mp_d,
                        }
                    )
                )

    if not records:
        return None
    out = pd.concat(records, axis=0, ignore_index=True)

    place_acc_mean_by_tau = {tf: (float(np.mean(v)) if v else np.nan) for tf, v in place_acc_by_tau.items()}
    dist_acc_mean_by_tau = {tf: (float(np.mean(v)) if v else np.nan) for tf, v in dist_acc_by_tau.items()}
    place_acc_mean = place_acc_mean_by_tau.get(0, np.nan)
    dist_acc_mean = dist_acc_mean_by_tau.get(0, np.nan)

    # per-row decoder accuracy at the shift each pool actually received this row
    out["place_shift_acc"] = out["place_shift_frames"].map(place_acc_mean_by_tau)
    out["dist_shift_acc"] = out["dist_shift_frames"].map(dist_acc_mean_by_tau)
    out["place_acc_mean"] = place_acc_mean
    out["place_chance"] = place_chance
    out["dist_acc_mean"] = dist_acc_mean
    out["dist_chance"] = dist_chance
    out["good_session"] = place_acc_mean > good_session_chance_mult * place_chance
    out["n_place_neurons"] = n_place_neurons
    out["n_distance_neurons"] = n_dist_neurons
    out["tau_true_frames"] = int(tau_true_frames)
    out["subject_ID"] = session.subject_ID
    out["maze_name"] = session.maze_name
    out["day_on_maze"] = session.day_on_maze
    out["session_name"] = session.name
    return out


# %% experiment-level driver


def get_lagged_corr_df(
    maze_names=("maze_1", "maze_2", "rooms_maze"),
    days_on_maze="late",
    tau_frames_grid=None,
    conditions=("distance", "place", "both_fwd", "both_back"),
    tau_true_frames=0,
    clamp_to_trial=False,
    n_jobs=-1,
    save=False,
    save_label=None,
    verbose=True,
    **session_kwargs,
):
    """Populate (or load cached) per-(sample, τ, condition) results across subjects.

    All `conditions` are produced in ONE session pass (shared frozen decoders /
    folds / inner reg split) — see get_session_lagged_corr_df. Sessions are loaded
    once per (subject, maze).
    `save_label`: route to RESULTS_DIR/tests/<save_label>.parquet for sweeps.
    `**session_kwargs`: forwarded to get_session_lagged_corr_df (resolution,
    envelope, C, min_neurons, ...).
    """
    if save_label is not None:
        save_path = RESULTS_DIR / "tests" / f"{save_label}.parquet"
    else:
        save_path = RESULTS_DIR / "lagged_decoding_bias_corr_df.parquet"
    if save_path.exists() and not save:
        if verbose:
            print(f"Loading cached results from {save_path} ...")
        return pd.read_parquet(save_path)

    distance_tuned, place_tuned = dbc.get_tuned_neurons()

    results_dfs = []
    for subject_ID in SUBJECT_IDS:
        for maze_name in maze_names:
            if verbose:
                print(f"Loading sessions for {subject_ID} - {maze_name} ...")
            sessions = gs.get_maze_sessions(
                subject_IDs=[subject_ID],
                maze_names=[maze_name],
                days_on_maze=days_on_maze,
                with_data=[
                    "navigation_df",
                    "cluster_metrics",
                    "trials_df",
                    "navigation_spike_counts_df",
                    "spike_times",
                    "spike_clusters",
                ],
                must_have_data=True,
            )
            if n_jobs and n_jobs != 1:
                dfs = Parallel(n_jobs=n_jobs)(
                    delayed(get_session_lagged_corr_df)(
                        s,
                        distance_tuned=distance_tuned,
                        place_tuned=place_tuned,
                        tau_frames_grid=tau_frames_grid,
                        conditions=conditions,
                        tau_true_frames=tau_true_frames,
                        clamp_to_trial=clamp_to_trial,
                        verbose=False,
                        **session_kwargs,
                    )
                    for s in sessions
                )
            else:
                dfs = [
                    get_session_lagged_corr_df(
                        s,
                        distance_tuned=distance_tuned,
                        place_tuned=place_tuned,
                        tau_frames_grid=tau_frames_grid,
                        conditions=conditions,
                        tau_true_frames=tau_true_frames,
                        clamp_to_trial=clamp_to_trial,
                        verbose=verbose,
                        **session_kwargs,
                    )
                    for s in sessions
                ]
            results_dfs.extend([d for d in dfs if d is not None and len(d) > 0])

    if not results_dfs:
        return pd.DataFrame()
    results_df = pd.concat(results_dfs, axis=0, ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}.")
    return results_df


# %% estimator + aggregation


def compute_lag_profiles(
    results_df,
    maze_names=("maze_1", "maze_2"),
    good_sessions_only=True,
    regress_out_displacement=False,
    regress_out_speed=False,
    regress_out_head_direction=False,
    corr_method="pearson",
):
    """Per-(subject, τ) place↔distance bias correlations and the directional D(τ).

    Order: filter → group by subject → (optionally) residualise covariates → correlate
    (via dbc._one_corr/_residualise). A COMMON valid-sample mask is locked per
    (subject, condition) across ALL τ so N(τ) is constant and r(τ)'s shape isn't
    confounded by varying N.

    Covariate residualisation (displacement/speed) is OFF by default: the co-shift
    controls (both_fwd/both_back) now measure the behavioural slide DIRECTLY as
    asym_both(τ), so the right way to remove it is the D − asym_both subtraction below,
    not a separate (imperfect, partly double-correcting) linear pre-correction. Re-enable
    the regress_out_* flags only to sanity-check that residualisation flattens the rising
    co-shift curve (it should), not for the headline estimate.

    DIRECTIONAL STATISTIC. The earlier A(τ) = r_dist(τ) − r_place(−τ) was WRONG: a
    distance-lead boosts BOTH r_dist(+τ) (delay distance to re-align) AND r_place(−τ)
    (advance place to re-align) by the same amount, so that difference CANCELS the very
    signal it was meant to detect (A ≈ 0 by construction; verified empirically flat/null).
    Direction lives in each sweep's OWN sign-asymmetry; summing the two sweeps ADDS it:
        asym_dist(τ)  = r_dist(τ)  − r_dist(−τ)
        asym_place(τ) = r_place(−τ) − r_place(τ)
        D(τ)          = asym_dist(τ) + asym_place(τ)
    D is odd in τ (D(0) = 0). D(τ) > 0 for τ > 0 ⇒ distance LEADS place (same direction
    as τ* > 0 here / Δφ < 0 in decoding_offsets). In the idealised stationary-cross-
    correlation limit D(τ) = 2·[ρ(−τ) − ρ(τ)] — twice the antisymmetric part of the bias
    cross-correlation, pooled over both sweeps. Because D ≈ 0 near τ = 0 by construction,
    test it over a τ window (see summarise_lag_profiles), NOT at the r_dist peak τ*.

    Returns a tidy df with columns: subject_ID, tau_frames, tau_sec, r_dist, r_place,
    r_both_fwd, r_both_back, asym_dist, asym_place, D, asym_both, D_minus_coshift. A
    column is NaN where its condition is absent from the input. asym_both(τ) =
    r_both_fwd(τ) − r_both_fwd(−τ) is the co-shift (zero-relative-lag) slide baseline;
    D_minus_coshift = D − 2·asym_both is PROVISIONAL (the control-corrected estimator
    is finalised later — see plan).
    """
    df = results_df.copy()
    # back-compat: legacy parquet keyed by shift_pool ∈ {distance, place}
    if "condition" not in df.columns and "shift_pool" in df.columns:
        df = df.rename(columns={"shift_pool": "condition"})
    if maze_names is not None:
        df = df[df.maze_name.isin(maze_names)]
    if good_sessions_only:
        df = df[df.good_session]
    corr_fn = spearmanr if corr_method == "spearman" else pearsonr

    rows = []
    for condition, pool_df in df.groupby("condition"):
        for subject_ID, sdf in pool_df.groupby("subject_ID"):
            sdf = sdf.copy()
            valid = (
                sdf.all_envelope_defined_place
                & sdf.all_envelope_defined_dist
                & np.isfinite(sdf.signed_error_place)
                & np.isfinite(sdf.signed_error_dist)
            )
            sdf["_valid"] = valid
            # keep only samples valid at EVERY τ (GAP-B: constant N across τ)
            sample_ok = sdf.groupby("sample_uid")["_valid"].transform("all")
            sdf = sdf[sample_ok]
            for tf, tdf in sdf.groupby("tau_frames"):
                covs = []
                if regress_out_displacement:
                    covs.append(tdf.displacement.values)
                if regress_out_speed:
                    covs.append(tdf.speed.values)
                if regress_out_head_direction:
                    hd = np.deg2rad(tdf.head_direction.values)
                    covs.append(np.sin(hd))
                    covs.append(np.cos(hd))
                res = dbc._one_corr(tdf, corr_fn, covs if covs else None)
                r = res[0] if res is not None else np.nan
                rows.append(
                    {
                        "condition": condition,
                        "subject_ID": subject_ID,
                        "tau_frames": int(tf),
                        "tau_sec": int(tf) / FRAME_RATE,
                        "r": r,
                        "n_samples": len(tdf),
                    }
                )
    long = pd.DataFrame(rows)
    if long.empty:
        return long

    def _pivot(cond, name):
        sub = long[long.condition == cond]
        return None if sub.empty else sub.set_index(["subject_ID", "tau_frames"])["r"].rename(name)

    series_by_name = {
        "r_dist": _pivot("distance", "r_dist"),
        "r_place": _pivot("place", "r_place"),
        "r_both_fwd": _pivot("both_fwd", "r_both_fwd"),
        "r_both_back": _pivot("both_back", "r_both_back"),
    }

    taus = sorted(long.tau_frames.unique())
    subjects = sorted(long.subject_ID.unique())
    prof = pd.DataFrame([(s, tf) for s in subjects for tf in taus], columns=["subject_ID", "tau_frames"])
    prof["tau_sec"] = prof.tau_frames / FRAME_RATE
    for name, series in series_by_name.items():
        if series is not None:
            prof = prof.merge(series.reset_index(), on=["subject_ID", "tau_frames"], how="left")
        else:
            prof[name] = np.nan
    # Directional D(τ): combine each sweep's OWN sign-asymmetry (see docstring). Pull the
    # τ↔−τ partners by joining on INTEGER tau_frames (B7), then add the two sweeps so the
    # directional component adds rather than cancels.
    neg = prof[["subject_ID", "tau_frames", "r_dist", "r_place", "r_both_fwd"]].rename(
        columns={
            "tau_frames": "neg_tau",
            "r_dist": "r_dist_negtau",
            "r_place": "r_place_negtau",
            "r_both_fwd": "r_both_fwd_negtau",
        }
    )
    prof["neg_tau"] = -prof["tau_frames"]
    prof = prof.merge(neg, on=["subject_ID", "neg_tau"], how="left")
    prof["asym_dist"] = prof["r_dist"] - prof["r_dist_negtau"]
    prof["asym_place"] = prof["r_place_negtau"] - prof["r_place"]
    prof["D"] = prof["asym_dist"] + prof["asym_place"]
    # co-shift (zero-relative-lag) slide baseline: asymmetry of the co-shift curve
    prof["asym_both"] = prof["r_both_fwd"] - prof["r_both_fwd_negtau"]
    # PROVISIONAL control-corrected directional statistic (final estimator deferred — see plan)
    prof["D_minus_coshift"] = prof["D"] - 2 * prof["asym_both"]
    return prof.drop(columns=["neg_tau", "r_dist_negtau", "r_place_negtau", "r_both_fwd_negtau"])


def _theta_half_cycle_frames():
    """Frames spanning ≈ half a theta cycle — the widest |τ| for which a within-theta
    lead/lag is phase-unambiguous (beyond it the phase wraps)."""
    return max(1, int(round(FRAME_RATE / (2 * THETA_FREQ_HZ))))


def _directional_D_test(prof, lo, hi):
    """One-sample t-test of the directional D(τ) averaged over τ ∈ [lo, hi] across
    subjects. +mean ⇒ distance leads place. Returns (mean, t, p, n) or None."""
    w = prof[(prof.tau_frames >= lo) & (prof.tau_frames <= hi)]
    per_subj = w.groupby("subject_ID")["D"].mean().dropna()
    if len(per_subj) < 2:
        return None
    t, p = ttest_1samp(per_subj.values, 0)
    return float(per_subj.mean()), float(t), float(p), int(len(per_subj))


def summarise_lag_profiles(
    profiles_df, results_df=None, print_stats=True, baseline_r_100ms=None, theta_window_frames=None
):
    """Stdout summary of the lag profiles + decoder-health readout (no figures).

    Prints across-subject mean r_dist(τ) and the descriptive cross-correlation peak τ*
    (NOT a directional test — it sits near 0 by construction), then the DIRECTIONAL
    statistic D(τ) tested over two τ windows: the within-half-theta-cycle window
    (phase-unambiguous, the theta-relevant test) and the full positive-τ range (which
    includes the phase-ambiguous, drift-prone tail). +D ⇒ distance leads place. Finally,
    from results_df, decoder accuracy vs chance at 50 ms and the per-τ shifted-pool
    accuracy curve, so a flat r_dist(τ) can be told from a dead decoder.
    """
    prof = profiles_df.copy()
    by_tau = prof.groupby("tau_frames")
    mean_r_dist = by_tau["r_dist"].mean()
    sem_r_dist = by_tau["r_dist"].sem()
    tau_star = int(mean_r_dist.idxmax())
    tau_star_sec = tau_star / FRAME_RATE
    dphi_star = _tau_to_dphi(tau_star_sec)

    has_D = "D" in prof.columns and prof["D"].notna().any()
    w_half = _theta_half_cycle_frames() if theta_window_frames is None else int(theta_window_frames)
    tau_max = int(prof.tau_frames.max())
    D_theta = _directional_D_test(prof, 1, w_half) if has_D else None
    D_full = _directional_D_test(prof, 1, tau_max) if has_D else None

    if print_stats:
        print(f"\n=== lagged place↔distance bias correlation ===\n{TAU_SIGN_CONVENTION}")
        print(f"\nacross-subject mean r_dist(τ)  (τ in frames; 1 frame = {1000/FRAME_RATE:.1f} ms):")
        for tf in sorted(prof.tau_frames.unique()):
            m, s = mean_r_dist.get(tf, np.nan), sem_r_dist.get(tf, np.nan)
            star = "  <- peak" if tf == tau_star else ""
            print(f"  τ={tf:+3d} ({tf/FRAME_RATE*1000:+6.1f} ms): r_dist={m:+.4f} ± {s:.4f}{star}")
        print(
            f"\nr_dist(τ) peak τ* = {tau_star:+d} frames ({tau_star_sec*1000:+.1f} ms)  →  Δφ* = {dphi_star:+.3f} rad"
            f"\n  (DESCRIPTIVE ONLY — the cross-correlation peak; near 0 it cannot test direction. Use D(τ) below.)"
        )

        if has_D:
            mean_D = by_tau["D"].mean()
            sem_D = by_tau["D"].sem()
            print(
                "\n-- directional asymmetry D(τ) = [r_dist(τ)−r_dist(−τ)] + [r_place(−τ)−r_place(τ)]"
                "   (+ ⇒ distance leads place) --\nacross-subject mean D(τ>0):"
            )
            for tf in [t for t in sorted(prof.tau_frames.unique()) if t > 0]:
                print(f"  τ=+{tf:<2d} ({tf/FRAME_RATE*1000:+6.1f} ms): D={mean_D.get(tf, np.nan):+.4f} ± {sem_D.get(tf, np.nan):.4f}")
            if D_theta is not None:
                m, t, p, n = D_theta
                print(
                    f"\nwithin half theta cycle (1≤τ≤{w_half} fr, ≤{w_half/FRAME_RATE*1000:.1f} ms)  [theta-relevant]: "
                    f"mean D={m:+.4f}, t={t:+.3f}, p={p:.4f} (n={n})"
                )
            if D_full is not None:
                m, t, p, n = D_full
                print(
                    f"full positive range (1≤τ≤{tau_max} fr, ≤{tau_max/FRAME_RATE*1000:.1f} ms)  [incl. phase-ambiguous tail]: "
                    f"mean D={m:+.4f}, t={t:+.3f}, p={p:.4f} (n={n})"
                )
            if D_theta is not None:
                m, _, p, _ = D_theta
                if p < 0.05:
                    verdict = ("distance LEADS place" if m > 0 else "place LEADS distance") + " (within-theta D significant)"
                else:
                    verdict = "no resolvable within-theta lead (within-theta D n.s.)"
                print(f"=> {verdict}")
        else:
            print("\n(D(τ) unavailable — input lacks the 'place' condition; run all conditions for the directional test.)")

        has_both = "asym_both" in prof.columns and prof["asym_both"].notna().any()
        if has_both:
            mean_ab, sem_ab = by_tau["asym_both"].mean(), by_tau["asym_both"].sem()
            print(
                "\n-- co-shift control: asym_both(τ) = r_both_fwd(τ) − r_both_fwd(−τ)"
                "   (both pools shifted together → zero relative lag, pure behavioural slide) --"
                "\nacross-subject mean asym_both(τ>0):"
            )
            for tf in [t for t in sorted(prof.tau_frames.unique()) if t > 0]:
                print(
                    f"  τ=+{tf:<2d} ({tf/FRAME_RATE*1000:+6.1f} ms): "
                    f"asym_both={mean_ab.get(tf, np.nan):+.4f} ± {sem_ab.get(tf, np.nan):.4f}"
                )

        r0 = mean_r_dist.get(0, np.nan)
        print(
            f"\n-- decoder health --\nr_dist(τ=0) = {r0:+.4f}"
            + (f"   (100 ms v2 baseline: {baseline_r_100ms:+.4f})" if baseline_r_100ms is not None else "")
        )
        if results_df is not None:
            rdf = results_df
            if good_sessions_only_present(rdf):
                rdf = rdf[rdf.good_session]
            sess = rdf.drop_duplicates("session_name")
            print(
                f"50 ms decoding accuracy (good sessions): "
                f"place {sess.place_acc_mean.mean():.3f} vs chance {sess.place_chance.mean():.3f}; "
                f"distance {sess.dist_acc_mean.mean():.3f} vs chance {sess.dist_chance.mean():.3f}"
            )
            if "dist_shift_acc" in rdf.columns and "condition" in rdf.columns:
                dcond = rdf[rdf.condition == "distance"]
                acc_by_tau = (
                    dcond.drop_duplicates(["session_name", "tau_frames"])
                    .groupby("tau_frames")["dist_shift_acc"]
                    .mean()
                )
                if acc_by_tau.notna().any():
                    peak_acc_tau = int(acc_by_tau.idxmax())
                    print(
                        f"distance-pool accuracy peaks at shift τ={peak_acc_tau:+d} "
                        f"({peak_acc_tau/FRAME_RATE*1000:+.1f} ms)"
                    )
    return {
        "tau_star_frames": tau_star,
        "tau_star_sec": tau_star_sec,
        "dphi_star": dphi_star,
        "mean_r_dist": mean_r_dist,
        "theta_window_frames": w_half,
        "D_theta_window": D_theta,
        "D_full_range": D_full,
    }


def good_sessions_only_present(df):
    return "good_session" in df.columns


# %% loading + plotting (interactive; no files written)

# columns the estimator needs — load just these so the ~40M-row parquet stays light
PROFILE_INPUT_COLUMNS = [
    "subject_ID",
    "maze_name",
    "good_session",
    "condition",
    "tau_frames",
    "sample_uid",
    "signed_error_place",
    "signed_error_dist",
    "all_envelope_defined_place",
    "all_envelope_defined_dist",
    "displacement",
    "speed",
    "head_direction",
]


def load_lagged_corr_df(save_label="lagged_50ms_4cond", columns=PROFILE_INPUT_COLUMNS):
    """Load a saved sweep parquet. `columns=None` loads the full (~40M-row) df;
    the default subset is enough for `compute_lag_profiles` and is much lighter."""
    path = (
        (RESULTS_DIR / "tests" / f"{save_label}.parquet")
        if save_label
        else (RESULTS_DIR / "lagged_decoding_bias_corr_df.parquet")
    )
    return pd.read_parquet(path, columns=columns)


def load_lag_profiles(save_label="lagged_50ms_4cond", maze_names=("maze_1", "maze_2"), **profile_kwargs):
    """Convenience: load the sweep (column-subset) and return per-(subject, τ) profiles.
    `**profile_kwargs` forwarded to `compute_lag_profiles` (regress_out_*, corr_method, good_sessions_only)."""
    df = load_lagged_corr_df(save_label=save_label)
    return compute_lag_profiles(df, maze_names=maze_names, **profile_kwargs)


def plot_lag_profiles(
    profiles_df,
    show_subjects=False,
    color_dist="indigo",
    color_place="darkorange",
    color_both="seagreen",
    color_D="crimson",
    axes=None,
):
    """Plot across-subject r_dist(τ), r_place(τ) and the co-shift baseline r_both(τ)
    (top), and the directional D(τ) with the co-shift slide baseline asym_both(τ)
    (bottom), against lag τ (ms). Accepts EITHER the `compute_lag_profiles` output OR a
    raw per-sample results df (in which case `compute_lag_profiles` is run first).
    Returns the axes; writes nothing — call `plt.show()` if not inline.

    Sign convention: +τ = shifted pool delayed (read-out reflects its earlier content);
    τ>0 ⇒ shifted pool leads. D(τ)>0 ⇒ distance leads place. The shaded band marks ±half
    a theta cycle: ONLY inside it is D phase-unambiguous as a within-theta lead.
    """
    from matplotlib import pyplot as plt

    prof = profiles_df
    if "r_dist" not in prof.columns:  # handed a raw per-sample df → build profiles first
        prof = compute_lag_profiles(prof)
    prof = prof.copy()
    taus = np.sort(prof.tau_frames.unique())
    ms = taus * 1000.0 / FRAME_RATE
    g = prof.groupby("tau_frames")
    half_ms = _theta_half_cycle_frames() * 1000.0 / FRAME_RATE

    def _ms(col):
        if col not in prof.columns:
            empty = pd.Series(np.nan, index=taus)
            return empty, empty
        return g[col].mean().reindex(taus), g[col].sem().reindex(taus)

    def _band(ax, col, color, label, alpha=0.25, lw=2.0, ls="-"):
        m, s = _ms(col)
        if not m.notna().any():
            return
        ax.fill_between(ms, (m - s).values, (m + s).values, color=color, alpha=alpha, lw=0)
        ax.plot(ms, m.values, color=color, lw=lw, ls=ls, label=label)

    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(5.5, 5.5), sharex=True)
    ax0, ax1 = axes
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvspan(-half_ms, half_ms, color="grey", alpha=0.08, lw=0)
        ax.axvline(0, color="k", ls=":", alpha=0.4)
        ax.axhline(0, color="k", ls="--", alpha=0.4)

    if show_subjects:
        for _, sdf in prof.groupby("subject_ID"):
            sdf = sdf.set_index("tau_frames").reindex(taus)
            ax0.plot(ms, sdf.r_dist.values, color=color_dist, alpha=0.15, lw=0.8)
    _band(ax0, "r_dist", color_dist, "shift distance — r_dist(τ)")
    _band(ax0, "r_place", color_place, "shift place — r_place(τ)", alpha=0.2)
    _band(ax0, "r_both_fwd", color_both, "co-shift fwd — r_both_fwd(τ)", alpha=0.12, lw=1.5)
    bb_m, _ = _ms("r_both_back")
    if bb_m.notna().any():
        ax0.plot(ms, bb_m.values, color=color_both, lw=1.0, ls="--", alpha=0.7, label="co-shift back — r_both_back(τ)")
    ax0.set_ylabel("place↔distance\nbias corr  r(τ)")
    ax0.legend(frameon=False, fontsize=7)

    if show_subjects:
        for _, sdf in prof.groupby("subject_ID"):
            sdf = sdf.set_index("tau_frames").reindex(taus)
            ax1.plot(ms, sdf.D.values, color=color_D, alpha=0.15, lw=0.8)
    _band(ax1, "D", color_D, "directional D(τ)")
    ab_m, _ = _ms("asym_both")
    if ab_m.notna().any():
        ax1.plot(ms, ab_m.values, color=color_both, lw=1.5, ls="--", label="co-shift baseline asym_both(τ)")
    ax1.set_ylabel("directional D(τ)\n(+ ⇒ distance leads)")
    ax1.legend(frameon=False, fontsize=7)
    ax1.set_xlabel(f"lag τ (ms)    [+τ ⇒ shifted pool delayed;  shaded = ±½ theta cycle (±{half_ms:.0f} ms)]")
    return axes
