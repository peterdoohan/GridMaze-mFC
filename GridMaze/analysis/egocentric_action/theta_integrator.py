"""
Theta look-ahead along the egocentric action trajectory.

Around each tower entry the population moves along a trajectory that separates upcoming left/right/forward actions.
If mFC activity sweeps ahead within each theta cycle (like hippocampal theta sequences), activity at some theta
phases should look like the phase-averaged trajectory slightly later in time. Per theta phase we fit the deviation
from the phase-averaged activity as a time shift along the trajectory (plus a gain term, so theta-modulated firing on
a ramp is not mistaken for a shift), cross-validated over trials.

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from joblib import Parallel, delayed
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import get_clusters as gc
from GridMaze.analysis.theta_mod import theta_utils as tmu

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "egocentric_action" / "theta_integrator"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

FRAME_RATE = 60  # Hz

# analysis-stages figure: action colours, and the example "ahead" / "behind" theta phases (rad; the phase bins with the
# most future / most past shift across subjects) with their marker and line colours
ACTION_COLORS = {"turn_left": "royalblue", "turn_right": "crimson", "go_forward": "dimgrey"}
EXAMPLE_PHASES = {
    "ahead": {"phase": -3 * np.pi / 4, "label": "−3π/4", "marker_color": "#7CC47A", "line_color": "#3E9A43"},
    "behind": {"phase": np.pi / 4, "label": "π/4", "marker_color": "#E1B000", "line_color": "#B88F00"},
}

# %% Input data


def get_input_data(
    session,
    window=(-2, 1),  # s from tower entry
    time_bin=0.1,  # s
    actions=["turn_left", "turn_right", "go_forward"],
    include_multi_units=True,
):
    """
    Tower-entry aligned spike counts and theta phase occupancy, summed in time bins around each entry.
    Events are frames labelled with an egocentric action during navigation (the frame of entry into the tower where
    the action is made); events whose window runs outside the session are dropped. Windows of nearby events overlap.
    Columns:
        event info: event, trial, action, free (choice degree > 2), tower, heading (arrival direction), time (bin centre, s)
        spike_count (cluster_unique_ID, theta_phase_bin): spikes in the time bin at each theta phase
        occupancy (theta_phase_bin, ""): time spent in each theta phase bin (s)
        time_offset (theta_phase_bin, ""): mean time of each phase bin's samples minus the bin centre (s)
    Returns df [n_events x n_time_bins rows, columns above]
    """
    # load
    navigation_df = session.navigation_df
    spike_counts_df = session.navigation_theta_spike_counts_df.reset_index(drop=True)
    occupancy_df = session.navigation_theta_phase_occupancy_df.reset_index(drop=True)
    assert len(navigation_df) == len(spike_counts_df) == len(occupancy_df)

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

    # sum spike counts, occupancy and occupancy-weighted sample times over the frames in each time bin
    spike_counts = spike_counts_df.to_numpy()
    occupancy = occupancy_df.occupancy.to_numpy()
    frame_times = navigation_df.time.to_numpy()
    sample_times = frame_times[:, None] + np.nan_to_num(occupancy_df.time_offset.to_numpy())  # [n_frames, n_phases]
    binned_counts, binned_occupancy, binned_time = 0, 0, 0
    for j in range(bin_frames):
        frames = frame_idx[:, :, j]
        binned_counts = binned_counts + spike_counts[frames]
        binned_occupancy = binned_occupancy + occupancy[frames]
        binned_time = binned_time + occupancy[frames] * (sample_times[frames] - frame_times[event_frames, None, None])
    bin_centres = window[0] + time_bin * (np.arange(n_time_bins) + 0.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        time_offset = binned_time / binned_occupancy - bin_centres[None, :, None]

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

    # event info
    event_df = navigation_df.iloc[event_frames]
    info_df = pd.DataFrame(
        {
            "event": np.arange(len(event_frames)),
            "trial": event_df.trial.to_numpy(),
            "action": event_df.action.basic.to_numpy(),
            "free": event_df.action.choice_degree.gt(2).to_numpy(),
            "tower": event_df.maze_position.simple.to_numpy(),
            "heading": heading,
        }
    )
    info_df = info_df.loc[info_df.index.repeat(n_time_bins)].reset_index(drop=True)
    info_df["time"] = np.tile(bin_centres, len(event_frames))
    info_df.columns = pd.MultiIndex.from_tuples([(c, "", "") for c in info_df.columns])

    # combine into one df, rows = event x time bin
    n_rows = len(event_frames) * n_time_bins
    phase_bins = occupancy_df.occupancy.columns
    counts_df = pd.DataFrame(binned_counts.reshape(n_rows, -1).astype(np.int16), columns=spike_counts_df.columns)
    occupancy_cols = pd.MultiIndex.from_tuples([("occupancy", p, "") for p in phase_bins])
    offset_cols = pd.MultiIndex.from_tuples([("time_offset", p, "") for p in phase_bins])
    return pd.concat(
        [
            info_df,
            counts_df,
            pd.DataFrame(binned_occupancy.reshape(n_rows, -1), columns=occupancy_cols),
            pd.DataFrame(time_offset.reshape(n_rows, -1), columns=offset_cols),
        ],
        axis=1,
    )


def get_event_data(input_df, n_folds=5, seed=0):
    """
    Reshape get_input_data output into per-event arrays and assign trials to cross-validation folds.
    n_folds: int (trials split at random into n_folds) or "LOTO" (leave one trial out: each trial is its own fold).
    Events get a balancing stratum (tower x arrival heading).
    Returns dict with
        events_df [n_events x (event, trial, action, free, tower, heading, stratum, fold)]
        spike_count [n_events, n_time_bins, n_phases, n_clusters]
        occupancy, time_offset [n_events, n_time_bins, n_phases]
        time_bins, phase_bins, cluster_IDs
    """
    info_cols = ["event", "trial", "action", "free", "tower", "heading"]
    events_df = input_df[info_cols].droplevel([1, 2], axis=1).drop_duplicates("event").reset_index(drop=True)
    time_bins = input_df[("time", "", "")].unique()
    phase_bins = input_df.occupancy.columns.get_level_values(0).to_numpy(float)
    count_cols = input_df.spike_count.columns
    cluster_IDs = count_cols.get_level_values(0).unique().to_numpy()
    n_events, n_times, n_phases, n_clusters = len(events_df), len(time_bins), len(phase_bins), len(cluster_IDs)
    # rows must be event-major, time-minor and count columns cluster-major, phase-minor for the reshapes below
    assert np.array_equal(input_df[("event", "", "")].to_numpy(), np.repeat(events_df.event.to_numpy(), n_times))
    assert count_cols.equals(pd.MultiIndex.from_product([cluster_IDs, count_cols.get_level_values(1).unique()]))
    assert np.allclose(count_cols.get_level_values(1).unique().to_numpy(float), phase_bins)

    # balancing stratum
    events_df["stratum"] = events_df.tower + "_" + events_df.heading

    # assign trials to folds
    trials = events_df.trial.unique()
    if n_folds == "LOTO":
        trial2fold = {trial: i for i, trial in enumerate(trials)}
    else:
        shuffled_trials = np.random.default_rng(seed).permutation(trials)
        trial2fold = {t: i for i, fold in enumerate(np.array_split(shuffled_trials, n_folds)) for t in fold}
    events_df["fold"] = events_df.trial.map(trial2fold)

    # reshape to per-event arrays
    spike_count = input_df.spike_count.to_numpy().reshape(n_events, n_times, n_clusters, n_phases).transpose(0, 1, 3, 2)
    return {
        "events_df": events_df,
        "spike_count": spike_count,
        "occupancy": input_df.occupancy.to_numpy().reshape(n_events, n_times, n_phases),
        "time_offset": input_df.time_offset.to_numpy().reshape(n_events, n_times, n_phases),
        "time_bins": time_bins,
        "phase_bins": phase_bins,
        "cluster_IDs": cluster_IDs,
    }


# %% Training trajectory


def _get_conditions(events_df, split_free_forced=False, actions=["turn_left", "turn_right", "go_forward"]):
    """
    Condition label per event: the action, or action x free/forced if split_free_forced.
    Returns event_conditions [n_events], conditions (list of labels, in trajectory order)
    """
    if split_free_forced:
        event_conditions = (events_df.action + np.where(events_df.free, "_free", "_forced")).to_numpy()
        conditions = [f"{a}_{choice_type}" for choice_type in ["free", "forced"] for a in actions]
    else:
        event_conditions = events_df.action.to_numpy()
        conditions = actions
    return event_conditions, conditions


def get_training_trajectory(
    event_data,
    train_mask,
    split_free_forced=False,
    remove_phase_locking=True,
    min_rate=0.5,  # Hz
    smooth_SD=1,  # time bins
):
    """
    Phase-averaged population trajectory D(t) per condition, and its tangent dD/dt, from the training events.
    Conditions are the actions, pooling free and forced choices, or action x free/forced if split_free_forced.
    Each neuron's rate is divided by sqrt(its mean rate) (so neurons count in units of Poisson noise) and, if
    remove_phase_locking, by its theta phase gain g(phase) (spikes / occupancy per phase, mean 1 over phases), so each
    neuron's own phase preference is not read as a shift. Neurons below min_rate in the training events get scale 0.
    Phase-averaged rate per time bin = scaled spikes / occupancy, both summed over phases and the condition's training
    events, then smoothed over time (smooth_SD) and differentiated (central differences, per s).
    Returns dict with D, dD [n_conditions, n_time_bins, n_clusters], scale [n_phases, n_clusters], conditions
    """
    spike_count, occupancy = event_data["spike_count"], event_data["occupancy"]
    event_conditions, conditions = _get_conditions(event_data["events_df"], split_free_forced)
    time_step = np.diff(event_data["time_bins"]).mean()

    # per neuron scale from training events
    phase_counts = spike_count[train_mask].sum(axis=(0, 1))  # [n_phases, n_clusters]
    phase_occupancy = occupancy[train_mask].sum(axis=(0, 1))  # [n_phases]
    mean_rate = phase_counts.sum(0) / phase_occupancy.sum()
    scale = np.ones_like(phase_counts, dtype=float) / np.sqrt(np.maximum(mean_rate, min_rate))
    if remove_phase_locking:
        phase_gain = (phase_counts + 1) / phase_occupancy[:, None]
        scale = scale / (phase_gain / phase_gain.mean(axis=0))
    scale[:, mean_rate < min_rate] = 0

    # phase-averaged (scaled spikes summed over phases / occupancy summed over phases), smoothed trajectory and tangent
    D = []
    for c in conditions:
        condition_mask = train_mask & (event_conditions == c)
        counts = (spike_count[condition_mask].sum(axis=0) * scale).sum(axis=1)  # [n_time_bins, n_clusters]
        occ = occupancy[condition_mask].sum(axis=(0, 2))  # [n_time_bins]
        D.append(counts / occ[:, None])
    D = gaussian_filter1d(np.stack(D), smooth_SD, axis=1)
    dD = np.gradient(D, time_step, axis=1)
    return {"D": D, "dD": dD, "scale": scale, "conditions": conditions}


# %% Held-out fit


def get_fold_terms(
    event_data,
    test_mask,
    trajectory,
    split_free_forced=False,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
):
    """
    Per condition, time bin and theta phase terms of the theta shift + gain model for one held-out fold (summed into
    the normal equations by get_fold_normal_equations). Model per condition, time bin t and theta phase k:
    y(t, k) = tau_k dD/dt(t) + gamma_k D(t), parameters [tau_k (s), gamma_k] per phase.
    y = held-out scaled rate at each phase minus its phase mean, minus the sampling-time correction (time_offset x the
    held-out reference slope). Time bins inside fit_window are weighted by held-out occupancy (inverse Poisson
    variance) if weighted. The regressor products pair the training regressors (dD, D) with the held-out fold's own
    unsmoothed reference, so noise in the training trajectory does not bias the estimate toward 0.
    Conditions without held-out events have zero weight.
    Returns dict with
        y [n_conditions, n_time_bins, n_phases, n_clusters]
        cell_weight [n_conditions, n_time_bins, n_phases]
        projections [n_conditions, 2, n_time_bins, n_phases]: y . dD, y . D (summed over clusters)
        regressor_products [n_conditions, 2, 2, n_time_bins]: [[dD . ref slope, dD . ref], [D . ref slope, D . ref]]
        reference_slope [n_conditions, n_time_bins, n_clusters]: held-out phase-averaged slope
    """
    events_df = event_data["events_df"]
    event_conditions, conditions = _get_conditions(events_df, split_free_forced)
    choice_type = np.where(events_df.free, "free", "forced")
    test_mask = test_mask & np.isin(choice_type, test_choice_types)
    time_bins, scale = event_data["time_bins"], trajectory["scale"]
    time_step = np.diff(time_bins).mean()
    in_window = (time_bins >= fit_window[0]) & (time_bins < fit_window[1])
    n_times, n_phases, n_clusters = event_data["spike_count"].shape[1:]

    terms = {
        "y": np.zeros((len(conditions), n_times, n_phases, n_clusters)),
        "cell_weight": np.zeros((len(conditions), n_times, n_phases)),
        "projections": np.zeros((len(conditions), 2, n_times, n_phases)),
        "regressor_products": np.zeros((len(conditions), 2, 2, n_times)),
        "reference_slope": np.zeros((len(conditions), n_times, n_clusters)),
    }
    for i, c in enumerate(conditions):
        condition_mask = test_mask & (event_conditions == c)
        if not condition_mask.any():
            continue
        # held-out sums over events
        counts = event_data["spike_count"][condition_mask].sum(axis=0) * scale  # [n_time_bins, n_phases, n_clusters]
        occ = event_data["occupancy"][condition_mask].sum(axis=0)  # [n_time_bins, n_phases]
        occ_time = (event_data["occupancy"] * np.nan_to_num(event_data["time_offset"]))[condition_mask].sum(axis=0)
        good = occ > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            rates = np.where(good[:, :, None], counts / occ[:, :, None], 0)
            sample_offset = np.where(good, occ_time / occ, 0)
            reference = counts.sum(axis=1) / occ.sum(axis=1)[:, None]  # held-out phase average [n_times, n_clusters]
        reference_slope = np.gradient(reference, time_step, axis=0)

        # phase-centred deviations minus the sampling-time correction
        n_good = np.maximum(good.sum(axis=1, keepdims=True), 1)
        rates = np.where(good[:, :, None], rates - rates.sum(axis=1, keepdims=True) / n_good[:, :, None], 0)
        sample_offset = np.where(good, sample_offset - sample_offset.sum(axis=1, keepdims=True) / n_good, 0)
        y = rates - sample_offset[:, :, None] * reference_slope[:, None, :]  # [n_time_bins, n_phases, n_clusters]

        # cell weights, projections onto the training regressors and instrumental-variable products
        D, dD = trajectory["D"][i], trajectory["dD"][i]  # [n_time_bins, n_clusters]
        terms["y"][i] = y
        terms["cell_weight"][i] = np.where(good & in_window[:, None], occ if weighted else 1, 0)
        terms["projections"][i] = np.stack([np.einsum("tkn,tn->tk", y, dD), np.einsum("tkn,tn->tk", y, D)])
        terms["regressor_products"][i] = np.array(
            [[(r * own_reference).sum(axis=1) for own_reference in [reference_slope, reference]] for r in [dD, D]]
        )
        terms["reference_slope"][i] = reference_slope
    return terms


def get_fold_normal_equations(
    event_data,
    test_mask,
    trajectory,
    split_free_forced=False,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
):
    """
    Normal equations (b, G) of the theta shift + gain model (see get_fold_terms), fit separately at each theta phase,
    for one held-out fold: the cell-weighted terms summed over conditions and time bins.
    Returns b [n_phases, 2], G [n_phases, 2, 2]
    """
    terms = get_fold_terms(event_data, test_mask, trajectory, split_free_forced, test_choice_types, fit_window, weighted)
    b = np.einsum("ctk,cjtk->kj", terms["cell_weight"], terms["projections"])
    G = np.einsum("ctk,cjlt->kjl", terms["cell_weight"], terms["regressor_products"])
    return b, G


def get_session_normal_equations(
    event_data,
    split_free_forced=False,
    remove_phase_locking=True,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
):
    """
    Cross-validated normal equations for one session: for each fold, the training trajectory from the other folds
    (get_training_trajectory) and the held-out fit (get_fold_normal_equations), summed over folds.
    Folds come from events_df.fold (get_event_data n_folds).
    Returns b [n_phases, 2], G [n_phases, 2, 2]
    """
    folds = event_data["events_df"].fold.to_numpy()
    b, G = 0, 0
    for fold in np.unique(folds):
        trajectory = get_training_trajectory(event_data, folds != fold, split_free_forced, remove_phase_locking)
        fold_b, fold_G = get_fold_normal_equations(
            event_data, folds == fold, trajectory, split_free_forced, test_choice_types, fit_window, weighted
        )
        b, G = b + fold_b, G + fold_G
    return b, G


# %% Across sessions


def get_normal_equations_df(
    maze_names=["maze_1", "maze_2"],
    days_on_maze="late",
    n_folds=5,
    split_free_forced=False,
    remove_phase_locking=True,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
    n_jobs=8,
    save=False,
    verbose=True,
):
    """
    Populate (or load cached) cross-validated per-phase normal equations for every session (see
    get_session_normal_equations for the fit settings). Each combination of settings is cached in its own file, named
    by all of them.
    Returns df [n_sessions x n_phases rows, (subject_ID, maze_name, day_on_maze, n_events, n_clusters, theta_phase,
    b0, b1, G00, G01, G10, G11)], parameter order [tau, gamma]
    """

    def _process_session(session, n_folds, fit_kwargs):
        try:
            event_data = get_event_data(get_input_data(session), n_folds=n_folds)
            b, G = get_session_normal_equations(event_data, **fit_kwargs)
        except Exception as e:
            print(f"Failed to process session {session.name}: {e}")
            return None
        return pd.DataFrame(
            {
                "subject_ID": session.subject_ID,
                "maze_name": session.maze_name,
                "day_on_maze": session.day_on_maze,
                "n_events": len(event_data["events_df"]),
                "n_clusters": len(event_data["cluster_IDs"]),
                "theta_phase": event_data["phase_bins"],
                **{f"b{i}": b[:, i] for i in range(2)},
                **{f"G{i}{j}": G[:, i, j] for i in range(2) for j in range(2)},
            }
        )

    fit_kwargs = {
        "split_free_forced": split_free_forced,
        "remove_phase_locking": remove_phase_locking,
        "test_choice_types": test_choice_types,
        "fit_window": fit_window,
        "weighted": weighted,
    }
    settings = {"maze_names": maze_names, "days_on_maze": days_on_maze, "n_folds": n_folds, **fit_kwargs}
    label = "_".join(f"{k}-{'+'.join(map(str, v)) if isinstance(v, (list, tuple)) else v}" for k, v in settings.items())
    save_path = RESULTS_DIR / f"phase_normal_equations_{label}.parquet"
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
                with_data=[
                    "navigation_df",
                    "navigation_theta_spike_counts_df",
                    "navigation_theta_phase_occupancy_df",
                    "cluster_metrics",
                ],
                must_have_data=True,
            )
            rows += Parallel(n_jobs=n_jobs)(delayed(_process_session)(s, n_folds, fit_kwargs) for s in sessions)
    normal_equations_df = pd.concat([r for r in rows if r is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        normal_equations_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}")
    return normal_equations_df


def get_subject_shift_df(normal_equations_df):
    """
    Per subject and theta phase: sum the sessions' normal equations and solve for the shift tau (ms) and gain gamma.
    Sign convention matches the decoders (theta_mod): +ve tau = past (behind the phase-averaged trajectory), -ve tau =
    future (ahead), so the model's shift (+ve = ahead) is negated.
    Returns df [n_subjects x n_phases rows, (subject_ID, theta_phase, n_sessions, tau, gamma)]
    """
    b_cols, G_cols = ["b0", "b1"], ["G00", "G01", "G10", "G11"]
    summed_df = normal_equations_df.groupby(["subject_ID", "theta_phase"])[b_cols + G_cols].sum()
    b = summed_df[b_cols].to_numpy()  # [n_rows, 2]
    G = summed_df[G_cols].to_numpy().reshape(-1, 2, 2)
    tau, gamma = np.linalg.solve(G, b[:, :, None])[:, :, 0].T
    subject_shift_df = summed_df.index.to_frame(index=False)
    subject_shift_df["n_sessions"] = normal_equations_df.groupby(["subject_ID", "theta_phase"]).size().to_numpy()
    subject_shift_df["tau"] = -tau * 1e3  # +ve = past, as in the decoders
    subject_shift_df["gamma"] = gamma
    return subject_shift_df


def print_shift_stats(subject_shift_df, phase=-2.0):
    """
    Across subjects, from a sinusoid fit to each subject's tau over phases (theta_utils.fit_sinusoid): tau at the chosen
    phase (rad; one-sided t-test < 0, i.e. ahead/future) and the most future phase of the mean fit. The test of sinusoidal modulation itself is printed
    by plot_theta_shift (theta_utils.test_theta_modulation).
    """
    tau_df = subject_shift_df.pivot(index="subject_ID", columns="theta_phase", values="tau")
    phases = tau_df.columns.to_numpy(float)
    fits = pd.DataFrame([tmu.fit_sinusoid(phases, tau, fit_constant=True) for tau in tau_df.to_numpy()])
    tau_at_phase = (fits.alpha * np.sin(phase) + fits.beta * np.cos(phase) + fits.C).to_numpy()
    n = len(tau_at_phase)
    t = stats.ttest_1samp(tau_at_phase, 0, alternative="less")
    mean_fit = tmu.fit_sinusoid(phases, tau_df.mean().to_numpy(), fit_constant=True)
    print(f"tau at phase {phase}: {tau_at_phase.mean():.1f} ± {stats.sem(tau_at_phase):.1f} ms (mean ± SEM, ", end="")
    print(f"n = {n} subjects), t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.4f} (one-sided)")
    future_phase = (-np.pi / 2 - mean_fit["phi"] + np.pi) % (2 * np.pi) - np.pi  # A sin(phase + phi) is min at -pi/2 - phi
    print(f"mean shift amplitude: {mean_fit['A']:.1f} ms, most future (ahead) at phase {future_phase:.2f} rad")


# %% Analysis-stages figure data


def get_example_session_data(
    subject_ID="m2",
    maze_name="maze_1",
    day_on_maze=8,
    n_folds=5,
    remove_phase_locking=True,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
):
    """
    Example session for the analysis-stages figure (panels A, B). The default session was chosen from the sessions
    ranked by the amplitude of a sinusoid fit to its tau over phase x closeness of the fit's peak to -2 rad x the
    fit's R^2 (17 ms, -2.25 rad, R^2 0.83).
    Returns dict with
        D [n_actions, n_time_bins, n_clusters]: phase-averaged trajectory from all events (get_training_trajectory)
        decision_tau [n_phases]: cross-validated shift (s, + = ahead) along the decision component of the trajectory,
            i.e. each action's tangent minus the mean tangent over actions (and likewise for the held-out reference),
            from the held-out terms of get_fold_terms summed over folds, actions and time bins
        time_bins, phase_bins, conditions, n_events, n_clusters
    """
    session = gs.get_maze_sessions(
        subject_IDs=[subject_ID],
        maze_names=[maze_name],
        days_on_maze=[day_on_maze],
        with_data=[
            "navigation_df",
            "navigation_theta_spike_counts_df",
            "navigation_theta_phase_occupancy_df",
            "cluster_metrics",
        ],
    )
    event_data = get_event_data(get_input_data(session), n_folds=n_folds)
    folds = event_data["events_df"].fold.to_numpy()
    numerator, denominator = 0, 0
    for fold in np.unique(folds):
        trajectory = get_training_trajectory(event_data, folds != fold, False, remove_phase_locking)
        terms = get_fold_terms(event_data, folds == fold, trajectory, False, test_choice_types, fit_window, weighted)
        decision_tangent = trajectory["dD"] - trajectory["dD"].mean(axis=0)  # [n_actions, n_time_bins, n_clusters]
        decision_reference = terms["reference_slope"] - terms["reference_slope"].mean(axis=0)
        numerator = numerator + np.einsum("ctk,ctkn,ctn->k", terms["cell_weight"], terms["y"], decision_tangent)
        denominator = denominator + np.einsum(
            "ctk,ct->k", terms["cell_weight"], (decision_tangent * decision_reference).sum(axis=2)
        )
    all_events = np.ones(len(folds), dtype=bool)
    trajectory = get_training_trajectory(event_data, all_events, False, remove_phase_locking)
    return {
        "D": trajectory["D"],
        "decision_tau": numerator / denominator,
        "time_bins": event_data["time_bins"],
        "phase_bins": event_data["phase_bins"],
        "conditions": trajectory["conditions"],
        "n_events": len(event_data["events_df"]),
        "n_clusters": len(event_data["cluster_IDs"]),
    }


def get_fit_points_df(
    subject_ID="m2",
    maze_names=["maze_1", "maze_2"],
    days_on_maze="late",
    n_folds=5,
    remove_phase_locking=True,
    test_choice_types=["free", "forced"],
    fit_window=(-1.2, 0),  # s from tower entry
    weighted=True,
    n_jobs=8,
    save=False,
    verbose=True,
):
    """
    Populate (or load cached) the held-out points behind one subject's per-phase shift fit (panel C of the
    analysis-stages figure): per session, theta phase, action and time bin in the fit window, summed over folds,
    W = cell weight, X = W x speed term (dD . held-out reference slope), Y = W x deviation along the trajectory (y . dD)
    (see get_fold_terms). X / W against Y / W has slope ~ the shift tau at that phase.
    Returns df [points x (subject_ID, maze_name, day_on_maze, theta_phase, action, time_bin, W, X, Y)]
    """

    def _process_session(session, n_folds, fit_kwargs):
        try:
            event_data = get_event_data(get_input_data(session), n_folds=n_folds)
        except Exception as e:
            print(f"Failed to process session {session.name}: {e}")
            return None
        folds = event_data["events_df"].fold.to_numpy()
        W, X, Y = 0, 0, 0
        for fold in np.unique(folds):
            trajectory = get_training_trajectory(event_data, folds != fold, False, fit_kwargs["remove_phase_locking"])
            terms = get_fold_terms(
                event_data,
                folds == fold,
                trajectory,
                False,
                fit_kwargs["test_choice_types"],
                fit_kwargs["fit_window"],
                fit_kwargs["weighted"],
            )
            W = W + terms["cell_weight"]  # [n_actions, n_time_bins, n_phases]
            X = X + terms["cell_weight"] * terms["regressor_products"][:, 0, 0][:, :, None]
            Y = Y + terms["cell_weight"] * terms["projections"][:, 0]
        a, t, k = np.nonzero(W > 0)
        return pd.DataFrame(
            {
                "subject_ID": session.subject_ID,
                "maze_name": session.maze_name,
                "day_on_maze": session.day_on_maze,
                "theta_phase": event_data["phase_bins"][k],
                "action": np.array(trajectory["conditions"])[a],
                "time_bin": event_data["time_bins"][t],
                "W": W[a, t, k],
                "X": X[a, t, k],
                "Y": Y[a, t, k],
            }
        )

    fit_kwargs = {
        "remove_phase_locking": remove_phase_locking,
        "test_choice_types": test_choice_types,
        "fit_window": fit_window,
        "weighted": weighted,
    }
    settings = {"maze_names": maze_names, "days_on_maze": days_on_maze, "n_folds": n_folds, **fit_kwargs}
    label = "_".join(f"{k}-{'+'.join(map(str, v)) if isinstance(v, (list, tuple)) else v}" for k, v in settings.items())
    save_path = RESULTS_DIR / f"fit_points_{subject_ID}_{label}.parquet"
    if save_path.exists() and not save:
        if verbose:
            print(f"Loading cached results from {save_path}")
        return pd.read_parquet(save_path)

    rows = []
    for maze_name in maze_names:
        if verbose:
            print(f"Loading sessions for {subject_ID} - {maze_name}")
        sessions = gs.get_maze_sessions(
            subject_IDs=[subject_ID],
            maze_names=[maze_name],
            days_on_maze=days_on_maze,
            with_data=[
                "navigation_df",
                "navigation_theta_spike_counts_df",
                "navigation_theta_phase_occupancy_df",
                "cluster_metrics",
            ],
            must_have_data=True,
        )
        rows += Parallel(n_jobs=n_jobs)(delayed(_process_session)(s, n_folds, fit_kwargs) for s in sessions)
    fit_points_df = pd.concat([r for r in rows if r is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fit_points_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}")
    return fit_points_df


# %% Plotting


def plot_theta_shift(subject_shift_df, variable="tau", color="darkgreen", label=None, print_stats=True, ax=None):
    """
    Per-phase shift (variable="tau", ms) or gain ("gamma"): mean ± SEM across subjects with a sinusoid fit to the
    mean (theta_utils.plot_decoding_bias).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2, 2))
    tmu.plot_decoding_bias(
        subject_shift_df.pivot(index="subject_ID", columns="theta_phase", values=variable),
        color=color,
        label=label,
        ylabel={"tau": "time shift (ms)\n(+ past, − future)", "gamma": "gain"}[variable],
        print_stats=print_stats,
        ax=ax,
    )
    return ax


# %% Plotting: analysis stages


def _smooth_upsample(X, time_bins, total_SD=2, upsample=10):
    """
    Display only: linear interpolation of X [n, n_time_bins, ...] onto a grid `upsample` x finer in time, then a
    Gaussian on the fine grid bringing the total smoothing to total_SD time bins (D already carries SD 1 bin), so the
    lines are smooth without spline overshoot. Returns X_fine [n, n_fine, ...], fine_times [n_fine]
    """
    fine_times = np.linspace(time_bins[0], time_bins[-1], (len(time_bins) - 1) * upsample + 1)
    X_fine = interp1d(time_bins, X, axis=1)(fine_times)
    return gaussian_filter1d(X_fine, np.sqrt(total_SD**2 - 1) * upsample, axis=1, mode="nearest"), fine_times


def _time_shaded_line(ax, xy, times, color, lw=1.5, zorder=2):
    """
    Line [n_points, 2 or 3] whose colour runs from pale (early) to `color` (late). In 3D, segments further from the
    viewer are drawn slightly thinner and paler.
    """
    segments = np.stack([xy[:-1], xy[1:]], axis=1)
    frac = 0.2 + 0.8 * (times[:-1] - times.min()) / np.ptp(times)
    colors = (1 - frac[:, None]) + frac[:, None] * np.array(to_rgb(color))
    widths = np.full(len(segments), lw)
    if xy.shape[1] == 3:
        _, _, depth = proj3d.proj_transform(*segments.mean(axis=1).T, ax.get_proj())
        far = (depth - depth.min()) / max(np.ptp(depth), 1e-12)
        colors = (1 - 0.3 * far[:, None]) * colors + 0.3 * far[:, None]
        widths = lw * (1 - 0.3 * far)
    collection = LineCollection if xy.shape[1] == 2 else Line3DCollection
    ax.add_collection(collection(segments, colors=colors, linewidths=widths, zorder=zorder, capstyle="round"))


def _project(ax, P):
    """3D points [..., 3] -> the 3D axes' projected 2D coordinates [..., 2] (the space of ax.transData)."""
    x, y, _ = proj3d.proj_transform(P[..., 0].ravel(), P[..., 1].ravel(), P[..., 2].ravel(), ax.get_proj())
    return np.stack([x, y], -1).reshape(P.shape[:-1] + (2,))


def _draw_theta_key(ax, bounds, title="theta phase (LFP)"):
    """Small theta-cycle key in axes-fraction bounds: one LFP cosine cycle with the ahead / behind example phases."""
    key = ax.inset_axes(bounds)
    phase = np.linspace(-np.pi, np.pi, 100)
    key.plot(phase, np.cos(phase), color="0.5", lw=0.8)
    for example in EXAMPLE_PHASES.values():
        key.plot(example["phase"], np.cos(example["phase"]), "o", color=example["marker_color"], ms=4, mec="0.25",
                 mew=0.4)
    key.set_xlim(-np.pi * 1.08, np.pi * 1.08), key.set_ylim(-1.5, 1.6)
    key.set_xticks([-np.pi, 0, np.pi]), key.set_xticklabels(["−π", "0", "π"], fontsize=5)
    key.tick_params(length=1.5, pad=1, width=0.4)
    key.set_yticks([])
    key.spines[["top", "right", "left"]].set_visible(False)
    key.spines["bottom"].set_linewidth(0.4)
    key.set_title(title, fontsize=5, pad=1, color="0.35")
    key.patch.set_alpha(0)


def plot_trajectories(
    session_data,
    time_range=(-1.4, 0.2),  # s, shown (start where the actions are closest together)
    fit_window=(-1.2, 0),  # s, highlighted
    view={"elev": 25, "azim": -20, "roll": -80},  # looking along PC1 from the start side: trajectories recede
    pc_signs=[1, 1, -1],  # arbitrary, set for the view
    focal_length=0.4,  # perspective, so distance along PC1 reads as depth
    zoom=1.3,
    label_positions={"turn_left": (0.0, (-5, 0)), "turn_right": (0.2, (6, -3)), "go_forward": (0.2, (-4, 6))},
    ax=None,
):
    """
    Panel A: phase-averaged trajectory per action (get_example_session_data) in 3D, in the top 3 PCs of the full
    trajectories (all time bins, so the left / right divergence around and after tower entry sets the PCs), shown over
    time_range. Display smoothed and upsampled (_smooth_upsample). Grey underlay = fit window. Short arrows in the
    corner = projected PC directions. label_positions: action -> (time (s) to label at, offset (points)).
    """
    if ax is None:
        f = plt.figure(figsize=(2.2, 2.2))
        ax = f.add_subplot(projection="3d")
    D, times = _smooth_upsample(session_data["D"], session_data["time_bins"])
    flat = D.reshape(-1, D.shape[-1])
    Vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)[2][:3]
    pcs = ((flat - flat.mean(axis=0)) @ Vt.T).reshape(D.shape[0], D.shape[1], 3) * np.array(pc_signs)
    shown = (times >= time_range[0] - 1e-9) & (times <= time_range[1] + 1e-9)
    pcs, times = pcs[:, shown], times[shown]

    # equal-aspect box at the view, axes hidden
    lo, hi = pcs.reshape(-1, 3).min(axis=0), pcs.reshape(-1, 3).max(axis=0)
    lo, hi = lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)
    ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=zoom)
    ax.view_init(**view)
    ax.set_proj_type("persp", focal_length=focal_length)
    ax.set_axis_off()

    # short PC arrows in the bottom-left corner (2D overlay, so the 3D box cannot clip them), along each PC's projection
    centre = (lo + hi) / 2
    to_axes = ax.transData + ax.transAxes.inverted()
    arms = to_axes.transform(_project(ax, centre + np.diag(hi - lo) / 2)) - to_axes.transform(_project(ax, centre[None]))
    arms = 0.1 * arms / np.linalg.norm(arms, axis=1).max()
    origin = np.array([0.1, 0.08])
    for arm, label in zip(arms, ["PC1", "PC2", "PC3"]):
        ax.annotate("", xy=origin + arm, xytext=origin, xycoords="axes fraction", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text2D(*(origin + arm + 0.045 * arm / max(np.linalg.norm(arm), 1e-9)), label, transform=ax.transAxes,
                  fontsize=5, color="0.4", ha="center", va="center")

    in_window = (times >= fit_window[0]) & (times <= fit_window[1])
    for c, action in enumerate(session_data["conditions"]):
        xyz = pcs[c]
        ax.plot(*xyz[in_window].T, color="0.55", lw=5, alpha=0.25, solid_capstyle="round", zorder=1)
        _time_shaded_line(ax, xyz, times, ACTION_COLORS[action])
        for j in [30, 110]:  # direction arrowheads
            a, b = _project(ax, xyz[[j, j + 3]])
            ax.annotate("", xy=b, xytext=a,
                        arrowprops=dict(arrowstyle="-|>", color=ACTION_COLORS[action], lw=0, mutation_scale=7))
        ax.plot(*xyz[np.argmin(np.abs(times))], "o", color="k", ms=3.5, zorder=4)
        ax.plot(*xyz[0], "o", mfc="white", mec=ACTION_COLORS[action], mew=1.1, ms=4.2, zorder=4)
        label_time, offset = label_positions[action]
        ax.annotate(action.split("_")[-1], _project(ax, xyz[np.argmin(np.abs(times - label_time))]), xytext=offset,
                    textcoords="offset points", color=ACTION_COLORS[action], fontsize=6.5, fontweight="bold",
                    va="center", ha="left" if offset[0] >= 0 else "right", annotation_clip=False)
    ax.plot([], [], "o", mfc="white", mec="k", ms=4.2, label=f"start ({time_range[0]:g} s)".replace("-", "−"))
    ax.plot([], [], "o", color="k", ms=3.5, label="tower entry (0 s)")
    ax.plot([], [], color="0.55", lw=5, alpha=0.25, label="fit window")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.12, -0.06), handlelength=1.1, handletextpad=0.4,
              labelspacing=0.3, fontsize=5.5)
    return ax


def plot_decision_axis(
    session_data,
    time_range=(-1.2, 0),  # s, shown and used for the PCs
    inset_time=-0.4,  # s
    zoom=5,  # true magnification of the insets (shift drawn at its real size)
    inset_bounds={"turn_left": [0.0, 0.57, 0.27, 0.3], "turn_right": [0.73, 0.1, 0.27, 0.3]},  # axes fraction
    inset_edges={"turn_left": (0.75, 0), "turn_right": (0.25, 1)},  # connector end on each inset (inset fraction)
    ax=None,
):
    """
    Panel B: decision-axis paths (each turn's trajectory minus the mean over all three actions) for left and right in
    2D, the top 2 uncentred PCs of the shown paths (origin = the action mean), rotated so the left turn swings left and
    the right turn right (the plane is scale-free). Display smoothed and upsampled as A. One inset per turn at a true
    `zoom` x magnification around inset_time: the phase-averaged position (open dot) and the position at t + tau_k
    for the ahead / behind example phases, tau_k = session_data["decision_tau"] (+ = later along the path).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2.2, 2.2))
    D, conditions = session_data["D"], session_data["conditions"]
    turns = ["turn_left", "turn_right"]
    decision_paths = (D - D.mean(axis=0))[[conditions.index(a) for a in turns]]
    paths, times_all = _smooth_upsample(decision_paths, session_data["time_bins"])
    shown = (times_all >= time_range[0] - 1e-9) & (times_all <= time_range[1] + 1e-9)
    Vt = np.linalg.svd(paths[:, shown].reshape(-1, paths.shape[-1]), full_matrices=False)[2][:2]
    pcs_all = paths @ Vt.T  # [2, n_fine, 2], all times (inset positions may run past the shown range)
    ends = pcs_all[:, shown][:, -1]
    angle = -np.arctan2(*(ends[1] - ends[0])[::-1])
    pcs_all = pcs_all @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]).T
    pcs, times = pcs_all[:, shown], times_all[shown]
    taus = {
        name: session_data["decision_tau"][np.argmin(np.abs(session_data["phase_bins"] - example["phase"]))]
        for name, example in EXAMPLE_PHASES.items()
    }

    ax.plot(0, 0, "+", color="0.4", ms=6, mew=1, zorder=3)
    ax.annotate("action mean", (0, 0), xytext=(0, 7), textcoords="offset points", fontsize=5.5, color="0.4",
                ha="center", va="center")
    for c, action in enumerate(turns):
        xy = pcs[c]
        _time_shaded_line(ax, xy, times, ACTION_COLORS[action])
        for j in [60, 100]:
            ax.annotate("", xy=xy[j + 3], xytext=xy[j],
                        arrowprops=dict(arrowstyle="-|>", color=ACTION_COLORS[action], lw=0, mutation_scale=7))
        ax.plot(*xy[0], "o", mfc="white", mec=ACTION_COLORS[action], mew=1, ms=3.8, zorder=4)
        ax.plot(*xy[-1], "o", color="k", ms=3.2, zorder=4)
        ax.annotate(action.split("_")[-1], xy[-1], xytext=(13 if c else -13, 0), textcoords="offset points",
                    color=ACTION_COLORS[action], fontsize=6.5, fontweight="bold", va="center", ha="center")
    # limits symmetric about the action mean (room at the sides for the insets), equal data aspect
    half = np.abs(pcs).reshape(-1, 2).max(axis=0) * np.array([1.5, 1.1])
    box = ax.get_position()
    box_ratio = (box.height * ax.figure.get_figheight()) / (box.width * ax.figure.get_figwidth())
    half = np.maximum(half, [half[1] / box_ratio, half[0] * box_ratio])
    ax.set_xlim(-half[0], half[0]), ax.set_ylim(-half[1], half[1])
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[:].set_visible(False)
    # scale-free axis cross in the bottom-left corner
    arrow = dict(arrowstyle="-|>,head_width=0.15,head_length=0.3", color="0.45", lw=0.7, shrinkA=0, shrinkB=0)
    origin, length = np.array([0.06, 0.06]), 0.13
    ax.annotate("", xy=origin + [length * box_ratio, 0], xytext=origin, xycoords="axes fraction", arrowprops=arrow)
    ax.annotate("", xy=origin + [0, length], xytext=origin, xycoords="axes fraction", arrowprops=arrow)
    ax.text(*(origin + [0, -0.02]), "decision PC1", transform=ax.transAxes, fontsize=5, color="0.4", va="top")
    ax.text(*(origin + [-0.02, 0]), "decision PC2", transform=ax.transAxes, fontsize=5, color="0.4", rotation=90,
            ha="right", va="bottom")

    # insets at a true zoom x magnification
    ax.figure.canvas.draw()  # fix the main axes' scale before sizing the insets
    pixels_per_unit = ax.transData.transform([[1, 0]])[0, 0] - ax.transData.transform([[0, 0]])[0, 0]
    for c, action in enumerate(turns):
        bounds = inset_bounds[action]
        position = lambda t: np.array([np.interp(t, times_all, pcs_all[c, :, d]) for d in range(2)])
        centre = position(inset_time)
        view_centre = (position(inset_time + taus["ahead"]) + position(inset_time + taus["behind"])) / 2
        ax.plot(*centre, "o", mfc="white", mec="k", mew=0.7, ms=3, zorder=5)
        inset = ax.inset_axes(bounds)
        near = np.abs(times_all - inset_time) < 0.3
        _time_shaded_line(inset, pcs_all[c, near], times_all[near], ACTION_COLORS[action], lw=2.4, zorder=1)
        for name, example in EXAMPLE_PHASES.items():
            p = position(inset_time + taus[name])
            inset.plot(*p, "o", color=example["marker_color"], mec="0.25", mew=0.5, ms=5, zorder=5)
            if c == 0:  # label the dots once
                inset.annotate(name, p, xytext=(-5, 0) if name == "ahead" else (5, 0), textcoords="offset points",
                               color=example["line_color"], fontsize=5.5, fontweight="bold",
                               ha="right" if name == "ahead" else "left", va="center")
        inset.plot(*centre, "o", mfc="white", mec="k", mew=0.8, ms=5, zorder=4)
        half_w = bounds[2] * ax.bbox.width / (zoom * pixels_per_unit) / 2
        half_h = bounds[3] * ax.bbox.height / (zoom * pixels_per_unit) / 2
        inset.set_xlim(view_centre[0] - half_w, view_centre[0] + half_w)
        inset.set_ylim(view_centre[1] - half_h, view_centre[1] + half_h)
        inset.set_xticks([]), inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color("0.6"), spine.set_linewidth(0.6)
        inset.text(0, 1.02, f"×{zoom}", transform=inset.transAxes, fontsize=5, va="bottom", color="0.35")
        ax.figure.add_artist(ConnectionPatch(xyA=centre, coordsA=ax.transData, xyB=inset_edges[action],
                                             coordsB=inset.transAxes, color="0.5", lw=0.5, ls="--", zorder=5))
        inset.set_zorder(6)
    _draw_theta_key(ax, (0.76, 0.8, 0.22, 0.12), title="theta phase")
    return ax


def plot_fit_example(fit_points_df, subject_shift_df, n_bins=7, ax=None):
    """
    Panel C: how tau is fit at one theta phase, for the ahead and behind example phases, from one subject's held-out
    points (get_fit_points_df, sessions pooled): occupancy-weighted means +- SEM of X / W and Y / W in n_bins quantile
    bins of X / W, and a line through 0 with slope = that subject's fitted shift (subject_shift_df, decoder sign flipped back so
    that + = ahead = positive slope). Both axes divided by the 99th percentile of |X / W| (slopes unchanged).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(2.2, 2.2))
    subject_ID = fit_points_df.subject_ID.iloc[0]
    phases = np.sort(fit_points_df.theta_phase.unique())
    points = {}
    for name, example in EXAMPLE_PHASES.items():
        phase_df = fit_points_df[fit_points_df.theta_phase == phases[np.argmin(np.abs(phases - example["phase"]))]]
        points[name] = pd.DataFrame({"x": phase_df.X / phase_df.W, "y": phase_df.Y / phase_df.W, "w": phase_df.W})
    scale = np.quantile(np.concatenate([p.x.abs() for p in points.values()]), 0.99)
    subject_tau = subject_shift_df[subject_shift_df.subject_ID == subject_ID].set_index("theta_phase").tau
    ax.axhline(0, color="k", ls="--", alpha=0.5, lw=0.8)
    x_line = np.array([0, 1.02])
    y_range = []
    for name, example in EXAMPLE_PHASES.items():
        p = points[name] / [scale, scale, 1]
        edges = np.quantile(p.x, np.linspace(0, 1, n_bins + 1))
        bin_idx = np.clip(np.digitize(p.x, edges[1:-1]), 0, n_bins - 1)
        means = []
        for j in range(n_bins):
            bin_df = p[bin_idx == j]
            w = bin_df.w / bin_df.w.sum()
            mean_x, mean_y = (w * bin_df.x).sum(), (w * bin_df.y).sum()
            means.append([mean_x, mean_y, np.sqrt((w * (bin_df.y - mean_y) ** 2).sum() / len(bin_df)),
                          np.sqrt((w * (bin_df.x - mean_x) ** 2).sum() / len(bin_df))])
        means = np.array(means)  # [n_bins, (x, y, y SEM, x SEM)]
        ax.errorbar(means[:, 0], means[:, 1], yerr=means[:, 2], xerr=means[:, 3], fmt="o",
                    color=example["marker_color"], ms=2.5, elinewidth=0.8, capsize=0, zorder=5)
        slope = -subject_tau.iloc[np.argmin(np.abs(subject_tau.index - example["phase"]))] / 1e3  # s, + = ahead
        ax.plot(x_line, slope * x_line, color=example["line_color"], lw=1.3, zorder=4)
        ax.annotate(f"{name} ({example['label']})", (x_line[-1], slope * x_line[-1]), xytext=(0, 3 if slope > 0 else -3),
                    textcoords="offset points", ha="right", va="bottom" if slope > 0 else "top",
                    color=example["line_color"], fontsize=5.5, fontweight="bold", annotation_clip=False)
        y_range += [(means[:, 1] - means[:, 2]).min(), (means[:, 1] + means[:, 2]).max(), slope * x_line[-1]]
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(min(np.min(y_range), 0) * 1.25, max(np.max(y_range), 0) * 1.3)
    _draw_theta_key(ax, (0.05, 0.78, 0.3, 0.17))
    ax.set_xticks([0]), ax.set_yticks([0])
    ax.set_xlabel("speed along trajectory (a.u.)")
    ax.set_ylabel("activity deviation\nalong trajectory (a.u.)")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_analysis_stages(session_data, fit_points_df, subject_shift_df, fontsize=6):
    """
    2 x 2 figure explaining the analysis: A phase-averaged trajectories (plot_trajectories), B decision axis at the
    ahead / behind theta phases (plot_decision_axis), C how tau is fit at one phase (plot_fit_example), D tau across
    theta phases, mean +- SEM across subjects with sinusoid fit (plot_theta_shift; + = past, - = future).
    Returns the figure.
    """
    with plt.rc_context({"font.size": fontsize, "axes.titlesize": fontsize + 0.5, "axes.labelsize": fontsize,
                         "xtick.labelsize": fontsize - 0.5, "ytick.labelsize": fontsize - 0.5,
                         "legend.fontsize": fontsize - 0.5, "axes.linewidth": 0.6}):
        f = plt.figure(figsize=(4.4, 3.9))
        grid = f.add_gridspec(2, 2, height_ratios=[1.2, 0.8], left=0.1, right=0.97, bottom=0.09, top=0.93,
                              wspace=0.3, hspace=0.38)
        panels = [
            (f.add_subplot(grid[0, 0], projection="3d"), "A", "population trajectory per action\n(averaged over theta phase)", -0.08),
            (f.add_subplot(grid[0, 1]), "B", "decision axis at two theta phases", -0.12),
            (f.add_subplot(grid[1, 0]), "C", f"fitting the time shift at one theta phase\n(subject "
             f"{fit_points_df.subject_ID.iloc[0]}, {fit_points_df.groupby(['maze_name', 'day_on_maze']).ngroups} sessions)", -0.16),
            (f.add_subplot(grid[1, 1]), "D", f"time shift across theta phase\n(n = {subject_shift_df.subject_ID.nunique()} "
             "subjects, mean ± SEM)", -0.24),
        ]
        plot_trajectories(session_data, ax=panels[0][0])
        plot_decision_axis(session_data, ax=panels[1][0])
        plot_fit_example(fit_points_df, subject_shift_df, ax=panels[2][0])
        ax = plot_theta_shift(subject_shift_df, print_stats=False, ax=panels[3][0])
        ax.set_ylabel("time shift (ms)")
        ax.set_yticks([-10, 0, 10])
        ax.set_xticklabels(["−π", "−π/2", "0", "π/2", "π"])
        for line in ax.lines:
            line.set_markersize(3.5), line.set_linewidth(min(line.get_linewidth(), 1.2))
        for collection in ax.collections:
            collection.set_linewidth(1)
        for ax, letter, title, x_letter in panels:
            ax.set_title(title, loc="left", fontsize=fontsize + 0.5, y=1.0)
            text = ax.text2D if hasattr(ax, "text2D") else ax.text
            text(x_letter, 1.04, letter, transform=ax.transAxes, fontsize=fontsize + 3, fontweight="bold", va="bottom")
    return f
