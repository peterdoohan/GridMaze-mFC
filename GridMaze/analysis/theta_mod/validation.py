"""
Validation of theta stratified spikes binning approach for theta-mod analyses
@peterdoohan

Synthetic data: an animal runs between goals on a linear track while distance-to-goal tuned cells fire
Poisson spikes. No cell is tuned to position: cells encode the represented distance to goal,
    represented distance = |goal - represented position|
Within each theta cycle the represented position sweeps from just behind the animal to ahead of it, toward
the goal, so the represented distance decreases through the cycle. On a set proportion of cycles
(1 - p_sweep_to_goal) the represented distance instead increases through the cycle. This stands in for sweeps
along paths that lead away from the goal in a real maze; on the linear track it is generated as a sweep away
from the goal, which should not be read as a claim about backward sweeps in position.
The true generative theta process is known. The LFP is the true theta oscillation plus parameterised noise,
and is the only theta signal the analysis pipeline gets to see.

Stage 1 (this file so far): synthetic data generation + plots to check the synthetic data look sensible.
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from scipy.signal import lfilter

from GridMaze.analysis.distance_to_goal import bases
from GridMaze.analysis.processing import get_distance_tuning_metrics_df as dtm
from GridMaze.analysis.processing import get_lfp_aligned_spike_counts as lsc
from GridMaze.analysis.theta_mod import theta_utils as tmu

# %% Global Variables
FS_LFP = lsc.FS_LFP  # Hz, also the resolution spikes are simulated at
FRAME_RATE = lsc.FRAME_RATE  # Hz, behaviour resolution
THETA_RANGE = lsc.THETA_RANGE

MIN_NOISE_FREQ = 0.5  # Hz, 1/f noise spectrum is flat below this (avoids huge slow drifts)

DEFAULT_PARAMS = {
    # behaviour
    "track_length": 1.8,  # m
    "n_goals": 10,  # evenly spaced along the track
    "n_trials": 150,
    "speed": 0.25,  # m/s, constant running speed
    # true theta oscillation
    "theta_freq_mean": 8.5,  # Hz
    "theta_freq_sd": 0.4,  # Hz, slow drift of instantaneous frequency
    "theta_freq_tau": 1.0,  # s
    "theta_amp_cv": 0.2,  # slow fluctuation of theta amplitude
    "theta_amp_tau": 1.0,  # s
    # recorded LFP
    "theta_snr": np.inf,  # theta power / noise power within THETA_RANGE (inf = no noise)
    "noise_exponent": 1.0,  # noise power ~ 1/f^exponent
    "lfp_phase_offset": 0.0,  # rad, constant offset between true theta and recorded LFP (volume conduction)
    # theta sweeps
    "sweep_behind": 0.04,  # m, how far behind the animal each sweep starts
    "sweep_ahead": 0.16,  # m, how far ahead of the animal each sweep ends
    "sweep_phase": 0.0,  # rad, sawtooth: phase of the sweep midpoint. cosine: phase of max sweep ahead
    "sweep_shape": "sawtooth",  # "sawtooth" | "cosine"
    "p_sweep_to_goal": 1.0,  # proportion of cycles where represented distance to goal decreases (else increases)
    # clusters
    "n_clusters": 30,
    "near_goal_bias": 2.0,  # over-representation of near-goal tuning peaks (1 = evenly spaced along the track)
    "gamma_scale": bases.GAMMA_2P_SCALE["distance"],  # m, gamma tuning scale
    "peak_rate_range": (5, 15),  # Hz, peak of the distance tuning curve
    "baseline_rate": 0.5,  # Hz (gamma_4p shift)
    "locking_depth": 0.0,  # distance-independent theta phase locking, same for all clusters (off)
    "locking_phase": 0.0,  # rad, preferred theta phase shared by all clusters
}

# %% Synthetic data generation


def get_params(**overrides):
    """Copy of DEFAULT_PARAMS with any overrides applied."""
    unknown = [k for k in overrides if k not in DEFAULT_PARAMS]
    if unknown:
        raise ValueError(f"Unknown params: {unknown}")
    return {**DEFAULT_PARAMS, **overrides}


def simulate_data(params=None, seed=0):
    """
    Simulate one synthetic session (seeds play the role of subjects).
    Returns dict with:
    - behaviour_df: 60 Hz frames (like navigation_df)
    - theta_df: 1500 Hz ground truth (true theta phase, sweeps, represented distance)
    - lfp: 1500 Hz recorded LFP, lfp times are theta_df.time
    - cluster_params_df: tuning + phase locking params per cluster
    - spike_times, spike_clusters
    """
    params = get_params() if params is None else params
    rng = np.random.default_rng(seed)
    behaviour_df = simulate_behaviour(params, rng)
    theta_df = simulate_theta(params, rng, duration=behaviour_df.time.iloc[-1] + 1 / FRAME_RATE)
    lfp = simulate_lfp(theta_df, params, rng)
    theta_df = simulate_sweeps(behaviour_df, theta_df, params, rng)
    cluster_params_df = get_cluster_params(params, rng)
    spike_times, spike_clusters = simulate_spikes(theta_df, cluster_params_df, params, rng)
    return {
        "behaviour_df": behaviour_df,
        "theta_df": theta_df,
        "lfp": lfp,
        "cluster_params_df": cluster_params_df,
        "spike_times": spike_times,
        "spike_clusters": spike_clusters,
        "params": params,
        "seed": seed,
    }


def simulate_behaviour(params, rng):
    """
    Runs between goals on a linear track. On each trial the goal jumps to a random other goal location and
    the animal runs straight to it at constant speed. The next trial starts as soon as the goal is reached.
    Returns df with one row per video frame.
    """
    dt = 1 / FRAME_RATE
    track_length = params["track_length"]
    goals = np.linspace(0, track_length, params["n_goals"])
    goal_idx = rng.integers(params["n_goals"])
    position = goals[goal_idx]
    step = params["speed"] * dt
    segments = []  # (positions, trial, goal)
    for trial in range(1, params["n_trials"] + 1):
        goal_idx = rng.choice(np.delete(np.arange(params["n_goals"]), goal_idx))
        goal = goals[goal_idx]
        n_frames = int(np.ceil(np.abs(goal - position) / step))
        positions = position + np.sign(goal - position) * step * np.arange(1, n_frames + 1)
        positions[-1] = goal
        segments.append((positions, trial, goal))
        position = goal
    df = pd.DataFrame(
        {
            "position": np.concatenate([s[0] for s in segments]),
            "trial": np.concatenate([np.full(len(s[0]), s[1]) for s in segments]),
            "goal": np.concatenate([np.full(len(s[0]), s[2]) for s in segments]),
        }
    )
    df.insert(0, "time", np.arange(len(df)) * dt)
    df["distance_to_goal"] = np.abs(df.goal - df.position)
    return df


def simulate_theta(params, rng, duration):
    """
    True theta oscillation at LFP sampling rate. Instantaneous frequency and amplitude drift slowly
    so phase extraction is not trivially perfect.
    Phase convention matches the hilbert phase of the LFP: 0 = peak, +-pi = trough.
    Returns df with time, phase [-pi, pi), cycle index, frequency, amplitude.
    """
    n = int(np.ceil(duration * FS_LFP))
    frequency = params["theta_freq_mean"] + _get_slow_noise(n, params["theta_freq_sd"], params["theta_freq_tau"], rng)
    amplitude = 1 + _get_slow_noise(n, params["theta_amp_cv"], params["theta_amp_tau"], rng)
    amplitude = np.clip(amplitude, 0.1, None)
    unwrapped_phase = rng.uniform(-np.pi, np.pi) + np.cumsum(2 * np.pi * frequency / FS_LFP)
    return pd.DataFrame(
        {
            "time": np.arange(n) / FS_LFP,
            "phase": (unwrapped_phase + np.pi) % (2 * np.pi) - np.pi,
            "cycle": np.floor((unwrapped_phase + np.pi) / (2 * np.pi)).astype(int),  # cycles run trough to trough
            "frequency": frequency,
            "amplitude": amplitude,
        }
    )


def simulate_lfp(theta_df, params, rng):
    """
    Recorded LFP = true theta (with constant phase offset) + 1/f noise.
    theta_snr = theta power / noise power within THETA_RANGE (the band the pipeline filters in).
    """
    theta = theta_df.amplitude.values * np.cos(theta_df.phase.values + params["lfp_phase_offset"])
    if np.isinf(params["theta_snr"]):
        return theta
    n = len(theta)
    freqs = np.fft.rfftfreq(n, 1 / FS_LFP)
    spectrum = rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))
    spectrum *= np.maximum(freqs, MIN_NOISE_FREQ) ** (-params["noise_exponent"] / 2)
    spectrum[0] = 0
    in_band = (freqs >= THETA_RANGE[0]) & (freqs <= THETA_RANGE[1])
    band_noise_power = 2 * np.sum(np.abs(spectrum[in_band]) ** 2) / n**2
    noise = np.fft.irfft(spectrum, n)
    noise *= np.sqrt(theta.var() / (params["theta_snr"] * band_noise_power))
    return theta + noise


def simulate_sweeps(behaviour_df, theta_df, params, rng):
    """
    Within each theta cycle the represented position sweeps around the true position:
        represented_position = position + sweep_direction * sweep_offset(theta phase)
    sweep_direction is toward the goal (= direction of travel), so represented distance to goal decreases
    through the cycle, on a proportion p_sweep_to_goal of theta cycles. On the rest the represented distance
    increases through the cycle (generated as a sweep away from the goal, see module docstring).
    Adds behaviour (upsampled to LFP rate) and sweep columns to theta_df.
    """
    df = theta_df.copy()
    # upsample behaviour to LFP rate
    frame_idx = np.clip(np.searchsorted(behaviour_df.time.values, df.time.values, side="right") - 1, 0, None)
    df["position"] = np.interp(df.time.values, behaviour_df.time.values, behaviour_df.position.values)
    for col in ["goal", "trial"]:
        df[col] = behaviour_df[col].values[frame_idx]
    df["distance_to_goal"] = np.abs(df.goal - df.position)
    # per theta cycle sweep properties
    cycle_idx = df.cycle.values - df.cycle.values[0]
    n_cycles = cycle_idx[-1] + 1
    to_goal = rng.random(n_cycles) < params["p_sweep_to_goal"]
    sweep_offset = get_sweep_offset(df.phase.values, params)
    goal_direction = np.sign(df.goal.values - df.position.values)
    df["sweep_to_goal"] = to_goal[cycle_idx]
    # sweeps toward the goal stop at the goal
    sweep_offset = np.where(df.sweep_to_goal, np.minimum(sweep_offset, df.distance_to_goal.values), sweep_offset)
    df["sweep_direction"] = np.where(df.sweep_to_goal, goal_direction, -goal_direction)
    df["sweep_offset"] = sweep_offset
    df["represented_position"] = df.position + df.sweep_direction * df.sweep_offset
    df["represented_distance"] = np.abs(df.goal - df.represented_position)
    return df


def get_sweep_offset(phase, params):
    """
    The sweep rule: represented position relative to the animal (m, +ve = ahead in the sweep direction)
    as a function of theta phase.
    """
    relative_phase = (phase - params["sweep_phase"] + np.pi) % (2 * np.pi) - np.pi
    sweep_mid = (params["sweep_ahead"] - params["sweep_behind"]) / 2
    sweep_amp = (params["sweep_ahead"] + params["sweep_behind"]) / 2
    if params["sweep_shape"] == "sawtooth":  # behind -> ahead over the cycle, then reset
        return sweep_mid + sweep_amp * relative_phase / np.pi
    elif params["sweep_shape"] == "cosine":
        return sweep_mid + sweep_amp * np.cos(relative_phase)
    else:
        raise ValueError("sweep_shape must be 'cosine' or 'sawtooth'")


def get_cluster_params(params, rng):
    """
    Gamma distance-to-goal tuning (as fit to real cells, see dtm.gamma_4p), plus (optional)
    distance-independent theta phase locking. Tuning peaks tile the track with density ~ d^(1/near_goal_bias - 1):
    evenly spaced for near_goal_bias=1, increasingly concentrated near the goal for larger values
    (e.g. 2 -> half of the peaks fall within the nearest quarter of the track).
    Returns df with one row per cluster, ordered by tuning peak distance.
    """
    n_clusters, scale = params["n_clusters"], params["gamma_scale"]
    peak_distance = params["track_length"] * np.linspace(0, 1, n_clusters) ** params["near_goal_bias"]
    shape = peak_distance / scale + 1.0  # invert mode = (shape - 1) * scale, as bases.get_gamma_basis_shape_params
    peak_rate = rng.uniform(*params["peak_rate_range"], size=n_clusters)
    size = peak_rate / dtm.gamma_4p(peak_distance, 1, shape, scale, 0)
    return pd.DataFrame(
        {
            "cluster_ID": np.arange(n_clusters),
            "peak_distance": peak_distance,
            "size": size,
            "shape": shape,
            "scale": scale,
            "shift": params["baseline_rate"],
            "locking_depth": params["locking_depth"],
            "locking_phase": params["locking_phase"],
        }
    )


def simulate_spikes(theta_df, cluster_params_df, params, rng):
    """
    Inhomogeneous Poisson spikes at LFP resolution:
        rate = gamma_4p(represented distance) * (1 + locking_depth * cos(theta phase - locking_phase))
    Returns spike_times (sorted) and spike_clusters.
    """
    dt = 1 / FS_LFP
    times, phase = theta_df.time.values, theta_df.phase.values
    # look up tuning curves on a fine distance grid (faster than evaluating gamma pdfs per sample)
    grid_spacing = 0.001
    distance_grid = np.arange(0, theta_df.represented_distance.max() + grid_spacing, grid_spacing)
    distance_idx = np.round(theta_df.represented_distance.values / grid_spacing).astype(int)
    spike_times, spike_clusters = [], []
    for c in cluster_params_df.itertuples():
        tuning = dtm.gamma_4p(distance_grid, c.size, c.shape, c.scale, c.shift)
        rate = tuning[distance_idx]
        if c.locking_depth > 0:
            rate = rate * (1 + c.locking_depth * np.cos(phase - c.locking_phase))
        counts = rng.poisson(rate * dt)
        spike_idx = np.repeat(np.flatnonzero(counts), counts[counts > 0])
        spike_times.append(times[spike_idx] + rng.uniform(0, dt, len(spike_idx)))
        spike_clusters.append(np.full(len(spike_idx), c.cluster_ID))
    spike_times, spike_clusters = np.concatenate(spike_times), np.concatenate(spike_clusters)
    order = np.argsort(spike_times)
    return spike_times[order], spike_clusters[order]


def _get_slow_noise(n, sd, tau, rng):
    """Zero-mean AR(1) (OU) noise with stationary SD `sd` and timescale `tau` (s) at LFP rate."""
    if sd == 0:
        return np.zeros(n)
    a = np.exp(-1 / (tau * FS_LFP))
    noise = lfilter([np.sqrt(1 - a**2)], [1, -a], rng.standard_normal(n), zi=[a * rng.standard_normal()])[0]
    return sd * noise


# %% Ground truth lookups


def get_spikes_df(data):
    """One row per spike with the ground truth at the time of the spike (true theta phase, distances etc.)."""
    theta_df = data["theta_df"]
    idx = np.clip(np.searchsorted(theta_df.time.values, data["spike_times"], side="right") - 1, 0, None)
    cols = ["phase", "cycle", "position", "goal", "trial", "distance_to_goal", "represented_distance"]
    df = theta_df[cols].iloc[idx].reset_index(drop=True)
    df.insert(0, "cluster_ID", data["spike_clusters"])
    df.insert(0, "time", data["spike_times"])
    return df


def get_empirical_tuning_df(data, bin_spacing=0.04, max_distance=None):
    """
    Firing rate (Hz) by true distance to goal.
    Returns df [distance bin mids x cluster_IDs].
    """
    theta_df, spikes_df = data["theta_df"], get_spikes_df(data)
    max_distance = data["params"]["track_length"] if max_distance is None else max_distance
    bins = np.arange(0, max_distance + bin_spacing / 2, bin_spacing)
    occupancy = np.histogram(theta_df.distance_to_goal, bins=bins)[0] / FS_LFP
    rates = {}
    for cluster_ID in data["cluster_params_df"].cluster_ID:
        counts = np.histogram(spikes_df[spikes_df.cluster_ID == cluster_ID].distance_to_goal, bins=bins)[0]
        rates[cluster_ID] = counts / np.where(occupancy > 0, occupancy, np.nan)
    return pd.DataFrame(rates, index=(bins[:-1] + bins[1:]) / 2)


def get_lfp_phase_estimate(data, theta_snr=None, seed=0):
    """
    Theta phase as the real pipeline extracts it from the recorded LFP (lsc.get_lfp_phase).
    If theta_snr is given the LFP is re-simulated from the same true theta at that noise level.
    """
    lfp = data["lfp"]
    if theta_snr is not None:
        lfp = simulate_lfp(data["theta_df"], {**data["params"], "theta_snr": theta_snr}, np.random.default_rng(seed))
    return lsc.get_lfp_phase(lfp, freq_range=THETA_RANGE, N=4)


def get_phase_confusion(data, estimated_phase, n_bins=12):
    """P(assigned phase bin | true phase bin), array [true bin, assigned bin]. Identity = perfect phase."""
    _, true_bins = lsc.bin_lfp_phase(data["theta_df"].phase.values, n_bins=n_bins)
    _, estimated_bins = lsc.bin_lfp_phase(estimated_phase, n_bins=n_bins)
    counts = np.zeros((n_bins, n_bins))
    np.add.at(counts, (true_bins, estimated_bins), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def get_distance_offset_by_phase(data, phase=None, n_bins=12, min_distance=0.2):
    """
    Ground truth theta modulation of the distance code: mean (represented - true) distance to goal (m)
    in each theta phase bin, i.e. what a perfect readout of the population would recover.
    -ve = represented distance closer to the goal than the animal.
    phase: phase used for binning, true theta phase by default (pass an LFP phase estimate to see the
    effect of phase estimation error).
    min_distance: only use samples further than this from the goal, where sweeps are not cut short by
    reaching the goal.
    Returns Series indexed by phase bin centre.
    """
    theta_df = data["theta_df"]
    phase = theta_df.phase.values if phase is None else phase
    bin_edges, phase_bins = lsc.bin_lfp_phase(phase, n_bins=n_bins)
    offset = (theta_df.represented_distance - theta_df.distance_to_goal).values
    keep = theta_df.distance_to_goal.values > min_distance
    mean_offset = np.bincount(phase_bins[keep], weights=offset[keep], minlength=n_bins) / np.bincount(
        phase_bins[keep], minlength=n_bins
    )
    return pd.Series(mean_offset, index=(bin_edges[:-1] + bin_edges[1:]) / 2)


def get_modulation_amplitude(offset_by_phase):
    """Amplitude of the sinusoid fit to a phase resolved curve (as fit to real decoding bias curves)."""
    return tmu.fit_sinusoid(offset_by_phase.index.values, offset_by_phase.values, fit_constant=True)["A"]


def get_sweep_modulation_amplitude(params, n_bins=12):
    """Modulation amplitude (m) of the generative sweep rule itself: the most any readout could recover."""
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    phase = np.linspace(-np.pi, np.pi, n_bins * 100, endpoint=False) + np.pi / (n_bins * 100)
    rule = get_sweep_offset(phase, params).reshape(n_bins, -1).mean(axis=1)
    return get_modulation_amplitude(pd.Series(rule, index=(bin_edges[:-1] + bin_edges[1:]) / 2))


def simulate_sweep_direction_datasets(data, p_sweeps_to_goal):
    """Same session (params + seed) re-simulated with different proportions of sweeps toward the goal."""
    return {p: simulate_data({**data["params"], "p_sweep_to_goal": p}, seed=data["seed"]) for p in p_sweeps_to_goal}


# %% Plotting: do the synthetic data look sensible?


def plot_synthetic_experiment(
    data, trial=1, trial_fractions=(0.1, 0.5, 0.9), cmap="cool", colorbar=True, axes=None
):
    """
    Schematic of the synthetic experiment: one theta sweep at the beginning, middle and end of a trial
    (one row each, labelled with session time). Silver bar = linear track, yellow dot = current goal,
    black dot + arrow = animal and its running direction.
    Coloured line along the track = represented position over one theta cycle, coloured by theta phase.
    Note this is represented POSITION: the simulated cells encode the distance from it to the goal
    (represented distance, shown in plot_represented_distance for the same default trial and time axis).
    Only cycles where the represented distance decreases (sweep toward goal) are drawn.
    """
    theta_df, params = data["theta_df"], data["params"]
    if axes is None:
        _, axes = plt.subplots(len(trial_fractions), 1, figsize=(7, 0.7 * len(trial_fractions)), sharex=True)
    trial_df = theta_df[theta_df.trial == trial]
    track_length = params["track_length"]
    for ax, cycle in zip(axes, _get_example_cycles(trial_df, trial_fractions)):
        cycle_df = trial_df[trial_df.cycle == cycle]
        position, goal = cycle_df.position.iloc[len(cycle_df) // 2], cycle_df.goal.iloc[0]
        # track + goal
        ax.plot([0, track_length], [0, 0], color="silver", linewidth=6, solid_capstyle="round", zorder=1)
        ax.scatter(goal, 0, color="gold", edgecolor="none", s=90, zorder=3)
        # animal
        direction = np.sign(goal - position)
        ax.annotate(
            "",
            xy=(position + direction * 0.07, 0),
            xytext=(position, 0),
            arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5, shrinkA=0, shrinkB=0),
            zorder=4,
        )
        ax.scatter(position, 0, color="k", s=40, zorder=5)
        # sweep: represented position over the theta cycle, drawn along the track
        lc = _plot_phase_coloured_line(
            cycle_df.represented_position.values, np.zeros(len(cycle_df)), cycle_df.phase.values, cmap, 5.3, ax, 2.5
        )
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.set_ylabel(f"{cycle_df.time.iloc[len(cycle_df) // 2]:.2f} s", rotation=0, ha="right", va="center")
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(bottom=False)
    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].tick_params(bottom=True)
    axes[-1].set_xlabel("track position (m)")
    axes[0].set_title("represented position over one theta cycle", fontsize=9)
    if colorbar:
        cbar = plt.colorbar(lc, ax=axes, ticks=[-np.pi, 0, np.pi], fraction=0.03, pad=0.02)
        cbar.ax.set_yticklabels(["-π", "0", "π"])
        cbar.set_label("theta phase")
        cbar.outline.set_visible(False)
    return axes


def _get_example_cycles(trial_df, trial_fractions):
    """Theta cycles (with a sweep toward the goal) closest to the given fractions of the way through a trial."""
    to_goal_df = trial_df[trial_df.sweep_to_goal]
    t0, t1 = trial_df.time.iloc[0], trial_df.time.iloc[-1]
    return [to_goal_df.cycle.values[np.abs(to_goal_df.time.values - (t0 + f * (t1 - t0))).argmin()] for f in trial_fractions]


def _plot_phase_coloured_line(x, y, phase, cmap, linewidth, ax, zorder=3):
    """Line coloured by theta phase (-pi to pi)."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(-np.pi, np.pi), linewidth=linewidth, zorder=zorder)
    lc.set_array(np.asarray(phase)[:-1])
    ax.add_collection(lc)
    return lc


def plot_synthetic_behaviour(data, time_window=(0, 60), axes=None):
    """Position + goal location and distance to goal over time."""
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(8, 3.5), sharex=True)
    df = data["behaviour_df"]
    df = df[df.time.between(*time_window)]
    axes[0].plot(df.time, df.goal, color="darkred", drawstyle="steps-post", linewidth=1, label="goal")
    axes[0].plot(df.time, df.position, color="k", linewidth=1.5, label="position")
    axes[0].set_ylabel("track position (m)")
    axes[0].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    axes[1].plot(df.time, df.distance_to_goal, color="k", linewidth=1.5)
    axes[1].set_ylabel("distance to goal (m)")
    axes[1].set_xlabel("time (s)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    return axes


def plot_synthetic_tuning(data, n_clusters=8, bin_spacing=0.04, ax=None):
    """Generative gamma tuning curves (lines) vs tuning recovered from the simulated spikes (points)."""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(5, 3))
    ax.spines[["top", "right"]].set_visible(False)
    cluster_params_df = data["cluster_params_df"]
    empirical_df = get_empirical_tuning_df(data, bin_spacing=bin_spacing)
    x = np.linspace(0, data["params"]["track_length"], 500)
    show = np.linspace(0, len(cluster_params_df) - 1, n_clusters).astype(int)
    colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.95, n_clusters))
    for i, color in zip(show, colors):
        c = cluster_params_df.iloc[i]
        ax.plot(x, dtm.gamma_4p(x, c["size"], c["shape"], c["scale"], c["shift"]), color=color, linewidth=1.5)
        ax.scatter(empirical_df.index, empirical_df[c.cluster_ID], color=color, s=6)
    ax.set_xlabel("distance to goal (m)")
    ax.set_ylabel("firing rate (Hz)")
    return ax


def plot_sweep_rule(params, variable="position", cmap="cool", ax=None):
    """
    The generative sweep rule as a function of theta phase (doubles as the theta phase colour key):
    - variable="position": represented position relative to the animal (+ve = ahead)
    - variable="distance": represented distance to goal relative to the true distance. The two codes are
      perfectly tied in the simulation, so (for sweeps toward the goal) this is the position rule flipped.
      If p_sweep_to_goal < 1 the rule for the cycles where represented distance increases is also drawn,
      with line widths showing the proportion of cycles following each rule.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 1.8))
    ax.spines[["top", "right"]].set_visible(False)
    phase = np.linspace(-np.pi, np.pi, 500, endpoint=False)
    offset = get_sweep_offset(phase, params) * 100  # cm
    ax.axhline(0, color="k", linestyle="--", linewidth=1, alpha=0.5)
    if variable == "position":
        _plot_phase_coloured_line(phase, offset, phase, cmap, 3, ax)
        ax.set_title("represented position", fontsize=9)
        ax.set_ylabel("relative to\nanimal (cm)")
    elif variable == "distance":
        p_to_goal = params["p_sweep_to_goal"]  # line widths show the proportion of cycles following each rule
        _plot_phase_coloured_line(phase, -offset, phase, cmap, 3 * p_to_goal, ax)
        if p_to_goal < 1:
            _plot_phase_coloured_line(phase, offset, phase, cmap, 3 * (1 - p_to_goal), ax)
        ax.set_title("represented distance to goal", fontsize=9)
        ax.set_ylabel("relative to\ntrue distance (cm)")
    else:
        raise ValueError("variable must be 'position' or 'distance'")
    y_max = np.abs(offset).max() + 3
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-y_max, y_max)
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_xticklabels(["-π", "0", "π"])
    ax.set_xlabel("theta phase")
    return ax


def plot_represented_distance(data, trial=1, trial_fractions=(0.1, 0.5, 0.9), cmap="cool", ax=None):
    """
    True (black) vs represented (grey) distance to goal over one trial, true theta cycle boundaries as
    faint vertical lines. The example theta cycles drawn in plot_synthetic_experiment are coloured by
    theta phase.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 2))
    ax.spines[["top", "right"]].set_visible(False)
    theta_df = data["theta_df"]
    df = theta_df[theta_df.trial == trial]
    _plot_theta_cycle_boundaries(df, ax)
    ax.plot(df.time, df.represented_distance, color="grey", linewidth=1, label="represented")
    ax.plot(df.time, df.distance_to_goal, color="k", linewidth=1.5, label="true")
    if trial_fractions is not None:
        for cycle in _get_example_cycles(df, trial_fractions):
            cycle_df = df[df.cycle == cycle]
            _plot_phase_coloured_line(cycle_df.time, cycle_df.represented_distance, cycle_df.phase, cmap, 2.5, ax)
    ax.set_xlim(df.time.iloc[0], df.time.iloc[-1])
    ax.set_ylabel("distance to goal (m)")
    ax.set_xlabel("time (s)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    return ax


def plot_tuning_heatmap(data, cmap="Greys", ax=None):
    """
    Ground truth distance-to-goal tuning curves of all neurons (rows, ordered by tuning peak distance with
    near-goal neurons at the top, as in plot_spike_raster), each normalised to its max firing rate.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 3))
    ax.spines[["top", "right"]].set_visible(False)
    cluster_params_df, track_length = data["cluster_params_df"], data["params"]["track_length"]
    x = np.linspace(0, track_length, 300)
    tuning = np.stack([dtm.gamma_4p(x, c.size, c.shape, c.scale, c.shift) for c in cluster_params_df.itertuples()])
    tuning = tuning / tuning.max(axis=1, keepdims=True)
    n_clusters = len(cluster_params_df)
    im = ax.imshow(
        tuning,
        aspect="auto",
        origin="upper",
        cmap=cmap,
        vmin=0,
        vmax=1,
        extent=[0, track_length, n_clusters - 0.5, -0.5],
        interpolation="none",
    )
    cax = ax.inset_axes([0.6, 0.9, 0.33, 0.035])  # in the (empty) low rate corner of the heatmap
    cbar = plt.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 1])
    cbar.outline.set_visible(False)
    cax.tick_params(labelsize=7, length=2)
    cax.set_title("norm. rate", fontsize=7, pad=3)
    ax.set_xlabel("distance to goal (m)")
    ax.set_ylabel("neuron")
    return ax


def plot_spike_raster(data, trial=1, cmap="cool", ax=None):
    """
    Spikes over one trial, neurons ordered by tuning peak distance (near-goal neurons at the top), each spike
    coloured by the true theta phase it was fired at. True theta cycle boundaries as faint vertical lines.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 3))
    ax.spines[["top", "right"]].set_visible(False)
    theta_df, spikes_df = data["theta_df"], get_spikes_df(data)
    df = theta_df[theta_df.trial == trial]
    _plot_theta_cycle_boundaries(df, ax)
    spikes_df = spikes_df[spikes_df.trial == trial]
    ax.scatter(
        spikes_df.time,
        spikes_df.cluster_ID,
        c=spikes_df.phase,
        cmap=cmap,
        vmin=-np.pi,
        vmax=np.pi,
        s=7,
        marker="s",
        linewidths=0,
    )
    ax.set_xlim(df.time.iloc[0], df.time.iloc[-1])
    ax.set_ylim(len(data["cluster_params_df"]) - 0.5, -0.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("neuron")
    return ax


def _plot_theta_cycle_boundaries(trial_df, ax):
    for t in trial_df.time[trial_df.cycle.diff() > 0]:
        ax.axvline(t, color="grey", alpha=0.25, linewidth=0.5)


def plot_synthetic_data_figure(data, trial=1, trial_fractions=(0.1, 0.5, 0.9), cmap="cool", figsize=(8, 7)):
    """
    Multi-panel summary of how the synthetic spikes are generated, for one example trial.
    Left column = generative rules, right column = the example trial:
    - top: position sweep rule | experiment schematic (represented position in 3 example theta cycles)
    - middle: distance sweep rule | true vs represented distance to goal (example theta cycles coloured)
    - bottom: ground truth tuning curves | spike raster (Poisson spikes from tuning at represented distance)
    Raster shares its time axis with the distance panel and its neuron axis with the tuning heatmap.
    Faint vertical lines = true theta cycle boundaries.
    """
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 2.2], width_ratios=[1, 2.6], hspace=0.45, wspace=0.3)
    # position sweep rule + experiment schematic
    ax_rule = fig.add_subplot(gs[0, 0])
    plot_sweep_rule(data["params"], variable="position", cmap=cmap, ax=ax_rule)
    ax_rule.set_xlabel("")
    ax_rule.tick_params(labelbottom=False)
    gs_experiment = gs[0, 1].subgridspec(len(trial_fractions), 1, hspace=0)
    axes_experiment = [fig.add_subplot(gs_experiment[0])]
    axes_experiment += [fig.add_subplot(g, sharex=axes_experiment[0]) for g in list(gs_experiment)[1:]]
    for ax in axes_experiment[:-1]:
        ax.tick_params(labelbottom=False)
    plot_synthetic_experiment(data, trial, trial_fractions, cmap=cmap, colorbar=False, axes=axes_experiment)
    axes_experiment[0].set_title("")
    # distance sweep rule + true vs represented distance
    plot_sweep_rule(data["params"], variable="distance", cmap=cmap, ax=fig.add_subplot(gs[1, 0]))
    ax_distance = fig.add_subplot(gs[1, 1])
    plot_represented_distance(data, trial, trial_fractions, cmap=cmap, ax=ax_distance)
    ax_distance.set_xlabel("")
    ax_distance.tick_params(labelbottom=False)
    # tuning curves + spike raster
    ax_tuning = fig.add_subplot(gs[2, 0])
    plot_tuning_heatmap(data, ax=ax_tuning)
    ax_raster = fig.add_subplot(gs[2, 1], sharex=ax_distance, sharey=ax_tuning)
    plot_spike_raster(data, trial, cmap=cmap, ax=ax_raster)
    ax_raster.set_ylabel("")
    ax_raster.tick_params(labelleft=False)
    return fig


# %% Plotting: what reduces the theta modulation we can recover?


def _get_condition_colors(n, cmap="copper"):
    """Black (ideal case) -> copper (most degraded case)."""
    return plt.get_cmap(cmap)(np.linspace(0, 0.85, n))


def _snr_label(theta_snr):
    return "no noise" if np.isinf(theta_snr) else f"SNR {theta_snr:g}"


def plot_lfp_noise_examples(data, theta_snrs=(np.inf, 4.0, 1.0, 0.25), time_window=(10, 11.5), seed=0, axes=None):
    """
    One row per noise level: recorded LFP (light grey) and the theta filtered LFP the pipeline extracts
    phase from (colour). With no noise the recorded LFP is the true theta oscillation.
    """
    if axes is None:
        _, axes = plt.subplots(len(theta_snrs), 1, figsize=(4, 0.9 * len(theta_snrs)), sharex=True)
    theta_df, params = data["theta_df"], data["params"]
    mask = theta_df.time.between(*time_window).values
    t = theta_df.time.values[mask]
    for ax, theta_snr, color in zip(axes, theta_snrs, _get_condition_colors(len(theta_snrs))):
        lfp = simulate_lfp(theta_df, {**params, "theta_snr": theta_snr}, np.random.default_rng(seed))
        filtered_lfp, _ = lsc.get_lfp_phase(lfp, freq_range=THETA_RANGE, N=4, return_filtered=True)
        ax.plot(t, lfp[mask], color="silver", linewidth=2.5 if np.isinf(theta_snr) else 0.6)
        ax.plot(t, filtered_lfp[mask], color=color, linewidth=1.5)
        ax.set_ylabel("LFP\n" + _snr_label(theta_snr), rotation=0, ha="right", va="center", color=color)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks([])
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False, labelbottom=False)
    axes[-1].set_xlabel("time (s)")
    return axes


def plot_phase_confusion(data, theta_snrs=(np.inf, 4.0, 1.0, 0.25), n_bins=12, seed=0, cmap="Greys", axes=None):
    """
    Per noise level: probability a sample is assigned to each theta phase bin (y) given its true theta
    phase bin (x). A sharp diagonal = spikes are stratified into the correct phase bins.
    Colour scale is shared across noise levels (0 -> max probability over all panels).
    axes: flat list of axes, laid out as a row, column or grid.
    """
    if axes is None:
        _, axes = plt.subplots(1, len(theta_snrs), figsize=(1.6 * len(theta_snrs), 1.8))
    confusions = [get_phase_confusion(data, get_lfp_phase_estimate(data, snr, seed), n_bins) for snr in theta_snrs]
    vmax = max(confusion.max() for confusion in confusions)
    extent = [-np.pi, np.pi, -np.pi, np.pi]
    for ax, confusion, theta_snr, color in zip(axes, confusions, theta_snrs, _get_condition_colors(len(theta_snrs))):
        ax.imshow(confusion.T, origin="lower", cmap=cmap, vmin=0, vmax=vmax, extent=extent, interpolation="none")
        ax.set_title(_snr_label(theta_snr), fontsize=8, color=color, pad=3)
        ax.set_xticks([-np.pi, 0, np.pi])
        ax.set_xticklabels(["-π", "0", "π"])
        ax.set_yticks([-np.pi, 0, np.pi])
        ax.set_yticklabels(["-π", "0", "π"])
        first_col, last_row = ax.get_subplotspec().is_first_col(), ax.get_subplotspec().is_last_row()
        ax.tick_params(labelleft=first_col, labelbottom=last_row)
        ax.set_ylabel("LFP phase" if first_col else "")
        ax.set_xlabel("true phase" if last_row else "")
    return axes


def _plot_offset_by_phase(offset_by_phase, color, label, ax):
    ax.plot(offset_by_phase.index, offset_by_phase.values * 100, color=color, linewidth=1.5, label=label)


def _format_offset_by_phase_ax(params, ax):
    y_max = (max(params["sweep_ahead"], params["sweep_behind"]) + 0.03) * 100
    ax.axhline(0, color="k", linestyle="--", linewidth=1, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-y_max, y_max)
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_xticklabels(["-π", "0", "π"])
    ax.set_ylabel("represented - true\ndistance to goal (cm)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")


def plot_offset_by_phase_lfp_noise(data, theta_snrs=(np.inf, 4.0, 1.0, 0.25), n_bins=12, seed=0, ax=None):
    """
    Ground truth theta modulation of the distance code (see get_distance_offset_by_phase) when samples are
    binned by the theta phase extracted from the LFP at each noise level.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    for theta_snr, color in zip(theta_snrs, _get_condition_colors(len(theta_snrs))):
        offset_by_phase = get_distance_offset_by_phase(data, get_lfp_phase_estimate(data, theta_snr, seed), n_bins)
        _plot_offset_by_phase(offset_by_phase, color, _snr_label(theta_snr), ax)
    _format_offset_by_phase_ax(data["params"], ax)
    ax.set_xlabel("LFP theta phase")
    return ax


def plot_offset_by_phase_sweep_direction(datasets, n_bins=12, ax=None):
    """
    Ground truth theta modulation of the distance code (see get_distance_offset_by_phase), binned by true
    theta phase, for datasets with different proportions of sweeps toward the goal
    (datasets: {p_sweep_to_goal: data}, see simulate_sweep_direction_datasets).
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    for (p_to_goal, data), color in zip(datasets.items(), _get_condition_colors(len(datasets))):
        _plot_offset_by_phase(get_distance_offset_by_phase(data, n_bins=n_bins), color, f"{p_to_goal:.0%} to goal", ax)
    _format_offset_by_phase_ax(data["params"], ax)
    ax.set_xlabel("true theta phase")
    return ax


def _format_amplitude_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("theta modulation amplitude\n(% of ideal case)")


def plot_amplitude_vs_lfp_noise(data, theta_snrs=(np.inf, 8, 4, 2, 1, 0.5, 0.25, 0.125), n_bins=12, seed=0, ax=None):
    """
    Amplitude of the ground truth theta modulation recovered when binning by LFP phase (points), as a % of
    the amplitude of the sweep rule itself (ideal case: perfect phase, all sweeps toward the goal).
    Line = prediction: mean resultant length of the phase estimation error.
    Amplitude = sinusoid fit to the phase resolved curve (see get_modulation_amplitude).
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    true_phase = data["theta_df"].phase.values
    ideal_amplitude = get_sweep_modulation_amplitude(data["params"], n_bins)
    amplitudes, predicted = [], []
    for theta_snr in theta_snrs:
        estimated_phase = get_lfp_phase_estimate(data, theta_snr, seed)
        amplitudes.append(get_modulation_amplitude(get_distance_offset_by_phase(data, estimated_phase, n_bins)))
        predicted.append(np.abs(np.mean(np.exp(1j * (estimated_phase - true_phase)))))  # resultant length
    x = np.arange(len(theta_snrs))
    ax.plot(x, np.array(predicted) * 100, color="grey", linewidth=1.5, zorder=1)
    ax.scatter(
        x, np.array(amplitudes) / ideal_amplitude * 100, c=_get_condition_colors(len(theta_snrs)), s=25, zorder=2
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["∞" if np.isinf(snr) else (f"{snr:g}" if snr >= 1 else f"1/{1 / snr:g}") for snr in theta_snrs])
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("LFP theta SNR")
    _format_amplitude_ax(ax)
    return ax


def plot_amplitude_vs_sweep_direction(data, p_sweeps_to_goal=(1, 0.9, 0.8, 0.7, 0.6, 0.5), n_bins=12, ax=None):
    """
    Amplitude of the ground truth theta modulation (points) for different proportions of sweeps toward the
    goal, as a % of the amplitude of the sweep rule itself (ideal case, as in plot_amplitude_vs_lfp_noise).
    Line = prediction: (2p - 1), as cycles where represented distance increases cancel cycles where it
    decreases.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    datasets = simulate_sweep_direction_datasets(data, p_sweeps_to_goal)
    ideal_amplitude = get_sweep_modulation_amplitude(data["params"], n_bins)
    amplitudes = [get_modulation_amplitude(get_distance_offset_by_phase(d, n_bins=n_bins)) for d in datasets.values()]
    p = np.array(p_sweeps_to_goal)
    ax.plot(p * 100, (2 * p - 1) * 100, color="grey", linewidth=1.5, zorder=1)
    ax.scatter(p * 100, np.array(amplitudes) / ideal_amplitude * 100, c=_get_condition_colors(len(p)), s=25, zorder=2)
    ax.invert_xaxis()
    ax.set_xlabel("sweeps to goal (%)")
    _format_amplitude_ax(ax)
    return ax


def plot_effect_size_figure(
    data,
    theta_snrs=(np.inf, 4.0, 1.0, 0.25),
    p_sweeps_to_goal=(1.0, 0.9, 0.75, 0.6),
    example_p_sweeps_to_goal=(1.0, 0.75),
    trial=1,
    figsize=(12, 6),
):
    """
    Two ways the measured theta modulation can shrink, shown on the ground truth (no decoder involved).
    Row A: noise in the LFP theta phase estimate. Row B: a proportion of sweeps going away from the goal.
    Left: the manipulation (row A: example LFP + phase confusion matrices, row B: example trial for
    example_p_sweeps_to_goal, a subset of p_sweeps_to_goal).
    Right, aligned across rows: the theta modulation that survives averaging over theta cycles | how its
    amplitude scales with the manipulation (vs prediction).
    """
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1.8, 1.4, 1.3, 1.3], hspace=0.5, wspace=0.6)
    # --- row A: LFP noise
    gs_lfp = gs[0, 0].subgridspec(len(theta_snrs), 1, hspace=0.1)
    plot_lfp_noise_examples(data, theta_snrs, axes=[fig.add_subplot(g) for g in gs_lfp])
    n_cols = int(np.ceil(len(theta_snrs) / 2))
    gs_confusion = gs[0, 1].subgridspec(2, n_cols, hspace=0.35, wspace=0.15)
    axes_confusion = [fig.add_subplot(gs_confusion[i // n_cols, i % n_cols]) for i in range(len(theta_snrs))]
    plot_phase_confusion(data, theta_snrs, axes=axes_confusion)
    plot_offset_by_phase_lfp_noise(data, theta_snrs, ax=fig.add_subplot(gs[0, 2]))
    plot_amplitude_vs_lfp_noise(data, ax=fig.add_subplot(gs[0, 3]))
    # --- row B: sweeps away from goal
    datasets = simulate_sweep_direction_datasets(data, p_sweeps_to_goal)
    colors = dict(zip(p_sweeps_to_goal, _get_condition_colors(len(p_sweeps_to_goal))))
    gs_distance = gs[1, :2].subgridspec(len(example_p_sweeps_to_goal), 1, hspace=0.15)
    for i, p_to_goal in enumerate(example_p_sweeps_to_goal):
        ax = fig.add_subplot(gs_distance[i])
        plot_represented_distance(datasets[p_to_goal], trial, trial_fractions=None, ax=ax)
        label = f"{p_to_goal:.0%} of sweeps to goal"
        ax.text(0.02, 0.08, label, transform=ax.transAxes, color=colors[p_to_goal], fontsize=9)
        ax.set_ylabel("distance to\ngoal (m)")
        if i > 0:
            ax.get_legend().remove()
        if i < len(example_p_sweeps_to_goal) - 1:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
    plot_offset_by_phase_sweep_direction(datasets, ax=fig.add_subplot(gs[1, 2]))
    plot_amplitude_vs_sweep_direction(data, ax=fig.add_subplot(gs[1, 3]))
    return fig


def plot_synthetic_phase_precession(data, cluster_IDs=None, max_spikes=3000, seed=0, axes=None):
    """
    True theta phase vs true distance to goal for each spike of a few clusters,
    phase plotted over two cycles. Dashed line = tuning peak distance.
    """
    cluster_params_df = data["cluster_params_df"].set_index("cluster_ID")
    if cluster_IDs is None:
        cluster_IDs = cluster_params_df.index[np.linspace(0, len(cluster_params_df) - 1, 6).astype(int)[1:-1]]
    if axes is None:
        _, axes = plt.subplots(1, len(cluster_IDs), figsize=(2.2 * len(cluster_IDs), 2.5), sharey=True)
    spikes_df = get_spikes_df(data)
    rng = np.random.default_rng(seed)
    for ax, cluster_ID in zip(axes, cluster_IDs):
        df = spikes_df[spikes_df.cluster_ID == cluster_ID]
        if len(df) > max_spikes:
            df = df.iloc[rng.choice(len(df), max_spikes, replace=False)]
        for offset in [0, 2 * np.pi]:
            ax.scatter(df.distance_to_goal, df.phase + offset, color="k", s=1, alpha=0.3)
        ax.axvline(cluster_params_df.loc[cluster_ID].peak_distance, color="darkred", linestyle="--", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("distance to goal (m)")
        ax.set_title(f"neuron {cluster_ID}", fontsize=9)
        ax.invert_xaxis()  # animal approaches the goal left to right
    axes[0].set_ylabel("theta phase")
    axes[0].set_yticks([-np.pi, 0, np.pi, 2 * np.pi, 3 * np.pi])
    axes[0].set_yticklabels(["-π", "0", "π", "2π", "3π"])
    return axes
