"""
What reduces the theta modulation we can recover? Shown on synthetic data (see validation.py) using the
ground truth, i.e. what a perfect readout of the population would recover (no decoder involved):
    1. noise in the theta phase extracted from the LFP
    2. a proportion of theta sweeps where the represented distance to goal increases
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from GridMaze.analysis.processing import get_lfp_aligned_spike_counts as lsc
from GridMaze.analysis.theta_mod import validation as val

# %% Ground truth lookups


def get_phase_confusion(data, estimated_phase, n_bins=12):
    """P(assigned phase bin | true phase bin), array [true bin, assigned bin]. Identity = perfect phase."""
    _, true_bins = lsc.bin_lfp_phase(data["theta_df"].phase.values, n_bins=n_bins)
    _, estimated_bins = lsc.bin_lfp_phase(estimated_phase, n_bins=n_bins)
    counts = np.zeros((n_bins, n_bins))
    np.add.at(counts, (true_bins, estimated_bins), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def get_sweep_modulation_amplitude(params, n_bins=12):
    """Modulation amplitude (m) of the generative sweep rule itself: the most any readout could recover."""
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    phase = np.linspace(-np.pi, np.pi, n_bins * 100, endpoint=False) + np.pi / (n_bins * 100)
    rule = val.get_sweep_offset(phase, params).reshape(n_bins, -1).mean(axis=1)
    return val.get_modulation_amplitude(pd.Series(rule, index=(bin_edges[:-1] + bin_edges[1:]) / 2))


def simulate_sweep_direction_datasets(data, p_sweeps_to_goal):
    """Same session (params + seed) re-simulated with different proportions of sweeps toward the goal."""
    return {p: val.simulate_data({**data["params"], "p_sweep_to_goal": p}, seed=data["seed"]) for p in p_sweeps_to_goal}


# %% Plotting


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
        lfp = val.simulate_lfp(theta_df, {**params, "theta_snr": theta_snr}, np.random.default_rng(seed))
        filtered_lfp, _ = lsc.get_lfp_phase(lfp, freq_range=val.THETA_RANGE, N=4, return_filtered=True)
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
    confusions = [get_phase_confusion(data, val.get_lfp_phase_estimate(data, snr, seed), n_bins) for snr in theta_snrs]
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
    Ground truth theta modulation of the distance code (see val.get_distance_offset_by_phase) when samples are
    binned by the theta phase extracted from the LFP at each noise level.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    for theta_snr, color in zip(theta_snrs, _get_condition_colors(len(theta_snrs))):
        estimated_phase = val.get_lfp_phase_estimate(data, theta_snr, seed)
        offset_by_phase = val.get_distance_offset_by_phase(data, estimated_phase, n_bins)
        _plot_offset_by_phase(offset_by_phase, color, _snr_label(theta_snr), ax)
    _format_offset_by_phase_ax(data["params"], ax)
    ax.set_xlabel("LFP theta phase")
    return ax


def plot_offset_by_phase_sweep_direction(datasets, n_bins=12, ax=None):
    """
    Ground truth theta modulation of the distance code (see val.get_distance_offset_by_phase), binned by true
    theta phase, for datasets with different proportions of sweeps toward the goal
    (datasets: {p_sweep_to_goal: data}, see simulate_sweep_direction_datasets).
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    for (p_to_goal, data), color in zip(datasets.items(), _get_condition_colors(len(datasets))):
        offset_by_phase = val.get_distance_offset_by_phase(data, n_bins=n_bins)
        _plot_offset_by_phase(offset_by_phase, color, f"{p_to_goal:.0%} to goal", ax)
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
    Amplitude = sinusoid fit to the phase resolved curve (see val.get_modulation_amplitude).
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    true_phase = data["theta_df"].phase.values
    ideal_amplitude = get_sweep_modulation_amplitude(data["params"], n_bins)
    amplitudes, predicted = [], []
    for theta_snr in theta_snrs:
        estimated_phase = val.get_lfp_phase_estimate(data, theta_snr, seed)
        amplitudes.append(val.get_modulation_amplitude(val.get_distance_offset_by_phase(data, estimated_phase, n_bins)))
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
    offsets_by_phase = [val.get_distance_offset_by_phase(d, n_bins=n_bins) for d in datasets.values()]
    amplitudes = [val.get_modulation_amplitude(offset_by_phase) for offset_by_phase in offsets_by_phase]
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
        val.plot_represented_distance(datasets[p_to_goal], trial, trial_fractions=None, ax=ax)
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
