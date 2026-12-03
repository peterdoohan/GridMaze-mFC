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
import numpy as np
import pandas as pd

from GridMaze.analysis.core import get_clusters as gc

# %% Global Variables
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
