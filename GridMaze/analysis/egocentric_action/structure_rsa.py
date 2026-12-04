"""
Structure of the egocentric left-right code: representational similarity analysis (RSA) on left - right contrasts.

Before a free turn at a decision point, population activity separates upcoming left and right turns. Here we ask
whether this left - right pattern is the same at every decision point, or whether it also depends on what the turn
will do in maze terms: inward or outward, clockwise or anticlockwise (around decision points and along the border),
towards or away from dead ends.

A place is a decision tower x arrival heading. At each place, the left - right difference of each cluster's SD-scaled
spike count before tower entry is one pattern; the similarity of two places' patterns (mean over clusters of their
product, places at different towers) is regressed on the products of the places' structural descriptors (left exit
minus right exit features), with one egocentric intercept per session. Coefficients are population powers: the size
of the shared egocentric pattern and of the pattern along each structural feature.

This file has:
    - input data: tower-entry aligned binned spike counts (copied from distance_scale)
    - exit features: structural features of each exit and the descriptor of each place
    - place contrasts: per-session left - right contrasts per place, from all events and two halves
    - across sessions: cached contrasts for all sessions
    - similarity regression, stats and plotting

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
import networkx as nx
from joblib import Parallel, delayed
from scipy import stats

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import get_clusters as gc
from GridMaze.maze import representations as mr
from GridMaze.maze import structural_features as sf

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "egocentric_action" / "structure_rsa"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

FRAME_RATE = 60  # Hz

# %% Input data


def get_input_data(
    session,
    window=(-2, 1),  # s from tower entry
    time_bin=0.25,  # s
    actions=["turn_left", "turn_right", "go_forward"],
    include_multi_units=True,
    min_rate=0.5,  # Hz, mean over the navigation_spike_counts_df frames
):
    """
    Tower-entry aligned spike counts, summed in time bins around each entry, for clusters firing at >= min_rate.
    Copy of the core of distance_scale.get_input_data (same events, tower and arrival heading), without the distance
    to goal columns (distance_to_goal, progress_to_goal, decision_points_to_goal; steps_to_goal kept as future steps,
    in navigation_df units), with first_entry added.
    Events are frames labelled with an egocentric action during navigation (the frame of entry into the tower where
    the action is made); events whose window runs outside the session are dropped. Windows of nearby events overlap.
    Columns:
        event info: event, trial, action, free (choice degree > 2), tower, heading (arrival direction), goal,
            steps_to_goal (future steps to the goal, towers and bridges, as navigation_df), first_entry (the previous
            tower was entered outside this trial's navigation phase, so the heading is from before navigation),
            time (bin centre, s)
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
    spike_counts_df = spike_counts_df.loc[:, spike_counts_df.mean() * FRAME_RATE >= min_rate]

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
    previous_entry_frame = dict(zip(entry_frames[1:], entry_frames[:-1]))
    step2heading = {(0, 1): "N", (1, 0): "E", (0, -1): "S", (-1, 0): "W"}  # (column letter, row number) steps
    heading = [
        step2heading[(ord(t[0]) - ord(p[0]), int(t[1:]) - int(p[1:]))]
        for t, p in zip(positions[event_frames], [previous_tower[f] for f in event_frames])
    ]

    # first entry of the trial: the previous tower entry was not in this trial's navigation phase
    trials, phases = navigation_df.trial.to_numpy().ravel(), navigation_df.trial_phase.to_numpy().ravel()
    first_entry = [
        trials[previous_entry_frame[f]] != trials[f] or phases[previous_entry_frame[f]] != "navigation"
        for f in event_frames
    ]

    # event info
    event_df = navigation_df.iloc[event_frames]
    info_df = pd.DataFrame(
        {
            ("event", ""): np.arange(len(event_frames)),
            ("trial", ""): event_df.trial.to_numpy(),
            ("action", ""): event_df.action.basic.to_numpy(),
            ("free", ""): event_df.action.choice_degree.gt(2).to_numpy(),
            ("tower", ""): event_df.maze_position.simple.to_numpy(),
            ("heading", ""): heading,
            ("goal", ""): event_df.goal.to_numpy(),
            ("steps_to_goal", ""): event_df.steps_to_goal.future.to_numpy(),
            ("first_entry", ""): first_entry,
        }
    )
    info_df = info_df.loc[info_df.index.repeat(n_time_bins)].reset_index(drop=True)
    info_df[("time", "")] = np.tile(bin_centres, len(event_frames))

    # combine into one df, rows = event x time bin
    n_rows = len(event_frames) * n_time_bins
    counts_df = pd.DataFrame(binned_counts.reshape(n_rows, -1).astype(np.int16), columns=spike_counts_df.columns)
    return pd.concat([info_df, counts_df], axis=1)


# %% Exit features


def get_exit_features_df(simple_maze, dead_end_length_scale=1.5):  # towers
    """
    Structural features of each exit k = step s from tower v (grid coordinates 0-6, centre c = (3, 3)):
        radial: ring(v + s) - ring(v), ring(x, y) = min(x, y, 6 - x, 6 - y); + = inward
        rot_border: rot(k) if v and v + s are both on the border, else 0; rot(k) = tangential component of the step
            about the centre (sf.get_place_direction_moves), + = anticlockwise
        rot_interior: rot(k) for all other exits
        dead_end: Φ(v + s) - Φ(v), Φ = exp(-d / dead_end_length_scale), d = distance (towers) to the nearest dead
            end along the maze; + = towards a dead end
        east, north: compass components of s (control)
    Returns df [exits x (radial, rot_border, rot_interior, dead_end, east, north)], index (tower, direction)
    """
    moves_df = sf.get_place_direction_moves(simple_maze)
    moves_df = moves_df[moves_df.location_type == "node"]
    edge_of_grid = max(mr.MAZE_NODE_DIMENSIONS) - 1
    ring = lambda tower: min(*tower, edge_of_grid - tower[0], edge_of_grid - tower[1])
    dead_ends = {tower for tower, degree in simple_maze.degree() if degree == 1}
    distance = nx.multi_source_dijkstra_path_length(simple_maze, dead_ends, weight=None)
    proximity = lambda tower: np.exp(-distance[tower] / dead_end_length_scale)
    along_border = (moves_df.u.map(ring) == 0) & (moves_df.v.map(ring) == 0)
    exit_features_df = pd.DataFrame(
        {
            "radial": moves_df.v.map(ring) - moves_df.u.map(ring),
            "rot_border": moves_df.tangential * along_border,
            "rot_interior": moves_df.tangential * ~along_border,
            "dead_end": moves_df.v.map(proximity) - moves_df.u.map(proximity),
            "east": [v[0] - u[0] for u, v in zip(moves_df.u, moves_df.v)],
            "north": [v[1] - u[1] for u, v in zip(moves_df.u, moves_df.v)],
        },
        index=moves_df.index,
    ).astype(float)
    exit_features_df.index.names = ["tower", "direction"]
    return exit_features_df


def get_place_descriptor_df(place_df, maze_name, dead_end_length_scale=1.5):  # towers
    """
    Descriptor of each place (tower x arrival heading): features of the left exit minus the right exit
    (get_exit_features_df), not yet z-scored. place_df needs tower and heading columns.
    Returns df [places x (radial, rot_border, rot_interior, dead_end, east, north)], same index as place_df
    """
    exit_features_df = get_exit_features_df(mr.get_simple_maze(maze_name), dead_end_length_scale)
    heading2left = {"N": "W", "E": "N", "S": "E", "W": "S"}
    heading2right = {"N": "E", "E": "S", "S": "W", "W": "N"}
    left = exit_features_df.loc[list(zip(place_df.tower, place_df.heading.map(heading2left)))].to_numpy()
    right = exit_features_df.loc[list(zip(place_df.tower, place_df.heading.map(heading2right)))].to_numpy()
    return pd.DataFrame(left - right, index=place_df.index, columns=exit_features_df.columns)


# %% Place contrasts


def get_session_contrast_df(
    input_df,
    scale_window=(-1, 0),  # s from tower entry
    min_turns=2,  # left and right turns per place
    max_steps_to_goal=30,  # future steps (towers and bridges, navigation_df units)
    seed=0,
):
    """
    Left - right contrast of each place (tower x arrival heading), free decisions only, excluding each trial's first
    tower entry and decisions more than max_steps_to_goal from the goal (as elsewhere in the repo, e.g.
    processing.get_theta_mod_metrics_df), to ignore noisy behaviour at the start of trials. Each cluster's binned spike
    count is divided by its SD across all events of the mean count per bin over scale_window, then averaged over
    left and over right turns at the place; contrast = left - right, per time bin. Computed from all events (split
    "all") and from two halves of the events, split by trial within place x action ("half_1", "half_2"; NaN if a half
    has no left or no right turns). Places need min_turns left and min_turns right turns. Clusters with zero SD are
    dropped. goal_side and goal_ccw are means over the place's left and right turns of the goal's side relative to
    the arrival heading (sine of its angle, + = left) and of its rotation sense about the maze centre (+ = goal lies
    anticlockwise of the tower).
    Columns: place, tower, heading, n_left, n_right, goal_side, goal_ccw, split, time (bin centre, s), contrast (array
    over clusters)
    Returns df [n_places x 3 splits x n_time_bins rows, columns above]
    """
    time_bins = np.unique(input_df[("time", "")])
    info_columns = [c for c in input_df.columns if c[0] not in ["spike_count", "time"]]
    events_df = input_df[info_columns].iloc[:: len(time_bins)].reset_index(drop=True)  # rows are event-major
    events_df.columns = events_df.columns.get_level_values(0)
    counts = input_df.spike_count.to_numpy(float).reshape(len(events_df), len(time_bins), -1)  # [events, bins, units]

    # scale each cluster by its SD across all events of the mean count per bin over scale_window
    in_window = (time_bins >= scale_window[0]) & (time_bins < scale_window[1])
    sd = counts[:, in_window].mean(axis=1).std(axis=0)
    counts = counts[:, :, sd > 0] / sd[sd > 0]

    # goal relative to each turn: side (sine of the goal's angle from the arrival heading, + = goal to the left) and
    # rotation sense about the maze centre c (sign of (v - c) x (g - v), + = goal lies anticlockwise)
    events_df["place"] = events_df.tower + "_" + events_df.heading
    is_turn = events_df.action.isin(["turn_left", "turn_right"]) & events_df.free & ~events_df.first_entry
    turns_df = events_df[is_turn & events_df.steps_to_goal.le(max_steps_to_goal)].copy()
    label2xy = lambda labels: np.array([[ord(l[0]) - ord("A"), int(l[1:]) - 1] for l in labels], dtype=float)
    tower, to_goal = label2xy(turns_df.tower), label2xy(turns_df.goal) - label2xy(turns_df.tower)
    heading = np.array([{"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}[h] for h in turns_df.heading])
    radius = tower - (max(mr.MAZE_NODE_DIMENSIONS) - 1) / 2
    cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    goal_distance = np.linalg.norm(to_goal, axis=1)
    turns_df["goal_side"] = np.divide(
        cross(heading, to_goal), goal_distance, out=np.zeros(len(turns_df)), where=goal_distance > 0
    )
    turns_df["goal_ccw"] = np.sign(cross(radius, to_goal))

    # left - right contrast per place, from all events and from two halves: within place x action, trials are shuffled
    # and dealt alternately to the halves, so events of the same trial stay in the same half
    rng = np.random.default_rng(seed)
    nan_contrast = np.full(counts.shape[1:], np.nan)
    rows = []
    for place, place_df in turns_df.groupby("place"):
        left_df, right_df = place_df[place_df.action == "turn_left"], place_df[place_df.action == "turn_right"]
        if min(len(left_df), len(right_df)) < min_turns:
            continue
        halves = []
        for action_df in [left_df, right_df]:
            in_half_1 = action_df.trial.isin(rng.permutation(action_df.trial.unique())[0::2]).to_numpy()
            halves.append((action_df.index[in_half_1].to_numpy(), action_df.index[~in_half_1].to_numpy()))
        splits = {
            "all": (left_df.index, right_df.index),
            "half_1": (halves[0][0], halves[1][0]),
            "half_2": (halves[0][1], halves[1][1]),
        }
        for split, (l, r) in splits.items():
            contrast = counts[l].mean(axis=0) - counts[r].mean(axis=0) if len(l) and len(r) else nan_contrast
            for time, c in zip(time_bins, contrast):  # contrast [bins, clusters]
                rows.append(
                    {
                        "place": place,
                        "tower": place_df.tower.iloc[0],
                        "heading": place_df.heading.iloc[0],
                        "n_left": len(left_df),
                        "n_right": len(right_df),
                        "goal_side": place_df.goal_side.mean(),
                        "goal_ccw": place_df.goal_ccw.mean(),
                        "split": split,
                        "time": time,
                        "contrast": c.astype(np.float32),
                    }
                )
    return pd.DataFrame(rows)


# %% Across sessions


def get_contrast_df(
    maze_names=["maze_1", "maze_2"],
    days_on_maze="late",
    include_multi_units=True,
    min_rate=0.5,  # Hz
    time_bin=0.25,  # s
    scale_window=(-1, 0),  # s from tower entry
    min_turns=2,  # left and right turns per place
    max_steps_to_goal=30,  # future steps (towers and bridges, navigation_df units)
    n_jobs=8,
    save=False,
    verbose=True,
):
    """
    Populate (or load cached) left - right place contrasts for every session (settings as in
    get_session_contrast_df and get_input_data). Each combination of settings is cached in its own file, named by
    all of them.
    Returns df [n_places x 3 splits x n_time_bins rows (all sessions), (subject_ID, maze_name, day_on_maze, session,
    n_clusters, get_session_contrast_df columns)]
    """

    def _process_session(session, input_kwargs, contrast_kwargs):
        try:
            input_df = get_input_data(session, **input_kwargs)
            contrast_df = get_session_contrast_df(input_df, **contrast_kwargs)
        except Exception as e:
            print(f"Failed to process session {session.name}: {e}")
            return None
        session_info = {
            "subject_ID": session.subject_ID,
            "maze_name": session.maze_name,
            "day_on_maze": session.day_on_maze,
            "session": session.name,
            "n_clusters": len(contrast_df.contrast.iloc[0]) if len(contrast_df) else 0,
        }
        return pd.concat([pd.DataFrame(session_info, index=contrast_df.index), contrast_df], axis=1)

    input_kwargs = {"time_bin": time_bin, "include_multi_units": include_multi_units, "min_rate": min_rate}
    contrast_kwargs = {"scale_window": scale_window, "min_turns": min_turns, "max_steps_to_goal": max_steps_to_goal}
    settings = {"maze_names": maze_names, "days_on_maze": days_on_maze, **input_kwargs, **contrast_kwargs}
    label = "_".join(f"{k}-{'+'.join(map(str, v)) if isinstance(v, (list, tuple)) else v}" for k, v in settings.items())
    save_path = RESULTS_DIR / f"contrast_{label}.parquet"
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
                delayed(_process_session)(s, input_kwargs, contrast_kwargs) for s in sessions
            )
    contrast_df = pd.concat([r for r in rows if r is not None], ignore_index=True)
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        contrast_df.to_parquet(save_path)
        if verbose:
            print(f"Saved results to {save_path}")
    return contrast_df


# %% Similarity regression


def get_similarity_df(contrast_df, window=(-1, 0), min_turns_diagonal=4):  # window in s from tower entry
    """
    Similarity of left - right contrasts between places, per session. Contrasts are averaged over the time bins whose
    centres are in window. For places p, q at different towers, S_pq = mean over clusters of the product of their
    contrasts (no event is in both). The diagonal S_pp = the same between the two halves of a place's events (noise
    ceiling), for places with >= min_turns_diagonal left and right turns. Pairs are weighted by 1 / (v_p v_q),
    v_p = 1 / n_left + 1 / n_right (the sampling noise of the contrast).
    Returns df [pairs rows (all sessions), (subject_ID, maze_name, day_on_maze, session, diagonal, similarity, weight,
    place info of p and q with suffixes _1 and _2: place, tower, heading, goal_side, goal_ccw)]
    """
    in_window = (contrast_df.time >= window[0]) & (contrast_df.time < window[1])
    place_columns = ["tower", "heading", "n_left", "n_right", "goal_side", "goal_ccw"]
    pair_dfs = []
    for session, session_df in contrast_df[in_window].groupby("session"):
        # contrast per split and place, averaged over the time bins in window, [places, clusters]
        mean_contrast = session_df.groupby(["split", "place"]).contrast.apply(lambda c: np.stack(c).mean(axis=0))
        place_df = session_df[session_df.split == "all"].groupby("place")[place_columns].first().reset_index()
        contrasts = {s: np.stack(mean_contrast.loc[s].loc[place_df.place]) for s in ["all", "half_1", "half_2"]}
        n_clusters = contrasts["all"].shape[1]
        similarity = contrasts["all"] @ contrasts["all"].T / n_clusters
        diagonal = np.sum(contrasts["half_1"] * contrasts["half_2"], axis=1) / n_clusters  # NaN if a half is empty
        v = (1 / place_df.n_left + 1 / place_df.n_right).to_numpy()

        # pairs of places at different towers, then each place with itself (two halves) if it has enough turns
        i, j = np.triu_indices(len(place_df), k=1)
        different_tower = place_df.tower.to_numpy()[i] != place_df.tower.to_numpy()[j]
        enough_turns = place_df.n_left.ge(min_turns_diagonal) & place_df.n_right.ge(min_turns_diagonal)
        k = np.flatnonzero(enough_turns.to_numpy() & np.isfinite(diagonal))
        i, j = np.r_[i[different_tower], k], np.r_[j[different_tower], k]
        pair_df = pd.DataFrame(
            {
                "subject_ID": session_df.subject_ID.iloc[0],
                "maze_name": session_df.maze_name.iloc[0],
                "day_on_maze": session_df.day_on_maze.iloc[0],
                "session": session,
                "diagonal": i == j,
                "similarity": np.where(i == j, diagonal[i], similarity[i, j]),
                "weight": 1 / (v[i] * v[j]),
            }
        )
        for suffix, index in [("_1", i), ("_2", j)]:
            for column in ["place", "tower", "heading", "goal_side", "goal_ccw"]:
                pair_df[column + suffix] = place_df[column].to_numpy()[index]
        pair_dfs.append(pair_df)
    return pd.concat(pair_dfs, ignore_index=True)


def get_descriptor_df(similarity_df, goal_terms=False, dead_end_length_scale=1.5):  # towers
    """
    Descriptor of every place in similarity_df (get_place_descriptor_df), and its goal_side and goal_ccw if goal_terms.
    Exit features are z-scored across the places (tower x heading) of each maze, goal descriptors across the session x
    places of each maze. tower_degree (3: left and right exits, 4: left, forward and right) gives the permutation
    strata of the null.
    Returns df [session x place rows, (maze_name, session, place, tower_degree, descriptor columns)]
    """
    place_columns = ["place", "tower", "heading", "goal_side", "goal_ccw"]
    place_df = pd.concat(
        [
            similarity_df[["maze_name", "session"] + [c + suffix for c in place_columns]].set_axis(
                ["maze_name", "session"] + place_columns, axis=1
            )
            for suffix in ["_1", "_2"]
        ]
    )
    place_df = place_df.drop_duplicates(["session", "place"]).reset_index(drop=True)
    descriptor_dfs = []
    for maze_name, maze_df in place_df.groupby("maze_name"):
        x = get_place_descriptor_df(maze_df, maze_name, dead_end_length_scale)
        unique_place = ~maze_df.duplicated(["tower", "heading"])
        x = (x - x[unique_place].mean()) / x[unique_place].std()
        if goal_terms:
            goal = maze_df[["goal_side", "goal_ccw"]]
            x[["goal_side", "goal_ccw"]] = (goal - goal.mean()) / goal.std()
        simple_maze = mr.get_simple_maze(maze_name)
        label2coord = mr.get_maze_label2coord(simple_maze)
        tower_degree = maze_df.tower.map(lambda t: simple_maze.degree(label2coord[t])).rename("tower_degree")
        descriptor_dfs.append(pd.concat([maze_df[["maze_name", "session", "place"]], tower_degree, x], axis=1))
    return pd.concat(descriptor_dfs, ignore_index=True)


def get_term_df(
    similarity_df,
    descriptor_df,
    features=["radial", "rot_border", "rot_interior", "dead_end"],  # add "east", "north" for the compass control
    border_interior=True,
    goal_terms=False,
):
    """
    Model matrices of the similarity regression, one value per pair (p, q), from the place descriptors x:
        each feature f: x_pf x_qf
        border_interior: x^B_p x^I_q + x^I_p x^B_q (B = rot_border, I = rot_interior)
        goal_terms: z_p z_q and z_p + z_q for z = goal_side and goal_ccw
    Returns df [pairs x terms], same index as similarity_df
    """
    x = descriptor_df.set_index(["session", "place"])
    x_p = x.loc[list(zip(similarity_df.session, similarity_df.place_1))].reset_index(drop=True)
    x_q = x.loc[list(zip(similarity_df.session, similarity_df.place_2))].reset_index(drop=True)
    terms = {f: x_p[f] * x_q[f] for f in features}
    if border_interior:
        terms["border_interior"] = x_p.rot_border * x_q.rot_interior + x_p.rot_interior * x_q.rot_border
    if goal_terms:
        for z in ["goal_side", "goal_ccw"]:
            terms[z] = x_p[z] * x_q[z]
            terms[f"{z}_sum"] = x_p[z] + x_q[z]
    return pd.DataFrame(terms).set_index(similarity_df.index)


def _fit_wls(terms, similarity, weight, session):
    """
    Weighted least squares of similarity on terms [pairs, n_terms] with one intercept per session (fitted by
    subtracting weighted session means). Returns coefficients [n_terms] and intercepts (Series by session).
    """
    Xy = np.column_stack([terms, similarity])
    session_mean = (
        pd.DataFrame(Xy * weight[:, None]).groupby(session).transform("sum").to_numpy()
        / pd.Series(weight).groupby(session).transform("sum").to_numpy()[:, None]
    )
    centred = (Xy - session_mean) * np.sqrt(weight)[:, None]
    coefficients = np.linalg.lstsq(centred[:, :-1], centred[:, -1], rcond=None)[0] if terms.shape[1] else np.zeros(0)
    residual = pd.Series((similarity - terms @ coefficients) * weight)
    intercepts = residual.groupby(session).sum() / pd.Series(weight).groupby(session).sum()
    return coefficients, intercepts


def get_rsa_df(
    similarity_df,
    features=["radial", "rot_border", "rot_interior", "dead_end"],  # add "east", "north" for the compass control
    border_interior=True,
    goal_terms=False,
    dead_end_length_scale=1.5,  # towers
    print_VIF=True,
):
    """
    Similarity regression, one fit per subject: S_pq = A_s + sum_f B_f x_pf x_qf + B_BI (x^B_p x^I_q + x^I_p x^B_q)
    (+ goal terms), over pairs at different towers, weighted least squares with weights 1 / (v_p v_q) and one
    egocentric intercept A_s per session (get_term_df). Coefficients are population powers in (unit SD)^2 per cluster
    per (z-scored descriptor)^2. egocentric = mean of A_s over the subject's sessions. rho_border_interior =
    B_BI / sqrt(B_BB B_II), the correlation of the border and interior rotation patterns (NaN unless both powers > 0).
    VIFs of the terms (pairs of all subjects) are printed as in place_direction.structure_rsa.run_RSA.
    Returns df [n_subjects rows, (subject_ID, egocentric, one column per term, rho_border_interior, n_pairs)]
    """
    descriptor_df = get_descriptor_df(similarity_df, goal_terms, dead_end_length_scale)
    term_df = get_term_df(similarity_df, descriptor_df, features, border_interior, goal_terms)
    off_diagonal = ~similarity_df.diagonal.to_numpy()
    if print_VIF:
        # variance inflation factor of each term: VIF = 1 / (1 - R2), with R2 from regressing it on all other terms
        # (= diagonal of the inverse term correlation matrix)
        VIF = np.diag(np.linalg.inv(np.corrcoef(term_df[off_diagonal].to_numpy().T)))
        print(f"RSA predictor VIFs:\n{pd.DataFrame({'VIF': VIF}, index=term_df.columns).round(2).to_string()}")
    rows = []
    for subject_ID, subject_df in similarity_df[off_diagonal].groupby("subject_ID"):
        coefficients, intercepts = _fit_wls(
            term_df.loc[subject_df.index].to_numpy(),
            subject_df.similarity.to_numpy(),
            subject_df.weight.to_numpy(),
            subject_df.session.to_numpy(),
        )
        row = {"subject_ID": subject_ID, "egocentric": intercepts.mean(), **dict(zip(term_df.columns, coefficients))}
        if border_interior:
            B_BB, B_II, B_BI = row["rot_border"], row["rot_interior"], row["border_interior"]
            row["rho_border_interior"] = B_BI / np.sqrt(B_BB * B_II) if min(B_BB, B_II) > 0 else np.nan
        rows.append({**row, "n_pairs": len(subject_df)})
    return pd.DataFrame(rows)


# %% Stats


def print_rsa_stats(rsa_df):
    """
    Across subjects, for the egocentric power and each coefficient (get_rsa_df): mean ± SEM, one-sample t-test against
    0 (n = subjects) and number of subjects positive. The border-interior correlation is also given from the
    across-subject mean coefficients.
    """
    n = len(rsa_df)
    columns = [c for c in rsa_df.columns if c not in ["subject_ID", "rho_border_interior", "n_pairs"]]
    print(f"similarity regression coefficients, (unit SD)^2 per cluster, mean ± SEM, n = {n} subjects:")
    for column in columns:
        values = rsa_df[column]
        t = stats.ttest_1samp(values, 0)
        print(f"    {column}: {values.mean():+.4f} ± {stats.sem(values):.4f}, ", end="")
        print(f"t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.4f}, {(values > 0).sum()}/{n} subjects positive")
    if "rho_border_interior" in rsa_df:
        rho = rsa_df.rho_border_interior
        mean = rsa_df[["rot_border", "rot_interior", "border_interior"]].mean()
        rho_of_means = mean.border_interior / np.sqrt(mean.rot_border * mean.rot_interior)
        print(f"border-interior rotation correlation: {rho_of_means:.2f} from mean coefficients; ", end="")
        print(f"per subject {rho.mean():.2f} ± {stats.sem(rho, nan_policy='omit'):.2f} ", end="")
        print(f"({rho.notna().sum()}/{n} subjects with both powers > 0)")


# %% Temporary checks (development only)


def check_pilot_reproduction(contrast_df):
    """
    Reproduce the round 7 pilot headline (scratch round7_structure_gating/scripts/pair_analysis.py) on matched
    settings: pairs at different towers, [-1, 0) s, one intercept per subject, the pilot's raw descriptors of the left
    exit (rotation = tangential component, radial = inward component of the left direction about the centre).
    Pilot (all Maze 1/2 days): rotation +0.0334 ± 0.0052, radial +0.0338 ± 0.0067.
    """
    similarity_df = get_similarity_df(contrast_df)
    pair_df = similarity_df[~similarity_df.diagonal].reset_index(drop=True)
    centre = (max(mr.MAZE_NODE_DIMENSIONS) - 1) / 2
    heading2left = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
    descriptors = {}
    for suffix in ["_1", "_2"]:
        towers = pair_df["tower" + suffix]
        radius = np.array([[ord(t[0]) - ord("A"), int(t[1:]) - 1] for t in towers]) - centre
        left = np.array([heading2left[h] for h in pair_df["heading" + suffix]])
        length = np.linalg.norm(radius, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            tangential = radius[:, 0] * left[:, 1] - radius[:, 1] * left[:, 0]
            descriptors["rotation" + suffix] = np.nan_to_num(tangential / length)
            descriptors["radial" + suffix] = np.nan_to_num(-(radius * left).sum(axis=1) / length)
    terms = np.column_stack([descriptors[f + "_1"] * descriptors[f + "_2"] for f in ["rotation", "radial"]])
    rows = []
    for subject_ID, subject_df in pair_df.groupby("subject_ID"):
        index = subject_df.index.to_numpy()
        coefficients, intercepts = _fit_wls(
            terms[index], subject_df.similarity.to_numpy(), subject_df.weight.to_numpy(), np.zeros(len(index))
        )
        rows.append({"subject_ID": subject_ID, "shared": intercepts.iloc[0], "rotation": coefficients[0],
                     "radial": coefficients[1]})
    print(f"pilot reproduction: {pair_df.session.nunique()} sessions, {len(pair_df)} pairs at different towers")
    print_rsa_stats(pd.DataFrame(rows))
