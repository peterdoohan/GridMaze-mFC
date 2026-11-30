""" """

# %% Imports
import json
import zlib
from cv2 import norm
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from GridMaze.maze import representations as mr
from GridMaze.maze import plotting as mp
from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import filter as filt

from GridMaze.analysis.place_direction.dimensionality_reduction import get_nmf_df, get_pca_df
from GridMaze.analysis.behaviour import synthetic_behaviour as sb
from GridMaze.analysis.navigation_strategies import habits as sh

# %% Global Variables

from GridMaze.paths import EXPERIMENT_INFO_PATH

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as input_file:
    SUBJECT_IDS = json.load(input_file)

# %%


def get_synthetic_behaviour_dimensionality_comparison(maze_name="maze_1"):
    results = []
    for subject in SUBJECT_IDS:
        print(subject)
        true_behaviour_df = get_maze_behavioural_sequences_df(
            subject_IDs=[subject],
            maze_name=maze_name,
            normalisation="length",
        )
        true_auc = pca_auc(true_behaviour_df.values)
        r = {"subject": subject, "true_auc": true_auc}
        for policy in ["random_diffusion", "forward_diffusion", "vector", "optimal"]:
            synthetic_behaviur_df = sb.get_synthetic_maze_behavioural_sequences_df(
                policy=policy,
                subject_IDs=[subject],
                maze_name=maze_name,
                normalisation="length",
            )
            synth_auc = pca_auc(synthetic_behaviur_df.values)
            r[f"{policy}_auc"] = synth_auc
        results.append(r)
    return pd.DataFrame(results)


def pca_auc(X):
    """
    returns the AUC of the PCA explained variance curve for a given matrix,
    not cross validated
    """
    pca = PCA(random_state=0)
    pca.fit(X)
    explained_variance = pca.explained_variance_ratio_
    cumsum = np.cumsum(explained_variance) / np.sum(explained_variance)
    auc = np.trapz(cumsum, dx=1 / len(explained_variance))
    return auc


# %% Functions


def plot_pca_components(population_tuning_df, simple_maze, n_components=8, cmap="coolwarm_r", axes=None):
    pca_df = get_pca_df(population_tuning_df, n_components)
    if axes is None:
        f, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 6))
    for i in range(n_components):
        c = pca_df[i]
        ax = axes[i]
        mp.plot_directed_heatmap(
            simple_maze,
            c,
            ax,
            colormap=cmap,
            allow_negative=True,
            silhouette_node_size=500,
            silhouette_edge_size=10,
            star_base_length=0.045,
            max_point_length=0.03,
        )
    return


def plot_nmf_components(behavioural_sequences_df, simple_maze, n_components=8, cmap="Blues", axes=None):
    """ """
    nmf_df = get_nmf_df(behavioural_sequences_df, n_components)
    if axes is None:
        f, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 6))
    for i in range(n_components):
        c = nmf_df[i]
        ax = axes[i]
        mp.plot_directed_heatmap(
            simple_maze,
            c,
            ax,
            colormap=cmap,
            silhouette_node_size=500,
            silhouette_edge_size=10,
            star_base_length=0.045,
            max_point_length=0.03,
        )
    return


def get_maze_behavioural_sequences_df(
    subject_IDs="all",
    maze_name="maze_1",
    late_sessions=True,
    sessions=None,
    max_steps_to_goal=30,
    normalisation=False,
    verbose=False,
):
    """
    Behavioural trials from all sessions from the given input, represented as binary vectors
    of place-directions visited on that trial. Similar to population_tuning_df (rows of cluster
    heatmaps) from place_direction/dimensionality_reduction.py
    """
    # if session objects are not input, generate them from input filters
    if sessions is None:
        days_on_maze = "late" if late_sessions else "all"
        if verbose:
            print("Loading sessions ...")
        sessions = gs.get_maze_sessions(
            subject_IDs=subject_IDs,
            maze_names=[maze_name],
            days_on_maze=days_on_maze,
            with_data=["trajectory_decisions_df"],
            must_have_data=True,
        )
    dfs = []
    for session in sessions:
        if verbose:
            print(session.name)
        dfs.append(get_session_behavioural_sequences(session, max_steps_to_goal, normalisation))
    output_df = pd.concat(dfs, axis=0, ignore_index=True)
    return output_df.sort_index(axis=1)


def get_session_behavioural_sequences(
    session,
    max_steps_to_goal=30,
    normalisation=False,
):
    """
    Behavioural sequences are binary vectors of place-direction pairs visited in each trial
    """
    place_direction2idx = {_pd: i for i, _pd in enumerate(mr.get_maze_place_direction_pairs(session.simple_maze()))}
    trajectories_df = session.trajectory_decisions_df
    trajectories_df = trajectories_df[(trajectories_df.trial_phase == "navigation")]
    trajectories_df = trajectories_df[(trajectories_df.maze_position.notnull())]
    trajectories_df = trajectories_df[(trajectories_df.action.notnull())]
    if max_steps_to_goal is not None:
        trajectories_df = trajectories_df[(trajectories_df.steps_to_goal.lt(max_steps_to_goal))]
    # loop over trials to construct sequence vectors (binary in each place-direction, 1 if visited)
    trials = trajectories_df.trial.unique()
    session_sequences = np.zeros((len(trials), len(place_direction2idx)), dtype=int)
    for i, trial in enumerate(trials):
        trial_df = trajectories_df[trajectories_df.trial == trial]
        place_direction_sequence = list(zip(trial_df.maze_position, trial_df.action))
        for j in place_direction_sequence:
            session_sequences[i, place_direction2idx[j]] += 1
    behaviour_df = pd.DataFrame(data=session_sequences, columns=pd.MultiIndex.from_tuples(place_direction2idx.keys()))
    behaviour_df = behaviour_df.sort_index(axis=1)
    if normalisation:
        if normalisation == "mean":
            behaviour_df = behaviour_df.div(behaviour_df.mean(axis=1), axis=0)
        elif normalisation == "length":
            behaviour_df = behaviour_df.div(behaviour_df.pow(2).sum(axis=1).pow(0.5), axis=0)
        elif normalisation == "max":
            behaviour_df = behaviour_df.div(behaviour_df.max(axis=1), axis=0)
        else:
            raise ValueError(f"Unknown normalisation method: {normalisation}")
    return behaviour_df


def get_session_get_behavioural_sequences_fr(
    session,
    navigation_only=True,
    moving_only=True,
    exclude_time_at_goal=True,
    max_steps_from_goal=30,
):
    """
    Behavioural sequences defined over frames not node-egde-node transitions as in get_behavioural_sequences
    Note same nav filter kwargs as used to generlate place-direction heatmaps
    """
    place_direction2idx = {_pd: i for i, _pd in enumerate(mr.get_maze_place_direction_pairs(session.simple_maze()))}
    navigation_df = session.navigation_df
    navigation_df = filt.filter_navigation_rates_df(
        navigation_df,
        navigation_only,
        moving_only,
        exclude_time_at_goal,
        max_steps_from_goal,
    )
    # filter edge cases that lack place-direction information
    navigation_df = navigation_df[navigation_df.maze_position.simple.notnull()]
    navigation_df = navigation_df[navigation_df.cardinal_movement_direction.notnull()]
    trials = navigation_df.trial.unique()
    # build binary reps of trails in place-direction space
    session_sequences = np.zeros((len(trials), len(place_direction2idx)), dtype=int)
    for i, trial in enumerate(trials):
        trial_df = navigation_df[navigation_df.trial == trial]
        place_direction_sequence = list(zip(trial_df.maze_position.simple, trial_df.cardinal_movement_direction))
        for j in place_direction_sequence:
            session_sequences[i, place_direction2idx[j]] += 1
    behaviour_df = pd.DataFrame(
        data=np.vstack(session_sequences),
        columns=pd.MultiIndex.from_tuples(place_direction2idx.keys()),
    )
    return behaviour_df.sort_index(axis=1)


# %% Real and synthetic trials cut the same way


def get_session_harmonised_sequences(
    session,
    policies=("optimal", "vector", "forward_diffusion", "random_diffusion", "habit"),
    window=28,
    seed=0,
    subject_decisions_df=None,
    max_node_steps=10_000,
):
    """
    Place-directions visited per trial (counts) for true behaviour and synthetic policies, all cut the same way: the
    last `window` place-directions before the goal node, starting on a node and without the action at the goal.
    Trials are kept if they end at the goal and pass at least one node before it. Synthetic trials are walks from the
    first node of the real trial to its goal (sb.walk_to_goal), one per real trial, so every behaviour has the same
    rows; a walk that does not reach the goal within max_node_steps contributes its first `window` place-directions.
    "habit" uses the habit values of navigation_strategies/habits.py: P(action | previous node, node) (and
    P(action | node) for the first step) from the subject's other sessions on this maze.
    seed: walks depend only on (seed, session, policy), not on the order sessions are processed in.
    Returns df [(behaviour, trial, reached_goal) x place-directions]
    """
    simple_maze = session.simple_maze()
    place_directions = sorted(mr.get_maze_place_direction_pairs(simple_maze))
    place_direction2idx = {_pd: i for i, _pd in enumerate(place_directions)}
    # real trials: first node, goal and the place-directions in the window before the goal
    trajectories_df = session.trajectory_decisions_df
    trajectories_df = trajectories_df[(trajectories_df.trial_phase == "navigation")]
    trajectories_df = trajectories_df[trajectories_df.maze_position.notnull() & trajectories_df.action.notnull()]
    trials = []  # (trial, first node, goal, place-directions in window)
    for trial, trial_df in trajectories_df.groupby("trial", sort=True):
        trial_df = trial_df.sort_values("time")
        goal = trial_df.goal.iloc[0]
        nodes = [p for p in trial_df.maze_position if "-" not in p]
        if trial_df.steps_to_goal.iloc[-1] != 0 or trial_df.maze_position.iloc[-1] != goal:
            continue  # did not end at the goal
        if len(nodes) == 0 or nodes[0] == goal:
            continue
        window_df = trial_df[trial_df.steps_to_goal.between(1, window)]
        if "-" in window_df.maze_position.iloc[0]:  # start on a node
            window_df = window_df.iloc[1:]
        if len(window_df) > 0:
            trials.append((trial, nodes[0], goal, list(zip(window_df.maze_position, window_df.action))))
    # synthetic trials: walks from the same first node to the same goal
    node_exits = sb.get_node_exits(simple_maze)
    coord2label = nx.get_node_attributes(simple_maze, "label")
    node_steps = {
        coord2label[a]: {coord2label[b]: n for b, n in steps.items()}
        for a, steps in nx.all_pairs_shortest_path_length(simple_maze)
    }
    positions = {
        **{coord2label[n]: p for n, p in nx.get_node_attributes(simple_maze, "position").items()},
        **{simple_maze.edges[e]["label"]: simple_maze.edges[e]["position"] for e in simple_maze.edges},
    }
    habit_values = None
    if "habit" in policies:
        if subject_decisions_df is None:
            subject_decisions_df = sh.get_subject_decisions_df(session.subject_ID)
        # first step: action counts per node in the other sessions (as sh.get_habit_values_no_history, which fails
        # when a node's exit was never taken; walk_to_goal normalises the counts)
        other_sessions_df = subject_decisions_df[
            (subject_decisions_df.maze_name == session.maze_name) & (subject_decisions_df.session_name != session.name)
        ]
        values = sh.get_habit_values_df(session, subject_decisions_df, n_history=1).habit_value
        habit_values = ({}, {})
        for (node, action), count in other_sessions_df.groupby(["maze_position", "action"]).size().items():
            habit_values[0].setdefault(node, {})[action] = count
        for (previous_node, node, action), p in values.items():
            habit_values[1].setdefault((previous_node, node), {})[action] = p
    index, sequences = [], []
    for trial, _, _, visited in trials:
        index.append(("true_behaviour", trial, True))
        sequences.append(visited)
    for policy in policies:
        rng = np.random.default_rng([seed, zlib.crc32(f"{session.name}_{policy}".encode())])
        for trial, first_node, goal, _ in trials:
            visited, reached_goal = sb.walk_to_goal(
                first_node,
                goal,
                policy,
                node_exits,
                rng,
                node_steps_to_goal={node: steps[goal] for node, steps in node_steps.items()},
                positions=positions,
                habit_values=habit_values,
                max_node_steps=max_node_steps,
            )
            index.append((policy, trial, reached_goal))
            sequences.append(visited[-window:] if reached_goal else visited[:window])
    counts = np.zeros((len(sequences), len(place_directions)), dtype=int)
    for i, visited in enumerate(sequences):
        for place_direction in visited:
            counts[i, place_direction2idx[place_direction]] += 1
    return pd.DataFrame(
        counts,
        index=pd.MultiIndex.from_tuples(index, names=["behaviour", "trial", "reached_goal"]),
        columns=pd.MultiIndex.from_tuples(place_directions, names=["maze_position", "direction"]),
    )
