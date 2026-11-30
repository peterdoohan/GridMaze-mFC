"""
Permuted place-direction heatmaps: tuning recomputed after circularly shifting each session's spike rates relative to
behaviour, which keeps occupancy and firing rates but breaks the link between firing and place-direction.
@peterdoohan

This file generates the permuted heatmaps (saved per maze to RESULTS_DIR, all clusters, so they are matched to the
filtered real data at analysis time) and loads them. They are used as a null in efficient_coding.py
(get_variance_explained, comparisons "permuted_heatmaps" and "neurons_explain_behaviour").
"""

# %% Imports
import pandas as pd
from joblib import Parallel, delayed

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import permute
from GridMaze.analysis.place_direction import dimensionality_reduction as pdr

# %% Global Variables
from GridMaze.paths import RESULTS_PATH

RESULTS_DIR = RESULTS_PATH / "place_direction" / "permuted_heatmaps"

MAZE_NAMES = ["maze_1", "maze_2", "rooms_maze"]


# %% load data from disk


def load_permuted_place_direction_heatmaps(
    maze_name,
    subject_IDs="all",
    normalisation="length",
    n_permutations="all",
):
    """
    later add options to fill nans and normalise at this level
    """
    save_path = RESULTS_DIR / f"{maze_name}.parquet"
    if not save_path.exists():
        raise FileNotFoundError(f"Permuted place direction heatmaps for {maze_name} not found at {save_path}.")
    df = pd.read_parquet(save_path)
    if not subject_IDs == "all":
        df = df.loc[:, subject_IDs, :]
    if normalisation:
        if normalisation == "mean":
            df = df.div(df.mean(axis=1), axis=0)
        elif normalisation == "length":
            df = df.div(df.pow(2).sum(axis=1).pow(0.5), axis=0)
        elif normalisation == "max":
            df = df.div(df.max(axis=1), axis=0)
        else:
            raise ValueError(f"Unknown normalisation method: {normalisation}")
    if n_permutations != "all":
        assert isinstance(n_permutations, int)
        df = df[df.index.get_level_values(2) < n_permutations]

    return df


# %% Generate permuted heatmap functions


def populate_permuted_place_direction_heatmaps(n_permutation=100, max_jopbs=5, verbose=True, overwrite=False):
    """
    Note that place_direction heatmaps are saved out normalised to length one, should
    remove this a repopulation TODO
    """

    for maze in MAZE_NAMES:
        save_path = RESULTS_DIR / f"{maze}.parquet"
        if save_path.exists() and not overwrite:
            if verbose:
                print(f"File {save_path} already exists. Skipping.")
            continue
        else:
            if verbose:
                print(f"Generating permuted place direction heatmaps for {maze} ...")
        permuted_heatmaps_df = get_permuted_population_place_direction_tuning(
            maze, n_permutation, verbose=verbose, max_jobs=max_jopbs
        )
        permuted_heatmaps_df.to_parquet(save_path)
    return print(f"Permuted place direction heatmaps saved to {RESULTS_DIR}.")


def get_permuted_population_place_direction_tuning(
    maze_name="maze_1",
    n_permutations=15,
    late_sessions=False,
    verbose=True,
    max_jobs=15,
):
    """ """
    # if session objects are not input, generate them from input filters
    days_on_maze = "late" if late_sessions else "all"
    if verbose:
        print("Loading sessions ...")
    sessions = gs.get_maze_sessions(
        subject_IDs="all",
        maze_names=[maze_name],
        days_on_maze=days_on_maze,
        with_data=[
            "navigation_df",
            "navigation_spike_rates_df",
            "cluster_metrics",
            "cluster_place_direction_tuning_metrics",
        ],
        must_have_data=True,
    )

    permuted_dfs = Parallel(n_jobs=max_jobs)(
        delayed(_process_permutation)(sessions, i, verbose) for i in range(n_permutations)
    )
    output_df = pd.concat(permuted_dfs, axis=0)
    return output_df


def _process_permutation(sessions, i, verbose):
    """ """
    if verbose:
        print(f"permutation {i}")
    dfs = []
    for session in sessions:
        if verbose:
            print(session.name)
        df = get_session_permuted_place_direction_tuning(session)
        if df is None:
            continue  # not pd tuned clusters
        df.index.name = "cluster_unique_ID"
        df[("subject_ID", "")] = session.subject_ID
        df[("permutation", "")] = i
        df.set_index(["subject_ID", "permutation"], append=True, inplace=True)
        dfs.append(df)
    pop_pd_tuning_df = pd.concat(dfs, axis=0)
    return pop_pd_tuning_df


def get_session_permuted_place_direction_tuning(session):
    # load data
    navigation_df = session.navigation_df
    rates_df = session.navigation_spike_rates_df
    # circularly permute spikes relative to behaviour
    _rates_df = permute.random_circular_shift(rates_df)
    # get place_direction heatmaps from permuted data
    navigation_rates_df = pd.concat([navigation_df, _rates_df.reset_index(drop=True)], axis=1)
    place_direction_tuning = pdr.get_session_place_direction_tuning(
        session,
        navigation_rates_df,
        fill_nans="mean",
        normalisation=False,
        place_direction_tuned=False,  # do all cluster filtering after the fact
        min_split_corr=None,  # better to match units to filtered real data at time of analysis
    )
    return place_direction_tuning
