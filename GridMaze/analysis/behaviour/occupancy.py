"""
How well did animals sample each maze location, and each place-direction, in a session?

Spatial tuning is estimated within a session, so coverage is measured per session, on the frames used for
place-direction tuning (see processing/get_place_direction_metrics_df.py: navigation phase, not at the goal, < 30
steps from the goal). The tuning metric also drops frames when the animal is not moving; that filter is off here by
default (moving_only=True to match it exactly). For every place-direction bin, and every place (direction = "all"):
    time   : seconds spent in the bin
    visits : entries into the bin. Direction is the exit direction of a location visit (see
             processing/get_navigation_df.py), so it is fixed within a visit and a place-direction visit is
             simply a visit to that location.
    trials : trials with at least one visit
Plots average sessions within subject, then across subjects. Pass days_on_maze="late" for the last 7 days on each
maze, where most of the neural analyses are.

This file: per-session occupancy, the cross-session driver, then plots (occupancy maps per movement direction,
fraction of bins reaching x seconds / visits / trials per session).
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from joblib import Parallel, delayed

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.core import filter as filt
from GridMaze.maze import representations as mr
from GridMaze.maze import plotting as mp

# %% Occupancy


def get_session_occupancy_df(
    session,
    navigation_only=True,
    moving_only=False,
    exclude_time_at_goal=True,
    max_steps_to_goal=30,
    frame_rate=60,
):
    """
    Time, visits and trials (see module docstring) for every place-direction bin and every place (direction = "all")
    in one session. Unvisited bins are 0.
    Returns df [(maze_position, direction) x (time, visits, trials)]
    """
    # a visit = a run of frames at one location, numbered before filtering so pauses don't split visits
    place = session.navigation_df.maze_position.simple
    visit = (place != place.shift()).cumsum()
    navigation_df = filt.filter_navigation_rates_df(
        session.navigation_df, navigation_only, moving_only, exclude_time_at_goal, max_steps_to_goal
    )
    frames_df = pd.DataFrame(
        {
            "maze_position": navigation_df.maze_position.simple,
            "direction": navigation_df.cardinal_movement_direction,
            "trial": navigation_df.trial,
            "visit": visit.loc[navigation_df.index],
        }
    )
    # place-direction bins + place bins (direction = "all"); direction is NaN only for the session's first/last place
    frames_df = pd.concat([frames_df.dropna(subset=["direction"]), frames_df.assign(direction="all")])
    bins = ["maze_position", "direction"]
    grouped = frames_df.groupby(bins)
    occupancy_df = pd.DataFrame(
        {"time": grouped.size() / frame_rate, "visits": grouped.visit.nunique(), "trials": grouped.trial.nunique()}
    )
    # add unvisited bins
    simple_maze = session.simple_maze()
    all_bins = mr.get_maze_place_direction_pairs(simple_maze) + [(p, "all") for p in mr.get_maze_locations(simple_maze)]
    occupancy_df = occupancy_df.reindex(pd.MultiIndex.from_tuples(all_bins, names=bins), fill_value=0)
    return occupancy_df.sort_index()


def get_occupancy_df(subject_IDs="all", maze_names="all", days_on_maze="all", n_jobs=8, **session_kwargs):
    """
    get_session_occupancy_df for every session. Sessions are listed without data and each worker loads one
    navigation_df at a time. Sessions that fail to load are skipped (logged).
    n_goals: size of the session's goal set (24, or 12 in goal subset sessions).
    Returns df [(subject_ID, maze_name, day_on_maze, n_goals, maze_position, direction) x (time, visits, trials)]
    """
    sessions = gs.get_maze_sessions(subject_IDs, maze_names, days_on_maze, with_data=[])
    session_keys = [(s.subject_ID, s.maze_name, s.day_on_maze, len(s.goals)) for s in sessions]

    def _process_session(subject_ID, maze_name, day_on_maze):
        try:
            session = gs.get_maze_sessions([subject_ID], [maze_name], [day_on_maze], with_data=["navigation_df"])
            return get_session_occupancy_df(session, **session_kwargs)
        except Exception as e:
            print(f"Error processing {subject_ID} {maze_name} day {day_on_maze}: {e!r}")
            return None

    dfs = Parallel(n_jobs=n_jobs)(delayed(_process_session)(*key[:3]) for key in session_keys)
    key2df = {key: df for key, df in zip(session_keys, dfs) if df is not None}
    return pd.concat(key2df, names=["subject_ID", "maze_name", "day_on_maze", "n_goals"])


# %% Plotting


def plot_occupancy_maps(
    occupancy_df,
    subject_ID=None,
    measure="time",
    min_value=1,
    maze_names=("maze_1", "maze_2", "rooms_maze"),
    cmap="Blues",
    below_color="#e8743b",
    unavailable_color="silver",
    node_size=25,
    edge_size=4,
    axes=None,
):
    """
    Occupancy maps, one row per maze: place (all directions), then each movement direction (N, E, S, W; locations
    where that direction is not possible are shown in unavailable_color). Values are the session average for
    subject_ID, or the average of subject averages if subject_ID is None (per-session distributions: see
    plot_occupancy_cdfs). Log colour scale shared by all maps; bins below min_value (1 s inclusion threshold for
    time, 1 = unvisited for visits / trials) are shown in below_color.
    Returns axes [maze x (place, N, E, S, W)]
    """
    directions = ["all", "N", "E", "S", "W"]
    measure2label = {
        "time": "time per session (s)",
        "visits": "visits per session",
        "trials": "trials with a visit per session",
    }
    subject_df = occupancy_df[measure].groupby(["subject_ID", "maze_name", "maze_position", "direction"]).mean()
    if subject_ID is None:
        mean_df = subject_df.groupby(["maze_name", "maze_position", "direction"]).mean()
    else:
        mean_df = subject_df.loc[subject_ID]
    if axes is None:
        _, axes = plt.subplots(
            len(maze_names), len(directions), figsize=(1.6 * len(directions), 1.6 * len(maze_names)), squeeze=False
        )
    # single hue ramp without its lightest end (so low values stay clearly blue next to unavailable locations)
    colormap = mcolors.LinearSegmentedColormap.from_list("occupancy", plt.get_cmap(cmap)(np.linspace(0.35, 1, 256)))
    colormap = colormap.with_extremes(under=below_color, bad=below_color)  # bad = 0 on the log scale
    norm = mcolors.LogNorm(vmin=min_value, vmax=mean_df.loc[list(maze_names)].max())
    for maze_name, row_axes in zip(maze_names, axes):
        simple_maze = mr.get_simple_maze(maze_name)
        label2coord = mr.get_maze_label2coord(simple_maze)
        node_positions = nx.get_node_attributes(simple_maze, "position")
        for direction, ax in zip(directions, row_axes):
            mp.plot_simple_maze_silhouette(
                simple_maze, ax, color=unavailable_color, node_size=node_size, edge_size=edge_size
            )
            values = mean_df.loc[maze_name].xs(direction, level="direction")
            coord2color = dict(zip(values.index.map(label2coord), colormap(norm(values.to_numpy()))))
            nodes = [coord for coord in coord2color if coord in simple_maze.nodes]
            edges = [coord for coord in coord2color if coord not in simple_maze.nodes]
            nx.draw_networkx_edges(
                simple_maze, node_positions, edgelist=edges, edge_color=[coord2color[e] for e in edges],
                width=edge_size, ax=ax,
            )  # fmt: skip
            nx.draw_networkx_nodes(
                simple_maze, node_positions, nodelist=nodes, node_color=[coord2color[n] for n in nodes],
                edgecolors=[coord2color[n] for n in nodes], linewidths=1.5, node_size=node_size, node_shape="8",
                ax=ax,
            )  # fmt: skip
            ax.axis("off")
            if maze_name == maze_names[0]:
                ax.set_title({"all": "place", "N": "N ↑", "E": "E →", "S": "S ↓", "W": "W ←"}[direction], fontsize=9)
        row_axes[0].text(-0.1, 0.5, maze_name, transform=row_axes[0].transAxes, rotation=90, ha="right", va="center")
    cbar = axes[0][0].figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=colormap), ax=axes, shrink=0.4, aspect=15, pad=0.02
    )
    cbar.set_label(measure2label[measure])
    cbar.outline.set_visible(False)
    unit = {"time": "s", "visits": "visit", "trials": "trial"}[measure]
    cbar.ax.legend(
        handles=[
            Patch(color=below_color, label=f"< {min_value:g} {unit}"),
            Patch(color=unavailable_color, label="direction\nnot possible"),
        ],
        loc="upper left", bbox_to_anchor=(0, -0.06), frameon=False, fontsize=8, handlelength=1, handletextpad=0.4,
        borderaxespad=0,
    )  # fmt: skip
    return axes


def plot_occupancy_cdfs(
    occupancy_df,
    measures=("time", "visits", "trials"),
    level="place_direction",
    maze_names=("maze_1", "maze_2", "rooms_maze"),
    colors=("#257de0", "#f47230", "#00b894"),
    min_time=1,
    split_n_goals=False,
    axes=None,
):
    """
    Fraction of bins with at least x of each measure in a session, one panel per measure, one colour per maze.
    Session curves are averaged within subject, then mean ± SEM across subjects. Dashed line at min_time on the time
    panel (1 s place-direction tuning threshold, None to hide), with the % of bins reaching it printed per maze.
    split_n_goals: separate 24 goal (solid) and 12 goal (dashed) sessions.
    level: "place" or "place_direction".
    Returns axes [measure]
    """
    measure2label = {
        "time": "time per session (s)",
        "visits": "visits per session",
        "trials": "trials visited per session",
    }
    is_place = occupancy_df.index.get_level_values("direction") == "all"
    level_df = occupancy_df[is_place if level == "place" else ~is_place]
    if axes is None:
        _, axes = plt.subplots(1, len(measures), figsize=(2.6 * len(measures), 2.2), sharey=True, squeeze=False)
        axes = axes[0]
    for measure, ax in zip(measures, axes):
        values = level_df[measure]
        x = np.logspace(-1, np.log10(values.max()), 200) if measure == "time" else np.arange(1, values.max() + 1)
        print_time_stats = measure == "time" and min_time is not None
        if print_time_stats:
            x = np.union1d(x, [min_time])  # so the % of bins reaching min_time is read off the curves
            ax.axvline(min_time, color="k", linestyle="--", linewidth=1, alpha=0.5)
            print(f"{level} bins with >= {min_time:g} s per session (mean across subjects):")
        session_curves_df = values.groupby(["subject_ID", "maze_name", "n_goals", "day_on_maze"]).apply(
            lambda v: pd.Series((v.to_numpy()[:, None] >= x).mean(axis=0) * 100, index=x)
        ).unstack()  # [sessions x x]
        subject_cols = ["subject_ID", "maze_name", "n_goals"] if split_n_goals else ["subject_ID", "maze_name"]
        subject_curves_df = session_curves_df.groupby(subject_cols).mean()
        for maze_name, color in zip(maze_names, colors):
            maze_curves_df = subject_curves_df.xs(maze_name, level="maze_name")
            for n_goals, linestyle in [(24, "-"), (12, "--")] if split_n_goals else [(None, "-")]:
                curves_df = maze_curves_df.xs(n_goals, level="n_goals") if split_n_goals else maze_curves_df
                label = f"{maze_name}, {n_goals} goals" if split_n_goals else maze_name
                mean, sem = curves_df.mean(), curves_df.sem()
                ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.25, linewidth=0)
                ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=1.5, label=label)
                if print_time_stats:
                    pct = curves_df[min_time]
                    print(
                        f"  {label}: {pct.mean():.1f} ± {pct.sem():.1f}% (SEM), ± {pct.std():.1f}% (SD), n = {len(pct)}"
                    )
        ax.set_xscale("log")
        ax.set_xlim(x[0], x[-1])
        ticks = [t for t in (0.1, 1, 10, 100) if x[0] <= t <= x[-1]]
        ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.set_ylim(0, 102)
        ax.set_xlabel(measure2label[measure])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"{level.replace('_', '-')} bins\nwith at least x (%)")
    axes[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    return axes
