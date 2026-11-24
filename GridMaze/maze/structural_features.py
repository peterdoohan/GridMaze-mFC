"""
Structural features of a maze in place-direction space, generated from the maze graph by a few simple rules. Each
place-direction is a move between adjacent towers u -> v, either leaving tower u (node) or crossing the bridge between
them (edge). Features describe how a move relates to three kinds of landmark: dead ends (towers with one exit),
decision points (three or more exits) and the border (outer ring of towers).
    - towards / away: the move brings the animal closer to / further from the nearest dead end or decision point,
      weighted by how close it is (exp(-distance / length_scale), distance in towers along the maze)
    - cw / ccw: the clockwise / anticlockwise component of the move about the maze centre, along the border or
      weighted by proximity to decision points
These match the main patterns in the place-direction NMF components (place_direction/dimensionality_reduction.py)
and are used to test whether matched neurons keep their structural tuning across mazes
(analysis/unit_match/place_direction_population.py). This file also has heading and position covariates over the same
place-directions, so the features can't stand in for heading or position tuning.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import networkx as nx
from matplotlib import pyplot as plt

from GridMaze.maze import representations as mr
from GridMaze.maze import plotting as mp

# %% Place-direction moves


def get_place_direction_moves(simple_maze):
    """
    The move u -> v behind each place-direction, its position (tower centre, or bridge midpoint) and its tangential
    component about the maze centre (+1 = anticlockwise, -1 = clockwise, 0 = straight towards or away from the centre).
    Returns df [place-directions x (u, v, location_type, x, y, tangential)], index (maze_position, direction),
    u and v as simple maze tower coordinates.
    """
    label2coord = mr.get_maze_label2coord(simple_maze)
    direction2step = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
    maze_centre = (np.array(mr.MAZE_NODE_DIMENSIONS) - 1) / 2
    rows = []
    for maze_position, direction in mr.get_maze_place_direction_pairs(simple_maze):
        step = np.array(direction2step[direction])
        if "-" in maze_position:  # bridge: travelling from one end to the other
            end_1, end_2 = [np.array(c) for c in label2coord[maze_position]]
            u, v = (end_2, end_1) if tuple(end_1 - end_2) == tuple(step) else (end_1, end_2)
            location_type, position = "edge", (u + v) / 2
        else:  # tower: leaving it in this direction
            u = np.array(label2coord[maze_position])
            v = u + step
            location_type, position = "node", u.astype(float)
        # tangential component of the move about the maze centre (measured from the tower the move starts at)
        radius = u - maze_centre
        radius_length = np.linalg.norm(radius)
        tangential = (radius[0] * step[1] - radius[1] * step[0]) / radius_length if radius_length > 0 else 0.0
        rows.append(
            {
                "maze_position": maze_position,
                "direction": direction,
                "u": tuple(u),
                "v": tuple(v),
                "location_type": location_type,
                "x": position[0],
                "y": position[1],
                "tangential": tangential,
            }
        )
    return pd.DataFrame(rows).set_index(["maze_position", "direction"]).sort_index()


# %% Structural features


def get_structural_features_df(simple_maze, length_scale=1.5):
    """
    Rule-generated structural features over place-directions (see module docstring). length_scale in towers.
    Mazes without dead ends (rooms_maze) get all-zero dead end columns.
    Returns df [place-directions x (landmark, flow)], index (maze_position, direction).
    """
    moves_df = get_place_direction_moves(simple_maze)
    clockwise = (-moves_df.tangential).clip(lower=0)
    anticlockwise = moves_df.tangential.clip(lower=0)
    degree = dict(simple_maze.degree())
    landmarks = {
        "dead_end": [tower for tower, k in degree.items() if k == 1],
        "decision_point": [tower for tower, k in degree.items() if k >= 3],
    }
    features = {}
    for landmark, towers in landmarks.items():
        # distance (in towers) from every tower to the nearest landmark
        distance = nx.multi_source_dijkstra_path_length(simple_maze, set(towers), weight=None) if towers else {}
        d_u = moves_df.u.map(distance).astype(float)
        d_v = moves_df.v.map(distance).astype(float)
        d_location = np.where(moves_df.location_type == "node", d_u, (d_u + d_v) / 2)
        proximity = np.nan_to_num(np.exp(-d_location / length_scale))  # 0 if the maze has no such landmark
        features[(landmark, "towards")] = (d_v < d_u) * proximity
        features[(landmark, "away")] = (d_v > d_u) * proximity
        if landmark == "decision_point":
            features[(landmark, "cw")] = proximity * clockwise
            features[(landmark, "ccw")] = proximity * anticlockwise
    # border: moves between two towers on the outer ring
    edge_of_grid = max(mr.MAZE_NODE_DIMENSIONS) - 1
    on_border = lambda tower: min(tower) == 0 or max(tower) == edge_of_grid
    along_border = moves_df.u.map(on_border) & moves_df.v.map(on_border)
    features[("border", "cw")] = along_border * clockwise
    features[("border", "ccw")] = along_border * anticlockwise
    features_df = pd.DataFrame(features, index=moves_df.index).astype(float)
    features_df.columns.names = ["landmark", "flow"]
    return features_df


def get_heading_position_df(simple_maze):
    """
    Heading and coarse position covariates over place-directions: one dummy per direction x location type (node /
    edge, first dropped) plus x, y and their squared distances from the maze centre.
    Returns df [place-directions x covariates], index (maze_position, direction).
    """
    moves_df = get_place_direction_moves(simple_maze)
    heading = moves_df.index.get_level_values("direction") + "_" + moves_df.location_type
    covariates_df = pd.get_dummies(heading, drop_first=True).astype(float)
    covariates_df.index = moves_df.index
    maze_centre = (max(mr.MAZE_NODE_DIMENSIONS) - 1) / 2
    covariates_df["x"] = moves_df.x
    covariates_df["y"] = moves_df.y
    covariates_df["x2"] = (moves_df.x - maze_centre) ** 2
    covariates_df["y2"] = (moves_df.y - maze_centre) ** 2
    return covariates_df


# %% Plotting


def plot_structural_features(simple_maze, length_scale=1.5, cmap="Oranges", axes=None):
    """Plot each structural feature as a directed heatmap over the maze."""
    features_df = get_structural_features_df(simple_maze, length_scale)
    n_features = features_df.shape[1]
    if axes is None:
        f, axes = plt.subplots(1, n_features, figsize=(6 * n_features, 6))
    for ax, (landmark, flow) in zip(np.ravel(axes), features_df.columns):
        mp.plot_directed_heatmap(
            simple_maze,
            features_df[(landmark, flow)].copy(),
            ax,
            colormap=cmap,
            colorbar=False,
            silhouette_node_size=500,
            silhouette_edge_size=10,
            star_base_length=0.045,
            max_point_length=0.03,
        )
        ax.set_title(f"{landmark.replace('_', ' ')}: {flow}")
    return axes
