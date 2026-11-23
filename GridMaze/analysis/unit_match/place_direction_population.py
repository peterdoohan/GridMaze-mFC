"""
Do neurons matched across mazes keep their tuning to maze structure when the structure moves? Going from maze_1 to
maze_2, about half the dead ends and decision points move, so some place-directions keep their location but change
their structural role (e.g. a corridor that led to a dead end now leads to a junction). For each matched neuron we fit
its maze A place-direction map with rule-generated structural features (maze/structural_features.py), then predict its
maze B map three ways on the place-directions shared by both mazes:
    - allocentric: its maze A rate at the same place-direction
    - old role: its fitted structural map in maze A, at the same place-direction
    - new role: the same structural weights applied to maze B's features
Old and new role are equally smooth and differ only in which maze's layout they use. A pooled regression of maze B
maps on the three predictions asks whether structural tuning is re-expressed on the new layout (new role weight),
over and above allocentric carry-over. Significance comes from a bootstrap over animals with neuron identity shuffled
within animal as the null. The rooms maze is left out: its towers inside rooms have 3-4 exits without being real
decision points, and it has no dead ends.
In this file: matched maps (tracked neurons), the transfer regression, bootstrap statistics and plotting.
Cell-level remapping (cross-maze map correlations) is in place_direction.py.
@peterdoohan
"""

# %% Imports
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import zscore
from sklearn.linear_model import Ridge

from GridMaze.maze import representations as mr
from GridMaze.maze import structural_features as sf
from GridMaze.analysis.place_direction import bases as pdb
from GridMaze.analysis.unit_match import get_across_maze_matches as umm

# %% Matched maps


def get_matched_maps_df(maze_pair=("maze_1", "maze_2"), min_split_half_corr=0.3):
    """
    Place-direction maps of neurons matched across a maze pair. UnitMatch pairs single units across every pair of
    valid days (get_across_maze_matches.py), so one neuron can appear in many pairs. Pairs where both units pass the
    place-direction split-half filter are joined into tracks (connected components of the match graph), tracks with
    two clusters from the same session (likely merges) are dropped, and each track's maps are averaged over its
    clusters in each maze. Maps come from the cached heatmaps in place_direction/bases.py (same filters as the paper's
    place-direction heatmaps, single units only), with unvisited place-directions filled with the map mean.
    Returns df [tracks x (maze, maze_position, direction)], index (subject_ID, track), each track named by its first
    maze A cluster.
    """
    maze_A, maze_B = maze_pair
    heatmaps = {maze: pdb.get_pd_heatmaps_df(maze) for maze in maze_pair}
    maps_by_maze = {maze: heatmaps[maze].drop(columns=pdb.METADATA_COLS, level=0) for maze in maze_pair}
    rows, index = [], []
    for subject_ID in sorted(heatmaps[maze_A][("subject_ID", "")].unique()):
        matches = umm.get_cross_maze_matches(
            subject_ID,
            maze_pair,
            single_units=True,
            tuning_metric="place_direction",
            min_split_half_corr=min_split_half_corr,
        )
        if matches is None:
            continue
        matches = [(a, b) for a, b in matches if a in heatmaps[maze_A].index and b in heatmaps[maze_B].index]
        match_graph = nx.Graph([((maze_A, a), (maze_B, b)) for a, b in matches])
        for track in nx.connected_components(match_graph):
            clusters = {maze: sorted(c for m, c in track if m == maze) for maze in maze_pair}
            # two clusters from the same session are likely a merge of two neurons
            sessions = pd.concat([heatmaps[maze].loc[clusters[maze], ("session_name", "")] for maze in maze_pair])
            if sessions.duplicated().any():
                continue
            maps = [maps_by_maze[maze].loc[clusters[maze]].mean() for maze in maze_pair]
            maps = [m.fillna(m.mean()) for m in maps]
            rows.append(pd.concat(maps, keys=maze_pair))
            index.append((subject_ID, clusters[maze_A][0]))
    matched_maps_df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["subject_ID", "track"]))
    matched_maps_df.columns.names = ["maze", "maze_position", "direction"]
    return matched_maps_df.sort_index(axis=1)


# %% Transfer regression


def get_transfer_df(
    matched_maps_df, maze_A="maze_1", maze_B="maze_2", length_scale=1.5, alpha=1.0, heading_position_covariates=False
):
    """
    Allocentric, old role and new role predictions of each matched neuron's maze B map, on the place-directions shared
    by both mazes (see module docstring). Maps are z-scored per neuron, structural weights come from a ridge fit of the
    maze A map on standardised features (alpha), and maze B firing and predictions are z-scored per neuron over the
    shared place-directions. With heading_position_covariates, heading and position (sf.get_heading_position_df) are
    also in the maze A fit (and dropped from the predictions), and are regressed out of maze B firing and predictions
    per neuron.
    Returns df [neurons x shared place-directions (long)] with columns firing, allocentric, old_role, new_role, index
    (subject_ID, track, maze_position, direction).
    """
    maps = {maze: matched_maps_df[maze] for maze in (maze_A, maze_B)}
    simple_mazes = {maze: mr.get_simple_maze(maze) for maze in (maze_A, maze_B)}
    features = {
        maze: sf.get_structural_features_df(simple_mazes[maze], length_scale).loc[maps[maze].columns] for maze in maps
    }
    keep = features[maze_A].columns[(features[maze_A].std() > 0) & (features[maze_B].std() > 0)]
    mean, sd = features[maze_A][keep].mean(), features[maze_A][keep].std()
    # structural weights from the maze A maps
    X_A = (features[maze_A][keep] - mean) / sd
    if heading_position_covariates:
        covariates_A = sf.get_heading_position_df(simple_mazes[maze_A]).loc[X_A.index]
        X_A = pd.concat([X_A, (covariates_A - covariates_A.mean()) / covariates_A.std()], axis=1)
    Z = {maze: pd.DataFrame(zscore(maps[maze].values, axis=1), columns=maps[maze].columns) for maze in maps}
    weights = Ridge(alpha=alpha).fit(X_A.values, Z[maze_A].values.T).coef_[:, : len(keep)]  # [neurons x features]
    # predictions on the shared place-directions
    shared = maps[maze_A].columns.intersection(maps[maze_B].columns)
    columns = {
        "firing": Z[maze_B][shared].values,
        "allocentric": Z[maze_A][shared].values,
        "old_role": (((features[maze_A].loc[shared, keep] - mean) / sd).values @ weights.T).T,
        "new_role": (((features[maze_B].loc[shared, keep] - mean) / sd).values @ weights.T).T,
    }
    if heading_position_covariates:  # regress heading and position out of each neuron's firing and predictions
        covariates = sf.get_heading_position_df(simple_mazes[maze_B]).loc[shared].values
        covariates = np.column_stack([np.ones(len(shared)), covariates])
        residualiser = np.eye(len(shared)) - covariates @ np.linalg.pinv(covariates)
        columns = {name: M @ residualiser.T for name, M in columns.items()}
    index = pd.MultiIndex.from_tuples(
        [(*neuron, *place_direction) for neuron in matched_maps_df.index for place_direction in shared],
        names=["subject_ID", "track", "maze_position", "direction"],
    )
    return pd.DataFrame({name: zscore(M, axis=1).ravel() for name, M in columns.items()}, index=index)


def fit_transfer_regression(transfer_df, predictors=("allocentric", "old_role", "new_role")):
    """Pooled OLS (with intercept) of maze B firing on the predictions, over all neurons and place-directions."""
    X = np.column_stack([np.ones(len(transfer_df)), transfer_df[list(predictors)].values])
    betas = np.linalg.lstsq(X, transfer_df.firing.values, rcond=None)[0][1:]
    return pd.Series(betas, index=list(predictors))


# %% Statistics


def get_bootstrap_df(matched_maps_df, n_bootstraps=10_000, n_shuffles=50, seed=0, **transfer_kwargs):
    """
    Bootstrap over animals of the transfer regression betas, averaged over both directions (maze_1 -> maze_2 and
    maze_2 -> maze_1). Each sample draws animals with replacement and pools their neurons (repeats included). Its null
    uses the same animals with maze B firing shuffled across neurons within each animal copy, averaged over n_shuffles
    (n_shuffles=1 gives one shuffle per sample). Regressions are solved from per-neuron cross-products, so each is a
    4 x 4 solve. transfer_kwargs go to get_transfer_df (e.g. heading_position_covariates).
    Returns df [bootstraps x (condition, predictor)], condition real or shuffled.
    """
    rng = np.random.default_rng(seed)
    predictors = ["allocentric", "old_role", "new_role"]
    subjects = matched_maps_df.index.get_level_values("subject_ID").values
    animals = np.unique(subjects)
    neurons = {animal: np.where(subjects == animal)[0] for animal in animals}
    # per direction and animal: summed X'X, summed X'y (real pairing) and X'y for every pair of neurons (n, m)
    cross_products = []
    for maze_A, maze_B in [("maze_1", "maze_2"), ("maze_2", "maze_1")]:
        transfer_df = get_transfer_df(matched_maps_df, maze_A, maze_B, **transfer_kwargs)
        X = transfer_df[predictors].values.reshape(len(matched_maps_df), -1, len(predictors))
        X = np.concatenate([np.ones(X.shape[:2] + (1,)), X], axis=2)  # intercept
        y = transfer_df.firing.values.reshape(len(matched_maps_df), -1)
        XtX = {animal: np.einsum("nsi,nsj->ij", X[i], X[i]) for animal, i in neurons.items()}
        Xty = {animal: np.einsum("nsi,ms->nmi", X[i], y[i]) for animal, i in neurons.items()}
        cross_products.append((XtX, Xty))
    rows = []
    for _ in range(n_bootstraps):
        drawn = rng.choice(animals, size=len(animals), replace=True)
        real, shuffled = [], []
        for XtX, Xty in cross_products:
            A = sum(XtX[animal] for animal in drawn)
            b_real = sum(np.einsum("nni->i", Xty[animal]) for animal in drawn)
            b_shuffled = 0
            for animal in drawn:  # an independent set of within-animal shuffles for each copy of an animal
                n = len(neurons[animal])
                perms = np.argsort(rng.random((n_shuffles, n)), axis=1)
                b_shuffled = b_shuffled + Xty[animal][np.arange(n), perms].sum(axis=1).mean(axis=0)
            real.append(np.linalg.solve(A, b_real)[1:])
            shuffled.append(np.linalg.solve(A, b_shuffled)[1:])  # = mean of shuffled betas (linear in X'y)
        rows.append([*np.mean(real, axis=0), *np.mean(shuffled, axis=0)])
    columns = pd.MultiIndex.from_product([["real", "shuffled"], predictors], names=["condition", "predictor"])
    return pd.DataFrame(rows, columns=columns).rename_axis("bootstrap")


def get_bootstrap_stats(bootstrap_df, interval=95):
    """
    Per predictor (plus new_role - old_role): median and interval of real betas, median shuffled beta, and the paired
    difference real - shuffled with its median, interval and one-sided p (fraction of bootstraps with difference <= 0).
    Returns df [predictors x stats].
    """
    real, shuffled = bootstrap_df["real"].copy(), bootstrap_df["shuffled"].copy()
    for df in (real, shuffled):
        df["new_minus_old"] = df.new_role - df.old_role
    difference = real - shuffled
    low, high = (100 - interval) / 200, 1 - (100 - interval) / 200
    return pd.DataFrame(
        {
            "real_median": real.median(),
            "real_low": real.quantile(low),
            "real_high": real.quantile(high),
            "shuffled_median": shuffled.median(),
            "difference_median": difference.median(),
            "difference_low": difference.quantile(low),
            "difference_high": difference.quantile(high),
            "p": (difference <= 0).mean(),
        }
    )
