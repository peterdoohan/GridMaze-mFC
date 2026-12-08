"""
Variance in place-direction tuning explained by the principal components of behaviour, version 2
@peterdoohan

Same question as efficient_coding.py: how much of the variance in held-out neurons' place-direction tuning lies along
the first k principal components of behaviour (cumulative variance explained curve, CVE, and its AUC), compared
between true behaviour, synthetic behaviour and the neurons' own components. What differs here:
    Cross-half variance: each neuron has one tuning map from odd and one from even trials, and the variance along a
        component is the product of the two maps' projections. Tuning shared by the halves survives, estimation noise
        averages out. Place-directions not sampled in a half-session contribute nothing (no mean filling).
    Segment subspace: a path leaving a node in a direction always enters the edge that follows, so behaviour only
        varies along (node exit + edge) sums. Tuning and behaviour are projected onto these sums, which leaves out
        node-vs-edge tuning differences that no behaviour can explain.
    Same trial cut for true and synthetic behaviour, with synthetic walks from the real first node to the goal, and
        a goal-agnostic habit policy (bdr.get_session_harmonised_sequences).
    Leave-one-session-out within subject: components and centring means come from the subject's other sessions.
The variance captured per component is stored per subject and held-out session (get_variance_explained_stats) and
only summed to give curves and AUCs (get_variance_explained), either per subject (t-tests across subjects) or for
bootstrap resamples of subjects (plots and stats of efficient_coding.py). Each of the first three changes can be
switched off to get back to the construction of efficient_coding.py.
Two directions:
    "forward": components of behaviour (and of the other sessions' neurons, "neural_data") explaining held-out
        neurons.
    "reverse": components of the other sessions' neurons explaining held-out behaviour, compared with the
        behaviour's own components from the other sessions (the best k-dimensional linear summary, "behaviour").
Efficiency (get_efficiency) = (AUC - chance) / (AUC of the explained data's own components from the other sessions -
chance): forward, relative to the other sessions' neurons (share of the reproducible neural structure captured);
reverse, relative to the behaviour's own components, so behaviours of different dimensionality are on one scale.
Permuted heatmaps and cross-subject similarity stay in efficient_coding.py.
"""

# %% Imports
import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import linalg
from scipy.stats import ttest_rel

from GridMaze.maze import representations as mr
from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.place_direction import dimensionality_reduction as pdr
from GridMaze.analysis.place_direction import efficient_coding as ec
from GridMaze.analysis.behaviour import dimensionality_reduction as bdr
from GridMaze.analysis.behaviour import synthetic_behaviour as sb
from GridMaze.analysis.navigation_strategies import habits as sh

# %% Global Variables

from GridMaze.paths import RESULTS_PATH

RESULTS_DIR = RESULTS_PATH / "place_direction" / "efficient_coding2"

CONDITION_COLORS = {
    "neural_data": "red",
    "true_behaviour": "blue",
    "habit": "purple",
    "optimal": "deepskyblue",
    "vector": "olive",
    "forward_diffusion": "darkorange",
    "random_diffusion": "grey",
}


# %% Input data


def get_input_data(
    maze_name,
    policies=("optimal", "vector", "forward_diffusion", "random_diffusion", "habit"),
    window=28,
    late=False,
    max_steps_to_goal=30,
    min_split_corr=0.3,
    seed=0,
    verbose=False,
    save=False,
):
    """
    Place-direction tuning and behaviour of every session with place-direction tuned neurons, loaded one session at a
    time.
    neurons_df: firing rate maps (not normalised, NaN where not sampled) from all, odd and even trials, with at least
    0.5 s (all) or 0.25 s (odd, even) of occupancy per place-direction.
    behaviour_df: place-directions visited per trial (counts). cut "harmonised": true behaviour and `policies` cut
    the same way (bdr.get_session_harmonised_sequences). cut "paper": as efficient_coding.get_input_data (true
    behaviour and the four synthetic policies of synthetic_behaviour.py, which are cut differently; reached_goal is
    not defined for this cut and set to True).
    Returns neurons_df [(subject_ID, session, cluster_unique_ID, trials) x place-directions],
            behaviour_df [(subject_ID, session, cut, behaviour, trial, reached_goal) x place-directions]
    """
    save_paths = [RESULTS_DIR / "input_data" / f"{maze_name}_{name}.parquet" for name in ["neurons", "behaviour"]]
    if not save and all(path.exists() for path in save_paths):
        return [pd.read_parquet(path) for path in save_paths]
    random.seed(seed)  # the policies of synthetic_behaviour.py (paper cut) use the global seeds
    np.random.seed(seed)
    neurons, behaviour = {}, {}
    for subject in ec.SUBJECT_IDS:
        subject_decisions_df = sh.get_subject_decisions_df(subject)
        days = [
            session.day_on_maze
            for session in gs.get_maze_sessions(
                subject_IDs=[subject],
                maze_names=[maze_name],
                days_on_maze="late" if late else "all",
                with_data=["cluster_place_direction_tuning_metrics"],
            )
        ]
        for day in days:
            session = gs.get_maze_sessions(
                subject_IDs=[subject],
                maze_names=[maze_name],
                days_on_maze=[day],
                with_data=[
                    "navigation_df",
                    "navigation_spike_rates_df",
                    "trajectory_decisions_df",
                    "cluster_metrics",
                    "cluster_place_direction_tuning_metrics",
                ],
            )
            if not isinstance(session, gs.MazeSession):  # session without all data
                continue
            if verbose:
                print(session.name)
            # tuning maps from all, odd and even trials
            navigation_rates_df = session.get_navigation_activity_df(
                type="rates", cluster_kwargs={"single_units": True, "multi_units": False}
            )
            trial = navigation_rates_df[("trial", "")]
            maps = {
                trials: pdr.get_session_place_direction_tuning(
                    session,
                    navigation_rates_df=rates_df,
                    fill_nans=False,
                    normalisation=False,
                    min_split_corr=min_split_corr,
                    minimum_occupancy=minimum_occupancy,
                    max_steps_from_goal=max_steps_to_goal,
                )
                for trials, rates_df, minimum_occupancy in [
                    ("all", navigation_rates_df, 0.5),
                    ("odd", navigation_rates_df[trial % 2 == 1], 0.25),
                    ("even", navigation_rates_df[trial % 2 == 0], 0.25),
                ]
            }
            if maps["all"] is None:  # no place-direction tuned neurons
                continue
            neurons[(subject, session.name)] = pd.concat(maps, names=["trials", "cluster_unique_ID"]).swaplevel()
            # behaviour
            paper_cut = {"true_behaviour": bdr.get_session_behavioural_sequences(session, max_steps_to_goal)}
            for policy in ["random_diffusion", "forward_diffusion", "vector", "optimal"]:
                paper_cut[policy] = sb.get_session_synthetic_behavioural_sequences(
                    session, policy=policy, max_steps=max_steps_to_goal
                )
            paper_cut = pd.concat({True: pd.concat(paper_cut)}, names=["reached_goal", "behaviour", "trial"])
            harmonised = bdr.get_session_harmonised_sequences(session, policies, window, seed, subject_decisions_df)
            paper_cut.columns.names = harmonised.columns.names
            behaviour[(subject, session.name)] = pd.concat(
                {"harmonised": harmonised, "paper": paper_cut.reorder_levels(harmonised.index.names)}, names=["cut"]
            )
            del session, navigation_rates_df
    neurons_df = pd.concat(neurons, names=["subject_ID", "session"])
    behaviour_df = pd.concat(behaviour, names=["subject_ID", "session"])
    if save:
        save_paths[0].parent.mkdir(parents=True, exist_ok=True)
        neurons_df.to_parquet(save_paths[0])
        behaviour_df.to_parquet(save_paths[1])
    return neurons_df, behaviour_df


# %% Variance captured per component


def get_segment_basis(simple_maze, place_directions):
    """
    Orthonormal basis of the place-direction patterns that behaviour can vary along: one column per (node, exit
    direction), with equal weight on the node's exit and on the edge it leads onto in the same direction.
    Returns array [n_place_directions, n_place_directions / 2]
    """
    place_direction2idx = {place_direction: i for i, place_direction in enumerate(place_directions)}
    node_exits = sb.get_node_exits(simple_maze)
    segments = [(node, edge, action) for node, exits in node_exits.items() for action, (_, edge) in exits.items()]
    S = np.zeros((len(place_directions), len(segments)))
    for i, (node, edge, action) in enumerate(segments):
        S[[place_direction2idx[(node, action)], place_direction2idx[(edge, action)]], i] = 1 / np.sqrt(2)
    return S


def get_variance_explained_stats(
    maze_name,
    direction="forward",
    input_data=None,
    cross_half=True,
    segment_subspace=True,
    trial_cut="harmonised",
    centring="self",
    n_shuffles=10,
    seed=0,
    verbose=False,
    save=False,
):
    """
    Variance captured by each principal component, for every subject and held-out session. Components and centring
    means come from the subject's other sessions. Rows of all matrices are normalised to unit length. Components past
    the rank of the explaining data have no defined order, so the variance they capture together is spread evenly
    over them.
    direction: "forward", variance of the held-out neurons captured by the components of behaviour (true and
    synthetic) and of the subject's other neurons ("neural_data"). "reverse", variance of the held-out behaviour (each
    condition, centred by its mean in the other sessions) captured by the components of the other sessions' neurons,
    and by the behaviour's own components from the other sessions (neurons="behaviour").
    cross_half: neural variance (forward) or neural components (reverse) from products of the odd- and even-trial
    tuning maps, with place-directions not sampled in either half set to zero after centring. If False: the
    all-trial map, unsampled place-directions filled with the neuron's mean rate (efficient_coding.py).
    segment_subspace: project tuning and behaviour onto get_segment_basis.
    trial_cut: "harmonised" or "paper" (see get_input_data).
    centring: "self", the explained data centred by the mean of the same data type in the subject's other sessions,
    or "explaining", by the mean of the explaining data (efficient_coding.py): forward, held-out neurons centred by the
    behaviour's (or other neurons') mean; reverse, held-out behaviour explained by neural components centred by the
    other sessions' neurons' mean (the behaviour's own components always use the behaviour's mean).
    Shuffled neurons keep each neuron's rates but move them between place-directions (averaged over n_shuffles): across
    the directions of each place ("direction_shuffled") or across places of the same type (node or edge) and visit
    frequency ("place_shuffled"). Only sampled place-directions are moved, the same way in both halves.
    Neurons without spikes in one of the maps used are left out (one neuron, rooms_maze).
    Results are saved and loaded per construction (direction, trial_cut, cross_half, segment_subspace, centring;
    with the n_shuffles and seed they were saved with), and only when input_data is None.
    Returns stats_df, one row per (neurons, subject_ID, session, condition): n neurons (forward) or trials (reverse),
    total variance of the explained data (in all place-directions: total_full, and in the subspace: total) and the
    variance captured by component_0, component_1, ... condition: the explaining data (forward) or the explained
    behaviour (reverse).
    """
    variance = "cross_half" if cross_half else "all_trials"
    space = "segment" if segment_subspace else "tower_edge"
    construction = f"{direction}_{trial_cut}_{variance}_{space}_{centring}"
    save_path = RESULTS_DIR / "variance_explained" / f"{maze_name}_{construction}.parquet"
    if input_data is None and not save and save_path.exists():
        return pd.read_parquet(save_path)
    assert input_data is None or not save, "only results from the cached input data are saved"
    neurons_df, behaviour_df = get_input_data(maze_name) if input_data is None else input_data
    place_directions = neurons_df.columns
    S = np.eye(len(place_directions))
    if segment_subspace:
        S = get_segment_basis(mr.get_simple_maze(maze_name), place_directions.to_list())
    halves = ["odd", "even"] if cross_half else ["all"]
    place = place_directions.get_level_values("maze_position")
    is_edge = place.str.contains("-")
    results = []
    for subject in neurons_df.index.unique("subject_ID"):
        rng = np.random.default_rng([seed, ec.SUBJECT_IDS.index(subject)])
        subject_neurons = neurons_df.loc[subject]
        subject_behaviour = behaviour_df.loc[subject].xs(trial_cut, level="cut")
        sessions = subject_neurons.index.unique("session")
        behaviour, real_maps, sampled = {}, {}, {}
        for session in sessions:
            behaviour[session] = {
                name: ec._norm_length(df.to_numpy(dtype=float))
                for name, df in subject_behaviour.loc[session].groupby("behaviour")
            }
            maps = [subject_neurons.loc[session].xs(half, level="trials").to_numpy() for half in halves]
            active = np.all([np.nanmax(m, axis=1) > 1e-6 for m in maps], axis=0)  # silent in a half: no map to scale
            maps = [m[active] for m in maps]
            sampled[session] = ~np.any([np.isnan(m).all(axis=0) for m in maps], axis=0)
            real_maps[session] = [  # unsampled place-directions filled with the neuron's mean rate, unit length
                ec._norm_length(np.where(np.isnan(m), np.nanmean(m, axis=1, keepdims=True), m)) for m in maps
            ]
        # column groups to shuffle within: the directions of each place, or node/edge x visit tercile
        visits = subject_behaviour.xs("true_behaviour", level="behaviour").to_numpy().sum(axis=0)
        visit_tercile = np.digitize(visits, np.quantile(visits, [1 / 3, 2 / 3]))
        shuffle_groups = {
            "direction_shuffled": [np.flatnonzero(place == p) for p in place.unique()],
            "place_shuffled": [np.flatnonzero((is_edge == e) & (visit_tercile == t)) for e in [0, 1] for t in range(3)],
        }
        neuron_sets = {"real": [real_maps]}  # {neurons: [draws of {session: [map per half]}]}
        for shuffle, groups in shuffle_groups.items():
            neuron_sets[shuffle] = [
                {s: _shuffle_within(real_maps[s], groups, sampled[s] if cross_half else None, rng) for s in sessions}
                for _ in range(n_shuffles)
            ]
        for held_out in sessions:
            if verbose:
                print(subject, held_out)
            train = [s for s in sessions if s != held_out]
            # components of the other sessions' behaviour: {condition: (components [q, q], rank, mean)}
            bases = {}
            for name in behaviour[held_out]:
                X = np.concatenate([behaviour[s][name] for s in train])
                bases[name] = (*_get_components(X @ S), X.mean(axis=0))
            if direction == "forward":  # variance of the held-out neurons captured by each component
                bases["neural_data"] = _get_neural_components(real_maps, sampled, train, S, cross_half)
                keep = sampled[held_out] if cross_half else True
                for neurons, draws in neuron_sets.items():
                    captured = {condition: [] for condition in bases}  # per draw: [total_full, total, component 0, ...]
                    for draw in draws:
                        means = [np.concatenate([draw[s][h] for s in train]).mean(axis=0) for h in range(len(halves))]
                        for condition, (components, rank, explaining_mean) in bases.items():
                            centres = means if centring == "self" else [explaining_mean] * len(halves)
                            centred = [(m - centre) * keep for m, centre in zip(draw[held_out], centres)]
                            captured[condition].append(
                                _get_captured_variance(centred[0], centred[-1], S, components, rank)
                            )
                    n_neurons = len(real_maps[held_out][0])
                    for condition, values in captured.items():
                        results.append([neurons, subject, held_out, condition, n_neurons, *np.mean(values, axis=0)])
            else:  # variance of the held-out behaviour captured by its own and by neural components
                targets = {name: behaviour[held_out][name] - mean for name, (_, _, mean) in bases.items()}
                for name, (components, rank, _) in bases.items():
                    Y = targets[name]
                    results.append(
                        ["behaviour", subject, held_out, name, len(Y), *_get_captured_variance(Y, Y, S, components, rank)]
                    )
                for neurons, draws in neuron_sets.items():
                    captured = {name: [] for name in targets}
                    for draw in draws:
                        components, rank, neural_mean = _get_neural_components(draw, sampled, train, S, cross_half)
                        for name, Y in targets.items():
                            if centring == "explaining":
                                Y = behaviour[held_out][name] - neural_mean
                            captured[name].append(_get_captured_variance(Y, Y, S, components, rank))
                    for name, values in captured.items():
                        results.append([neurons, subject, held_out, name, len(targets[name]), *np.mean(values, axis=0)])
    columns = ["neurons", "subject_ID", "session", "condition", "n", "total_full", "total"]
    stats_df = pd.DataFrame(results, columns=columns + [f"component_{i}" for i in range(S.shape[1])])
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        stats_df.to_parquet(save_path)
    return stats_df


def _get_neural_components(maps, sampled, sessions, S, cross_half):
    """
    Components of the tuning maps of the neurons of sessions (maps: {session: [map per half]}) in the subspace S, as
    columns of a complete orthonormal basis, with their rank and the mean map (averaged over halves). cross_half:
    eigenvectors of the symmetrised cross-half covariance (place-directions not sampled in a session set to zero after
    centring) ordered by eigenvalue, with its exact null space (e.g. place-directions never sampled) last and past the
    rank, as its order is arbitrary; else principal components of the all-trial maps.
    """
    n_halves = len(maps[sessions[0]])
    means = [np.concatenate([maps[s][h] for s in sessions]).mean(axis=0) for h in range(n_halves)]
    if not cross_half:
        return (*_get_components(np.concatenate([maps[s][0] for s in sessions]) @ S), np.mean(means, axis=0))
    covariance = 0
    for s in sessions:
        A, B = [((m - mean) * sampled[s]) @ S for m, mean in zip(maps[s], means)]
        covariance = covariance + A.T @ B
    eigenvalues, eigenvectors = np.linalg.eigh(covariance + covariance.T)
    is_null = np.abs(eigenvalues) <= np.abs(eigenvalues).max() * 1e-10
    order = np.lexsort((-eigenvalues, is_null))  # non-null by decreasing eigenvalue, then the null space
    return eigenvectors[:, order], int((~is_null).sum()), np.mean(means, axis=0)


def _get_captured_variance(A, B, S, components, rank):
    """
    [total variance, total variance in the subspace S, variance captured by each component] of centred data A, as sums
    of products with B (its other half of trials, or A itself). Components past rank share their variance evenly.
    """
    a, b = A @ S, B @ S
    per_component = ((a @ components) * (b @ components)).sum(axis=0)
    if rank < len(per_component):
        per_component[rank:] = per_component[rank:].mean()
    return [(A * B).sum(), (a * b).sum(), *per_component]


def _get_components(X):
    """Principal components of X as columns of a complete orthonormal basis, and the rank of the centred data."""
    try:
        singular_values, components = np.linalg.svd(X - X.mean(axis=0), full_matrices=True)[1:]
    except np.linalg.LinAlgError:  # the default SVD driver can fail to converge (maze_1, all place-directions)
        singular_values, components = linalg.svd(X - X.mean(axis=0), full_matrices=True, lapack_driver="gesvd")[1:]
    return components.T, int((singular_values > singular_values[0] * 1e-10).sum())


def _shuffle_within(maps, groups, sampled, rng):
    """
    Copies of maps (the tuning maps of the same neurons from each half of trials) with every neuron's values
    shuffled within each group of columns, the same way in every map. sampled: columns that may move (None: all).
    Adapted from ec._shuffle_within.
    """
    maps = [m.copy() for m in maps]
    for group in groups:
        group = group if sampled is None else group[sampled[group]]
        order = np.argsort(rng.random((len(maps[0]), len(group))), axis=1)
        for m in maps:
            m[:, group] = np.take_along_axis(m[:, group], order, axis=1)
    return maps


# %% Curves, AUCs and statistics


def get_variance_explained(stats_df, by="subject", neurons="real", n_resamples=500, max_component=None, seed=0):
    """
    CVE curves and AUCs from the output of get_variance_explained_stats: captured variance summed over the held-out
    sessions of a group of subjects, then divided by the summed total variance.
    by: "subject", one curve per subject, or "bootstrap", one per resample of subjects (resample n draws subjects
    with np.random.default_rng(seed + n), as efficient_coding.py; output takes ec's plotting and stats functions).
    max_component: AUC over the first max_component components only (still as a fraction of the total variance).
    Returns auc_df [groups, conditions], ve_df [groups x components, conditions]
    """
    df = stats_df[stats_df.neurons == neurons].drop(columns=["neurons", "session", "n", "total_full"])
    sums = df.groupby(["subject_ID", "condition"]).sum()
    subjects, conditions = sums.index.unique("subject_ID"), sums.index.unique("condition")
    sums = sums.reindex(pd.MultiIndex.from_product([subjects, conditions])).to_numpy()
    sums = sums.reshape(len(subjects), len(conditions), -1)  # [subjects, conditions, total + components]
    if by == "subject":
        weights, key, groups = np.eye(len(subjects)), "subject_ID", subjects
    else:  # number of times each subject is drawn in each resample
        draws = [np.random.default_rng(seed + n).choice(len(subjects), len(subjects)) for n in range(n_resamples)]
        weights = np.stack([np.bincount(draw, minlength=len(subjects)) for draw in draws])
        key, groups = "resample", np.arange(n_resamples)
    sums = np.einsum("gs,sck->gck", weights, sums)
    curves = np.cumsum(sums[:, :, 1:], axis=2) / sums[:, :, :1]
    curves = np.concatenate([np.zeros_like(curves[:, :, :1]), curves], axis=2)  # [groups, conditions, components + 1]
    if max_component is not None:
        curves = curves[:, :, : max_component + 1]
    n_points = curves.shape[2]
    auc_df = pd.DataFrame(np.trapezoid(curves, dx=1 / n_points, axis=2), columns=conditions.to_list())
    auc_df.insert(0, key, groups)
    ve_df = pd.DataFrame(curves.transpose(0, 2, 1).reshape(-1, len(conditions)), columns=conditions.to_list())
    ve_df.insert(0, key, np.repeat(groups, n_points))
    ve_df.insert(0, "component", np.tile(np.arange(n_points), len(groups)))
    if by == "bootstrap":  # one "split" per resample, for ec's functions
        auc_df.insert(0, "split", 0)
        ve_df.insert(1, "split", 0)
    return auc_df, ve_df


def get_efficiency(stats_df, by="subject", neurons="real", n_resamples=500, seed=0):
    """
    Efficiency of each condition (output of get_variance_explained_stats): (AUC - chance) / (AUC of the components of
    the explained data's own type from the other sessions - chance), chance = AUC of a straight CVE line. Forward:
    behaviour components explaining held-out neurons relative to the other sessions' neurons ("neural_data"), i.e. the
    share of the reproducible neural structure captured. Reverse: neural components explaining held-out behaviour
    relative to the behaviour's own components. 1: as good as the explained data's own components, 0: no better than
    random directions. Same groups (subjects or resamples) as get_variance_explained.
    Returns efficiency_df, laid out as auc_df of get_variance_explained (without "neural_data")
    """
    auc_df = get_variance_explained(stats_df, by=by, neurons=neurons, n_resamples=n_resamples, seed=seed)[0]
    conditions = [condition for condition in stats_df.condition.unique() if condition != "neural_data"]
    if (stats_df.neurons == "behaviour").any():  # reverse
        optimum = get_variance_explained(stats_df, by=by, neurons="behaviour", n_resamples=n_resamples, seed=seed)[0]
        optimum = optimum[conditions].to_numpy()
    else:
        optimum = auc_df[["neural_data"]].to_numpy()
    n_points = stats_df.filter(like="component_").shape[1] + 1
    chance = np.trapezoid(np.linspace(0, 1, n_points), dx=1 / n_points)
    efficiency_df = auc_df.drop(columns="neural_data", errors="ignore")
    efficiency_df[conditions] = (auc_df[conditions] - chance) / (optimum - chance)
    return efficiency_df


def get_subject_stats(
    auc_df,
    comparisons=[
        ("true_behaviour", ("habit", "optimal", "vector", "forward_diffusion", "random_diffusion")),
        ("neural_data", ("true_behaviour",)),
    ],
):
    """
    Paired t-tests across subjects of AUC differences x - y (auc_df from get_variance_explained, by="subject").
    comparisons: (x, (y, ...)) pairs.
    Returns df [(x, y) x (mean_difference, sd, t, p, n_positive, n_subjects)]
    """
    stats = {}
    for x, ys in comparisons:
        for y in ys:
            difference = auc_df[x] - auc_df[y]
            t, p = ttest_rel(auc_df[x], auc_df[y])
            stats[(x, y)] = {
                "mean_difference": difference.mean(),
                "sd": difference.std(),
                "t": t,
                "p": p,
                "n_positive": (difference > 0).sum(),
                "n_subjects": len(difference),
            }
    return pd.DataFrame(stats).T


# %% Plotting


def plot_variance_explained_summary(
    stats_dfs,
    curves_by="bootstrap",
    metrics_by="bootstrap",
    conditions=["true_behaviour", "optimal", "random_diffusion"],
    comparisons=None,
    n_resamples=500,
    print_stats=True,
):
    """
    One row of panels per figure, for each maze: CVE curves, AUCs and efficiencies (get_efficiency) of real neurons.
    stats_dfs: {maze_name: output of get_variance_explained_stats}, all of the same direction (read from the data).
    Colours: CONDITION_COLORS. Forward: components of each behaviour and of neurons ("neural_data", ceiling)
    explaining neurons. Reverse: components of neurons (dashed) and the behaviour's own components (solid) explaining
    each behaviour.
    curves_by: mean +/- SD of curves over bootstrap resamples of subjects ("bootstrap") or across subjects ("subject").
    metrics_by: AUCs and efficiencies as mean with 95% interval over bootstrap resamples ("bootstrap"), or one grey
    line per subject with mean +/- SEM across subjects ("subject").
    comparisons: (x, (y, ...)) pairs of conditions for the significance bars (* p < .05, ** < .01, *** < .001, ns) and
    printed statistics of AUCs and efficiencies (pairs with "neural_data" for AUCs only): paired t-tests across
    subjects (get_subject_stats), and with metrics_by="bootstrap" bootstrap p-values (fraction of resamples where
    x < y, ec._stats), which give the bars (p = 0, i.e. < 1 / n_resamples, shown as ***). Default: true behaviour vs
    optimal and random (and neural data vs true behaviour, forward).
    Returns axes [mazes][curves, AUC, efficiency]
    """
    reverse = (next(iter(stats_dfs.values())).neurons == "behaviour").any()
    if comparisons is None:
        comparisons = [("true_behaviour", ("optimal", "random_diffusion"))]
        if not reverse:
            comparisons = [("neural_data", ("true_behaviour",))] + comparisons
    auc_conditions = conditions if reverse else ["neural_data"] + conditions
    metric_names = ["AUC", "Efficiency"]
    key = "resample" if curves_by == "bootstrap" else "subject_ID"
    f = plt.figure(figsize=(len(stats_dfs) * (3.4 + 1.3 * len(metric_names)), 3.4))
    maze_specs = f.add_gridspec(1, len(stats_dfs), wspace=0.5)
    axes = []
    for maze_spec, (maze_name, stats_df) in zip(maze_specs, stats_dfs.items()):
        ve_df = get_variance_explained(stats_df, by=curves_by, n_resamples=n_resamples)[1]
        metrics = {
            "AUC": (get_variance_explained(stats_df, by=metrics_by, n_resamples=n_resamples)[0], auc_conditions),
            "Efficiency": (get_efficiency(stats_df, by=metrics_by, n_resamples=n_resamples), conditions),
        }
        subject_metrics = {"AUC": get_variance_explained(stats_df)[0], "Efficiency": get_efficiency(stats_df)}
        curves = [(ve_df, condition, "--" if reverse else "-") for condition in auc_conditions]
        if reverse:
            own_ve_df = get_variance_explained(stats_df, by=curves_by, neurons="behaviour", n_resamples=n_resamples)[1]
            curves = [(own_ve_df, condition, "-") for condition in conditions] + curves
        spec = maze_spec.subgridspec(
            2, 1 + len(metrics), width_ratios=(2.2, *[0.5] * len(metrics)), height_ratios=(0.3, 1), hspace=0.2, wspace=0.9
        )
        maze_axes = [f.add_subplot(spec[:, 0])] + [f.add_subplot(spec[1, i + 1]) for i in range(len(metrics))]
        for ax in maze_axes:
            ax.spines[["top", "right"]].set_visible(False)
        # CVE curves
        maze_axes[0].plot([0, ve_df.component.max()], [0, 1], color="lightgrey", linestyle=":", lw=1)
        for df, condition, linestyle in curves:
            condition_ve = df.pivot(index=key, columns="component", values=condition)
            mean, std = condition_ve.mean(), condition_ve.std()
            color = CONDITION_COLORS[condition]
            maze_axes[0].plot(condition_ve.columns, mean, color=color, linestyle=linestyle, linewidth=1.0, alpha=0.8)
            maze_axes[0].fill_between(condition_ve.columns, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
        maze_axes[0].set_box_aspect(1)  # square, so the curves separate
        maze_axes[0].set_title(maze_name, fontsize=8)
        maze_axes[0].set_ylabel("Prop. \n variance explained")
        maze_axes[0].set_xlabel("n components")
        # AUCs and efficiencies
        for ax, (label, (metric_df, metric_conditions)) in zip(maze_axes[1:], metrics.items()):
            x = np.arange(len(metric_conditions))
            mean = metric_df[metric_conditions].mean()
            if metrics_by == "bootstrap":
                low, high = metric_df[metric_conditions].quantile(0.025), metric_df[metric_conditions].quantile(0.975)
            else:
                ax.plot(x, metric_df[metric_conditions].to_numpy().T, color="grey", lw=0.5, alpha=0.6)
                sem = metric_df[metric_conditions].sem()
                low, high = mean - sem, mean + sem
            for i, condition in enumerate(metric_conditions):
                ax.errorbar(
                    i,
                    mean[condition],
                    yerr=[[mean[condition] - low[condition]], [high[condition] - mean[condition]]],
                    fmt="o",
                    color=CONDITION_COLORS[condition],
                    capsize=0,
                    elinewidth=1.5,
                    markersize=4,
                    zorder=3,
                )
            # significance bars, shortest spans lowest: bootstrap p (fraction of resamples where x < y) or t-test p
            pairs = [(a, b) for a, bs in comparisons if a in metric_conditions for b in bs if b in metric_conditions]
            pairs = sorted(pairs, key=lambda pair: abs(metric_conditions.index(pair[0]) - metric_conditions.index(pair[1])))
            bottom = low.min() if metrics_by == "bootstrap" else metric_df[metric_conditions].min().min()
            top = high.max() if metrics_by == "bootstrap" else metric_df[metric_conditions].max().max()
            step = 0.2 * (top - bottom)
            for k, (a, b) in enumerate(pairs):
                if metrics_by == "bootstrap":
                    p = (metric_df[a] < metric_df[b]).mean()
                else:
                    p = ttest_rel(metric_df[a], metric_df[b]).pvalue
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                i, j = metric_conditions.index(a), metric_conditions.index(b)
                y = top + step * (k + 1)
                ax.plot([i, i, j, j], [y - step * 0.25, y, y, y - step * 0.25], color="k", lw=0.6)
                ax.text((i + j) / 2, y, stars, ha="center", va="bottom", fontsize=5)
            ax.set_ylim(bottom - step, top + step * (len(pairs) + 1.5))
            ax.set_xticks(x, metric_conditions)
            ax.tick_params(axis="x", rotation=90, labelsize=6)
            ax.set_xlim(-0.5, len(metric_conditions) - 0.5)
            ax.set_ylabel(label)
        axes.append(maze_axes)
        if print_stats:
            print(f"--- {maze_name}")
            for label, (metric_df, metric_conditions) in metrics.items():
                metric_comparisons = [(x, ys) for x, ys in comparisons if x in metric_conditions]
                if metrics_by == "bootstrap":
                    print(f"{label}: bootstrap p-values (fraction of resamples where x < y)")
                    print(ec._stats(metric_df, metric_comparisons))
                print(f"{label}: differences across subjects (paired t-tests)")
                print(get_subject_stats(subject_metrics[label], metric_comparisons).astype(float).round(4).to_string())
    # the same AUC / efficiency range in every maze; legend above the last maze's AUC / efficiency panels
    for i in range(1, 1 + len(metric_names)):
        limits = np.array([maze_axes[i].get_ylim() for maze_axes in axes])
        for maze_axes in axes:
            maze_axes[i].set_ylim(limits[:, 0].min(), limits[:, 1].max())
    legend_ax = f.add_subplot(spec[0, 1:])
    legend_ax.axis("off")
    handles = [Line2D([], [], color=CONDITION_COLORS[c], label=c) for c in auc_conditions]
    legend_ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1), fontsize=6, frameon=False)
    return axes


# %% Temporary checks


def check_matches_efficient_coding(n_neurons=40, n_trials=60, n_place_directions=30, seed=0):
    """
    On random data for one subject with two sessions, the construction of efficient_coding.py (no cross-half, no
    segment subspace) must reproduce ec.get_pca_variance_explained, and a subject's AUC must equal that of bootstrap
    resamples holding only that subject.
    """
    rng = np.random.default_rng(seed)
    columns = pd.MultiIndex.from_tuples(
        [(f"A{i}", "N") for i in range(n_place_directions)], names=["maze_position", "direction"]
    )
    neurons, behaviour = {}, {}
    for session in ["s0", "s1"]:
        maps = {t: pd.DataFrame(rng.random((n_neurons, n_place_directions)), columns=columns) for t in ["all", "odd"]}
        neurons[("m2", session)] = pd.concat(maps, names=["trials", "cluster_unique_ID"]).swaplevel()
        trials = pd.DataFrame(rng.poisson(1, (n_trials, n_place_directions)), columns=columns)
        trials.index = pd.MultiIndex.from_product([["paper"], ["true_behaviour"], range(n_trials), [True]])
        behaviour[("m2", session)] = trials
    neurons_df = pd.concat(neurons, names=["subject_ID", "session"])
    behaviour_df = pd.concat(behaviour, names=["subject_ID", "session", "cut", "behaviour", "trial", "reached_goal"])
    for centring in ["self", "explaining"]:
        stats_df = get_variance_explained_stats(
            "maze_1",
            input_data=(neurons_df, behaviour_df),
            cross_half=False,
            segment_subspace=False,
            trial_cut="paper",
            centring=centring,
            n_shuffles=1,
        )
        stats_df = stats_df[stats_df.session == "s1"]  # held-out s1, components from s0
        auc_df, ve_df = get_variance_explained(stats_df)
        A = ec._norm_length(behaviour_df.loc[("m2", "s0")].to_numpy(dtype=float))
        N_train, N_test = [
            ec._norm_length(neurons_df.loc[("m2", s)].xs("all", level="trials").to_numpy()) for s in ["s0", "s1"]
        ]
        for condition, explaining in [("true_behaviour", A), ("neural_data", N_train)]:
            centre = N_train.mean(axis=0) if centring == "self" else None
            expected = ec.get_pca_variance_explained(explaining, N_test, centre)
            print(centring, condition, "max curve difference:", np.abs(ve_df[condition].to_numpy() - expected).max())
        bootstrap_auc_df, _ = get_variance_explained(stats_df, by="bootstrap", n_resamples=3)
        assert np.allclose(bootstrap_auc_df["true_behaviour"], auc_df["true_behaviour"].iloc[0])
