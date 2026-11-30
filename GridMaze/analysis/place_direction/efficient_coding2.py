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
switched off to get back to the construction of efficient_coding.py. Neurons explaining behaviour, permuted heatmaps
and cross-subject similarity stay in efficient_coding.py.
"""

# %% Imports
import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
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
    Variance of held-out neurons captured by each principal component of behaviour (true and synthetic) and of the
    subject's other neurons ("neural_data"), for every subject and held-out session. Components and centring means
    come from the subject's other sessions. Rows of all matrices are normalised to unit length. Components past the
    rank of the explaining data have no defined order, so the variance they capture together is spread evenly
    over them.
    cross_half: variance along a component = product of the projections of the odd- and even-trial tuning maps,
    with place-directions not sampled in either half set to zero after centring. If False: squared projection of the
    all-trial map, unsampled place-directions filled with the neuron's mean rate (efficient_coding.py).
    segment_subspace: project tuning and behaviour onto get_segment_basis.
    trial_cut: "harmonised" or "paper" (see get_input_data).
    centring: "self", neurons centred by the mean of the subject's other neurons, or "explaining", by the mean of
    the explaining data (default of efficient_coding.py, only without cross_half).
    Shuffled neurons keep each neuron's rates but move them between place-directions (averaged over n_shuffles): across
    the directions of each place ("direction_shuffled") or across places of the same type (node or edge) and visit
    frequency ("place_shuffled"). Only sampled place-directions are moved, the same way in both halves.
    Results are saved and loaded for the default construction only.
    Returns stats_df, one row per (neurons, subject_ID, session, condition): n neurons, total variance (in all
    place-directions: total_full, and in the subspace: total) and the variance captured by component_0, component_1, ...
    """
    default = cross_half and segment_subspace and trial_cut == "harmonised" and centring == "self"
    save_path = RESULTS_DIR / "variance_explained" / f"{maze_name}_stats.parquet"
    if default and not save and save_path.exists():
        return pd.read_parquet(save_path)
    assert default or not save, "only the default construction is saved"
    assert centring == "self" or not cross_half, "cross-half products need neurons centred by their own mean"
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
            # components of the explaining data: {condition: (components [q, q], rank, mean over place-directions)}
            bases = {}
            for name in behaviour[held_out]:
                X = np.concatenate([behaviour[s][name] for s in train])
                bases[name] = (*_get_components(X @ S), X.mean(axis=0))
            train_means = [np.concatenate([real_maps[s][h] for s in train]).mean(axis=0) for h in range(len(halves))]
            if cross_half:  # components of the cross-half covariance of the other sessions' neurons
                covariance = 0
                for s in train:
                    A, B = [((m - mean) * sampled[s]) @ S for m, mean in zip(real_maps[s], train_means)]
                    covariance = covariance + A.T @ B
                eigenvalues, eigenvectors = np.linalg.eigh(covariance + covariance.T)
                bases["neural_data"] = (eigenvectors[:, np.argsort(eigenvalues)[::-1]], S.shape[1], train_means[0])
            else:
                X = np.concatenate([real_maps[s][0] for s in train])
                bases["neural_data"] = (*_get_components(X @ S), X.mean(axis=0))
            # variance of the held-out neurons captured by each component
            keep = sampled[held_out] if cross_half else True
            for neurons, draws in neuron_sets.items():
                captured = {condition: [] for condition in bases}  # per draw: [total_full, total, component 0, ...]
                for draw in draws:
                    means = [np.concatenate([draw[s][h] for s in train]).mean(axis=0) for h in range(len(halves))]
                    for condition, (components, rank, explaining_mean) in bases.items():
                        centres = means if centring == "self" else [explaining_mean]
                        centred = [(m - centre) * keep for m, centre in zip(draw[held_out], centres)]
                        A, B = centred[0] @ S, centred[-1] @ S  # the same map twice without cross_half
                        per_component = ((A @ components) * (B @ components)).sum(axis=0)
                        if rank < len(per_component):
                            per_component[rank:] = per_component[rank:].mean()
                        captured[condition].append([(centred[0] * centred[-1]).sum(), (A * B).sum(), *per_component])
                n_neurons = len(real_maps[held_out][0])
                for condition, values in captured.items():
                    results.append([neurons, subject, held_out, condition, n_neurons, *np.mean(values, axis=0)])
    columns = ["neurons", "subject_ID", "session", "condition", "n", "total_full", "total"]
    stats_df = pd.DataFrame(results, columns=columns + [f"component_{i}" for i in range(S.shape[1])])
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        stats_df.to_parquet(save_path)
    return stats_df


def _get_components(X):
    """Principal components of X as columns of a complete orthonormal basis, and the rank of the centred data."""
    singular_values, components = np.linalg.svd(X - X.mean(axis=0), full_matrices=True)[1:]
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


# %% Plotting (bootstrap results: ec.plot_variance_explained_summary, ec.plot_cumulative_variance_explained)


def plot_subject_variance_explained_summary(
    auc_df,
    ve_df,
    conditions=["neural_data", "true_behaviour", "habit", "optimal", "random_diffusion"],
    colors=["red", "blue", "purple", "dimgrey", "grey"],
    comparisons=[
        ("true_behaviour", ("habit", "optimal", "vector", "forward_diffusion", "random_diffusion")),
        ("neural_data", ("true_behaviour",)),
    ],
    auc_ylim=None,
    print_stats=True,
    axes=None,
):
    """
    CVE curves (mean +/- SD over subjects) and AUCs (one line per subject, mean across subjects on top) for the
    output of get_variance_explained with by="subject". Layout as ec.plot_variance_explained_summary, conditions run
    right to left on the AUC axis.
    comparisons: (x, (y, ...)) pairs for the printed t-tests across subjects (get_subject_stats).
    """
    if axes is None:
        f = plt.figure(figsize=(2.8, 2))
        gs_spec = f.add_gridspec(2, 2, width_ratios=(1, 0.5), height_ratios=(0.5, 1), hspace=0.3)
        axes = [f.add_subplot(gs_spec[:, 0]), f.add_subplot(gs_spec[1, 1])]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].plot([0, ve_df.component.max()], [0, 1], color="k", linestyle="--", lw=1)
    axes[0].set_ylabel("Prop. \n variance explained")
    axes[0].set_xlabel("n components")
    axes[1].set_ylabel("AUC")
    # CVE curves
    for cond, color in zip(conditions[::-1], colors[::-1]):
        cond_ve = ve_df.pivot(index="subject_ID", columns="component", values=cond)
        mean, std = cond_ve.mean(), cond_ve.std()
        axes[0].plot(cond_ve.columns, mean, color=color, linewidth=1.0, alpha=0.8, label=cond)
        axes[0].fill_between(cond_ve.columns, mean - std, mean + std, color=color, alpha=0.2)
    axes[0].legend(loc="lower right", fontsize=6, frameon=False)
    # AUCs
    x = np.arange(len(conditions))
    axes[1].plot(x, auc_df[conditions].to_numpy().T, color="k", lw=0.5, alpha=0.3)
    for i, (cond, color) in enumerate(zip(conditions, colors)):
        axes[1].scatter(np.full(len(auc_df), i), auc_df[cond], color=color, s=4, alpha=0.5, linewidths=0)
        axes[1].scatter(i, auc_df[cond].mean(), color=color, s=25, marker="_", zorder=3)
    axes[1].set_xticks(x, conditions)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_xlim(-0.5, len(conditions) - 0.5)
    axes[1].invert_xaxis()
    if auc_ylim is not None:
        axes[1].set_ylim(*auc_ylim)
    if print_stats:
        print("AUC differences across subjects (paired t-tests):")
        print(get_subject_stats(auc_df, comparisons).round(4))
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
            "maze_1", (neurons_df, behaviour_df), False, False, "paper", centring, n_shuffles=1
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
