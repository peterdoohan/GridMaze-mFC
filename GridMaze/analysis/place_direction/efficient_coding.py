"""
Variance in place-direction tuning and in behaviour explained by each other's principal components
@peterdoohan

A neuron's place-direction tuning and the place-directions visited on a behavioural trial are both vectors over the
maze's place-directions (rows normalised to unit length). The cumulative variance explained (CVE) curve asks how much
variance in a held-out "explained" matrix lies along the first k principal components of an "explaining" training
matrix, and its AUC summarises how quickly the curve rises. Comparisons (get_variance_explained):
    "synthetic_behaviour":       neurons explained by the PCs of neurons, true behaviour and synthetic behaviour
                                 (random/forward diffusion, vector, optimal; behaviour/synthetic_behaviour.py)
    "neurons_explain_behaviour": behaviour explained by the PCs of behaviour, neurons and shuffled neurons
    "permuted_heatmaps":         neurons explained by the PCs of neurons, and permuted neurons by their own PCs
Permuted neurons are place-direction heatmaps after circularly shifting spikes relative to behaviour (generated in
permuted_heatmaps.py). Shuffled neurons keep each neuron's firing rates but move them between place-directions: across
the directions of each place ("direction_shuffled"), or across place-directions of the same type (node or edge) and
visit frequency ("place_shuffled"). Permuted neurons are not used as a null for explaining behaviour: circular shifts
keep slow firing-rate drifts, which map onto the session's trajectories and make the permuted heatmaps behaviour-like.
All comparisons use CV splits over sessions and seeded bootstrap resamples of subjects.
"""

# %% Imports
import json
import random
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.model_selection import ShuffleSplit

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.place_direction import dimensionality_reduction as pdr
from GridMaze.analysis.place_direction import permuted_heatmaps as ph
from GridMaze.analysis.behaviour import dimensionality_reduction as bdr
from GridMaze.analysis.behaviour import synthetic_behaviour as sb

# %% Global Variables

from GridMaze.paths import EXPERIMENT_INFO_PATH, RESULTS_PATH

RESULTS_DIR = RESULTS_PATH / "place_direction" / "efficient_coding"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as input_file:
    SUBJECT_IDS = json.load(input_file)


# %% Input data


def get_input_data(
    maze_name,
    with_synthetic_behaviour=True,
    n_permutations=0,
    n_splits=5,
    test_size=0.1,
    late=False,
    max_steps_to_goal=30,
    min_split_corr=0.3,
    seed=0,
    verbose=False,
):
    """
    Place-direction tuning of neurons and place-directions visited per trial (true and, optionally, synthetic
    behaviour), per subject sorted into CV splits over sessions (ShuffleSplit, random_state=0). Sessions without
    place-direction tuned neurons are left out.
    n_permutations: if > 0, also the permuted tuning of the same neurons (first n_permutations permutations), index
    (cluster_unique_ID, subject_ID, permutation).
    seed: python and numpy global seeds, set first so that synthetic behaviour is reproducible.
    Returns {subject: {split: {data_type: {"train": df, "test": df}}}}
    """
    random.seed(seed)
    np.random.seed(seed)
    days_on_maze = "late" if late else "all"
    data_types = ["neural_data", "true_behaviour"]
    if with_synthetic_behaviour:
        data_types += ["random_diffusion", "forward_diffusion", "vector", "optimal"]
    if n_permutations:
        permuted_neurons = ph.load_permuted_place_direction_heatmaps(
            maze_name, normalisation=False, n_permutations=n_permutations
        )
    shuffle_split = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=0)
    subject2split_data = {}
    for subject in SUBJECT_IDS:
        if verbose:
            print(subject)
        sessions = gs.get_maze_sessions(
            subject_IDs=[subject],
            maze_names=[maze_name],
            days_on_maze=days_on_maze,
            with_data=[
                "navigation_df",
                "navigation_spike_rates_df",
                "trajectory_decisions_df",
                "cluster_metrics",
                "cluster_place_direction_tuning_metrics",
            ],
        )
        session2data = {}
        for session in sessions:
            neural_data = pdr.get_session_place_direction_tuning(
                session,
                fill_nans="mean",
                normalisation=False,
                min_split_corr=min_split_corr,
                max_steps_from_goal=max_steps_to_goal,
            )
            if neural_data is None:  # no place-direction tuned neurons
                continue
            session2data[session.name] = {
                "neural_data": neural_data,
                "true_behaviour": bdr.get_session_behavioural_sequences(
                    session, normalisation=False, max_steps_to_goal=max_steps_to_goal
                ),
            }
            if with_synthetic_behaviour:
                for policy in ["random_diffusion", "forward_diffusion", "vector", "optimal"]:
                    session2data[session.name][policy] = sb.get_session_synthetic_behavioural_sequences(
                        session, policy=policy, normalisation=False, max_steps=max_steps_to_goal
                    )
        # sort sessions into CV splits
        session_names = np.array(list(session2data))
        split2data = {}
        for i, (train_index, test_index) in enumerate(shuffle_split.split(session_names)):
            split_data = {
                data_type: {
                    t: pd.concat([session2data[name][data_type] for name in session_names[index]], axis=0)
                    for t, index in [("train", train_index), ("test", test_index)]
                }
                for data_type in data_types
            }
            if n_permutations:
                split_data["permuted_neurons"] = {
                    t: permuted_neurons.loc[split_data["neural_data"][t].index, :, :] for t in ["train", "test"]
                }
            split2data[i] = split_data
        subject2split_data[subject] = split2data
    return subject2split_data


# %% Cumulative variance explained


def get_pca_variance_explained(A, B, centre=None):  # A & B: [n_samples, n_features]
    """
    Cumulative variance in B explained by the first i principal components of A (i = 0..n_components).
    centre: vector subtracted from B before projecting onto A's components. None: A's mean (sklearn's transform).
    Returns array [n_components + 1]
    """
    model = PCA(random_state=0).fit(A)
    M = model.transform(B)  # [n_samples, n_components], B centred by A's mean
    if centre is not None:  # centre B by `centre` instead
        M += (model.mean_ - centre) @ model.components_.T
    pc_exp_var = np.square(M).sum(axis=0)
    cumsum_exp_var = np.cumsum(pc_exp_var) / pc_exp_var.sum()
    return np.concatenate(([0], cumsum_exp_var))


def _norm_length(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


# %% Comparisons


def get_variance_explained(
    maze_name,
    comparison="synthetic_behaviour",
    self_centred=False,
    input_data=None,
    n_resamples=500,
    n_permutations=100,
    n_shuffles=20,
    n_splits=5,
    test_size=0.1,
    late_sessions=False,
    max_steps_to_goal=30,
    seed=0,
    max_jobs=20,
    verbose=False,
    save=False,
):
    """
    CVE curves and AUCs for one comparison (see module docstring), over bootstrap resamples of subjects (resample n
    draws subjects with np.random.default_rng(seed + n)) and CV splits over sessions. Conditions with permuted or
    shuffled neurons are averaged over permutations or over n_shuffles shuffles (drawn per resample and split).
    self_centred: centre the explained data by the training mean of its own data type, not the explaining data's.
    input_data: output of get_input_data, slow to build, so it can be built once and passed to every comparison
    (synthetic behaviour is needed for "synthetic_behaviour", permuted neurons for "permuted_heatmaps"). If given,
    n_permutations, n_splits, test_size, late_sessions and max_steps_to_goal are taken from it.
    Returns auc_df [resamples x splits, conditions], ve_df [resamples x splits x components, conditions]
    """
    pairs = {  # condition: (explaining data type, explained data type)
        "synthetic_behaviour": {
            data_type: (data_type, "neural_data")
            for data_type in [
                "neural_data",
                "true_behaviour",
                "random_diffusion",
                "forward_diffusion",
                "vector",
                "optimal",
            ]
        },
        "neurons_explain_behaviour": {
            "behaviour": ("true_behaviour", "true_behaviour"),
            "neurons": ("neural_data", "true_behaviour"),
            "direction_shuffled": ("direction_shuffled_neurons", "true_behaviour"),
            "place_shuffled": ("place_shuffled_neurons", "true_behaviour"),
        },
        "permuted_heatmaps": {
            "true": ("neural_data", "neural_data"),
            "permuted": ("permuted_neurons", "permuted_neurons"),
        },
    }[comparison]
    file_stem = maze_name + ("_self_centred" if self_centred else "")
    save_dir = RESULTS_DIR / "variance_explained" / comparison
    save_paths = [save_dir / f"{file_stem}_{name}.parquet" for name in ["auc", "ve"]]
    if not save and all(path.exists() for path in save_paths):
        if verbose:
            print("Loading data from disk...")
        return [pd.read_parquet(path) for path in save_paths]
    if input_data is None:
        if verbose:
            print("Loading input data...")
        input_data = get_input_data(
            maze_name,
            with_synthetic_behaviour=comparison == "synthetic_behaviour",
            n_permutations=n_permutations if comparison == "permuted_heatmaps" else 0,
            n_splits=n_splits,
            test_size=test_size,
            late=late_sessions,
            max_steps_to_goal=max_steps_to_goal,
            seed=seed,
            verbose=verbose,
        )
    results = Parallel(n_jobs=max_jobs)(
        delayed(_process_resample)(input_data, pairs, self_centred, n_shuffles, n, seed, verbose)
        for n in range(n_resamples)
    )
    auc_df = pd.concat([result[0] for result in results], axis=0, ignore_index=True)
    ve_df = pd.concat([result[1] for result in results], axis=0, ignore_index=True)
    if save:
        if verbose:
            print("Saving results to disk...")
        save_paths[0].parent.mkdir(parents=True, exist_ok=True)
        auc_df.to_parquet(save_paths[0])
        ve_df.to_parquet(save_paths[1])
    return auc_df, ve_df


def _process_resample(input_data, pairs, self_centred, n_shuffles, n, seed, verbose):
    """CVE curve and AUC of every condition in pairs, for one bootstrap resample of subjects and every CV split."""
    if verbose:
        print(f"resample: {n}")
    rng = np.random.default_rng(seed + n)
    subjects = rng.choice(SUBJECT_IDS, size=len(SUBJECT_IDS), replace=True)
    shuffled_types = {"direction_shuffled_neurons", "place_shuffled_neurons"}  # made here from the training neurons
    data_types = {data_type for pair in pairs.values() for data_type in pair} - shuffled_types | {"neural_data"}
    auc_results, ve_dfs = [], []
    for i in range(len(input_data[SUBJECT_IDS[0]])):
        train, test = [
            {
                data_type: pd.concat([input_data[subject][i][data_type][t] for subject in subjects], axis=0)
                for data_type in data_types
            }
            for t in ["train", "test"]
        ]
        for data in [train, test]:  # index permuted neurons by (permutation, cluster_unique_ID)
            if "permuted_neurons" in data:
                data["permuted_neurons"] = data["permuted_neurons"].droplevel("subject_ID").swaplevel()
        n_features = train["neural_data"].shape[1]
        if shuffled_types & {data_type for pair in pairs.values() for data_type in pair}:
            # column groups to shuffle within: the directions of each place, or node/edge x training visit tercile
            place = train["neural_data"].columns.get_level_values("maze_position")
            is_edge = place.str.contains("-")
            visits = train["true_behaviour"].values.sum(axis=0)
            visit_tercile = np.digitize(visits, np.quantile(visits, [1 / 3, 2 / 3]))
            shuffle_groups = {
                "direction_shuffled_neurons": [np.flatnonzero(place == p) for p in place.unique()],
                "place_shuffled_neurons": [
                    np.flatnonzero((is_edge == e) & (visit_tercile == t)) for e in [False, True] for t in range(3)
                ],
            }
        ve_df = pd.DataFrame({"component": np.arange(n_features + 1), "split": i, "resample": n})
        auc_results.append({"split": i, "resample": n})
        for condition, (explaining, explained) in pairs.items():
            if "permuted_neurons" in (explaining, explained):  # one curve per permutation
                matrices = [
                    [
                        (data[data_type].loc[j] if data_type == "permuted_neurons" else data[data_type]).values
                        for data, data_type in [(train, explaining), (test, explained), (train, explained)]
                    ]
                    for j in train["permuted_neurons"].index.unique(0)
                ]
            elif explaining in shuffled_types:  # one curve per shuffle of the training neurons
                matrices = [
                    [
                        _shuffle_within(train["neural_data"].values, shuffle_groups[explaining], rng),
                        test[explained].values,
                        train[explained].values,
                    ]
                    for _ in range(n_shuffles)
                ]
            else:
                matrices = [[train[explaining].values, test[explained].values, train[explained].values]]
            curves = []
            for A, B, B_train in matrices:
                centre = _norm_length(B_train).mean(axis=0) if self_centred else None
                curve = get_pca_variance_explained(_norm_length(A), _norm_length(B), centre)
                curves.append(np.concatenate((curve, np.ones(n_features + 1 - len(curve)))))  # pad if A has few rows
            ve_df[condition] = np.mean(curves, axis=0)
            auc_results[-1][condition] = np.mean([np.trapezoid(curve, dx=1 / len(curve)) for curve in curves])
        ve_dfs.append(ve_df)
    return pd.DataFrame(auc_results), pd.concat(ve_dfs, axis=0)


def _shuffle_within(X, groups, rng):
    """Copy of X with each row's values shuffled within each group of columns (independently per row)."""
    X = X.copy()
    for group in groups:
        X[:, group] = rng.permuted(X[:, group], axis=1)
    return X


# %% Plotting


def _stats(
    auc_df,
    comparisons=[
        ("neural_data", ("true_behaviour", "optimal", "random_diffusion")),
        ("true_behaviour", ("optimal", "random_diffusion")),
    ],
):
    """
    One-sided bootstrap p-values: fraction of resamples (splits averaged) where condition x has a lower AUC than y.
    Returns df [x, y]
    """
    xs = [c[0] for c in comparisons]
    ys = np.unique([y for c in comparisons for y in c[1]])
    stats_df = pd.DataFrame(index=xs, columns=ys, data=np.nan)
    auc = auc_df.groupby("resample").mean().drop(columns=["split"])
    for comparison in comparisons:
        x, ys = comparison
        for y in ys:
            stats_df.loc[x, y] = (auc[x] < auc[y]).mean()
    return stats_df


def plot_variance_explained_summary(
    auc_df,
    ve_df,
    conditions=["neural_data", "true_behaviour", "optimal", "random_diffusion"],
    colors=["red", "blue", "dimgrey", "grey"],
    comparisons=[
        ("neural_data", ("true_behaviour", "optimal", "random_diffusion")),
        ("true_behaviour", ("optimal", "random_diffusion")),
    ],
    auc_ylim=(0.5, 0.85),
    print_stats=True,
    axes=None,
):
    """
    CVE curves (mean +/- SD over bootstrap resamples, splits averaged) and AUCs (mean, 95% interval) for the output
    of get_variance_explained. Conditions run right to left on the AUC axis.
    comparisons: (x, (y, ...)) pairs for the printed bootstrap p-values (_stats).
    """
    if axes is None:
        f = plt.figure(figsize=(2.5, 2))
        gs_spec = f.add_gridspec(2, 2, width_ratios=(1, 0.4), height_ratios=(0.5, 1), hspace=0.3)
        axes = [f.add_subplot(gs_spec[:, 0]), f.add_subplot(gs_spec[1, 1])]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].plot([0, ve_df.component.max()], [0, 1], color="k", linestyle="--", lw=1, alpha=1)
    axes[0].set_ylabel("Prop. \n variance explained")
    axes[0].set_xlabel("n components")
    axes[1].set_ylabel("AUC")
    # CVE curves
    components = ve_df.component.unique()
    ve = ve_df.groupby(["resample", "component"]).mean().drop(columns=["split"])
    for cond, color in zip(conditions[::-1], colors[::-1]):
        cond_ve = ve[cond].unstack()
        mean = cond_ve.mean()
        std = cond_ve.std()  # SD over bootstrap resamples of subjects
        axes[0].plot(components, mean, color=color, linewidth=1.0, alpha=0.8, label=cond)
        axes[0].fill_between(components, mean - std, mean + std, color=color, alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    # AUCs
    auc = auc_df.groupby("resample").mean().drop(columns=["split"])
    mean_auc = auc.mean()
    err_lower = mean_auc - auc.quantile(0.025)
    err_upper = auc.quantile(0.975) - mean_auc
    for i, (cond, color) in enumerate(zip(conditions, colors)):
        axes[1].errorbar(
            x=i,
            y=mean_auc[cond],
            yerr=[[err_lower[cond]], [err_upper[cond]]],
            fmt="o",
            color=color,
            label=cond,
            capsize=0,
            elinewidth=1.5,
            markersize=4,
        )
    axes[1].set_xticks(range(len(conditions)), conditions)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_ylim(*auc_ylim)
    axes[1].set_xlim(-0.5, len(conditions) - 0.5)
    axes[1].invert_xaxis()
    if print_stats:
        print("comparison p-values:")
        print(_stats(auc_df, comparisons=comparisons))
    return axes


def plot_cumulative_variance_explained(ve_df, condition="behaviour", color="blue", ax=None):
    """
    CVE curve of one condition (mean and 95% interval over bootstrap resamples, splits averaged), e.g. the
    dimensionality of behaviour ("behaviour" in the "neurons_explain_behaviour" comparison).
    """
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(1.5, 2), clear=True)
    ax.spines[["top", "right"]].set_visible(False)
    n_components = ve_df.component.max()
    ax.plot([0, n_components], [0, 1], color="black", ls="--", alpha=0.5)  # baseline
    ax.set_xlabel("n components")
    ax.set_ylabel("prop. \n variance explained")
    _df = ve_df.groupby(["resample", "component"]).mean()[condition].unstack()  # average over splits
    c = _df.columns.values
    ax.plot(c, _df.mean(), color=color)
    ax.fill_between(c, _df.quantile(0.025), _df.quantile(0.975), color=color, alpha=0.3)
    return ax


# %% Similarity of place-direction tuning across subjects


def get_place_direction_cross_subject_similarity(
    test_size=0.5,
    n_splits=5,
    late_sessions=False,
    max_steps_to_goal=30,
    norm_length=True,
    verbose=True,
    save=False,
):
    """
    For each subject and CV split, variance in the subject's training neurons explained by the PCs of its own test
    neurons ("subject") or of an equal number of other subjects' neurons ("other").
    Returns auc_df [mazes x splits x subjects], cve_df [mazes x splits x subjects x components]
    """
    auc_save_path = RESULTS_DIR / "cross_subject_similarity" / "cross_subject_similarity_auc.parquet"
    cve_save_path = RESULTS_DIR / "cross_subject_similarity" / "cross_subject_similarity_cve.parquet"
    if auc_save_path.exists() and not save:
        if verbose:
            print(f"Loading existing results from {auc_save_path}")
        auc_df = pd.read_parquet(auc_save_path)
        cve_df = pd.read_parquet(cve_save_path)
        return auc_df, cve_df
    all_auc_results, all_cve_results = [], []
    for maze_name in ["maze_1", "maze_2", "rooms_maze"]:
        if verbose:
            print(maze_name)
        input_data = get_input_data(
            maze_name=maze_name,
            with_synthetic_behaviour=False,
            n_splits=n_splits,
            test_size=test_size,
            late=late_sessions,
            max_steps_to_goal=max_steps_to_goal,
            verbose=verbose,
        )
        auc_results, cve_results = [], []
        for i in range(n_splits):
            if verbose:
                print(f"split: {i}")
            for subject in SUBJECT_IDS:
                if verbose:
                    print(subject)
                other_subjects = [s for s in SUBJECT_IDS if s != subject]
                subject_train = input_data[subject][i]["neural_data"]["train"]
                subject_test = input_data[subject][i]["neural_data"]["test"]
                other_subjects_test = pd.concat(
                    [input_data[s][i]["neural_data"][t] for t in ["test", "train"] for s in other_subjects], axis=0
                )
                # subsample other subjects' neurons to match the subject's test neurons
                other_subjects_test = other_subjects_test.sample(n=subject_test.shape[0], replace=False, random_state=0)
                arrays = [subject_train.values, subject_test.values, other_subjects_test.values]
                if norm_length:
                    arrays = [_norm_length(arr) for arr in arrays]
                subject_train_arr, subject_test_arr, other_subjects_test_arr = arrays
                # variance in the subject's training neurons explained by its own vs other subjects' PCs
                _auc_results = {"split": i, "subject": subject}
                cve_df = pd.DataFrame(
                    index=range(min(subject_test_arr.shape) + 1),
                    columns=["subject", "split", "subject_pcs", "other_pcs", "component"],
                )
                for auc_label, cve_label, B in zip(
                    ["AUC_subject", "AUC_other"],
                    ["subject_pcs", "other_pcs"],
                    [subject_test_arr, other_subjects_test_arr],
                ):
                    cumsum_ve = get_pca_variance_explained(B, subject_train_arr)
                    cve_df[cve_label] = cumsum_ve
                    cve_df["component"] = np.arange(len(cumsum_ve))
                    cve_df["split"] = i
                    cve_df["subject"] = subject
                    _auc_results[auc_label] = np.trapezoid(cumsum_ve, dx=1 / len(cumsum_ve))
                auc_results.append(_auc_results)
                cve_results.append(cve_df)
        auc_results_df = pd.DataFrame(auc_results)
        auc_results_df["maze_name"] = maze_name
        cve_results_df = pd.concat(cve_results, axis=0)
        cve_results_df["maze_name"] = maze_name
        all_auc_results.append(auc_results_df)
        all_cve_results.append(cve_results_df)
    auc_results_df = pd.concat(all_auc_results, axis=0)
    cve_results_df = pd.concat(all_cve_results, axis=0)
    if save:
        auc_results_df.to_parquet(auc_save_path)
        cve_results_df.to_parquet(cve_save_path)
    return auc_results_df, cve_results_df


def fill_cve_df(cve_results_df):
    """
    Fill missing rows in cumulative variance explained (CVE) results dataframe.
    """
    # Get max component per maze
    max_components = cve_results_df.groupby("maze_name")["component"].max()

    # Create complete index for all subject/split/maze combinations
    idx = pd.MultiIndex.from_product(
        [
            cve_results_df["subject"].unique(),
            cve_results_df["split"].unique(),
            cve_results_df["maze_name"].unique(),
        ],
        names=["subject", "split", "maze_name"],
    )

    # Expand with components up to the max for each maze
    expanded_rows = []
    for subject, split, maze_name in idx:
        max_comp = max_components[maze_name]
        for component in range(int(max_comp) + 1):
            expanded_rows.append({"subject": subject, "split": split, "maze_name": maze_name, "component": component})

    cve_results_df = pd.DataFrame(expanded_rows).merge(
        cve_results_df, on=["subject", "split", "maze_name", "component"], how="left"
    )

    # Sort for forward fill
    cve_results_df = cve_results_df.sort_values(["subject", "split", "maze_name", "component"])

    # Forward fill values within each subject/split/maze group
    cve_results_df[["subject_pcs", "other_pcs"]] = cve_results_df.groupby(["subject", "split", "maze_name"])[
        ["subject_pcs", "other_pcs"]
    ].ffill()

    return cve_results_df


def plot_self_vs_other_cve_curves(auc_df, cve_df, maze_name="maze_1", fill_cve=True, axes=None, print_stats=True):
    """
    Plot within- vs. across-subject VE curves and AUC summary.
    """
    if axes is None:
        f = plt.figure(figsize=(2, 2))
        gs_spec = f.add_gridspec(2, 2, width_ratios=(1, 0.2), height_ratios=(1, 1), hspace=0.3)
        axes = [f.add_subplot(gs_spec[:, 0]), f.add_subplot(gs_spec[1, 1])]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Prop. \n variance explained")
    axes[0].set_xlabel("n components")
    axes[1].set_ylabel("AUC")
    # processing
    _cve_df = cve_df.copy()
    _auc_df = auc_df.copy()
    if fill_cve:
        _cve_df = fill_cve_df(_cve_df)
    _auc_df = _auc_df[_auc_df.maze_name == maze_name]
    _cve_df = _cve_df[_cve_df.maze_name == maze_name]
    conditions = ["subject_pcs", "other_pcs"]
    labels = ["self", "other"]
    colors = ["black", "gray"]
    components = np.sort(_cve_df["component"].unique())
    axes[0].plot([components.min(), components.max()], [0, 1], color="k", linestyle="--", alpha=0.5)

    # average across splits (and mazes) per subject, then mean ± SEM across subjects
    subject_mean_ve = _cve_df.groupby(["subject", "component"])[conditions].mean().reset_index()
    for cond, label, color in zip(conditions, labels, colors):
        cond_ve = subject_mean_ve.pivot(index="subject", columns="component", values=cond)
        mean = cond_ve.mean()
        sem = cond_ve.sem()
        axes[0].plot(components, mean, color=color, linewidth=1, label=label)
        axes[0].fill_between(components, mean - sem, mean + sem, color=color, alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)

    # AUC: average across splits (and mazes) per subject, then mean ± SEM across subjects
    auc_cols = ["AUC_subject", "AUC_other"]
    subject_mean_auc = _auc_df.groupby("subject")[auc_cols].mean()
    mean_auc = subject_mean_auc.mean()
    sem_auc = subject_mean_auc.sem()
    for i, (cond, label, color) in enumerate(zip(auc_cols, labels, colors)):
        axes[1].errorbar(
            x=i,
            y=mean_auc[cond],
            yerr=[[sem_auc[cond]], [sem_auc[cond]]],
            fmt="o",
            color=color,
            capsize=0,
            elinewidth=1.5,
            markersize=4,
        )
    axes[1].set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axes[1].set_xlim(-0.5, len(labels) - 0.5)
    axes[1].set_ylim(0.5, 0.8)

    if print_stats:
        t, p = ttest_rel(subject_mean_auc["AUC_subject"], subject_mean_auc["AUC_other"])
        print(f"t={t:.2f}, p={p:.3f}")
