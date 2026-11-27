"""
Mean-centring control for the cumulative variance explained (CVE) analyses in efficient_coding.py and
permuted_heatmaps.py
@peterdoohan

A CVE curve asks how much variance in a test matrix B (rows = neurons or trials, columns = place-directions) is
captured by the first k principal components of a train matrix A. efficient_coding.get_pca_variance_explained fits
sklearn PCA on A and calls transform(B), which centres B by A's column mean, then normalises by the summed
projections. When A and B are different data types (behaviour vs neurons) the gap between their mean vectors,
delta = mean(B) - mean(A), enters numerator and denominator, and the curve becomes a mix
    CVE_current(k) = (1 - w) CVE_self(k) + w CVE_offset(k),    w = n_B |delta|^2 / sum_i |B_i - mean(A)|^2
of the variance B shares with A's components and how early those components happen to capture delta.

Here the CVE curves are recomputed under several centring choices ("variants") on the same CV splits and
bootstrap resamples of subjects, so old and new numbers can be compared directly:
    "current": as efficient_coding (B centred by A's mean, denominator = summed projections)
    "self":    components of A centred by A's mean, B centred by its own mean, denominator = centred variance of B
    "none":    no centring, components of uncentred A, denominator = summed squared row norms of B
    "row":     rows demeaned across place-directions first (efficient_coding._demean), then "current"
    "offset":  diagnostic, not a variant: CVE_offset(k), the cumulative share of delta captured by A's components
Rows are length normalised in every variant (after row demeaning for "row"), as in efficient_coding.

Columns are (node, exit direction) and (edge, direction) pairs. For walks that never turn back on an edge the
(edge, A->B) count equals the (node A, towards B) count in every trial, so behaviour matrices have rank about half
the number of columns (random walks: columns - edges). Components past the rank have no variance in A and come in
arbitrary order. info_df stores the rank of each train matrix (and w) so this can be marked on the curves.

This file: CVE variants, three drivers (synthetic behaviour explains neurons, neurons <-> behaviour, true vs
permuted heatmaps), summary stats and plotting. Input data come from efficient_coding.get_input_data and
permuted_heatmaps.get_input_data. Functions in those files are unchanged, and outputs here have the same format
plus a "variant" column, so their plotting functions work on one variant at a time.
"""

# %% Imports
import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from joblib import Parallel, delayed

from GridMaze.analysis.place_direction import efficient_coding as ec
from GridMaze.analysis.place_direction import permuted_heatmaps as ph

# %% Global Variables
from GridMaze.paths import RESULTS_PATH

RESULTS_DIR = RESULTS_PATH / "place_direction" / "efficient_coding_centring"  # apart from efficient_coding results


# %% Cumulative variance explained under different centring


def get_cumulative_variance_explained(A, B, variants=("current", "self", "none", "row")):
    """
    Cumulative variance in B explained by the first k components of A (k = 0..n_features) for each centring
    variant, plus the "offset" diagnostic (see module docstring).
    A, B: [n_samples, n_features] arrays, rows not yet length normalised.
    Returns cve_df [components x variants + "offset"], info dict (rank of centred A, offset fraction w)
    """
    n_features = A.shape[1]
    A_norm, B_norm = ec._norm_length(A), ec._norm_length(B)
    B_centred = B_norm - B_norm.mean(axis=0)
    # components of centred A sorted by variance (full basis, so curves always end at 1)
    A_centred = A_norm - A_norm.mean(axis=0)
    A_var, A_components = np.linalg.eigh(A_centred.T @ A_centred)
    A_components = A_components[:, ::-1]
    cve = {}
    for variant in variants:
        if variant == "current":
            curve = ec.get_pca_variance_explained(A_norm, B_norm)
        elif variant == "row":
            curve = ec.get_pca_variance_explained(ec._norm_length(ec._demean(A)), ec._norm_length(ec._demean(B)))
        elif variant == "self":
            var = np.square(B_centred @ A_components).sum(axis=0)
            curve = np.concatenate(([0], np.cumsum(var) / var.sum()))
        elif variant == "none":
            uncentred_components = np.linalg.eigh(A_norm.T @ A_norm)[1][:, ::-1]
            var = np.square(B_norm @ uncentred_components).sum(axis=0)
            curve = np.concatenate(([0], np.cumsum(var) / var.sum()))
        else:
            raise ValueError(f"Unknown variant: {variant}")
        cve[variant] = np.concatenate((curve, np.ones(n_features + 1 - len(curve))))  # pad as in efficient_coding
    # share of the mean offset captured by A's components, and its share of the "current" denominator
    delta = B_norm.mean(axis=0) - A_norm.mean(axis=0)
    offset_var = np.square(delta @ A_components)
    cve["offset"] = np.concatenate(([0], np.cumsum(offset_var) / offset_var.sum()))
    offset_total = len(B_norm) * offset_var.sum()
    info = {
        "rank_A": int((A_var > A_var.max() * 1e-10).sum()),  # eigenvalue tolerance (~1e-5 on singular values)
        "offset_fraction": offset_total / (np.square(B_centred).sum() + offset_total),
    }
    return pd.DataFrame(cve).rename_axis("component"), info


def _process_resample(input_data, pairs, variants, n, n_splits, seed, verbose):
    """
    CVE curves for one seeded bootstrap resample of subjects, all CV splits.
    pairs: {condition: (train data type, test data type)}, data types as in ec.get_input_data.
    """
    if verbose:
        print(f"resample: {n}")
    subjects = np.random.default_rng(seed + n).choice(ec.SUBJECT_IDS, size=len(ec.SUBJECT_IDS), replace=True)
    data_types = np.unique([data_type for pair in pairs.values() for data_type in pair])
    auc_dfs, ve_dfs, info = [], [], []
    for i in range(n_splits):
        train, test = [
            {
                data_type: pd.concat([input_data[subject][i][data_type][t] for subject in subjects], axis=0).values
                for data_type in data_types
            }
            for t in ["train", "test"]
        ]
        cve_dfs = {}
        for condition, (train_type, test_type) in pairs.items():
            cve_dfs[condition], _info = get_cumulative_variance_explained(train[train_type], test[test_type], variants)
            info.append(
                {
                    "resample": n,
                    "split": i,
                    "condition": condition,
                    "n_train": len(train[train_type]),
                    "n_test": len(test[test_type]),
                    **_info,
                }
            )
        ve_df = pd.concat(cve_dfs, axis=1, names=["condition", "variant"]).stack("variant", future_stack=True)
        auc_df = ve_df.groupby("variant").agg(lambda curve: np.trapezoid(curve, dx=1 / len(curve)))
        auc_dfs.append(auc_df.reset_index().assign(split=i, resample=n))
        ve_dfs.append(ve_df.reset_index().assign(split=i, resample=n))
    return pd.concat(auc_dfs), pd.concat(ve_dfs), pd.DataFrame(info)


# %% Synthetic behaviour explains neurons


def get_neural_variance_explained_by_synthetic_behaviour(
    maze_name,
    input_data=None,
    variants=("current", "self", "none", "row"),
    late_sessions=False,
    n_splits=5,
    test_size=0.1,
    max_steps_to_goal=30,
    n_resamples=500,
    seed=0,
    max_jobs=20,
    verbose=False,
    save=False,
):
    """
    As ec.get_neural_variance_explained_by_synthetic_behaviour, with curves for each centring variant and seeded
    bootstrap resamples of subjects (resample n uses np.random.default_rng(seed + n)), so every variant and
    condition shares the same splits and resamples.
    input_data: output of ec.get_input_data, slow to build so it can be passed in. If None it is built here with
    python and numpy global seeds set, which makes the synthetic behaviour reproducible.
    Returns auc_df [resamples x splits x variants, conditions], ve_df [resamples x splits x variants x components,
    conditions], info_df [resamples x splits x conditions] (n_train, n_test, rank_A, offset_fraction)
    """
    save_paths = [
        RESULTS_DIR / "synthetic_behaviour" / f"{maze_name}_{name}_results.parquet" for name in ["auc", "ve", "info"]
    ]
    if not save and all(path.exists() for path in save_paths):
        if verbose:
            print("Loading data from disk...")
        return [pd.read_parquet(path) for path in save_paths]
    if input_data is None:
        if verbose:
            print("Loading input data...")
        random.seed(seed)
        np.random.seed(seed)
        input_data = ec.get_input_data(
            maze_name=maze_name,
            n_splits=n_splits,
            test_size=test_size,
            late=late_sessions,
            max_steps_to_goal=max_steps_to_goal,
            verbose=verbose,
        )
    data_types = ["neural_data", "true_behaviour", "random_diffusion", "forward_diffusion", "vector", "optimal"]
    pairs = {data_type: (data_type, "neural_data") for data_type in data_types}  # explain test neurons with...
    results = Parallel(n_jobs=max_jobs)(
        delayed(_process_resample)(input_data, pairs, variants, n, n_splits, seed, verbose)
        for n in range(n_resamples)
    )
    output_dfs = [pd.concat([result[i] for result in results], axis=0, ignore_index=True) for i in range(3)]
    if save:
        if verbose:
            print("saving results to disk...")
        save_paths[0].parent.mkdir(parents=True, exist_ok=True)
        for df, path in zip(output_dfs, save_paths):
            df.to_parquet(path)
    return output_dfs


# %% Neurons <-> behaviour


def get_neural_behaviour_variance_explained(
    maze_name,
    input_data=None,
    variants=("current", "self", "none", "row"),
    late_sessions=False,
    n_splits=5,
    test_size=0.1,
    max_steps_to_goal=30,
    n_resamples=500,
    seed=0,
    max_jobs=20,
    verbose=False,
    save=False,
):
    """
    As ec.get_neural_behaviour_variance_explained (cv=True): train neurons and train behaviour each explaining
    test neurons and test behaviour (conditions N_explains_N, B_explains_N, B_explains_B, N_explains_B), with
    curves for each centring variant and seeded resamples (as get_neural_variance_explained_by_synthetic_behaviour).
    input_data: output of ec.get_input_data, with or without synthetic behaviour.
    Returns auc_df, ve_df, info_df as get_neural_variance_explained_by_synthetic_behaviour.
    """
    save_paths = [
        RESULTS_DIR / "behaviour_explains_neurons" / f"{maze_name}_{name}_results.parquet"
        for name in ["auc", "ve", "info"]
    ]
    if not save and all(path.exists() for path in save_paths):
        if verbose:
            print("Loading data from disk...")
        return [pd.read_parquet(path) for path in save_paths]
    if input_data is None:
        if verbose:
            print("Loading input data...")
        input_data = ec.get_input_data(
            maze_name=maze_name,
            with_synthetic_behaviour=False,
            n_splits=n_splits,
            test_size=test_size,
            late=late_sessions,
            max_steps_to_goal=max_steps_to_goal,
            verbose=verbose,
        )
    pairs = {  # condition: (train data type, test data type)
        "N_explains_N": ("neural_data", "neural_data"),
        "B_explains_N": ("true_behaviour", "neural_data"),
        "B_explains_B": ("true_behaviour", "true_behaviour"),
        "N_explains_B": ("neural_data", "true_behaviour"),
    }
    results = Parallel(n_jobs=max_jobs)(
        delayed(_process_resample)(input_data, pairs, variants, n, n_splits, seed, verbose)
        for n in range(n_resamples)
    )
    output_dfs = [pd.concat([result[i] for result in results], axis=0, ignore_index=True) for i in range(3)]
    if save:
        if verbose:
            print("saving results to disk...")
        save_paths[0].parent.mkdir(parents=True, exist_ok=True)
        for df, path in zip(output_dfs, save_paths):
            df.to_parquet(path)
    return output_dfs


# %% True vs permuted heatmaps


def get_true_vs_permuted_neural_variance_explained(
    maze_name,
    input_data=None,
    variants=("current", "self"),
    n_splits=5,
    test_size=0.1,
    n_resamples=500,
    n_permutations=100,
    min_split_corr=0.3,
    late_sessions=False,
    seed=0,
    max_jobs=5,
    verbose=False,
    save=False,
):
    """
    As ph.get_true_vs_permuted_neural_variance_explained, with curves for each centring variant and seeded
    resamples. Permuted curves are means over permutations (so permuted AUC = mean AUC over permutations, as ph).
    input_data: output of ph.get_input_data (reads the permuted heatmaps from disk).
    Returns auc_df [resamples x splits x variants] (true_auc, permuted_auc), ve_df [resamples x splits x variants
    x components] (true, permuted), info_df [resamples x splits x conditions] (permuted: means over permutations)
    """
    save_paths = [
        RESULTS_DIR / "permuted_heatmaps" / f"{maze_name}_{name}_results.parquet" for name in ["auc", "ve", "info"]
    ]
    if not save and all(path.exists() for path in save_paths):
        if verbose:
            print("Loading data from disk...")
        return [pd.read_parquet(path) for path in save_paths]
    if input_data is None:
        if verbose:
            print("Loading input data...")
        input_data = ph.get_input_data(
            maze_name=maze_name,
            n_splits=n_splits,
            test_size=test_size,
            n_permutations=n_permutations,
            late=late_sessions,
            min_split_corr=min_split_corr,
            verbose=verbose,
        )
    results = Parallel(n_jobs=max_jobs)(
        delayed(_process_permuted_resample)(input_data, variants, n, n_splits, n_permutations, seed, verbose)
        for n in range(n_resamples)
    )
    output_dfs = [pd.concat([result[i] for result in results], axis=0, ignore_index=True) for i in range(3)]
    if save:
        if verbose:
            print("saving results to disk...")
        save_paths[0].parent.mkdir(parents=True, exist_ok=True)
        for df, path in zip(output_dfs, save_paths):
            df.to_parquet(path)
    return output_dfs


def _process_permuted_resample(input_data, variants, n, n_splits, n_permutations, seed, verbose):
    """CVE curves of true and permuted heatmaps for one seeded bootstrap resample of subjects, all CV splits."""
    if verbose:
        print(f"resample: {n}")
    subjects = np.random.default_rng(seed + n).choice(ec.SUBJECT_IDS, size=len(ec.SUBJECT_IDS), replace=True)
    auc_dfs, ve_dfs, info = [], [], []
    for i in range(n_splits):
        true_train, true_test = [
            pd.concat([input_data[subject][i]["true"][t] for subject in subjects], axis=0).values
            for t in ["train", "test"]
        ]
        perm_train, perm_test = [  # index (permutation, cluster), as in ph._process_reamples
            pd.concat([input_data[subject][i]["permuted"][t] for subject in subjects], axis=0).droplevel(1).swaplevel()
            for t in ["train", "test"]
        ]
        true_cve, true_info = get_cumulative_variance_explained(true_train, true_test, variants)
        perm_results = [
            get_cumulative_variance_explained(perm_train.loc[j].values, perm_test.loc[j].values, variants)
            for j in range(n_permutations)
        ]
        cve_dfs = {"true": true_cve, "permuted": pd.concat([r[0] for r in perm_results]).groupby("component").mean()}
        perm_info = pd.DataFrame([r[1] for r in perm_results]).mean().to_dict()
        for condition, _info in zip(["true", "permuted"], [true_info, perm_info]):
            info.append(
                {
                    "resample": n,
                    "split": i,
                    "condition": condition,
                    "n_train": len(true_train),
                    "n_test": len(true_test),
                    **_info,
                }
            )
        ve_df = pd.concat(cve_dfs, axis=1, names=["condition", "variant"]).stack("variant", future_stack=True)
        auc_df = ve_df.groupby("variant").agg(lambda curve: np.trapezoid(curve, dx=1 / len(curve))).add_suffix("_auc")
        auc_dfs.append(auc_df.reset_index().assign(split=i, resample=n))
        ve_dfs.append(ve_df.reset_index().assign(split=i, resample=n))
    return pd.concat(auc_dfs), pd.concat(ve_dfs), pd.DataFrame(info)


# %% Summary stats


def get_auc_summary(
    auc_df,
    comparisons=[
        ("neural_data", ("true_behaviour", "optimal", "random_diffusion")),
        ("true_behaviour", ("optimal", "random_diffusion")),
    ],
):
    """
    AUC per variant and condition: mean and 95% interval over bootstrap resamples (splits averaged within each
    resample, as ec.plot_neural_behavioural_ve_summary), and one-sided bootstrap p-values from ec._stats
    (fraction of resamples where x < y; 0 means p < 1 / n_resamples).
    For true vs permuted output use comparisons=[("true_auc", ("permuted_auc",))].
    Returns summary_df [conditions x (variant, statistic)], p_value_df [comparisons x variants]
    """
    summaries, p_values = {}, {}
    for variant, variant_df in auc_df.groupby("variant"):
        variant_df = variant_df.drop(columns="variant")
        auc = variant_df.groupby("resample").mean().drop(columns="split")
        summaries[variant] = pd.DataFrame(
            {"mean": auc.mean(), "lower": auc.quantile(0.025), "upper": auc.quantile(0.975)}
        )
        p_values[variant] = ec._stats(variant_df, comparisons).stack(future_stack=True).dropna()
    return pd.concat(summaries, axis=1), pd.DataFrame(p_values)


# %% Plotting


def plot_variant_comparison(
    auc_df,
    ve_df,
    info_df=None,
    variants=("current", "self", "none"),
    conditions=["neural_data", "true_behaviour", "optimal", "random_diffusion"],
    colors=["red", "blue", "deepskyblue", "grey"],
    print_stats=True,
    axes=None,
):
    """
    ec.plot_neural_behavioural_ve_summary (CVE curves + AUC) for each centring variant, side by side.
    info_df: if given, dotted lines mark the mean rank of each condition's train matrix, past which components
    have no variance in the train matrix and come in arbitrary order.
    """
    if axes is None:
        f = plt.figure(figsize=(3.2 * len(variants), 2))
        gs = f.add_gridspec(
            2, 2 * len(variants), width_ratios=(1, 0.4) * len(variants), height_ratios=(0.5, 1), hspace=0.3, wspace=0.7
        )
        axes = [[f.add_subplot(gs[:, 2 * i]), f.add_subplot(gs[1, 2 * i + 1])] for i in range(len(variants))]
    for variant, variant_axes in zip(variants, axes):
        if print_stats:
            print(variant)
        ec.plot_neural_behavioural_ve_summary(
            auc_df[auc_df.variant == variant].drop(columns="variant"),
            ve_df[ve_df.variant == variant].drop(columns="variant"),
            conditions=conditions,
            colors=colors,
            print_stats=print_stats,
            axes=variant_axes,
        )
        variant_axes[0].set_title(variant, fontsize=8)
        variant_axes[1].autoscale(enable=True, axis="y")  # ec fixes the AUC axis to (0.5, 0.85)
        if variant != variants[0]:  # legend and y labels on the first variant only
            variant_axes[0].get_legend().remove()
            variant_axes[0].set_ylabel("")
            variant_axes[1].set_ylabel("")
        if info_df is not None:
            ranks = info_df.groupby("condition").rank_A.mean()
            for cond, color in zip(conditions, colors):
                variant_axes[0].axvline(ranks[cond], color=color, linestyle=":", lw=1)
    return axes


def plot_offset_capture(
    ve_df,
    info_df,
    conditions=["neural_data", "true_behaviour", "optimal", "random_diffusion"],
    colors=["red", "blue", "deepskyblue", "grey"],
    ax=None,
):
    """
    Cumulative share of the mean offset (mean of test matrix - mean of train matrix) captured by the train
    matrix's components ("offset" curves), mean over resamples and splits. Legend: mean offset fraction w, the
    share of the "current" CVE denominator due to the offset.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(2.5, 2))
    ax.spines[["top", "right"]].set_visible(False)
    offset = ve_df[ve_df.variant == "offset"].groupby("component")[conditions].mean()
    w = info_df.groupby("condition").offset_fraction.mean()
    for cond, color in zip(conditions, colors):
        ax.plot(offset.index, offset[cond], color=color, lw=1, label=f"{cond} (w = {w[cond]:.2f})")
    ax.set_xlabel("n components")
    ax.set_ylabel("Prop. mean offset\ncaptured")
    ax.legend(loc="lower right", fontsize=6, frameon=False)
    return ax


# %% Temporary checks


def check_offset_decomposition(input_data, split=0, conditions=("true_behaviour", "random_diffusion", "optimal")):
    """
    Checks CVE_current = (1 - w) CVE_self + w CVE_offset (module docstring) up to the rank of A, on one split with
    all subjects. Prints the max absolute difference per condition (should be ~0).
    """
    neural_test = pd.concat([input_data[subject][split]["neural_data"]["test"] for subject in ec.SUBJECT_IDS]).values
    for condition in conditions:
        A = pd.concat([input_data[subject][split][condition]["train"] for subject in ec.SUBJECT_IDS]).values
        cve_df, info = get_cumulative_variance_explained(A, neural_test, ["current", "self"])
        w, rank = info["offset_fraction"], info["rank_A"]
        mix = (1 - w) * cve_df["self"] + w * cve_df["offset"]
        error = np.abs(cve_df["current"] - mix).iloc[: rank + 1].max()
        print(f"{condition}: rank {rank}, w = {w:.2f}, max |current - mix| up to rank = {error:.1e}")
