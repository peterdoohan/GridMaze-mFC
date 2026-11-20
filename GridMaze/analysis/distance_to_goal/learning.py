"""
Distance-to-goal encoding over learning.

Tracks how the unique distance-to-goal (DTG) code in mFC changes as an animal learns a
maze. Per session (subject x maze x day) a per-neuron Poisson GLM is fit under trial-CV
with four nested models (mirroring place_direction.decision_encoding, minus the
decision-alignment layer):
    null         : intercept only (mean firing rate)
    reduced_pd   : DTG bases
    reduced_dtg  : PD bases
    full         : PD bases + DTG bases

Unique DTG deviance explained is the held-out deviance ratio of the full model over the
PD-only model:
    d2_distance_to_goal = 1 - D(y, mu_full) / D(y, mu_reduced_dtg)
pooled over ALL held-out navigation bins (not peri-decision windows). The same held-out
bins are also stratified by FIXED geodesic-distance bands (short / medium / long, plus an
`all` pool) so the code can be tracked separately along the distance axis. One model is fit
per neuron; bands are applied only at the evaluation step (NOT separate models per band).

Per-session encoding strength is summarised as the mean unique-DTG D2 across that session's
single units, then plotted / modelled against raw `day_on_maze`, separately per maze.

The raw day-trend is entangled with the behavioural slide over learning: the distribution of
distances visited, the bins/trials per session (-> estimation quality), and which neurons clear
min_spikes all change across days. Two confounds specifically threaten the short/medium/long
comparison: (1) bands hold very different bin counts (the long band is under-sampled by the
max_steps_to_goal cap), so their D2s differ in precision; (2) the count and within-band distance
sub-distribution of each band drift across days, so a band's apparent learning trend can be a
sampling effect. `aggregate_to_dtg_d2` therefore offers subsampling controls (control="count" /
"distribution", plus equalize_bands) that match held-out sampling across days within each
(subject, maze, band) -- and optionally across bands -- before pooling deviances; D2 is averaged
over repeated draws. `get_session_dtg_summary` has the across-day control ON by default
(control="distribution"); pass control=None for the raw view. There is no cross-day unit
tracking, so this is a population-level analysis throughout.

@peterdoohan
"""

# %% Imports
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy.stats import linregress, ttest_1samp
from sklearn.linear_model import PoissonRegressor

from GridMaze.analysis.core import get_sessions as gs
from GridMaze.analysis.place_direction import bases as pdb
from GridMaze.analysis.distance_to_goal import distributions as dd

# reuse the (private) fit/score machinery from the decision-aligned analysis verbatim
from GridMaze.analysis.place_direction.decision_encoding import (
    _build_navigation_spikes_df,
    _build_feature_sets,
    _search_alpha_per_cluster,
    _unit_poisson_deviance,
    _attach_cluster_metadata,
    _META_COLS,
)

# %% Global Variables
from GridMaze.paths import RESULTS_PATH, EXPERIMENT_INFO_PATH

RESULTS_DIR = RESULTS_PATH / "distance_to_goal"

with open(EXPERIMENT_INFO_PATH / "subject_IDs.json", "r") as f:
    SUBJECT_IDS = json.load(f)

_DTG_METRIC = ("distance_to_goal", "geodesic")
_BANDS = ("all", "short", "medium", "long")
MAZE_NAMES = ("maze_1", "maze_2", "rooms_maze")
_D2_COLS = ["cluster_unique_ID", "band", "d2_distance_to_goal", "n_bins"]

# `_build_feature_sets` forwards this to distributions.get_distance_percentile, which treats
# its argument as a 0-1 FRACTION; 90 overflows that and falls through to the max edge, so the
# DTG gamma bases tile the FULL geodesic range. Kept at 90 to match the DTG basis used in
# place_direction.decision_encoding (its `dtg_max_distance_pct` default). Not a tunable here.
_DTG_MAX_DISTANCE_PCT = 90

# Poisson GLM fitting. We standardise the design columns (see _standardize_columns) so lbfgs
# converges quickly, which lets us cap iterations well below decision_encoding's 10_000 and use
# a fixed alpha (alpha="opt" inner-CV is ~40x slower -- impractical across all sessions/days).
_MAX_ITER = 1000


# %% Geodesic distance bands


def get_geodesic_tertile_edges():
    """Fixed (t1, t2) geodesic-distance tertile edges from the saved pooled distribution.

    `get_distance_percentile` treats `percentile` as a 0-1 FRACTION (it computes
    total_counts * percentile), so the tertiles are 1/3 and 2/3 -- not 33/67.
    """
    t1 = dd.get_distance_percentile(_DTG_METRIC, 1 / 3)
    t2 = dd.get_distance_percentile(_DTG_METRIC, 2 / 3)
    return float(t1), float(t2)


def _assign_band(geodesic_values, edges):
    """Map geodesic distances to band labels given (t1, t2) edges.

    short < t1, medium in [t1, t2), long >= t2. Non-finite distance -> None (only ever
    occurs in non-navigation bins, which are never scored, so these drop out harmlessly).
    """
    t1, t2 = edges
    g = np.asarray(geodesic_values, dtype=float)
    band = np.full(g.shape, None, dtype=object)
    finite = np.isfinite(g)
    band[finite & (g < t1)] = "short"
    band[finite & (g >= t1) & (g < t2)] = "medium"
    band[finite & (g >= t2)] = "long"
    return band


def _standardize_columns(X, mask):
    """Z-score each column of design matrix `X` using stats from the `mask` (navigation) rows.

    Standardising the basis columns conditions the Poisson GLM so lbfgs converges in far fewer
    iterations, and makes a single fixed `alpha` comparable across features and neurons. Stats
    use only navigation rows (the only rows ever fit/scored); zero-variance columns (e.g. the
    null model's intercept column) pass through unchanged. Centering/scaling does not involve y,
    so using all navigation rows (not just train) does not leak label information into D2.
    """
    Xm = X[mask]
    mu = Xm.mean(axis=0)
    sd = Xm.std(axis=0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


# %% Session-level DTG encoding


def get_session_dtg_encoding(
    session,
    resolution=0.2,
    pd_n_bases=20,
    dtg_metric=_DTG_METRIC,
    dtg_n_bases=8,
    dtg_basis="gamma",
    n_folds=10,
    min_trials=5,
    min_spikes=500,
    max_steps_to_goal=30,
    include_multi_units=False,
    alpha=1e-1,
    alpha_range=np.logspace(-3, 3, 10),
    n_inner_folds=4,
    random_state=0,
    verbose=False,
):
    """Fit per-cluster Poisson GLMs under trial-CV and emit one sample row per
    (cluster_unique_ID, held-out navigation bin).

    Reuses `_build_navigation_spikes_df` / `_build_feature_sets` (the four nested feature
    sets), standardises the design columns (`_standardize_columns`), then scores every held-out
    navigation bin (not peri-decision windows). `alpha` defaults to a fixed 1e-1 -- the sweet
    spot on the standardised design (matches the d2 of weaker alphas but converges faster;
    larger alphas start shrinking real signal). Set `alpha="opt"` for per-cluster inner k-fold
    CV over `alpha_range` (principled but ~40x slower, impractical across all sessions/days).

    Returns
    -------
    samples_df : one row per (cluster_unique_ID, held-out navigation bin) with `y`,
        `mu_null`, `mu_reduced_pd`, `mu_reduced_dtg`, `mu_full`, the geodesic
        `distance_to_goal`, `trial`, `fold`, `bin_idx`, plus session metadata. Aggregate to
        per-band unique-DTG D2 via `aggregate_to_dtg_d2`. The fold count adapts to the trial
        count (min(n_folds, n_trials)), so sparse early-learning sessions still contribute
        (leave-one-trial-out when few); a session with < `min_trials` trials returns empty.
    """
    # 1) PD bases: all OTHER same-maze sessions (cached); unchanged from decision_encoding
    bases_df = pdb.get_session_pd_bases(session, n_bases=pd_n_bases, dim_red="pca")

    # 2) Binned navigation + spike data (all phases kept as spacers; DTG plumbed through)
    navigation_spikes_df = _build_navigation_spikes_df(
        session,
        resolution=resolution,
        max_steps_to_goal=max_steps_to_goal,
        min_spikes=min_spikes,
        include_multi_units=include_multi_units,
    )
    simple_maze = session.simple_maze()

    # 3) Nested feature sets {name -> (n_bins, n_features)} + spike-count matrix
    feature_sets, Y, cluster_unique_IDs = _build_feature_sets(
        navigation_spikes_df,
        simple_maze,
        bases_df,
        dtg_metric=dtg_metric,
        dtg_n_bases=dtg_n_bases,
        dtg_basis=dtg_basis,
        dtg_max_distance_pct=_DTG_MAX_DISTANCE_PCT,
    )

    # 4) Per-bin arrays for masking / labelling
    bin_trials = navigation_spikes_df.trial.values.ravel()
    dtg_per_bin = navigation_spikes_df[dtg_metric].values.ravel()  # raw geodesic, NaN preserved
    nav_per_bin = (navigation_spikes_df[("trial_phase", "")] == "navigation").values.ravel()

    # standardise design columns on navigation bins -> fast lbfgs convergence + alpha comparable
    # across features/neurons (zero-variance columns like the null intercept pass through)
    feature_sets = {name: _standardize_columns(X, nav_per_bin) for name, X in feature_sets.items()}

    # 5) Random k-fold split by trial number. Adapt the fold count to the trial count so sparse
    # EARLY-LEARNING sessions still contribute (day 1-2 often run < n_folds trials): fall back to
    # min(n_folds, n_trials) folds -- i.e. leave-one-trial-out when trials are few. Sessions with
    # < min_trials are skipped (too sparse for any meaningful CV).
    all_trials = navigation_spikes_df.trial.dropna().unique()
    if len(all_trials) < min_trials:
        if verbose:
            print(f"  {session.name}: only {len(all_trials)} trials (< min_trials={min_trials}); skipping")
        return pd.DataFrame()
    effective_folds = min(n_folds, len(all_trials))
    rng = np.random.default_rng(seed=random_state)
    test_trials_per_fold = np.array_split(rng.permutation(all_trials), effective_folds)

    # 6) Per-fold per-cluster fitting + scoring of all held-out navigation bins
    fold_results = [
        _process_fold_navigation(
            fold=i,
            test_trials=test_trials_per_fold[i],
            all_trials=all_trials,
            bin_trials=bin_trials,
            feature_sets=feature_sets,
            Y=Y,
            dtg_per_bin=dtg_per_bin,
            nav_per_bin=nav_per_bin,
            cluster_unique_IDs=cluster_unique_IDs,
            alpha=alpha,
            alpha_range=alpha_range,
            n_inner_folds=n_inner_folds,
            random_state=random_state,
            verbose=verbose,
        )
        for i in range(effective_folds)
    ]
    fold_results = [df for df in fold_results if df is not None and not df.empty]
    samples_df = pd.concat(fold_results, ignore_index=True) if fold_results else pd.DataFrame()
    if samples_df.empty:
        return samples_df

    # 7) Attach session metadata and return sample-level df
    samples_df["session_name"] = session.name
    samples_df["subject_ID"] = session.subject_ID
    samples_df["maze_name"] = session.maze_name
    samples_df["day_on_maze"] = session.day_on_maze
    return samples_df


def _process_fold_navigation(
    fold,
    test_trials,
    all_trials,
    bin_trials,
    feature_sets,
    Y,
    dtg_per_bin,
    nav_per_bin,
    cluster_unique_IDs,
    alpha,
    alpha_range,
    n_inner_folds,
    random_state,
    verbose,
):
    """Fit one Poisson GLM per (cluster, feature set) on the fold's training navigation
    bins, then emit one row per (cluster, held-out navigation bin).

    Train/test split by trial number: train_trials = all_trials - test_trials. Only
    navigation bins are trained on or scored; the held-out scoring set is every navigation
    bin whose trial is in the test fold. If `alpha == "opt"`, each cluster's alpha is picked
    by inner k-fold CV over the training trials, independently per feature set.
    """
    if verbose:
        print(f"  fold {fold}")
    train_trials = np.setdiff1d(all_trials, test_trials)
    train_mask = np.isin(bin_trials, train_trials) & nav_per_bin
    test_mask = np.isin(bin_trials, test_trials) & nav_per_bin
    test_bin_idx = np.where(test_mask)[0]
    if test_bin_idx.size == 0:
        return None

    # per-feature-set per-cluster alpha: fixed scalar or inner-CV searched
    if alpha == "opt":
        if verbose:
            print(f"    inner-CV alpha search (fold {fold})")
        # sklearn's Poisson log-link emits harmless "divide by zero in log" warnings at
        # near-zero predictions on sparse spike bins during fitting+scoring; silence here.
        with np.errstate(divide="ignore", invalid="ignore"):
            alphas_per_set = {
                name: _search_alpha_per_cluster(
                    X,
                    Y,
                    train_trials,
                    bin_trials,
                    nav_per_bin,
                    alpha_range,
                    n_inner_folds,
                    random_state + fold,
                )
                for name, X in feature_sets.items()
            }
    else:
        alphas_per_set = {name: np.full(len(cluster_unique_IDs), float(alpha)) for name in feature_sets}

    test_trial_of_bins = bin_trials[test_bin_idx]
    test_dtg = dtg_per_bin[test_bin_idx].astype(float)

    frames = []
    for c_idx, cuid in enumerate(cluster_unique_IDs):
        y_train = Y[train_mask, c_idx]
        # fit each feature set for this cluster, predict on the held-out navigation bins
        # (np.errstate silences sklearn's harmless Poisson log-link divide-by-zero warnings)
        mus = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, X in feature_sets.items():
                m = PoissonRegressor(alpha=alphas_per_set[name][c_idx], max_iter=_MAX_ITER)
                m.fit(X[train_mask], y_train)
                mus[name] = m.predict(X[test_mask])
        frames.append(
            pd.DataFrame(
                {
                    "cluster_unique_ID": cuid,
                    "trial": test_trial_of_bins,
                    "fold": fold,
                    "bin_idx": test_bin_idx,  # global bin position (unique within session, shared across clusters)
                    "y": Y[test_bin_idx, c_idx].astype(float),
                    "mu_null": mus["null"],
                    "mu_reduced_pd": mus["reduced_pd"],
                    "mu_reduced_dtg": mus["reduced_dtg"],
                    "mu_full": mus["full"],
                    "distance_to_goal": test_dtg,
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else None


# %% Cross-session driver


def _safe_session_dtg_encoding(session, **session_kwargs):
    """Run get_session_dtg_encoding on one session, returning None on error (so one bad
    session can't abort an overnight batch)."""
    try:
        return get_session_dtg_encoding(session, **session_kwargs)
    except Exception as e:
        print(f"Error processing {session.name}: {e!r}")
        return None


def get_dtg_encoding_summary(
    maze_names=MAZE_NAMES,
    days_on_maze="all",
    n_jobs=-1,
    save=False,
    verbose=True,
    **session_kwargs,
):
    """Run the session-level DTG encoding over all sessions (all days, for the learning
    curve) and concatenate the sample-level dfs.

    No D2 aggregation here -- each row stays a held-out sample tagged with `session_name`,
    so per-band aggregation can be applied later via `aggregate_to_dtg_d2`. `days_on_maze`
    defaults to "all" (NOT "late") so the full learning curve is sampled. `session_kwargs`
    are forwarded to `get_session_dtg_encoding`. Sessions that error out are skipped (logged).
    """
    save_path = RESULTS_DIR / "dtg_learning_samples.parquet"
    if not save and save_path.exists():
        if verbose:
            print(f"Loading from {save_path}")
        return pd.read_parquet(save_path)

    sessions = gs.get_maze_sessions(
        subject_IDs=SUBJECT_IDS,
        maze_names=list(maze_names),
        days_on_maze=days_on_maze,
        with_data=["navigation_df", "navigation_spike_counts_df", "cluster_metrics", "trials_df"],
        must_have_data=True,
    )
    if verbose:
        print(f"Processing {len(sessions)} sessions with n_jobs={n_jobs} ...")

    if n_jobs in (None, 1):
        dfs = [_safe_session_dtg_encoding(s, verbose=verbose, **session_kwargs) for s in sessions]
    else:
        dfs = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
            delayed(_safe_session_dtg_encoding)(s, **session_kwargs) for s in sessions
        )

    dfs = [d for d in dfs if d is not None and not d.empty]
    samples_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if samples_df.empty:
        # never cache an empty result: a poisoned cache would silently mask the failure on
        # later save=False loads. An all-empty run usually means every session errored
        # (e.g. an unknown kwarg forwarded via session_kwargs to get_session_dtg_encoding).
        print("WARNING: 0 sessions produced data -> not caching. Check the kwargs forwarded to get_session_dtg_encoding.")
        return samples_df
    if save:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        samples_df.to_parquet(save_path)
        if verbose:
            print(f"Saved {len(samples_df)} rows from {len(dfs)} sessions to {save_path}")
    return samples_df


# %% Aggregation to unique-DTG D2


def _deviance_table(samples_df, edges):
    """Per-held-out-bin deviance table: cluster_unique_ID, session_name, bin_idx, band (None
    off-band), d_full, d_reduced_dtg. Shared input to the raw and controlled aggregations."""
    y = samples_df.y.values.astype(float)
    return pd.DataFrame(
        {
            "cluster_unique_ID": samples_df.cluster_unique_ID.astype(str).values,
            "session_name": samples_df.session_name.astype(str).values,
            "bin_idx": samples_df.bin_idx.values,
            "band": _assign_band(samples_df["distance_to_goal"].values, edges),
            "d_full": _unit_poisson_deviance(y, samples_df.mu_full.values),
            "d_reduced_dtg": _unit_poisson_deviance(y, samples_df.mu_reduced_dtg.values),
        }
    )


def _d2_from_deviance_table(tbl):
    """Sum per-row Poisson deviances per (cluster_unique_ID, band) and form unique-DTG D2.

    D2 = 1 - sum(d_full) / sum(d_reduced_dtg). A non-positive reduced-model deviance -> NaN;
    negative D2 is kept (a worse full model on held-out data is meaningful)."""
    grouped = tbl.groupby(["cluster_unique_ID", "band"], observed=True, sort=False)
    summed = grouped[["d_full", "d_reduced_dtg"]].sum()
    summed["n_bins"] = grouped.size()
    summed = summed.reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        summed["d2_distance_to_goal"] = np.where(
            summed.d_reduced_dtg.values > 0,
            1.0 - summed.d_full.values / summed.d_reduced_dtg.values,
            np.nan,
        )
    summed["cluster_unique_ID"] = summed.cluster_unique_ID.astype(str)
    summed["band"] = summed.band.astype(str)
    return summed[["cluster_unique_ID", "band", "d2_distance_to_goal", "n_bins"]]


def _build_bin_table(samples_df, edges):
    """Unique held-out bins (cluster-independent) with band + metadata, for sampling control.
    One row per (session_name, bin_idx); off-band (non-finite distance) bins dropped."""
    cols = ["session_name", "subject_ID", "maze_name", "day_on_maze", "bin_idx", "distance_to_goal"]
    bins = samples_df[cols].drop_duplicates(["session_name", "bin_idx"]).copy()
    bins["session_name"] = bins.session_name.astype(str)
    bins["band"] = _assign_band(bins["distance_to_goal"].values, edges)
    return bins.dropna(subset=["band"]).reset_index(drop=True)


def _assign_sub_bins(bins, n_distance_bins):
    """Add a `sub_bin` column: quantile sub-bins of geodesic distance WITHIN each band (fixed
    edges from the pooled within-band distances), used to match the within-band distance shape."""
    bins = bins.copy()
    sub = np.zeros(len(bins), dtype=int)
    for _, g in bins.groupby("band", sort=False):
        vals = g.distance_to_goal.values
        q = np.unique(np.quantile(vals, np.linspace(0, 1, n_distance_bins + 1)))
        sb = np.zeros(len(vals), dtype=int) if len(q) < 2 else np.clip(np.digitize(vals, q[1:-1]), 0, len(q) - 2)
        sub[g.index.values] = sb
    bins["sub_bin"] = sub
    return bins


def _select_controlled_bins(bins, control, equalize_bands, rng):
    """Return the kept bins (rows of the bin table) after the across-day sampling control
    (and optional cross-band equalisation). Subsampling uses `rng`.

    control="count"        : per (subject, maze, band), subsample each day to the min-over-days
                             bin count.
    control="distribution" : per (subject, maze, band, sub_bin), subsample each day to the
                             min-over-days count (matches count AND within-band distance shape).
    equalize_bands=True    : second pass capping each (subject, maze, day) to its min band count,
                             so short/medium/long are mutually sampling-matched on each day.
    """
    if control == "count":
        sel_keys = ["subject_ID", "maze_name", "band", "day_on_maze"]
        # target per (subject, maze, band) = min bin count over the days that sampled the band
        targets = bins.groupby(sel_keys).size().groupby(level=["subject_ID", "maze_name", "band"]).min()

        def target_of(keys):  # keys = (subject, maze, band, day)
            return int(targets.loc[keys[:3]])

    elif control == "distribution":
        sel_keys = ["subject_ID", "maze_name", "band", "sub_bin", "day_on_maze"]
        band_level = ["subject_ID", "maze_name", "band"]
        sub_level = ["subject_ID", "maze_name", "band", "sub_bin"]
        n_band_days = bins.groupby(band_level).day_on_maze.nunique()
        cell = bins.groupby(sel_keys).size()
        sub_min = cell.groupby(level=sub_level).min()
        sub_ndays = cell.groupby(level=sub_level).size()

        def target_of(keys):  # keys = (subject, maze, band, sub_bin, day)
            # match a sub-bin across days only if EVERY day that sampled the band populates it,
            # so each day keeps an identical per-sub-bin count (matched count AND distance shape).
            sub_key, band_key = keys[:4], keys[:3]
            if int(sub_ndays.loc[sub_key]) < int(n_band_days.loc[band_key]):
                return 0
            return int(sub_min.loc[sub_key])

    else:
        raise ValueError(f"control must be None, 'count', or 'distribution'; got {control!r}")

    kept = []
    for keys, g in bins.groupby(sel_keys, sort=False):
        t = target_of(keys)
        if t <= 0:
            continue
        idx = g.index.values
        kept.append(g.loc[idx if len(idx) <= t else rng.choice(idx, size=t, replace=False)])
    if not kept:
        return bins.iloc[:0]
    kept = pd.concat(kept)

    if equalize_bands:
        band_target = (
            kept.groupby(["subject_ID", "maze_name", "day_on_maze", "band"])
            .size()
            .groupby(level=["subject_ID", "maze_name", "day_on_maze"])
            .min()
        )
        capped = []
        for keys, g in kept.groupby(["subject_ID", "maze_name", "day_on_maze", "band"], sort=False):
            t = int(band_target.loc[keys[:3]])
            if t <= 0:
                continue
            idx = g.index.values
            capped.append(g.loc[idx if len(idx) <= t else rng.choice(idx, size=t, replace=False)])
        kept = pd.concat(capped) if capped else kept.iloc[:0]
    return kept


def aggregate_to_dtg_d2(
    samples_df,
    edges=None,
    control=None,
    equalize_bands=False,
    n_distance_bins=6,
    n_repeats=20,
    random_state=0,
):
    """Pool held-out bins per (cluster_unique_ID, band) and compute unique-DTG D2.

    Per (cluster, band): d2_distance_to_goal = 1 - D(y, mu_full) / D(y, mu_reduced_dtg), with
    the deviances SUMMED over the band's held-out bins. The `all` band pools every held-out bin
    (its D2 is the ratio over the full set, not the mean of the three band D2s). Negative D2 is
    kept; a non-positive reduced-model deviance -> NaN.

    Sampling controls (see module docstring) act on the stratified bands (short/medium/long)
    only; `all` is always the full pool. They equalise held-out sampling ACROSS DAYS within each
    (subject, maze, band), so a band's learning trend is not confounded by how much / what part
    of the band the animal sampled each day:
        control=None           : no control (pool every bin).
        control="count"        : subsample each day to the min-over-days bin count for that
                                 (subject, maze, band).
        control="distribution" : also match the within-band geodesic-distance shape across days
                                 (band split into `n_distance_bins` quantile sub-bins; each day
                                 subsampled to the per-sub-bin min over days). Strongest control.
    `equalize_bands=True` adds a pass capping each (subject, maze, day) to its min band count so
    short/medium/long are mutually sampling-matched (precision) -- at the cost of dragging the
    better-sampled bands down to the sparsest one.

    Controlled D2 is averaged over `n_repeats` random subsamples (selection is stochastic).
    Requires the `bin_idx` column (from get_session_dtg_encoding): a subsample is a property of
    the session's bins and is shared across that session's clusters.

    Output: long df [cluster_unique_ID, band, d2_distance_to_goal, n_bins] + per-cluster
    metadata (subject_ID, session_name, maze_name, day_on_maze).
    """
    if samples_df.empty:
        return pd.DataFrame(columns=_D2_COLS + _META_COLS)
    if edges is None:
        edges = get_geodesic_tertile_edges()

    tbl = _deviance_table(samples_df, edges)
    all_part = _d2_from_deviance_table(tbl.assign(band="all"))  # full pool (controls don't touch `all`)

    if control is None:
        strat = _d2_from_deviance_table(tbl.dropna(subset=["band"]))
        result = pd.concat([all_part, strat], ignore_index=True)
        return _attach_cluster_metadata(result, samples_df)

    # controlled: short/medium/long from repeated matched subsamples of the bins
    bins = _build_bin_table(samples_df, edges)
    if control == "distribution":
        bins = _assign_sub_bins(bins, n_distance_bins)
    tbl["_binkey"] = tbl.session_name + "||" + tbl.bin_idx.astype(str)
    strat_tbl = tbl.dropna(subset=["band"])

    reps = []
    for r in range(n_repeats):
        rng = np.random.default_rng(random_state + r)
        kept = _select_controlled_bins(bins, control, equalize_bands, rng)
        keep_keys = set((kept.session_name.astype(str) + "||" + kept.bin_idx.astype(str)).values)
        reps.append(_d2_from_deviance_table(strat_tbl[strat_tbl._binkey.isin(keep_keys)]))
    band_part = (
        pd.concat(reps, ignore_index=True)
        .groupby(["cluster_unique_ID", "band"], as_index=False)[["d2_distance_to_goal", "n_bins"]]
        .mean()
    )
    result = pd.concat([all_part[all_part.band == "all"], band_part], ignore_index=True)
    return _attach_cluster_metadata(result, samples_df)


def dtg_control_retention(
    samples_df, edges=None, control="count", equalize_bands=False, n_distance_bins=6, random_state=0, verbose=True
):
    """Per (maze, band): held-out bin counts before vs after the sampling control, with %
    retained (one representative draw). Quantifies how much data each control removes -- useful
    given the long band is already under-sampled by the max_steps_to_goal cap."""
    if edges is None:
        edges = get_geodesic_tertile_edges()
    bins = _build_bin_table(samples_df, edges)
    if control == "distribution":
        bins = _assign_sub_bins(bins, n_distance_bins)
    kept = _select_controlled_bins(bins, control, equalize_bands, np.random.default_rng(random_state))
    keep_keys = set((kept.session_name.astype(str) + "||" + kept.bin_idx.astype(str)).values)
    bins = bins.assign(kept=(bins.session_name + "||" + bins.bin_idx.astype(str)).isin(keep_keys))
    rep = bins.groupby(["maze_name", "band"]).agg(n_raw=("kept", "size"), n_kept=("kept", "sum")).reset_index()
    rep["pct_kept"] = (100 * rep.n_kept / rep.n_raw.replace(0, np.nan)).round(1)
    if verbose:
        print(f"control={control!r} equalize_bands={equalize_bands}:")
        print(rep.to_string(index=False))
    return rep


def get_session_dtg_summary(
    samples_df=None,
    d2_df=None,
    edges=None,
    min_bins=0,
    control="distribution",
    equalize_bands=False,
    n_distance_bins=6,
    n_repeats=20,
    random_state=0,
):
    """Per (subject_ID, maze_name, day_on_maze, band): mean unique-DTG D2 across that session's
    single units (one session per subject x maze x day).

    The across-day sampling control is ON by default (`control="distribution"`) so each band's
    learning trend is not confounded by how the animal sampled that band over days. Pass
    `control=None` for the raw summary, `control="count"` for count-only matching, and
    `equalize_bands=True` to also make short/medium/long mutually comparable. See
    `aggregate_to_dtg_d2`. `min_bins` drops sparse (cluster, band) cells before averaging.
    """
    if d2_df is None:
        if samples_df is None:
            raise ValueError("provide either samples_df or d2_df")
        d2_df = aggregate_to_dtg_d2(
            samples_df,
            edges=edges,
            control=control,
            equalize_bands=equalize_bands,
            n_distance_bins=n_distance_bins,
            n_repeats=n_repeats,
            random_state=random_state,
        )
    if d2_df.empty:
        return d2_df
    if min_bins:
        d2_df = d2_df[d2_df.n_bins >= min_bins]
    return d2_df.groupby(["subject_ID", "maze_name", "day_on_maze", "band"], as_index=False).agg(
        mean_d2=("d2_distance_to_goal", "mean"),
        n_units=("cluster_unique_ID", "nunique"),
    )


# %% Plotting + stats


def plot_dtg_d2_over_days(
    session_summary_df,
    bands=_BANDS,
    maze_names=MAZE_NAMES,
    colors=None,
    print_stats=True,
    axes=None,
):
    """Mean +/- SEM per-session unique-DTG D2 across subjects vs raw day_on_maze, one panel
    per band, mazes as separate hue lines. SEM is across subjects (one session per subject x
    maze x day). Optionally prints the learning-trend stats. Returns the axes array."""
    missing = {"band", "maze_name", "day_on_maze", "mean_d2"} - set(session_summary_df.columns)
    if missing:
        raise ValueError(
            f"plot_dtg_d2_over_days expects a session-summary df from get_session_dtg_summary "
            f"(missing columns {sorted(missing)}). If you have the sample-level df, run "
            f"get_session_dtg_summary(samples_df) first, then plot its output."
        )
    if axes is None:
        _, axes = plt.subplots(1, len(bands), figsize=(4 * len(bands), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, band in zip(axes, bands):
        band_df = session_summary_df[
            (session_summary_df.band == band) & (session_summary_df.maze_name.isin(list(maze_names)))
        ]
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="k", ls="--", alpha=0.5)
        ax.set_xlabel("day on maze")
        ax.set_ylabel("unique DTG\nvariance explained" if ax is axes[0] else "")
        ax.set_title(band, fontsize=10)
        if band_df.empty:
            continue
        sns.lineplot(
            data=band_df,
            x="day_on_maze",
            y="mean_d2",
            hue="maze_name",
            errorbar="se",
            err_style="band",
            palette=colors,
            ax=ax,
        )
        legend = ax.get_legend()
        if legend is not None:
            if ax is axes[0]:
                legend.set_title(None)
            else:
                legend.remove()
    if print_stats:
        print_dtg_learning_stats(session_summary_df, bands=bands, maze_names=maze_names)
    return axes


def print_dtg_learning_stats(session_summary_df, bands=_BANDS, maze_names=MAZE_NAMES):
    """Per (band, maze): mixed model of per-session-mean D2 on day_on_maze (subject random
    intercept) + per-subject linregress slope with one-sample t-test vs 0. Printed to stdout."""
    missing = {"band", "maze_name", "day_on_maze", "mean_d2"} - set(session_summary_df.columns)
    if missing:
        raise ValueError(
            f"print_dtg_learning_stats expects a session-summary df from get_session_dtg_summary "
            f"(missing columns {sorted(missing)}); run get_session_dtg_summary(samples_df) first."
        )
    for band in bands:
        for maze in maze_names:
            df = session_summary_df[
                (session_summary_df.band == band) & (session_summary_df.maze_name == maze)
            ].dropna(subset=["mean_d2"])
            if df.empty:
                continue
            print(f"\n===== band={band}  maze={maze} =====")
            # mixed model: day_on_maze fixed effect, subject random intercept
            try:
                m = smf.mixedlm("mean_d2 ~ day_on_maze", data=df, groups=df["subject_ID"]).fit(reml=False)
                coef = m.params.get("day_on_maze", np.nan)
                pval = m.pvalues.get("day_on_maze", np.nan)
                print(f"  mixedlm day_on_maze coef={coef:+.5f}  p={pval:.4g}  (n_obs={len(df)})")
            except Exception as e:
                print(f"  mixedlm failed: {e!r}")
            # per-subject regression slopes + one-sample t-test vs 0
            slopes = [
                linregress(s.day_on_maze.values, s.mean_d2.values).slope
                for _, s in df.groupby("subject_ID")
                if s.day_on_maze.nunique() >= 2
            ]
            if len(slopes) >= 2:
                t, p = ttest_1samp(slopes, 0.0)
                print(f"  per-subject slope mean={np.mean(slopes):+.5f}  t={t:.2f}  p={p:.4g}  n={len(slopes)}")
            else:
                print(f"  per-subject slope: only {len(slopes)} subject(s) with >=2 days")


# %% Smoke test


def smoke_test(n_jobs=4):
    """End-to-end sanity check: one session, then a small multi-session (maze_1) run.
    Prints diagnostics (no figures saved). Returns (samples, d2, samples_all, sess)."""
    with_data = ["navigation_df", "navigation_spike_counts_df", "cluster_metrics", "trials_df"]

    print("=== geodesic tertile edges ===")
    edges = get_geodesic_tertile_edges()
    print(f"  t1={edges[0]:.4f}  t2={edges[1]:.4f}")

    print("\n=== one-session smoke test (m2, maze_1, day 5) ===")
    session = gs.get_maze_sessions(
        subject_IDs=[SUBJECT_IDS[0]],
        maze_names=["maze_1"],
        days_on_maze=[5],
        with_data=with_data,
        must_have_data=True,
    )  # single match -> get_maze_sessions returns one MazeSession (not a list)
    samples = get_session_dtg_encoding(session, verbose=True)
    print("samples.shape:", samples.shape)
    print("n clusters:", samples.cluster_unique_ID.nunique(), "| n folds:", samples.fold.nunique())
    print("rows per fold:\n", samples.groupby("fold").size())
    mu_cols = ["mu_null", "mu_reduced_pd", "mu_reduced_dtg", "mu_full"]
    print("all mu > 0:", bool((samples[mu_cols] > 0).all().all()))
    print("distance_to_goal describe:\n", samples.distance_to_goal.describe())

    print("\n=== aggregate one session ===")
    d2 = aggregate_to_dtg_d2(samples, edges=edges)
    print("d2 per band:\n", d2.groupby("band").d2_distance_to_goal.describe())
    print("n_bins per band:\n", d2.groupby("band").n_bins.agg(["min", "median", "max", "sum"]))

    print("\n=== small multi-session run (maze_1, days 3/7/11) ===")
    sessions = gs.get_maze_sessions(
        subject_IDs=SUBJECT_IDS,
        maze_names=["maze_1"],
        days_on_maze=[3, 7, 11],
        with_data=with_data,
        must_have_data=True,
    )
    dfs = Parallel(n_jobs=n_jobs, verbose=10)(delayed(_safe_session_dtg_encoding)(s) for s in sessions)
    dfs = [d for d in dfs if d is not None and not d.empty]
    samples_all = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    print("n sessions with data:", len(dfs), "| n rows:", len(samples_all))
    sess_raw = get_session_dtg_summary(samples_all, edges=edges, control=None)
    print("RAW mean_d2 by day x band:\n", sess_raw.pivot_table(index="day_on_maze", columns="band", values="mean_d2"))

    print("\n=== sampling control (control='distribution') ===")
    dtg_control_retention(samples_all, edges=edges, control="distribution")
    sess = get_session_dtg_summary(samples_all, edges=edges, control="distribution", n_repeats=5)
    print("CONTROLLED mean_d2 by day x band:\n", sess.pivot_table(index="day_on_maze", columns="band", values="mean_d2"))
    print_dtg_learning_stats(sess, maze_names=("maze_1",))
    return samples, d2, samples_all, sess_raw, sess


if __name__ == "__main__":
    smoke_test()
