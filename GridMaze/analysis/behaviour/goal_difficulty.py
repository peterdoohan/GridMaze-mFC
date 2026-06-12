"""
Goal-stratified excess-steps analysis.

Extends the excess-steps metric in performance_metrics.py by stratifying it per goal,
then relating goal-averaged excess steps to maze-structure metrics (principally goal
betweenness centrality and goal fitness). Single experimental condition, so we look
directly across subjects (no group/stim splits, unlike the related opto repo).

Outputs:
  - plot_excess_steps_heatmap: per-goal excess steps painted onto each maze silhouette.
  - plot_excess_steps_vs_metric: goal-averaged excess steps vs a maze metric, pooled
    across mazes with a single regression line.
@peterdoohan
"""

# %% Imports
import warnings
import textwrap
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import zscore, linregress, ttest_1samp, chi2
import statsmodels.api as sm
import statsmodels.formula.api as smf

from GridMaze.maze import representations as mr
from GridMaze.maze import metrics as mm
from GridMaze.maze import plotting as mp
from GridMaze.analysis.behaviour import performance_metrics as pm

# %% Global variables
MAZE_NAMES = ["maze_1", "maze_2", "rooms_maze"]
MAZE_MARKERS = {"maze_1": "s", "maze_2": "D", "rooms_maze": "o"}
METRIC_LABELS = {
    "goal_betweenness_centrality": "goal betweenness centrality",
    "goal_fitness": "goal fitness",
}

# %% Data assembly


def get_goal_excess_steps_df(last_n_days_on_maze=5, outlier_thres=500):
    """
    Per (maze_name, subject_ID, goal) mean excess steps over the last n days on each maze,
    with goal betweenness centrality & goal fitness attached.
    """
    df = pm.get_basic_behaviour_df()
    df = _filter_excess_steps_df(df, last_n_days_on_maze, outlier_thres)
    goal_df = df.groupby(["maze_name", "subject_ID", "goal"])["n_excess_steps"].mean().reset_index()
    goal_df = add_goal_metrics(goal_df)
    return goal_df


def add_goal_metrics(df, metrics=("goal_betweenness_centrality", "goal_fitness"), zscore_vars=False):
    """Map each (maze_name, goal) to scalar maze-structure metrics."""
    _df = df.copy()
    maze2maze = {m: mr.get_simple_maze(m) for m in MAZE_NAMES}
    # node betweenness centrality on the simple maze (goals are always nodes)
    maze2bc = {m: mp.get_simple_label2betweenness_centrality(maze) for m, maze in maze2maze.items()}
    maze2fitness = {m: mm.get_node_fitness(maze) for m, maze in maze2maze.items()}

    def _lookup(row, maze2dict):
        return maze2dict[row.maze_name].get(row.goal, np.nan)

    if "goal_betweenness_centrality" in metrics:
        v = _df.apply(lambda r: _lookup(r, maze2bc), axis=1)
        _df["goal_betweenness_centrality"] = zscore(v) if zscore_vars else v
    if "goal_fitness" in metrics:
        v = _df.apply(lambda r: _lookup(r, maze2fitness), axis=1)
        _df["goal_fitness"] = zscore(v) if zscore_vars else v
    return _df


def _filter_excess_steps_df(df, last_n_days_on_maze=5, outlier_thres=500):
    """Keep the last n days on each maze (per-maze max day_on_maze) and cap outlier trials."""
    df = df[df.maze_name.isin(MAZE_NAMES)].copy()
    if last_n_days_on_maze is not None:
        max_per_maze = df.groupby("maze_name")["day_on_maze"].transform("max")
        df = df[df.day_on_maze > (max_per_maze - last_n_days_on_maze)]
    if outlier_thres is not None:
        df = df[df.n_excess_steps <= outlier_thres]
    df = df.dropna(subset=["n_excess_steps"])
    return df


# %% Plotting


def plot_excess_steps_heatmap(
    goal_df=None,
    last_n_days_on_maze=5,
    outlier_thres=500,
    colormap="viridis",
    vmax=None,
    node_size=150,
    edge_size=6,
    axes=None,
):
    """Subject-averaged excess steps per goal, painted onto each maze (shared colour scale)."""
    if goal_df is None:
        goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    goal_means = goal_df.groupby(["maze_name", "goal"])["n_excess_steps"].mean()
    if vmax is None:
        vmax = goal_means.max()
    if axes is None:
        f, axes = plt.subplots(1, len(MAZE_NAMES), figsize=(3.5 * len(MAZE_NAMES), 3.5), clear=True)
    for ax, maze_name in zip(np.atleast_1d(axes), MAZE_NAMES):
        simple_maze = mr.get_simple_maze(maze_name)
        hm = goal_means.loc[maze_name].copy()  # Series indexed by goal label; rest filled grey
        mp.plot_simple_heatmap(
            simple_maze,
            hm,
            ax=ax,
            colormap=colormap,
            title=maze_name,
            value_label="excess steps",
            vmin=0,
            vmax=vmax,
            node_size=node_size,
            edge_size=edge_size,
        )


def plot_excess_steps_vs_metric(
    goal_df=None,
    var="goal_betweenness_centrality",
    last_n_days_on_maze=5,
    outlier_thres=500,
    point_color="#0077FF",
    line_color="silver",
    point_labels=True,
    xs_steps_thres=8,
    print_stats=True,
    ax=None,
):
    """
    Goal-averaged (across subjects) excess steps vs a maze metric, pooled across mazes.
    Mazes are distinguished by marker. The fit line is the mean of per-subject OLS fits,
    with a (first-order propagated) SEM band. Goals whose mean excess steps reach
    xs_steps_thres are text-labelled with the goal name.
    """
    if goal_df is None:
        goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    goal_means = (
        goal_df.groupby(["maze_name", "goal"])
        .agg(excess_steps=("n_excess_steps", "mean"), metric=(var, "first"))
        .reset_index()
        .dropna(subset=["metric", "excess_steps"])
    )
    fits = _get_per_subject_fits(goal_df, var)

    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(3, 3), clear=True)
    ax.spines[["top", "right"]].set_visible(False)
    for maze_name in MAZE_NAMES:
        m = goal_means[goal_means.maze_name == maze_name]
        ax.scatter(
            m.metric,
            m.excess_steps,
            marker=MAZE_MARKERS[maze_name],
            color=point_color,
            s=25,
            alpha=0.5,
            edgecolors="none",  # no darker perimeter rim from the edge stroke over the translucent fill
            label=maze_name,
            zorder=1,
        )
        if point_labels:
            for _, row in m[m.excess_steps >= xs_steps_thres].iterrows():
                ax.annotate(
                    str(row.goal),
                    (row.metric, row.excess_steps),
                    textcoords="offset points",
                    xytext=(2, 2),
                    fontsize=6,
                    alpha=0.6,
                )

    # fit line = mean of per-subject OLS fits, with SEM band (first-order propagation);
    # drawn above the scatter (higher zorder)
    x = np.linspace(goal_means.metric.min(), goal_means.metric.max(), 200)
    y = fits.intercept.mean() + fits.slope.mean() * x
    y_sem = np.sqrt(fits.intercept.sem() ** 2 + (x * fits.slope.sem()) ** 2)
    ax.fill_between(x, y - y_sem, y + y_sem, color=line_color, alpha=0.25, lw=0, zorder=2)
    ax.plot(x, y, color=line_color, lw=2, zorder=3)

    ax.set_xlabel(METRIC_LABELS.get(var, var))
    ax.set_ylabel("excess steps")
    # borderless horizontal legend sitting above the top of the plot
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(MAZE_NAMES),
        frameon=False,
        fontsize=7,
        columnspacing=1.0,
        handletextpad=0.3,
    )

    if print_stats:
        ols = linregress(goal_means.metric, goal_means.excess_steps)
        _print_metric_stats(goal_means, fits, var, ols)
    return goal_means


def plot_metric_slopes(
    goal_df=None,
    var="goal_betweenness_centrality",
    last_n_days_on_maze=5,
    outlier_thres=500,
    point_color="black",
    ax=None,
):
    """
    Companion to plot_excess_steps_vs_metric: per-subject excess-steps-vs-metric slopes
    as grey individual points, with a thick mean ± SEM marker (seaborn pointplot) and a
    significance marker from a one-sample t-test of the slopes vs 0. The metric name is
    used as the x-label.
    """
    if goal_df is None:
        goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    fits = _get_per_subject_fits(goal_df, var).assign(x="")
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(1.3, 2.5), clear=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    sns.stripplot(data=fits, x="x", y="slope", color="grey", alpha=0.5, size=4.8, zorder=1, ax=ax)
    sns.pointplot(
        data=fits,
        x="x",
        y="slope",
        errorbar="se",
        color=point_color,
        markersize=8.1,  # ~20% above the seaborn pointplot default (6.77)
        err_kws={"linewidth": 3, "zorder": 3},  # thick SEM line, no caps, in front of the grey points
        zorder=3,
        ax=ax,
    )
    # significance marker from one-sample t-test of the per-subject slopes vs 0
    _, p = ttest_1samp(fits.slope, 0)
    top, bot = max(fits.slope.max(), 0), min(fits.slope.min(), 0)
    pad = 0.15 * (top - bot)
    ax.text(0, top + pad, _p_to_stars(p), ha="center", va="bottom", fontsize=11)
    ax.set_ylim(bot - pad, top + 3 * pad)
    ax.set_xlabel(METRIC_LABELS.get(var, var), fontsize=8)  # metric name as the x-label
    ax.set_ylabel("slope")
    return fits


def plot_metric_contributions(
    goal_df=None,
    last_n_days_on_maze=5,
    outlier_thres=500,
    metrics=("goal_betweenness_centrality", "goal_fitness"),
    point_color="black",
    ax=None,
):
    """
    Visualise the joint-model result from test_metric_contributions: each subject's
    standardized PARTIAL slope (excess steps per SD, controlling for the other metric(s))
    for each maze metric — grey individual points + mean ± SEM marker, with significance
    stars from a one-sample t-test of the partial slopes vs 0. Significant non-zero markers
    for more than one metric => each contributes independently.
    """
    if goal_df is None:
        goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    metrics = list(metrics)
    fits = _get_per_subject_partial_fits(goal_df, metrics)
    long = fits.melt(id_vars="subject_ID", value_vars=metrics, var_name="metric", value_name="beta")
    label = {m: textwrap.fill(METRIC_LABELS.get(m, m), 16) for m in metrics}  # wrap long names
    order = [label[m] for m in metrics]
    long["metric"] = long["metric"].map(label)

    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(0.75 * len(metrics), 2), clear=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    sns.stripplot(data=long, x="metric", y="beta", order=order, color="grey", alpha=0.5, size=4.8, zorder=1, ax=ax)
    sns.pointplot(
        data=long,
        x="metric",
        y="beta",
        order=order,
        errorbar="se",
        color=point_color,
        markersize=8.1,
        err_kws={"linewidth": 3, "zorder": 3},
        linestyle="none",  # don't connect the per-metric means
        zorder=3,
        ax=ax,
    )
    # significance stars per metric from one-sample t-test of partial slopes vs 0
    top, bot = max(long.beta.max(), 0), min(long.beta.min(), 0)
    pad = 0.12 * (top - bot)
    for i, m in enumerate(metrics):
        _, p = ttest_1samp(fits[m], 0)
        ax.text(i, top + pad, _p_to_stars(p), ha="center", va="bottom", fontsize=11)
    ax.set_ylim(bot - pad, top + 3 * pad)
    ax.set_xlabel("")
    ax.set_ylabel("partial slope\n(excess steps / SD)")
    ax.tick_params(axis="x", labelsize=8)
    return fits


def plot_summary(last_n_days_on_maze=5, outlier_thres=500, colormap="viridis"):
    """
    Heatmaps (top row) + per metric an excess-steps-vs-metric scatter with its
    per-subject-slope companion (bottom row). Figure is 20% smaller than the natural size.
    """
    goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    metrics = list(METRIC_LABELS.keys())
    f = plt.figure(figsize=(4 * len(MAZE_NAMES) * 0.8, 7 * 0.8), constrained_layout=True, clear=True)
    outer = f.add_gridspec(2, 1)
    top = outer[0].subgridspec(1, len(MAZE_NAMES))
    heatmap_axes = [f.add_subplot(top[0, i]) for i in range(len(MAZE_NAMES))]
    plot_excess_steps_heatmap(goal_df=goal_df, colormap=colormap, axes=heatmap_axes)
    # each metric gets a wide scatter + a narrow slope companion
    bottom = outer[1].subgridspec(1, 2 * len(metrics), width_ratios=[3, 1] * len(metrics))
    for j, var in enumerate(metrics):
        plot_excess_steps_vs_metric(goal_df=goal_df, var=var, ax=f.add_subplot(bottom[0, 2 * j]))
        plot_metric_slopes(goal_df=goal_df, var=var, ax=f.add_subplot(bottom[0, 2 * j + 1]))
    return goal_df


# %% Stats


def test_metric_contributions(
    goal_df=None,
    last_n_days_on_maze=5,
    outlier_thres=500,
    metrics=("goal_betweenness_centrality", "goal_fitness"),
    confirmatory_lmm=True,
    print_stats=True,
):
    """
    Do betweenness centrality AND goal fitness each *uniquely* explain excess steps across
    goals, or is it driven by one? Subjects are treated as random.

    Primary test — two-stage (summary-statistics) random effects, robust for few subjects:
      1. z-score each metric (partial slopes become comparable in magnitude),
      2. per subject fit  excess_steps ~ z(metric_1) + z(metric_2)  (multiple regression),
      3. one-sample t-test of each metric's partial slopes across subjects vs 0.
    Also reports predictor collinearity (r, VIF), the single-predictor (marginal) slopes for
    contrast, and (confirmatory) a linear mixed model with random slopes per subject plus
    likelihood-ratio tests for dropping each predictor.

    Returns (fits_df, results_dict).
    """
    if goal_df is None:
        goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    metrics = list(metrics)
    df = goal_df.dropna(subset=metrics + ["n_excess_steps"]).copy()
    zcols = []
    for m in metrics:
        df["z_" + m] = zscore(df[m])
        zcols.append("z_" + m)

    # (a) predictor collinearity at the goal level
    goal_lvl = df.drop_duplicates(["maze_name", "goal"])
    r_pred = goal_lvl[metrics[0]].corr(goal_lvl[metrics[1]]) if len(metrics) == 2 else np.nan
    vif = 1 / (1 - r_pred ** 2) if len(metrics) == 2 else np.nan

    # (b) per-subject multiple regression -> partial (unique) standardized slopes
    fits = _get_per_subject_partial_fits(goal_df, metrics)

    # (c) random-effects inference: one-sample t-test of partial slopes across subjects
    results = {}
    for m in metrics:
        t, p = ttest_1samp(fits[m], 0)
        results[m] = {"mean_beta": fits[m].mean(), "sem": fits[m].sem(), "t": t, "p": p}

    if print_stats:
        print("=== Unique contributions of maze metrics to excess steps (subjects random) ===")
        if len(metrics) == 2:
            print(f"Predictor collinearity (goal level): r={r_pred:+.3f}, VIF={vif:.2f}")
        print(f"\nJoint model — per-subject  excess ~ {' + '.join('z(' + m + ')' for m in metrics)};"
              f" t-test of partial betas vs 0 (n={len(fits)} subjects):")
        for m in metrics:
            rr = results[m]
            print(f"  {m:32s} beta={rr['mean_beta']:+.3f} ± {rr['sem']:.3f}  "
                  f"t={rr['t']:+.2f}  p={rr['p']:.4g}  {_p_to_stars(rr['p'])}")
        print("\nFor contrast — single-predictor (marginal) standardized slopes:")
        for m in metrics:
            sl = np.array(
                [sm.OLS(s["n_excess_steps"], sm.add_constant(s["z_" + m])).fit().params["z_" + m]
                 for _, s in df.groupby("subject_ID")]
            )
            t, p = ttest_1samp(sl, 0)
            print(f"  {m:32s} beta={sl.mean():+.3f}  t={t:+.2f}  p={p:.4g}  {_p_to_stars(p)}")

        if confirmatory_lmm:
            _print_confirmatory_lmm(df, metrics, zcols)

    return fits, results


def _print_confirmatory_lmm(df, metrics, zcols):
    """Confirmatory LMM (random slopes per subject) + LRT for dropping each predictor."""
    re_formula = "~" + " + ".join(zcols)
    try:
        with warnings.catch_warnings():  # random-slope LMMs on few subjects warn about boundaries
            warnings.simplefilter("ignore")
            full = smf.mixedlm("n_excess_steps ~ " + " + ".join(zcols), df,
                               groups=df["subject_ID"], re_formula=re_formula).fit(reml=False)
            lrt = {}
            for m in metrics:
                others = [c for c in zcols if c != "z_" + m]
                reduced_formula = "n_excess_steps ~ " + (" + ".join(others) if others else "1")
                reduced = smf.mixedlm(reduced_formula, df, groups=df["subject_ID"],
                                      re_formula=re_formula).fit(reml=False)
                lrt[m] = 2 * (full.llf - reduced.llf)
        print("\nConfirmatory LMM (random intercept + random slopes / subject); corroborative:")
        for m in metrics:
            print(f"  {('z_' + m):32s} beta={full.params['z_' + m]:+.3f}  p={full.pvalues['z_' + m]:.4g}")
        for m in metrics:
            p_lrt = chi2.sf(lrt[m], 1)
            print(f"  LRT drop {m:28s} LR={lrt[m]:.2f}, df=1, p={p_lrt:.4g}  {_p_to_stars(p_lrt)}")
    except Exception as e:  # random-slope LMMs can hit boundaries with few subjects
        print(f"\nConfirmatory LMM skipped (did not fit cleanly: {e}). Rely on the two-stage test above.")


def _p_to_stars(p):
    """Significance asterisks for a p-value ('n.s.' if not significant)."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _get_per_subject_partial_fits(goal_df, metrics):
    """
    Per-subject standardized PARTIAL slopes from the joint model
    excess_steps ~ z(metric_1) + z(metric_2) + ...  (each metric controlling for the others).
    Returns a wide df: subject_ID + one column of partial betas per metric.
    """
    metrics = list(metrics)
    df = goal_df.dropna(subset=metrics + ["n_excess_steps"]).copy()
    zcols = []
    for m in metrics:
        df["z_" + m] = zscore(df[m])
        zcols.append("z_" + m)
    rows = []
    for subject_ID, s in df.groupby("subject_ID"):
        res = sm.OLS(s["n_excess_steps"], sm.add_constant(s[zcols])).fit()
        rows.append({"subject_ID": subject_ID, **{m: res.params["z_" + m] for m in metrics}})
    return pd.DataFrame(rows)


def _get_per_subject_fits(goal_df, var):
    """Per-subject OLS fit of excess steps on a maze metric (pooled across mazes)."""
    df = goal_df.dropna(subset=[var, "n_excess_steps"])
    rows = []
    for subject_ID, s in df.groupby("subject_ID"):
        fit = linregress(s[var], s["n_excess_steps"])
        rows.append({"subject_ID": subject_ID, "slope": fit.slope, "intercept": fit.intercept})
    return pd.DataFrame(rows)


def _print_metric_stats(goal_means, fits, var, ols):
    """
    OLS on goal means (matches the scatter cloud; inference at the goal level) plus a
    subject-level random-effects test: one-sample t-test of the per-subject slopes vs 0
    (mirrors the related opto repo).
    """
    print(f"\n=== excess steps vs {var} ===")
    print(f"Pooled OLS on goal means (n={len(goal_means)} goals): "
          f"slope={ols.slope:.3f}, r={ols.rvalue:.3f}, p={ols.pvalue:.4g}")
    t, p_subj = ttest_1samp(fits.slope, 0)
    print(f"Per-subject slopes (n={len(fits)} subjects): mean={fits.slope.mean():.3f}, t={t:.2f}, p={p_subj:.4g}")


# %% Smoke test


def smoke_test(last_n_days_on_maze=5, outlier_thres=500, show=True):
    """Compute the df once, then render every figure (heatmaps + metric scatters) for inspection."""
    goal_df = get_goal_excess_steps_df(last_n_days_on_maze, outlier_thres)
    print(f"goal_df: {goal_df.shape[0]} rows "
          f"({goal_df.maze_name.nunique()} mazes, {goal_df.subject_ID.nunique()} subjects, "
          f"{goal_df.groupby('maze_name').goal.nunique().to_dict()} goals/maze)")
    # per-goal excess-steps heatmap on each maze
    plot_excess_steps_heatmap(goal_df=goal_df)
    # excess steps vs each maze metric (scatter + per-subject-slope companion; prints stats)
    for var in METRIC_LABELS:
        f, (ax_sc, ax_sl) = plt.subplots(
            1, 2, figsize=(4, 2.5), gridspec_kw={"width_ratios": [3, 1]}, clear=True
        )
        plot_excess_steps_vs_metric(goal_df=goal_df, var=var, ax=ax_sc)
        plot_metric_slopes(goal_df=goal_df, var=var, ax=ax_sl)
        f.tight_layout()
    # joint-model: per-subject partial slopes for both metrics side by side
    plot_metric_contributions(goal_df=goal_df)
    if show:
        plt.show()
    return goal_df
