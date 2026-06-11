"""Animate mouse maze behaviour for videos.

Renders the maze silhouette in the background (with the active goal highlighted in a
goal-specific colour), and the mouse moving along a smoothed trajectory with a faint
fading grey trail behind a black current-position dot. Animations are generated per
session for a chosen ``trial_range`` and saved to ``RESULT_DIR`` as GIFs.

Rendering speed: the maze silhouette (the expensive networkx draw) is rendered once
per goal and cached as a bitmap via ``copy_from_bbox``. Per frame we only restore that
background and redraw the trail + current dot with ``draw_artist``/``blit``, grabbing
pixels straight from the Agg buffer. This avoids a full figure redraw every frame.
"""

# %% Imports
import matplotlib

matplotlib.use("Agg")  # headless / fast off-screen rendering

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
from matplotlib.patches import Polygon
from scipy.ndimage import gaussian_filter1d

from GridMaze.maze import plotting as mp
from GridMaze.paths import RESULTS_PATH

# %% Global variables
RESULT_DIR = RESULTS_PATH / "behaviour" / "animations"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# %% Top-level entry point


def animate_session_behaviour(
    session,
    trial_range=(10, 20),
    cmap="hls",
    smooth_SD=5,
    frame_step=8,
    fps=30,
    trail_len=60,
    trail_color="grey",
    trail_max_alpha=0.55,
    trail_width=0.035,
    dot_size=150,
    glow=False,
    glow_color="black",
    glow_alpha=0.15,
    figsize=(5, 5),
    node_size=450,
    edge_size=9,
    save=True,
):
    """Create a GIF of the mouse's behaviour over a range of trials.

    The animation stitches all phases (navigation, reward_consumption, ITI) of every
    trial in ``trial_range`` into one continuous clip, so the mouse moves naturally
    between trials and the highlighted goal switches at trial boundaries.

    INPUTS:
     - session: a MazeSession (see GridMaze.analysis.core.get_sessions) loaded with
       ``navigation_df``.
     - trial_range: (start, end) tuple, INCLUSIVE of both ends, e.g. (10, 20).
     - cmap: colormap name passed to mp._get_goal2color to assign each active goal in
       the session a stable colour.
     - smooth_SD: gaussian_filter1d sigma applied once to the (continuous) x/y
       trajectory before decimation. Set falsy to disable smoothing.
     - frame_step: render every ``frame_step``-th frame (decimation). Higher = faster
       render and faster playback.
     - fps: output playback frames-per-second of the GIF.
     - trail_len: number of recent rendered frames kept in the trail.
     - trail_color / trail_max_alpha: colour and (uniform) opacity of the comet trail.
       The trail is one continuous filled shape that tapers to a point at the tail, so
       the fade is geometric rather than an alpha gradient (avoids beading/overlap).
     - trail_width: full width (in maze data units) of the trail at the head; it tapers
       to zero at the tail.
     - dot_size: size (points^2) of the black current-position marker.
     - glow / glow_color / glow_alpha: if glow, draw a single faint soft disc behind the
       dot (default a faint black halo).
     - figsize / node_size / edge_size: figure size and maze silhouette sizing.
     - save: if True, write the GIF to RESULT_DIR and return its Path. The list of PIL
       frames is always returned as the second element.

    RETURNS: (gif_path_or_None, frames) where frames is a list of PIL.Image.
    """
    if getattr(session, "navigation_df", None) is None:
        raise ValueError("session has no navigation_df loaded")

    start, end = int(trial_range[0]), int(trial_range[1])
    simple_maze = session.simple_maze()
    goal2color = mp._get_goal2color(session.goals, cmap)

    # --- slice to trial range (inclusive), keep all phases, contiguous in time ---
    navigation_df = session.navigation_df
    trial = navigation_df["trial"]
    segment = navigation_df[(trial >= start) & (trial <= end)].sort_values(("time", "")).reset_index(drop=True)
    if segment.empty:
        raise ValueError(f"No frames found for trials {start}-{end} in session {session.name}")

    x = segment["centroid_position"]["x"].to_numpy(dtype=float)
    y = segment["centroid_position"]["y"].to_numpy(dtype=float)
    goal = segment["goal"].to_numpy()
    phase = segment["trial_phase"].to_numpy()

    # --- smooth once over the whole continuous segment, then decimate ---
    if smooth_SD:
        x = gaussian_filter1d(x, sigma=smooth_SD)
        y = gaussian_filter1d(y, sigma=smooth_SD)
    x = x[::frame_step]
    y = y[::frame_step]
    goal = goal[::frame_step]
    phase = phase[::frame_step]

    # goal is only "active" (coloured) during navigation (cue -> reward poke); during
    # reward_consumption / ITI no goal is shown (None -> plain maze silhouette).
    active_goal = np.where(phase == "navigation", goal, None)

    # --- build figure + cached backgrounds (one plain + one per active goal) ---
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    xlim, ylim = _maze_limits(simple_maze)
    active_set = {g for g in active_goal if g is not None}
    goals_in_range = [g for g in session.goals if g in active_set]
    backgrounds = _build_goal_backgrounds(
        simple_maze, goals_in_range, goal2color, fig, ax, xlim, ylim, node_size, edge_size
    )

    # --- render frames ---
    frames = _render_frames(
        fig, ax, backgrounds, x, y, active_goal, trail_len, trail_color, trail_max_alpha,
        trail_width, dot_size, glow, glow_color, glow_alpha,
    )
    plt.close(fig)

    # --- save ---
    gif_path = None
    if save:
        gif_path = RESULT_DIR / f"{session.name}_trials{start}-{end}.gif"
        _save_gif(frames, gif_path, fps)
        print(f"Saved {len(frames)} frames -> {gif_path}")
    return gif_path, frames


# %% Background construction


def _build_goal_backgrounds(simple_maze, goals_in_range, goal2color, fig, ax, xlim, ylim, node_size, edge_size):
    """Render the maze silhouette once per active goal (with that goal's whole node
    filled in its colour) plus one plain silhouette (key None, used during
    reward_consumption / ITI when no goal is active). Returns {goal_label_or_None: region}.

    Uses ``special_location2color`` (which sets the node *face* colour) rather than
    ``highlight_nodes`` (which only recolours the node *border*)."""
    backgrounds = {}
    for goal in [None] + list(goals_in_range):
        ax.clear()
        special = {goal: goal2color[goal]} if goal is not None else None
        mp.plot_simple_maze_silhouette(
            simple_maze,
            ax,
            color="silver",
            special_location2color=special,
            node_size=node_size,
            edge_size=edge_size,
        )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.canvas.draw()
        backgrounds[goal] = fig.canvas.copy_from_bbox(fig.bbox)
    return backgrounds


def _maze_limits(simple_maze, margin=0.1):
    """Fixed axis limits covering the maze nodes (+ margin) so cached backgrounds align
    with live frames."""
    positions = np.array(list(nx.get_node_attributes(simple_maze, "position").values()))
    xmin, ymin = positions.min(axis=0) - margin
    xmax, ymax = positions.max(axis=0) + margin
    return (xmin, xmax), (ymin, ymax)


# %% Frame rendering


def _render_frames(
    fig, ax, backgrounds, x, y, goal, trail_len, trail_color, trail_max_alpha,
    trail_width, dot_size, glow, glow_color, glow_alpha,
):
    """Per frame: restore the cached background for the active goal, redraw the comet
    trail + current dot, blit, and grab the Agg buffer. Returns a list of PIL Images.

    The trail is a single continuous polygon that tapers to a point at the tail (one
    filled shape at uniform opacity -> no segment overlap, no beading). The current
    position is a plain black dot over a single faint soft disc."""
    # dynamic artists, added once after backgrounds are captured. Layering is controlled
    # by ax.draw_artist call order below (trail -> glow -> dot), not zorder.
    trail_rgb = mcolors.to_rgb(trail_color)
    trail = Polygon(
        np.zeros((0, 2)), closed=True, facecolor=trail_rgb, alpha=trail_max_alpha,
        edgecolor="none", zorder=4, animated=True,
    )
    ax.add_patch(trail)

    glow_dot = None
    if glow:
        (glow_dot,) = ax.plot(
            [], [], "o", color=glow_color, markersize=np.sqrt(dot_size) * 2.4,
            alpha=glow_alpha, markeredgecolor="none", zorder=5, animated=True,
        )
    (dot,) = ax.plot(
        [], [], "o", color="black", markersize=np.sqrt(dot_size),
        markeredgewidth=0, zorder=6, animated=True,
    )

    frames = []
    last_background = None
    for i in range(len(x)):
        # choose background (guard against unexpected NaN goal by reusing the last one)
        g = goal[i]
        background = backgrounds.get(g, last_background)
        if background is None:
            background = next(iter(backgrounds.values()))
        last_background = background
        fig.canvas.restore_region(background)

        # comet trail over the last trail_len rendered frames (single tapered polygon)
        lo = max(0, i - trail_len)
        ribbon = _taper_ribbon(x[lo : i + 1], y[lo : i + 1], trail_width / 2)
        if ribbon is not None:
            trail.set_xy(ribbon)
            trail.set_visible(True)
            ax.draw_artist(trail)
        else:
            trail.set_visible(False)

        # current-position dot over a single faint soft disc
        if glow:
            glow_dot.set_data([x[i]], [y[i]])
            ax.draw_artist(glow_dot)
        dot.set_data([x[i]], [y[i]])
        ax.draw_artist(dot)

        fig.canvas.blit(fig.bbox)
        frame = np.asarray(fig.canvas.buffer_rgba()).copy()
        frames.append(Image.fromarray(frame).convert("RGB"))
    return frames


def _taper_ribbon(xs, ys, head_half_width, min_step=0.004):
    """Build a single comet polygon for the recent path: a ribbon whose half-width
    grows from 0 at the tail to ``head_half_width`` at the head (current position).

    Near-duplicate consecutive points (slow movement) are dropped first so the
    perpendicular normals stay stable and the ribbon doesn't self-overlap. Returns an
    (N, 2) vertex array (left rail forward + right rail back), or None if too short."""
    pts = np.column_stack([np.asarray(xs, float), np.asarray(ys, float)])
    if len(pts) < 2:
        return None
    keep = [0]
    for k in range(1, len(pts)):
        if np.hypot(*(pts[k] - pts[keep[-1]])) >= min_step:
            keep.append(k)
    pts = pts[keep]
    if len(pts) < 2:
        return None
    # unit normals from path tangents
    tang = np.gradient(pts, axis=0)
    norm = np.linalg.norm(tang, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    tang = tang / norm
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    # taper half-width: 0 at tail -> head_half_width at the head
    t = np.linspace(0.0, 1.0, len(pts))[:, None]
    hw = head_half_width * t
    left = pts + nrm * hw
    right = pts - nrm * hw
    return np.vstack([left, right[::-1]])


# %% GIF saving


def _save_gif(frames, path, fps):
    """Write a list of PIL Images to an animated GIF."""
    duration = int(round(1000 / fps))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
    )
    return path
