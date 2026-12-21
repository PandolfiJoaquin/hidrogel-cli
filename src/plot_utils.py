"""Plots and animations used by the pipeline steps."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from src.model.velocity_field import VelocityField

# Playback rate of every video the pipeline writes. Well below the capture rate on
# purpose: the discharge comes in bursts, and at capture speed a burst is over before
# you can see which beads moved.
PLAYBACK_FPS = 20

# Render one frame out of every FRAME_STEP. At 80 fps capture, skipping every other frame
# halves the runtime and the file size without losing a burst — a bead in transition stays
# in transition for far more than two frames (see the debounce in src.data.transition).
FRAME_STEP = 2

MARGIN_PX = 5               # padding around the tracked beads, in px
FIG_HEIGHT_IN = 12          # the figure is sized from this and the data's own aspect ratio
BEAD_SIZE = 24              # scatter marker area, in points^2

# One entry per regime, indexed by `reg_code`: 0 static, 1 transition, 2 fall. Shared by
# every video the pipeline renders, so the same regime always reads as the same colour
# whether you are looking at the velocity vectors or at the beads themselves.
REGIME_COLOURS = ["#9e9e9e", "#e6194b", "#3cb44b"]
REGIME_LABELS = ["static", "transition", "fall"]


def plotfield(
    field: VelocityField,
    destination: Path,
    thresholds: tuple[float, float] | None = None,
    step: int = FRAME_STEP,
) -> None:
    """Render the velocity field as a quiver animation.

    Args:
        field: The per-frame velocity grid to animate.
        destination: Path of the video to write.
        thresholds: When given, the `(v_static, hi)` velocity edges in px/frame (the
            same units as the field). Arrows are then coloured by regime — static below
            `v_static`, transition (medium velocity) between the edges, and fall above
            `hi` — instead of by a continuous speed colormap.
        step: Render one frame out of every `step`. `plot_particles` subsamples the same
            way, so the two videos stay aligned.
    """
    Px, Py = field.Px[::step], field.Py[::step]
    frames_list = field.frames_list[::step]

    all_speed = np.sqrt(Px**2 + Py**2)
    plt.rcParams['animation.embed_limit'] = 200
    fig, ax = plt.subplots(figsize=(10, 8))
    X, Y = np.meshgrid(np.arange(field.nx_bins), np.arange(field.ny_bins))

    if thresholds is not None:
        # 0 static, 1 transition (medium velocity), 2 fall — one discrete colour each.
        colours = np.digitize(all_speed, list(thresholds))
        cmap = ListedColormap(REGIME_COLOURS)
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    else:
        colours = all_speed
        cmap, norm = "plasma", None

    # angles='xy': dirección en coords de DATOS (respeta invert_yaxis). Con el default 'uv'
    # las flechas ignoran la inversión y los pockets que caen salen apuntando arriba.
    Q = ax.quiver(X, Y, Px[0], Py[0], colours[0], angles='xy',
                  cmap=cmap, norm=norm, scale=40, width=0.005)
    ax.invert_yaxis()
    title = ax.set_title(f"Frame {frames_list[0]}")

    if thresholds is not None:
        cbar = fig.colorbar(Q, ax=ax, ticks=[0, 1, 2])
        cbar.ax.set_yticklabels(REGIME_LABELS)

    def update(i):
        Q.set_UVC(Px[i], Py[i], colours[i])
        title.set_text(f"Frame {frames_list[i]}")
        return Q, title

    ani = FuncAnimation(fig, update, frames=len(frames_list), interval=50, blit=True)

    ani.save(destination, writer='ffmpeg', fps=PLAYBACK_FPS)
    print(f"video saved at {destination}")
    plt.close()


def plot_particles(
    tagged: pd.DataFrame,
    destination: Path,
    fps: float,
    step: int = FRAME_STEP,
) -> None:
    """Render the tagged beads themselves as a scatter animation.

    The companion to `plotfield`: instead of the averaged velocity vectors, this shows
    every tracked bead where it actually is, coloured by the regime it was tagged with.
    Both videos use the same `REGIME_COLOURS`, the same playback rate and the same
    subsampling, so a frame of one lines up with the same frame of the other.

    Args:
        tagged: Per-(particle, frame) table from `tag_regimes`; needs `x`, `y`, `frame`
            and `reg_code`.
        destination: Path of the video to write.
        fps: Frames per second the video was CAPTURED at, used to label the elapsed time
            in the title. Not the playback rate.
        step: Render one frame out of every `step`, to trade detail for a lighter file.
    """
    by_frame = list(tagged.groupby("frame"))[::step]
    palette = np.array(REGIME_COLOURS)

    # Frame the beads and nothing else: with an equal aspect ratio, a figure shaped like
    # anything other than the tracked region gets padded out with empty silo.
    x_lo, x_hi = tagged.x.min() - MARGIN_PX, tagged.x.max() + MARGIN_PX
    y_lo, y_hi = tagged.y.min() - MARGIN_PX, tagged.y.max() + MARGIN_PX
    width_in = FIG_HEIGHT_IN * (x_hi - x_lo) / (y_hi - y_lo)

    fig, ax = plt.subplots(figsize=(width_in, FIG_HEIGHT_IN), layout="constrained")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_hi, y_lo)             # y inverted: image coordinates
    ax.set_aspect("equal")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")

    beads = ax.scatter([], [], s=BEAD_SIZE, alpha=0.8, edgecolors="none")
    # Two lines: cropping to the beads makes the figure narrow, and the counts do not fit
    # next to the frame number.
    title = ax.set_title("\n", fontsize=11)
    ax.legend(
        handles=[Line2D([], [], marker="o", linestyle="", color=colour, label=label)
                 for colour, label in zip(REGIME_COLOURS, REGIME_LABELS)],
        loc="upper right",
        framealpha=0.9,
    )

    def update(i):
        frame, beads_here = by_frame[i]
        codes = beads_here["reg_code"].values
        beads.set_offsets(beads_here[["x", "y"]].values)
        beads.set_facecolor(palette[codes])
        tally = "  ".join(
            f"{label}={int((codes == code).sum())}"
            for code, label in enumerate(REGIME_LABELS)
        )
        title.set_text(f"Frame {frame} | t={frame / fps:.1f}s\n{tally}")
        return beads, title

    ani = FuncAnimation(fig, update, frames=len(by_frame), interval=50, blit=False)

    ani.save(destination, writer="ffmpeg", fps=PLAYBACK_FPS)
    print(f"video saved at {destination}")
    plt.close()
