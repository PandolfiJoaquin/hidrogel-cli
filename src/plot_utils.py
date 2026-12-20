"""Plots and animations used by the pipeline steps."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.model.velocity_field import VelocityField


def plotfield(field: VelocityField, destination: Path, thresholds: tuple[float, float] | None = None) -> None:
    """Render the velocity field as a quiver animation.

    Args:
        field: The per-frame velocity grid to animate.
        destination: Path of the video to write.
        thresholds: When given, the `(v_static, hi)` velocity edges in px/frame (the
            same units as the field). Arrows are then coloured by regime — static below
            `v_static`, transition (medium velocity) between the edges, and fall above
            `hi` — instead of by a continuous speed colormap.
    """
    all_speed = np.sqrt(field.Px**2 + field.Py**2)
    plt.rcParams['animation.embed_limit'] = 200
    fig, ax = plt.subplots(figsize=(10, 8))
    X, Y = np.meshgrid(np.arange(field.nx_bins), np.arange(field.ny_bins))

    if thresholds is not None:
        # 0 static, 1 transition (medium velocity), 2 fall — one discrete colour each.
        colours = np.digitize(all_speed, list(thresholds))
        cmap = ListedColormap(["#9e9e9e", "#e6194b", "#3cb44b"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    else:
        colours = all_speed
        cmap, norm = "plasma", None

    # angles='xy': dirección en coords de DATOS (respeta invert_yaxis). Con el default 'uv'
    # las flechas ignoran la inversión y los pockets que caen salen apuntando arriba.
    Q = ax.quiver(X, Y, field.Px[0], field.Py[0], colours[0], angles='xy',
                  cmap=cmap, norm=norm, scale=40, width=0.005)
    ax.invert_yaxis()
    title = ax.set_title(f"Frame {field.frames_list[0]}")

    if thresholds is not None:
        cbar = fig.colorbar(Q, ax=ax, ticks=[0, 1, 2])
        cbar.ax.set_yticklabels(["static", "transition", "fall"])

    def update(i):
        vx, vy, speed = field.Px[i], field.Py[i], colours[i]
        Q.set_UVC(vx, vy, speed)
        title.set_text(f"Frame {field.frames_list[i]}")
        return Q, title

    ani = FuncAnimation(fig, update, frames=len(field.frames_list), interval=50, blit=True)

    ani.save(destination, writer='ffmpeg', fps=20)
    print(f"video saved at {destination}")
    plt.close()
