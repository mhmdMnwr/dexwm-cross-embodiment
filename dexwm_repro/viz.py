"""Headless 3D visualisation of hand + box particles (matplotlib only: no GPU / Vulkan needed)."""

from pathlib import Path
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import imageio.v2 as imageio


def render_particle_animation(
    hand_seq: Sequence[np.ndarray],
    obj_seq: Sequence[np.ndarray],
    goal_pts: np.ndarray,
    out_path: Path,
    title: str = "",
    fps: int = 10,
    max_frames: int = 150,
) -> Path:
    """Render hand (blue), box (red) and goal (green) particles as a 3D animation (.gif or .mp4)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(hand_seq)
    idxs = np.unique(np.linspace(0, n - 1, min(n, max_frames)).astype(int))

    allpts = np.concatenate([np.concatenate(hand_seq[::5]), np.concatenate(obj_seq[::5]), goal_pts])
    c = allpts[:, :2].mean(0)
    span = max(0.15, float(np.abs(allpts[:, :2] - c).max()) + 0.03)

    fig = plt.figure(figsize=(5, 5), dpi=90)
    ax = fig.add_subplot(111, projection="3d")
    frames: List[np.ndarray] = []
    for i in idxs:
        ax.clear()
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(0.0, span)
        ax.set_box_aspect((1, 1, 0.5))
        ax.view_init(elev=28, azim=-55)
        gx = [c[0] - span, c[0] + span]
        xx, yy = np.meshgrid(gx, [c[1] - span, c[1] + span])
        ax.plot_surface(xx, yy, np.zeros_like(xx), color="0.9", alpha=0.5, shade=False)
        ax.scatter(*goal_pts.T, c="limegreen", s=8, alpha=0.5, label="goal")
        ax.scatter(*obj_seq[i].T, c="crimson", s=8, label="box")
        ax.scatter(*hand_seq[i].T, c="royalblue", s=14, label="hand")
        ax.set_title(f"{title}  step {i}/{n - 1}", fontsize=9)
        ax.legend(loc="upper left", fontsize=7)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)

    if out_path.suffix == ".gif":
        imageio.mimsave(out_path, frames, duration=1.0 / fps, loop=0)
    else:
        imageio.mimsave(out_path, frames, fps=fps)
    return out_path
