"""3D geodesic coordinate grid falling with the star, on two kinds of time slice.

Usage: python scripts/make_grid_movie.py [R0]   ->  output/geodesic_grid.gif (+ .mp4, .png)
"""
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grsim import OSCollapse
from grsim import geodesic_grid as gg

R0 = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
OUT = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUT, exist_ok=True)
star = OSCollapse(R0)
L = 2.0 * R0

lines = gg.lattice_lines(L, n=7)
r0 = np.linalg.norm(lines, axis=-1)
unit = lines / np.maximum(r0, 1e-12)[..., None]
seg_r0 = 0.5 * (r0[:, 1:] + r0[:, :-1]).ravel()
seg0 = np.stack([lines[:, :-1], lines[:, 1:]], axis=2).reshape(-1, 2, 3)
colors = np.where((seg_r0 < R0)[:, None], (1.0, 0.6, 0.15, 0.95), (0.45, 0.75, 1.0, 0.45))

# horizon sphere r = 2M and the stellar surface, as wireframes
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
sphere = np.array([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)])
_p = np.moveaxis(sphere, 0, -1)
sphere_segs = np.concatenate([np.stack([_p[:, :-1], _p[:, 1:]], axis=2).reshape(-1, 2, 3),
                              np.stack([_p[:-1], _p[1:]], axis=2).reshape(-1, 2, 3)])

MODES = [("each particle's own clock:  τ", gg.radius_at_proper_time),
         ("distant bookkeeper's time:  Schwarzschild t", gg.radius_at_schwarzschild_time)]
times = np.linspace(0.0, 45.0, 110)

fig = plt.figure(figsize=(11, 5.6), facecolor="black")
axes, colls, labels, shells = [], [], [], []
for k, (name, _) in enumerate(MODES):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d", facecolor="black")
    ax.set_position([0.5 * k - 0.04, -0.08, 0.58, 1.1])
    ax.set_axis_off()
    ax.set(xlim=(-L, L), ylim=(-L, L), zlim=(-L, L))
    ax.set_box_aspect((1, 1, 1), zoom=1.0)
    coll = Line3DCollection(seg0, colors=colors, linewidths=0.7)
    ax.add_collection3d(coll)
    ax.plot_wireframe(*(2.0 * sphere), color="red", lw=0.4, alpha=0.6)
    fig.text(0.25 + 0.5 * k, 0.9, name, color="w", ha="center", fontsize=12)
    labels.append(fig.text(0.25 + 0.5 * k, 0.04, "", color="w", ha="center", fontsize=10, family="monospace"))
    shell = Line3DCollection(R0 * sphere_segs, colors=(1.0, 0.6, 0.15, 0.5), linewidths=0.5)
    ax.add_collection3d(shell)
    axes.append(ax); colls.append(coll); shells.append(shell)
fig.text(0.5, 0.985, "orange: star's dust    blue: test particles released at rest    red: r = 2M",
         color="0.75", ha="center", va="top", fontsize=9)


def update(i):
    s = times[i]
    for k, (_, radius) in enumerate(MODES):
        pts = unit * radius(r0, s, R0)[..., None]
        segs = np.stack([pts[:, :-1], pts[:, 1:]], axis=2).reshape(-1, 2, 3)
        ok = np.isfinite(segs).all(axis=(1, 2))
        colls[k].set_segments(segs[ok])
        colls[k].set_color(colors[ok])
        R_s = float(np.nan_to_num(radius(np.array([R0]), s, R0)[0]))
        shells[k].set_segments(R_s * sphere_segs)
        sym = "τ" if k == 0 else "t"
        state = "star has hit the singularity" if R_s == 0 else f"surface at R = {R_s:.3f} M"
        labels[k].set_text(f"{sym} = {s:5.1f} M    {state}")
        axes[k].view_init(elev=22, azim=30 + 0.35 * i)
    return colls


if __name__ == "__main__":
    update(int(0.42 * len(times)))
    fig.savefig(os.path.join(OUT, "geodesic_grid.png"), dpi=130, facecolor="black")
    anim = FuncAnimation(fig, update, frames=len(times), blit=False)
    gif, mp4 = (os.path.join(OUT, "geodesic_grid." + e) for e in ("gif", "mp4"))
    if shutil.which("ffmpeg"):
        anim.save(mp4, writer=FFMpegWriter(fps=18, bitrate=3000), dpi=130, savefig_kwargs={"facecolor": "black"})
        vf = "fps=12,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=24[p];[b][p]paletteuse=dither=none"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-vf", vf, gif], check=True)
    else:
        anim.save(gif, writer=PillowWriter(fps=14), dpi=72, savefig_kwargs={"facecolor": "black"})
    print("grid movie written to", os.path.abspath(OUT))
