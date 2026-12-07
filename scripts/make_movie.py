"""Animation of the collapse as a distant observer sees it.

Usage: python scripts/make_movie.py [R0]     ->  output/frozen_star.gif (+ .mp4 if ffmpeg exists)
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grsim import OSCollapse, Observer
from grsim.os_collapse import pg_outgoing_label, pg_outgoing_T
from grsim.render import render

R0 = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
OUT = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUT, exist_ok=True)
star = OSCollapse(R0)
obs = Observer(star)

t_frames = np.linspace(-4.0, 60.0, 160)
t_curve = np.linspace(-4.0, 60.0, 400)
F_curve = obs.flux(t_curve)
ext = 1.1 * star.b_max
r_far = 2.2 * R0

fig = plt.figure(figsize=(11, 5.6), facecolor="black")
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], left=0.02, right=0.97, top=0.9, bottom=0.11,
                      hspace=0.42, wspace=0.16)
ax_img = fig.add_subplot(gs[:, 0])
ax_st = fig.add_subplot(gs[0, 1])
ax_lc = fig.add_subplot(gs[1, 1])
for a in (ax_st, ax_lc):
    a.set_facecolor("black")
    a.tick_params(colors="w", labelsize=8)
    for sp in a.spines.values():
        sp.set_color("0.6")

im = ax_img.imshow(render(obs, t_frames[0]), extent=[-ext, ext, -ext, ext])
ax_img.set_xticks([]); ax_img.set_yticks([])
title = ax_img.set_title("", color="w", fontsize=11)
info = ax_img.text(0.02, 0.02, "", color="w", fontsize=9, transform=ax_img.transAxes, va="bottom",
                   family="monospace")

# spacetime diagram in horizon-penetrating (Painleve-Gullstrand) coordinates
eta = np.linspace(0, np.pi, 800)
T_s = star.T_pg(eta) - star.T_pg(0.0)
ax_st.fill_betweenx(T_s, 0, star.R(eta), color="0.3")
ax_st.fill_betweenx([-6, 0], 0, R0, color="0.3")
ax_st.plot(star.R(eta), T_s, "w", lw=1.5)
ax_st.plot([2, 2], [star.T_pg(star.eta_h) - star.T_pg(0.0), 60], "r--", lw=1)
ax_st.plot([0, 0], [T_s[-1], 60], "r", lw=3)
ray, = ax_st.plot([], [], color="orange", lw=1.2)
dot, = ax_st.plot([], [], "o", color="orange", ms=5)
ax_st.set(xlim=(0, r_far), ylim=(-6, 45))
ax_st.set_xlabel("r / M", color="w", fontsize=9)
ax_st.set_ylabel("T / M", color="w", fontsize=9)
ax_st.set_title("where the light now arriving left the surface", color="w", fontsize=9)

ax_lc.semilogy(t_curve, F_curve, color="0.7", lw=1.2)
mark, = ax_lc.plot([], [], "o", color="orange", ms=5)
ax_lc.set(xlim=(t_curve[0], t_curve[-1]), ylim=(1e-5, 3))
ax_lc.set_xlabel("observer time / M", color="w", fontsize=9)
ax_lc.set_ylabel("flux / initial", color="w", fontsize=9)


def update(k):
    t = t_frames[k]
    im.set_data(render(obs, t))
    R, tau, g = (float(v) for v in obs.centre(t))
    title.set_text(f"distant observer's view     t_obs = {t:5.1f} M")
    info.set_text(f"seen at disc centre:\n  R = {R:.4f} M\n  surface clock = {max(tau, 0):6.3f} M"
                  f"  (horizon at {star.tau_h:.3f})\n  1+z = {g:.3g}")
    if t > 0:
        Te = star.T_pg(star.eta_of_R(R)) - star.T_pg(0.0)
    else:
        Te = t                      # static star: T and t tick at the same rate at fixed r
    rr = np.linspace(R, r_far, 200)
    ray.set_data(rr, pg_outgoing_T(pg_outgoing_label(Te, R), rr))
    dot.set_data([R], [Te])
    mark.set_data([t], [np.interp(t, t_curve, F_curve)])
    return im, ray, dot, mark, title, info


anim = FuncAnimation(fig, update, frames=len(t_frames), blit=False)
anim.save(os.path.join(OUT, "frozen_star.gif"), writer=PillowWriter(fps=16), dpi=80,
          savefig_kwargs={"facecolor": "black"})
if shutil.which("ffmpeg"):
    anim.save(os.path.join(OUT, "frozen_star.mp4"), writer=FFMpegWriter(fps=20, bitrate=2500), dpi=130,
              savefig_kwargs={"facecolor": "black"})
print("movie written to", os.path.abspath(OUT))
