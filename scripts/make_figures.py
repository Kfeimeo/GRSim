"""Static figures for the frozen-star picture.  Usage: python scripts/make_figures.py [R0]"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grsim import OSCollapse, Observer
from grsim.os_collapse import pg_outgoing_label, pg_outgoing_T
from grsim.raytrace import B_CRIT
from grsim.render import render

R0 = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
OUT = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUT, exist_ok=True)
star = OSCollapse(R0)
obs = Observer(star)
r_far = 2.2 * R0


def fig_spacetime():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.2), sharey=False)
    tau_ticks = np.arange(0, star.tau_end, star.tau_end / 14)[1:]
    eta_all = np.linspace(0, np.pi, 2000)
    eta_ticks = np.interp(tau_ticks, star.tau(eta_all), eta_all)

    # (a) Schwarzschild coordinates: the surface never reaches r = 2M
    eta = star.eta_h * (1 - np.logspace(0, -9, 600))
    t_max = star.t_schw(star.eta_h * (1 - 1e-5))
    a1.fill_betweenx(star.t_schw(eta), 0, star.R(eta), color="0.85")
    a1.fill_betweenx([-4, 0], 0, R0, color="0.85")
    a1.plot(star.R(eta), star.t_schw(eta), "k", lw=2, label="stellar surface")
    a1.plot([R0, R0], [-4, 0], "k", lw=2)
    a1.axvline(2, color="r", ls="--", label="r = 2M")
    for e in eta_ticks[eta_ticks < star.eta_h]:
        r = np.linspace(star.R(e), r_far, 200)
        rs = lambda r: r + 2 * np.log(r / 2 - 1)
        a1.plot(r, star.t_schw(e) + rs(r) - rs(star.R(e)), color="tab:orange", lw=0.9)
        a1.plot(star.R(e), star.t_schw(e), "ko", ms=3)
    a1.plot([], [], color="tab:orange", label="light rays, one per equal\nstep of surface proper time")
    a1.set(xlim=(0, r_far), ylim=(-4, t_max), xlabel="r / M", ylabel="Schwarzschild time  t / M",
           title="Schwarzschild coordinates:\nsurface approaches r = 2M only as t → ∞")
    a1.legend(loc="lower right", fontsize=9)

    # (b) Painleve-Gullstrand coordinates: regular through the horizon
    T = star.T_pg(eta_all)
    a2.fill_betweenx(T, 0, star.R(eta_all), color="0.85")
    a2.fill_betweenx([T[0] - 4, T[0]], 0, R0, color="0.85")
    a2.plot(star.R(eta_all), T, "k", lw=2)
    a2.plot([R0, R0], [T[0] - 4, T[0]], "k", lw=2)
    T_h = star.T_pg(star.eta_h)
    T_top = T[0] - 4 + (t_max + 4)
    a2.plot([2, 2], [T_h, T_top], "r--")
    a2.plot(0 * T[-1:] + 0, T[-1:], "r*", ms=12)
    a2.plot([0, 0], [T[-1], T_top], "r", lw=3, label="singularity")
    for e in eta_ticks:
        Re, Te = star.R(e), star.T_pg(e)
        lab = pg_outgoing_label(Te, Re)
        r = np.linspace(Re, r_far, 300) if Re > 2 else np.linspace(Re, 1e-6, 300)
        a2.plot(r, pg_outgoing_T(lab, r), color="tab:orange" if Re > 2 else "tab:purple", lw=0.9)
        a2.plot(Re, Te, "ko", ms=3)
    a2.plot([], [], color="tab:orange", label="light that escapes")
    a2.plot([], [], color="tab:purple", label="'outgoing' light emitted inside r = 2M")
    a2.plot([], [], "r--", label="event horizon (outside the star)")
    a2.set(xlim=(0, r_far), ylim=(T[0] - 4, T_top), xlabel="r / M", ylabel="Painlevé–Gullstrand time  T / M",
           title="Horizon-penetrating coordinates:\nsurface crosses r = 2M and reaches r = 0 in finite time")
    a2.legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Oppenheimer–Snyder collapse, R0 = {R0:g} M  "
                 f"(horizon crossing at τ = {star.tau_h:.2f} M, singularity at τ = {star.tau_end:.2f} M)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "spacetime.png"), dpi=140)


def fig_centre():
    t = np.linspace(-5, 70, 600)
    R, tau, g = obs.centre(t)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].plot(t, R, "k")
    ax[0].axhline(2, color="r", ls="--", label="r = 2M")
    ax[0].set(xlabel="observer time  t_obs / M", ylabel="R / M", title="Surface radius the observer sees")
    ax[0].legend()
    ax[1].plot(t, tau, "k")
    ax[1].plot(t, np.where(t > 0, t, np.nan), color="0.6", ls=":", label="no time dilation")
    ax[1].axhline(star.tau_h, color="r", ls="--", label=f"τ at horizon crossing = {star.tau_h:.2f} M")
    ax[1].axhline(star.tau_end, color="purple", ls="--", label=f"τ at singularity = {star.tau_end:.2f} M")
    ax[1].set(xlabel="observer time  t_obs / M", ylabel="τ / M", ylim=(-6, star.tau_end * 1.25),
              title="Reading of a clock on the surface, as seen")
    ax[1].legend(fontsize=8)
    ax[2].semilogy(t, g, "k", label="1 + z (disc centre)")
    late = t > 35
    ax[2].semilogy(t[late], g[late][0] * np.exp((t[late] - t[late][0]) / 4) * 3, "r--", label="∝ exp(t / 4M)")
    ax[2].set(xlabel="observer time  t_obs / M", ylabel="1 + z", title="Redshift")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "observer_centre.png"), dpi=140)


def fig_images():
    times = [-2, 8, 14, 18, 22, 28, 36, 48]
    ext = 1.1 * star.b_max
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 8, height_ratios=[1, 1.5])
    for k, tk in enumerate(times):
        a = fig.add_subplot(gs[0, k])
        a.imshow(render(obs, tk, npix=300), extent=[-ext, ext, -ext, ext])
        a.set_title(f"t_obs = {tk} M", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    t = np.linspace(-5, 80, 500)
    F = obs.flux(t)
    a = fig.add_subplot(gs[1, :4])
    a.semilogy(t, F, "k", label="total flux / static flux")
    late = (t > 45) & (t < 75)
    slope = np.polyfit(t[late], np.log(F[late]), 1)[0]
    a.semilogy(t[t > 30], F[late][0] * np.exp(-(t[t > 30] - t[late][0]) / B_CRIT) * 4, "r--",
               label="∝ exp(−t / 3√3 M)")
    a.set(xlabel="observer time  t_obs / M", ylabel="bolometric flux", ylim=(1e-7, 3),
          title=f"Light curve (fitted late-time e-folding time {-1/slope:.3f} M, theory 3√3 = {B_CRIT:.3f} M)")
    a.legend()
    a = fig.add_subplot(gs[1, 4:])
    for tk in times[1:]:
        a.semilogy(obs.b, np.maximum(obs.intensity_profile(tk), 1e-30), label=f"t = {tk} M")
    a.axvline(B_CRIT, color="0.5", ls=":")
    a.text(B_CRIT, 2, " b = 3√3 M", fontsize=9)
    a.set(xlabel="impact parameter  b / M", ylabel="intensity / static", ylim=(1e-9, 10), xlim=(0, ext),
          title="Brightness profile across the disc")
    a.legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("Top row: the collapsing star as a distant observer sees it "
                 "(blackbody colour; brightness shown as I^(1/4))")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "images_lightcurve.png"), dpi=140)


if __name__ == "__main__":
    fig_spacetime(); fig_centre(); fig_images()
    print("figures written to", os.path.abspath(OUT))
