"""A 3D grid of freely falling particles (geodesic / comoving coordinates).

Every grid point is a particle released from rest at t = 0 at areal radius r0
and falling radially:

    r0 <= R0 : a dust particle of the star,  r = r0/2 (1 + cos eta), with the
               SAME eta(tau) for every shell (homologous collapse);
    r0 >  R0 : a test particle in the Schwarzschild exterior on its own
               cycloid, r = r0/2 (1 + cos eta), tau = sqrt(r0^3/8) (eta + sin eta).

The labels (r0, direction) carried by the particles are synchronous
(Novikov-type) coordinates covering the whole spacetime.  The same grid can be
drawn on two different families of "now" surfaces:

    * equal proper time tau on every particle's own clock, or
    * equal Schwarzschild time t outside the star (inside the star the slice
      is continued along the comoving surface eta = const that meets it).
"""
import numpy as np

_ETA = np.linspace(0.0, np.pi, 20001)
_KEPLER = _ETA + np.sin(_ETA)


def lattice_lines(half_width=12.0, n=7, n_samp=121):
    """Points of a cubic lattice's lines: array (n_lines, n_samp, 3)."""
    ticks = np.linspace(-half_width, half_width, n)
    s = np.linspace(-half_width, half_width, n_samp)
    lines = []
    for axis in range(3):
        for a in ticks:
            for b in ticks:
                p = np.empty((n_samp, 3))
                p[:, axis] = s
                p[:, (axis + 1) % 3] = a
                p[:, (axis + 2) % 3] = b
                lines.append(p)
    return np.array(lines)


def _scale(r0, R0):
    """sqrt(r_max^3 / 8): the cycloid time scale (shared by all dust shells)."""
    return np.sqrt(np.maximum(r0, R0) ** 3 / 8.0)


def radius_at_proper_time(r0, tau, R0):
    """Areal radius of each particle when its own clock reads tau (NaN once it hit r = 0)."""
    r0 = np.asarray(r0, dtype=float)
    k = np.maximum(tau, 0.0) / _scale(r0, R0)
    eta = np.interp(k, _KEPLER, _ETA)
    return np.where(k < np.pi, 0.5 * r0 * (1.0 + np.cos(eta)), np.nan)


def schwarzschild_time(eta, r_max):
    """Schwarzschild time along a cycloid that started from rest at r_max."""
    q = np.sqrt(r_max / 2.0 - 1.0)
    tan = np.tan(0.5 * eta)
    return (2.0 * np.log((q + tan) / (q - tan))
            + 2.0 * q * (eta + 0.25 * r_max * (eta + np.sin(eta))))


def eta_at_schwarzschild_time(t, r_max, n_iter=60):
    """Invert schwarzschild_time by bisection; eta stays below the horizon value."""
    r_max = np.asarray(r_max, dtype=float)
    eta_h = 2.0 * np.arctan(np.sqrt(r_max / 2.0 - 1.0))
    lo, hi = np.zeros_like(r_max), np.ones_like(r_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            below = schwarzschild_time(mid * eta_h, r_max) < t
        below &= mid < 1.0
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return lo * eta_h


def radius_at_schwarzschild_time(r0, t, R0):
    """Areal radius of each particle on the slice of Schwarzschild time t."""
    r0 = np.asarray(r0, dtype=float)
    eta = eta_at_schwarzschild_time(max(t, 0.0), np.maximum(r0, R0))
    return 0.5 * r0 * (1.0 + np.cos(eta))
