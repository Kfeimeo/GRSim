"""What a distant observer sees of an Oppenheimer-Snyder collapse.

The exterior is static and spherically symmetric, so the image on the
observer's sky is axisymmetric: it is fully described by the intensity
I(b, t_obs) as a function of impact parameter b and observer time.

For each b one null ray is traced backwards from infinity.  With x = 1/r and
the orbital angle phi as parameter,

    x'' = -x + 3 x^2,      x(0) = 0,  x'(0) = 1/b,
    H'  = 1 / (1/b + x'),  H(0) = 0,

where H = u_obs - u_event is the extra light-travel time relative to a radial
ray (u = t - r* is retarded time).  H is regular at infinity, at turning points
and at the horizon.  Because the exterior is static, the same ray serves every
observer time: the ray seen at u_obs left the surface where

    u_surface(R) + H = u_obs,   R = 1/x.

The emitter is assumed to radiate isotropically in its own rest frame with
uniform bolometric intensity, so I_obs = I_em / (1+z)^4.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

B_CRIT = 3.0 * np.sqrt(3.0)   # critical impact parameter of the photon sphere


def _rhs(phi, s, b):
    x, y, H = s
    return [y, -x + 3.0 * x * x, 1.0 / (1.0 / b + y)]


def _trace(b, x_surf0, n_lin=600, n_log=400):
    """Sample the backward ray with impact parameter b where it can meet the star.

    Returns x = 1/r, f = 1 - 2/r, sW = b x' (radial direction cosine) and H,
    from the point where the ray first reaches the initial stellar radius.
    """
    # The surface starts from rest, R0 - R ~ eta^2, so sample uniformly in the
    # cycloid angle eta (not in r) to resolve the first moments of the collapse.
    def x_of_eta(x_max):
        eta_max = np.arccos(np.clip(2.0 / (x_max / x_surf0) - 1.0, -1.0, 1.0))
        return 2.0 * x_surf0 / (1.0 + np.cos(np.linspace(0.0, eta_max, n_lin)))

    if b == 0.0:   # radial ray
        f = (1.0 - 2.0 * x_surf0) * np.logspace(0, -9, n_log)
        f = np.union1d(f, 1.0 - 2.0 * x_of_eta(0.5)[:-1])[::-1]
        return 0.5 * (1.0 - f), f, np.ones_like(f), np.zeros_like(f)

    def horizon(phi, s, b): return s[0] - 0.5
    def turn(phi, s, b): return s[1]
    def leave(phi, s, b): return s[0] - x_surf0
    horizon.terminal = turn.terminal = leave.terminal = True
    kw = dict(args=(b,), method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)

    # Inbound leg: from infinity down to the horizon or to the turning point.
    sol = solve_ivp(_rhs, [0.0, 60.0], [0.0, 1.0 / b, 0.0], events=[horizon, turn], **kw)
    if sol.status != 1 or sol.y[0, -1] <= x_surf0:
        return None                      # the ray misses even the initial star
    to_horizon = len(sol.t_events[0]) > 0
    phi_end = sol.t[-1]
    phi_in = brentq(lambda p: sol.sol(p)[0] - x_surf0, 0.0, phi_end, xtol=1e-14)
    span = phi_end - phi_in
    phi = np.linspace(phi_in, phi_end, n_lin, endpoint=not to_horizon)
    phi = np.union1d(phi, np.interp(x_of_eta(sol.y[0, -1])[1:-1], sol.sol(phi)[0], phi))
    if to_horizon:
        delta = span * np.logspace(-0.5, -8, n_log)
        phi = np.union1d(phi, phi_end - delta)
    x, y, H = sol.sol(phi)
    f = 1.0 - 2.0 * x
    if to_horizon:
        # near the horizon use a Taylor expansion so f keeps relative accuracy
        d = phi_end - phi
        y_end = sol.y[1, -1]
        near = d < 1e-3
        f[near] = 2.0 * y_end * d[near] - 0.25 * d[near] ** 2
        x[near] = 0.5 * (1.0 - f[near])
    else:
        # Leg beyond the turning point, back out to the initial stellar radius.
        # (Seen from the emitter: photons that start out moving inwards.)
        s0 = [sol.y[0, -1], 0.0, sol.y[2, -1]]
        out = solve_ivp(_rhs, [phi_end, phi_end + 60.0], s0, events=[leave], **kw)
        x2, y2, H2 = out.sol(np.linspace(phi_end, out.t[-1], n_lin)[1:])
        x, y, H = np.append(x, x2), np.append(y, y2), np.append(H, H2)
        f = 1.0 - 2.0 * x
    return x, f, b * y, H


class Observer:
    """Distant observer watching the collapse `star` (an OSCollapse)."""

    def __init__(self, star, n_b=240, n_ring=150):
        self.star = star
        # Stop just short of the limb: the exactly grazing ray never enters the
        # star, and H diverges once it flies back out to infinity.
        b = np.linspace(0.0, star.b_max * (1 - 1e-9), n_b)
        eps = np.logspace(-1.5, -9, n_ring)          # cluster rays at the photon ring
        ring = np.concatenate([B_CRIT * (1 - eps), B_CRIT * (1 + eps)])
        self.b = np.union1d(b, ring[ring < star.b_max])
        self.rays = [self._build(bi) for bi in self.b]
        # Rays outside the photon ring stop seeing the star at a finite time;
        # tabulate that time so the shrinking limb can be located between rays.
        dark = [(bi, r["arrive"][-1], r["log_g"][-1]) for bi, r in zip(self.b, self.rays)
                if r is not None and r["ends_dark"] and bi > B_CRIT][::-1]
        self._limb_table = np.array(dark).T
        self.I_static = star.f0 ** 2                 # (1+z)^-4 of the static star
        self.F_static = np.pi * star.b_max ** 2 * self.I_static

    def _build(self, b):
        star = self.star
        tr = _trace(b, 1.0 / star.R0)
        if tr is None:
            return None
        x, f, sW, H = tr
        arrive = star.u_surface(1.0 / x, f) + H - star.u0
        # Arrival time grows along the ray as long as the photon really leaves
        # the (infalling) surface; past that point the ray would come from
        # inside the star, so the image at this b ends there.
        stop = np.argmax(np.diff(arrive) <= 0) if np.any(np.diff(arrive) <= 0) else len(arrive) - 1
        sl = slice(0, stop + 1)
        g = star.redshift(f[sl], sW[sl])
        return dict(arrive=arrive[sl], log_g=np.log(g), R=1.0 / x[sl],
                    ends_dark=bool(f[stop] > 1e-6))

    def _limb(self, t_obs):
        """Apparent radius of the disc and 1 + z at its edge at time t_obs."""
        b, t_end, log_g = self._limb_table
        if t_obs <= t_end[0]:
            return self.b[-1], None
        s = np.interp(t_obs, t_end, np.log(b - B_CRIT))
        return B_CRIT + np.exp(s), np.exp(np.interp(t_obs, t_end, log_g))

    def redshift_profile(self, t_obs):
        """1 + z at every impact parameter self.b; inf where nothing is seen.

        t_obs = 0 is when the centre of the disc is seen to start collapsing.
        """
        g = np.full(len(self.b), np.inf)
        for i, ray in enumerate(self.rays):
            if ray is None:
                continue
            a = ray["arrive"]
            if t_obs <= a[0]:
                g[i] = 1.0 / self.star.E          # still looking at the static star
            elif t_obs < a[-1]:
                g[i] = np.exp(np.interp(t_obs, a, ray["log_g"]))
        return g

    def intensity_profile(self, t_obs):
        """Bolometric intensity I(b) normalised to the static star."""
        return self.redshift_profile(t_obs) ** -4.0 / self.I_static

    def flux(self, t_obs):
        """Total bolometric flux normalised to the static star."""
        t_obs = np.atleast_1d(t_obs)
        out = np.empty(len(t_obs))
        for k, t in enumerate(t_obs):
            I = self.redshift_profile(t) ** -4.0
            b_edge, g_edge = self._limb(t)
            b = self.b
            if g_edge is not None:
                keep = (b < b_edge) & (I > 0)
                b, I = np.append(b[keep], b_edge), np.append(I[keep], g_edge ** -4.0)
            out[k] = 2.0 * np.pi * np.trapezoid(I * b, b) / self.F_static
        return out

    def centre(self, t_obs):
        """Radius, proper time and redshift of the surface seen at the disc centre."""
        star, ray = self.star, self.rays[0]
        t_obs = np.asarray(t_obs, dtype=float)
        R = np.where(t_obs <= 0, star.R0, np.interp(t_obs, ray["arrive"], ray["R"]))
        g = np.where(t_obs <= 0, 1.0 / star.E,
                     np.exp(np.interp(t_obs, ray["arrive"], ray["log_g"])))
        tau = np.where(t_obs <= 0, t_obs * star.E, star.tau(star.eta_of_R(R)))
        return R, tau, g
