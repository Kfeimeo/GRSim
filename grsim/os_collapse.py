"""Oppenheimer-Snyder collapse: a homogeneous, pressureless ball of dust.

Units: G = c = M = 1, so every length and time is in units of the mass M.

The star is static with areal radius R0 until the pressure is switched off at
Schwarzschild time t = 0, after which its surface follows a radial geodesic
that starts from rest:

    R(eta)   = R0/2 * (1 + cos eta)
    tau(eta) = sqrt(R0^3 / 8) * (eta + sin eta)        eta in [0, pi]

Outside the surface the metric is Schwarzschild; inside it is a closed
Friedmann dust universe.  Everything needed for the "frozen star" picture
lives on the surface and in the exterior, and has a closed form.
"""
import numpy as np


class OSCollapse:
    def __init__(self, R0=6.0):
        if R0 <= 3.0:
            raise ValueError("R0 must be larger than the photon sphere radius 3M")
        self.R0 = float(R0)
        self.f0 = 1.0 - 2.0 / R0
        self.E = np.sqrt(self.f0)            # conserved energy per unit mass of the surface
        self.q = np.sqrt(R0 / 2.0 - 1.0)
        self.eta_h = 2.0 * np.arctan(self.q)  # surface crosses the horizon R = 2
        self.tau_h = self.tau(self.eta_h)
        self.tau_end = self.tau(np.pi)        # surface hits the singularity
        self.b_max = R0 / self.E              # apparent radius of the static star
        self.u0 = self.u_surface(R0)          # retarded time of the start of collapse

    # ---- surface worldline -------------------------------------------------
    def R(self, eta):
        return 0.5 * self.R0 * (1.0 + np.cos(eta))

    def tau(self, eta):
        """Proper time of a clock sitting on the surface."""
        return np.sqrt(self.R0**3 / 8.0) * (eta + np.sin(eta))

    def eta_of_R(self, R):
        return np.arccos(np.clip(2.0 * np.asarray(R) / self.R0 - 1.0, -1.0, 1.0))

    def _bulk(self, eta):
        return 2.0 * self.q * (eta + 0.25 * self.R0 * (eta + np.sin(eta)))

    def t_schw(self, eta):
        """Schwarzschild time of the surface; diverges as eta -> eta_h."""
        tan = np.tan(0.5 * np.asarray(eta))
        return 2.0 * np.log(np.abs((self.q + tan) / (self.q - tan))) + self._bulk(eta)

    def T_pg(self, eta):
        """Painleve-Gullstrand time of the surface; regular for all eta in [0, pi]."""
        eta = np.asarray(eta, dtype=float)
        R = self.R(eta)
        num = self.q * np.sqrt(R) + np.sqrt(np.maximum(self.R0 - R, 0.0))
        den = np.sqrt(self.R0) * (np.sqrt(R / 2.0) + 1.0)
        return 4.0 * np.log(num / den) + self._bulk(eta) + 2.0 * np.sqrt(2.0 * R)

    def u_surface(self, R, f=None):
        """Retarded time u = t - r* of the surface when its radius is R (> 2).

        This is when a radially emitted photon reaches a distant observer (up
        to a constant).  Pass f = 1 - 2/R separately when it is known to better
        relative accuracy than 1 - 2/R evaluated in floating point.
        """
        R = np.asarray(R, dtype=float)
        if f is None:
            f = 1.0 - 2.0 / R
        eta = self.eta_of_R(R)
        tan = np.sqrt(np.maximum(self.R0 / R - 1.0, 0.0))
        return (2.0 * np.log(4.0 * (self.q + tan) ** 2 / (self.R0 * R))
                - 4.0 * np.log(f) - R + self._bulk(eta))

    # ---- redshift ----------------------------------------------------------
    def redshift(self, f, sW=1.0):
        """1 + z seen at infinity for light leaving the surface where 1 - 2/R = f.

        sW = +-sqrt(1 - b^2 f / R^2) is the photon's radial direction cosine
        (static frame), positive for outgoing photons; sW = 1 is a radial ray.
        """
        return (self.E + sW * np.sqrt(np.maximum(self.E**2 - f, 0.0))) / f


# ---- exterior null rays in Painleve-Gullstrand coordinates -----------------
def pg_outgoing_label(T, r):
    """Constant along 'outgoing' radial null rays, dr/dT = 1 - sqrt(2/r).

    Outside the horizon it equals the retarded time u.
    """
    r = np.asarray(r, dtype=float)
    return T - r - 2.0 * np.sqrt(2.0 * r) - 4.0 * np.log(np.abs(np.sqrt(r / 2.0) - 1.0))


def pg_outgoing_T(label, r):
    """PG time at which the outgoing ray with the given label is at radius r."""
    return label - pg_outgoing_label(0.0, r)
