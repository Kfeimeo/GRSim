"""Turn the axisymmetric profile I(b, t_obs) into a picture of the star."""
import numpy as np


def blackbody_rgb(T):
    """Approximate sRGB chromaticity of a blackbody (Tanner Helland's fit).

    Valid for roughly 1000-40000 K; colder bodies are shown as the 1000 K red.
    """
    t = np.clip(np.asarray(T, dtype=float), 1000.0, 40000.0) / 100.0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(t <= 66, 255.0, 329.698727446 * np.abs(t - 60) ** -0.1332047592)
        g = np.where(t <= 66, 99.4708025861 * np.log(t) - 161.1195681661,
                     288.1221695283 * np.abs(t - 60) ** -0.0755148492)
        b = np.where(t >= 66, 255.0,
                     np.where(t <= 19, 0.0, 138.5177312231 * np.log(np.abs(t - 10) + 1e-12) - 305.0447927307))
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255) / 255.0


def render(obs, t_obs, npix=400, T_em=6500.0, gamma=0.25, extent=None):
    """RGB image (npix x npix) of the star as seen at observer time t_obs.

    Colour is that of a blackbody at T_em / (1+z).  Brightness is the bolometric
    intensity (1+z)^-4 relative to the static star, raised to `gamma` so that
    the rapidly fading late stages remain visible (gamma=1 is linear).
    """
    if extent is None:
        extent = 1.1 * obs.star.b_max
    g = obs.redshift_profile(t_obs)
    g0 = 1.0 / obs.star.E
    bright = np.where(np.isfinite(g), (g0 / g) ** (4.0 * gamma), 0.0)
    rgb_b = blackbody_rgb(T_em * g0 / np.where(np.isfinite(g), g, 1e30)) * bright[:, None]
    c = np.linspace(-extent, extent, npix)
    rr = np.hypot(*np.meshgrid(c, c))
    img = np.stack([np.interp(rr, obs.b, rgb_b[:, k], right=0.0) for k in range(3)], axis=-1)
    return np.clip(img, 0.0, 1.0)
