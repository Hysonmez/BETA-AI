"""Synthetic degradations: haze and low light. Input/output: BGR uint8."""
import numpy as np


def add_haze(img, rng, t=None, a=None):
    """Koschmieder model: I = J*t + A*(1-t), with constant t and A per tile.
    t and a are drawn from rng unless given (fixed values are used by the robustness sweep;
    the default behaviour and random stream are unchanged)."""
    t = float(rng.uniform(0.3, 0.8)) if t is None else t
    a = float(rng.uniform(0.8, 1.0)) if a is None else a
    j = img.astype(np.float32) / 255.0
    out = j * t + a * (1.0 - t)
    return _to_uint8(out), {"t": round(t, 3), "A": round(a, 3)}


def add_low_light(img, rng, gamma=None):
    """Gamma darkening, then Poisson (photon) and Gaussian (read) noise.
    gamma is drawn from rng unless given (used by the robustness sweep; the other
    two values are always drawn, so the default random stream is unchanged)."""
    gamma_drawn = float(rng.uniform(2.0, 4.0))
    gamma = gamma_drawn if gamma is None else gamma
    photons = float(rng.uniform(200, 1000))
    sigma = float(rng.uniform(0.005, 0.02))
    dark = (img.astype(np.float32) / 255.0) ** gamma
    noisy = rng.poisson(dark * photons) / photons
    noisy = noisy + rng.normal(0.0, sigma, img.shape)
    return _to_uint8(noisy), {
        "gamma": round(gamma, 3),
        "photons": round(photons, 1),
        "sigma": round(sigma, 4),
    }


def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
