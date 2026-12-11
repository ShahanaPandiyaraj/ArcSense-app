"""Symmetrical components, shared by training and the app so feature order never drifts."""
import numpy as np

FEATURES = ["v1", "v2", "v0", "v2_ratio", "v0_ratio"]


def sequence_features(mags, angles_deg):
    va, vb, vc = np.asarray(mags) * np.exp(1j * np.radians(angles_deg))
    a = np.exp(2j * np.pi / 3)
    v0 = abs(va + vb + vc) / 3
    v1 = abs(va + a * vb + a**2 * vc) / 3
    v2 = abs(va + a**2 * vb + a * vc) / 3
    base = max(v1, 1e-6)
    return [v1, v2, v0, v2 / base, v0 / base]
