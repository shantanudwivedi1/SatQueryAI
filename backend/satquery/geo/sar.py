"""SAR (radar) value conversions.

Radar backscatter is often stored as linear "power" values (roughly 0.0001 to 1),
which are hard to look at: almost everything is near zero. Converting to
decibels (dB = 10 * log10(value)) spreads them out to roughly -30 dB to +5 dB.
"""

import numpy as np

_EPS = 1e-6  # avoid log10(0)


def to_db(linear: np.ndarray) -> np.ndarray:
    """Linear backscatter -> decibels. Zeros and negatives become 10*log10(1e-6) = -60 dB."""
    return 10.0 * np.log10(np.maximum(linear.astype(np.float32), _EPS))


def looks_like_db(values: np.ndarray) -> bool:
    """Guess whether SAR values are already in dB.

    dB data has many negative values (water and bare soil are around -15 to -25 dB).
    Linear data is never negative.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return bool((finite < 0).mean() > 0.2)
