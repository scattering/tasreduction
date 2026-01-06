import numpy as np

from tasreduction.peaks import auto_peak_fit


def _synthetic_profile():
    x = np.linspace(-5, 5, 400)
    background = 3.0
    peak1 = 120.0 * np.exp(-0.5 * ((x + 1.0) / 0.4) ** 2)
    peak2 = 80.0 * np.exp(-0.5 * ((x - 1.5) / 0.6) ** 2)
    noise = np.random.default_rng(0).normal(scale=0.5, size=x.size)
    y = background + peak1 + peak2 + noise
    dy = np.sqrt(np.maximum(y, 1.0))
    return x, y, dy, background, [-1.0, 1.5]


def test_auto_peak_fit_identifies_correct_number():
    x, y, dy, _, centers = _synthetic_profile()
    result = auto_peak_fit(x, y, dy, max_peaks=3, window=21, prominence=10.0)
    assert len(result.peaks) == 2
    recovered = [peak.center for peak in result.peaks]
    assert np.allclose(recovered, centers, atol=0.2)
