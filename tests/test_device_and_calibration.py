"""Device model behaviour and parameter recovery from synthetic measurements."""

import numpy as np
import pytest

from slm_twin import SLMDevice, calibration, io


def test_quantisation_levels():
    dev = SLMDevice(levels=4)
    assert set(np.unique(dev.to_grey(np.linspace(0, 1, 101)))) == {0, 1, 2, 3}


def test_response_curve_endpoints_and_gamma():
    dev = SLMDevice(levels=256, gamma=2.2, leakage=0.01)
    T = dev.intensity_transmission(np.array([0, 255, 128]))
    assert np.isclose(T[0], 0.01) and np.isclose(T[1], 1.0)
    assert np.isclose(T[2], 0.01 + 0.99 * (128 / 255) ** 2.2)


def test_window_fill_fraction():
    cell = SLMDevice(fill_x=0.7, fill_y=0.5).window(10)
    assert cell.sum() == 7 * 5


def test_fill_factor_below_one_needs_oversampling():
    with pytest.raises(ValueError):
        SLMDevice(fill_x=0.8).render(np.ones((4, 4)), oversample=1)


def test_grey_response_fit_recovers_truth():
    rng = np.random.default_rng(0)
    g = np.linspace(0, 255, 16)
    truth = calibration.grey_response(g, 2.2, 0.01, 1000.0)
    noisy = truth * (1 + 0.01 * rng.normal(size=g.size))
    res = calibration.fit_grey_response(g, noisy)
    assert abs(res.params["gamma"] - 2.2) < 3 * res.stderr["gamma"] + 0.02
    assert abs(res.params["leakage"] - 0.01) < 0.005


def test_fill_factor_fit_recovers_truth():
    m = np.array([1, 2, 3, -1, -2, -3])
    ratios = calibration.replica_ratio(m, 0.72) * (1 + 0.01 * np.random.default_rng(1).normal(size=6))
    res = calibration.fit_fill_factor(m, ratios)
    assert abs(res.params["fill"] - 0.72) < 0.01


def test_monte_carlo_matches_linear_error_propagation():
    # spacing = lambda * f / period: relative errors add in quadrature
    mean, std, _ = calibration.monte_carlo(
        lambda lam, f, d: lam * f / d,
        {"lam": 532e-9, "f": 0.3, "d": 288e-6},
        {"lam": 1e-9, "f": 0.006, "d": 0.0},
        n=4000,
    )
    rel = np.hypot(1 / 532, 0.006 / 0.3)
    assert abs(std / mean / rel - 1) < 0.05


def test_hdr_merge_recovers_linear_signal():
    truth = np.linspace(0, 50, 1000)                  # counts per microsecond
    exposures = [10, 100]
    sat = 1000
    frames = [np.minimum(truth * t, sat) for t in exposures]
    merged = io.hdr_merge(frames, exposures, saturation=sat * 0.99)
    assert np.allclose(merged, truth, rtol=1e-9)
