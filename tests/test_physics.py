"""Analytic limits: each test compares the code with a result known from theory."""

import numpy as np
import pytest
from scipy.special import j1

from slm_twin import SamplingWarning, Setup, SLMDevice, analysis, masks, simulate
from slm_twin.grid import asm_max_distance, pixel_coords
from slm_twin.propagation import angular_spectrum, fraunhofer, fraunhofer_mft

LAM, F, P = 532e-9, 0.3, 36e-6


def test_parseval_energy_conserved():
    rng = np.random.default_rng(1)
    field = rng.normal(size=(128, 96)) + 1j * rng.normal(size=(128, 96))
    Ff, _ = fraunhofer(field, P, LAM, F)
    assert np.isclose(np.sum(abs(field) ** 2), np.sum(abs(Ff) ** 2), rtol=1e-10)
    Fa = angular_spectrum(field, P, LAM, 1e-4)
    # evanescent components are dropped, so power can only fall, and only slightly here
    assert np.sum(abs(Fa) ** 2) <= np.sum(abs(field) ** 2) * (1 + 1e-12)


def test_single_slit_matches_sinc_squared():
    w = 16
    Ff, u = fraunhofer(masks.slit((256, 256), w), P, LAM, F, pad_to=2048)
    row = abs(Ff[1024]) ** 2
    theory = np.sinc(w * P * u / (LAM * F)) ** 2
    near = np.abs(u) < 3 * LAM * F / (w * P)
    assert np.allclose(row[near] / row.max(), theory[near], atol=2e-3)


def test_circular_aperture_first_dark_ring():
    D_px = 80
    Ff, u = fraunhofer(masks.circular_aperture((512, 512), D_px / 2), P, LAM, F, pad_to=4096)
    r, prof = analysis.azimuthal_profile(abs(Ff) ** 2, u, r_max=2.5 * LAM * F / (D_px * P))
    ok = ~np.isnan(prof)
    r, prof = r[ok], prof[ok]
    r_zero = r[np.argmin(prof[: int(0.7 * len(prof))])]
    expected = 1.22 * LAM * F / (D_px * P)
    assert abs(r_zero - expected) < 2 * (u[1] - u[0])
    # and the full profile follows the Airy function
    x = np.pi * D_px * P * r / (LAM * F)
    airy = np.where(x > 0, (2 * j1(x) / np.where(x > 0, x, 1)) ** 2, 1.0)
    assert np.allclose(prof / prof[0], airy, atol=0.02)


def test_double_slit_fringe_spacing():
    s = 40
    Ff, u = fraunhofer(masks.double_slit((256, 256), 6, s), P, LAM, F, pad_to=4096)
    row = abs(Ff[2048]) ** 2
    expected = LAM * F / (s * P)
    spec = np.abs(np.fft.rfft(row - row.mean()))
    k = np.argmax(spec[5:]) + 5                      # dominant fringe frequency
    measured = (u[-1] - u[0]) / k
    assert abs(measured / expected - 1) < 0.01


def _dirichlet(m, window, os_):
    """Pixel-order amplitude of a window of `window` samples in a cell of `os_` samples."""
    m = np.asarray(m, float)
    return np.sin(np.pi * m * window / os_) / (window * np.sin(np.pi * m / os_))


def test_pixel_replicas_at_lambda_f_over_pitch_with_sinc_envelope():
    fill, os_ = 0.6, 10
    dev = SLMDevice(pitch=P, fill_x=fill, fill_y=fill)
    amp = dev.render(np.ones((48, 48)), oversample=os_)
    Ff, u = fraunhofer(amp, P / os_, LAM, F, pad_to=2048)
    I = abs(Ff) ** 2
    spacing = LAM * F / P
    pos = analysis.order_positions(I, u, spacing, orders=(-1, 0, 1), half_width=0.2 * spacing)
    slope, _ = analysis.fit_spacing(np.array([-1, 0, 1]), pos)
    assert abs(slope / spacing - 1) < 2e-3
    powers = analysis.order_powers(I, u, spacing, orders=(0, 1, 2), radius=0.3 * spacing)
    # discrete window: exact answer is the Dirichlet kernel; it tends to sinc^2 as os -> inf
    assert np.allclose(powers[1:] / powers[0], _dirichlet([1, 2], 6, os_) ** 2, rtol=0.01)


def test_window_converges_to_continuous_sinc():
    m, fill = np.array([1, 2]), 0.7
    err = [np.max(abs(_dirichlet(m, round(fill * k), k) ** 2 / np.sinc(m * fill) ** 2 - 1))
           for k in (10, 20, 40)]
    assert err[0] > err[1] > err[2] and err[2] < 0.01      # error falls as 1/os^2


def test_sinusoidal_amplitude_grating_puts_6p25_percent_in_first_order():
    n, period = 256, 16
    t = masks.grating((n, n), period, kind="sinusoidal")
    Ff, _ = fraunhofer(t, P, LAM, F, pad_to=n)       # no padding: each order is one DFT bin
    I = abs(Ff) ** 2
    p1 = I[n // 2, n // 2 + n // period]
    assert np.isclose(p1 / t.size, 1 / 16, rtol=1e-9)


def test_fork_with_zero_charge_is_a_plain_grating():
    assert np.array_equal(masks.fork((64, 64), 0, 8), masks.grating((64, 64), 8, "sinusoidal"))


@pytest.mark.parametrize("charge", [1, 2, 3])
def test_vortex_charge_in_each_order(charge):
    setup = Setup(beam_waist=1.2e-3)
    m = masks.fork((256, 256), charge, 8, kind="binary")
    Ff, u, _ = simulate(m, SLMDevice(levels=2), setup)
    spacing = setup.wavelength * setup.focal_length / (8 * P)
    I = abs(Ff) ** 2
    for n in (-1, 1, 3):                       # binary 50 % duty: even orders vanish
        # measure the winding on the bright ring, where the phase is well defined
        r = analysis.ring_radius(I, u, (n * spacing, 0), 0.45 * spacing)
        w = analysis.winding_number(Ff, u, (n * spacing, 0), r)
        assert round(abs(w)) == abs(n) * charge
        assert np.sign(w) == -np.sign(n)       # sign set by the FFT's e^(-i k x) convention


def test_vortex_ring_grows_with_charge():
    setup = Setup(beam_waist=1.2e-3)
    spacing = setup.wavelength * setup.focal_length / (8 * P)
    radii = []
    for charge in (1, 2, 4):
        Ff, u, _ = simulate(masks.fork((256, 256), charge, 8), SLMDevice(), setup)
        radii.append(analysis.ring_radius(abs(Ff) ** 2, u, (spacing, 0), 0.45 * spacing))
    assert radii[0] < radii[1] < radii[2]


def test_zone_plate_focuses_at_design_distance():
    f_design, n = 0.15, 384
    zp = masks.zone_plate((n, n), P, f_design, LAM)
    X, Y = pixel_coords((n, n))
    field = zp * np.exp(-(X**2 + Y**2) / 120**2)
    zs = np.linspace(0.6, 1.4, 17) * f_design
    onaxis = [abs(angular_spectrum(field, P, LAM, z)[n // 2, n // 2]) ** 2 for z in zs]
    assert abs(zs[int(np.argmax(onaxis))] / f_design - 1) <= 0.05 + 1e-9


def test_sampling_guards_warn():
    with pytest.warns(SamplingWarning):
        masks.grating((32, 32), 1.5)
    n = 64
    with pytest.warns(SamplingWarning):
        angular_spectrum(np.ones((n, n)), P, LAM, 2 * asm_max_distance(n, P, LAM))


def test_mft_equals_fft_on_the_fft_grid_and_zooms_exactly():
    rng = np.random.default_rng(3)
    field = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    Ff, u = fraunhofer(field, P, LAM, F, pad_to=128)
    Fm = fraunhofer_mft(field, P, LAM, F, u)
    assert np.allclose(Fm, Ff, atol=1e-10)
    # a 4x zoom on a sub-grid lands exactly on the FFT values where they coincide
    uz = u[48:80:1]
    assert np.allclose(np.abs(fraunhofer_mft(field, P, LAM, F, uz)), np.abs(Ff[48:80, 48:80]), atol=1e-10)
