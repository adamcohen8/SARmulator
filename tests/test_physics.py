import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sarmulator as sar


def radar(**overrides):
    values = dict(
        platform_altitude_m=1_000.0,
        platform_speed_mps=100.0,
        center_frequency_hz=5.0e9,
        range_resolution_m=5.0,
        pulse_width_sec=1.0e-6,
        prf_hz=200.0,
        cross_range_resolution_m=10.0,
        ground_range_swath_m=200.0,
        range_grp_m=5_000.0,
        azimuth_aperture_factor=3.0,
        antenna_pattern="spotlight",
        noise=False,
    )
    values.update(overrides)
    return sar.RadarParams(**values)


def target(rcs_dbsm=0.0):
    return sar.TargetParams(
        positions_m=jnp.zeros((3, 1)),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([rcs_dbsm]),
    )


def test_normalized_simulator_obeys_voltage_rcs_scaling():
    params = radar()
    unit = np.asarray(sar.simulate_phase_history(params, target(0.0)))
    hundred = np.asarray(sar.simulate_phase_history(params, target(20.0)))
    support = np.abs(unit) > 0.0
    np.testing.assert_allclose(hundred[support] / unit[support], 10.0, rtol=2e-5)


@pytest.mark.parametrize("ground_range_m", [-100.0, 100.0])
def test_receive_window_contains_full_pulse_at_swath_edges(ground_range_m):
    params = radar()
    scene_target = sar.TargetParams(
        positions_m=jnp.array([[ground_range_m], [0.0], [0.0]]),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([0.0]),
    )
    phase_history = np.asarray(sar.simulate_phase_history(params, scene_target))
    pulse = params.num_pulses // 2
    expected_samples = round(params.pulse_width_sec * params.sample_rate_hz)
    assert np.count_nonzero(np.abs(phase_history[:, pulse]) > 0.0) >= expected_samples - 1


def test_snr_reference_planes_are_consistent():
    requested = radar(SNR_single=35.0)
    assert sar.calc_snr_single(requested, target()) == pytest.approx(35.0, abs=2e-5)
    expected_gap = 10.0 * np.log10(
        requested.noise_bandwidth_hz * requested.pulse_width_sec
    )
    assert (
        sar.calc_snr_single(requested, target())
        - sar.calc_snr_instantaneous(requested, target())
    ) == pytest.approx(expected_gap, abs=2e-5)

    requested_sar = radar(SNR_SAR=42.0)
    assert sar.calc_snr_sar(requested_sar, target()) == pytest.approx(42.0, abs=2e-5)


def test_receiver_noise_bandwidth_does_not_change_with_oversampling():
    base = radar(range_oversample=1.0)
    oversampled = radar(range_oversample=4.0)
    assert base.noise_bandwidth_hz == oversampled.noise_bandwidth_hz
    assert oversampled.sample_rate_hz == 4.0 * base.sample_rate_hz


def test_high_fidelity_voltage_matches_radar_equation_and_two_way_beam():
    params = radar()
    pulse = params.num_pulses // 2
    platform = np.asarray(sar.platform_positions(params))[:, pulse]
    center_range = np.linalg.norm(platform)
    boresight = -platform / center_range
    transverse = np.cross(np.array([0.0, 0.0, 1.0]), boresight)
    transverse /= np.linalg.norm(transverse)

    theta_3db = params.beamwidth_rad / 2.0
    off_axis_position = platform + center_range * (
        np.cos(theta_3db) * boresight + np.sin(theta_3db) * transverse
    )
    off_axis_target = sar.TargetParams(
        positions_m=jnp.asarray(off_axis_position[:, None]),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([0.0]),
    )

    on_axis = np.asarray(
        sar.simulate_phase_history_high_fidelity(params, target())
    )
    off_axis = np.asarray(
        sar.simulate_phase_history_high_fidelity(params, off_axis_target)
    )
    measured = np.max(np.abs(on_axis[:, pulse]))
    gt = 10.0 ** (params.transmit_gain_db / 10.0)
    gr = 10.0 ** (params.receive_gain_db / 10.0)
    expected = (
        np.sqrt(params.transmit_power_watts * gt * gr)
        * params.center_wavelength_m
        / ((4.0 * np.pi) ** 1.5 * center_range**2)
    )
    assert measured == pytest.approx(expected, rel=2e-5)
    assert np.max(np.abs(off_axis[:, pulse])) / measured == pytest.approx(
        0.5, rel=2e-4
    )


def test_dechirp_unitary_fft_preserves_energy_and_axis_meaning():
    params = radar(noise=True)
    result = sar.simulate_dechirp_on_receive(
        params, target(), apply_fft=True, key=jax.random.PRNGKey(4)
    )
    np.testing.assert_allclose(
        np.sum(np.abs(np.asarray(result.data)) ** 2),
        np.sum(np.abs(np.asarray(result.dechirped_time_data)) ** 2),
        rtol=2e-5,
    )
    assert result.fft_normalization == "ortho"
    assert result.baseband_range_wavenumber_rad_per_m is None
    assert result.range_wavenumber_rad_per_m is None


@pytest.mark.parametrize("frequency_hz", [-60.0, -20.0, 0.0, 20.0, 60.0])
def test_doppler_centroid_removal_is_exact_for_a_tone(frequency_hz):
    params = radar()
    samples = np.arange(80) / params.prf_hz
    data = jnp.asarray(np.exp(1j * 2.0 * np.pi * frequency_hz * samples)[None, :])
    corrected, estimate = sar.remove_dc(data, params)
    residual = np.angle(
        np.sum(np.conj(np.asarray(corrected)[:, :-1]) * np.asarray(corrected)[:, 1:])
    ) * params.prf_hz / (2.0 * np.pi)
    assert estimate == pytest.approx(frequency_hz, abs=2e-5)
    assert residual == pytest.approx(0.0, abs=2e-5)


def test_rda_focuses_scene_center_point_to_image_center():
    params = radar()
    image = np.asarray(sar.rda(sar.simulate_phase_history(params, target()), params))
    peak = np.unravel_index(np.abs(image).argmax(), image.shape)
    assert abs(peak[0] - image.shape[0] // 2) <= 1
    assert abs(peak[1] - image.shape[1] // 2) <= 1
    pslr_range, pslr_azimuth = sar.PSLR(image)
    assert pslr_range < -10.0
    assert pslr_azimuth < -10.0


def test_pfa_origin_and_fourier_axes_are_centered():
    params = radar()
    result = sar.pfa(sar.simulate_cphd(params, target()), params, return_dict=True)
    image = np.asarray(result["image_slc"])
    peak = np.unravel_index(np.abs(image).argmax(), image.shape)
    assert peak == (image.shape[0] // 2, image.shape[1] // 2)
    assert float(result["range_axis_m"][peak[0]]) == pytest.approx(0.0)
    assert float(result["cross_axis_m"][peak[1]]) == pytest.approx(0.0)


def test_pfa_geolocates_an_off_center_target_on_returned_axes():
    params = radar()
    scene_target = sar.TargetParams(
        positions_m=jnp.array([[20.0], [15.0], [0.0]]),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([0.0]),
    )
    result = sar.pfa(
        sar.simulate_cphd(params, scene_target), params, return_dict=True
    )
    image = np.asarray(result["image_slc"])
    peak = np.unravel_index(np.abs(image).argmax(), image.shape)
    ground_range = np.asarray(result["grange_axis_m"])
    cross_range = np.asarray(result["cross_axis_m"])
    assert ground_range[peak[0]] == pytest.approx(
        20.0, abs=np.mean(np.diff(ground_range))
    )
    assert cross_range[peak[1]] == pytest.approx(
        15.0, abs=np.mean(np.diff(cross_range))
    )


def test_crop_keeps_uniform_contiguous_slow_time():
    params = radar()
    phase_history = np.zeros((params.t_fast.size, params.num_pulses), complex)
    phase_history[:, 5:8] = 1.0
    phase_history[:, 10:13] = 1.0
    cropped, cropped_radar = sar.crop_ph(phase_history, params, 0.5)
    assert cropped.shape[1] == 8
    np.testing.assert_allclose(
        np.diff(cropped_radar.t_slow), 1.0 / params.prf_hz, rtol=3e-6
    )


def test_invalid_sampling_and_unvalidated_keystone_mode_fail_explicitly():
    with pytest.raises(ValueError, match="range_oversample"):
        radar(range_oversample=0.5)
    with pytest.raises(ValueError, match=r"pulse_width_sec \* prf_hz"):
        radar(pulse_width_sec=0.01)
    params = radar()
    data = np.ones((params.t_fast.size, params.num_pulses), complex)
    with pytest.raises(NotImplementedError, match="Doppler ambiguity"):
        sar.keystone_transform_richards(data, params, doppler_ambiguity=1)


def test_pfa_rejects_double_motion_compensation():
    params = radar()
    cphd = sar.simulate_cphd(params, target())
    with pytest.raises(ValueError, match="already returns differential"):
        sar.pfa(cphd, params, apply_mocomp=True)
