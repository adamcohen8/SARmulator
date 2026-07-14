import jax.numpy as jnp
import numpy as np

from sarmulator import (
    RadarParams,
    TargetParams,
    pfa,
    pulse_compression,
    simulate_cphd,
    simulate_dechirp_on_receive,
)


def radar():
    return RadarParams(
        platform_altitude_m=1_000.0,
        platform_speed_mps=100.0,
        center_frequency_hz=5.0e9,
        range_resolution_m=5.0,
        pulse_width_sec=1.0e-6,
        prf_hz=200.0,
        cross_range_resolution_m=10.0,
        ground_range_swath_m=100.0,
        range_grp_m=5_000.0,
        azimuth_aperture_factor=1.0,
        antenna_pattern="spotlight",
        noise=False,
    )


def point_target():
    return TargetParams(
        positions_m=jnp.zeros((3, 1)),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([0.0]),
        phase_rad=jnp.array([0.25]),
    )


def test_cphd_axes_and_reference_target_phase_are_consistent():
    radar_params = radar()
    cphd, metadata = simulate_cphd(
        radar_params,
        point_target(),
        return_metadata=True,
    )

    expected_shape = (radar_params.t_fast.size, radar_params.t_slow.size)
    assert cphd.shape == expected_shape
    assert metadata["differential_range_m"].shape == (1, expected_shape[1])
    np.testing.assert_allclose(metadata["differential_range_m"], 0.0, atol=1e-5)
    assert np.all(np.diff(np.asarray(metadata["frequency_hz"])) > 0.0)

    # A target at the dechirp reference has no range-frequency phase ramp.
    np.testing.assert_allclose(
        np.asarray(cphd),
        np.broadcast_to(np.asarray(cphd)[0:1], expected_shape),
        rtol=1e-5,
        atol=1e-12,
    )


def test_dechirp_result_axes_and_time_domain_selection():
    radar_params = radar()
    result = simulate_dechirp_on_receive(
        radar_params,
        point_target(),
        apply_fft=False,
    )

    expected_shape = (radar_params.t_fast.size, radar_params.t_slow.size)
    assert result.data.shape == expected_shape
    np.testing.assert_allclose(result.data, result.dechirped_time_data)
    assert result.beat_frequency_hz.shape == (expected_shape[0],)
    assert result.range_m.shape == (expected_shape[0],)
    assert np.isfinite(np.asarray(result.data)).all()
    assert result.reference_range_m == radar_params.range_grp_m


def test_pfa_focuses_cphd_to_a_finite_image():
    radar_params = radar()
    cphd = simulate_cphd(radar_params, point_target())
    result = pfa(cphd, radar_params, return_dict=True)

    assert result["image_slc"].shape == cphd.shape
    assert result["focused_phist"].shape == cphd.shape
    assert np.isfinite(np.asarray(result["image_slc"])).all()
    assert np.max(np.abs(np.asarray(result["image_slc"]))) > 0.0


def test_pulse_compression_modes_have_expected_shapes():
    radar_params = radar()
    phase_history = jnp.ones(
        (radar_params.t_fast.size, radar_params.t_slow.size),
        dtype=jnp.complex64,
    )
    same = pulse_compression(phase_history, radar_params, mode="same")
    full = pulse_compression(phase_history, radar_params, mode="full")
    filter_length = round(radar_params.pulse_width_sec * radar_params.sample_rate_hz)

    assert same.shape == phase_history.shape
    assert full.shape == (
        phase_history.shape[0] + filter_length - 1,
        phase_history.shape[1],
    )
