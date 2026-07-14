import jax.numpy as jnp
import numpy as np
import pytest

from sarmulator import RadarParams, TargetParams, platform_positions
from sarmulator.antenna import antenna_voltage


def radar_values(**overrides):
    values = dict(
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
        noise=False,
    )
    values.update(overrides)
    return values


def test_radar_rejects_invalid_geometry_and_pattern():
    with pytest.raises(ValueError, match="less than range_grp_m"):
        RadarParams(**radar_values(platform_altitude_m=5_000.0))

    with pytest.raises(ValueError, match="antenna_pattern"):
        RadarParams(**radar_values(antenna_pattern="unknown"))

    with pytest.raises(ValueError, match="platform_speed_mps"):
        RadarParams(**radar_values(platform_speed_mps=0.0))


def test_target_shapes_and_finite_values_are_validated():
    with pytest.raises(ValueError, match="velocities_mps"):
        TargetParams(
            positions_m=jnp.zeros((3, 2)),
            velocities_mps=jnp.zeros((3, 1)),
            accelerations_mps2=jnp.zeros((3, 2)),
            rcs_dbsm=jnp.zeros(2),
        )

    with pytest.raises(ValueError, match="finite"):
        TargetParams(
            positions_m=jnp.array([[0.0], [jnp.nan], [0.0]]),
            velocities_mps=jnp.zeros((3, 1)),
            accelerations_mps2=jnp.zeros((3, 1)),
            rcs_dbsm=jnp.zeros(1),
        )


def test_shared_platform_trajectory_uses_requested_slow_time():
    radar = RadarParams(**radar_values())
    slow_time = jnp.array([-0.5, 0.0, 0.5])
    positions = np.asarray(platform_positions(radar, slow_time))

    assert positions.shape == (3, 3)
    np.testing.assert_allclose(positions[1], [-50.0, 0.0, 50.0])
    np.testing.assert_allclose(positions[2], 1_000.0)


@pytest.mark.parametrize(
    "pattern", ["binary", "gaussian", "parabolic", "sinc", "spotlight"]
)
def test_antenna_patterns_are_finite_and_nonnegative(pattern):
    radar = RadarParams(**radar_values(antenna_pattern=pattern))
    theta = jnp.array([0.0, radar.beamwidth_rad])
    voltage = np.asarray(antenna_voltage(theta, radar))

    assert np.isfinite(voltage).all()
    assert (voltage >= 0.0).all()
    np.testing.assert_allclose(voltage[0], 1.0, rtol=1e-6)


@pytest.mark.parametrize("pattern", ["gaussian", "parabolic", "sinc", "spotlight"])
def test_continuous_antenna_patterns_use_full_3db_beamwidth(pattern):
    radar = RadarParams(**radar_values(antenna_pattern=pattern))
    voltage = float(antenna_voltage(radar.beamwidth_rad / 2.0, radar))
    np.testing.assert_allclose(voltage, 1.0 / np.sqrt(2.0), rtol=2e-5)
