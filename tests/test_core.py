from pathlib import Path

import jax.numpy as jnp
import numpy as np

import sarmulator


def small_radar(**overrides):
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
    return sarmulator.RadarParams(**values)


def point_target():
    return sarmulator.TargetParams(
        positions_m=jnp.zeros((3, 1)),
        velocities_mps=jnp.zeros((3, 1)),
        accelerations_mps2=jnp.zeros((3, 1)),
        rcs_dbsm=jnp.array([0.0]),
    )


def test_simulation_and_rda_shapes_are_stable():
    radar = small_radar()
    phase_history = sarmulator.simulate_phase_history(radar, point_target())
    image = sarmulator.rda(phase_history, radar)

    assert phase_history.shape == (radar.t_fast.size, radar.t_slow.size)
    assert image.shape == phase_history.shape
    assert np.isfinite(np.asarray(phase_history)).all()
    assert np.isfinite(np.asarray(image)).all()


def test_crop_preserves_radar_configuration():
    radar = small_radar(SNR_SAR=40.0, antenna_pattern="binary")
    phase_history = np.zeros((radar.t_fast.size, radar.num_pulses), dtype=complex)
    phase_history[:, 2:-2] = 1.0

    cropped, cropped_radar = sarmulator.crop_ph(phase_history, radar, thresh_frac=0.5)

    assert cropped.shape[1] == radar.num_pulses - 4
    assert cropped_radar.SNR_SAR == radar.SNR_SAR
    assert cropped_radar.antenna_pattern == radar.antenna_pattern
    assert cropped_radar.noise == radar.noise


def test_export_contains_no_mtim_implementation():
    package_root = Path(sarmulator.__file__).parent
    source = "\n".join(
        path.read_text() for path in package_root.rglob("*.py")
    ).lower()

    assert "memtim" not in source
    assert "mtim_apriori" not in source
    assert not (package_root / "MTIm.py").exists()
