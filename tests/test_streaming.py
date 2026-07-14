import jax.numpy as jnp
import numpy as np
import pytest

from sarmulator import (
    Mesh,
    MeshBVH,
    RadarParams,
    TargetParams,
    simulate_phase_history_high_fidelity,
    simulate_phase_history_high_fidelity_streaming,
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


def targets(velocity=0.0):
    return TargetParams(
        positions_m=jnp.array([[0.0, 2.0], [0.0, 1.0], [0.0, 0.0]]),
        velocities_mps=jnp.array([[velocity, velocity], [0.0, 0.0], [0.0, 0.0]]),
        accelerations_mps2=jnp.zeros((3, 2)),
        rcs_dbsm=jnp.array([0.0, -3.0]),
    )


def test_streaming_matches_vectorized_high_fidelity_simulation():
    radar_params = radar()
    target_params = targets()
    pulse_count = radar_params.num_pulses
    custom_rcs = jnp.vstack(
        (
            jnp.linspace(0.5, 1.5, pulse_count),
            jnp.linspace(2.0, 1.0, pulse_count),
        )
    )
    visibility = jnp.ones((2, pulse_count), dtype=bool)
    visibility = visibility.at[1, ::3].set(False)

    vectorized = simulate_phase_history_high_fidelity(
        radar_params,
        target_params,
        rcs_linear_m2=custom_rcs,
        visibility_mask=visibility,
    )
    streamed = simulate_phase_history_high_fidelity_streaming(
        radar_params,
        target_params,
        chunk_size=7,
        rcs_linear_m2=custom_rcs,
        visibility_mask=visibility,
    )

    np.testing.assert_allclose(streamed, vectorized, rtol=1e-5, atol=1e-12)


def test_static_bvh_visibility_rejects_moving_scatterers():
    mesh = Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0, 1, 2]]),
    )

    with pytest.raises(ValueError, match="stationary scatterers"):
        simulate_phase_history_high_fidelity_streaming(
            radar(), targets(velocity=1.0), visibility_bvh=MeshBVH(mesh)
        )
