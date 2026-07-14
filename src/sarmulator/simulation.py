from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .antenna import antenna_two_way_voltage
from .constants import c, k
from .models import RadarParams, TargetParams
from .trajectory import platform_positions, target_positions


def SAR_Sim_Extended(radar: RadarParams,
                     tgt: TargetParams) -> jnp.ndarray:
    """
    Vectorized normalized SAR raw phase-history simulator with JAX.

    The returned voltage is normalized to a 1 m² scatterer at scene-center
    range. It includes relative ``R^-2`` spreading, target RCS, target phase,
    the two-way antenna pattern, and pulse support. Use :func:`SAR_Sim_HF` when
    absolute receiver voltage/power and thermal noise are required.

    Parameters
    ----------
    radar : RadarParams
        Radar/trajectory parameters.
    tgt : TargetParams
        Target positions, velocities, etc.
    range_oversample : int
        Oversampling factor for the fast‑time sampling rate.

    Returns
    -------
    phase_history : jnp.ndarray [num_ranges, num_pulses] (complex64)
    """
    lam = radar.center_wavelength_m
    t_slow = radar.t_slow
    t_fast = radar.t_fast
    sar_pos = platform_positions(radar)

    phase0 = tgt.phase_rad if tgt.phase_rad is not None else jnp.zeros_like(tgt.rcs_dbsm)
    r0 = target_positions(tgt, t_slow)

    rel = r0 - sar_pos[:, None, :]  # (3, N_targets, N_pulses)
    R = jnp.linalg.norm(rel, axis=0)  # (N_targets, N_pulses)

    two_way_beam_voltage = antenna_two_way_voltage(rel, sar_pos, radar)

    tau = 2.0 * R / c  # (N_targets, N_pulses)
    t_cen = t_fast[:, None, None] - tau[None, :, :]  # (num_ranges, N_targets, N_pulses)
    mask = jnp.abs(t_cen) < (radar.pulse_width_sec / 2.0)  # (num_ranges, N_targets, N_pulses)

    p1 = -4.0 * jnp.pi * R / lam  # (N_targets, N_pulses)
    p2 = jnp.pi * radar.chirp_rate_hz_per_sec * t_cen**2  # (num_ranges, N_targets, N_pulses)

    phase0_broadcast = phase0[:, None]  # (N_targets, 1)
    total_phase = p1 + phase0_broadcast + p2  # (num_ranges, N_targets, N_pulses)
    relative_amplitude = (
        jnp.sqrt(10.0 ** (tgt.rcs_dbsm / 10.0))[:, None]
        * two_way_beam_voltage
        * (radar.range_grp_m / R) ** 2
    )
    target_contrib = (
        relative_amplitude[None, :, :]
        * jnp.exp(1j * total_phase)
        * mask.astype(jnp.float32)
    )
    ph = jnp.sum(target_contrib, axis=1)  # (num_ranges, N_pulses)

    return ph


def _validate_scatterer_pulse_array(value, shape, name, *, dtype=None):
    array = jnp.asarray(value, dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    array_numpy = np.asarray(array)
    if not np.isfinite(array_numpy).all():
        raise ValueError(f"{name} must contain only finite values")
    if name == "rcs_linear_m2" and np.any(array_numpy < 0.0):
        raise ValueError("rcs_linear_m2 must be nonnegative")
    return array


def _high_fidelity_signal_chunk(
    radar: RadarParams,
    tgt: TargetParams,
    t_slow: jnp.ndarray,
    sar_pos: jnp.ndarray,
    rcs_linear_m2: jnp.ndarray,
    visibility_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Compute a noise-free high-fidelity signal for a pulse chunk."""

    lam = radar.center_wavelength_m
    t_fast = radar.t_fast
    phase0 = (
        tgt.phase_rad
        if tgt.phase_rad is not None
        else jnp.zeros_like(tgt.rcs_dbsm)
    )
    positions = target_positions(tgt, t_slow)
    relative = positions - sar_pos[:, None, :]
    ranges = jnp.linalg.norm(relative, axis=0)

    two_way_beam_voltage = antenna_two_way_voltage(relative, sar_pos, radar)

    transmit_gain = 10.0 ** (radar.transmit_gain_db / 10.0)
    receive_gain = 10.0 ** (radar.receive_gain_db / 10.0)
    amplitude_scale = (
        jnp.sqrt(radar.transmit_power_watts * transmit_gain * receive_gain)
        * lam
        / ((4.0 * jnp.pi) ** 1.5)
    )
    amplitude = (
        amplitude_scale
        * jnp.sqrt(jnp.maximum(rcs_linear_m2, 0.0))
        * two_way_beam_voltage
        * ranges ** (-2)
        * visibility_mask.astype(jnp.float32)
    )

    delay = 2.0 * ranges / c
    centered_fast_time = t_fast[:, None, None] - delay[None, :, :]
    envelope = jnp.abs(centered_fast_time) < radar.pulse_width_sec / 2.0
    propagation_phase = -4.0 * jnp.pi * ranges
    chirp_phase = (
        jnp.pi * radar.chirp_rate_hz_per_sec * centered_fast_time**2
    )
    total_phase = propagation_phase / lam + phase0[:, None] + chirp_phase
    target_voltage = (
        amplitude[None, :, :]
        * jnp.exp(1j * total_phase)
        * envelope.astype(jnp.float32)
    )
    return jnp.sum(target_voltage, axis=1)


def _add_high_fidelity_noise(ph, radar, key):
    if not radar.noise:
        return ph
    noise_density = (
        k
        * radar.system_temperature_K
        * (10.0 ** (radar.noise_figure_db / 10.0))
    )
    noise_std = jnp.sqrt(noise_density * radar.noise_bandwidth_hz / 2.0)
    key, k_r, k_i = jax.random.split(key, 3)
    noise_real = jax.random.normal(k_r, ph.shape) * noise_std
    noise_imag = jax.random.normal(k_i, ph.shape) * noise_std
    return ph + noise_real + 1j * noise_imag


def SAR_Sim_HF(
    radar: RadarParams,
    tgt: TargetParams,
    key: jax.random.PRNGKey = jax.random.PRNGKey(0),
    *,
    rcs_linear_m2: jnp.ndarray | None = None,
    visibility_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """High-fidelity SAR phase-history simulator using the radar equation."""

    target_count = int(tgt.rcs_dbsm.size)
    pulse_count = int(radar.t_slow.size)
    shape = (target_count, pulse_count)
    if rcs_linear_m2 is None:
        rcs_linear_m2 = jnp.repeat(
            (10.0 ** (tgt.rcs_dbsm / 10.0))[:, None], pulse_count, axis=1
        )
    else:
        rcs_linear_m2 = _validate_scatterer_pulse_array(
            rcs_linear_m2, shape, "rcs_linear_m2"
        )
    if visibility_mask is None:
        visibility_mask = jnp.ones(shape, dtype=bool)
    else:
        visibility_mask = _validate_scatterer_pulse_array(
            visibility_mask, shape, "visibility_mask", dtype=bool
        )

    ph = _high_fidelity_signal_chunk(
        radar,
        tgt,
        radar.t_slow,
        platform_positions(radar),
        rcs_linear_m2,
        visibility_mask,
    )
    return _add_high_fidelity_noise(ph, radar, key)


def SAR_Sim_HF_Streaming(
    radar: RadarParams,
    tgt: TargetParams,
    key: jax.random.PRNGKey = jax.random.PRNGKey(0),
    *,
    chunk_size: int = 32,
    rcs_linear_m2: jnp.ndarray | None = None,
    visibility_mask: jnp.ndarray | None = None,
    visibility_bvh=None,
) -> jnp.ndarray:
    """Memory-light high-fidelity simulation processed in pulse chunks.

    ``visibility_bvh`` uses the correctness-first CPU BVH and is restricted to
    stationary point clouds because the mesh itself is not moved per pulse.
    For moving geometry, supply a precomputed ``visibility_mask`` instead.
    """

    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if visibility_mask is not None and visibility_bvh is not None:
        raise ValueError("provide either visibility_mask or visibility_bvh, not both")

    target_count = int(tgt.rcs_dbsm.size)
    pulse_count = int(radar.t_slow.size)
    shape = (target_count, pulse_count)
    if rcs_linear_m2 is None:
        rcs_linear_m2 = jnp.repeat(
            (10.0 ** (tgt.rcs_dbsm / 10.0))[:, None], pulse_count, axis=1
        )
    else:
        rcs_linear_m2 = _validate_scatterer_pulse_array(
            rcs_linear_m2, shape, "rcs_linear_m2"
        )

    sar_positions = platform_positions(radar)
    if visibility_bvh is not None:
        if not np.allclose(np.asarray(tgt.velocities_mps), 0.0) or not np.allclose(
            np.asarray(tgt.accelerations_mps2), 0.0
        ):
            raise ValueError(
                "visibility_bvh supports stationary scatterers only; provide an "
                "explicit visibility_mask for moving geometry"
            )
        points = np.asarray(tgt.positions_m).T
        computed_visibility = np.empty(shape, dtype=bool)
        for pulse_index in range(pulse_count):
            computed_visibility[:, pulse_index] = visibility_bvh.visible_mask(
                np.asarray(sar_positions[:, pulse_index]), points
            )
        visibility_mask = jnp.asarray(computed_visibility)
    elif visibility_mask is None:
        visibility_mask = jnp.ones(shape, dtype=bool)
    else:
        visibility_mask = _validate_scatterer_pulse_array(
            visibility_mask, shape, "visibility_mask", dtype=bool
        )

    chunks = []
    for start in range(0, pulse_count, chunk_size):
        stop = min(start + chunk_size, pulse_count)
        chunks.append(
            _high_fidelity_signal_chunk(
                radar,
                tgt,
                radar.t_slow[start:stop],
                sar_positions[:, start:stop],
                rcs_linear_m2[:, start:stop],
                visibility_mask[:, start:stop],
            )
        )
    ph = jnp.concatenate(chunks, axis=1)
    return _add_high_fidelity_noise(ph, radar, key)


def SAR_Sim_HF_CPHD(radar: RadarParams,
                    tgt: TargetParams,
                    include_skew_phase: bool = False,
                    reference_point_m: jnp.ndarray = None,
                    return_metadata: bool = False,
                    key: jax.random.PRNGKey = jax.random.PRNGKey(0),
                    *,
                    rcs_linear_m2: jnp.ndarray | None = None,
                    visibility_mask: jnp.ndarray | None = None):
    """
    High-fidelity monostatic CPHD-like spatial-frequency simulator.

    This produces a numerical phase-history matrix, not an NGA CPHD file or
    standards-compliant metadata product. It is the frequency-domain
    counterpart to :func:`SAR_Sim_HF` and follows
    the advisor-style dechirped CPHD model: each range-frequency sample receives
    phase from the differential slant range between each scatterer and the
    scene reference point. The output shape is ``[num_freqs, num_pulses]`` so it
    can be used in the same row/range, column/pulse convention as the rest of
    the library.

    Parameters
    ----------
    radar : RadarParams
        Radar/trajectory parameters.
    tgt : TargetParams
        Target positions, velocities, accelerations, RCS, and optional phases.
    include_skew_phase : bool, optional
        Include the residual dechirp skew term
        ``4*pi*chirp_rate*differential_range**2/c**2``.
    reference_point_m : jnp.ndarray, optional
        Scene reference point for differential range, shape ``(3,)``. Defaults
        to the origin, matching the existing target-coordinate convention.
    return_metadata : bool, optional
        If True, return ``(cphd, metadata)`` with frequency and wavenumber axes.
    key : jax.random.PRNGKey, optional
        Noise seed used when ``radar.noise`` is True.

    Returns
    -------
    cphd : jnp.ndarray
        Complex spatial-frequency phase history, shaped
        ``[num_freqs, num_pulses]``.
    metadata : dict, optional
        Returned only when ``return_metadata`` is True.
    """
    num_freqs = radar.t_fast.size
    t_slow = radar.t_slow
    freq_step_hz = radar.bandwidth_hz / num_freqs
    frequency_hz = (
        radar.center_frequency_hz
        - 0.5 * radar.bandwidth_hz
        + jnp.arange(num_freqs) * freq_step_hz
    )
    baseband_frequency_hz = frequency_hz - radar.center_frequency_hz

    sar_pos = platform_positions(radar)

    if reference_point_m is None:
        reference_point_m = jnp.zeros(3)
    else:
        reference_point_m = jnp.asarray(reference_point_m)

    reference_rel = reference_point_m[:, None] - sar_pos
    reference_range_m = jnp.linalg.norm(reference_rel, axis=0)

    phase0 = (
        tgt.phase_rad
        if tgt.phase_rad is not None
        else jnp.zeros_like(tgt.rcs_dbsm)
    )
    target_pos = target_positions(tgt, t_slow)

    rel = target_pos - sar_pos[:, None, :]
    ranges_m = jnp.linalg.norm(rel, axis=0)
    differential_range_m = ranges_m - reference_range_m[None, :]

    two_way_beam_voltage = antenna_two_way_voltage(
        rel,
        sar_pos,
        radar,
        spotlight_aimpoint_m=reference_point_m,
    )

    target_count = int(tgt.rcs_dbsm.size)
    pulse_count = int(t_slow.size)
    response_shape = (target_count, pulse_count)
    if rcs_linear_m2 is None:
        rcs_linear_m2 = jnp.repeat(
            (10.0 ** (tgt.rcs_dbsm / 10.0))[:, None], pulse_count, axis=1
        )
    else:
        rcs_linear_m2 = _validate_scatterer_pulse_array(
            rcs_linear_m2, response_shape, "rcs_linear_m2"
        )
    if visibility_mask is None:
        visibility_mask = jnp.ones(response_shape, dtype=bool)
    else:
        visibility_mask = _validate_scatterer_pulse_array(
            visibility_mask, response_shape, "visibility_mask", dtype=bool
        )
    sigma_v = jnp.sqrt(jnp.maximum(rcs_linear_m2, 0.0))
    gt_lin = 10.0 ** (radar.transmit_gain_db / 10.0)
    gr_lin = 10.0 ** (radar.receive_gain_db / 10.0)
    lam_fac = radar.center_wavelength_m / ((4.0 * jnp.pi) ** 1.5)
    amplitude = (
        jnp.sqrt(radar.transmit_power_watts * gt_lin * gr_lin)
        * lam_fac
        * sigma_v
        * two_way_beam_voltage
        * ranges_m ** (-2)
        * visibility_mask.astype(jnp.float32)
    )
    range_support = (
        jnp.abs(differential_range_m) <= 0.5 * radar.slant_range_swath_m
    )
    amplitude = amplitude * range_support.astype(amplitude.dtype)

    range_phase_rad = (
        -4.0
        * jnp.pi
        * frequency_hz[:, None, None]
        * differential_range_m[None, :, :]
        / c
    )
    if include_skew_phase:
        range_phase_rad = range_phase_rad + (
            4.0
            * jnp.pi
            * radar.chirp_rate_hz_per_sec
            * differential_range_m[None, :, :] ** 2
            / (c ** 2)
        )

    total_phase_rad = range_phase_rad + phase0[None, :, None]
    cphd = jnp.sum(
        amplitude[None, :, :] * jnp.exp(1j * total_phase_rad),
        axis=1,
    )

    n0 = k * radar.system_temperature_K * (10.0 ** (radar.noise_figure_db / 10.0))
    noise_power = n0 * radar.noise_bandwidth_hz
    noise_std = jnp.sqrt(noise_power / 2.0)
    key, k_r, k_i = jax.random.split(key, 3)
    noise = (
        jax.random.normal(k_r, cphd.shape) * noise_std
        + 1j * jax.random.normal(k_i, cphd.shape) * noise_std
    )
    if radar.noise:
        cphd = cphd + noise

    if return_metadata:
        metadata = {
            "frequency_hz": frequency_hz,
            "baseband_frequency_hz": baseband_frequency_hz,
            "range_wavenumber_rad_per_m": 4.0 * jnp.pi * frequency_hz / c,
            "baseband_range_wavenumber_rad_per_m": (
                4.0 * jnp.pi * baseband_frequency_hz / c
            ),
            "reference_point_m": reference_point_m,
            "reference_range_m": reference_range_m,
            "differential_range_m": differential_range_m,
            "noise_equivalent_bandwidth_hz": radar.noise_bandwidth_hz,
            "product_type": "CPHD-like numerical phase history (not NGA CPHD)",
        }
        return cphd, metadata

    return cphd


def _public_simulation_inputs(
    collection,
    scene,
    scattering,
    visibility,
    *,
    noise: bool,
    options,
):
    """Resolve typed public-API inputs to the numerical core."""

    from .config import SimulationOptions
    from .scattering import NoOcclusion, PointTargetRCS

    options = SimulationOptions() if options is None else options
    if options.precision == "float64" and not jax.config.jax_enable_x64:
        raise ValueError(
            "precision='float64' requires JAX_ENABLE_X64=1 before importing JAX"
        )
    radar = collection.to_radar_params(noise=noise)
    targets = scene.to_target_params(collection)
    radar, targets = _cast_simulation_precision(radar, targets, options)
    scattering = PointTargetRCS() if scattering is None else scattering
    visibility = NoOcclusion() if visibility is None else visibility
    response = scattering.evaluate(scene, collection)
    visibility_mask = visibility.evaluate(scene, collection)
    if response.rcs_linear_m2.shape != visibility_mask.shape:
        raise ValueError("scattering and visibility products must have the same shape")
    if response.visibility is not None:
        visibility_mask = visibility_mask & response.visibility
    return radar, targets, response.rcs_linear_m2, visibility_mask, options


def _cast_simulation_precision(radar, targets, options):
    dtype = jnp.float64 if options.precision == "float64" else jnp.float32
    object.__setattr__(radar, "t_fast", jnp.asarray(radar.t_fast, dtype=dtype))
    object.__setattr__(radar, "t_slow", jnp.asarray(radar.t_slow, dtype=dtype))
    targets = TargetParams(
        positions_m=jnp.asarray(targets.positions_m, dtype=dtype),
        velocities_mps=jnp.asarray(targets.velocities_mps, dtype=dtype),
        accelerations_mps2=jnp.asarray(targets.accelerations_mps2, dtype=dtype),
        rcs_dbsm=jnp.asarray(targets.rcs_dbsm, dtype=dtype),
        phase_rad=(
            None
            if targets.phase_rad is None
            else jnp.asarray(targets.phase_rad, dtype=dtype)
        ),
    )
    return radar, targets


def simulate_raw_normalized(collection, scene, *, options=None):
    """Simulate normalized raw LFM data as a typed product.

    This product is dimensionless and referenced to a 1 m² scatterer at the
    scene-center range. Use :func:`simulate_raw` for calibrated receiver power
    and thermal noise.
    """

    from .config import SimulationOptions
    from .products import NormalizedRawData

    options = SimulationOptions() if options is None else options
    if options.precision == "float64" and not jax.config.jax_enable_x64:
        raise ValueError(
            "precision='float64' requires JAX_ENABLE_X64=1 before importing JAX"
        )
    radar = collection.to_radar_params(noise=False)
    targets = scene.to_target_params(collection)
    radar, targets = _cast_simulation_precision(radar, targets, options)
    data = SAR_Sim_Extended(radar, targets)
    return NormalizedRawData(
        data=data,
        fast_time_s=radar.t_fast,
        slow_time_s=radar.t_slow,
        collection=collection,
        metadata={
            "simulator": "normalized-raw",
            "stop_and_go": options.stop_and_go,
            "backend": options.backend,
            "precision": options.precision,
            "scene_provenance": dict(getattr(scene, "provenance", {})),
        },
    )


def simulate_raw(
    collection,
    scene,
    *,
    scattering=None,
    visibility=None,
    noise: bool = True,
    options=None,
    key=None,
):
    """Simulate calibrated raw LFM data as a :class:`RawData` product."""

    from .products import RawData

    if key is None:
        key = jax.random.PRNGKey(0)
    radar, targets, rcs, mask, options = _public_simulation_inputs(
        collection,
        scene,
        scattering,
        visibility,
        noise=noise,
        options=options,
    )
    if options.chunk_size is None:
        data = SAR_Sim_HF(
            radar,
            targets,
            key,
            rcs_linear_m2=rcs,
            visibility_mask=mask,
        )
    else:
        data = SAR_Sim_HF_Streaming(
            radar,
            targets,
            key,
            chunk_size=options.chunk_size,
            rcs_linear_m2=rcs,
            visibility_mask=mask,
        )
    return RawData(
        data=data,
        fast_time_s=radar.t_fast,
        slow_time_s=radar.t_slow,
        collection=collection,
        metadata={
            "simulator": "radar-equation-raw",
            "noise_enabled": bool(noise),
            "noise_equivalent_bandwidth_hz": radar.noise_bandwidth_hz,
            "stop_and_go": options.stop_and_go,
            "backend": options.backend,
            "precision": options.precision,
            "chunk_size": options.chunk_size,
            "scattering_model": type(scattering).__name__ if scattering else "PointTargetRCS",
            "visibility_model": type(visibility).__name__ if visibility else "NoOcclusion",
            "scene_provenance": dict(getattr(scene, "provenance", {})),
        },
    )


def simulate_frequency_history(
    collection,
    scene,
    *,
    reference_point_m=None,
    scattering=None,
    visibility=None,
    include_skew_phase: bool = False,
    noise: bool = True,
    options=None,
    key=None,
):
    """Simulate typed differential spatial-frequency phase history."""

    from .products import FrequencyHistory

    if key is None:
        key = jax.random.PRNGKey(0)
    radar, targets, rcs, mask, options = _public_simulation_inputs(
        collection,
        scene,
        scattering,
        visibility,
        noise=noise,
        options=options,
    )
    if reference_point_m is None:
        reference_point_m = np.asarray(collection.scene_center_m)
    reference_point_m = np.asarray(reference_point_m, dtype=float)
    if reference_point_m.shape != (3,):
        raise ValueError("reference_point_m must be a three-vector")
    local_reference = reference_point_m - np.asarray(collection.scene_center_m)
    data, metadata = SAR_Sim_HF_CPHD(
        radar,
        targets,
        include_skew_phase=include_skew_phase,
        reference_point_m=jnp.asarray(local_reference),
        return_metadata=True,
        key=key,
        rcs_linear_m2=rcs,
        visibility_mask=mask,
    )
    exact_frequency_hz = (
        radar.center_frequency_hz
        - 0.5 * radar.bandwidth_hz
        + np.arange(data.shape[0], dtype=float)
        * (radar.bandwidth_hz / data.shape[0])
    )
    return FrequencyHistory(
        data=data,
        frequency_hz=exact_frequency_hz,
        slow_time_s=radar.t_slow,
        collection=collection,
        reference_point_m=reference_point_m,
        phase_reference="differential",
        metadata={
            **metadata,
            "reference_point_local_m": metadata["reference_point_m"],
            "reference_point_m": reference_point_m,
            "simulator": "frequency-history",
            "noise_enabled": bool(noise),
            "standard_compliance": None,
            "stop_and_go": options.stop_and_go,
            "scattering_model": type(scattering).__name__ if scattering else "PointTargetRCS",
            "visibility_model": type(visibility).__name__ if visibility else "NoOcclusion",
        },
    )


def simulate_deramped(
    collection,
    scene,
    *,
    reference_range_m: float | None = None,
    output: str = "range-profile",
    scattering=None,
    visibility=None,
    noise: bool = True,
    options=None,
    key=None,
):
    """Simulate dechirp-on-receive data in fast time or range-profile form."""

    from .dechirp import SAR_Sim_HF_DechirpOnReceive
    from .products import DerampedData

    if output not in {"fast-time", "range-profile"}:
        raise ValueError("output must be 'fast-time' or 'range-profile'")
    if key is None:
        key = jax.random.PRNGKey(0)
    radar, targets, rcs, mask, options = _public_simulation_inputs(
        collection,
        scene,
        scattering,
        visibility,
        noise=noise,
        options=options,
    )
    result = SAR_Sim_HF_DechirpOnReceive(
        radar,
        targets,
        reference_range_m=reference_range_m,
        apply_fft=output == "range-profile",
        key=key,
        rcs_linear_m2=rcs,
        visibility_mask=mask,
    )
    return DerampedData(
        data=result.data,
        dechirped_time_data=result.dechirped_time_data,
        fast_time_s=radar.t_fast,
        beat_frequency_hz=result.beat_frequency_hz,
        range_m=result.range_m,
        slow_time_s=radar.t_slow,
        collection=collection,
        reference_range_m=result.reference_range_m,
        domain=output,
        fft_normalization=result.fft_normalization,
        metadata={
            "simulator": "dechirp-on-receive",
            "noise_enabled": bool(noise),
            "range_bin_spacing_m": result.range_bin_spacing_m,
            "stop_and_go": options.stop_and_go,
            "scattering_model": type(scattering).__name__ if scattering else "PointTargetRCS",
            "visibility_model": type(visibility).__name__ if visibility else "NoOcclusion",
        },
    )
