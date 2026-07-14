from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.numpy.fft import fft, fftfreq, fftshift, ifftshift

from .antenna import antenna_two_way_voltage
from .constants import c, k
from .models import RadarParams, TargetParams
from .trajectory import platform_positions, target_positions


@dataclass(frozen=True)
class DechirpedPhaseHistory:
    data: jnp.ndarray
    dechirped_time_data: jnp.ndarray
    noise_free_dechirped_time_data: jnp.ndarray
    beat_frequency_hz: jnp.ndarray
    range_offset_m: jnp.ndarray
    range_m: jnp.ndarray
    range_bin_spacing_m: float
    reference_range_m: float
    reference_delay_sec: float
    fft_normalization: str | None
    baseband_range_wavenumber_rad_per_m: jnp.ndarray | None = None
    range_wavenumber_rad_per_m: jnp.ndarray | None = None


def _target_state(radar: RadarParams, tgt: TargetParams, sar_pos: jnp.ndarray):
    positions = target_positions(tgt, radar.t_slow)

    rel = positions - sar_pos[:, None, :]
    ranges = jnp.linalg.norm(rel, axis=0)

    beam_voltage = antenna_two_way_voltage(rel, sar_pos, radar)

    return ranges, beam_voltage


def SAR_Sim_HF_DechirpOnReceive(
    radar: RadarParams,
    tgt: TargetParams,
    reference_range_m: float = None,
    apply_fft: bool = True,
    key: jax.random.PRNGKey = jax.random.PRNGKey(0),
    *,
    rcs_linear_m2: jnp.ndarray | None = None,
    visibility_mask: jnp.ndarray | None = None,
) -> DechirpedPhaseHistory:
    """
    High-fidelity SAR simulator with dechirp-on-receive demodulation.

    The receive chirp is mixed with the conjugate of a reference chirp delayed
    to `reference_range_m` (default: `radar.range_grp_m`). The fast-time axis is
    then FFT'd into beat-frequency space. Beat frequency maps directly to
    range offset for an ideal linear chirp; it is not a transmitted-frequency
    or SAR spatial-wavenumber axis.

    Parameters
    ----------
    radar : RadarParams
        Radar and trajectory parameters.
    tgt : TargetParams
        Target scene parameters.
    reference_range_m : float, optional
        Range used for the dechirp reference. Defaults to the scene center.
    apply_fft : bool, optional
        If True, return the dechirped phase history in beat-frequency /
        range-profile space. If False, `data` matches the dechirped
        fast-time samples and the axis fields still describe the frequency grid
        that would result from the FFT.
    key : jax.random.PRNGKey, optional
        Noise seed.

    Returns
    -------
    DechirpedPhaseHistory
        `data` is shaped [num_ranges, num_pulses]. When `apply_fft=True`, rows
        correspond to beat-frequency/range bins rather than fast-time samples.
        The FFT uses ``norm='ortho'``, preserving complex noise variance.
    """
    fs = radar.sample_rate_hz
    lam = radar.center_wavelength_m
    four_pi = 4.0 * jnp.pi
    lam_fac = lam / (four_pi ** 1.5)
    t_fast = radar.t_fast

    if reference_range_m is None:
        reference_range_m = radar.range_grp_m
    reference_delay_sec = 2.0 * reference_range_m / c

    sar_pos = platform_positions(radar)
    ranges, beam_voltage = _target_state(radar, tgt, sar_pos)

    phase0 = (
        tgt.phase_rad
        if tgt.phase_rad is not None
        else jnp.zeros_like(tgt.rcs_dbsm)
    )

    target_count = int(tgt.rcs_dbsm.size)
    pulse_count = int(radar.t_slow.size)
    response_shape = (target_count, pulse_count)
    if rcs_linear_m2 is None:
        rcs_linear_m2 = jnp.repeat(
            (10.0 ** (tgt.rcs_dbsm / 10.0))[:, None], pulse_count, axis=1
        )
    else:
        rcs_linear_m2 = jnp.asarray(rcs_linear_m2)
        if rcs_linear_m2.shape != response_shape:
            raise ValueError(f"rcs_linear_m2 must have shape {response_shape}")
        if np.any(np.asarray(rcs_linear_m2) < 0.0):
            raise ValueError("rcs_linear_m2 must be nonnegative")
    if visibility_mask is None:
        visibility_mask = jnp.ones(response_shape, dtype=bool)
    else:
        visibility_mask = jnp.asarray(visibility_mask, dtype=bool)
        if visibility_mask.shape != response_shape:
            raise ValueError(f"visibility_mask must have shape {response_shape}")
    sigma_v = jnp.sqrt(jnp.maximum(rcs_linear_m2, 0.0))
    gt_lin = 10.0 ** (radar.transmit_gain_db / 10.0)
    gr_lin = 10.0 ** (radar.receive_gain_db / 10.0)
    a0 = jnp.sqrt(radar.transmit_power_watts * gt_lin * gr_lin) * lam_fac
    amplitude = (
        a0
        * sigma_v
        * beam_voltage
        * ranges ** (-2)
        * visibility_mask.astype(jnp.float32)
    )

    tau = 2.0 * ranges / c
    t_rel = t_fast[:, None, None] - tau[None, :, :]
    mask = jnp.abs(t_rel) < radar.pulse_width_sec / 2.0

    # Propagation phase is unchanged; the dechirp replaces the raw chirp term
    # with a beat-frequency term referenced to the chosen scene-center delay.
    propagation_phase = -4.0 * jnp.pi * ranges / lam
    dechirp_phase = jnp.pi * radar.chirp_rate_hz_per_sec * (
        (t_fast[:, None, None] - tau[None, :, :]) ** 2
        - (t_fast[:, None, None] - reference_delay_sec) ** 2
    )
    total_phase = propagation_phase + phase0[:, None] + dechirp_phase

    target_voltage = (
        amplitude[None, :, :]
        * jnp.exp(1j * total_phase)
        * mask.astype(jnp.float32)
    )
    dechirped_time = jnp.sum(target_voltage, axis=1)

    beat_frequency_hz = fftshift(fftfreq(t_fast.size, d=1.0 / fs))
    range_offset_m = -(c / (2.0 * radar.chirp_rate_hz_per_sec)) * beat_frequency_hz
    range_m = reference_range_m + range_offset_m
    tsys = radar.system_temperature_K
    f_lin = 10.0 ** (radar.noise_figure_db / 10.0)
    n0 = k * tsys * f_lin
    pn = n0 * radar.noise_bandwidth_hz
    noise_std = jnp.sqrt(pn / 2.0)

    key, k_r, k_i = jax.random.split(key, 3)
    noise_real = jax.random.normal(k_r, dechirped_time.shape) * noise_std
    noise_imag = jax.random.normal(k_i, dechirped_time.shape) * noise_std

    if radar.noise:
        dechirped_time_with_noise = dechirped_time + noise_real + 1j * noise_imag
    else:
        dechirped_time_with_noise = dechirped_time

    if apply_fft:
        data = fftshift(
            fft(
                ifftshift(dechirped_time_with_noise, axes=0),
                axis=0,
                norm="ortho",
            ),
            axes=0,
        )
        fft_normalization = "ortho"
    else:
        data = dechirped_time_with_noise
        fft_normalization = None

    range_bin_spacing_m = c * fs / (
        2.0 * radar.chirp_rate_hz_per_sec * t_fast.size
    )

    return DechirpedPhaseHistory(
        data=data,
        dechirped_time_data=dechirped_time_with_noise,
        noise_free_dechirped_time_data=dechirped_time,
        beat_frequency_hz=beat_frequency_hz,
        range_offset_m=range_offset_m,
        range_m=range_m,
        range_bin_spacing_m=float(range_bin_spacing_m),
        reference_range_m=reference_range_m,
        reference_delay_sec=reference_delay_sec,
        fft_normalization=fft_normalization,
    )
