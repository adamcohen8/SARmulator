from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from .constants import c, k

SUPPORTED_ANTENNA_PATTERNS = frozenset(
    {"binary", "gaussian", "parabolic", "sinc", "spotlight"}
)


@dataclass(frozen=True)
class RadarParams:
    """Monostatic SAR configuration using SI units.

    ``range_grp_m`` is the scene-center slant range. ``beamwidth_rad`` is the
    full one-way power (-3 dB) beamwidth. ``SNR_single`` refers to ideal
    post-matched-filter energy SNR; ``SNR_SAR`` additionally includes ideal
    coherent integration of all generated aperture pulses.
    """
    platform_altitude_m: float
    platform_speed_mps: float
    center_frequency_hz: float
    range_resolution_m: float
    pulse_width_sec: float
    prf_hz: float
    cross_range_resolution_m: float
    ground_range_swath_m: float
    range_grp_m: float
    azimuth_aperture_factor: float = 3.0
    range_oversample: float = 2.0
    noise_power_db: float = 0.0
    transmit_power_watts: float = 100.0
    transmit_gain_db: float = 10.0
    receive_gain_db: float = 10.0
    system_temperature_K: float = 290
    noise_figure_db: float = 2.0
    receiver_bandwidth_hz: float | None = None
    SNR_single: float | None = None
    SNR_SAR: float | None = None
    noise: bool = True
    antenna_pattern: str = "sinc"
    elevation_beamwidth_rad: float | None = None
    spotlight_mode: bool = False


    # Derived
    center_wavelength_m: float = field(init=False)
    bandwidth_hz: float = field(init=False)
    chirp_rate_hz_per_sec: float = field(init=False)
    sample_rate_hz: float = field(init=False)
    num_pulses: int = field(init=False)
    t_fast: jnp.ndarray = field(init=False)
    t_slow: jnp.ndarray = field(init=False)
    beamwidth_rad: float = field(init=False)
    range_pixel_m: float = field(init=False)
    azimuth_pixel_m: float = field(init=False)
    ground_range_pixel_m: float = field(init=False)
    slant_range_swath_m: float = field(init=False)
    receive_window_slant_extent_m: float = field(init=False)
    noise_bandwidth_hz: float = field(init=False)

    def __post_init__(self):
        positive_fields = (
            "platform_altitude_m",
            "platform_speed_mps",
            "center_frequency_hz",
            "range_resolution_m",
            "pulse_width_sec",
            "prf_hz",
            "cross_range_resolution_m",
            "ground_range_swath_m",
            "range_grp_m",
            "azimuth_aperture_factor",
            "range_oversample",
            "transmit_power_watts",
            "system_temperature_K",
        )
        for name in positive_fields:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.platform_altitude_m >= self.range_grp_m:
            raise ValueError("platform_altitude_m must be less than range_grp_m")
        if self.range_oversample < 1.0:
            raise ValueError("range_oversample must be at least 1 for complex sampling")
        if self.prf_hz * self.pulse_width_sec > 1.0:
            raise ValueError("pulse_width_sec * prf_hz must not exceed one")
        if self.antenna_pattern not in SUPPORTED_ANTENNA_PATTERNS:
            options = ", ".join(sorted(SUPPORTED_ANTENNA_PATTERNS))
            raise ValueError(f"antenna_pattern must be one of: {options}")
        if self.elevation_beamwidth_rad is not None and (
            not math.isfinite(self.elevation_beamwidth_rad)
            or self.elevation_beamwidth_rad <= 0.0
            or self.elevation_beamwidth_rad >= math.pi
        ):
            raise ValueError("elevation_beamwidth_rad must be between zero and pi")
        for name in ("noise_power_db", "transmit_gain_db", "receive_gain_db"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.noise_power_db != 0.0:
            raise ValueError(
                "noise_power_db is deprecated because its reference units were "
                "undefined; configure temperature, noise figure, and receiver "
                "bandwidth instead"
            )
        if not math.isfinite(self.noise_figure_db) or self.noise_figure_db < 0.0:
            raise ValueError("noise_figure_db must be finite and nonnegative")
        for name in ("SNR_single", "SNR_SAR"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite when provided")
        if self.SNR_single is not None and self.SNR_SAR is not None:
            raise ValueError("provide only one of SNR_single or SNR_SAR")

        lam = c / self.center_frequency_hz
        bw = c / (2.0 * self.range_resolution_m)
        chirp = bw / self.pulse_width_sec
        fs = self.range_oversample * bw
        if 0.5 * bw >= self.center_frequency_hz:
            raise ValueError(
                "waveform bandwidth must be less than twice center_frequency_hz"
            )
        if bw * self.pulse_width_sec < 1.0:
            raise ValueError("pulse time-bandwidth product must be at least one")
        noise_bandwidth_hz = (
            bw if self.receiver_bandwidth_hz is None else self.receiver_bandwidth_hz
        )
        if not math.isfinite(noise_bandwidth_hz) or noise_bandwidth_hz <= 0.0:
            raise ValueError("receiver_bandwidth_hz must be positive and finite")
        if noise_bandwidth_hz > fs:
            raise ValueError("receiver_bandwidth_hz must not exceed sample_rate_hz")

        aperture_time = (
            self.range_grp_m * lam
            / (2.0 * self.platform_speed_mps * self.cross_range_resolution_m)
        )
        total_time = self.azimuth_aperture_factor * aperture_time
        num_pulses = math.ceil(total_time * self.prf_hz)
        t_slow = (jnp.arange(num_pulses) - (num_pulses - 1) / 2) / self.prf_hz
        azimuth_pixel_m = self.platform_speed_mps / self.prf_hz

        grazing_rad = math.asin(self.platform_altitude_m / self.range_grp_m)
        ground_to_slant = math.cos(grazing_rad)
        range_pixel_m = c / (2.0 * fs)
        ground_range_pixel_m = range_pixel_m / ground_to_slant
        slant_range_swath_m = self.ground_range_swath_m * ground_to_slant
        if slant_range_swath_m < range_pixel_m:
            raise ValueError("ground_range_swath_m must span at least one range sample")
        receive_window_slant_extent_m = (
            slant_range_swath_m + 0.5 * c * self.pulse_width_sec
        )
        num_ranges = math.ceil(receive_window_slant_extent_m / range_pixel_m) + 1
        t_grp = 2.0 * self.range_grp_m / c
        t_fast = (jnp.arange(num_ranges) - (num_ranges - 1) / 2) / fs + t_grp

        theta_synth = lam / (2.0 * self.cross_range_resolution_m)
        beamwidth_rad = theta_synth
        if beamwidth_rad >= math.pi:
            raise ValueError("requested cross-range resolution implies an invalid beamwidth")

        far_scene_range_m = self.range_grp_m + 0.5 * slant_range_swath_m
        if far_scene_range_m + 0.5 * c * self.pulse_width_sec >= c / (
            2.0 * self.prf_hz
        ):
            raise ValueError(
                "scene exceeds the unambiguous range implied by prf_hz"
            )
        doppler_bandwidth_hz = (
            4.0
            * self.platform_speed_mps
            * math.sin(0.5 * beamwidth_rad)
            / lam
        )
        if doppler_bandwidth_hz >= self.prf_hz:
            raise ValueError(
                "prf_hz is too low to sample the antenna-limited Doppler bandwidth"
            )

        object.__setattr__(self, "center_wavelength_m", lam)
        object.__setattr__(self, "bandwidth_hz", bw)
        object.__setattr__(self, "chirp_rate_hz_per_sec", chirp)
        object.__setattr__(self, "sample_rate_hz", fs)
        object.__setattr__(self, "num_pulses", num_pulses)
        object.__setattr__(self, "t_slow", t_slow)
        object.__setattr__(self, "t_fast", t_fast)
        object.__setattr__(self, "beamwidth_rad", beamwidth_rad)
        if self.elevation_beamwidth_rad is None:
            object.__setattr__(self, "elevation_beamwidth_rad", beamwidth_rad)
        object.__setattr__(self, "range_pixel_m", range_pixel_m)
        object.__setattr__(self, "azimuth_pixel_m", azimuth_pixel_m)
        object.__setattr__(self, "ground_range_pixel_m", ground_range_pixel_m)
        object.__setattr__(self, "slant_range_swath_m", slant_range_swath_m)
        object.__setattr__(
            self,
            "receive_window_slant_extent_m",
            receive_window_slant_extent_m,
        )
        object.__setattr__(self, "noise_bandwidth_hz", noise_bandwidth_hz)

        if self.SNR_single is not None:
            SNR_lin = 10 ** (self.SNR_single / 10)
            sigma = 1.0  # Reference RCS = 1 m² (0 dBsm)
            Gt_lin = 10 ** (self.transmit_gain_db / 10)
            Gr_lin = 10 ** (self.receive_gain_db / 10)
            N0 = k * self.system_temperature_K * (10 ** (self.noise_figure_db / 10))
            R = self.range_grp_m
            tau = self.pulse_width_sec
            four_pi_cubed = (4 * math.pi) ** 3
            Pt = SNR_lin * four_pi_cubed * (R ** 4) * N0 / (Gt_lin * Gr_lin * (lam ** 2) * sigma * tau)
            object.__setattr__(self, "transmit_power_watts", float(Pt))

        if self.SNR_SAR is not None:
            # Ideal coherent point-target SNR after range compression and
            # summing every aperture pulse. Antenna taper and visibility are
            # intentionally excluded from this reference calculation.
            SNR_lin = 10 ** (self.SNR_SAR / 10)
            sigma = 1.0  # reference RCS = 1 m²
            Gt_lin = 10 ** (self.transmit_gain_db / 10)
            Gr_lin = 10 ** (self.receive_gain_db / 10)
            N0 = k * self.system_temperature_K * (10 ** (self.noise_figure_db / 10))
            R = self.range_grp_m
            pulse_energy_factor = self.pulse_width_sec * self.num_pulses
            Pt = (
                SNR_lin
                * (4.0 * math.pi) ** 3
                * R**4
                * N0
                / (Gt_lin * Gr_lin * lam**2 * sigma * pulse_energy_factor)
            )
            object.__setattr__(self, "transmit_power_watts", float(Pt))

    @property
    def scene_center_slant_range_m(self) -> float:
        """Descriptive alias for the legacy ``range_grp_m`` field."""

        return self.range_grp_m

    @property
    def slant_range_sample_spacing_m(self) -> float:
        """Descriptive alias for ``range_pixel_m``."""

        return self.range_pixel_m

    @property
    def along_track_sample_spacing_m(self) -> float:
        """Platform displacement per pulse, not a universal image pixel size."""

        return self.azimuth_pixel_m




@dataclass(frozen=True)
class TargetParams:
    positions_m: jnp.ndarray       # shape (3, N_targets)
    velocities_mps: jnp.ndarray    # shape (3, N_targets)
    accelerations_mps2: jnp.ndarray # shape (3, N_targets)
    rcs_dbsm: jnp.ndarray          # shape (N_targets,)
    phase_rad: jnp.ndarray | None = None  # shape (N_targets,), optional

    def __post_init__(self):
        positions = jnp.asarray(self.positions_m)
        velocities = jnp.asarray(self.velocities_mps)
        accelerations = jnp.asarray(self.accelerations_mps2)
        rcs = jnp.asarray(self.rcs_dbsm)

        if positions.ndim != 2 or positions.shape[0] != 3 or positions.shape[1] < 1:
            raise ValueError("positions_m must have shape (3, N) with N >= 1")
        if velocities.shape != positions.shape:
            raise ValueError("velocities_mps must match positions_m shape")
        if accelerations.shape != positions.shape:
            raise ValueError("accelerations_mps2 must match positions_m shape")
        if rcs.shape != (positions.shape[1],):
            raise ValueError("rcs_dbsm must have shape (N,)")

        arrays = {
            "positions_m": positions,
            "velocities_mps": velocities,
            "accelerations_mps2": accelerations,
            "rcs_dbsm": rcs,
        }
        phase = None if self.phase_rad is None else jnp.asarray(self.phase_rad)
        if phase is not None:
            if phase.shape != rcs.shape:
                raise ValueError("phase_rad must have shape (N,)")
            arrays["phase_rad"] = phase

        for name, value in arrays.items():
            if not np.isfinite(np.asarray(value)).all():
                raise ValueError(f"{name} must contain only finite values")
            object.__setattr__(self, name, value)
