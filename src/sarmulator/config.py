"""Typed radar-system and collection configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .constants import c
from .errors import ConfigurationError, UnsupportedPhysicsError
from .models import SUPPORTED_ANTENNA_PATTERNS, RadarParams

CollectionMode = Literal["stripmap", "spotlight"]


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ConfigurationError(f"{name} must be positive and finite")
    return value


def _finite_vector(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ConfigurationError(f"{name} must be a finite three-vector")
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class LFMChirp:
    """Analytic complex linear-FM waveform and fast-time sampling."""

    center_frequency_hz: float
    bandwidth_hz: float
    pulse_duration_s: float
    sample_rate_hz: float

    def __post_init__(self):
        for name in (
            "center_frequency_hz",
            "bandwidth_hz",
            "pulse_duration_s",
            "sample_rate_hz",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        if self.sample_rate_hz < self.bandwidth_hz:
            raise ConfigurationError(
                "sample_rate_hz must be at least bandwidth_hz for complex sampling"
            )
        if 0.5 * self.bandwidth_hz >= self.center_frequency_hz:
            raise ConfigurationError(
                "bandwidth_hz must be less than twice center_frequency_hz"
            )
        if self.time_bandwidth_product < 1.0:
            raise ConfigurationError("waveform time-bandwidth product must be at least one")

    @property
    def wavelength_m(self) -> float:
        return c / self.center_frequency_hz

    @property
    def chirp_rate_hz_per_s(self) -> float:
        return self.bandwidth_hz / self.pulse_duration_s

    @property
    def range_resolution_m(self) -> float:
        return c / (2.0 * self.bandwidth_hz)

    @property
    def range_oversample(self) -> float:
        return self.sample_rate_hz / self.bandwidth_hz

    @property
    def time_bandwidth_product(self) -> float:
        return self.bandwidth_hz * self.pulse_duration_s


@dataclass(frozen=True)
class Antenna:
    """Monostatic antenna gains, one-way beamwidths, and steering model."""

    pattern: str = "sinc"
    azimuth_beamwidth_rad: float = 0.01
    elevation_beamwidth_rad: float = 0.01
    transmit_gain_db: float = 10.0
    receive_gain_db: float = 10.0

    def __post_init__(self):
        if self.pattern not in SUPPORTED_ANTENNA_PATTERNS - {"spotlight"}:
            options = ", ".join(sorted(SUPPORTED_ANTENNA_PATTERNS - {"spotlight"}))
            raise ConfigurationError(f"antenna pattern must be one of: {options}")
        for name in ("azimuth_beamwidth_rad", "elevation_beamwidth_rad"):
            value = _positive(getattr(self, name), name)
            if value >= math.pi:
                raise ConfigurationError(f"{name} must be less than pi")
            object.__setattr__(self, name, value)
        for name in ("transmit_gain_db", "receive_gain_db"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ConfigurationError(f"{name} must be finite")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Receiver:
    """Receiver thermal-noise reference plane."""

    system_temperature_k: float = 290.0
    noise_figure_db: float = 2.0
    noise_bandwidth_hz: float | None = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "system_temperature_k",
            _positive(self.system_temperature_k, "system_temperature_k"),
        )
        noise_figure = float(self.noise_figure_db)
        if not math.isfinite(noise_figure) or noise_figure < 0.0:
            raise ConfigurationError("noise_figure_db must be finite and nonnegative")
        object.__setattr__(self, "noise_figure_db", noise_figure)
        if self.noise_bandwidth_hz is not None:
            object.__setattr__(
                self,
                "noise_bandwidth_hz",
                _positive(self.noise_bandwidth_hz, "noise_bandwidth_hz"),
            )


@dataclass(frozen=True)
class RadarSystem:
    """Waveform, antenna, receiver, and peak transmit power."""

    waveform: LFMChirp
    antenna: Antenna
    receiver: Receiver = field(default_factory=Receiver)
    transmit_power_w: float = 100.0

    def __post_init__(self):
        object.__setattr__(
            self,
            "transmit_power_w",
            _positive(self.transmit_power_w, "transmit_power_w"),
        )
        noise_bandwidth = self.noise_bandwidth_hz
        if noise_bandwidth > self.waveform.sample_rate_hz:
            raise ConfigurationError(
                "receiver noise bandwidth must not exceed waveform sample rate"
            )

    @property
    def noise_bandwidth_hz(self) -> float:
        return (
            self.waveform.bandwidth_hz
            if self.receiver.noise_bandwidth_hz is None
            else self.receiver.noise_bandwidth_hz
        )


@dataclass(frozen=True)
class LinearTrajectory:
    """Constant-velocity platform trajectory sampled about mid-aperture."""

    midpoint_m: np.ndarray
    velocity_mps: np.ndarray
    duration_s: float

    def __post_init__(self):
        object.__setattr__(self, "midpoint_m", _finite_vector(self.midpoint_m, "midpoint_m"))
        velocity = _finite_vector(self.velocity_mps, "velocity_mps")
        if np.linalg.norm(velocity) <= 0.0:
            raise ConfigurationError("velocity_mps magnitude must be positive")
        object.__setattr__(self, "velocity_mps", velocity)
        object.__setattr__(self, "duration_s", _positive(self.duration_s, "duration_s"))

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity_mps))

    def slow_time_s(self, prf_hz: float) -> np.ndarray:
        count = max(2, math.ceil(self.duration_s * prf_hz - 1e-12))
        values = (np.arange(count) - (count - 1) / 2.0) / prf_hz
        values.setflags(write=False)
        return values

    def positions_m(self, prf_hz: float) -> np.ndarray:
        times = self.slow_time_s(prf_hz)
        return self.midpoint_m[:, None] + self.velocity_mps[:, None] * times[None, :]

    @classmethod
    def broadside(
        cls,
        *,
        scene_center_m=(0.0, 0.0, 0.0),
        altitude_m: float,
        speed_mps: float,
        scene_center_slant_range_m: float,
        duration_s: float,
    ) -> "LinearTrajectory":
        center = _finite_vector(scene_center_m, "scene_center_m")
        altitude = _positive(altitude_m, "altitude_m")
        slant_range = _positive(
            scene_center_slant_range_m, "scene_center_slant_range_m"
        )
        if altitude >= slant_range:
            raise ConfigurationError("altitude_m must be below scene-center slant range")
        horizontal = math.sqrt(slant_range**2 - altitude**2)
        midpoint = center + np.array([-horizontal, 0.0, altitude])
        return cls(midpoint, np.array([0.0, _positive(speed_mps, "speed_mps"), 0.0]), duration_s)


@dataclass(frozen=True)
class Collection:
    """Monostatic collection geometry and acquisition sampling."""

    radar: RadarSystem
    trajectory: LinearTrajectory
    prf_hz: float
    scene_center_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ground_range_swath_m: float = 100.0
    mode: CollectionMode = "stripmap"

    def __post_init__(self):
        object.__setattr__(self, "prf_hz", _positive(self.prf_hz, "prf_hz"))
        object.__setattr__(
            self,
            "scene_center_m",
            _finite_vector(self.scene_center_m, "scene_center_m"),
        )
        object.__setattr__(
            self,
            "ground_range_swath_m",
            _positive(self.ground_range_swath_m, "ground_range_swath_m"),
        )
        if self.mode not in {"stripmap", "spotlight"}:
            raise ConfigurationError("mode must be 'stripmap' or 'spotlight'")
        if self.prf_hz * self.radar.waveform.pulse_duration_s > 1.0:
            raise ConfigurationError("pulse duration times PRF must not exceed one")
        self._validate_legacy_geometry()
        # Reuse the thoroughly validated legacy derivation at construction.
        self.to_radar_params(noise=False)

    def _validate_legacy_geometry(self):
        relative_midpoint = self.trajectory.midpoint_m - self.scene_center_m
        velocity = self.trajectory.velocity_mps
        tolerance = 1e-8 * max(1.0, self.trajectory.speed_mps)
        if abs(velocity[0]) > tolerance or abs(velocity[2]) > tolerance or velocity[1] <= 0.0:
            raise UnsupportedPhysicsError(
                "current simulation supports straight flight along local +y only"
            )
        if relative_midpoint[0] >= 0.0 or relative_midpoint[2] <= 0.0:
            raise UnsupportedPhysicsError(
                "current broadside geometry requires the platform at local -x and +z"
            )
        if abs(relative_midpoint[1]) > 1e-7:
            raise UnsupportedPhysicsError(
                "trajectory midpoint must be broadside of the scene center"
            )

    @property
    def slow_time_s(self) -> np.ndarray:
        return self.trajectory.slow_time_s(self.prf_hz)

    @property
    def platform_positions_m(self) -> np.ndarray:
        return self.trajectory.positions_m(self.prf_hz)

    @property
    def scene_center_slant_range_m(self) -> float:
        return float(np.linalg.norm(self.trajectory.midpoint_m - self.scene_center_m))

    @property
    def altitude_m(self) -> float:
        return float(self.trajectory.midpoint_m[2] - self.scene_center_m[2])

    def to_radar_params(self, *, noise: bool = True) -> RadarParams:
        waveform = self.radar.waveform
        antenna = self.radar.antenna
        speed = self.trajectory.speed_mps
        slant_range = self.scene_center_slant_range_m
        nominal_cross_resolution = waveform.wavelength_m / (
            2.0 * antenna.azimuth_beamwidth_rad
        )
        nominal_aperture_time = (
            slant_range
            * waveform.wavelength_m
            / (2.0 * speed * nominal_cross_resolution)
        )
        # RadarParams derives pulse count with ceil(total_time * PRF). Place
        # total time safely inside the interval that produces this collection's
        # explicit uniformly sampled pulse count.
        pulse_count = self.slow_time_s.size
        legacy_total_time = (pulse_count - 0.5) / self.prf_hz
        aperture_factor = legacy_total_time / nominal_aperture_time
        radar = RadarParams(
            platform_altitude_m=self.altitude_m,
            platform_speed_mps=speed,
            center_frequency_hz=waveform.center_frequency_hz,
            range_resolution_m=waveform.range_resolution_m,
            pulse_width_sec=waveform.pulse_duration_s,
            prf_hz=self.prf_hz,
            cross_range_resolution_m=nominal_cross_resolution,
            ground_range_swath_m=self.ground_range_swath_m,
            range_grp_m=slant_range,
            azimuth_aperture_factor=aperture_factor,
            range_oversample=waveform.range_oversample,
            transmit_power_watts=self.radar.transmit_power_w,
            transmit_gain_db=antenna.transmit_gain_db,
            receive_gain_db=antenna.receive_gain_db,
            system_temperature_K=self.radar.receiver.system_temperature_k,
            noise_figure_db=self.radar.receiver.noise_figure_db,
            receiver_bandwidth_hz=self.radar.noise_bandwidth_hz,
            noise=noise,
            antenna_pattern=antenna.pattern,
            elevation_beamwidth_rad=antenna.elevation_beamwidth_rad,
            spotlight_mode=self.mode == "spotlight",
        )
        if radar.num_pulses != self.slow_time_s.size:
            raise ConfigurationError(
                "collection duration does not map consistently to the requested PRF"
            )
        return radar

    @classmethod
    def from_radar_params(cls, radar: RadarParams) -> "Collection":
        waveform = LFMChirp(
            radar.center_frequency_hz,
            radar.bandwidth_hz,
            radar.pulse_width_sec,
            radar.sample_rate_hz,
        )
        pattern = "gaussian" if radar.antenna_pattern == "spotlight" else radar.antenna_pattern
        antenna = Antenna(
            pattern=pattern,
            azimuth_beamwidth_rad=radar.beamwidth_rad,
            elevation_beamwidth_rad=radar.elevation_beamwidth_rad,
            transmit_gain_db=radar.transmit_gain_db,
            receive_gain_db=radar.receive_gain_db,
        )
        receiver = Receiver(
            system_temperature_k=radar.system_temperature_K,
            noise_figure_db=radar.noise_figure_db,
            noise_bandwidth_hz=radar.noise_bandwidth_hz,
        )
        system = RadarSystem(waveform, antenna, receiver, radar.transmit_power_watts)
        duration = radar.num_pulses / radar.prf_hz
        trajectory = LinearTrajectory.broadside(
            altitude_m=radar.platform_altitude_m,
            speed_mps=radar.platform_speed_mps,
            scene_center_slant_range_m=radar.range_grp_m,
            duration_s=duration,
        )
        return cls(
            system,
            trajectory,
            radar.prf_hz,
            ground_range_swath_m=radar.ground_range_swath_m,
            mode=(
                "spotlight"
                if radar.spotlight_mode or radar.antenna_pattern == "spotlight"
                else "stripmap"
            ),
        )


@dataclass(frozen=True)
class CollectionDesign:
    """Inverse-design helper for a broadside linear collection."""

    radar: RadarSystem
    altitude_m: float
    speed_mps: float
    scene_center_slant_range_m: float
    prf_hz: float
    ground_range_swath_m: float
    cross_range_resolution_m: float
    aperture_factor: float = 1.0
    mode: CollectionMode = "stripmap"
    scene_center_m: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def build(self) -> Collection:
        resolution = _positive(
            self.cross_range_resolution_m, "cross_range_resolution_m"
        )
        duration = (
            _positive(self.aperture_factor, "aperture_factor")
            * self.scene_center_slant_range_m
            * self.radar.waveform.wavelength_m
            / (2.0 * self.speed_mps * resolution)
        )
        expected_beamwidth = self.radar.waveform.wavelength_m / (2.0 * resolution)
        if not math.isclose(
            self.radar.antenna.azimuth_beamwidth_rad,
            expected_beamwidth,
            rel_tol=1e-6,
        ):
            raise ConfigurationError(
                "antenna azimuth beamwidth is inconsistent with requested "
                "cross-range resolution; construct an antenna with beamwidth "
                "wavelength/(2*resolution) for this inverse-design helper"
            )
        trajectory = LinearTrajectory.broadside(
            scene_center_m=self.scene_center_m,
            altitude_m=self.altitude_m,
            speed_mps=self.speed_mps,
            scene_center_slant_range_m=self.scene_center_slant_range_m,
            duration_s=duration,
        )
        return Collection(
            self.radar,
            trajectory,
            self.prf_hz,
            self.scene_center_m,
            self.ground_range_swath_m,
            self.mode,
        )


@dataclass(frozen=True)
class SimulationOptions:
    """Numerical execution options independent of physical configuration."""

    backend: Literal["jax"] = "jax"
    chunk_size: int | None = 32
    precision: Literal["float32", "float64"] = "float32"
    stop_and_go: bool = True

    def __post_init__(self):
        if self.backend != "jax":
            raise ConfigurationError("only the 'jax' simulation backend is available")
        if self.chunk_size is not None and (
            not isinstance(self.chunk_size, int) or self.chunk_size <= 0
        ):
            raise ConfigurationError("chunk_size must be a positive integer or None")
        if self.precision not in {"float32", "float64"}:
            raise ConfigurationError("precision must be 'float32' or 'float64'")
        if not self.stop_and_go:
            raise UnsupportedPhysicsError(
                "continuous-motion intrapulse propagation is not implemented"
            )
