"""Typed SAR products with axes and physical reference metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping

import jax
import numpy as np

from .errors import ProductTypeError


def _immutable_array(value, name: str, *, ndim: int | None = None):
    array = np.asarray(value)
    if ndim is not None and array.ndim != ndim:
        raise ProductTypeError(f"{name} must be {ndim}-dimensional")
    if not np.isfinite(array).all():
        raise ProductTypeError(f"{name} must contain finite values")
    if isinstance(value, jax.Array):
        return value
    frozen = np.array(array, copy=True)
    frozen.setflags(write=False)
    return frozen


def _axis(value, size: int, name: str):
    axis = _immutable_array(value, name, ndim=1)
    axis_array = np.asarray(axis)
    if axis_array.shape != (size,):
        raise ProductTypeError(f"{name} must have length {size}")
    if size > 1:
        differences = np.diff(axis_array)
        if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
            raise ProductTypeError(f"{name} must be strictly monotonic")
    return axis


def _freeze_metadata_value(value):
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ProductTypeError("metadata keys must be strings")
        return MappingProxyType(
            {key: _freeze_metadata_value(item) for key, item in value.items()}
        )
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufUS":
            raise ProductTypeError("metadata arrays must contain JSON-compatible values")
        if value.dtype.kind in "iuf" and not np.isfinite(value).all():
            raise ProductTypeError("numeric metadata arrays must be finite")
        frozen = np.array(value, copy=True)
        frozen.setflags(write=False)
        return frozen
    if isinstance(value, jax.Array):
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise ProductTypeError("metadata arrays must contain JSON-compatible values")
        if array.dtype.kind in "iuf" and not np.isfinite(array).all():
            raise ProductTypeError("numeric metadata arrays must be finite")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata_value(item) for item in value)
    if isinstance(value, np.generic):
        return _freeze_metadata_value(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    raise ProductTypeError(
        f"metadata value of type {type(value).__name__} cannot be made immutable"
    )


def _metadata(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProductTypeError("metadata must be a mapping")
    return _freeze_metadata_value(value)


def _collection(value):
    from .config import Collection

    if not isinstance(value, Collection):
        raise ProductTypeError("collection must be a Collection")
    return value


def _signal_units(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProductTypeError("signal_units must be a nonempty string")
    return value


def _axes_match(actual, expected, name: str):
    actual_array = np.asarray(actual, dtype=float)
    expected_array = np.asarray(expected, dtype=float)
    if actual_array.shape != expected_array.shape or not np.allclose(
        actual_array,
        expected_array,
        rtol=2e-6,
        atol=2e-10,
    ):
        raise ProductTypeError(f"{name} is incompatible with collection sampling")


def _validate_raw_sampling(fast_time_s, slow_time_s, collection):
    radar = collection.to_radar_params(noise=False)
    _axes_match(fast_time_s, radar.t_fast, "fast_time_s")
    _axes_match(slow_time_s, collection.slow_time_s, "slow_time_s")


def _validate_slow_time(slow_time_s, collection):
    _axes_match(slow_time_s, collection.slow_time_s, "slow_time_s")


@dataclass(frozen=True)
class CoordinateFrame:
    """Right-handed Cartesian frame.

    Rows of ``axes`` are the frame's range, cross-range, and normal unit vectors
    expressed in world coordinates.
    """

    name: str = "scene-local"
    origin_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        origin = np.asarray(self.origin_m, dtype=float)
        axes = np.asarray(self.axes, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ProductTypeError(
                "coordinate-frame origin_m must be a finite 3-vector"
            )
        if axes.shape != (3, 3) or not np.isfinite(axes).all():
            raise ProductTypeError(
                "coordinate-frame axes must be a finite 3 x 3 matrix"
            )
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8):
            raise ProductTypeError("coordinate-frame axes must be orthonormal")
        if not np.isclose(np.linalg.det(axes), 1.0, atol=1e-8):
            raise ProductTypeError("coordinate-frame axes must be right-handed")
        origin = np.array(origin, copy=True)
        axes = np.array(axes, copy=True)
        origin.setflags(write=False)
        axes.setflags(write=False)
        object.__setattr__(self, "origin_m", origin)
        object.__setattr__(self, "axes", axes)


@dataclass(frozen=True)
class NormalizedRawData:
    data: Any
    fast_time_s: Any
    slow_time_s: Any
    collection: Any
    signal_units: str = "normalized voltage"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        fast_time = _axis(self.fast_time_s, rows, "fast_time_s")
        slow_time = _axis(self.slow_time_s, columns, "slow_time_s")
        collection = _collection(self.collection)
        _validate_raw_sampling(fast_time, slow_time, collection)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "fast_time_s", fast_time)
        object.__setattr__(self, "slow_time_s", slow_time)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class RawData:
    data: Any
    fast_time_s: Any
    slow_time_s: Any
    collection: Any
    signal_units: str = "sqrt(W) at receiver reference plane"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        fast_time = _axis(self.fast_time_s, rows, "fast_time_s")
        slow_time = _axis(self.slow_time_s, columns, "slow_time_s")
        collection = _collection(self.collection)
        _validate_raw_sampling(fast_time, slow_time, collection)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "fast_time_s", fast_time)
        object.__setattr__(self, "slow_time_s", slow_time)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class RangeCompressedData:
    data: Any
    range_m: Any
    slow_time_s: Any
    collection: Any
    signal_units: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        range_m = _axis(self.range_m, rows, "range_m")
        slow_time = _axis(self.slow_time_s, columns, "slow_time_s")
        collection = _collection(self.collection)
        _validate_slow_time(slow_time, collection)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "range_m", range_m)
        object.__setattr__(self, "slow_time_s", slow_time)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class FrequencyHistory:
    data: Any
    frequency_hz: Any
    slow_time_s: Any
    collection: Any
    reference_point_m: Any
    phase_reference: Literal["differential", "absolute"] = "differential"
    signal_units: str = "sqrt(W) at receiver reference plane"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        frequency = _axis(self.frequency_hz, rows, "frequency_hz")
        slow_time = _axis(self.slow_time_s, columns, "slow_time_s")
        collection = _collection(self.collection)
        _validate_slow_time(slow_time, collection)
        waveform = collection.radar.waveform
        expected_frequency = (
            waveform.center_frequency_hz
            - 0.5 * waveform.bandwidth_hz
            + np.arange(rows, dtype=float) * waveform.bandwidth_hz / rows
        )
        _axes_match(frequency, expected_frequency, "frequency_hz")
        reference = np.asarray(self.reference_point_m, dtype=float)
        if reference.shape != (3,) or not np.isfinite(reference).all():
            raise ProductTypeError("reference_point_m must be a finite 3-vector")
        if self.phase_reference not in {"differential", "absolute"}:
            raise ProductTypeError("phase_reference must be differential or absolute")
        reference = np.array(reference, copy=True)
        reference.setflags(write=False)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "frequency_hz", frequency)
        object.__setattr__(self, "slow_time_s", slow_time)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "reference_point_m", reference)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class DerampedData:
    data: Any
    dechirped_time_data: Any
    fast_time_s: Any
    beat_frequency_hz: Any
    range_m: Any
    slow_time_s: Any
    collection: Any
    reference_range_m: float
    domain: Literal["fast-time", "range-profile"]
    fft_normalization: str | None
    signal_units: str = "sqrt(W) at receiver reference plane"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        time_data = _immutable_array(
            self.dechirped_time_data, "dechirped_time_data", ndim=2
        )
        rows, columns = np.asarray(data).shape
        if np.asarray(time_data).shape != (rows, columns):
            raise ProductTypeError("dechirped_time_data must match data shape")
        fast_time = _axis(self.fast_time_s, rows, "fast_time_s")
        beat_frequency = _axis(
            self.beat_frequency_hz, rows, "beat_frequency_hz"
        )
        range_m = _axis(self.range_m, rows, "range_m")
        slow_time = _axis(self.slow_time_s, columns, "slow_time_s")
        collection = _collection(self.collection)
        _validate_raw_sampling(fast_time, slow_time, collection)
        if self.domain not in {"fast-time", "range-profile"}:
            raise ProductTypeError("domain must be fast-time or range-profile")
        if not np.isfinite(self.reference_range_m) or self.reference_range_m <= 0.0:
            raise ProductTypeError("reference_range_m must be positive and finite")
        if self.domain == "fast-time" and self.fft_normalization is not None:
            raise ProductTypeError("fast-time data cannot declare FFT normalization")
        if self.domain == "range-profile" and self.fft_normalization is None:
            raise ProductTypeError("range-profile data must declare FFT normalization")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "dechirped_time_data", time_data)
        object.__setattr__(self, "fast_time_s", fast_time)
        object.__setattr__(self, "beat_frequency_hz", beat_frequency)
        object.__setattr__(self, "range_m", range_m)
        object.__setattr__(self, "slow_time_s", slow_time)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def data_axis(self):
        """Axis associated with rows of :attr:`data` in the active domain."""

        return (
            self.fast_time_s
            if self.domain == "fast-time"
            else self.beat_frequency_hz
        )


@dataclass(frozen=True)
class RangeDopplerData:
    data: Any
    range_axis_m: Any
    doppler_axis_hz: Any
    collection: Any
    signal_units: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        range_axis = _axis(self.range_axis_m, rows, "range_axis_m")
        doppler_axis = _axis(self.doppler_axis_hz, columns, "doppler_axis_hz")
        collection = _collection(self.collection)
        expected_doppler = np.fft.fftshift(
            np.fft.fftfreq(columns, d=1.0 / collection.prf_hz)
        )
        _axes_match(doppler_axis, expected_doppler, "doppler_axis_hz")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "range_axis_m", range_axis)
        object.__setattr__(self, "doppler_axis_hz", doppler_axis)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class SLC:
    data: Any
    range_axis_m: Any
    cross_range_axis_m: Any
    collection: Any
    coordinate_frame: CoordinateFrame = field(default_factory=CoordinateFrame)
    signal_units: str = "complex image amplitude"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        data = _immutable_array(self.data, "data", ndim=2)
        rows, columns = np.asarray(data).shape
        range_axis = _axis(self.range_axis_m, rows, "range_axis_m")
        cross_axis = _axis(
            self.cross_range_axis_m, columns, "cross_range_axis_m"
        )
        collection = _collection(self.collection)
        if not isinstance(self.coordinate_frame, CoordinateFrame):
            raise ProductTypeError("coordinate_frame must be a CoordinateFrame")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "range_axis_m", range_axis)
        object.__setattr__(self, "cross_range_axis_m", cross_axis)
        object.__setattr__(self, "collection", collection)
        object.__setattr__(self, "signal_units", _signal_units(self.signal_units))
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def image(self):
        return self.data
