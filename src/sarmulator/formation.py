"""Product-aware SAR image formation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np

from .constants import c
from .errors import ProductTypeError
from .image_formation import pfa
from .processing import (
    azimuth_matched_filter,
    pulse_compression,
    range_curve_correction_filter,
    range_walk_filter,
    remove_dc,
)
from .products import SLC, CoordinateFrame, FrequencyHistory, NormalizedRawData, RawData


@dataclass(frozen=True)
class RDAOptions:
    """Broadside range-Doppler formation options."""

    window: Any | None = None
    remove_doppler_centroid: bool = True
    range_migration: Literal["quadratic", "none"] = "quadratic"
    radial_velocity_mps: float | None = None

    def __post_init__(self):
        if self.range_migration not in {"quadratic", "none"}:
            raise ValueError("range_migration must be 'quadratic' or 'none'")
        if self.radial_velocity_mps is not None and not np.isfinite(
            self.radial_velocity_mps
        ):
            raise ValueError("radial_velocity_mps must be finite")


@dataclass(frozen=True)
class PFAOptions:
    """Polar-format regridding and focus-plane options."""

    focus_plane: Literal["ground-plane", "slant-plane"] = "ground-plane"
    bounding_box: Literal["inscribed", "circumscribed"] = "circumscribed"
    interpolation: Literal["linear"] = "linear"

    def __post_init__(self):
        if self.focus_plane not in {"ground-plane", "slant-plane"}:
            raise ValueError("focus_plane must be ground-plane or slant-plane")
        if self.bounding_box not in {"inscribed", "circumscribed"}:
            raise ValueError("bounding_box must be inscribed or circumscribed")
        if self.interpolation != "linear":
            raise ValueError("only linear PFA interpolation is currently available")


@dataclass(frozen=True)
class RangeDoppler:
    options: RDAOptions = field(default_factory=RDAOptions)


@dataclass(frozen=True)
class PolarFormat:
    options: PFAOptions = field(default_factory=PFAOptions)


def _image_frame(collection, origin_m, *, ground_plane: bool, name: str):
    """Build image range/cross-range/normal basis vectors in world coordinates."""

    cross_axis = np.array(collection.trajectory.velocity_mps, dtype=float, copy=True)
    cross_axis /= np.linalg.norm(cross_axis)
    if ground_plane:
        platform_to_origin = (
            np.asarray(origin_m, dtype=float)
            - np.asarray(collection.trajectory.midpoint_m, dtype=float)
        )
        platform_to_origin[2] = 0.0
        range_axis = platform_to_origin / np.linalg.norm(platform_to_origin)
    else:
        range_axis = (
            np.asarray(origin_m, dtype=float)
            - np.asarray(collection.trajectory.midpoint_m, dtype=float)
        )
        range_axis /= np.linalg.norm(range_axis)
    cross_axis = cross_axis - np.dot(cross_axis, range_axis) * range_axis
    cross_axis /= np.linalg.norm(cross_axis)
    normal_axis = np.cross(range_axis, cross_axis)
    normal_axis /= np.linalg.norm(normal_axis)
    return CoordinateFrame(
        name=name,
        origin_m=origin_m,
        axes=np.vstack((range_axis, cross_axis, normal_axis)),
    )


def _processed_signal_units(input_units: str) -> str:
    if input_units.startswith("sqrt(W)"):
        return "sqrt(W) with uncalibrated processing gain"
    return "normalized complex amplitude with uncalibrated processing gain"


def focus_rda(
    raw: RawData | NormalizedRawData,
    *,
    options: RDAOptions | None = None,
) -> SLC:
    """Focus typed raw LFM data with the broadside range-Doppler algorithm."""

    if not isinstance(raw, (RawData, NormalizedRawData)):
        raise ProductTypeError("focus_rda requires RawData or NormalizedRawData")
    options = RDAOptions() if options is None else options
    radar = raw.collection.to_radar_params(noise=False)
    data = jnp.asarray(raw.data)
    if options.window is not None:
        window = jnp.asarray(options.window)
        if window.shape != (data.shape[1],):
            raise ValueError("RDA window length must match the pulse dimension")
        data = data * window[None, :]

    compressed = pulse_compression(data, radar)
    doppler_centroid_hz = 0.0
    if options.remove_doppler_centroid:
        compressed, doppler_centroid_hz = remove_dc(compressed, radar)
    if options.range_migration == "quadratic":
        corrected = range_curve_correction_filter(compressed, radar)
    else:
        corrected = compressed
    if options.radial_velocity_mps is not None:
        corrected = range_walk_filter(
            corrected, options.radial_velocity_mps, radar
        )
    ka_hz_per_s = (
        2.0
        * radar.platform_speed_mps**2
        / (radar.center_wavelength_m * radar.range_grp_m)
    )
    _, image = azimuth_matched_filter(corrected, ka_hz_per_s, radar)
    range_axis_m = np.asarray(radar.t_fast) * c / 2.0 - radar.range_grp_m
    cross_axis_m = np.asarray(radar.t_slow) * radar.platform_speed_mps
    return SLC(
        data=image,
        range_axis_m=range_axis_m,
        cross_range_axis_m=cross_axis_m,
        collection=raw.collection,
        coordinate_frame=_image_frame(
            raw.collection,
            raw.collection.scene_center_m,
            ground_plane=False,
            name="scene-local slant-range/cross-range",
        ),
        signal_units=_processed_signal_units(raw.signal_units),
        metadata={
            "formation_algorithm": "range-doppler",
            "doppler_centroid_hz": doppler_centroid_hz,
            "azimuth_chirp_rate_hz_per_s": ka_hz_per_s,
            "range_migration": options.range_migration,
            "radial_velocity_mps": options.radial_velocity_mps,
            "source_product": type(raw).__name__,
            "input_signal_units": raw.signal_units,
            "amplitude_calibration": "uncalibrated processor output",
            "range_matched_filter_normalization": "unnormalized",
            "azimuth_fft_normalization": "backward",
        },
    )


def focus_pfa(
    history: FrequencyHistory,
    *,
    options: PFAOptions | None = None,
) -> SLC:
    """Focus typed spatial-frequency history with the polar-format algorithm."""

    if not isinstance(history, FrequencyHistory):
        raise ProductTypeError("focus_pfa requires FrequencyHistory")
    options = PFAOptions() if options is None else options
    frequency_hz = np.asarray(history.frequency_hz)
    if frequency_hz.size < 2 or not np.allclose(
        np.diff(frequency_hz), np.diff(frequency_hz)[0], rtol=1e-8, atol=1e-6
    ):
        raise ValueError("PFA currently requires a uniform frequency axis")
    radar = history.collection.to_radar_params(noise=False)
    platform_local = (
        history.collection.platform_positions_m
        - np.asarray(history.collection.scene_center_m)[:, None]
    )
    reference_local = (
        np.asarray(history.reference_point_m)
        - np.asarray(history.collection.scene_center_m)
    )
    result = pfa(
        history.data,
        radar,
        freq_start_hz=float(frequency_hz[0]),
        freq_step_hz=float(frequency_hz[1] - frequency_hz[0]),
        position_sar_m=platform_local,
        position_aimpt_m=reference_local,
        bounding_box=options.bounding_box,
        focus_plane=options.focus_plane,
        apply_mocomp=history.phase_reference == "absolute",
        input_phase_reference=history.phase_reference,
        return_dict=True,
    )
    range_axis = (
        result["grange_axis_m"]
        if options.focus_plane == "ground-plane"
        else result["range_axis_m"]
    )
    return SLC(
        data=result["image_slc"],
        range_axis_m=range_axis,
        cross_range_axis_m=result["cross_axis_m"],
        collection=history.collection,
        coordinate_frame=_image_frame(
            history.collection,
            history.reference_point_m,
            ground_plane=options.focus_plane == "ground-plane",
            name=f"scene-local {options.focus_plane}",
        ),
        signal_units=_processed_signal_units(history.signal_units),
        metadata={
            "formation_algorithm": "polar-format",
            "focus_plane": options.focus_plane,
            "bounding_box": options.bounding_box,
            "interpolation": options.interpolation,
            "slant_range_axis_m": result["range_axis_m"],
            "k_range_cycpm": result["k_range_cycpm"],
            "k_cross_cycpm": result["k_cross_cycpm"],
            "source_phase_reference": history.phase_reference,
            "input_signal_units": history.signal_units,
            "amplitude_calibration": "uncalibrated processor output",
            "pfa_ifft_normalization": "backward",
        },
    )


def focus(product, *, algorithm):
    """Dispatch typed image formation using an explicit algorithm object."""

    if isinstance(algorithm, RangeDoppler):
        return focus_rda(product, options=algorithm.options)
    if isinstance(algorithm, PolarFormat):
        return focus_pfa(product, options=algorithm.options)
    raise ProductTypeError("algorithm must be RangeDoppler or PolarFormat")
