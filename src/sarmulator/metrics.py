"""Typed SAR image-quality and SNR measurements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import ProductTypeError
from .products import SLC
from .utils import (
    IRW,
    ISLR,
    PSLR,
    calc_snr_instantaneous,
    calc_snr_sar,
    calc_snr_single,
)


@dataclass(frozen=True)
class ImpulseResponseAxisMetrics:
    irw_m: float
    pslr_db: float
    islr_db: float


@dataclass(frozen=True)
class ImpulseResponseMetrics:
    range: ImpulseResponseAxisMetrics
    cross_range: ImpulseResponseAxisMetrics
    peak_index: tuple[int, int]
    peak_coordinate_m: tuple[float, float]


def measure_impulse_response(
    slc: SLC,
    target_position_m: tuple[float, float] | None = None,
) -> ImpulseResponseMetrics:
    """Measure 1-D range and cross-range impulse-response cuts.

    Without ``target_position_m``, metrics operate on the dominant point
    response. When a target coordinate is supplied, the strongest response in
    its immediate 3 x 3 neighborhood is selected, allowing non-dominant targets
    in multi-target images to be measured independently.
    """

    if not isinstance(slc, SLC):
        raise ProductTypeError("measure_impulse_response requires an SLC product")
    image = np.asarray(slc.data)
    range_axis = np.asarray(slc.range_axis_m)
    cross_axis = np.asarray(slc.cross_range_axis_m)
    if target_position_m is None:
        peak = np.unravel_index(np.abs(image).argmax(), image.shape)
    else:
        expected = (
            int(np.argmin(np.abs(range_axis - target_position_m[0]))),
            int(np.argmin(np.abs(cross_axis - target_position_m[1]))),
        )
        row_slice = slice(max(0, expected[0] - 1), min(image.shape[0], expected[0] + 2))
        column_slice = slice(
            max(0, expected[1] - 1), min(image.shape[1], expected[1] + 2)
        )
        local_peak = np.unravel_index(
            np.abs(image[row_slice, column_slice]).argmax(),
            image[row_slice, column_slice].shape,
        )
        peak = (
            local_peak[0] + (row_slice.start or 0),
            local_peak[1] + (column_slice.start or 0),
        )
    irw_range, irw_cross = IRW(
        image,
        range_axis_m=range_axis,
        cross_range_axis_m=cross_axis,
        peak_index=peak,
    )
    pslr_range, pslr_cross = PSLR(image, peak_index=peak)
    islr_range, islr_cross = ISLR(image, peak_index=peak)
    return ImpulseResponseMetrics(
        range=ImpulseResponseAxisMetrics(irw_range, pslr_range, islr_range),
        cross_range=ImpulseResponseAxisMetrics(irw_cross, pslr_cross, islr_cross),
        peak_index=(int(peak[0]), int(peak[1])),
        peak_coordinate_m=(
            float(range_axis[peak[0]]),
            float(cross_axis[peak[1]]),
        ),
    )


def _legacy_target(collection, scene):
    return collection.to_radar_params(noise=False), scene.to_target_params(collection)


def estimate_instantaneous_snr(collection, scene) -> float:
    radar, target = _legacy_target(collection, scene)
    return calc_snr_instantaneous(radar, target)


def estimate_matched_filter_snr(collection, scene) -> float:
    radar, target = _legacy_target(collection, scene)
    return calc_snr_single(radar, target)


def estimate_coherent_aperture_snr(collection, scene) -> float:
    radar, target = _legacy_target(collection, scene)
    return calc_snr_sar(radar, target)
