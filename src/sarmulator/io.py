"""Public OBJ and native typed-product I/O."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .errors import ProductTypeError
from .geometry import load_obj
from .products import (
    SLC,
    CoordinateFrame,
    DerampedData,
    FrequencyHistory,
    NormalizedRawData,
    RangeCompressedData,
    RangeDopplerData,
    RawData,
)
from .scene import MeshScene

_PRODUCT_TYPES = {
    item.__name__: item
    for item in (
        NormalizedRawData,
        RawData,
        RangeCompressedData,
        FrequencyHistory,
        DerampedData,
        RangeDopplerData,
        SLC,
    )
}

_NATIVE_FORMAT = "sarmulator-native-product"
_NATIVE_VERSION = 2


def _float_token(value):
    return None if value is None else float(value).hex()


def _vector_token(value):
    return [_float_token(item) for item in np.asarray(value, dtype=float).reshape(-1)]


def _collection_description(collection):
    from .config import Collection

    if not isinstance(collection, Collection):
        raise ProductTypeError("collection must be a Collection")
    waveform = collection.radar.waveform
    antenna = collection.radar.antenna
    receiver = collection.radar.receiver
    trajectory = collection.trajectory
    return {
        "waveform": {
            "center_frequency_hz": _float_token(waveform.center_frequency_hz),
            "bandwidth_hz": _float_token(waveform.bandwidth_hz),
            "pulse_duration_s": _float_token(waveform.pulse_duration_s),
            "sample_rate_hz": _float_token(waveform.sample_rate_hz),
        },
        "antenna": {
            "pattern": antenna.pattern,
            "azimuth_beamwidth_rad": _float_token(antenna.azimuth_beamwidth_rad),
            "elevation_beamwidth_rad": _float_token(
                antenna.elevation_beamwidth_rad
            ),
            "transmit_gain_db": _float_token(antenna.transmit_gain_db),
            "receive_gain_db": _float_token(antenna.receive_gain_db),
        },
        "receiver": {
            "system_temperature_k": _float_token(receiver.system_temperature_k),
            "noise_figure_db": _float_token(receiver.noise_figure_db),
            "noise_bandwidth_hz": _float_token(
                collection.radar.noise_bandwidth_hz
            ),
        },
        "transmit_power_w": _float_token(collection.radar.transmit_power_w),
        "trajectory": {
            "midpoint_m": _vector_token(trajectory.midpoint_m),
            "velocity_mps": _vector_token(trajectory.velocity_mps),
            "pulse_count": int(collection.slow_time_s.size),
        },
        "prf_hz": _float_token(collection.prf_hz),
        "scene_center_m": _vector_token(collection.scene_center_m),
        "ground_range_swath_m": _float_token(collection.ground_range_swath_m),
        "mode": collection.mode,
    }


def _collection_fingerprint(collection):
    description = _collection_description(collection)
    encoded = json.dumps(
        description, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), description


def _json_safe(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "shape"):
        return np.asarray(value).tolist()
    return repr(value)


def save_product(path: str | Path, product) -> Path:
    """Save a typed product to a non-pickle compressed NumPy container.

    A canonical collection description and fingerprint are stored for physical
    compatibility validation. Pass an equivalent `Collection` back to
    :func:`load_product`.
    """

    product_type = type(product).__name__
    if product_type not in _PRODUCT_TYPES:
        raise ProductTypeError("save_product requires a public typed SAR product")
    fingerprint, collection_description = _collection_fingerprint(product.collection)
    arrays = {"data": np.asarray(product.data)}
    manifest = {
        "format": _NATIVE_FORMAT,
        "version": _NATIVE_VERSION,
        "product_type": product_type,
        "signal_units": product.signal_units,
        "metadata": _json_safe(product.metadata),
        "collection_fingerprint": fingerprint,
        "collection": collection_description,
    }
    if isinstance(product, (NormalizedRawData, RawData)):
        arrays.update(
            fast_time_s=np.asarray(product.fast_time_s),
            slow_time_s=np.asarray(product.slow_time_s),
        )
    elif isinstance(product, RangeCompressedData):
        arrays.update(
            range_m=np.asarray(product.range_m),
            slow_time_s=np.asarray(product.slow_time_s),
        )
    elif isinstance(product, FrequencyHistory):
        arrays.update(
            frequency_hz=np.asarray(product.frequency_hz),
            slow_time_s=np.asarray(product.slow_time_s),
            reference_point_m=np.asarray(product.reference_point_m),
        )
        manifest["phase_reference"] = product.phase_reference
    elif isinstance(product, DerampedData):
        arrays.update(
            dechirped_time_data=np.asarray(product.dechirped_time_data),
            fast_time_s=np.asarray(product.fast_time_s),
            beat_frequency_hz=np.asarray(product.beat_frequency_hz),
            range_m=np.asarray(product.range_m),
            slow_time_s=np.asarray(product.slow_time_s),
        )
        manifest.update(
            reference_range_m=product.reference_range_m,
            domain=product.domain,
            fft_normalization=product.fft_normalization,
        )
    elif isinstance(product, RangeDopplerData):
        arrays.update(
            range_axis_m=np.asarray(product.range_axis_m),
            doppler_axis_hz=np.asarray(product.doppler_axis_hz),
        )
    elif isinstance(product, SLC):
        arrays.update(
            range_axis_m=np.asarray(product.range_axis_m),
            cross_range_axis_m=np.asarray(product.cross_range_axis_m),
            frame_origin_m=np.asarray(product.coordinate_frame.origin_m),
            frame_axes=np.asarray(product.coordinate_frame.axes),
        )
        manifest["frame_name"] = product.coordinate_frame.name
    destination = Path(path)
    if destination.suffix != ".npz":
        destination = destination.with_suffix(".npz")
    np.savez_compressed(destination, manifest=json.dumps(manifest), **arrays)
    return destination


def load_product(path: str | Path, *, collection):
    """Load a native typed product and attach a compatible collection."""

    with np.load(Path(path), allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
        if manifest.get("format") != _NATIVE_FORMAT:
            raise ProductTypeError("file is not a SARmulator native product")
        if manifest.get("version") != _NATIVE_VERSION:
            raise ProductTypeError(
                "unsupported native product version "
                f"{manifest.get('version')!r}; expected {_NATIVE_VERSION}"
            )
        actual_fingerprint, _ = _collection_fingerprint(collection)
        if manifest.get("collection_fingerprint") != actual_fingerprint:
            raise ProductTypeError(
                "supplied collection is incompatible with the product manifest"
            )
        product_type = manifest.get("product_type")
        common = dict(
            data=archive["data"],
            collection=collection,
            signal_units=manifest["signal_units"],
            metadata=manifest.get("metadata", {}),
        )
        if product_type == "NormalizedRawData":
            return NormalizedRawData(
                fast_time_s=archive["fast_time_s"],
                slow_time_s=archive["slow_time_s"],
                **common,
            )
        if product_type == "RawData":
            return RawData(
                fast_time_s=archive["fast_time_s"],
                slow_time_s=archive["slow_time_s"],
                **common,
            )
        if product_type == "RangeCompressedData":
            return RangeCompressedData(
                range_m=archive["range_m"],
                slow_time_s=archive["slow_time_s"],
                **common,
            )
        if product_type == "FrequencyHistory":
            return FrequencyHistory(
                frequency_hz=archive["frequency_hz"],
                slow_time_s=archive["slow_time_s"],
                reference_point_m=archive["reference_point_m"],
                phase_reference=manifest["phase_reference"],
                **common,
            )
        if product_type == "DerampedData":
            return DerampedData(
                dechirped_time_data=archive["dechirped_time_data"],
                fast_time_s=archive["fast_time_s"],
                beat_frequency_hz=archive["beat_frequency_hz"],
                range_m=archive["range_m"],
                slow_time_s=archive["slow_time_s"],
                reference_range_m=manifest["reference_range_m"],
                domain=manifest["domain"],
                fft_normalization=manifest["fft_normalization"],
                **common,
            )
        if product_type == "RangeDopplerData":
            return RangeDopplerData(
                range_axis_m=archive["range_axis_m"],
                doppler_axis_hz=archive["doppler_axis_hz"],
                **common,
            )
        if product_type == "SLC":
            return SLC(
                range_axis_m=archive["range_axis_m"],
                cross_range_axis_m=archive["cross_range_axis_m"],
                coordinate_frame=CoordinateFrame(
                    manifest["frame_name"],
                    archive["frame_origin_m"],
                    archive["frame_axes"],
                ),
                **common,
            )
    raise ProductTypeError(f"unsupported native product type {product_type!r}")


__all__ = [
    "load_obj",
    "MeshScene",
    "save_product",
    "load_product",
]
