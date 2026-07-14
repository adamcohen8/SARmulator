"""Experimental geometry-driven radar cross-section approximations.

This module provides dimensionally consistent, aspect-dependent heuristics for
research and visualization. It is not an electromagnetic solver and should not
be treated as validated signature prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np

from ..constants import c
from ..geometry import ScattererCloud, ScattererKind

Polarization = Literal["HH", "VV", "HV", "VH"]


@dataclass(frozen=True)
class RCSModelParams:
    """Tuning parameters for the experimental geometric RCS model."""

    facet_scale: float = 1.0
    facet_exponent: float = 3.0
    edge_scale: float = 0.25
    edge_exponent: float = 2.0
    corner_scale: float = 1.0
    corner_exponent: float = 4.0
    sigma_floor_m2: float = 1e-12
    two_sided_facets: bool = False

    def __post_init__(self):
        values = (
            self.facet_scale,
            self.facet_exponent,
            self.edge_scale,
            self.edge_exponent,
            self.corner_scale,
            self.corner_exponent,
            self.sigma_floor_m2,
        )
        if not np.isfinite(values).all() or np.any(np.asarray(values) < 0.0):
            raise ValueError("RCS model parameters must be finite and nonnegative")


_POLARIZATION_FACTORS = {
    "HH": (1.0, 1.0, 1.0),
    "VV": (1.0, 1.0, 1.0),
    # The simple geometric model has no depolarizing mechanism. Returning the
    # configured floor is more honest than inventing cross-polar coefficients.
    "HV": (0.0, 0.0, 0.0),
    "VH": (0.0, 0.0, 0.0),
}


def compute_scatterer_rcs(
    cloud: ScattererCloud,
    sensor_positions_m,
    center_frequency_hz: float,
    *,
    polarization: Polarization = "HH",
    params: RCSModelParams | None = None,
) -> jnp.ndarray:
    """Return linear RCS in square meters with shape ``(scatterers, pulses)``."""

    if params is None:
        params = RCSModelParams()
    if polarization not in _POLARIZATION_FACTORS:
        raise ValueError(f"unsupported polarization {polarization!r}")
    if not np.isfinite(center_frequency_hz) or center_frequency_hz <= 0.0:
        raise ValueError("center_frequency_hz must be positive and finite")

    sensors = jnp.asarray(sensor_positions_m)
    if sensors.ndim != 2 or sensors.shape[1] != 3:
        raise ValueError("sensor_positions_m must have shape (N, 3)")

    positions = jnp.asarray(cloud.positions_m)
    metadata = cloud.metadata
    line_of_sight = sensors[:, None, :] - positions[None, :, :]
    line_of_sight = line_of_sight / jnp.maximum(
        jnp.linalg.norm(line_of_sight, axis=2, keepdims=True), 1e-15
    )
    wavelength_m = c / center_frequency_hz
    facet_pol, edge_pol, corner_pol = _POLARIZATION_FACTORS[polarization]

    normals = jnp.asarray(metadata.surface_normal)[None, :, :]
    normal_projection = jnp.sum(normals * line_of_sight, axis=2)
    if params.two_sided_facets:
        cosine_incidence = jnp.clip(jnp.abs(normal_projection), 0.0, 1.0)
    else:
        cosine_incidence = jnp.clip(normal_projection, 0.0, 1.0)
    area = jnp.asarray(metadata.area_m2)[None, :]
    facet_sigma = (
        params.facet_scale
        * (4.0 * jnp.pi * area**2 / wavelength_m**2)
        * cosine_incidence**params.facet_exponent
        * facet_pol
    )

    edge_direction = jnp.asarray(metadata.edge_direction)[None, :, :]
    edge_dot = jnp.sum(edge_direction * line_of_sight, axis=2)
    broadside = jnp.sqrt(jnp.clip(1.0 - edge_dot**2, 0.0, 1.0))
    wedge_gain = jnp.sin(
        0.5 * jnp.asarray(metadata.wedge_angle_rad)[None, :]
    ) ** 2
    edge_length = jnp.asarray(metadata.edge_length_m)[None, :]
    edge_sigma = (
        params.edge_scale
        * edge_length**2
        * broadside**params.edge_exponent
        * wedge_gain
        * edge_pol
    )

    bisector = jnp.asarray(metadata.corner_bisector)[None, :, :]
    bisector_norm = jnp.linalg.norm(bisector, axis=2, keepdims=True)
    unit_bisector = jnp.where(
        bisector_norm > 0.0, bisector / jnp.maximum(bisector_norm, 1e-15), bisector
    )
    corner_cosine = jnp.clip(
        jnp.sum(unit_bisector * line_of_sight, axis=2), 0.0, 1.0
    )
    corner_gate = jnp.where(
        bisector_norm[..., 0] > 0.0,
        corner_cosine**params.corner_exponent,
        1.0,
    )
    corner_size = jnp.asarray(metadata.corner_size_m)[None, :]
    corner_sigma = (
        params.corner_scale
        * corner_size**4
        / wavelength_m**2
        * corner_gate
        * corner_pol
    )

    kind = jnp.asarray(metadata.kind)[None, :]
    sigma = jnp.where(
        kind == ScattererKind.SURFACE,
        facet_sigma,
        jnp.where(kind == ScattererKind.EDGE, edge_sigma, corner_sigma),
    )
    return jnp.maximum(sigma, params.sigma_floor_m2).T


def rcs_linear_to_dbsm(rcs_linear_m2) -> jnp.ndarray:
    """Convert positive linear RCS values in square meters to dBsm."""

    values = jnp.asarray(rcs_linear_m2, dtype=float)
    return 10.0 * jnp.log10(jnp.maximum(values, jnp.finfo(values.dtype).tiny))
