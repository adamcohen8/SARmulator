"""Pluggable scattering and visibility models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

from .errors import GeometryError
from .experimental.rcs import RCSModelParams, compute_scatterer_rcs
from .scene import MeshScene, ScattererScene, Scene
from .visibility import MeshBVH


@dataclass(frozen=True)
class ScattererResponse:
    """Per-scatterer, per-pulse response at the simulator boundary."""

    rcs_linear_m2: jnp.ndarray
    visibility: jnp.ndarray | None = None

    def __post_init__(self):
        rcs = jnp.asarray(self.rcs_linear_m2)
        if rcs.ndim != 2 or not np.isfinite(np.asarray(rcs)).all():
            raise GeometryError("rcs_linear_m2 must be a finite [scatterer, pulse] matrix")
        if np.any(np.asarray(rcs) < 0.0):
            raise GeometryError("rcs_linear_m2 must be nonnegative")
        object.__setattr__(self, "rcs_linear_m2", rcs)
        if self.visibility is not None:
            visibility = jnp.asarray(self.visibility, dtype=bool)
            if visibility.shape != rcs.shape:
                raise GeometryError("response visibility must match RCS shape")
            object.__setattr__(self, "visibility", visibility)


@runtime_checkable
class ScatteringModel(Protocol):
    def evaluate(self, scene: Scene, collection) -> ScattererResponse: ...


@runtime_checkable
class VisibilityModel(Protocol):
    def evaluate(self, scene: Scene, collection) -> jnp.ndarray: ...


@dataclass(frozen=True)
class PointTargetRCS:
    """Use the dBsm values stored on the point/scatterer scene."""

    def evaluate(self, scene: Scene, collection) -> ScattererResponse:
        if not hasattr(scene, "rcs_dbsm"):
            if isinstance(scene, MeshScene):
                target_scene = scene._require_scatterers()
            else:
                raise GeometryError("scene does not expose point-target RCS")
        else:
            target_scene = scene
        linear = 10.0 ** (np.asarray(target_scene.rcs_dbsm) / 10.0)
        matrix = np.repeat(linear[:, None], collection.slow_time_s.size, axis=1)
        return ScattererResponse(jnp.asarray(matrix))


@dataclass(frozen=True)
class ConstantRCS:
    """Assign the same RCS to every scatterer and pulse."""

    rcs_dbsm: float = 0.0

    def evaluate(self, scene: Scene, collection) -> ScattererResponse:
        if not np.isfinite(self.rcs_dbsm):
            raise GeometryError("rcs_dbsm must be finite")
        value = 10.0 ** (self.rcs_dbsm / 10.0)
        return ScattererResponse(
            jnp.full((scene.count, collection.slow_time_s.size), value)
        )


@dataclass(frozen=True)
class PrecomputedScattering:
    response: ScattererResponse

    def evaluate(self, scene: Scene, collection) -> ScattererResponse:
        expected = (scene.count, collection.slow_time_s.size)
        if self.response.rcs_linear_m2.shape != expected:
            raise GeometryError(f"precomputed scattering response must have shape {expected}")
        return self.response


@dataclass(frozen=True)
class GeometricRCS:
    """Experimental geometry-driven co-polar scattering-center model."""

    polarization: str = "HH"
    params: RCSModelParams = RCSModelParams()

    def evaluate(self, scene: Scene, collection) -> ScattererResponse:
        scatterers = scene._require_scatterers() if isinstance(scene, MeshScene) else scene
        if not isinstance(scatterers, ScattererScene) or scatterers.metadata is None:
            raise GeometryError("GeometricRCS requires a sampled geometric scene")
        sensors = collection.platform_positions_m.T
        rcs = compute_scatterer_rcs(
            scatterers.cloud,
            sensors,
            collection.radar.waveform.center_frequency_hz,
            polarization=self.polarization,
            params=self.params,
        )
        return ScattererResponse(rcs)


@dataclass(frozen=True)
class NoOcclusion:
    def evaluate(self, scene: Scene, collection) -> jnp.ndarray:
        return jnp.ones((scene.count, collection.slow_time_s.size), dtype=bool)


@dataclass(frozen=True)
class PrecomputedVisibility:
    mask: jnp.ndarray

    def evaluate(self, scene: Scene, collection) -> jnp.ndarray:
        mask = jnp.asarray(self.mask, dtype=bool)
        expected = (scene.count, collection.slow_time_s.size)
        if mask.shape != expected:
            raise GeometryError(f"precomputed visibility mask must have shape {expected}")
        return mask


@dataclass(frozen=True)
class BVHVisibility:
    """Binary line-of-sight visibility against a stationary source mesh."""

    leaf_size: int = 8
    endpoint_pullback_m: float | None = None

    def __post_init__(self):
        if not isinstance(self.leaf_size, int) or self.leaf_size <= 0:
            raise GeometryError("leaf_size must be a positive integer")
        if self.endpoint_pullback_m is not None and (
            not np.isfinite(self.endpoint_pullback_m)
            or self.endpoint_pullback_m < 0.0
        ):
            raise GeometryError(
                "endpoint_pullback_m must be finite and nonnegative or None"
            )

    def evaluate(self, scene: Scene, collection) -> jnp.ndarray:
        if not isinstance(scene, MeshScene):
            raise GeometryError("BVHVisibility requires a MeshScene")
        scatterers = scene._require_scatterers()
        if not np.allclose(scatterers.velocities_mps, 0.0) or not np.allclose(
            scatterers.accelerations_mps2, 0.0
        ):
            raise GeometryError(
                "BVHVisibility supports stationary mesh scenes; use a precomputed mask"
            )
        bvh = MeshBVH(scene.mesh, leaf_size=self.leaf_size)
        sensors = collection.platform_positions_m.T
        mask = np.empty((scene.count, sensors.shape[0]), dtype=bool)
        for pulse, sensor in enumerate(sensors):
            mask[:, pulse] = bvh.visible_mask(
                sensor,
                scatterers.positions_m,
                endpoint_pullback_m=self.endpoint_pullback_m,
            )
        return jnp.asarray(mask)
