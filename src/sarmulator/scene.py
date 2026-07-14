"""Typed point, scatterer, and mesh scenes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

from .errors import GeometryError
from .geometry import (
    Mesh,
    ScattererCloud,
    ScattererMetadata,
    load_obj,
    sample_scatterers,
)
from .models import TargetParams


def _positions(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 1:
        raise GeometryError(f"{name} must have shape (N, 3) with N >= 1")
    if not np.isfinite(array).all():
        raise GeometryError(f"{name} must contain finite values")
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def _per_scatterer(value, count: int, name: str, default: float = 0.0) -> np.ndarray:
    if value is None:
        array = np.full(count, default, dtype=float)
    else:
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = np.full(count, float(array), dtype=float)
    if array.shape != (count,) or not np.isfinite(array).all():
        raise GeometryError(f"{name} must be scalar or have shape ({count},)")
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


def _motion(value, count: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape == (3,):
        array = np.repeat(array[None, :], count, axis=0)
    if array.shape != (count, 3) or not np.isfinite(array).all():
        raise GeometryError(f"{name} must be a 3-vector or have shape ({count}, 3)")
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@runtime_checkable
class Scene(Protocol):
    """Protocol accepted by the public simulation functions."""

    @property
    def count(self) -> int: ...

    @property
    def positions_m(self) -> np.ndarray: ...

    @property
    def velocities_mps(self) -> np.ndarray: ...

    @property
    def accelerations_mps2(self) -> np.ndarray: ...

    def to_target_params(self, collection) -> TargetParams: ...


@dataclass(frozen=True)
class PointTargetScene:
    """One or more point targets expressed in the collection's world frame."""

    positions_m: np.ndarray
    rcs_dbsm: np.ndarray | float = 0.0
    velocities_mps: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accelerations_mps2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    phase_rad: np.ndarray | float | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        positions = _positions(self.positions_m, "positions_m")
        count = positions.shape[0]
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "rcs_dbsm", _per_scatterer(self.rcs_dbsm, count, "rcs_dbsm"))
        object.__setattr__(
            self,
            "velocities_mps",
            _motion(self.velocities_mps, count, "velocities_mps"),
        )
        object.__setattr__(
            self,
            "accelerations_mps2",
            _motion(self.accelerations_mps2, count, "accelerations_mps2"),
        )
        phase = (
            None
            if self.phase_rad is None
            else _per_scatterer(self.phase_rad, count, "phase_rad")
        )
        object.__setattr__(self, "phase_rad", phase)
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    @property
    def count(self) -> int:
        return self.positions_m.shape[0]

    def to_target_params(self, collection) -> TargetParams:
        local_positions = self.positions_m - np.asarray(collection.scene_center_m)[None, :]
        return TargetParams(
            positions_m=jnp.asarray(local_positions.T),
            velocities_mps=jnp.asarray(self.velocities_mps.T),
            accelerations_mps2=jnp.asarray(self.accelerations_mps2.T),
            rcs_dbsm=jnp.asarray(self.rcs_dbsm),
            phase_rad=None if self.phase_rad is None else jnp.asarray(self.phase_rad),
        )


@dataclass(frozen=True)
class ScattererScene(PointTargetScene):
    """Point-target scene with geometric metadata for scattering models."""

    metadata: ScattererMetadata | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.metadata is not None and self.metadata.kind.size != self.count:
            raise GeometryError("scatterer metadata count must match positions")

    @classmethod
    def from_cloud(
        cls,
        cloud: ScattererCloud,
        *,
        rcs_dbsm=0.0,
        velocity_mps=(0.0, 0.0, 0.0),
        acceleration_mps2=(0.0, 0.0, 0.0),
        phase_rad=None,
        provenance: Mapping[str, Any] | None = None,
    ) -> "ScattererScene":
        return cls(
            positions_m=cloud.positions_m,
            rcs_dbsm=rcs_dbsm,
            velocities_mps=np.asarray(velocity_mps),
            accelerations_mps2=np.asarray(acceleration_mps2),
            phase_rad=phase_rad,
            provenance={} if provenance is None else provenance,
            metadata=cloud.metadata,
        )

    @property
    def cloud(self) -> ScattererCloud:
        if self.metadata is None:
            raise GeometryError("scatterer scene has no geometric metadata")
        return ScattererCloud(self.positions_m, self.metadata)


@dataclass(frozen=True)
class MeshScene:
    """Source mesh plus an optional sampled scatterer representation."""

    mesh: Mesh
    scatterers: ScattererScene | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    @classmethod
    def from_obj(
        cls,
        path: str | Path,
        *,
        scale_to_m: float = 1.0,
        rotation_matrix=None,
        translation_m=(0.0, 0.0, 0.0),
        center: bool = False,
    ) -> "MeshScene":
        path = Path(path).expanduser()
        mesh = load_obj(
            path,
            scale_to_m=scale_to_m,
            rotation_matrix=rotation_matrix,
            translation_m=translation_m,
            center=center,
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = {
            "source_path": str(path.resolve()),
            "source_sha256": digest,
            "scale_to_m": float(scale_to_m),
            "rotation_matrix": (
                None
                if rotation_matrix is None
                else tuple(
                    tuple(float(item) for item in row)
                    for row in np.asarray(rotation_matrix)
                )
            ),
            "translation_m": tuple(float(item) for item in translation_m),
            "centered": bool(center),
            "face_normal_convention": "triangle winding",
        }
        return cls(mesh, provenance=provenance)

    @property
    def count(self) -> int:
        return 0 if self.scatterers is None else self.scatterers.count

    @property
    def positions_m(self) -> np.ndarray:
        return self._require_scatterers().positions_m

    @property
    def velocities_mps(self) -> np.ndarray:
        return self._require_scatterers().velocities_mps

    @property
    def accelerations_mps2(self) -> np.ndarray:
        return self._require_scatterers().accelerations_mps2

    def _require_scatterers(self) -> ScattererScene:
        if self.scatterers is None:
            raise GeometryError("mesh scene must be sampled before simulation")
        return self.scatterers

    def sample(
        self,
        count: int,
        *,
        surface_fraction: float = 1.0,
        edge_fraction: float = 0.0,
        corner_fraction: float = 0.0,
        hard_edge_angle_deg: float = 30.0,
        seed: int | None = 0,
        jitter_std_m: float = 0.0,
        rcs_dbsm=0.0,
        velocity_mps=(0.0, 0.0, 0.0),
        acceleration_mps2=(0.0, 0.0, 0.0),
        phase_rad=None,
    ) -> "MeshScene":
        cloud = sample_scatterers(
            self.mesh,
            count,
            surface_fraction=surface_fraction,
            edge_fraction=edge_fraction,
            corner_fraction=corner_fraction,
            hard_edge_angle_deg=hard_edge_angle_deg,
            seed=seed,
            jitter_std_m=jitter_std_m,
        )
        sampling = {
            **self.provenance,
            "sample_count": count,
            "surface_fraction": surface_fraction,
            "edge_fraction": edge_fraction,
            "corner_fraction": corner_fraction,
            "hard_edge_angle_deg": hard_edge_angle_deg,
            "seed": seed,
            "jitter_std_m": jitter_std_m,
        }
        scatterers = ScattererScene.from_cloud(
            cloud,
            rcs_dbsm=rcs_dbsm,
            velocity_mps=velocity_mps,
            acceleration_mps2=acceleration_mps2,
            phase_rad=phase_rad,
            provenance=sampling,
        )
        return MeshScene(self.mesh, scatterers, sampling)

    def to_target_params(self, collection) -> TargetParams:
        return self._require_scatterers().to_target_params(collection)
