"""Mesh loading and deterministic scattering-center generation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Iterable

import jax.numpy as jnp
import numpy as np

from .models import TargetParams


class ScattererKind(IntEnum):
    """Geometric mechanism associated with a scattering center."""

    SURFACE = 0
    EDGE = 1
    CORNER = 2


def _readonly_array(value, *, dtype, ndim: int, trailing_shape: tuple[int, ...], name: str):
    array = np.asarray(value, dtype=dtype)
    if array.ndim != ndim or array.shape[-len(trailing_shape) :] != trailing_shape:
        expected = " x ".join(("N", *(str(item) for item in trailing_shape)))
        raise ValueError(f"{name} must have shape ({expected})")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class Mesh:
    """Triangular mesh expressed in meters."""

    vertices_m: np.ndarray
    faces: np.ndarray
    source_path: str | None = None

    def __post_init__(self):
        vertices = _readonly_array(
            self.vertices_m,
            dtype=float,
            ndim=2,
            trailing_shape=(3,),
            name="vertices_m",
        )
        faces = np.asarray(self.faces)
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (N, 3)")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("faces must contain integer vertex indices")
        faces = np.array(faces, dtype=np.int64, copy=True)
        if vertices.shape[0] == 0 or faces.shape[0] == 0:
            raise ValueError("mesh must contain vertices and faces")
        if faces.min() < 0 or faces.max() >= vertices.shape[0]:
            raise ValueError("faces contain an out-of-range vertex index")
        if np.any(
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 0] == faces[:, 2])
        ):
            raise ValueError("faces must reference three distinct vertices")

        _, areas = face_normals_and_areas(vertices, faces)
        if np.any(areas <= np.finfo(float).eps):
            raise ValueError("mesh contains a degenerate zero-area face")

        faces.setflags(write=False)
        object.__setattr__(self, "vertices_m", vertices)
        object.__setattr__(self, "faces", faces)

    @property
    def bounds_m(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices_m.min(axis=0), self.vertices_m.max(axis=0)

    @property
    def surface_area_m2(self) -> float:
        return float(face_normals_and_areas(self.vertices_m, self.faces)[1].sum())

    def transformed(
        self,
        *,
        scale: float = 1.0,
        rotation_matrix: np.ndarray | None = None,
        translation_m: Iterable[float] = (0.0, 0.0, 0.0),
        center: bool = False,
    ) -> "Mesh":
        """Return a transformed copy without changing the source mesh."""

        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be a positive finite value")

        vertices = np.asarray(self.vertices_m) * scale
        if center:
            triangles = vertices[self.faces]
            _, areas = face_normals_and_areas(vertices, self.faces)
            area_centroid = np.average(
                triangles.mean(axis=1), axis=0, weights=areas
            )
            vertices = vertices - area_centroid[None, :]

        if rotation_matrix is not None:
            rotation = np.asarray(rotation_matrix, dtype=float)
            if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
                raise ValueError("rotation_matrix must be a finite 3 x 3 matrix")
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
                raise ValueError("rotation_matrix must be orthonormal")
            if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8):
                raise ValueError("rotation_matrix must be a proper rotation with determinant +1")
            vertices = vertices @ rotation.T

        translation = np.asarray(tuple(translation_m), dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation_m must be a finite three-vector")
        vertices = vertices + translation

        return Mesh(vertices, self.faces, source_path=self.source_path)


def face_normals_and_areas(
    vertices_m: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and triangle areas."""

    a = vertices_m[faces[:, 0]]
    b = vertices_m[faces[:, 1]]
    c = vertices_m[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice_area[:, None], np.finfo(float).eps)
    return normals, 0.5 * twice_area


def _resolve_obj_index(token: str, vertex_count: int, line_number: int) -> int:
    vertex_token = token.split("/", 1)[0]
    if not vertex_token:
        raise ValueError(f"OBJ line {line_number}: face vertex index is missing")
    try:
        index = int(vertex_token)
    except ValueError as exc:
        raise ValueError(
            f"OBJ line {line_number}: invalid face vertex index {vertex_token!r}"
        ) from exc
    if index == 0:
        raise ValueError(f"OBJ line {line_number}: vertex index zero is invalid")
    resolved = index - 1 if index > 0 else vertex_count + index
    if resolved < 0 or resolved >= vertex_count:
        raise ValueError(
            f"OBJ line {line_number}: vertex index {index} is out of range"
        )
    return resolved


def load_obj(
    path: str | Path,
    *,
    scale_to_m: float = 1.0,
    rotation_matrix: np.ndarray | None = None,
    translation_m: Iterable[float] = (0.0, 0.0, 0.0),
    center: bool = False,
) -> Mesh:
    """Load OBJ vertex/face geometry and fan-triangulate polygon faces.

    Positive and negative OBJ vertex indices are supported. Texture coordinates,
    vertex normals, materials, groups, and smoothing directives are ignored;
    geometric normals therefore follow face winding. ``scale_to_m`` explicitly
    converts source coordinate units to meters. ``center=True`` uses the
    area-weighted surface centroid.
    """

    source = Path(path).expanduser()
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    try:
        lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"could not read OBJ file {source}: {exc}") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        directive = fields[0]
        if directive == "v":
            if len(fields) < 4:
                raise ValueError(f"OBJ line {line_number}: vertex needs x, y, and z")
            try:
                vertex = [float(value) for value in fields[1:4]]
            except ValueError as exc:
                raise ValueError(f"OBJ line {line_number}: invalid vertex") from exc
            if not np.isfinite(vertex).all():
                raise ValueError(f"OBJ line {line_number}: vertex must be finite")
            vertices.append(vertex)
        elif directive == "f":
            if len(fields) < 4:
                raise ValueError(f"OBJ line {line_number}: face needs at least three vertices")
            polygon = [
                _resolve_obj_index(token, len(vertices), line_number)
                for token in fields[1:]
            ]
            for index in range(1, len(polygon) - 1):
                faces.append([polygon[0], polygon[index], polygon[index + 1]])

    if not vertices or not faces:
        raise ValueError("OBJ file contains no triangularizable geometry")

    mesh = Mesh(
        np.asarray(vertices, dtype=float),
        np.asarray(faces, dtype=np.int64),
        source_path=str(source.resolve()),
    )
    return mesh.transformed(
        scale=scale_to_m,
        rotation_matrix=rotation_matrix,
        translation_m=translation_m,
        center=center,
    )


@dataclass(frozen=True)
class ScattererMetadata:
    """Geometry carried alongside each generated scattering center."""

    kind: np.ndarray
    surface_normal: np.ndarray
    area_m2: np.ndarray
    edge_direction: np.ndarray
    edge_length_m: np.ndarray
    wedge_angle_rad: np.ndarray
    corner_bisector: np.ndarray
    corner_size_m: np.ndarray

    def __post_init__(self):
        kind = np.asarray(self.kind, dtype=np.int8)
        if kind.ndim != 1 or not np.isin(kind, [item.value for item in ScattererKind]).all():
            raise ValueError("kind must be a one-dimensional array of valid ScattererKind values")
        count = kind.size
        arrays = {
            "surface_normal": (self.surface_normal, (count, 3)),
            "area_m2": (self.area_m2, (count,)),
            "edge_direction": (self.edge_direction, (count, 3)),
            "edge_length_m": (self.edge_length_m, (count,)),
            "wedge_angle_rad": (self.wedge_angle_rad, (count,)),
            "corner_bisector": (self.corner_bisector, (count, 3)),
            "corner_size_m": (self.corner_size_m, (count,)),
        }
        kind = np.array(kind, copy=True)
        kind.setflags(write=False)
        object.__setattr__(self, "kind", kind)
        for name, (value, shape) in arrays.items():
            array = np.asarray(value, dtype=float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
            array = np.array(array, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class ScattererCloud:
    """Generated point locations and their geometric metadata."""

    positions_m: np.ndarray
    metadata: ScattererMetadata

    def __post_init__(self):
        positions = _readonly_array(
            self.positions_m,
            dtype=float,
            ndim=2,
            trailing_shape=(3,),
            name="positions_m",
        )
        if positions.shape[0] != self.metadata.kind.size:
            raise ValueError("positions and metadata must contain the same number of scatterers")
        object.__setattr__(self, "positions_m", positions)

    def to_target_params(
        self,
        *,
        rcs_dbsm: float | np.ndarray = 0.0,
        velocity_mps: Iterable[float] = (0.0, 0.0, 0.0),
        acceleration_mps2: Iterable[float] = (0.0, 0.0, 0.0),
        phase_rad: float | np.ndarray | None = None,
    ) -> TargetParams:
        """Convert the cloud to Sarmulator's point-target representation."""

        count = self.positions_m.shape[0]

        def values(value, name):
            array = np.asarray(value, dtype=float)
            if array.ndim == 0:
                array = np.full(count, float(array))
            if array.shape != (count,) or not np.isfinite(array).all():
                raise ValueError(f"{name} must be scalar or have shape ({count},)")
            return array

        velocity = np.asarray(tuple(velocity_mps), dtype=float)
        acceleration = np.asarray(tuple(acceleration_mps2), dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("velocity_mps must be a finite three-vector")
        if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
            raise ValueError("acceleration_mps2 must be a finite three-vector")

        phases = None if phase_rad is None else values(phase_rad, "phase_rad")
        return TargetParams(
            positions_m=jnp.asarray(self.positions_m.T),
            velocities_mps=jnp.asarray(np.repeat(velocity[:, None], count, axis=1)),
            accelerations_mps2=jnp.asarray(
                np.repeat(acceleration[:, None], count, axis=1)
            ),
            rcs_dbsm=jnp.asarray(values(rcs_dbsm, "rcs_dbsm")),
            phase_rad=None if phases is None else jnp.asarray(phases),
        )


def _largest_remainder_counts(count: int, fractions: np.ndarray) -> np.ndarray:
    raw = count * fractions
    result = np.floor(raw).astype(int)
    remaining = count - int(result.sum())
    if remaining:
        order = np.argsort(-(raw - result), kind="stable")
        result[order[:remaining]] += 1
    return result


def _mesh_edge_features(mesh: Mesh, hard_edge_angle_deg: float):
    normals, _ = face_normals_and_areas(mesh.vertices_m, mesh.faces)
    adjacency: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(mesh.faces):
        for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = tuple(sorted((int(first), int(second))))
            adjacency.setdefault(edge, []).append(face_index)

    edge_vertices = []
    lengths = []
    directions = []
    wedge_angles = []
    face_lists = []
    threshold = np.deg2rad(hard_edge_angle_deg)
    for edge, adjacent_faces in adjacency.items():
        start, end = mesh.vertices_m[list(edge)]
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length <= np.finfo(float).eps:
            continue
        if len(adjacent_faces) == 1:
            angle = np.pi
        else:
            adjacent_normals = normals[np.asarray(adjacent_faces)]
            dots = np.clip(adjacent_normals @ adjacent_normals.T, -1.0, 1.0)
            angle = float(np.max(np.arccos(dots)))
        if angle + 1e-12 < threshold:
            continue
        edge_vertices.append(edge)
        lengths.append(length)
        directions.append(vector / length)
        wedge_angles.append(angle)
        face_lists.append(tuple(adjacent_faces))

    return (
        np.asarray(edge_vertices, dtype=np.int64).reshape(-1, 2),
        np.asarray(lengths, dtype=float),
        np.asarray(directions, dtype=float).reshape(-1, 3),
        np.asarray(wedge_angles, dtype=float),
        face_lists,
        normals,
    )


def sample_scatterers(
    mesh: Mesh,
    count: int,
    *,
    surface_fraction: float = 1.0,
    edge_fraction: float = 0.0,
    corner_fraction: float = 0.0,
    hard_edge_angle_deg: float = 30.0,
    seed: int | None = 0,
    jitter_std_m: float = 0.0,
) -> ScattererCloud:
    """Generate deterministic surface, edge, and corner scattering centers.

    Fractions must sum to one. Surface samples are area weighted and lie exactly
    on the source triangles unless ``jitter_std_m`` is explicitly nonzero. That
    option perturbs surface phase centers only along their local face normal;
    edge and corner locations remain on their source features.
    """

    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    fractions = np.asarray(
        [surface_fraction, edge_fraction, corner_fraction], dtype=float
    )
    if not np.isfinite(fractions).all() or np.any(fractions < 0.0):
        raise ValueError("scatterer fractions must be finite and nonnegative")
    if not np.isclose(fractions.sum(), 1.0, atol=1e-12):
        raise ValueError("surface, edge, and corner fractions must sum to one")
    if not 0.0 <= hard_edge_angle_deg <= 180.0:
        raise ValueError("hard_edge_angle_deg must be between 0 and 180")
    if not np.isfinite(jitter_std_m) or jitter_std_m < 0.0:
        raise ValueError("jitter_std_m must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    surface_count, edge_count, corner_count = _largest_remainder_counts(
        count, fractions
    )
    positions: list[np.ndarray] = []
    kinds: list[np.ndarray] = []
    surface_normals: list[np.ndarray] = []
    areas: list[np.ndarray] = []
    edge_directions: list[np.ndarray] = []
    edge_lengths: list[np.ndarray] = []
    wedge_angles: list[np.ndarray] = []
    corner_bisectors: list[np.ndarray] = []
    corner_sizes: list[np.ndarray] = []

    face_normals, face_areas = face_normals_and_areas(mesh.vertices_m, mesh.faces)
    if surface_count:
        face_indices = rng.choice(
            mesh.faces.shape[0],
            size=surface_count,
            replace=True,
            p=face_areas / face_areas.sum(),
        )
        triangles = mesh.vertices_m[mesh.faces[face_indices]]
        random_values = rng.random((surface_count, 2))
        sqrt_first = np.sqrt(random_values[:, 0])
        barycentric = np.column_stack(
            (
                1.0 - sqrt_first,
                sqrt_first * (1.0 - random_values[:, 1]),
                sqrt_first * random_values[:, 1],
            )
        )
        surface_positions = np.einsum("ni,nij->nj", barycentric, triangles)
        positions.append(surface_positions)
        kinds.append(np.full(surface_count, ScattererKind.SURFACE, dtype=np.int8))
        surface_normals.append(face_normals[face_indices])
        areas.append(np.full(surface_count, face_areas.sum() / surface_count))
        edge_directions.append(np.zeros((surface_count, 3)))
        edge_lengths.append(np.zeros(surface_count))
        wedge_angles.append(np.zeros(surface_count))
        corner_bisectors.append(np.zeros((surface_count, 3)))
        corner_sizes.append(np.zeros(surface_count))

    (
        hard_edges,
        hard_lengths,
        hard_directions,
        hard_angles,
        hard_face_lists,
        _,
    ) = _mesh_edge_features(mesh, hard_edge_angle_deg)

    if edge_count:
        if hard_edges.shape[0] == 0:
            raise ValueError("edge scatterers were requested but the mesh has no hard edges")
        selected = rng.choice(
            hard_edges.shape[0],
            size=edge_count,
            replace=True,
            p=hard_lengths / hard_lengths.sum(),
        )
        endpoints = mesh.vertices_m[hard_edges[selected]]
        parameter = rng.random(edge_count)[:, None]
        edge_positions = endpoints[:, 0] + parameter * (endpoints[:, 1] - endpoints[:, 0])
        positions.append(edge_positions)
        kinds.append(np.full(edge_count, ScattererKind.EDGE, dtype=np.int8))
        surface_normals.append(np.zeros((edge_count, 3)))
        areas.append(np.zeros(edge_count))
        edge_directions.append(hard_directions[selected])
        edge_lengths.append(np.full(edge_count, hard_lengths.sum() / edge_count))
        wedge_angles.append(hard_angles[selected])
        corner_bisectors.append(np.zeros((edge_count, 3)))
        corner_sizes.append(np.zeros(edge_count))

    if corner_count:
        if hard_edges.shape[0] == 0:
            raise ValueError("corner scatterers were requested but the mesh has no hard edges")
        incident_edges: dict[int, list[int]] = {}
        incident_faces: dict[int, set[int]] = {}
        for edge_index, edge in enumerate(hard_edges):
            for vertex_index in edge:
                vertex_index = int(vertex_index)
                incident_edges.setdefault(vertex_index, []).append(edge_index)
                incident_faces.setdefault(vertex_index, set()).update(
                    hard_face_lists[edge_index]
                )
        candidates = np.asarray(
            sorted(vertex for vertex, edges in incident_edges.items() if len(edges) >= 2),
            dtype=np.int64,
        )
        if candidates.size == 0:
            raise ValueError("corner scatterers were requested but no corners were detected")
        selected_vertices = rng.choice(candidates, size=corner_count, replace=True)
        bisectors = np.zeros((corner_count, 3))
        sizes = np.zeros(corner_count)
        for output_index, vertex_index in enumerate(selected_vertices):
            edge_indices = incident_edges[int(vertex_index)]
            sizes[output_index] = float(np.mean(hard_lengths[edge_indices]))
            face_indices = sorted(incident_faces[int(vertex_index)])
            normal_sum = face_normals[face_indices].sum(axis=0)
            norm = np.linalg.norm(normal_sum)
            if norm > np.finfo(float).eps:
                bisectors[output_index] = normal_sum / norm
        positions.append(mesh.vertices_m[selected_vertices])
        kinds.append(np.full(corner_count, ScattererKind.CORNER, dtype=np.int8))
        surface_normals.append(np.zeros((corner_count, 3)))
        areas.append(np.zeros(corner_count))
        edge_directions.append(np.zeros((corner_count, 3)))
        edge_lengths.append(np.zeros(corner_count))
        wedge_angles.append(np.zeros(corner_count))
        corner_bisectors.append(bisectors)
        corner_sizes.append(sizes)

    merged_positions = np.concatenate(positions, axis=0)
    if jitter_std_m:
        merged_normals = np.concatenate(surface_normals)
        normal_offset = rng.normal(
            scale=jitter_std_m, size=(merged_positions.shape[0], 1)
        )
        merged_positions = merged_positions + normal_offset * merged_normals

    metadata = ScattererMetadata(
        kind=np.concatenate(kinds),
        surface_normal=np.concatenate(surface_normals),
        area_m2=np.concatenate(areas),
        edge_direction=np.concatenate(edge_directions),
        edge_length_m=np.concatenate(edge_lengths),
        wedge_angle_rad=np.concatenate(wedge_angles),
        corner_bisector=np.concatenate(corner_bisectors),
        corner_size_m=np.concatenate(corner_sizes),
    )
    return ScattererCloud(merged_positions, metadata)
