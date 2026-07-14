"""Correctness-first CPU visibility queries for triangular meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Mesh


@dataclass(frozen=True)
class _BVHNode:
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    left: int = -1
    right: int = -1
    triangle_indices: tuple[int, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return bool(self.triangle_indices)


def _aabb_intersects_segment(
    origin: np.ndarray,
    direction: np.ndarray,
    length: float,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    epsilon: float,
) -> bool:
    near = 0.0
    far = length
    for axis in range(3):
        component = direction[axis]
        if abs(component) <= epsilon:
            if origin[axis] < bounds_min[axis] or origin[axis] > bounds_max[axis]:
                return False
            continue
        first = (bounds_min[axis] - origin[axis]) / component
        second = (bounds_max[axis] - origin[axis]) / component
        if first > second:
            first, second = second, first
        near = max(near, first)
        far = min(far, second)
        if near > far:
            return False
    return far >= 0.0 and near <= length


def _ray_triangle_distance(
    origin: np.ndarray,
    direction: np.ndarray,
    triangle: np.ndarray,
    epsilon: float,
) -> float | None:
    first_edge = triangle[1] - triangle[0]
    second_edge = triangle[2] - triangle[0]
    cross = np.cross(direction, second_edge)
    determinant = float(np.dot(first_edge, cross))
    if abs(determinant) <= epsilon:
        return None
    inverse = 1.0 / determinant
    offset = origin - triangle[0]
    u = float(np.dot(offset, cross)) * inverse
    if u < 0.0 or u > 1.0:
        return None
    q = np.cross(offset, first_edge)
    v = float(np.dot(direction, q)) * inverse
    if v < 0.0 or u + v > 1.0:
        return None
    distance = float(np.dot(second_edge, q)) * inverse
    return distance if distance > epsilon else None


class MeshBVH:
    """Bounding-volume hierarchy for segment/mesh occlusion queries."""

    def __init__(self, mesh: Mesh, *, leaf_size: int = 8):
        if not isinstance(leaf_size, int) or leaf_size <= 0:
            raise ValueError("leaf_size must be a positive integer")
        self.mesh = mesh
        self.leaf_size = leaf_size
        self.triangles = mesh.vertices_m[mesh.faces]
        self._triangle_min = self.triangles.min(axis=1)
        self._triangle_max = self.triangles.max(axis=1)
        self._centroids = self.triangles.mean(axis=1)
        self.nodes: list[_BVHNode] = []
        self._build(np.arange(self.triangles.shape[0], dtype=np.int64))

    def _build(self, triangle_indices: np.ndarray) -> int:
        bounds_min = self._triangle_min[triangle_indices].min(axis=0)
        bounds_max = self._triangle_max[triangle_indices].max(axis=0)
        node_index = len(self.nodes)
        self.nodes.append(_BVHNode(bounds_min, bounds_max))

        if triangle_indices.size <= self.leaf_size:
            self.nodes[node_index] = _BVHNode(
                bounds_min,
                bounds_max,
                triangle_indices=tuple(int(item) for item in triangle_indices),
            )
            return node_index

        axis = int(np.argmax(bounds_max - bounds_min))
        order = np.argsort(self._centroids[triangle_indices, axis], kind="stable")
        ordered = triangle_indices[order]
        midpoint = ordered.size // 2
        left = self._build(ordered[:midpoint])
        right = self._build(ordered[midpoint:])
        self.nodes[node_index] = _BVHNode(bounds_min, bounds_max, left=left, right=right)
        return node_index

    @property
    def extent_m(self) -> float:
        minimum, maximum = self.mesh.bounds_m
        return float(np.linalg.norm(maximum - minimum))

    def occluded_segment(
        self,
        origin_m,
        end_m,
        *,
        epsilon_m: float = 1e-9,
    ) -> bool:
        """Return whether the open segment intersects any mesh triangle."""

        origin = np.asarray(origin_m, dtype=float)
        end = np.asarray(end_m, dtype=float)
        if origin.shape != (3,) or end.shape != (3,):
            raise ValueError("origin_m and end_m must be three-vectors")
        if not np.isfinite(origin).all() or not np.isfinite(end).all():
            raise ValueError("origin_m and end_m must be finite")
        if not np.isfinite(epsilon_m) or epsilon_m <= 0.0:
            raise ValueError("epsilon_m must be positive and finite")

        vector = end - origin
        length = float(np.linalg.norm(vector))
        if length <= epsilon_m:
            return False
        direction = vector / length

        stack = [0]
        while stack:
            node = self.nodes[stack.pop()]
            if not _aabb_intersects_segment(
                origin,
                direction,
                length,
                node.bounds_min,
                node.bounds_max,
                epsilon_m,
            ):
                continue
            if node.is_leaf:
                for triangle_index in node.triangle_indices:
                    distance = _ray_triangle_distance(
                        origin, direction, self.triangles[triangle_index], epsilon_m
                    )
                    if distance is not None and distance < length - epsilon_m:
                        return True
            else:
                stack.append(node.left)
                stack.append(node.right)
        return False

    def visible_mask(
        self,
        sensor_position_m,
        points_m,
        *,
        endpoint_pullback_m: float | None = None,
        epsilon_m: float = 1e-9,
    ) -> np.ndarray:
        """Return a boolean mask indicating points visible from the sensor."""

        sensor = np.asarray(sensor_position_m, dtype=float)
        points = np.asarray(points_m, dtype=float)
        if sensor.shape != (3,) or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("sensor_position_m must be (3,) and points_m must be (N, 3)")
        if not np.isfinite(sensor).all() or not np.isfinite(points).all():
            raise ValueError("sensor and point coordinates must be finite")
        if endpoint_pullback_m is None:
            endpoint_pullback_m = max(self.extent_m * 1e-7, 1e-9)
        if endpoint_pullback_m < 0.0 or not np.isfinite(endpoint_pullback_m):
            raise ValueError("endpoint_pullback_m must be finite and nonnegative")

        visible = np.ones(points.shape[0], dtype=bool)
        for index, point in enumerate(points):
            vector = point - sensor
            distance = float(np.linalg.norm(vector))
            if distance <= epsilon_m:
                visible[index] = False
                continue
            endpoint = point - min(endpoint_pullback_m, 0.5 * distance) * vector / distance
            visible[index] = not self.occluded_segment(
                sensor, endpoint, epsilon_m=epsilon_m
            )
        return visible
