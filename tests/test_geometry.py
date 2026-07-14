import numpy as np
import pytest

from sarmulator import (
    Mesh,
    MeshBVH,
    ScattererKind,
    load_obj,
    sample_scatterers,
)


def square_mesh():
    return Mesh(
        vertices_m=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
    )


def test_obj_loader_supports_negative_indices_and_explicit_transforms(tmp_path):
    path = tmp_path / "quad.obj"
    path.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 1 1 0",
                "v 0 1 0",
                "f -4/-1 -3/-1 -2/-1 -1/-1",
            ]
        )
    )

    mesh = load_obj(
        path,
        scale_to_m=2.0,
        center=True,
        translation_m=(10.0, 0.0, 0.0),
    )

    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_allclose(mesh.bounds_m[0], [9.0, -1.0, 0.0])
    np.testing.assert_allclose(mesh.bounds_m[1], [11.0, 1.0, 0.0])
    assert mesh.surface_area_m2 == pytest.approx(4.0)


def test_obj_loader_rejects_invalid_and_degenerate_faces(tmp_path):
    invalid = tmp_path / "invalid.obj"
    invalid.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3\n")
    with pytest.raises(ValueError, match="index zero"):
        load_obj(invalid)

    degenerate = tmp_path / "degenerate.obj"
    degenerate.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")
    with pytest.raises(ValueError, match="degenerate"):
        load_obj(degenerate)


def test_default_scatterers_are_deterministic_and_stay_on_the_surface():
    mesh = square_mesh()
    first = sample_scatterers(mesh, 64, seed=8)
    second = sample_scatterers(mesh, 64, seed=8)

    np.testing.assert_array_equal(first.positions_m, second.positions_m)
    np.testing.assert_array_equal(first.metadata.kind, second.metadata.kind)
    np.testing.assert_allclose(first.positions_m[:, 2], 0.0)
    np.testing.assert_allclose(first.metadata.area_m2.sum(), mesh.surface_area_m2)
    assert np.all(first.metadata.kind == ScattererKind.SURFACE)
    np.testing.assert_allclose(first.to_target_params().rcs_dbsm, 0.0)


def test_mesh_centering_uses_area_weighted_surface_centroid():
    mesh = Mesh(
        vertices_m=np.array(
            [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [5.0, 0.0, 0.0],
                [5.0, 0.5, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [1, 3, 4]]),
    )
    centered = mesh.transformed(center=True)
    triangles = centered.vertices_m[centered.faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    centroid = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    np.testing.assert_allclose(centroid, 0.0, atol=1e-14)


def test_opt_in_edge_and_corner_sampling_preserves_requested_counts():
    cloud = sample_scatterers(
        square_mesh(),
        40,
        surface_fraction=0.5,
        edge_fraction=0.25,
        corner_fraction=0.25,
        seed=2,
    )

    counts = np.bincount(cloud.metadata.kind, minlength=3)
    np.testing.assert_array_equal(counts, [20, 10, 10])
    np.testing.assert_allclose(cloud.positions_m[:, 2], 0.0)
    assert cloud.positions_m.shape == (40, 3)


def _brute_occluded(triangles, origin, end, epsilon=1e-9):
    vector = end - origin
    length = np.linalg.norm(vector)
    if length <= epsilon:
        return False
    direction = vector / length
    for triangle in triangles:
        first_edge = triangle[1] - triangle[0]
        second_edge = triangle[2] - triangle[0]
        cross = np.cross(direction, second_edge)
        determinant = np.dot(first_edge, cross)
        if abs(determinant) <= epsilon:
            continue
        inverse = 1.0 / determinant
        offset = origin - triangle[0]
        u = np.dot(offset, cross) * inverse
        q = np.cross(offset, first_edge)
        v = np.dot(direction, q) * inverse
        distance = np.dot(second_edge, q) * inverse
        if 0.0 <= u <= 1.0 and v >= 0.0 and u + v <= 1.0:
            if epsilon < distance < length - epsilon:
                return True
    return False


def test_cpu_bvh_matches_brute_force_segment_intersections():
    rng = np.random.default_rng(12)
    vertices = rng.normal(size=(33, 3))
    mesh = Mesh(vertices, np.arange(33).reshape(11, 3))
    bvh = MeshBVH(mesh, leaf_size=4)

    for _ in range(80):
        origin = rng.normal(size=3) * 3.0
        end = rng.normal(size=3) * 3.0
        assert bvh.occluded_segment(origin, end) == _brute_occluded(
            bvh.triangles, origin, end
        )


def test_visibility_mask_handles_parallel_rays_and_occlusion():
    bvh = MeshBVH(square_mesh())
    sensor = np.array([0.5, 0.5, 1.0])
    points = np.array(
        [
            [0.5, 0.5, -1.0],
            [0.5, 0.5, 0.5],
            [2.0, 0.5, -1.0],
        ]
    )

    np.testing.assert_array_equal(bvh.visible_mask(sensor, points), [False, True, True])
