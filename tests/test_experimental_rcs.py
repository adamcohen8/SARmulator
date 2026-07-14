import numpy as np

from sarmulator import ScattererCloud, ScattererKind, ScattererMetadata
from sarmulator.experimental import (
    RCSModelParams,
    compute_scatterer_rcs,
    rcs_linear_to_dbsm,
)


def metadata_for_one(kind, **overrides):
    values = dict(
        kind=np.array([kind], dtype=np.int8),
        surface_normal=np.zeros((1, 3)),
        area_m2=np.zeros(1),
        edge_direction=np.zeros((1, 3)),
        edge_length_m=np.zeros(1),
        wedge_angle_rad=np.zeros(1),
        corner_bisector=np.zeros((1, 3)),
        corner_size_m=np.zeros(1),
    )
    values.update(overrides)
    return ScattererMetadata(**values)


def test_plate_rcs_uses_the_outward_facing_normal():
    cloud = ScattererCloud(
        np.zeros((1, 3)),
        metadata_for_one(
            ScattererKind.SURFACE,
            surface_normal=np.array([[0.0, 0.0, 1.0]]),
            area_m2=np.array([1.0]),
        ),
    )
    frequency_hz = 10e9
    sensors = np.array([[0.0, 0.0, 10.0], [0.0, 0.0, -10.0]])
    params = RCSModelParams(sigma_floor_m2=1e-12)

    rcs = np.asarray(
        compute_scatterer_rcs(cloud, sensors, frequency_hz, params=params)
    )[0]
    wavelength = 299_792_458.0 / frequency_hz

    np.testing.assert_allclose(rcs[0], 4.0 * np.pi / wavelength**2, rtol=1e-6)
    np.testing.assert_allclose(rcs[1], params.sigma_floor_m2, rtol=1e-6)

    two_sided = np.asarray(
        compute_scatterer_rcs(
            cloud,
            sensors,
            frequency_hz,
            params=RCSModelParams(two_sided_facets=True),
        )
    )[0]
    np.testing.assert_allclose(two_sided[0], two_sided[1], rtol=1e-6)


def test_edge_model_is_dimensionally_scaled_and_polarization_sensitive():
    cloud = ScattererCloud(
        np.zeros((1, 3)),
        metadata_for_one(
            ScattererKind.EDGE,
            edge_direction=np.array([[1.0, 0.0, 0.0]]),
            edge_length_m=np.array([2.0]),
            wedge_angle_rad=np.array([np.pi]),
        ),
    )
    sensor = np.array([[0.0, 0.0, 10.0]])

    hh = float(compute_scatterer_rcs(cloud, sensor, 10e9, polarization="HH")[0, 0])
    hv = float(compute_scatterer_rcs(cloud, sensor, 10e9, polarization="HV")[0, 0])

    assert hh > hv > 0.0
    np.testing.assert_allclose(hv, RCSModelParams().sigma_floor_m2, rtol=1e-6)
    np.testing.assert_allclose(rcs_linear_to_dbsm(np.array([1.0])), 0.0)
