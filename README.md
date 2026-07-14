# SARmulator

[![CI](https://github.com/adamcohen8/SARmulator/actions/workflows/ci.yml/badge.svg)](https://github.com/adamcohen8/SARmulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

SARmulator is an early-stage Python library for synthetic aperture radar (SAR)
simulation, phase-history processing, and image formation. The numerical core
uses JAX arrays and includes NumPy-based interpolation utilities where useful.

The project uses explicit SI units and array-shape conventions. Its physical
reference planes, approximations, and validation boundaries are documented in
[Physics conventions](docs/PHYSICS.md). Start with the
[API guide](docs/API.md), read the [architecture](docs/ARCHITECTURE.md), or see
the [roadmap](ROADMAP.md) for the path toward a stable library.

## Included in this first export

- Separated waveform, antenna, receiver, radar, collection, and scene models
- Typed raw, frequency-history, deramped, intermediate, and SLC products
- Vectorized normalized raw phase-history simulation with RCS and relative spreading
- High-fidelity signal, antenna-pattern, radar-equation, and thermal-noise simulation
- CPHD-like spatial-frequency matrices and dechirp-on-receive simulation
- OBJ mesh loading with explicit unit conversion and rigid transforms
- Deterministic surface, edge, and corner scattering-center generation
- CPU mesh visibility and self-occlusion queries
- Memory-light, pulse-chunked high-fidelity simulation
- Pulse compression, Doppler-centroid removal, range migration/walk correction,
  azimuth matched filtering, and keystone interpolation
- Range-Doppler and polar-format image formation
- Plotting, SNR, PSLR, IRW, and ISLR utilities

MTIm/MEMTIm optimization, motion-parameter estimation, paper-specific scripts,
private datasets, generated figures, and experiment outputs are intentionally
not part of this repository.

## Installation

Python 3.11 or newer is required.

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

## Quick start

```python
from sarmulator import (
    Antenna,
    Collection,
    LFMChirp,
    LinearTrajectory,
    PointTargetScene,
    RadarSystem,
    focus_rda,
    simulate_raw,
)

waveform = LFMChirp(
    center_frequency_hz=5.0e9,
    bandwidth_hz=30.0e6,
    pulse_duration_s=1.0e-6,
    sample_rate_hz=60.0e6,
)
radar = RadarSystem(
    waveform,
    Antenna(
        pattern="gaussian",
        azimuth_beamwidth_rad=0.003,
        elevation_beamwidth_rad=0.02,
    ),
)
trajectory = LinearTrajectory.broadside(
    altitude_m=1_000.0,
    speed_mps=100.0,
    scene_center_slant_range_m=5_000.0,
    duration_s=0.15,
)
collection = Collection(
    radar,
    trajectory,
    prf_hz=200.0,
    ground_range_swath_m=100.0,
    mode="spotlight",
)
scene = PointTargetScene([[0.0, 0.0, 0.0]], rcs_dbsm=0.0)

raw = simulate_raw(collection, scene, noise=False)
slc = focus_rda(raw)
```

## OBJ meshes and scattering centers

OBJ source units are deliberately explicit. The default assumes one OBJ unit is
one meter; use `scale_to_m` when that is not true. Loading does not guess object
orientation, resize geometry, or add jitter.

```python
from sarmulator import MeshScene, simulate_mesh_to_slc

scene = MeshScene.from_obj(
    "vehicle.obj",
    scale_to_m=1.0,
    center=True,
).sample(
    2_000,
    surface_fraction=0.70,
    edge_fraction=0.25,
    corner_fraction=0.05,
    hard_edge_angle_deg=30.0,
    seed=7,
)

result = simulate_mesh_to_slc(collection, scene, noise=False)
raw = result.raw
slc = result.slc
```

The loader supports polygon fan triangulation and both positive and negative OBJ
vertex indices. It rejects invalid indices and degenerate triangles instead of
silently producing malformed geometry.

## Streaming simulation and visibility

The streaming simulator processes pulse chunks rather than allocating the full
`range × scatterer × pulse` cube. A CPU `MeshBVH` can be supplied for stationary
meshes. Moving meshes require a caller-provided visibility mask because the mesh
transform must evolve consistently with the scattering centers.
The default BVH endpoint tolerance scales with mesh extent.

```python
from sarmulator import BVHVisibility, GeometricRCS, SimulationOptions, simulate_raw

raw = simulate_raw(
    collection,
    scene,
    scattering=GeometricRCS(polarization="HH"),
    visibility=BVHVisibility(),
    options=SimulationOptions(chunk_size=32),
)
```

## Experimental geometric RCS

Aspect-dependent geometric RCS is intentionally kept under
`sarmulator.experimental`. The implementation uses dimensionally consistent
facet, edge, and vertex-corner approximations, but it is not an electromagnetic
solver or validated signature-prediction model. Mesh normals follow face
winding. Set `RCSModelParams(two_sided_facets=True)` for a two-sided sheet model;
otherwise callers are responsible for consistent outward winding. The model has
no depolarizing mechanism, so cross-polar channels return the configured floor.

Before using this model quantitatively, validate or calibrate it against canonical
plates, spheres, dihedrals, trihedrals, or measured data appropriate to the use
case.

## Project status

This is a pre-alpha project intended to establish a focused, reusable core. The
original research workspaces remain separate. Experimental geometric RCS is not
an electromagnetic solver, and quantitative use requires validation against an
appropriate canonical or measured reference.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and numerical-change
expectations. Security concerns should follow [SECURITY.md](SECURITY.md).
Legacy array-oriented code can migrate incrementally using the
[migration guide](docs/MIGRATION.md).

## License

SARmulator is available under the [MIT License](LICENSE).
