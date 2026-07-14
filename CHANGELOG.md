# Changelog

All notable user-visible changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Corrected spatial-image display orientation so farther range is at the top.

## [0.3.0] - 2026-07-14

### Added

- Typed `LFMChirp`, `Antenna`, `Receiver`, `RadarSystem`, `LinearTrajectory`,
  and `Collection` configuration objects.
- `PointTargetScene`, `ScattererScene`, and provenance-preserving `MeshScene`.
- Pluggable scattering and visibility protocols, including `GeometricRCS` and
  `BVHVisibility`.
- Typed raw, frequency-history, deramped, range-compressed, range-Doppler, and
  SLC products with physical axes and signal reference planes.
- Product-aware `simulate_*`, `focus_*`, processing, impulse-response, and SNR
  APIs.
- Complete `simulate_mesh_to_slc` OBJ/mesh workflow.
- Public exception hierarchy and product-mismatch validation.
- MIT licensing and open-source community health files.
- GitHub Actions checks for supported Python versions, linting, tests, and
  distribution builds.
- Architecture, API, development, and project-roadmap documentation.
- Shared antenna-pattern and platform-trajectory implementations.
- Numerical coverage for CPHD, dechirp, PFA, processing, and model validation.

### Changed

- The minimum supported Python version is now 3.11.
- All simulators now interpret named antenna patterns consistently.
- The preferred API uses typed products; legacy array-oriented functions remain
  available for compatibility.

### Fixed

- Enforced immutable typed-product arrays and deeply frozen metadata.
- Added collection/sampling validation and native-format collection fingerprints.
- Added an explicit fast-time axis and domain-aware `data_axis` to deramped data.
- Corrected world/local reference metadata and physical image-frame basis vectors.
- Declared processor amplitude scaling and transform normalization on products.
- Enabled impulse-response metrics for non-dominant target coordinates.
- Preserved OBJ rotation provenance and restored scale-aware BVH endpoint handling.

## [0.2.0] - 2026-07-14

### Added

- Reusable Python package for point-target and high-fidelity phase-history
  simulation.
- Streaming simulation, mesh scatterer sampling, CPU visibility queries, and
  experimental geometric RCS.
- Range-Doppler and polar-format image formation.
