# Architecture

SARmulator models a monostatic SAR data flow with typed boundaries between
hardware, acquisition geometry, scenes, simulation products, processing, and
evaluation.

```text
RadarSystem + Collection + Scene
                 |
                 +--> scattering + visibility
                              |
                 +------------+--------------+
                 |                           |
              RawData                FrequencyHistory
                 |                           |
              focus_rda                   focus_pfa
                 |                           |
                 +------------> SLC <--------+

OBJ --> MeshScene --> sampled ScattererScene --> simulate_mesh_to_slc
```

## Module boundaries

- `config.py` owns waveform, antenna, receiver, radar-system, trajectory,
  collection, and execution configuration.
- `scene.py` owns typed point, scatterer, and provenance-preserving mesh scenes.
- `products.py` owns immutable products, axes, signal units, and frames.
- `scattering.py` owns scattering and visibility protocols.
- `formation.py` owns product-aware RDA/PFA formation and dispatch.
- `metrics.py` owns typed impulse-response and SNR reporting.
- `workflows.py` owns complete high-level workflows.
- `models.py` retains the compatibility radar and point-target configuration.
- `trajectory.py` owns the default straight, constant-velocity platform path.
- `antenna.py` owns the shared voltage-pattern interpretation.
- `simulation.py` owns raw, frequency-history, and typed simulation entry points.
- `dechirp.py` owns dechirp-on-receive generation and its result metadata.
- `processing.py` contains reusable range/azimuth processing stages.
- `image_formation.py` retains the array-oriented RDA/PFA numerical core.
- `geometry.py` loads meshes and produces scattering-center clouds.
- `visibility.py` provides correctness-first CPU occlusion queries.
- `experimental/rcs.py` contains unvalidated geometric RCS approximations.
- `utils.py` retains plotting and compatibility metric functions.

## Numerical backends

Simulation and FFT-heavy processing primarily use JAX arrays. Mesh parsing,
sampling, CPU BVH queries, and the current PFA interpolation planner use NumPy.
Backend boundaries are explicit conversion points. `SimulationOptions` declares
the JAX backend, precision request, chunking, and stop-and-go model. Unsupported
backends and physical execution modes fail explicitly.

## Coordinate and shape conventions

- Positions are Cartesian `[x, y, z]` in meters.
- The default flight path is along positive `y`.
- Phase-history arrays have shape `[range_or_frequency, pulse]`.
- Public scene positions have shape `[target, 3]`; the compatibility numerical
  core converts them to `[3, target]`.
- Per-target, per-pulse fields have shape `[target, pulse]`.
- Mesh vertices and scatterer locations have shape `[item, 3]`.
- Frequencies are in hertz; angles are in radians unless explicitly named in
  degrees; RCS inputs are dBsm and internal physical RCS values are square meters.
- Antenna patterns are separable one-way azimuth/elevation voltage patterns with
  full one-way -3 dB power beamwidths; monostatic simulators apply the squared
  combined voltage response.
- PFA image coordinates use the exact Fourier-dual sample spacing of the
  Cartesian spatial-frequency grids.
- Product arrays and nested metadata are immutable. Acquisition-domain products
  validate their axes against the attached collection.
- Image-frame basis rows are range, cross-range, and normal vectors expressed in
  world coordinates.

## Stability boundaries

Typed configuration, scene, simulation, formation, and product names exported
from `sarmulator` are the preferred API. `RadarParams`, `TargetParams`,
`SAR_Sim_*`, and array-oriented processing names form the compatibility layer.
They remain through the 0.x series. Everything under `sarmulator.experimental`
can change as validation evidence improves.
