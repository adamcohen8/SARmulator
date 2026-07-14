# Public API guide

SARmulator's preferred API separates physical hardware, collection geometry,
scenes, scattering models, data products, and processing algorithms. Inputs use
SI units and field names carry unit suffixes.

## Configuration

```python
from sarmulator import (
    Antenna,
    Collection,
    LFMChirp,
    LinearTrajectory,
    RadarSystem,
    Receiver,
)

waveform = LFMChirp(
    center_frequency_hz=5e9,
    bandwidth_hz=30e6,
    pulse_duration_s=1e-6,
    sample_rate_hz=60e6,
)
antenna = Antenna(
    pattern="gaussian",
    azimuth_beamwidth_rad=0.003,
    elevation_beamwidth_rad=0.02,
    transmit_gain_db=10,
    receive_gain_db=10,
)
radar = RadarSystem(
    waveform,
    antenna,
    Receiver(noise_bandwidth_hz=30e6),
    transmit_power_w=100,
)
trajectory = LinearTrajectory.broadside(
    altitude_m=1_000,
    speed_mps=100,
    scene_center_slant_range_m=5_000,
    duration_s=0.15,
)
collection = Collection(
    radar,
    trajectory,
    prf_hz=200,
    ground_range_swath_m=200,
    mode="spotlight",
)
```

`CollectionDesign` is an optional inverse-design helper. It intentionally
requires the requested cross-range resolution to agree with the physical
antenna beamwidth.

The current numerical core supports straight broadside flight along scene-local
`+y`; unsupported trajectory geometry fails with `UnsupportedPhysicsError`.

## Scenes

```python
from sarmulator import PointTargetScene

scene = PointTargetScene(
    positions_m=[[0, 0, 0]],
    rcs_dbsm=0,
)
```

Scene positions use world coordinates. The collection scene center is removed
at the numerical-core boundary.

Mesh scenes retain source hash, scale, rotation, translation, face-normal convention,
sampling parameters, and seed:

```python
from sarmulator import MeshScene

scene = MeshScene.from_obj(
    "vehicle.obj",
    scale_to_m=1.0,
    center=True,
).sample(
    20_000,
    surface_fraction=0.75,
    edge_fraction=0.20,
    corner_fraction=0.05,
    seed=7,
)
```

## Scattering and visibility

Available scattering models are `PointTargetRCS`, `ConstantRCS`,
`PrecomputedScattering`, and experimental `GeometricRCS`. Visibility models are
`NoOcclusion`, `PrecomputedVisibility`, and `BVHVisibility`.

Each produces a `[scatterer, pulse]` response, so the same model works with raw,
frequency-history, and deramped simulation.

## Simulation products

```python
from sarmulator import (
    simulate_deramped,
    simulate_frequency_history,
    simulate_raw,
    simulate_raw_normalized,
)

normalized = simulate_raw_normalized(collection, scene)
raw = simulate_raw(collection, scene, noise=True)
history = simulate_frequency_history(collection, scene, noise=True)
deramped = simulate_deramped(collection, scene, noise=True)
```

Products carry their axes, collection, signal units, and metadata:

- `NormalizedRawData`: dimensionless normalized voltage.
- `RawData`: calibrated receiver-reference data.
- `FrequencyHistory`: spatial-frequency data with declared phase reference.
- `DerampedData`: fast-time or beat-frequency/range-profile data. Its
  `data_axis` property returns `fast_time_s` or `beat_frequency_hz` according to
  the active domain; both the source fast-time and transform axes are retained.
- `RangeCompressedData` and `RangeDopplerData`: intermediate processing products.
- `SLC`: focused complex image with physical axes and coordinate frame.

Products defensively copy NumPy inputs, expose read-only arrays and deeply frozen
metadata, and validate acquisition axes against their attached `Collection`.
Externally constructed products therefore fail immediately when their fast time,
slow time, frequency, or Doppler sampling is incompatible with the collection.

`CoordinateFrame.axes` contains three row vectors expressed in world coordinates:
image range, image cross-range, and the right-handed image normal.

`FrequencyHistory` is not an NGA CPHD file. The name CPHD is reserved for a
future standards-compliant I/O adapter.

## Image formation

```python
from sarmulator import (
    PFAOptions,
    RDAOptions,
    focus_pfa,
    focus_rda,
)

rda_slc = focus_rda(raw, options=RDAOptions())
pfa_slc = focus_pfa(history, options=PFAOptions())
```

Or dispatch explicitly:

```python
from sarmulator import PolarFormat, RangeDoppler, focus

rda_slc = focus(raw, algorithm=RangeDoppler())
pfa_slc = focus(history, algorithm=PolarFormat())
```

Passing raw data into PFA, frequency history into RDA, or deramped data into
either raises `ProductTypeError` before numerical processing.

## Typed processing stages

```python
from sarmulator import (
    estimate_doppler_centroid,
    pulse_compress,
    range_doppler_transform,
)

compressed = pulse_compress(raw)
corrected, centroid_hz = estimate_doppler_centroid(compressed)
rd = range_doppler_transform(corrected)
```

The original array-oriented processing operators remain available under
`sarmulator.processing` and at the package root for compatibility.

## Metrics

```python
from sarmulator import measure_impulse_response

metrics = measure_impulse_response(rda_slc, target_position_m=(0, 0))
print(metrics.range.irw_m, metrics.range.pslr_db, metrics.range.islr_db)
```

Omit `target_position_m` to measure the dominant response. Supplying a coordinate
selects the strongest response in its immediate image neighborhood, so a
non-dominant target can be measured independently.

SNR reference planes are explicit:

- `estimate_instantaneous_snr`
- `estimate_matched_filter_snr`
- `estimate_coherent_aperture_snr`

## Complete mesh workflow

```python
from sarmulator import simulate_mesh_to_slc

result = simulate_mesh_to_slc(collection, scene, noise=True)
raw = result.raw
slc = result.slc
```

The default workflow uses `GeometricRCS`, `BVHVisibility`, receiver-calibrated
streaming raw simulation, and RDA focus. Both models can be replaced explicitly.
`BVHVisibility` uses a mesh-scale-aware endpoint pullback unless an explicit
distance is supplied.

## Exceptions

- `SARmulatorError`
- `ConfigurationError`
- `GeometryError`
- `ProductTypeError`
- `UnsupportedPhysicsError`
- `ProcessingError`

## Native product I/O

`save_product(path, product)` stores any public typed product in a compressed,
non-pickle NPZ container. `load_product(path, collection=collection)` restores
the product and reattaches an explicitly supplied compatible collection. Native
format version 2 stores a SHA-256 fingerprint and canonical description of the
physical collection; loading rejects version mismatches and incompatible
waveform, antenna, receiver, trajectory, PRF, scene-center, swath, or mode values.
Standards-compliant CPHD/SICD I/O is intentionally not claimed by this native
format.

## Compatibility

`RadarParams`, `TargetParams`, `SAR_Sim_*`, `rda`, `pfa`, and the legacy
`simulate_phase_history*` names remain supported during the pre-1.0 migration.
See [Migration](MIGRATION.md).
