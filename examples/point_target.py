"""Simulate and focus a single stationary point target with the typed API."""

from sarmulator import (
    Antenna,
    Collection,
    LFMChirp,
    LinearTrajectory,
    PointTargetScene,
    RadarSystem,
    focus_rda,
    simulate_raw_normalized,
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
        azimuth_beamwidth_rad=waveform.wavelength_m / 20.0,
        elevation_beamwidth_rad=0.05,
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
target = PointTargetScene([[0.0, 0.0, 0.0]], rcs_dbsm=0.0)

raw = simulate_raw_normalized(collection, target)
slc = focus_rda(raw)
print(f"phase history: {raw.data.shape}; focused image: {slc.data.shape}")
