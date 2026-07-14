"""Run the complete OBJ-to-SLC workflow."""

from argparse import ArgumentParser

from sarmulator import (
    Antenna,
    Collection,
    LFMChirp,
    LinearTrajectory,
    MeshScene,
    RadarSystem,
    SimulationOptions,
    simulate_mesh_to_slc,
)

parser = ArgumentParser()
parser.add_argument("obj_path")
parser.add_argument("--scale-to-m", type=float, default=1.0)
parser.add_argument("--scatterers", type=int, default=2_000)
args = parser.parse_args()

waveform = LFMChirp(5e9, 30e6, 1e-6, 60e6)
radar = RadarSystem(
    waveform,
    Antenna(
        pattern="gaussian",
        azimuth_beamwidth_rad=waveform.wavelength_m / 20.0,
        elevation_beamwidth_rad=0.05,
    ),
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
scene = MeshScene.from_obj(
    args.obj_path,
    scale_to_m=args.scale_to_m,
    center=True,
).sample(
    args.scatterers,
    surface_fraction=0.75,
    edge_fraction=0.20,
    corner_fraction=0.05,
    seed=7,
)
result = simulate_mesh_to_slc(
    collection,
    scene,
    simulation_options=SimulationOptions(chunk_size=32),
    noise=False,
)
print(f"raw: {result.raw.data.shape}; SLC: {result.slc.data.shape}")
