"""Load an OBJ mesh and convert it to Sarmulator point targets."""

from argparse import ArgumentParser

import numpy as np

from sarmulator import load_obj, sample_scatterers

parser = ArgumentParser()
parser.add_argument("obj_path", help="Path to an OBJ mesh")
parser.add_argument("--count", type=int, default=1_000)
parser.add_argument(
    "--scale-to-m",
    type=float,
    default=1.0,
    help="Meters per source OBJ coordinate unit",
)
args = parser.parse_args()

mesh = load_obj(args.obj_path, scale_to_m=args.scale_to_m, center=True)
cloud = sample_scatterers(mesh, args.count, seed=0)
targets = cloud.to_target_params(rcs_dbsm=0.0)

minimum = cloud.positions_m.min(axis=0)
maximum = cloud.positions_m.max(axis=0)
print(f"mesh: {mesh.vertices_m.shape[0]} vertices, {mesh.faces.shape[0]} triangles")
print(f"scatterers: {cloud.positions_m.shape[0]}")
print(f"scatterer bounds (m): {np.stack((minimum, maximum))}")
print(f"TargetParams positions: {targets.positions_m.shape}")
