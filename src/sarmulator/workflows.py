"""High-level end-to-end SAR workflows."""

from __future__ import annotations

from dataclasses import dataclass

from .formation import RDAOptions, focus_rda
from .products import SLC, RawData
from .scattering import BVHVisibility, GeometricRCS
from .scene import MeshScene
from .simulation import simulate_raw


@dataclass(frozen=True)
class MeshSARResult:
    scene: MeshScene
    raw: RawData
    slc: SLC


def simulate_mesh_to_slc(
    collection,
    scene: MeshScene,
    *,
    scattering=None,
    visibility=None,
    simulation_options=None,
    formation_options: RDAOptions | None = None,
    noise: bool = True,
    key=None,
) -> MeshSARResult:
    """Run the complete sampled-OBJ/mesh to raw data to RDA SLC workflow."""

    if not isinstance(scene, MeshScene):
        raise TypeError("scene must be a MeshScene")
    scene._require_scatterers()
    scattering = GeometricRCS() if scattering is None else scattering
    visibility = BVHVisibility() if visibility is None else visibility
    raw = simulate_raw(
        collection,
        scene,
        scattering=scattering,
        visibility=visibility,
        noise=noise,
        options=simulation_options,
        key=key,
    )
    slc = focus_rda(raw, options=formation_options)
    return MeshSARResult(scene=scene, raw=raw, slc=slc)
