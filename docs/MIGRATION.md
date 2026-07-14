# Migration from the array-oriented API

The 0.3 API is additive. Existing 0.2 code continues to run while applications
move to typed configurations and products.

| 0.2 API | Preferred 0.3 API |
|---|---|
| `RadarParams` | `RadarSystem` + `Collection` |
| `TargetParams` | `PointTargetScene` or `ScattererScene` |
| `simulate_phase_history` | `simulate_raw_normalized` |
| `simulate_phase_history_high_fidelity` | `simulate_raw` |
| streaming simulator function | `SimulationOptions(chunk_size=...)` |
| `simulate_cphd` | `simulate_frequency_history` |
| `simulate_dechirp_on_receive` | `simulate_deramped` |
| `rda` | `focus_rda` |
| `pfa` | `focus_pfa` |
| `IRW`, `PSLR`, `ISLR` | `measure_impulse_response` |
| `compute_scatterer_rcs` | `GeometricRCS` |
| `MeshBVH` simulator argument | `BVHVisibility` |

The compatibility layer will remain through the 0.x series. Removal of legacy
names will not occur before 1.0 and will receive at least two minor releases of
deprecation warnings.
