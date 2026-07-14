# SARmulator roadmap

SARmulator is moving from a collection of research implementations toward a
small, validated library with explicit conventions and composable algorithms.

## 0.3 — typed public API (delivered)

- Establish licensing, CI, packaging, documentation, and contribution policy.
- Consolidate trajectory and antenna conventions across simulators.
- Add canonical numerical tests for phase history, CPHD, dechirp, and image
  formation.
- Define typed result objects and array/coordinate conventions.
- Separate radar hardware, collection geometry, scenes, and execution options.
- Add pluggable scattering and visibility with a complete OBJ-to-SLC workflow.

## 0.4 — validation and general geometry

- Add reference cases for a stationary point, moving point, plate, dihedral,
  and trihedral.
- Extend beyond straight broadside trajectories.
- Add independently validated polarimetric and electromagnetic scattering models.
- Benchmark vectorized and streaming memory/performance behavior.

## 0.5 — processing and standards

- Split processing stages into independently testable operators.
- Add backprojection and clearly define RDA/PFA applicability limits.
- Add motion-compensation interfaces without embedding private research code.
- Publish image-quality validation reports for PSLR, ISLR, and IRW.
- Integrate maintained CPHD/SICD readers and writers without labeling numerical
  frequency-history arrays as standards-compliant products.

## 1.0 — stable public API

- Publish versioned API documentation and a compatibility policy.
- Validate supported algorithms against canonical or openly distributable data.
- Provide reproducible CPU examples and performance guidance for accelerators.
- Remove legacy names only through a documented deprecation cycle.

The roadmap is directional rather than a promise of dates or specific physical
fidelity. Accuracy claims will be tied to published validation evidence.
