# Physics conventions and validity envelope

SARmulator is a monostatic, analytic-complex-signal SAR model. This document
states the reference planes and approximations needed to interpret its numbers.

## Coordinates and sampling

- Cartesian positions are `[x, y, z]` in meters. The default platform travels
  along positive `y`, with the scene reference at the origin.
- `range_grp_m` is scene-center slant range. `ground_range_swath_m` is converted
  to local slant-range support using the flat-ground grazing angle.
- Fast time is complex baseband sampled at `range_oversample * bandwidth`.
  `range_oversample` must be at least one. The receive window covers the target
  delay swath plus one full returned pulse.
- Slow time is uniformly sampled at the PRF. Parameter construction rejects
  pulse overlap, scene ranges beyond the unambiguous range, and antenna-limited
  Doppler bandwidths above the PRF.
- The trajectory and target state use the stop-and-go approximation: motion
  during an individual round trip is neglected.

The current environment is flat and nonrefracting. Earth curvature, terrain,
atmospheric delay, propagation loss, multipath, and platform attitude errors are
not modeled.

## Signal and antenna conventions

Propagation phase is `-4*pi*R/lambda` and the transmitted baseband LFM phase is
`+pi*K*t^2`. Target RCS is monostatic square meters internally and dBsm at the
`TargetParams` interface. Target complex voltage scales as `sqrt(RCS)`.

`antenna_voltage` is a one-way voltage pattern. Azimuth and elevation beamwidths
are full one-way power -3 dB widths, so continuous patterns have voltage
`1/sqrt(2)` at half that angle. The simulator uses a separable azimuth/elevation
pattern and multiplies transmit and receive voltage responses. Stripmap uses a
fixed broadside boresight. Spotlight steers a finite beam toward the origin, or
the frequency-history reference point when one is supplied.

`simulate_phase_history_normalized` is dimensionless, referenced to a 1 m²
scatterer at scene-center range. It includes RCS, relative `R^-2` voltage
spreading, pulse support, and two-way beam response. High-fidelity simulation
uses the monostatic radar equation; its complex sample magnitude has units
proportional to `sqrt(watts)` at the receiver reference plane.

## Thermal noise and SNR

Noise spectral density is `k*T*F`. Complex I and Q components each receive
variance `k*T*F*B_ne/2`, where `B_ne` is `receiver_bandwidth_hz`. It defaults to
waveform bandwidth, so numerical oversampling alone does not change noise power.

- `calc_snr_instantaneous` is received power divided by `k*T*F*B_ne`.
- `calc_snr_single` is ideal matched-filter pulse energy divided by `k*T*F`.
- `calc_snr_sar` adds ideal coherent integration gain from all aperture pulses.

`RadarParams.SNR_single` and `SNR_SAR` solve transmit peak power for the latter
two reference definitions using a 1 m² scene-center target. Antenna taper,
visibility loss, processing windows, and other losses are excluded.

## Product boundaries

- RDA consumes raw fast-time/slow-time LFM data and currently implements a
  broadside, small-angle, scene-center range-curvature approximation.
- `simulate_cphd_like` (`simulate_cphd` compatibility alias) produces a
  CPHD-like numerical frequency/pulse matrix with
  differential range phase. It is not an NGA CPHD file.
- PFA consumes differential spatial-frequency phase history. Its
  `input_phase_reference` guard prevents applying reference motion compensation
  twice.
- Spatial image plots place increasing/farther range toward the top of the
  display and decreasing/nearer range toward the bottom.
- Dechirp-on-receive produces time samples or a unitary FFT into beat-frequency
  range bins. Beat frequency maps to delay/range; it is not transmitted RF
  frequency and is not interchangeable with PFA input. `DerampedData.data_axis`
  identifies the active row axis without discarding the alternate-domain axis.
- Matched filtering, FFTs, coherent integration, and PFA interpolation introduce
  processor-dependent amplitude scaling. Intermediate products and SLCs retain
  their dimensional origin but explicitly report uncalibrated processing gain;
  their metadata records the input units and transform normalization.
- Nonzero Doppler-ambiguity keystone correction is rejected until that mode has
  an independently validated implementation.

## Mesh scattering and visibility

Mesh sampling is Monte Carlo geometric quadrature. Surface samples are weighted
by area; edge samples by hard-edge length. Normals follow triangle winding.
`center=True` uses the area-weighted surface centroid. Optional surface jitter
moves phase centers along their local normals without claiming a rough-surface
electromagnetic model.

The experimental RCS module is a geometric scattering-center heuristic. It is
not physical optics, UTD, shooting-and-bouncing rays, or a polarimetric
scattering-matrix solver. Its co-polar facet, edge, and vertex-corner laws must
be calibrated for quantitative work; cross-polar channels return the floor.
BVH visibility is binary line of sight and omits diffraction, transmission,
multiple bounce, and material effects.
