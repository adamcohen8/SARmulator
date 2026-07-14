import json

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

import sarmulator as sar


def collection(
    *,
    mode="spotlight",
    scene_center=(0.0, 0.0, 0.0),
    center_frequency_hz=5.0e9,
):
    waveform = sar.LFMChirp(
        center_frequency_hz=center_frequency_hz,
        bandwidth_hz=sar.c / 10.0,
        pulse_duration_s=1.0e-6,
        sample_rate_hz=2.0 * sar.c / 10.0,
    )
    cross_resolution_m = 10.0
    antenna = sar.Antenna(
        pattern="gaussian",
        azimuth_beamwidth_rad=waveform.wavelength_m
        / (2.0 * cross_resolution_m),
        elevation_beamwidth_rad=0.05,
    )
    radar = sar.RadarSystem(waveform, antenna, sar.Receiver(), 100.0)
    duration = (
        5_000.0
        * waveform.wavelength_m
        / (2.0 * 100.0 * cross_resolution_m)
    )
    trajectory = sar.LinearTrajectory.broadside(
        scene_center_m=scene_center,
        altitude_m=1_000.0,
        speed_mps=100.0,
        scene_center_slant_range_m=5_000.0,
        duration_s=duration,
    )
    return sar.Collection(
        radar,
        trajectory,
        prf_hz=200.0,
        scene_center_m=scene_center,
        ground_range_swath_m=100.0,
        mode=mode,
    )


def point_scene(position=(0.0, 0.0, 0.0)):
    return sar.PointTargetScene(np.asarray([position]), rcs_dbsm=0.0)


def test_typed_point_target_products_and_focus_dispatch():
    acquisition = collection()
    scene = point_scene()

    normalized = sar.simulate_raw_normalized(acquisition, scene)
    raw = sar.simulate_raw(acquisition, scene, noise=False)
    frequency = sar.simulate_frequency_history(acquisition, scene, noise=False)
    deramped = sar.simulate_deramped(acquisition, scene, noise=False)

    assert isinstance(normalized, sar.NormalizedRawData)
    assert isinstance(raw, sar.RawData)
    assert isinstance(frequency, sar.FrequencyHistory)
    assert isinstance(deramped, sar.DerampedData)
    assert frequency.phase_reference == "differential"
    assert deramped.domain == "range-profile"

    rda_slc = sar.focus(normalized, algorithm=sar.RangeDoppler())
    pfa_slc = sar.focus(frequency, algorithm=sar.PolarFormat())
    assert isinstance(rda_slc, sar.SLC)
    assert isinstance(pfa_slc, sar.SLC)
    pfa_peak = np.unravel_index(np.abs(np.asarray(pfa_slc.data)).argmax(), pfa_slc.data.shape)
    assert pfa_slc.range_axis_m[pfa_peak[0]] == pytest.approx(0.0)
    assert pfa_slc.cross_range_axis_m[pfa_peak[1]] == pytest.approx(0.0)

    metrics = sar.measure_impulse_response(rda_slc, (0.0, 0.0))
    assert metrics.range.pslr_db < -10.0


def test_typed_processing_stages_and_product_mismatch_errors():
    acquisition = collection()
    raw = sar.simulate_raw_normalized(acquisition, point_scene())
    compressed = sar.pulse_compress(raw)
    corrected, estimate = sar.estimate_doppler_centroid(compressed)
    range_doppler = sar.range_doppler_transform(corrected)

    assert isinstance(compressed, sar.RangeCompressedData)
    assert isinstance(range_doppler, sar.RangeDopplerData)
    assert abs(estimate) < acquisition.prf_hz / 2.0
    with pytest.raises(sar.ProductTypeError):
        sar.focus_pfa(raw)
    with pytest.raises(sar.ProductTypeError):
        sar.focus_rda(range_doppler)


def test_collection_world_origin_is_removed_at_simulator_boundary():
    center = np.array([100.0, -50.0, 20.0])
    acquisition = collection(scene_center=center)
    scene = point_scene(tuple(center))
    targets = scene.to_target_params(acquisition)
    np.testing.assert_allclose(targets.positions_m, 0.0)
    history = sar.simulate_frequency_history(acquisition, scene, noise=False)
    np.testing.assert_allclose(history.metadata["reference_point_m"], center)
    np.testing.assert_allclose(history.metadata["reference_point_local_m"], 0.0)
    slc = sar.focus_pfa(history)
    peak = np.unravel_index(np.abs(np.asarray(slc.data)).argmax(), slc.data.shape)
    assert slc.range_axis_m[peak[0]] == pytest.approx(0.0)
    assert slc.cross_range_axis_m[peak[1]] == pytest.approx(0.0)


def test_complete_obj_to_slc_workflow(tmp_path):
    obj = tmp_path / "plate.obj"
    obj.write_text(
        "\n".join(
            [
                "v -1 -1 0",
                "v 1 -1 0",
                "v 1 1 0",
                "v -1 1 0",
                "f 1 2 3 4",
            ]
        )
    )
    scene = sar.MeshScene.from_obj(obj, center=True).sample(24, seed=4)
    result = sar.simulate_mesh_to_slc(
        collection(),
        scene,
        noise=False,
        simulation_options=sar.SimulationOptions(chunk_size=8),
    )

    assert isinstance(result.raw, sar.RawData)
    assert isinstance(result.slc, sar.SLC)
    assert result.scene.provenance["source_sha256"]
    assert result.raw.metadata["scattering_model"] == "GeometricRCS"
    assert result.raw.metadata["visibility_model"] == "BVHVisibility"
    assert np.max(np.abs(np.asarray(result.slc.data))) > 0.0


def test_pluggable_response_models_apply_to_all_simulation_products():
    acquisition = collection()
    scene = point_scene()
    pulse_count = acquisition.slow_time_s.size
    rcs = sar.PrecomputedScattering(
        sar.ScattererResponse(jnp.linspace(0.5, 1.5, pulse_count)[None, :])
    )
    visibility = sar.PrecomputedVisibility(
        jnp.ones((1, pulse_count), dtype=bool)
    )
    raw = sar.simulate_raw(
        acquisition,
        scene,
        scattering=rcs,
        visibility=visibility,
        noise=False,
    )
    frequency = sar.simulate_frequency_history(
        acquisition,
        scene,
        scattering=rcs,
        visibility=visibility,
        noise=False,
    )
    deramped = sar.simulate_deramped(
        acquisition,
        scene,
        scattering=rcs,
        visibility=visibility,
        noise=False,
    )
    assert raw.data.shape == frequency.data.shape == deramped.data.shape


def test_public_snr_names_have_explicit_reference_planes():
    acquisition = collection()
    scene = point_scene()
    instantaneous = sar.estimate_instantaneous_snr(acquisition, scene)
    matched = sar.estimate_matched_filter_snr(acquisition, scene)
    coherent = sar.estimate_coherent_aperture_snr(acquisition, scene)
    assert matched > instantaneous
    assert coherent > matched


def test_collection_design_and_legacy_round_trip_preserve_sampling():
    acquisition = collection(mode="stripmap")
    legacy = acquisition.to_radar_params(noise=False)
    restored = sar.Collection.from_radar_params(legacy)
    assert restored.slow_time_s.size == legacy.num_pulses
    assert restored.radar.waveform.bandwidth_hz == pytest.approx(legacy.bandwidth_hz)

    designed = sar.CollectionDesign(
        radar=acquisition.radar,
        altitude_m=1_000.0,
        speed_mps=100.0,
        scene_center_slant_range_m=5_000.0,
        prf_hz=200.0,
        ground_range_swath_m=100.0,
        cross_range_resolution_m=10.0,
    ).build()
    assert designed.slow_time_s.size == acquisition.slow_time_s.size


def test_native_product_io_round_trip(tmp_path):
    acquisition = collection()
    slc = sar.focus_pfa(
        sar.simulate_frequency_history(acquisition, point_scene(), noise=False)
    )
    destination = sar.save_product(tmp_path / "point-slc", slc)
    restored = sar.load_product(destination, collection=acquisition)

    assert isinstance(restored, sar.SLC)
    np.testing.assert_allclose(restored.data, slc.data)
    np.testing.assert_allclose(restored.range_axis_m, slc.range_axis_m)
    np.testing.assert_allclose(
        restored.cross_range_axis_m, slc.cross_range_axis_m
    )
    assert restored.coordinate_frame.name == slc.coordinate_frame.name


def test_products_are_deeply_immutable_and_validate_collection_sampling():
    acquisition = collection()
    radar = acquisition.to_radar_params(noise=False)
    source_data = np.ones((radar.t_fast.size, radar.t_slow.size), dtype=complex)
    source_fast_time = np.asarray(radar.t_fast).copy()
    source_metadata = {"nested": [1, 2]}
    raw = sar.RawData(
        source_data,
        source_fast_time,
        np.asarray(radar.t_slow),
        acquisition,
        metadata=source_metadata,
    )

    source_data[0, 0] = 9.0
    source_fast_time[0] += 1.0
    source_metadata["nested"].append(3)
    assert raw.data[0, 0] == 1.0
    assert raw.fast_time_s[0] != source_fast_time[0]
    assert raw.metadata["nested"] == (1, 2)
    with pytest.raises(ValueError):
        raw.data[0, 0] = 4.0
    with pytest.raises(sar.ProductTypeError, match="collection"):
        sar.RawData(source_data, radar.t_fast, radar.t_slow, None)
    with pytest.raises(sar.ProductTypeError, match="fast_time_s"):
        sar.RawData(source_data, radar.t_fast[::-1], radar.t_slow, acquisition)


def test_frequency_history_rejects_slow_time_incompatible_with_collection():
    acquisition = collection()
    history = sar.simulate_frequency_history(
        acquisition, point_scene(), noise=False
    )
    with pytest.raises(sar.ProductTypeError, match="slow_time_s"):
        sar.FrequencyHistory(
            history.data,
            history.frequency_hz,
            np.asarray(history.slow_time_s)[::-1],
            acquisition,
            history.reference_point_m,
        )


def test_deramped_fast_time_product_exposes_the_active_axis():
    acquisition = collection()
    product = sar.simulate_deramped(
        acquisition,
        point_scene(),
        output="fast-time",
        noise=False,
    )
    assert product.domain == "fast-time"
    np.testing.assert_allclose(product.data_axis, product.fast_time_s)
    np.testing.assert_allclose(product.data, product.dechirped_time_data)
    assert product.fft_normalization is None


def test_native_product_rejects_an_incompatible_collection(tmp_path):
    acquisition = collection()
    slc = sar.focus_pfa(
        sar.simulate_frequency_history(acquisition, point_scene(), noise=False)
    )
    destination = sar.save_product(tmp_path / "point-slc", slc)
    incompatible = collection(center_frequency_hz=5.2e9)
    with pytest.raises(sar.ProductTypeError, match="incompatible"):
        sar.load_product(destination, collection=incompatible)


def test_native_product_rejects_an_unknown_format_version(tmp_path):
    acquisition = collection()
    raw = sar.simulate_raw(acquisition, point_scene(), noise=False)
    source = sar.save_product(tmp_path / "raw", raw)
    with np.load(source, allow_pickle=False) as archive:
        contents = {name: archive[name] for name in archive.files}
    manifest = json.loads(str(contents["manifest"]))
    manifest["version"] = 999
    contents["manifest"] = json.dumps(manifest)
    invalid = tmp_path / "future.npz"
    np.savez_compressed(invalid, **contents)

    with pytest.raises(sar.ProductTypeError, match="version"):
        sar.load_product(invalid, collection=acquisition)


@pytest.mark.parametrize("domain", ["fast-time", "range-profile"])
def test_deramped_native_io_preserves_domain_axes(tmp_path, domain):
    acquisition = collection()
    product = sar.simulate_deramped(
        acquisition,
        point_scene(),
        output=domain,
        noise=False,
    )
    destination = sar.save_product(tmp_path / f"deramped-{domain}", product)
    restored = sar.load_product(destination, collection=acquisition)

    assert restored.domain == domain
    np.testing.assert_allclose(restored.fast_time_s, product.fast_time_s)
    np.testing.assert_allclose(restored.beat_frequency_hz, product.beat_frequency_hz)
    np.testing.assert_allclose(restored.data_axis, product.data_axis)


def test_image_frames_and_processing_scaling_are_explicit():
    acquisition = collection()
    raw = sar.simulate_raw(acquisition, point_scene(), noise=False)
    slc = sar.focus_rda(raw)
    expected_range = (
        acquisition.scene_center_m - acquisition.trajectory.midpoint_m
    )
    expected_range /= np.linalg.norm(expected_range)
    np.testing.assert_allclose(slc.coordinate_frame.axes[0], expected_range)
    np.testing.assert_allclose(
        slc.coordinate_frame.axes @ slc.coordinate_frame.axes.T,
        np.eye(3),
        atol=1e-14,
    )
    assert np.linalg.det(slc.coordinate_frame.axes) == pytest.approx(1.0)
    assert "uncalibrated processing gain" in slc.signal_units
    assert slc.metadata["input_signal_units"] == raw.signal_units
    assert slc.metadata["amplitude_calibration"] == "uncalibrated processor output"


def test_mesh_rotation_is_preserved_in_provenance(tmp_path):
    obj = tmp_path / "triangle.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    scene = sar.MeshScene.from_obj(obj, rotation_matrix=rotation)
    np.testing.assert_allclose(scene.provenance["rotation_matrix"], rotation)


def test_impulse_response_can_measure_a_non_dominant_target():
    acquisition = collection()
    axis = np.arange(31, dtype=float)
    rows, columns = np.meshgrid(axis, axis, indexing="ij")
    dominant = 10.0 * np.exp(-((rows - 5.0) ** 2 + (columns - 5.0) ** 2) / 2.0)
    secondary = 4.0 * np.exp(-((rows - 22.0) ** 2 + (columns - 20.0) ** 2) / 2.0)
    slc = sar.SLC(dominant + secondary, axis, axis, acquisition)

    metrics = sar.measure_impulse_response(slc, target_position_m=(22.0, 20.0))
    assert metrics.peak_index == (22, 20)
    assert metrics.peak_coordinate_m == (22.0, 20.0)
    assert np.isfinite(metrics.range.irw_m)


def test_bvh_visibility_uses_scale_aware_pullback_by_default():
    assert sar.BVHVisibility().endpoint_pullback_m is None


@pytest.mark.parametrize("db", [False, True])
def test_space_plot_places_far_range_at_the_top(monkeypatch, db):
    monkeypatch.setattr(plt, "show", lambda: None)
    image = np.ones((3, 3), dtype=complex)
    range_axis = np.array([-2.0, 0.0, 2.0])
    cross_axis = np.array([-1.0, 0.0, 1.0])

    sar.plot_space_2d(
        image,
        range_axis_m=range_axis,
        azimuth_axis_m=cross_axis,
        db=db,
    )
    rendered = plt.gca().images[-1]
    assert rendered.origin == "lower"
    np.testing.assert_allclose(rendered.get_extent(), [-1.0, 1.0, -2.0, 2.0])
    assert plt.gca().get_ylim() == pytest.approx((-2.0, 2.0))
    plt.close()
