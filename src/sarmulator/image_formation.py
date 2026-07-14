import jax.numpy as jnp
import numpy as np

from .constants import c
from .processing import (
    azimuth_matched_filter,
    pulse_compression,
    range_curve_correction_filter,
)


def rda(ph: jnp.ndarray, radar) -> jnp.ndarray:
    """
    Range-Doppler Algorithm (RDA) for stripmap SAR image formation.

    Parameters
    ----------
    ph : jnp.ndarray, shape (n_ranges, n_pulses)
        Raw phase history data.
    radar : RadarParams
        Radar parameters object.

    Returns
    -------
    image : jnp.ndarray
        Final focused SAR image.
    """
    # 1) Range compression
    data_pc = pulse_compression(ph, radar)

    # 2) Doppler centroid removal
    # data_dc, dc_hat = remove_dc(data_pc, radar)

    # 3) Range-curve correction
    data_rc = range_curve_correction_filter(data_pc, radar)

    # 4) Azimuth matched filtering
    Ka = (2.0 * radar.platform_speed_mps**2) / (
        radar.center_wavelength_m * radar.range_grp_m
    )
    data_ac_f, image = azimuth_matched_filter(data_rc, Ka, radar)

    return image


def _interp_complex_1d(
    x_new: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
) -> jnp.ndarray:
    order = jnp.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    real = jnp.interp(x_new, x_sorted, jnp.real(y_sorted), left=0.0, right=0.0)
    imag = jnp.interp(x_new, x_sorted, jnp.imag(y_sorted), left=0.0, right=0.0)
    return real + 1j * imag


def _integer_sequence(n: int, centered: bool = False) -> np.ndarray:
    values = np.arange(n, dtype=float)
    if centered:
        values = values - (n - 1) / 2.0
    return values


def _fft_centered_sequence(n: int) -> np.ndarray:
    """Indices aligned with ``fftshift`` output, including even lengths."""

    return np.arange(n, dtype=float) - n // 2


def _pfa_support_bounds(
    num_freqs: int,
    freq_start_hz: np.ndarray,
    freq_step_hz: np.ndarray,
    azimuth_img_rad: np.ndarray,
    scale_factor: np.ndarray,
    propagation_speed_mps: float,
    bounding_box: str,
) -> tuple[float, float, float, float]:
    """Return Cartesian spatial-frequency support from every pulse."""

    last_frequency_hz = freq_start_hz + (num_freqs - 1) * freq_step_hz
    freq_min = np.minimum(freq_start_hz, last_frequency_hz)
    freq_max = np.maximum(freq_start_hz, last_frequency_hz)
    c1 = 2.0 / propagation_speed_mps
    cross_direction = np.sin(azimuth_img_rad) / scale_factor
    range_direction = np.cos(azimuth_img_rad) / scale_factor

    kx_a = c1 * freq_min * cross_direction
    kx_b = c1 * freq_max * cross_direction
    ky_a = c1 * freq_min * range_direction
    ky_b = c1 * freq_max * range_direction
    kx_min = np.minimum(kx_a, kx_b)
    kx_max = np.maximum(kx_a, kx_b)
    ky_min = np.minimum(ky_a, ky_b)
    ky_max = np.maximum(ky_a, ky_b)

    if bounding_box == "circumscribed":
        kc_min = float(np.min(kx_min))
        kc_max = float(np.max(kx_max))
        kr_min = float(np.min(ky_min))
        kr_max = float(np.max(ky_max))
    elif bounding_box == "inscribed":
        # Conservative rectangle contained in the range support shared by all
        # pulses. Its cross-range span follows the aperture angular endpoints.
        kr_min = float(np.max(ky_min))
        kr_max = float(np.min(ky_max))
        kc_at_near = kr_min * np.tan(azimuth_img_rad)
        kc_min = float(np.min(kc_at_near))
        kc_max = float(np.max(kc_at_near))
    else:
        raise ValueError("bounding_box must be 'circumscribed' or 'inscribed'.")

    if not (kr_max > kr_min and kc_max > kc_min):
        raise ValueError("PFA support has zero or negative Cartesian extent")
    return kc_min, kc_max, kr_min, kr_max


def _fft_spatial_axis(grid: np.ndarray) -> np.ndarray:
    if grid.size < 2:
        raise ValueError("PFA requires at least two samples on each axis")
    spacing = float(np.mean(np.diff(grid)))
    return _fft_centered_sequence(grid.size) / (grid.size * abs(spacing))


def _as_column3(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(3, -1)
    if arr.shape[1] != 1:
        raise ValueError(f"{name} must be a 3-vector or [3, 1] array.")
    return arr


def _platform_positions_np(radar, num_pulses: int) -> np.ndarray:
    grazing = np.arcsin(radar.platform_altitude_m / radar.range_grp_m)
    mid_pos = np.array(
        [
            -radar.range_grp_m * np.cos(grazing),
            0.0,
            radar.platform_altitude_m,
        ],
        dtype=float,
    )
    if np.size(radar.t_slow) == num_pulses:
        t_slow = np.asarray(radar.t_slow, dtype=float)
    else:
        t_slow = _integer_sequence(num_pulses, centered=True) / radar.prf_hz
    return np.stack(
        (
            np.full(num_pulses, mid_pos[0]),
            t_slow * radar.platform_speed_mps,
            np.full(num_pulses, mid_pos[2]),
        ),
        axis=0,
    )


def _unit_vector(vec: np.ndarray, axis: int = 0) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / np.maximum(norm, np.finfo(float).eps)


def _slant_plane_transform(position_sar_m: np.ndarray,
                           position_aimpt_m: np.ndarray) -> np.ndarray:
    pulse_idx = _integer_sequence(position_sar_m.shape[1], centered=True)
    sar_mid = np.array(
        [
            np.interp(0.0, pulse_idx, position_sar_m[0, :]),
            np.interp(0.0, pulse_idx, position_sar_m[1, :]),
            np.interp(0.0, pulse_idx, position_sar_m[2, :]),
        ]
    )
    aim = position_aimpt_m[:, 0]
    range_axis = _unit_vector((aim - sar_mid).reshape(3, 1), axis=0)[:, 0]

    if position_sar_m.shape[1] > 1:
        aperture_axis = position_sar_m[:, -1] - position_sar_m[:, 0]
    else:
        aperture_axis = np.array([0.0, 1.0, 0.0])
    cross_axis = aperture_axis - np.dot(aperture_axis, range_axis) * range_axis
    if np.linalg.norm(cross_axis) < np.finfo(float).eps:
        cross_axis = np.array([0.0, 1.0, 0.0])
    cross_axis = _unit_vector(cross_axis.reshape(3, 1), axis=0)[:, 0]

    normal_axis = np.cross(range_axis, cross_axis)
    normal_axis = _unit_vector(normal_axis.reshape(3, 1), axis=0)[:, 0]
    if normal_axis[2] < 0.0:
        normal_axis *= -1.0
        cross_axis *= -1.0

    return np.vstack((cross_axis, range_axis, normal_axis))


def _interp_complex_np(x_new: np.ndarray,
                       x: np.ndarray,
                       y: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    x_sorted = np.asarray(x)[order]
    y_sorted = np.asarray(y)[order]
    real = np.interp(x_new, x_sorted, np.real(y_sorted), left=0.0, right=0.0)
    imag = np.interp(x_new, x_sorted, np.imag(y_sorted), left=0.0, right=0.0)
    return real + 1j * imag


def _broadcast_pulse_axis(value, num_pulses: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size == 1:
        return np.full(num_pulses, float(arr[0]))
    if arr.size != num_pulses:
        raise ValueError(f"{name} must be scalar or have one value per pulse.")
    return arr


def _mocomp_dechirp_phist(raw_phist: np.ndarray,
                          positions_sar_m: np.ndarray,
                          position_aimpt_m: np.ndarray,
                          freq_start_hz: np.ndarray,
                          freq_step_hz: np.ndarray,
                          propagation_speed_mps: float) -> np.ndarray:
    num_freqs, num_pulses = raw_phist.shape
    ranges_delta_m = np.linalg.norm(position_aimpt_m - positions_sar_m, axis=0)
    out = np.zeros_like(raw_phist, dtype=np.complex128)
    freq_idx = _integer_sequence(num_freqs, centered=False)

    for pulse_idx in range(num_pulses):
        frequency_hz = freq_start_hz[pulse_idx] + freq_idx * freq_step_hz[pulse_idx]
        phase = (4.0 * np.pi * frequency_hz / propagation_speed_mps) * ranges_delta_m[pulse_idx]
        out[:, pulse_idx] = raw_phist[:, pulse_idx] * np.exp(1j * phase)

    return out


def _interp_indices_weights(x_new: np.ndarray,
                            x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x_sorted = np.asarray(x)[order]
    idx = np.searchsorted(x_sorted, x_new, side="right") - 1
    valid = np.logical_and(idx >= 0, idx < x_sorted.size - 1)
    valid = np.logical_and(valid, x_new > x_sorted[0])
    valid = np.logical_and(valid, x_new < x_sorted[-1])

    idx_clip = np.clip(idx, 0, x_sorted.size - 2)
    x0 = x_sorted[idx_clip]
    x1 = x_sorted[idx_clip + 1]
    weight = (x_new - x0) / np.maximum(x1 - x0, np.finfo(float).eps)
    return order[idx_clip], order[idx_clip + 1], weight, valid


def _build_pfa_plan_np(num_freqs: int,
                       num_pulses: int,
                       radar,
                       *,
                       freq_start_hz=None,
                       freq_step_hz=None,
                       position_sar_m=None,
                       position_aimpt_m=None,
                       bounding_box: str = "circumscribed",
                       focus_plane: str = "ground-plane",
                       propagation_speed_mps: float = c) -> dict:
    if position_sar_m is None:
        position_sar_m = _platform_positions_np(radar, num_pulses)
    else:
        position_sar_m = np.asarray(position_sar_m, dtype=float)
    if position_sar_m.shape != (3, num_pulses):
        raise ValueError("position_sar_m must have shape [3, num_pulses].")

    if position_aimpt_m is None:
        position_aimpt_m = np.zeros((3, 1), dtype=float)
    else:
        position_aimpt_m = _as_column3(position_aimpt_m, "position_aimpt_m")

    if freq_start_hz is None:
        freq_start_hz = radar.center_frequency_hz - 0.5 * radar.bandwidth_hz
    if freq_step_hz is None:
        freq_step_hz = radar.bandwidth_hz / num_freqs
    freq_start_hz = _broadcast_pulse_axis(freq_start_hz, num_pulses, "freq_start_hz")
    freq_step_hz = _broadcast_pulse_axis(freq_step_hz, num_pulses, "freq_step_hz")

    n_focus = np.array([[0.0], [0.0], [1.0]])
    sp_transform = _slant_plane_transform(position_sar_m, position_aimpt_m)
    n_img = sp_transform[2, :].reshape(3, 1)
    if focus_plane == "slant-plane":
        n_focus = n_img
    elif focus_plane != "ground-plane":
        raise ValueError("focus_plane must be 'ground-plane' or 'slant-plane'.")

    pulse_vec = _integer_sequence(num_pulses, centered=True)
    position_midap_m = np.array(
        [
            np.interp(0.0, pulse_vec, position_sar_m[0, :]),
            np.interp(0.0, pulse_vec, position_sar_m[1, :]),
            np.interp(0.0, pulse_vec, position_sar_m[2, :]),
        ]
    ).reshape(3, 1)
    range_midap_m = np.linalg.norm(position_aimpt_m - position_midap_m)
    grazing_rad = np.arcsin(position_midap_m[2, 0] / range_midap_m)

    p_los = position_sar_m - position_aimpt_m
    denom = float(np.dot(n_img[:, 0], n_focus[:, 0]))
    if abs(denom) < np.finfo(float).eps:
        raise ValueError("focus plane is nearly orthogonal to the image plane.")
    u_height = (n_img.T @ p_los) / denom
    p_los_img = p_los - u_height * n_focus
    range_img_m = np.linalg.norm(p_los_img, axis=0)
    range_m = np.linalg.norm(p_los, axis=0)
    scale_factor = range_m / range_img_m

    n_los_img = _unit_vector(-1.0 * (sp_transform @ p_los_img), axis=0)
    azimuth_img_rad = np.arctan2(n_los_img[0, :], n_los_img[1, :])

    kc_min, kc_max, kr_min, kr_max = _pfa_support_bounds(
        num_freqs,
        freq_start_hz,
        freq_step_hz,
        azimuth_img_rad,
        scale_factor,
        propagation_speed_mps,
        bounding_box,
    )
    ky_range_grid = np.linspace(kr_min, kr_max, num_freqs)
    kx_azimuth_grid = np.linspace(kc_min, kc_max, num_pulses)
    range_axis_m = _fft_spatial_axis(ky_range_grid)
    cross_axis_m = _fft_spatial_axis(kx_azimuth_grid)

    freq_idx = _integer_sequence(num_freqs, centered=False)
    range_i0 = np.zeros((num_freqs, num_pulses), dtype=np.intp)
    range_i1 = np.zeros_like(range_i0)
    range_weight = np.zeros((num_freqs, num_pulses), dtype=float)
    range_mask = np.zeros((num_freqs, num_pulses), dtype=bool)
    for pulse_idx in range(num_pulses):
        current_freq_axis_hz = freq_start_hz[pulse_idx] + freq_idx * freq_step_hz[pulse_idx]
        k_mag = 2.0 * current_freq_axis_hz / propagation_speed_mps
        ky_vec = k_mag * n_los_img[1, pulse_idx]
        i0, i1, weight, valid = _interp_indices_weights(ky_range_grid, ky_vec)
        range_i0[:, pulse_idx] = i0
        range_i1[:, pulse_idx] = i1
        range_weight[:, pulse_idx] = weight
        range_mask[:, pulse_idx] = valid

    tan_u_angles = np.tan(azimuth_img_rad)
    az_i0 = np.zeros((num_freqs, num_pulses), dtype=np.intp)
    az_i1 = np.zeros_like(az_i0)
    az_weight = np.zeros((num_freqs, num_pulses), dtype=float)
    az_mask = np.zeros((num_freqs, num_pulses), dtype=bool)
    for range_idx in range(num_freqs):
        kx_azimuth_keystone = ky_range_grid[range_idx] * tan_u_angles
        i0, i1, weight, valid = _interp_indices_weights(kx_azimuth_grid, kx_azimuth_keystone)
        az_i0[range_idx, :] = i0
        az_i1[range_idx, :] = i1
        az_weight[range_idx, :] = weight
        az_mask[range_idx, :] = valid

    return {
        "range_i0": range_i0,
        "range_i1": range_i1,
        "range_weight": range_weight,
        "range_mask": range_mask,
        "az_i0": az_i0,
        "az_i1": az_i1,
        "az_weight": az_weight,
        "az_mask": az_mask,
        "range_axis_m": range_axis_m,
        "grange_axis_m": range_axis_m / np.cos(grazing_rad),
        "cross_axis_m": cross_axis_m,
        "k_range_cycpm": ky_range_grid,
        "k_cross_cycpm": kx_azimuth_grid,
        "positions_sar_m": position_sar_m,
        "position_grp_m": position_aimpt_m,
        "focus_plane": focus_plane,
    }


def _apply_pfa_plan_cartesian_np(raw_phist: np.ndarray, plan: dict) -> tuple[np.ndarray, np.ndarray]:
    raw_phist = np.asarray(raw_phist, dtype=np.complex128)
    num_freqs, num_pulses = raw_phist.shape
    pulse_idx = np.arange(num_pulses)[None, :]
    range_weight = plan["range_weight"]
    phist_keystone = (
        (1.0 - range_weight) * raw_phist[plan["range_i0"], pulse_idx]
        + range_weight * raw_phist[plan["range_i1"], pulse_idx]
    )
    phist_keystone = np.where(plan["range_mask"], phist_keystone, 0.0)

    range_idx = np.arange(num_freqs)[:, None]
    az_weight = plan["az_weight"]
    phist_cart = (
        (1.0 - az_weight) * phist_keystone[range_idx, plan["az_i0"]]
        + az_weight * phist_keystone[range_idx, plan["az_i1"]]
    )
    phist_cart = np.where(plan["az_mask"], phist_cart, 0.0)
    phist_cart[np.isnan(phist_cart)] = 0.0
    return phist_cart, phist_keystone


def _apply_pfa_plan_np(raw_phist: np.ndarray, plan: dict) -> dict:
    phist_cart, phist_keystone = _apply_pfa_plan_cartesian_np(raw_phist, plan)
    image_slc = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(phist_cart)))
    return {
        "image_slc": image_slc,
        "image": image_slc,
        "focused_phist": phist_cart,
        "phist_keystone": phist_keystone,
        "range_axis_m": plan["range_axis_m"],
        "grange_axis_m": plan["grange_axis_m"],
        "cross_axis_m": plan["cross_axis_m"],
        "cross_range_axis_m": plan["cross_axis_m"],
        "k_range_cycpm": plan["k_range_cycpm"],
        "k_cross_cycpm": plan["k_cross_cycpm"],
        "k_rg_grid": plan["k_range_cycpm"],
        "k_az_grid": plan["k_cross_cycpm"],
        "positions_sar_m": plan["positions_sar_m"],
        "position_grp_m": plan["position_grp_m"],
        "focus_plane": plan["focus_plane"],
    }


def _pfa_reformat(ph: jnp.ndarray,
                  radar,
                  *,
                  freq_start_hz=None,
                  freq_step_hz=None,
                  position_sar_m=None,
                  position_aimpt_m=None,
                  bounding_box: str = "circumscribed",
                  focus_plane: str = "ground-plane",
                  apply_mocomp: bool = False,
                  input_phase_reference: str = "differential",
                  propagation_speed_mps: float = c):
    raw_phist = np.asarray(ph, dtype=np.complex128)
    if raw_phist.ndim != 2:
        raise ValueError("pfa input must be a 2-D [num_freqs, num_pulses] array.")
    num_freqs, num_pulses = raw_phist.shape

    if position_sar_m is None:
        position_sar_m = _platform_positions_np(radar, num_pulses)
    else:
        position_sar_m = np.asarray(position_sar_m, dtype=float)
    if position_sar_m.shape != (3, num_pulses):
        raise ValueError("position_sar_m must have shape [3, num_pulses].")

    if position_aimpt_m is None:
        position_aimpt_m = np.zeros((3, 1), dtype=float)
    else:
        position_aimpt_m = _as_column3(position_aimpt_m, "position_aimpt_m")

    if freq_start_hz is None:
        freq_start_hz = radar.center_frequency_hz - 0.5 * radar.bandwidth_hz
    if freq_step_hz is None:
        freq_step_hz = radar.bandwidth_hz / num_freqs
    freq_start_hz = _broadcast_pulse_axis(freq_start_hz, num_pulses, "freq_start_hz")
    freq_step_hz = _broadcast_pulse_axis(freq_step_hz, num_pulses, "freq_step_hz")

    if input_phase_reference not in {"differential", "absolute"}:
        raise ValueError(
            "input_phase_reference must be 'differential' or 'absolute'"
        )
    if apply_mocomp and input_phase_reference != "absolute":
        raise ValueError(
            "apply_mocomp=True requires absolute-range phase history; "
            "simulate_cphd already returns differential phase"
        )
    if input_phase_reference == "absolute" and not apply_mocomp:
        raise ValueError(
            "absolute-range phase history requires apply_mocomp=True"
        )

    if apply_mocomp:
        phist = _mocomp_dechirp_phist(
            raw_phist,
            position_sar_m,
            position_aimpt_m,
            freq_start_hz,
            freq_step_hz,
            propagation_speed_mps,
        )
    else:
        phist = raw_phist

    n_focus = np.array([[0.0], [0.0], [1.0]])
    sp_transform = _slant_plane_transform(position_sar_m, position_aimpt_m)
    n_img = sp_transform[2, :].reshape(3, 1)
    if focus_plane == "ground-plane":
        pass
    elif focus_plane == "slant-plane":
        n_focus = n_img
    else:
        raise ValueError("focus_plane must be 'ground-plane' or 'slant-plane'.")

    pulse_vec = _integer_sequence(num_pulses, centered=True)
    position_midap_m = np.array(
        [
            np.interp(0.0, pulse_vec, position_sar_m[0, :]),
            np.interp(0.0, pulse_vec, position_sar_m[1, :]),
            np.interp(0.0, pulse_vec, position_sar_m[2, :]),
        ]
    ).reshape(3, 1)
    range_midap_m = np.linalg.norm(position_aimpt_m - position_midap_m)
    grazing_rad = np.arcsin(position_midap_m[2, 0] / range_midap_m)

    p_los = position_sar_m - position_aimpt_m
    denom = float(np.dot(n_img[:, 0], n_focus[:, 0]))
    if abs(denom) < np.finfo(float).eps:
        raise ValueError("focus plane is nearly orthogonal to the image plane.")
    u_height = (n_img.T @ p_los) / denom
    p_los_img = p_los - u_height * n_focus
    range_img_m = np.linalg.norm(p_los_img, axis=0)
    range_m = np.linalg.norm(p_los, axis=0)
    scale_factor = range_m / range_img_m

    n_los_img = _unit_vector(-1.0 * (sp_transform @ p_los_img), axis=0)
    azimuth_img_rad = np.arctan2(n_los_img[0, :], n_los_img[1, :])

    kc_min, kc_max, kr_min, kr_max = _pfa_support_bounds(
        num_freqs,
        freq_start_hz,
        freq_step_hz,
        azimuth_img_rad,
        scale_factor,
        propagation_speed_mps,
        bounding_box,
    )
    ky_range_grid = np.linspace(kr_min, kr_max, num_freqs)
    kx_azimuth_grid = np.linspace(kc_min, kc_max, num_pulses)
    range_axis_m = _fft_spatial_axis(ky_range_grid)
    cross_axis_m = _fft_spatial_axis(kx_azimuth_grid)

    phist_keystone = np.zeros((num_freqs, num_pulses), dtype=np.complex128)
    freq_idx = _integer_sequence(num_freqs, centered=False)
    for pulse_idx in range(num_pulses):
        current_freq_axis_hz = freq_start_hz[pulse_idx] + freq_idx * freq_step_hz[pulse_idx]
        k_mag = 2.0 * current_freq_axis_hz / propagation_speed_mps
        k_vec = k_mag[None, :] * n_los_img[:, pulse_idx:pulse_idx + 1]
        ky_vec = k_vec[1, :]
        idx_good = np.logical_and(ky_range_grid > np.min(ky_vec), ky_range_grid < np.max(ky_vec))
        phist_keystone[idx_good, pulse_idx] = _interp_complex_np(
            ky_range_grid[idx_good],
            ky_vec,
            phist[:, pulse_idx],
        )

    phist_cart = np.zeros((num_freqs, num_pulses), dtype=np.complex128)
    tan_u_angles = np.tan(azimuth_img_rad)
    for range_idx in range(num_freqs):
        kx_azimuth_keystone = ky_range_grid[range_idx] * tan_u_angles
        idx_good = np.logical_and(
            kx_azimuth_grid > np.min(kx_azimuth_keystone),
            kx_azimuth_grid < np.max(kx_azimuth_keystone),
        )
        phist_cart[range_idx, idx_good] = _interp_complex_np(
            kx_azimuth_grid[idx_good],
            kx_azimuth_keystone,
            phist_keystone[range_idx, :],
        )

    phist_cart[np.isnan(phist_cart)] = 0.0
    image_slc = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(phist_cart)))

    return {
        "image_slc": jnp.asarray(image_slc),
        "image": jnp.asarray(image_slc),
        "focus_plane": focus_plane,
        "range_axis_m": jnp.asarray(range_axis_m),
        "grange_axis_m": jnp.asarray(range_axis_m / np.cos(grazing_rad)),
        "cross_axis_m": jnp.asarray(cross_axis_m),
        "cross_range_axis_m": jnp.asarray(cross_axis_m),
        "focused_phist": jnp.asarray(phist_cart),
        "cartesian_kspace": jnp.asarray(phist_cart),
        "phist_keystone": jnp.asarray(phist_keystone),
        "k_range_cycpm": jnp.asarray(ky_range_grid),
        "k_cross_cycpm": jnp.asarray(kx_azimuth_grid),
        "k_rg_grid": jnp.asarray(ky_range_grid),
        "k_az_grid": jnp.asarray(kx_azimuth_grid),
        "positions_sar_m": jnp.asarray(position_sar_m),
        "position_grp_m": jnp.asarray(position_aimpt_m),
        "azimuth_img_rad": jnp.asarray(azimuth_img_rad),
        "scale_factor": jnp.asarray(scale_factor),
        "freq_start_hz": jnp.asarray(freq_start_hz),
        "freq_step_hz": jnp.asarray(freq_step_hz),
    }


def pfa(ph: jnp.ndarray,
        radar,
        *,
        freq_start_hz=None,
        freq_step_hz=None,
        position_sar_m=None,
        position_aimpt_m=None,
        bounding_box: str = "circumscribed",
        focus_plane: str = "ground-plane",
        apply_mocomp: bool = False,
        input_phase_reference: str = "differential",
        propagation_speed_mps: float = c,
        return_dict: bool = False) -> jnp.ndarray:
    """
    Polar Format Algorithm (PFA) for spatial-frequency CPHD.

    Parameters
    ----------
    ph : jnp.ndarray, shape (n_ranges, n_pulses)
        Dechirped phase history in range spatial-frequency form. This matches
        ``SAR_Sim_HF_CPHD`` and advisor-style CPHD chips.
    radar : RadarParams
        Radar parameters object. Frequency axes and platform positions are
        derived from this object unless supplied explicitly.
    input_phase_reference : {"differential", "absolute"}, optional
        Declares whether phase already references the scene aimpoint.
        ``simulate_cphd`` is differential. Absolute phase may be compensated
        only with ``apply_mocomp=True``.
    return_dict : bool, optional
        If True, return the full PFA dictionary. Otherwise return only the
        focused complex image.

    Returns
    -------
    image : jnp.ndarray
        Focused SAR image formed via polar reformatting and a 2-D inverse FFT.
    """
    result = _pfa_reformat(
        ph,
        radar,
        freq_start_hz=freq_start_hz,
        freq_step_hz=freq_step_hz,
        position_sar_m=position_sar_m,
        position_aimpt_m=position_aimpt_m,
        bounding_box=bounding_box,
        focus_plane=focus_plane,
        apply_mocomp=apply_mocomp,
        input_phase_reference=input_phase_reference,
        propagation_speed_mps=propagation_speed_mps,
    )
    if return_dict:
        return result
    return result["image_slc"]


def pfa_debug(ph: jnp.ndarray, radar, **kwargs):
    """
    Return the intermediate PFA reformat products for debugging/visualization.
    """
    return pfa(ph, radar, return_dict=True, **kwargs)
