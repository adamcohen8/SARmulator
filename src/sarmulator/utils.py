from __future__ import annotations

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from .constants import c, k
from .models import RadarParams


def _resolve_image_axes(img, radar, range_axis_m, azimuth_axis_m):
    if range_axis_m is None:
        if radar is None:
            raise ValueError("provide radar or range_axis_m")
        range_axis_m = np.asarray(radar.t_fast) * c / 2.0
    if azimuth_axis_m is None:
        if radar is None:
            raise ValueError("provide radar or azimuth_axis_m")
        azimuth_axis_m = np.asarray(radar.t_slow) * radar.platform_speed_mps
    range_axis_m = np.asarray(range_axis_m)
    azimuth_axis_m = np.asarray(azimuth_axis_m)
    if range_axis_m.shape != (img.shape[0],):
        raise ValueError("range_axis_m length must match image rows")
    if azimuth_axis_m.shape != (img.shape[1],):
        raise ValueError("azimuth_axis_m length must match image columns")
    return range_axis_m, azimuth_axis_m


def plot_space_2d(img: np.ndarray, radar=None, cmap: str = 'bone', title: str = 'SAR Image | Space Domain', window: float = None, db: bool = False, *, range_axis_m=None, azimuth_axis_m=None):
    """
    Plot 2D SAR image (absolute value), axes in meters.
    X axis → Azimuth (m), Y axis → Range (m)

    window: if set, zoom to ±window meters around brightest pixel.
    """
    range_vector_m, az_vector_m = _resolve_image_axes(
        img, radar, range_axis_m, azimuth_axis_m
    )

    # Determine extent
    extent = [
        az_vector_m[0], az_vector_m[-1],      # X axis → Azimuth
        range_vector_m[0], range_vector_m[-1]  # Y axis → Range (far at top)
    ]

    if window is not None:

        brightest_range_idx, brightest_az_idx = np.unravel_index(np.argmax(np.abs(img)), img.shape)

        # Centers in **METERS**
        range_center_m = range_vector_m[brightest_range_idx]
        az_center_m = az_vector_m[brightest_az_idx]

        # **SLICES: Find start/end indices** (±window m) → **CLIPS EDGES AUTO**
        range_slice = slice(
            np.searchsorted(range_vector_m, range_center_m - window),
            np.searchsorted(range_vector_m, range_center_m + window)
        )
        az_slice = slice(
            np.searchsorted(az_vector_m, az_center_m - window),
            np.searchsorted(az_vector_m, az_center_m + window)
        )

        # **CROP: High-res sub-image**
        img_cropped = img[range_slice, az_slice]
        range_cropped = range_vector_m[range_slice]
        az_cropped = az_vector_m[az_slice]

        # **EXTENT: X=left→right, Y=near(bottom)→far(top)**
        extent = [
            az_cropped[0], az_cropped[-1],  # X: Az min→max
            range_cropped[0], range_cropped[-1]  # Y: near→far (TOP=far)
        ]

        img = img_cropped

    plt.figure(figsize=(8, 6))
    if db:
        magnitude = np.abs(img)
        display = 20.0 * np.log10(np.maximum(magnitude, np.finfo(float).tiny))
        plt.imshow(
            display, aspect='auto', cmap=cmap, extent=extent, origin='lower'
        )
    else:
        plt.imshow(
            np.abs(img), aspect='auto', extent=extent, cmap=cmap, origin='lower'
        )
    plt.xlabel('Azimuth (m)')
    plt.ylabel('Range (m)')
    plt.colorbar(label='Amplitude (dB)' if db else 'Amplitude')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_time_2d(ph: np.ndarray, radar, component: str = 'real', cmap: str = 'bone', title: str = 'Phase History | Time Domain'):
    """
    Plot 2D phase history in time domain.
    component: 'real', 'imag', or 'abs'
    """
    if component == 'real':
        data = np.real(ph)
        label = 'Real(Phase History)'
    elif component == 'imag':
        data = np.imag(ph)
        label = 'Imag(Phase History)'
    elif component == 'abs':
        data = np.abs(ph)
        label = 'Abs(Phase History)'
    else:
        raise ValueError("component must be 'real', 'imag', or 'abs'")

    plt.figure(figsize=(8, 6))
    extent = [
        radar.t_slow[0], radar.t_slow[-1],
        radar.t_fast[-1] * 1e6, radar.t_fast[0] * 1e6
    ]
    plt.imshow(data, aspect='auto', extent=extent, cmap=cmap)
    plt.xlabel('Slow Time (s)')
    plt.ylabel('Fast Time (μs)')
    plt.colorbar(label=label)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_space_1d(img: np.ndarray, radar=None, axis: str = 'range', index: int = None, window: float = None, *, range_axis_m=None, azimuth_axis_m=None):
    """
    Plot 1D cut of SAR image along range or azimuth.
    If index is None, use brightest column/row.
    If window is set, zoom to ±window meters around brightest pixel.
    """
    range_vector_m, az_vector_m = _resolve_image_axes(
        img, radar, range_axis_m, azimuth_axis_m
    )

    if axis == 'range':
        if index is None:
            index = np.argmax(np.sum(np.abs(img), axis=0))
        profile = np.abs(img[:, index])
        x_axis = range_vector_m
        x_label = 'Range (m)'
    elif axis == 'azimuth':
        if index is None:
            index = np.argmax(np.sum(np.abs(img), axis=1))
        profile = np.abs(img[index, :])
        x_axis = az_vector_m
        x_label = 'Azimuth (m)'
    else:
        raise ValueError("axis must be 'range' or 'azimuth'")

    # Determine zoom window if requested
    if window is not None:
        max_idx = np.argmax(profile)
        center = x_axis[max_idx]
        mask = (x_axis >= center - window) & (x_axis <= center + window)
        x_axis = x_axis[mask]
        profile = profile[mask]

    plt.figure(figsize=(8, 4))
    plt.plot(x_axis, profile, color='blue')
    plt.xlabel(x_label)
    plt.ylabel('Amplitude')
    plt.title(f'1D Cut | Space Domain | Axis: {axis}, Index: {index}')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_time_1d(ph: np.ndarray, radar, axis: str = 'range', index: int = None, component: str = 'real'):
    """
    Plot 1D cut of phase history along fast time (range) or slow time (azimuth).
    If index is None, use brightest column/row.
    component: 'real', 'imag', or 'abs'
    """
    if axis == 'range':
        if index is None:
            index = np.argmax(np.sum(np.abs(ph), axis=0))
        vec = ph[:, index]
        x_axis = radar.t_fast * 1e6
        x_label = 'Fast Time (μs)'
    elif axis == 'azimuth':
        if index is None:
            index = np.argmax(np.sum(np.abs(ph), axis=1))
        vec = ph[index, :]
        x_axis = radar.t_slow
        x_label = 'Slow Time (s)'
    else:
        raise ValueError("axis must be 'range' or 'azimuth'")

    if component == 'real':
        profile = np.real(vec)
        label = 'Real'
    elif component == 'imag':
        profile = np.imag(vec)
        label = 'Imag'
    elif component == 'abs':
        profile = np.abs(vec)
        label = 'Abs'
    else:
        raise ValueError("component must be 'real', 'imag', or 'abs'")

    plt.figure(figsize=(8, 4))
    plt.plot(x_axis, profile, color='red')
    plt.xlabel(x_label)
    plt.ylabel(label)
    plt.title(f'1D Cut | Time Domain | Axis: {axis}, Index: {index}')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def calc_snr_single(radar, tgt):
    """
    Post-matched-filter single-pulse SNR (dB) for the lowest-RCS target.

    Parameters
    ----------
    radar : RadarParams
        Must include:
          • transmit_power_watts
          • transmit_gain_db
          • receive_gain_db
          • center_wavelength_m
          • range_grp_m
          • system_temperature_K    (Tsys)
          • noise_figure_db         (F, in dB)
    tgt : TargetParams
        Must include rcs_dbsm (array-like).

    Returns
    -------
    float
        Energy SNR after ideal matched filtering of one pulse.
    """
    # ---------- Constants ----------
    lam = radar.center_wavelength_m          # wavelength (m)
    R   = radar.range_grp_m                  # slant range (m)

    # Lowest-RCS target (worst-case SNR)
    sigma = 10.0 ** (jnp.min(tgt.rcs_dbsm) / 10.0)

    # Antenna gains to linear scale
    Gt = 10.0 ** (radar.transmit_gain_db / 10.0)
    Gr = 10.0 ** (radar.receive_gain_db  / 10.0)

    # ---------- Received power (monostatic radar-range equation) ----------
    #   Pr = Pt * Gt * Gr * λ² * σ / ( (4π)³ R⁴ )
    P_r = (radar.transmit_power_watts * Gt * Gr *
           lam**2 * sigma) / ((4.0 * jnp.pi)**3 * R**4)

    # Matched-filter energy SNR: received pulse energy divided by N0.
    Tsys  = radar.system_temperature_K
    F_lin = 10.0 ** (radar.noise_figure_db / 10.0)
    N0 = k * Tsys * F_lin
    snr_linear = P_r * radar.pulse_width_sec / N0
    snr_db = 10.0 * jnp.log10(snr_linear + 1e-30)  # protect log(0)

    return float(snr_db)


def calc_snr_instantaneous(radar, tgt):
    """Pre-compression received-power SNR over the receiver bandwidth."""

    matched_db = calc_snr_single(radar, tgt)
    processing_gain_db = 10.0 * np.log10(
        radar.noise_bandwidth_hz * radar.pulse_width_sec
    )
    return float(matched_db - processing_gain_db)


def calc_snr_sar(radar, tgt):
    """Ideal coherent-aperture point-target SNR in decibels."""

    return float(calc_snr_single(radar, tgt) + 10.0 * np.log10(radar.num_pulses))


def nextpow2(x: int) -> int:
    """
    Return the smallest power‐of‐two >= x.
    """
    x = int(x)
    if x <= 1:
        return 1
    # bit_length trick: 1 << (n-1).bit_length() is the next pow2
    return 1 << (x - 1).bit_length()




def integer_sequence(N: int, centered: bool = False) -> np.ndarray:
    """
    dsp.integer_sequence(N, centered)

    — If centered=False, returns [0,1,2,...,N-1].
    — If centered=True, returns a length‑N sequence of integers (or floats)
      centered about zero, i.e. from −(N-1)/2 to +(N-1)/2 in steps of 1.

    Examples:
      integer_sequence(5, False) -> array([0, 1, 2, 3, 4])
      integer_sequence(5, True)  -> array([-2., -1.,  0.,  1.,  2.])
      integer_sequence(4, True)  -> array([-1.5, -0.5,  0.5,  1.5])
    """
    if not centered:
        return np.arange(N)
    # centered about zero:
    return np.arange(-(N - 1) / 2, (N - 1) / 2 + 1, 1)


def column_vector(x: np.ndarray) -> np.ndarray:
    """
    fmt.column_vector(x)

    Take a 1‑D array of shape (N,) and make it into a column vector (N,1).
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("column_vector: input must be 1-D")
    return x.reshape(-1, 1)



def plot_range_doppler_map(ph: np.ndarray,
                           radar: RadarParams,
                           n_fft: int = None,
                           window: np.ndarray = None,
                           az_axis: np.ndarray = None,
                           rg_axis: np.ndarray = None,
                           vmin: float = -40,
                           vmax: float = 0,
                           cmap: str = 'bone'):
    """
    Plot Range-Doppler map (dB scale) from phase history data.

    Parameters
    ----------
    ph : np.ndarray, shape (n_ranges, n_pulses)
        Phase history (fast time vs. slow time).
    radar : RadarParams
        Radar parameters, used for PRF and optional axis computation.
    n_fft : int, optional
        Number of points for azimuth FFT (defaults to n_pulses).
    window : np.ndarray, optional
        1-D window of length n_pulses to apply before FFT.
    az_axis : np.ndarray, optional
        Azimuth (Doppler) axis values. Defaults to Doppler frequencies (Hz).
    rg_axis : np.ndarray, optional
        Range axis values. Defaults to range bins (indices).
    vmin, vmax : float, optional
        dB display limits (default -40 to 0 dB).
    cmap : str, optional
        Matplotlib colormap (default 'bone').
    """
    n_ranges, n_pulses = ph.shape
    M = n_fft or n_pulses

    # Apply window if provided
    if window is not None:
        ph = ph * window[None, :]

    # FFT along pulses → Range–Doppler, then shift
    rd = np.fft.fft(ph, n=M, axis=1)
    rd = np.fft.fftshift(rd, axes=1)

    # Convert to dB and normalize
    S = np.abs(rd)
    S_db = 20 * np.log10(S / np.max(S + 1e-30))

    # Doppler axis
    fd = np.fft.fftshift(np.fft.fftfreq(M, d=1.0 / radar.prf_hz))

    # Default axes if not provided
    if az_axis is None:
        az_axis = fd
        x_label = 'Doppler (Hz)'
    else:
        x_label = 'Azimuth'  # Generic if custom
    if rg_axis is None:
        rg_axis = np.arange(n_ranges)
        y_label = 'Range bin'
        do_invert = False
    else:
        y_label = 'Range'
        do_invert = False  # Assume user handles orientation

    # If using default range, option to use meters (but keep as bins by default to match provided)
    # For consistency with other plots, could add a flag later if needed.

    # Plot
    plt.figure(figsize=(8, 5))
    pcm = plt.pcolormesh(az_axis, rg_axis, S_db, vmin=vmin, vmax=vmax, cmap=cmap)
    plt.colorbar(pcm, label='Amplitude (dB)')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('Range–Doppler Map')
    if do_invert:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def _point_target_cuts(image, peak_index=None):
    mag = np.abs(np.asarray(image))
    if mag.ndim != 2:
        raise ValueError("image must be a 2D array")
    if peak_index is None:
        peak_rg, peak_az = np.unravel_index(np.nanargmax(mag), mag.shape)
    else:
        peak_rg, peak_az = (int(peak_index[0]), int(peak_index[1]))
        if not (0 <= peak_rg < mag.shape[0] and 0 <= peak_az < mag.shape[1]):
            raise ValueError("peak_index is outside the image")
    return mag[:, peak_az], mag[peak_rg, :]


def _half_power_crossings(power, peak_idx=None):
    power = np.asarray(power, dtype=float)
    peak_idx = int(np.nanargmax(power)) if peak_idx is None else int(peak_idx)
    if not 0 <= peak_idx < power.size:
        raise ValueError("peak index is outside the profile")
    peak_val = float(power[peak_idx])
    if not np.isfinite(peak_val) or peak_val <= 0.0:
        return peak_idx, np.nan, np.nan

    profile = power / peak_val

    left = peak_idx
    while left > 0 and profile[left] >= 0.5:
        left -= 1
    if left == peak_idx:
        left_cross = float(peak_idx)
    elif left == 0 and profile[left] >= 0.5:
        left_cross = np.nan
    else:
        y0, y1 = profile[left], profile[left + 1]
        left_cross = left + (0.5 - y0) / (y1 - y0)

    right = peak_idx
    last = len(profile) - 1
    while right < last and profile[right] >= 0.5:
        right += 1
    if right == peak_idx:
        right_cross = float(peak_idx)
    elif right == last and profile[right] >= 0.5:
        right_cross = np.nan
    else:
        y0, y1 = profile[right - 1], profile[right]
        right_cross = (right - 1) + (0.5 - y0) / (y1 - y0)

    return peak_idx, left_cross, right_cross


def _mainlobe_bounds(power, peak_idx=None):
    power = np.asarray(power, dtype=float)
    peak_idx, left_hp, right_hp = _half_power_crossings(power, peak_idx)

    left_start = int(np.floor(left_hp)) if np.isfinite(left_hp) else peak_idx
    right_start = int(np.ceil(right_hp)) if np.isfinite(right_hp) else peak_idx

    left_bound = 0
    for idx in range(max(1, left_start), 0, -1):
        if power[idx] <= power[idx - 1] and power[idx] <= power[idx + 1]:
            left_bound = idx
            break

    right_bound = len(power) - 1
    for idx in range(min(len(power) - 2, right_start), len(power) - 1):
        if power[idx] <= power[idx - 1] and power[idx] <= power[idx + 1]:
            right_bound = idx
            break

    return left_bound, right_bound


def PSLR(image, *, peak_index=None):
    """
    Compute Peak Sidelobe Ratio (PSLR) in dB for range and azimuth cuts.

    The metric is evaluated in power. The mainlobe is excluded using the first
    local minimum on each side of the global image peak. Values use the
    sidelobe-to-peak convention, so better focused point targets are negative.
    """

    def compute_pslr(cut, cut_peak):
        power = np.abs(np.asarray(cut, dtype=float)) ** 2
        peak_val = float(power[cut_peak])
        if peak_val <= 0.0:
            return np.nan
        left, right = _mainlobe_bounds(power, cut_peak)
        sidelobes = np.concatenate((power[:left], power[right + 1:]))
        if sidelobes.size == 0:
            return np.nan
        sidelobe_peak = float(np.nanmax(sidelobes))
        return 10.0 * np.log10((sidelobe_peak + 1e-30) / (peak_val + 1e-30))

    if peak_index is None:
        magnitude = np.abs(np.asarray(image))
        peak_index = np.unravel_index(np.nanargmax(magnitude), magnitude.shape)
    rg_cut, az_cut = _point_target_cuts(image, peak_index)
    return compute_pslr(rg_cut, peak_index[0]), compute_pslr(
        az_cut, peak_index[1]
    )


def IRW(
    image,
    radar: RadarParams | None = None,
    *,
    range_axis_m=None,
    cross_range_axis_m=None,
    peak_index=None,
):
    """
    Compute Impulse Response Width (-3 dB width) in meters for range and azimuth.

    Args:
        image (jnp.ndarray): 2D complex SAR image.
        radar (RadarParams): Radar parameter object from params.py.

    Returns:
        tuple: (IRW_range_m, IRW_azimuth_m)
    """
    def width_at_half_power(cut, resolution, cut_peak):
        power = np.abs(np.asarray(cut, dtype=float)) ** 2
        _, left_cross, right_cross = _half_power_crossings(power, cut_peak)
        if not np.isfinite(left_cross) or not np.isfinite(right_cross):
            return np.nan
        return (right_cross - left_cross) * resolution

    if range_axis_m is not None:
        range_spacing = float(np.mean(np.abs(np.diff(np.asarray(range_axis_m)))))
    elif radar is not None:
        range_spacing = radar.range_pixel_m
    else:
        raise ValueError("provide radar or range_axis_m")
    if cross_range_axis_m is not None:
        cross_spacing = float(
            np.mean(np.abs(np.diff(np.asarray(cross_range_axis_m))))
        )
    elif radar is not None:
        cross_spacing = radar.azimuth_pixel_m
    else:
        raise ValueError("provide radar or cross_range_axis_m")

    if peak_index is None:
        magnitude = np.abs(np.asarray(image))
        peak_index = np.unravel_index(np.nanargmax(magnitude), magnitude.shape)
    rg_cut, az_cut = _point_target_cuts(image, peak_index)
    irw_rg_m = width_at_half_power(rg_cut, range_spacing, peak_index[0])
    irw_az_m = width_at_half_power(az_cut, cross_spacing, peak_index[1])

    return irw_rg_m, irw_az_m


def ISLR(image, alpha: float = 1.0, *, peak_index=None):
    """
    Compute Integrated Sidelobe Ratio (ISLR) in dB for range and azimuth cuts.

    Mainlobe energy is integrated between the first local minima surrounding
    the peak. Sidelobe energy is all remaining energy in the cut.
    """

    def compute_islr(cut, cut_peak):
        power = np.abs(np.asarray(cut, dtype=float)) ** 2
        left, right = _mainlobe_bounds(power, cut_peak)
        main = alpha * float(np.nansum(power[left:right + 1]))
        side = float(np.nansum(power) - np.nansum(power[left:right + 1]))
        if main <= 0.0 or side < 0.0:
            return np.nan
        return 10.0 * np.log10((side + 1e-30) / (main + 1e-30))

    if peak_index is None:
        magnitude = np.abs(np.asarray(image))
        peak_index = np.unravel_index(np.nanargmax(magnitude), magnitude.shape)
    rg_cut, az_cut = _point_target_cuts(image, peak_index)
    return compute_islr(rg_cut, peak_index[0]), compute_islr(
        az_cut, peak_index[1]
    )


def contiguous_region(above_half, peak_idx):
    """Return only the contiguous subset of above_half that contains peak_idx."""
    # Identify breaks between consecutive indices
    diffs = jnp.diff(above_half)
    # Get start/end indices of contiguous regions
    split_points = jnp.where(diffs > 1)[0] + 1
    groups = jnp.split(above_half, split_points)

    # Find which group contains the peak index
    for g in groups:
        if peak_idx in g:
            return g
    return above_half  # fallback (shouldn't happen)
