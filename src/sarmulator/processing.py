from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from jax.numpy.fft import fft, fftfreq, fftshift, ifft, ifftshift

from .constants import c
from .models import RadarParams
from .utils import integer_sequence, nextpow2


def crop_ph(ph: np.ndarray,
            radar: RadarParams,
            thresh_frac: float = 0.01):
    """
    Crop phase‑history data to only those pulses containing significant target energy.
    Returns a new RadarParams object with updated t_slow and num_pulses.

    Parameters
    ----------
    ph : np.ndarray, shape (Nr, Na)
        Fast‑time/slow‑time phase‑history matrix.
    radar : RadarParams
        Radar parameters object.
    thresh_frac : float, optional
        Fraction of peak energy used as threshold (default is 0.01).

    Returns
    -------
    ph_cropped : np.ndarray, shape (Nr, n_active)
        Phase‑history cropped to active pulses.
    updated_radar : RadarParams
        New RadarParams object with updated t_slow and num_pulses.
    """
    if ph.ndim != 2:
        raise ValueError("ph must be a two-dimensional phase-history matrix")
    if not 0.0 <= thresh_frac <= 1.0:
        raise ValueError("thresh_frac must be between 0 and 1")

    t_slow = radar.t_slow

    # Compute per-pulse energy (squared voltage) and retain one contiguous
    # interval. FFT-based azimuth processing requires uniform slow-time gaps.
    energy = np.sum(np.abs(ph) ** 2, axis=0)
    threshold = thresh_frac * energy.max()
    pulse_mask = energy > threshold
    if not np.any(pulse_mask):
        raise ValueError("no pulses exceeded the requested energy threshold")

    active = np.flatnonzero(pulse_mask)
    pulse_slice = slice(int(active[0]), int(active[-1]) + 1)
    ph_cropped = ph[:, pulse_slice]
    t_slow_cropped = t_slow[pulse_slice]
    num_pulses_cropped = t_slow_cropped.shape[0]

    # Rebuild derived values while preserving every user-supplied setting.
    updated_radar = replace(radar)

    object.__setattr__(updated_radar, "t_slow", t_slow_cropped)
    object.__setattr__(updated_radar, "num_pulses", num_pulses_cropped)

    return ph_cropped, updated_radar


def pulse_compression(ph: jnp.ndarray,
                      radar: RadarParams,
                      mode: str = "same") -> jnp.ndarray:
    """
    Perform range (pulse) compression via an LFM matched filter using JAX FFT.

    Parameters
    ----------
    ph : jnp.ndarray, shape (n_ranges, n_pulses)
        Cropped phase-history data.
    radar : RadarParams
        Radar parameters object.
    mode : str, optional
        Convolution mode ("same" or "full").

    Returns
    -------
    data_pc : jnp.ndarray
        Range-compressed data of same shape as `ph`.
    """
    # Unpack Radar
    fs = radar.sample_rate_hz
    pulse_width_sec = radar.pulse_width_sec
    chirp_rate_hzpsec = radar.chirp_rate_hz_per_sec

    # Number of taps for the matched filter
    Nmf = int(round(pulse_width_sec * fs))
    if Nmf < 1:
        raise ValueError("pulse duration must span at least one sample")

    # Exact sample-rate grid centered at zero. Endpoint-inclusive linspace
    # would have spacing pulse_width/(Nmf-1), mismatching the received chirp.
    t_mf = (jnp.arange(Nmf) - (Nmf - 1) / 2.0) / fs

    # LFM chirp matched filter
    h_rc = jnp.exp(-1j * jnp.pi * chirp_rate_hzpsec * t_mf**2)

    # Prepare for FFT-based convolution
    Nr, Na = ph.shape
    Nfft = Nr + Nmf - 1  # size of FFT

    # Pad inputs to Nfft
    ph_padded = jnp.pad(ph, ((0, Nfft - Nr), (0, 0)))
    h_rc_padded = jnp.pad(h_rc, (0, Nfft - Nmf))

    # FFTs
    PH_f = fft(ph_padded, axis=0)
    H_f = fft(h_rc_padded)[:, None]

    # Multiply in freq domain
    Y_f = PH_f * H_f

    # IFFT to time domain
    y = ifft(Y_f, axis=0)

    # Select output according to mode
    if mode == "same":
        start = (Nmf - 1) // 2
        end = start + Nr
        data_pc = y[start:end, :]
    elif mode == "full":
        data_pc = y
    else:
        raise ValueError("mode must be 'same' or 'full'")

    return data_pc


def remove_dc(data_ks: jnp.ndarray,
              radar: RadarParams) -> (jnp.ndarray, float):
    """
    Estimate and remove the Doppler centroid from slow-time data.

    The estimate is the phase of the aggregate one-lag autocorrelation. It is
    exact for a sampled complex tone and yields the circular spectral centroid
    for a distributed spectrum, within the unambiguous PRF interval.

    Parameters
    ----------
    data_ks : jnp.ndarray, shape (n_ranges, n_pulses)
        Keystoned (range‑walk corrected) phase history.
    radar : RadarParams
        Radar parameters object.

    Returns
    -------
    data_dc : jnp.ndarray, shape like data_ks
        Doppler‑centroid–compensated data.
    fdc_hat : float
        Estimated baseband Doppler centroid (Hz).
    """
    if data_ks.ndim != 2:
        raise ValueError("data_ks must be a two-dimensional matrix")
    Na = data_ks.shape[1]
    if Na < 2:
        return data_ks, 0.0

    lag_one = jnp.sum(jnp.conj(data_ks[:, :-1]) * data_ks[:, 1:])
    fdc_hat = jnp.where(
        jnp.abs(lag_one) > 0.0,
        jnp.angle(lag_one) * radar.prf_hz / (2.0 * jnp.pi),
        0.0,
    )
    tm = jnp.arange(Na) / radar.prf_hz
    phase_dc = jnp.exp(-1j * 2.0 * jnp.pi * fdc_hat * tm)
    data_dc  = data_ks * phase_dc[jnp.newaxis, :]

    return data_dc, float(fdc_hat)


def range_curve_correction_filter(data_dc: jnp.ndarray,
                                  radar: RadarParams) -> jnp.ndarray:
    """
    Apply the range-curve correction filter H_RCM_curve(fr, ta) in the
    (range-frequency, azimuth-time) domain, as per Equation 13.

    Parameters
    ----------
    data_dc : jnp.ndarray, shape (n_ranges, n_pulses)
        Doppler-centroid-corrected time-domain data.
    radar : RadarParams
        Radar parameters object.

    Returns
    -------
    data_rc : jnp.ndarray, shape (n_ranges, n_pulses)
        Range-curve-corrected time-domain data.
    """
    # Unpack radar
    sample_rate_hz = radar.sample_rate_hz
    prf_hz = radar.prf_hz
    platform_speed_mps = radar.platform_speed_mps
    range_grp_m = radar.range_grp_m  # R0

    # Constants and dimensions
    nr, na = data_dc.shape

    # 1) FFT into fr-ta domain (only along range), then shift
    S = fftshift(fft(data_dc, axis=0), axes=0)  # shape (nr, na)

    # 2) Build baseband range frequency axis (fr in Hz)
    fr = fftshift(fftfreq(nr, d=1.0 / sample_rate_hz))

    # 3) Use the radar slow-time axis when available so cropped apertures keep
    # their true time origin.
    ta = radar.t_slow if radar.t_slow.shape[0] == na else (jnp.arange(na) - (na - 1) / 2) / prf_hz

    # 4) Construct H_RCM_curve(fr, ta) per Equation 13
    H = jnp.exp(
        1j * 2 * jnp.pi * (platform_speed_mps ** 2 / (c * range_grp_m))
        * fr[:, None] * (ta[None, :] ** 2)
    )

    # 5) Apply filter and invert (IFFT along range)
    S_corr = S * H
    data_rc = ifft(ifftshift(S_corr, axes=0), axis=0)

    return data_rc


def range_walk_filter(data_rc: jnp.ndarray,
                      Vr: float,
                      radar: RadarParams) -> jnp.ndarray:
    """
    Remove range-walk from range-curve-corrected phase history. (JAX version)

    Parameters:
        data_rc : jnp.ndarray, shape (N_rg, N_az)
            Range-curve-corrected complex phase history.
        Vr      : float
            Estimated radial velocity [m/s]. Positive values increase slant
            range over slow time.
        radar   : RadarParams
            Radar parameters object (uses sample_rate_hz and t_slow).

    Returns:
        data_rw : jnp.ndarray, shape (N_rg, N_az)
            Complex phase history with range-walk removed.
    """
    if not np.isfinite(Vr):
        raise ValueError("Vr must be finite")
    if radar.t_slow.shape[0] != data_rc.shape[1]:
        raise ValueError("radar.t_slow length must match the pulse dimension")

    # 1) FFT in range (fast time) domain
    S_rg = fft(data_rc, axis=0)

    # 2) Build range-frequency axis
    N_rg, N_az = data_rc.shape
    fr = fftfreq(N_rg, d=1.0 / radar.sample_rate_hz)

    # 3) Use radar.t_slow as slow-time axis
    ta = radar.t_slow  # shape (N_az,)

    # 4) Build (f_r, t_a) filter
    # H_tr: shape (N_rg, N_az)
    H_tr = jnp.exp(1j * (4 * jnp.pi * Vr / c) * jnp.outer(fr, ta))

    # 5) Apply filter and IFFT back to time domain
    data_rw = ifft(S_rg * H_tr, axis=0)

    return data_rw


def azimuth_matched_filter(data_rc: jnp.ndarray,
                           Ka_hat: float,
                           radar: RadarParams) -> (jnp.ndarray, jnp.ndarray):
    """
    Apply an azimuthal matched filter (quadratic phase correction) in the
    Doppler-frequency domain, then form the final azimuth-compressed image via
    slow-time IFFT. (JAX version)

    Parameters
    ----------
    data_rm : jnp.ndarray, shape (n_ranges, n_pulses)
        Range-curvature-corrected data in the azimuth-time domain.
    Ka_hat : float
        Estimated Doppler chirp rate (Hz/s).
    radar : RadarParams
        Radar parameters object.

    Returns
    -------
    data_ac : jnp.ndarray, shape (n_ranges, n_pulses)
        Azimuth-frequency-domain data after phase correction.
    img_final : jnp.ndarray, shape (n_ranges, n_pulses)
        Final focused image obtained by IFFT along azimuth.
    """
    if not np.isfinite(Ka_hat) or Ka_hat == 0.0:
        raise ValueError("Ka_hat must be finite and nonzero")

    # Unpack radar
    _, num_pulses = data_rc.shape
    num_fft = num_pulses

    # 1) FFT along azimuth, centered
    data_rc_f = fftshift(fft(ifftshift(data_rc, axes=1), num_fft, axis=1), axes=1)

    # 2) Build Doppler frequency axis
    prf_hz = radar.prf_hz
    doppler_axis_hz = fftshift(fftfreq(num_pulses, d=1.0 / prf_hz))

    # 3) Quadratic phase correction (matched filter)
    phase_ac = jnp.exp(-1j * (jnp.pi / Ka_hat) * doppler_axis_hz**2.0)
    data_ac_f = data_rc_f * phase_ac[jnp.newaxis, :]

    # 4) Inverse FFT along azimuth (slow time), centered
    img_final = fftshift(ifft(ifftshift(data_ac_f, axes=1), num_fft, axis=1), axes=1)

    # Exit function
    return data_ac_f, img_final


def sinc_interp(inp, x_in, x_new, N, win):
    """
    Sinc-based (band-limited) interpolation.
    inp   : 1D array of input samples
    x_in  : 1D array of sample positions (uniformly spaced)
    x_new : 1D array of desired sample positions (uniform spacing)
    N     : filter order (odd integer), in units of max(dx_in,dx_out)
    win   : 1 to enable Hamming window on kernel, 0 to skip windowing

    returns (out, x_out) where
      x_out is a subset of x_new that could be safely interpolated,
      out   are the corresponding interpolated values.
    """
    #--- sanity checks -----------------------------
    if N % 2 == 0:
        raise ValueError(f"sinc_interp: filter order N={N} must be odd")
    if inp.ndim != 1 or x_in.ndim != 1:
        raise ValueError("sinc_interp: inp and x_in must be 1D")
    if x_in.size != inp.size:
        raise ValueError("sinc_interp: x_in and inp must be same length")
    # uniform spacing?
    dx_in  = x_in[1] - x_in[0]
    dx_out = x_new[1] - x_new[0]
    # half‐length of kernel in samples
    Nhalf = (N - 1) // 2
    # choose larger spacing to set bandwidth
    delta = max(dx_in, dx_out)

    # figure which x_new can be interpolated without running off the ends
    valid = np.where(
        (x_new - Nhalf*delta >= x_in[0]) &
        (x_new + Nhalf*delta <= x_in[-1])
    )[0]
    if valid.size == 0:
        return np.array([]), np.array([])

    x_out = x_new[valid]
    out   = np.zeros(x_out.shape, dtype=inp.dtype)

    # main loop: one output sample at a time
    eps = np.finfo(float).eps
    for idx, xc in enumerate(x_out):
        # determine which input samples feed this kernel:
        lo = xc - Nhalf*delta
        hi = xc + Nhalf*delta
        rel_ix = np.nonzero((x_in >= lo) & (x_in <= hi))[0]
        x_rel   = x_in[rel_ix] - xc
        # avoid zero‐division in sinc
        zero_locs = np.isclose(x_rel, 0.0)
        if zero_locs.any():
            x_rel[zero_locs] = eps

        # ideal sinc kernel in continuous time:
        #   h(t) = sin(pi*t/del)/(pi*t/del)
        h = np.sinc(x_rel / delta)

        # optional Hamming window of same length:
        if win:
            # continuous‐time Hamming: w(t)=0.54+0.46*cos(pi*t/del)
            # Richards divides by (Nhalf+1) to scale the cos argument:
            w = 0.54 + 0.46 * np.cos(np.pi * (x_rel/delta) / (Nhalf+1))
            h *= w

        # normalize kernel area:
        h /= h.sum()

        # accumulate:
        out[idx] = np.dot(inp[rel_ix], h)

    return out, x_out


def keystone_transform_richards(cphd_time_matrix,
                                radar: RadarParams,
                                sinc_order: int = 11,
                                doppler_ambiguity=0):
    '''
    This function implements the Keystone Transform that is used for range walk correction. Range walk occurs when the target traverses over
    multiple range bins during the coherent processing interval.
    '''

    if doppler_ambiguity != 0:
        raise NotImplementedError(
            "nonzero Doppler ambiguity correction is not yet validated; "
            "pre-compensate the ambiguity before the keystone transform"
        )

    #Unpack Radar
    center_frequency_hz = radar.center_frequency_hz
    sample_rate_hz = radar.sample_rate_hz

    # complex-valued phase history matrix
    dims_cphd = np.shape(cphd_time_matrix)
    if len(dims_cphd) > 2:
        raise ValueError("<error: keystone_transform> input must be a phase history matrix, not a radar data cube...")

    # number of range bins and pulses
    num_ranges = dims_cphd[0]
    num_range_fft = int(nextpow2(num_ranges))
    num_pulses = dims_cphd[1]
    pulse_index = integer_sequence(num_pulses, True)

    # convert to fast-time frequency/slow-time matrix
    rngfreq_slowtime_matrix = np.fft.fftshift(np.fft.fft(cphd_time_matrix, num_range_fft, 0), 0)
    #rngfreq_baseband_hz = column_vector(integer_sequence(num_range_fft, True)) * (
                #sample_rate_hz / num_range_fft)

    # build true baseband frequencies, then shift them to match fftshifted data
    freqs = np.fft.fftfreq(num_range_fft, d=1 / sample_rate_hz)  # array of [0, +, –, …]
    rngfreq_baseband_hz = np.fft.fftshift(freqs)[:, None]  # now it runs –Fs/2→+Fs/2

    # keystone transformation
    keystone_matrix = np.zeros((num_range_fft, num_pulses), dtype='complex')
    for ii in range(0, num_range_fft):

        scale_val = float(
            center_frequency_hz / (center_frequency_hz + rngfreq_baseband_hz[ii, 0])
        )

        y_tmp, x_tmp = sinc_interp(rngfreq_slowtime_matrix[ii, :], pulse_index, scale_val * pulse_index,
                                                sinc_order, 1)

        mi = np.size(y_tmp)
        dm = num_pulses - mi
        new_index = np.arange(int(dm / 2), int(dm / 2 + mi))

        # after sinc_interp:
        order = np.argsort(x_tmp)
        y_sorted = y_tmp[order]
        # ensure new_index is ascending
        new_index = np.sort(new_index)
        keystone_matrix[ii, new_index] = y_sorted

        # keystone transformed range slice
        #new_index = np.arange(int(1 + dm / 2 - 1), int(1 + dm / 2 + mi - 1), 1)
        #keystone_matrix[ii, new_index] = y_tmp

    # convert back to fast-time/slow-time matrix and retain the first num_ranges bins along the range dimension
    cphd_corrected_matrix = np.fft.ifft(np.fft.ifftshift(keystone_matrix, 0), num_range_fft, 0)
    cphd_corrected_matrix = cphd_corrected_matrix[0:num_ranges, :]

    # exit function
    return cphd_corrected_matrix


def pulse_compress(raw, *, mode: str = "same"):
    """Pulse-compress a typed raw product and preserve its physical axes."""

    from .errors import ProductTypeError
    from .products import NormalizedRawData, RangeCompressedData, RawData

    if not isinstance(raw, (RawData, NormalizedRawData)):
        raise ProductTypeError("pulse_compress requires RawData or NormalizedRawData")
    radar = raw.collection.to_radar_params(noise=False)
    data = pulse_compression(jnp.asarray(raw.data), radar, mode=mode)
    if mode == "same":
        range_m = np.asarray(raw.fast_time_s) * c / 2.0 - radar.range_grp_m
    else:
        spacing = c / (2.0 * radar.sample_rate_hz)
        start = float(np.asarray(raw.fast_time_s)[0] * c / 2.0 - radar.range_grp_m)
        filter_length = round(radar.pulse_width_sec * radar.sample_rate_hz)
        start -= 0.5 * (filter_length - 1) * spacing
        range_m = start + np.arange(data.shape[0]) * spacing
    return RangeCompressedData(
        data=data,
        range_m=range_m,
        slow_time_s=raw.slow_time_s,
        collection=raw.collection,
        signal_units=(
            "sqrt(W) with uncalibrated processing gain"
            if raw.signal_units.startswith("sqrt(W)")
            else "normalized complex amplitude with uncalibrated processing gain"
        ),
        metadata={
            "processing_stage": "range-compressed",
            "convolution_mode": mode,
            "source_product": type(raw).__name__,
            "input_signal_units": raw.signal_units,
            "amplitude_calibration": "uncalibrated processor output",
            "matched_filter_normalization": "unnormalized",
        },
    )


def estimate_doppler_centroid(product):
    """Estimate Doppler centroid from a typed range-compressed product."""

    from .errors import ProductTypeError
    from .products import RangeCompressedData

    if not isinstance(product, RangeCompressedData):
        raise ProductTypeError(
            "estimate_doppler_centroid requires RangeCompressedData"
        )
    radar = product.collection.to_radar_params(noise=False)
    corrected, estimate_hz = remove_dc(jnp.asarray(product.data), radar)
    return (
        RangeCompressedData(
            data=corrected,
            range_m=product.range_m,
            slow_time_s=product.slow_time_s,
            collection=product.collection,
            signal_units=product.signal_units,
            metadata={
                **dict(product.metadata),
                "doppler_centroid_removed_hz": estimate_hz,
            },
        ),
        estimate_hz,
    )


def range_doppler_transform(product):
    """Transform typed range-compressed data into range-Doppler coordinates."""

    from .errors import ProductTypeError
    from .products import RangeCompressedData, RangeDopplerData

    if not isinstance(product, RangeCompressedData):
        raise ProductTypeError("range_doppler_transform requires RangeCompressedData")
    pulse_count = np.asarray(product.data).shape[1]
    data = jnp.fft.fftshift(jnp.fft.fft(product.data, axis=1), axes=1)
    doppler_axis_hz = np.fft.fftshift(
        np.fft.fftfreq(pulse_count, d=1.0 / product.collection.prf_hz)
    )
    return RangeDopplerData(
        data=data,
        range_axis_m=product.range_m,
        doppler_axis_hz=doppler_axis_hz,
        collection=product.collection,
        signal_units=product.signal_units,
        metadata={
            **dict(product.metadata),
            "processing_stage": "range-doppler",
            "azimuth_fft_normalization": "backward",
        },
    )
