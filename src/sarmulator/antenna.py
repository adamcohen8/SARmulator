"""Shared antenna voltage-pattern models."""

from __future__ import annotations

import jax.numpy as jnp

from .models import RadarParams

_SINC_HALF_POWER_ARGUMENT = 0.4429464706894517
_SPHERICAL_APERTURE_HALF_POWER_ARGUMENT = 1.8148229770012294


def antenna_voltage(
    theta_rad: jnp.ndarray,
    radar: RadarParams,
    *,
    beamwidth_rad: float | None = None,
) -> jnp.ndarray:
    """Evaluate the configured one-way antenna voltage pattern.

    Parameters
    ----------
    theta_rad
        Off-boresight angle in radians.
    radar
        Radar configuration containing the pattern name and beamwidth.

    Returns
    -------
    jnp.ndarray
        Nonnegative voltage gain with the same shape as ``theta_rad``.
    """

    theta_rad = jnp.asarray(theta_rad)
    theta_3db = (
        radar.beamwidth_rad if beamwidth_rad is None else beamwidth_rad
    ) / 2.0

    if radar.antenna_pattern == "binary":
        return (theta_rad <= theta_3db).astype(jnp.float32)
    if radar.antenna_pattern == "parabolic":
        argument = (
            _SPHERICAL_APERTURE_HALF_POWER_ARGUMENT * theta_rad / theta_3db
        )
        safe_argument = jnp.where(argument < 1e-6, 1.0, argument)
        pattern = 3.0 * (
            jnp.sin(safe_argument)
            - safe_argument * jnp.cos(safe_argument)
        ) / safe_argument**3
        return jnp.where(argument < 1e-6, 1.0, jnp.abs(pattern))
    if radar.antenna_pattern == "gaussian":
        return jnp.exp(
            -(jnp.log(2.0) / 2.0) * (theta_rad / theta_3db) ** 2
        )
    if radar.antenna_pattern == "spotlight":
        # Spotlight describes steering, handled by ``off_boresight_angle``.
        # Use a finite Gaussian beam about that steered boresight.
        return jnp.exp(
            -(jnp.log(2.0) / 2.0) * (theta_rad / theta_3db) ** 2
        )
    return jnp.abs(
        jnp.sinc(_SINC_HALF_POWER_ARGUMENT * theta_rad / theta_3db)
    )


def _boresight_vectors(
    platform_position_m: jnp.ndarray,
    radar: RadarParams,
    spotlight_aimpoint_m: jnp.ndarray | None,
) -> jnp.ndarray:
    if radar.spotlight_mode or radar.antenna_pattern == "spotlight":
        aimpoint = (
            jnp.zeros(3)
            if spotlight_aimpoint_m is None
            else jnp.asarray(spotlight_aimpoint_m)
        )
        boresight = aimpoint[:, None] - platform_position_m
    else:
        grazing = jnp.arcsin(radar.platform_altitude_m / radar.range_grp_m)
        fixed = jnp.array([jnp.cos(grazing), 0.0, -jnp.sin(grazing)])
        boresight = jnp.broadcast_to(fixed[:, None], platform_position_m.shape)
    return boresight / jnp.maximum(
        jnp.linalg.norm(boresight, axis=0, keepdims=True), 1e-15
    )


def off_boresight_angle(
    relative_target_m: jnp.ndarray,
    platform_position_m: jnp.ndarray,
    radar: RadarParams,
    *,
    spotlight_aimpoint_m: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return target off-boresight angles for stripmap or spotlight steering.

    ``relative_target_m`` has shape ``[3, target, pulse]`` and platform
    positions have shape ``[3, pulse]``. Stripmap uses a fixed broadside look
    direction. Spotlight steers the beam center toward an aimpoint, which
    defaults to the scene origin.
    """

    relative_target_m = jnp.asarray(relative_target_m)
    platform_position_m = jnp.asarray(platform_position_m)
    boresight = _boresight_vectors(
        platform_position_m, radar, spotlight_aimpoint_m
    )
    target_direction = relative_target_m / jnp.maximum(
        jnp.linalg.norm(relative_target_m, axis=0, keepdims=True), 1e-15
    )
    dot = jnp.einsum("itp,ip->tp", target_direction, boresight)
    cross = jnp.cross(
        jnp.moveaxis(target_direction, 0, -1),
        jnp.moveaxis(boresight[:, None, :], 0, -1),
    )
    cross_norm = jnp.linalg.norm(cross, axis=-1)
    return jnp.arctan2(cross_norm, jnp.clip(dot, -1.0, 1.0))


def antenna_two_way_voltage(
    relative_target_m: jnp.ndarray,
    platform_position_m: jnp.ndarray,
    radar: RadarParams,
    *,
    spotlight_aimpoint_m: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate separable azimuth/elevation monostatic voltage response."""

    relative_target_m = jnp.asarray(relative_target_m)
    platform_position_m = jnp.asarray(platform_position_m)
    boresight = _boresight_vectors(
        platform_position_m, radar, spotlight_aimpoint_m
    )
    target_direction = relative_target_m / jnp.maximum(
        jnp.linalg.norm(relative_target_m, axis=0, keepdims=True), 1e-15
    )

    flight_axis = jnp.array([0.0, 1.0, 0.0])[:, None]
    azimuth_axis = flight_axis - boresight * jnp.sum(
        flight_axis * boresight, axis=0, keepdims=True
    )
    azimuth_axis = azimuth_axis / jnp.maximum(
        jnp.linalg.norm(azimuth_axis, axis=0, keepdims=True), 1e-15
    )
    elevation_axis = jnp.cross(
        jnp.moveaxis(boresight, 0, -1),
        jnp.moveaxis(azimuth_axis, 0, -1),
    )
    elevation_axis = jnp.moveaxis(elevation_axis, -1, 0)

    forward = jnp.einsum("itp,ip->tp", target_direction, boresight)
    azimuth_component = jnp.einsum(
        "itp,ip->tp", target_direction, azimuth_axis
    )
    elevation_component = jnp.einsum(
        "itp,ip->tp", target_direction, elevation_axis
    )
    azimuth_angle = jnp.abs(jnp.arctan2(azimuth_component, forward))
    elevation_angle = jnp.abs(jnp.arctan2(elevation_component, forward))
    one_way = antenna_voltage(
        azimuth_angle, radar, beamwidth_rad=radar.beamwidth_rad
    ) * antenna_voltage(
        elevation_angle,
        radar,
        beamwidth_rad=radar.elevation_beamwidth_rad,
    )
    return one_way**2
