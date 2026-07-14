"""Platform and target trajectory helpers shared by SAR simulators."""

from __future__ import annotations

import jax.numpy as jnp

from .models import RadarParams, TargetParams


def platform_positions(
    radar: RadarParams,
    t_slow: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return default monostatic platform positions with shape ``[3, pulse]``.

    The current trajectory is straight and constant velocity along positive
    ``y``. The midpoint is chosen from platform altitude and ground-range scene
    center, placing the scene reference at the origin.
    """

    if t_slow is None:
        t_slow = radar.t_slow
    t_slow = jnp.asarray(t_slow)
    if t_slow.ndim != 1:
        raise ValueError("t_slow must be one-dimensional")

    grazing = jnp.arcsin(radar.platform_altitude_m / radar.range_grp_m)
    mid_position = jnp.array(
        [
            -radar.range_grp_m * jnp.cos(grazing),
            0.0,
            radar.platform_altitude_m,
        ]
    )
    return jnp.stack(
        (
            jnp.full(t_slow.size, mid_position[0]),
            t_slow * radar.platform_speed_mps,
            jnp.full(t_slow.size, mid_position[2]),
        ),
        axis=0,
    )


def target_positions(
    targets: TargetParams,
    t_slow: jnp.ndarray,
) -> jnp.ndarray:
    """Propagate constant-acceleration targets to shape ``[3, target, pulse]``."""

    t_slow = jnp.asarray(t_slow)
    if t_slow.ndim != 1:
        raise ValueError("t_slow must be one-dimensional")
    time = t_slow[None, :]
    return (
        targets.positions_m[:, :, None]
        + targets.velocities_mps[:, :, None] * time
        + 0.5 * targets.accelerations_mps2[:, :, None] * time**2
    )
