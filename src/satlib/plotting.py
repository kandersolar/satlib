
# %%
import numpy as np
from satlib._trigd import cosd, sind


def _shadow_endpoint(px, py, psza, terrain_x, terrain_y):
    # intersect the ray from (px, py) pointing away from the sun with the
    # piecewise-linear terrain.  returns the first intersection point and
    # the index of the terrain segment it lies on, or None if the ray
    # misses the terrain (e.g. the point is below ground).
    dx, dy = sind(psza), -cosd(psza)
    wx = terrain_x[:-1] - px
    wy = terrain_y[:-1] - py
    ex = np.diff(terrain_x)
    ey = np.diff(terrain_y)

    # solve (px, py) + t*(dx, dy) = (terrain_x, terrain_y) + s*(ex, ey)
    denom = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (wx * ey - wy * ex) / denom
        s = (wx * dy - wy * dx) / denom

    is_hit = (t >= 0) & (s >= 0) & (s <= 1)
    if not np.any(is_hit):
        return None
    t = np.where(is_hit, t, np.inf)
    i = np.argmin(t)
    return px + t[i] * dx, py + t[i] * dy, i


def _shaded_parts(x0, y0, x1, y1, shading_trackers, psza):
    # Find the parts of the segment (x0, y0)-(x1, y1) that are shaded by any
    # of the obstructing segments. Each point is projected onto p (across the
    # sun rays) and q (along the sun rays, increasing towards the sun); a
    # point is shaded if a shading tracker has larger q at the same p.
    sx, sy = -sind(psza), cosd(psza)  # unit vector towards the sun

    def project(px, py):
        return px * sy - py * sx, px * sx + py * sy

    p0, q0 = project(x0, y0)
    p1, q1 = project(x1, y1)
    if np.isclose(p0, p1):
        # edge-on to the sun
        return []

    parts = []
    for ox0, oy0, ox1, oy1 in shading_trackers:
        op0, oq0 = project(ox0, oy0)
        op1, oq1 = project(ox1, oy1)
        if np.isclose(op0, op1):
            continue
        lo = max(min(p0, p1), min(op0, op1))
        hi = min(max(p0, p1), max(op0, op1))
        if hi <= lo:
            continue

        # segments don't cross, so checking the middle of the overlap
        # is enough to tell which one is closer to the sun
        mid = (lo + hi) / 2
        q = q0 + (mid - p0) / (p1 - p0) * (q1 - q0)
        oq = oq0 + (mid - op0) / (op1 - op0) * (oq1 - oq0)
        if oq > q:
            u = (np.array([lo, hi]) - p0) / (p1 - p0)
            parts.append((x0 + u * (x1 - x0), y0 + u * (y1 - y0)))

    return parts


def plot_trackers(x, y, theta, collector_width, pile_height, psza=None,
                  ax=None):
    """
    Plot a cross-sectional view of single-axis tracker rows on variable terrain.

    The view looks along the tracker axes from ``axis_azimuth``, so that
    ``x`` increases to the right and positive angles are counterclockwise.
    For example, with ``axis_azimuth=180`` the view looks north, east is to
    the right, and ``theta > 0`` faces the modules west.

    Parameters
    ----------
    x : array-like
        Horizontal position of each tracker axis, in the coordinate system.
        [meters]
    y : array-like
        Ground elevation at each tracker. The terrain is visualized as
        varying linearly between trackers. [meters]
    theta : array-like
        Rotation angle of each tracker. [degrees]
    collector_width : float or array-like
        Width of each tracker table. [meters]
    pile_height : float or array-like
        Height of each tracker torque tube above the ground; vertical offset
        from ``y``. [meters]
    psza : float, optional
        Projected solar zenith angle. If provided, the shadow cast by each
        tracker onto the ground is drawn, and the parts of each module
        shaded by other modules or the terrain are highlighted. [degrees]
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If not provided, a new figure is created.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing ``ax``.
    ax : matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    theta = np.asarray(theta, dtype=float)
    collector_width = np.broadcast_to(collector_width, x.shape)
    pile_height = np.broadcast_to(pile_height, x.shape)

    # tracker axes and module edges
    hub_x = x
    hub_y = y + pile_height
    r = collector_width / 2
    left_x = hub_x - r * cosd(theta)
    left_y = hub_y - r * sind(theta)
    right_x = hub_x + r * cosd(theta)
    right_y = hub_y + r * sind(theta)

    # ground, extended a bit past the outermost trackers
    margin = np.max(collector_width)
    xlim = (x[0] - margin, x[-1] + margin)
    ax.plot([xlim[0], *x, xlim[1]], [y[0], *y, y[-1]], c="k", lw=1)

    if psza is not None and np.abs(psza) < 90:
        # extend the terrain flat far enough to catch long shadows
        far = 1e6
        terrain_x = np.concatenate([[x[0] - far], x, [x[-1] + far]])
        terrain_y = np.concatenate([[y[0]], y, [y[-1]]])

        for i in range(len(x)):
            end_left = _shadow_endpoint(left_x[i], left_y[i], psza,
                                        terrain_x, terrain_y)
            end_right = _shadow_endpoint(right_x[i], right_y[i], psza,
                                         terrain_x, terrain_y)
            if end_left is None or end_right is None:
                continue
            *hit_left, i_left = end_left
            *hit_right, i_right = end_right

            # terrain vertices between the two shadow endpoints, ordered
            # from the right endpoint to the left endpoint
            if i_right >= i_left:
                idx = np.arange(i_right, i_left, -1)
            else:
                idx = np.arange(i_right + 1, i_left + 1)

            xy = [
                (left_x[i], left_y[i]),
                (right_x[i], right_y[i]),
                hit_right,
                *zip(terrain_x[idx], terrain_y[idx]),
                hit_left,
            ]
            ax.add_patch(Polygon(xy, fc="lightgrey", ec="none", zorder=-10))

    # posts, from the ground up to the torque tube
    ax.plot(np.stack([x, x]), np.stack([y, hub_y]),
            c="dimgrey", lw=1.5, solid_capstyle="butt")
    ax.plot(np.stack([left_x, right_x]), np.stack([left_y, right_y]),
            c="tab:blue", lw=2, solid_capstyle="butt")

    if psza is not None and np.abs(psza) < 90:
        modules = list(zip(left_x, left_y, right_x, right_y))
        terrain = list(zip(terrain_x[:-1], terrain_y[:-1],
                           terrain_x[1:], terrain_y[1:]))
        for i, module in enumerate(modules):
            if cosd(theta[i] - psza) <= 0:
                # sun is behind the module
                parts = [((left_x[i], right_x[i]), (left_y[i], right_y[i]))]
            else:
                shading_trackers = modules[:i] + modules[i+1:] + terrain
                parts = _shaded_parts(*module, shading_trackers, psza)
            for part_x, part_y in parts:
                ax.plot(part_x, part_y, c="tab:red", lw=2,
                        solid_capstyle="butt", zorder=2.5)

    ax.scatter(hub_x, hub_y, c="k", s=10, zorder=3)

    ax.set_xlim(xlim)
    ax.set_aspect("equal")
    return fig, ax

