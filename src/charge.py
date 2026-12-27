"""Charge per unit length, dQ/dx, of hand-picked groups of hits.

A wire collects the charge a track leaves while crossing one wire pitch. The
length of track that takes depends on the angle: dx = pitch / |cos(angle)|,
the angle being between the track and the direction across the wires. So the
hits alone are not enough, the direction of the track in 3D is needed too.
It is worked out at each wire, so the track may bend.

Only for the collection plane, whose wires are vertical: the direction across
them is Z.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import detector as det

MIN_POINTS = 4          # 3D points needed to tell a direction
MIN_LENGTH_CM = 1.5     # and the length they have to span
MAX_PITCH_CM = 3.0      # above this the track runs along the wires
MIN_COS = 0.03          # dx is never more than 10 cm
MAX_SPREAD = 0.03       # distance of the points from a straight line, over
MAX_SPREAD_CM = 1.5     # its length; and in cm, both to be exceeded to warn

LOCAL_CM = 5.0          # the direction at a wire: from the points this near
END_CM = 10.0           # compared at each end, to tell which one is heavier

# How many selections the browser compares, and their colours: apart from each
# other also for the colour blind, and from the blue to red of the charge.
MAX_SELECTIONS = 3
SELECTION_COLOURS = ("#008300", "#eda100", "#e87ba4")
SELECTION_SYMBOLS = ("circle", "square", "diamond")

def hit_positions(ev, tpc):
    """The 3D position of each collection hit of a TPC, as an (n, 3) array in
    the order of `ev.hits.in_view("C0")` (or "C1"). NaN where there is none.

    Taken from the file's per-hit positions if it has them, and otherwise
    from its space points. Each of those carries the charge of the collection
    hit it was made from, which tells the hit.
    """
    hits = ev.hits.in_view(f"C{tpc}")
    out = np.full((len(hits), 3), np.nan)
    if hits.has_positions:
        xyz = np.column_stack([hits.x, hits.y, hits.z])
        good = (xyz > det.UNMATCHED_SENTINEL).all(axis=1)
        out[good] = xyz[good]
        return out

    points = ev.spacepoints()
    if not len(points) or not len(points.charge) or not len(hits):
        return out
    xyz = np.column_stack([points.x, points.y, points.z])
    # The hit of each point: equal charge, and only one such hit.
    order = np.argsort(hits.integral)
    charge = hits.integral[order]
    lo = np.searchsorted(charge, points.charge * (1 - 1e-7))
    hi = np.searchsorted(charge, points.charge * (1 + 1e-7), side="right")
    one = hi - lo == 1
    xyz, hit = xyz[one], order[lo[one]]
    wire = det.project_to_wires(xyz[:, 1], xyz[:, 2], tpc)["C"]
    near = np.abs(wire - hits.channel[hit]) < 10
    out[hit[near]] = xyz[near]
    return out


def fit_direction(points):
    """(unit vector, spread in cm) of the straight line through (n, 3)
    points. A few points far from the rest are left out."""
    keep = np.ones(len(points), bool)
    for _ in range(5):
        centre = points[keep].mean(axis=0)
        axis = np.linalg.svd(points[keep] - centre, full_matrices=False)[2][0]
        off = points - centre
        far = np.linalg.norm(off - np.outer(off @ axis, axis), axis=1)
        new = far <= max(1.0, 4.0 * np.median(far[keep]))
        if (new == keep).all() or new.sum() < MIN_POINTS:
            break
        keep = new
    return axis, float(np.sqrt(np.mean(far[keep] ** 2)))


@dataclass
class DQDX:
    """What `dqdx` returns. Charges are in ADC x tick, not calibrated."""
    tpc: int
    selected: np.ndarray        # indices in the TPC's collection hits
    n_points: int               # hits with a 3D position
    direction: np.ndarray       # unit vector (x, y, z), towards the end
    length: float               # spanned by the 3D points, cm
    spread: float               # of the 3D points about the line, cm
    n_local: int                # wires with a direction of their own
    wire: np.ndarray            # one entry per wire from here on
    dx: np.ndarray              # cm of track in front of the wire
    distance: np.ndarray        # to the end of the track, cm
    dq: np.ndarray
    dqdx: np.ndarray            # ADC x tick / cm
    end_ratio: float            # dQ/dx at the end over that at the start

    @property
    def angle(self) -> float:
        """Between the whole track and Z, across the wires, in degrees."""
        return float(np.degrees(np.arccos(min(abs(self.direction[2]), 1.0))))

    @property
    def warnings(self) -> list:
        out = []
        if self.spread > max(MAX_SPREAD_CM, MAX_SPREAD * self.length):
            out.append("The hits are far from one straight line. That is "
                       "fine if the track bends, but not if there is more "
                       "than one track in the selection.")
        if np.median(self.dx) > MAX_PITCH_CM:
            out.append("The track runs almost along the wires, so dx is very "
                       "uncertain.")
        return out


def dqdx(ev, tpc, selected) -> DQDX:
    """dQ/dx of some collection hits of a TPC: `selected` are indices, or a
    mask, in `ev.hits.in_view("C0")` (or "C1").

    The charge of all selected hits on a wire is added up and divided by the
    length of track in front of that wire, dx = pitch / |cos(angle)|. The
    angle is that of a straight line through the 3D points within LOCAL_CM of
    the wire, or through all of them where those are too few.

    A particle that stops leaves more and more charge, so the end with the
    higher dQ/dx is taken as the end of the track, at distance 0.
    ValueError if the selection does not tell a direction.
    """
    hits = ev.hits.in_view(f"C{tpc}")
    pick = np.zeros(len(hits), bool)
    selected = np.asarray(selected)
    pick[selected if selected.dtype == bool else selected.astype(int)] = True
    positions = hit_positions(ev, tpc)[pick]
    points = positions[np.isfinite(positions).all(axis=1)]
    if len(points) < MIN_POINTS:
        raise ValueError(f"Only {len(points)} of the {pick.sum()} selected "
                         "hits have a 3D position, too few to tell the "
                         "direction of the track. Select more.")
    axis, spread = fit_direction(points)
    length = float(np.ptp(points @ axis))
    if length < MIN_LENGTH_CM:
        raise ValueError("The selected piece is too short to tell the "
                         "direction of the track. Select more.")
    wire, inverse = np.unique(hits.channel[pick], return_inverse=True)
    dq = np.bincount(inverse, weights=hits.integral[pick])
    cos, n_local = _local_cosines(wire, hits.channel[pick], positions, axis)
    dx = det.WIRE_PITCH_CM / np.maximum(cos, MIN_COS)
    # From wire to wire along the track, also over wires without a hit.
    along = np.r_[0.0, np.cumsum(np.diff(wire) * (dx[1:] + dx[:-1]) / 2)]
    low, high = _ends(along, dq / dx)
    if high > low:                  # the track ends at its last wire
        distance, axis = along[-1] - along, axis * np.copysign(1, axis[2])
    else:
        distance, axis = along, axis * -np.copysign(1, axis[2])
    return DQDX(tpc=int(tpc), selected=np.where(pick)[0], n_points=len(points),
                direction=axis, length=length, spread=spread, wire=wire,
                n_local=n_local, dx=dx, distance=distance, dq=dq, dqdx=dq / dx,
                end_ratio=max(low, high) / max(min(low, high), 1e-9))


def _local_cosines(wire, channel, positions, axis):
    """|cos| of the angle between the track and Z at each of `wire`, and for
    how many it is a local one: from a line through the 3D points within
    LOCAL_CM. Where those are too few it is that of the whole track, `axis`.

    `channel` and `positions` are those of the selected hits.
    """
    good = np.isfinite(positions).all(axis=1)
    channel, points = channel[good], positions[good]
    # Where the track crosses each wire, interpolated if it has no point.
    known = np.unique(channel)
    centre = np.array([np.median(points[channel == c], axis=0) for c in known])
    centre = np.column_stack([np.interp(wire, known, c) for c in centre.T])
    cos, n_local = np.full(len(wire), abs(axis[2])), 0
    for i, here in enumerate(centre):
        near = points[np.linalg.norm(points - here, axis=1) < LOCAL_CM]
        if len(near) < MIN_POINTS:
            continue
        direction, _ = fit_direction(near)
        if np.ptp(near @ direction) >= LOCAL_CM / 2:
            cos[i], n_local = abs(direction[2]), n_local + 1
    return cos, n_local


def _ends(along, values):
    """Median of `values` at the two ends of a track: over END_CM or a third
    of it, whichever is shorter, but at least 3 wires. The median, so that a
    single delta ray does not decide."""
    size = min(END_CM, along[-1] / 3.0)
    n = max(3, int((along <= size).sum())), max(3, int(
        (along >= along[-1] - size).sum()))
    return float(np.median(values[:n[0]])), float(np.median(values[-n[1]:]))


def plot_dqdx(results, height=420):
    """dQ/dx along up to three selected pieces of track, one point per wire.
    `results` is what `dqdx` returns, or a list of those."""
    from .display import _need_plotly, _style_axes
    go, _ = _need_plotly()
    if isinstance(results, DQDX):
        results = [results]
    if len(results) > MAX_SELECTIONS:
        raise ValueError(f"At most {MAX_SELECTIONS} selections in one plot.")
    fig = go.Figure()
    for n, r in enumerate(results):
        colour, middle = SELECTION_COLOURS[n], float(np.median(r.dqdx))
        fig.add_trace(go.Scatter(
            x=r.distance, y=r.dqdx, mode="markers", legendgroup=str(n),
            name=f"{n + 1}: TPC {r.tpc}, median {middle:,.0f}",
            marker=dict(size=7, color=colour, symbol=SELECTION_SYMBOLS[n],
                        line=dict(color="white", width=0.5)),
            customdata=np.column_stack([r.wire, r.dq, r.dx]),
            hovertemplate=(f"Selection {n + 1}, channel %{{customdata[0]:.0f}}"
                           "<br>%{x:.1f} cm<br>"
                           "dQ %{customdata[1]:,.0f} ADC \u00d7 tick<br>"
                           "dx %{customdata[2]:.2f} cm<br>"
                           "dQ/dx %{y:,.0f}<extra></extra>")))
        fig.add_trace(go.Scatter(
            x=[r.distance[0], r.distance[-1]], y=[middle, middle],
            mode="lines", line=dict(color=colour, dash="dash", width=2),
            legendgroup=str(n), showlegend=False, hoverinfo="skip"))
    fig.update_layout(
        title=dict(text="<b>dQ/dx of the selected hits</b>   dashed: median",
                   x=0.01, font=dict(size=16)),
        template="plotly_white", height=height, dragmode="pan",
        font=dict(size=13, color="#333333"), showlegend=True,
        margin=dict(l=80, r=20, t=50, b=100),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0))
    _style_axes(fig)
    fig.update_xaxes(title_text="Distance to the end of the track [cm]")
    fig.update_yaxes(title_text="dQ/dx [ADC \u00d7 tick / cm]",
                     rangemode="tozero")
    return fig


def describe(results) -> str:
    """The numbers behind a list of results, as a table for printing."""
    row = "{:<3}{:<7}{:>6}{:>7}{:>8}  {:<21}{:>7}{:>19}{:>9}{:>8}{:>11}".format
    lines = [row("", "", "hits", "wires", "with 3D", "direction X, Y, Z",
                 "angle", "dx (range) [cm]", "median", "mean", "end/start")]
    for n, r in enumerate(results, start=1):
        lines.append(row(
            n, f"TPC {r.tpc}", len(r.selected), len(r.wire), r.n_points,
            "{:+.2f}, {:+.2f}, {:+.2f}".format(*r.direction),
            f"{r.angle:.0f}\u00b0", "{1:.2f} ({0:.2f}-{2:.2f})".format(
                *np.percentile(r.dx, [5, 50, 95])),
            f"{np.median(r.dqdx):,.0f}", f"{np.mean(r.dqdx):,.0f}",
            f"{r.end_ratio:.2f}"))
    lines += ["", f"dx = {det.WIRE_PITCH_CM:g} cm / cos(angle to Z), from the "
              f"direction of the track within {LOCAL_CM:g} cm of each wire:",
              "median, and the range that holds 90% of the wires. Direction "
              "and angle are those of the whole track.",
              "Median and mean dQ/dx in ADC \u00d7 tick / cm.",
              "The end of the track is the one with the higher dQ/dx. With "
              "end/start near 1 there is no telling."]
    lines += [f"Careful with {n}: {text}"
              for n, r in enumerate(results, start=1) for text in r.warnings]
    lines += [f"Note on {n}: only {r.n_local} of {len(r.wire)} wires have "
              "enough 3D points nearby, the others use the whole track."
              for n, r in enumerate(results, start=1)
              if r.n_local < 0.9 * len(r.wire)]
    return "\n".join(lines) + "\n"
