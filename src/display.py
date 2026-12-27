"""Event display: turning one readout of a LArTPC into pictures.

A LArTPC gives you three 2D views of the same 3D event, one per wire plane,
plus the arrival time of the ionisation. These functions draw those views,
the 3D projections, the stopping power, and the scintillation light.

Every function returns a matplotlib Figure, so in a notebook you can just
call it and the picture appears.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import uproot
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from . import detector as det
from .io import (get_flash_min_pe, show_true_particles as _truth_particles,
                 show_true_vertex as _truth)

CHARGE_CMAP = "viridis"
LIGHT_CMAP = "plasma"
# Deliberately distinct from the PID template colours below.
TRACK_COLORS = ["black", "deeppink", "teal", "saddlebrown", "slateblue"]


def _close_and_return(fig):
    """Hand a figure back without the notebook drawing it twice.

    With %matplotlib inline, every figure still open at the end of a cell
    is drawn, and the cell's returned Figure is drawn again. Closing it
    here leaves only the returned object, so it appears once. savefig()
    still works on a closed figure.
    """
    plt.close(fig)
    return fig


def use_notebook_style():
    """Readable defaults for a notebook on a projector."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    })


# ------------------------------------------------ flash X tolerance band
# Half-width of the band drawn around a flash's reconstructed X centre.
FLASH_X_TOL_CM = 10.0
FLASH_BAND_COLOUR = "deepskyblue"


def _beam_flash_index(fl, ev):
    """The flash belonging to the beam interaction: nearest the true
    interaction time (else the trigger); among flashes sharing that time,
    the brightest, since each TPC reconstructs its own."""
    t0 = ev.true_time_us
    t0 = float(t0) if np.isfinite(t0) else 0.0
    near = np.where(np.abs(fl.time - t0) < 0.5)[0]
    if not len(near):
        near = np.array([int(np.argmin(np.abs(fl.time - t0)))])
    return int(near[np.argmax(fl.total_pe[near])])


def flash_band(ev, flash, min_pe=None):
    """The drift region a flash allows: its OpFlash X centre +/- 10 cm.

    `flash` is a flash number (counted after the TotalPE cut, `min_pe`),
    "beam" or "brightest". Returns None when there is no such flash or the
    file has no X centre; otherwise a dict with

        index, x_centre, x (lo, hi) in cm, tpc,
        time (lo, hi) in us -- when charge from that slab reaches the
        anode: t_flash + (anode - |x|) / v_drift -- and label.

    The band is clipped to the flash's own TPC, between cathode and anode.
    """
    if flash is None:
        return None
    fl = ev.flashes_above(min_pe)
    if not len(fl):
        return None
    if flash == "beam":
        i = _beam_flash_index(fl, ev)
    elif flash == "brightest":
        i = fl.brightest()
    else:
        i = int(flash)
        if not 0 <= i < len(fl):
            return None
    if i >= len(fl.x) or not np.isfinite(fl.x[i]):
        return None
    tol = FLASH_X_TOL_CM
    xc = float(fl.x[i])
    sign = 1.0 if xc > 0 else -1.0
    a, v = det.ANODE_X_CM, det.DRIFT_VELOCITY_CM_PER_US
    d_lo = min(max(abs(xc) - tol, 0.0), a)     # |x| range, inside the TPC
    d_hi = min(max(abs(xc) + tol, 0.0), a)
    x_lo, x_hi = sorted((sign * d_lo, sign * d_hi))
    t0 = float(fl.time[i])
    return dict(index=i, x_centre=xc, x=(x_lo, x_hi), tpc=int(xc > 0),
                time=(t0 + (a - d_hi) / v, t0 + (a - d_lo) / v),
                label=f"flash {i} X = {xc:+.0f} $\\pm$ {tol:g} cm")


# The rotatable 3D view and the 2D projections draw a flash as nested
# ellipsoid shells, at these multiples of its widths; overlapping, they fade outwards.
FLASH_SHELLS = (0.5, 1.0, 1.5)
FLASH_SHELL_OPACITY = 0.13


def _ellipsoid_mesh(centre, radii, limits, n_theta=24, n_phi=36):
    """Ellipsoid as (z, x, y, i, j, k) for a plotly Mesh3d in the 3D
    display's (Z, X, Y) order. `centre`, `radii` and `limits` are per
    (x, y, z); whatever sticks out of `limits` is flattened onto them."""
    th = np.linspace(0, np.pi, n_theta + 1)
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    th, ph = (a.ravel() for a in np.meshgrid(th, ph, indexing="ij"))
    unit = (np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph))
    x, y, z = (np.clip(c + r * u, *lim)
               for c, r, u, lim in zip(centre, radii, unit, limits))
    # Two triangles per (theta, phi) cell, wrapping round in phi.
    row, col = (a.ravel() for a in np.meshgrid(
        np.arange(n_theta), np.arange(n_phi), indexing="ij"))
    nxt = (col + 1) % n_phi
    p00, p01 = row * n_phi + col, row * n_phi + nxt
    p10, p11 = p00 + n_phi, p01 + n_phi
    return (z, x, y, np.r_[p00, p01], np.r_[p10, p10], np.r_[p01, p11])


def _flash_ellipsoid(ev, band, min_pe=None):
    """The flash of `band` (from `flash_band`) as nested ellipsoids.

    Centred on the OpFlash X/Y/Z centre, with 1-sigma radii of `FLASH_X_TOL_CM`
    along the drift and the flash's Y and Z widths, and clipped to the
    flash's own TPC. None if the centre or the widths are unknown.
    """
    if band is None:
        return None
    fl, i = ev.flashes_above(min_pe), band["index"]
    tol = FLASH_X_TOL_CM
    centre = np.array([band["x_centre"], fl.y[i], fl.z[i]])
    # A flash seen by a single PMT has no spread; it is still a PMT wide.
    r_pmt = det.PMT_DIAMETER_CM / 2.0
    sigma = np.array([tol, np.maximum(fl.y_width[i], r_pmt),
                      np.maximum(fl.z_width[i], r_pmt)])
    if not (np.isfinite(centre).all() and np.isfinite(sigma).all()):
        return None
    xlim = sorted((det.CATHODE_X_CM,
                   (1 if band["tpc"] else -1) * det.ANODE_X_CM))
    limits = (xlim, det.ACTIVE_VOLUME["y"], det.ACTIVE_VOLUME["z"])
    return dict(
        index=i, centre=centre, sigma=sigma, limits=limits,
        shells=[_ellipsoid_mesh(centre, s * sigma, limits)
                for s in FLASH_SHELLS],
        text="<br>".join(
            [f"flash {i}: {fl.total_pe[i]:.0f} PE, t = {fl.time[i]:.2f} us"]
            + [f"{a} = {c:+.0f} \u00b1 {w:.0f} cm"
               for a, c, w in zip("XYZ", centre, sigma)]))


def _flash_ellipses(blob, ha, va):
    """Outlines (h, v) of the shells of `_flash_ellipsoid` on a projection."""
    a, b = "xyz".index(ha), "xyz".index(va)
    ph = np.linspace(0, 2 * np.pi, 121)
    for s in FLASH_SHELLS:
        yield (np.clip(blob["centre"][a] + s * blob["sigma"][a] * np.cos(ph),
                       *blob["limits"][a]),
               np.clip(blob["centre"][b] + s * blob["sigma"][b] * np.sin(ph),
                       *blob["limits"][b]))


def _draw_flash_ellipse(ax, blob, ha, va):
    """Project the ellipsoid of `_flash_ellipsoid` on the (ha, va) plane:
    the same shells, clipped the same way."""
    if blob is None:
        return
    for n, (h, v) in enumerate(_flash_ellipses(blob, ha, va)):
        ax.fill(h, v, color=FLASH_BAND_COLOUR, alpha=0.18, lw=0, zorder=1,
                label=f"flash {blob['index']}" if n == 0 else None)


# --------------------------------------------------------- true particles
def _particles(ev, show=None):
    """The true particles to draw: none unless `show` or the global is on."""
    return ev.true_particles() if _truth_particles(show) else []


def _particle_colour(p):
    """The colour of a true particle, in its arrow and its label."""
    return SPECIES_COLOURS[det.particle_species(p.pdg)]


def _one_line_each(labels):
    """Matplotlib texts have one colour each: [(text, colour)], one text per
    label, to write at the same place. Empty lines keep them apart."""
    n = len(labels)
    return [("\n" * i + text + "\n" * (n - 1 - i), colour)
            for i, (text, colour) in enumerate(labels)]


def _labels_by_start(parts):
    """Particle labels grouped by starting point, each with the colour of its
    arrow: {(x, y, z): [(label, colour)]}.

    With several interactions on show each list is headed by the number of
    its own, and has one line per kind of particle, to cover less."""
    starts = {}
    for p in parts:
        starts.setdefault(tuple(p.start), []).append(p)
    if len({p.interaction for p in parts}) < 2:
        return {at: [(p.label, _particle_colour(p)) for p in own]
                for at, own in starts.items()}
    out = {}
    for at, own in starts.items():
        kinds, colours = {}, {}
        for p in own:
            symbol, energy = p.label.split(" ", 1)
            colours[symbol] = _particle_colour(p)
            kinds.setdefault(symbol, []).append(energy.removesuffix(" MeV"))
        k = own[0].interaction
        out[at] = ([(f"Interaction {k + 1}", "#222222")]
                   if k is not None else []) + [
            (f"{symbol} {', '.join(e)} MeV", colours[symbol])
            for symbol, e in kinds.items()]
    return out


def _particle_groups(parts, project):
    """Where to write the true particles: [(h, v, labels)], one entry per
    starting point that is on the axes. `project` turns (n, 3) points into
    axes coordinates, dropping any that do not belong on it."""
    out = []
    for start, labels in _labels_by_start(parts).items():
        h, v = project(np.array([start]))
        if len(h):
            out.append((float(h[0]), float(v[0]), labels))
    return out


def _draw_particles(ax, parts, project, shrink=1.0):
    """List the true particles next to their vertex on a 2D axes, and draw
    their momentum arrows, projected and shortened by `shrink`."""
    listed = set()
    for _, kind, start, vec in _momentum_arrows(parts, shrink):
        look = dict(color=SPECIES_COLOURS[kind], alpha=ARROW_OPACITY, lw=1.5)
        for h, v, has_tip in _arrow_paths(project, start, vec):
            ax.add_artist(FancyArrowPatch(
                (h[0], v[0]), (h[-1], v[-1]), shrinkA=0, shrinkB=0, zorder=4,
                arrowstyle="-|>" if has_tip else "-", mutation_scale=9,
                **look))
            if kind not in listed:
                ax.plot([], [], label=f"true {kind}", **look)
                listed.add(kind)
    for h, v, labels in _particle_groups(parts, project):
        # An invisible text with all the lines first, for the box behind them.
        box = "\n".join(text for text, _ in labels)
        for text, colour in [(box, "none")] + _one_line_each(labels):
            ax.annotate(text, (h, v), xytext=(10, 8), zorder=7,
                        textcoords="offset points", annotation_clip=True,
                        fontsize=8, color=colour,
                        bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1.0)
                        if colour == "none" else None)


def _particle_note(labels, below=False):
    """What the plotly displays share when listing true particles: a small
    box to the right of the vertex, above or below, clear of its marker."""
    lines = [f'<span style="color:{c}">{text}</span>' for text, c in labels]
    return dict(text="<br>".join(lines), showarrow=False, align="left",
                xanchor="left", yanchor="top" if below else "bottom",
                xshift=10, yshift=-8 if below else 8,
                bgcolor="rgba(255,255,255,0.85)", bordercolor="#bbbbbb",
                borderwidth=1, borderpad=3, font=dict(color="#222222", size=13))


def _add_particles(fig, where, parts, project, up=1):
    """`_draw_particles` for one panel, `where` (row, col), of a plotly
    figure. `up` is -1 if the vertical axis runs downwards. A list goes below
    its vertex if it would cover another one above. The momentum arrows are
    drawn too, with one legend entry per species in the whole figure."""
    import plotly.graph_objects as go
    listed = {t.legendgroup for t in fig.data}
    for p, kind, start, vec in _momentum_arrows(parts):
        colour, group = SPECIES_COLOURS[kind], f"true {kind}"
        for h, v, has_tip in _arrow_paths(project, start, vec):
            fig.add_trace(go.Scatter(
                x=h, y=v, mode="lines+markers", name=f"True {kind}",
                legendgroup=group, showlegend=group not in listed,
                opacity=ARROW_OPACITY, line=dict(color=colour, width=2.5),
                # Only the last point has a marker: the arrow head.
                marker=dict(symbol="arrow", angleref="previous", color=colour,
                            size=[0] * (len(h) - 1) + [11 * has_tip],
                            opacity=1, line=dict(width=0)),
                hovertext=_arrow_text(p), hoverinfo="text"), **where)
            listed.add(group)
    groups = _particle_groups(parts, project)
    for h, v, labels in groups:
        below = any(h2 > h and (v2 - v) * up > 0 for h2, v2, _ in groups)
        fig.add_annotation(x=h, y=v, **_particle_note(labels, below), **where)


# The momentum arrows: their length for 1 GeV/c, the same in every event so
# that arrows can be compared, their opacity, low enough to see the hits
# under them, and a colour per species.
ARROW_CM_PER_GEV = 150.0
ARROW_OPACITY = 0.55
SPECIES_COLOURS = {
    "muon": "#b000f0", "proton": "#e07b00", "pion": "#1a8f3c",
    "electron": "#00a0a8", "photon": "#b89b00", "pi0": "#8c564b",
    "neutron": "#777777", "other": "#222222"}


def _momentum_arrows(parts, shrink=1.0):
    """The arrows to draw: [(particle, species, start, vector)], in cm along
    x, y, z. Particles whose momentum is not in the file have none."""
    scale = ARROW_CM_PER_GEV * shrink
    return [(p, det.particle_species(p.pdg), p.start, p.momentum * scale)
            for p in parts if p.momentum is not None and p.momentum.any()]


def _arrow_shrink(span):
    """What to shorten every arrow by in a close-up `span` cm across, so
    that they stay in the picture. 1 when the whole detector is shown."""
    return min(1.0, span / 2 / ARROW_CM_PER_GEV)


def _arrow_text(p):
    """What an arrow says when pointed at."""
    text = (f"{p.label}<br>p = {np.linalg.norm(p.momentum):.2f} GeV/c<br>"
            "px, py, pz = {:.2f}, {:.2f}, {:.2f}".format(*p.momentum))
    if p.interaction is not None:
        text += f"<br>interaction {p.interaction + 1}"
    return text


def _arrow_paths(project, start, vec):
    """An arrow on a 2D panel: [(h, v, whether it ends in the tip)].

    It is cut at the cathode, as the charge is: each side is read out by its
    own TPC, and `project` drops the one that is not on the panel."""
    x0, x1 = start[0], start[0] + vec[0]
    cuts = [0.0, x0 / (x0 - x1), 1.0] if x0 * x1 < 0 else [0.0, 1.0]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        # Points along the shaft, so that it can be pointed at anywhere.
        pts = start + np.linspace(a, b, 12)[:, None] * vec
        # An end on the cathode belongs to the side the rest is on.
        on_cathode = np.abs(pts[:, 0]) < 1e-6
        pts[on_cathode, 0] = np.copysign(1e-6, pts[5, 0])
        h, v = project(pts, start)
        if len(h):
            out.append((h, v, b == 1.0))
    return out


def _arrow_head(tip, vec, n=16):
    """A cone ending at `tip` along `vec`: its base centre, its vertices
    (n + 2, 3) and the triangles joining them."""
    length = np.linalg.norm(vec)
    along = vec / length
    size = min(8.0, 0.35 * length)
    # Any two directions across the arrow, starting from the axis least
    # parallel to it.
    a = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
    a /= np.linalg.norm(a)
    b = np.cross(along, a)
    base = tip - size * along
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    ring = base + 0.28 * size * (np.cos(phi) * a + np.sin(phi) * b)
    i = np.arange(n)
    nxt = (i + 1) % n
    faces = np.concatenate([np.column_stack([i, nxt, np.full(n, n)]),
                            np.column_stack([nxt, i, np.full(n, n + 1)])])
    return base, np.vstack([ring, tip, base]), faces


def _arrow_traces(go, parts):
    """The momentum arrows as plotly traces, one legend entry per species."""
    traces, listed = [], set()
    for p, kind, start, vec in _momentum_arrows(parts):
        colour, tip = SPECIES_COLOURS[kind], start + vec
        base, pts, faces = _arrow_head(tip, vec)
        shared = dict(legendgroup=f"true {kind}", hoverinfo="text",
                      hovertext=_arrow_text(p), opacity=ARROW_OPACITY)
        # Points along the shaft, so that it can be pointed at anywhere.
        line = np.linspace(start, base, 12)
        traces.append(go.Scatter3d(
            x=line[:, 2], y=line[:, 0], z=line[:, 1], mode="lines",
            line=dict(color=colour, width=4), name=f"True {kind}",
            showlegend=kind not in listed, **shared))
        traces.append(go.Mesh3d(
            x=pts[:, 2], y=pts[:, 0], z=pts[:, 1],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], color=colour,
            flatshading=True, lighting=dict(ambient=0.8), showlegend=False,
            **shared))
        listed.add(kind)
    return traces


def _draw_arrows_3d(ax, parts, shrink=1.0):
    """The momentum arrows on a matplotlib 3D axes, (Z, X, Y) order."""
    arrows = _momentum_arrows(parts, shrink)
    if not arrows:
        return
    # Over the charge, which would otherwise hide the arrows along it.
    ax.computed_zorder = False
    for _, kind, s, v in arrows:
        ax.quiver(s[2], s[0], s[1], v[2], v[0], v[1], lw=1.5,
                  color=SPECIES_COLOURS[kind], alpha=ARROW_OPACITY,
                  arrow_length_ratio=0.2, zorder=6)


def _project_axes(ha, va):
    """A `project` for `_draw_particles` onto two of the x, y, z axes."""
    i, j = "xyz".index(ha), "xyz".index(va)
    return lambda pts, origin=None: (pts[:, i], pts[:, j])


def _project_view(ev, plane, tpc):
    """A `project` for `_draw_particles` onto (channel, drift time in us).

    The nominal geometry can be a few wires off the file's own, so a true
    vertex goes to the wires the file gives for it, if it does. So that an
    arrow leaves from there without changing direction, its points move by as
    much as its `origin`, if that is a true vertex.
    """
    t0 = np.nan_to_num(ev.true_time_us)

    def nominal(pts, side):
        ch = det.project_to_wires(pts[:, 1], pts[:, 2], side, clip=False)
        return (np.array(ch[plane], dtype=float),
                np.array(det.drift_time_us(pts[:, 0]) + t0, dtype=float))

    shifts = []         # (vertex, channels, us)
    for i in ev.interactions:
        vw, at = i.wire, np.array(i.vertex, dtype=float)
        side = int(det.tpc_of(at[0]))
        lo, hi = det.CHANNEL_RANGES[f"{plane}{side}"]
        # A time before the readout: the file has no time tick for it.
        if vw and lo <= vw[plane] <= hi and vw["time_us"] >= det.STAMP_TIME_US:
            ch, t = nominal(at[None], side)
            # The wires of the other TPC are not the vertex's own.
            shifts.append((at, vw[plane] - ch[0] if side == tpc else 0.0,
                           vw["time_us"] - t[0]))

    def project(pts, origin=None):
        pts = pts[det.tpc_of(pts[:, 0]) == tpc]
        ch, t = nominal(pts, tpc)
        for at, d_ch, d_t in shifts:
            if origin is not None:
                here = np.full(len(pts), np.array_equal(origin, at))
            else:
                here = (pts == at).all(axis=1)
            ch[here] += d_ch
            t[here] += d_t
        return ch, t

    return project


# ------------------------------------------------ shared look (plotly views)
# Charge, from light blue through blue to red for the most ionising hits. The
# range is fixed, so a colour means the same charge in every event and view.
# Most collection hits of a minimum ionising track are near 400-600.
CHARGE_MAX = 2000.0
CHARGE_SCALE = [[0.0, "#8ab6e6"], [0.4, "#1f5fd0"], [1.0, "#e01b1b"]]
CHARGE_TITLE = "Charge<br>[ADC \u00d7 tick]"
TPC_COLOURS = ("#2a78d6", "#eb6834")


def _colorbar(title, **kw):
    return dict(title=dict(text=title, font=dict(size=12)), thickness=14,
                outlinewidth=0, tickfont=dict(size=11), **kw)


BEAM_COLOUR = "#8a8a8a"


def _beam_arrow(fig, row, col):
    """A small arrow along +Z, the beam direction, above the top right corner
    of a panel. Only for panels whose horizontal axis runs along Z."""
    axis = fig.get_subplot(row, col)
    fig.add_annotation(
        text="Beam", font=dict(size=11, color=BEAM_COLOUR),
        xref=axis.yaxis.anchor + " domain", x=1, xshift=-2,
        yref=axis.xaxis.anchor + " domain", y=1, yshift=10,
        ax=-48, ay=0, showarrow=True, arrowhead=2, arrowsize=1,
        arrowwidth=1.3, arrowcolor=BEAM_COLOUR)


def _charge_bar(**kw):
    """The colour bar of the fixed charge scale, whose top is open-ended."""
    ticks = np.linspace(0, CHARGE_MAX, 5)
    text = [f"{t:.0f}" for t in ticks]
    text[-1] = "\u2265 " + text[-1]
    return _colorbar(CHARGE_TITLE, tickvals=ticks, ticktext=text, **kw)


def _panel_title(fig, text, row, col):
    """A panel's title, above its top left corner and moving with it."""
    axis = fig.get_subplot(row, col)
    fig.add_annotation(
        text=text, showarrow=False, font=dict(size=13),
        xref=axis.yaxis.anchor + " domain", x=0, xanchor="left",
        yref=axis.xaxis.anchor + " domain", y=1, yanchor="bottom")


def _tidy(fig, ev, what, **layout):
    """The look every plotly display shares."""
    fig.update_layout(
        title=dict(text=f"<b>{what}</b>   Run {ev.run} \u00b7 Subrun "
                        f"{ev.subrun} \u00b7 Event {ev.event_id}",
                   x=0.01, font=dict(size=16)),
        template="plotly_white", dragmode="pan",
        font=dict(size=13, color="#333333"),
        hoverlabel=dict(bgcolor="white", font_size=12), **layout)
    return _style_axes(fig)


def _style_axes(fig):
    fig.update_xaxes(showline=True, mirror=True, linecolor="#999999",
                     ticks="outside", tickcolor="#999999", zeroline=False,
                     gridcolor="#eeeeee", title_standoff=6)
    fig.update_yaxes(showline=True, mirror=True, linecolor="#999999",
                     ticks="outside", tickcolor="#999999", zeroline=False,
                     gridcolor="#eeeeee", title_standoff=6)
    return fig


def _span(ax, band, axis, key="x", label=None):
    """Shade a flash band on a 2D axes: axis "h" spans y, "v" spans x."""
    if band is None:
        return
    lo, hi = band[key]
    centre = (band["x_centre"] if key == "x"
              else 0.5 * (band["time"][0] + band["time"][1]))
    span, line = (ax.axhspan, ax.axhline) if axis == "h" else \
        (ax.axvspan, ax.axvline)
    span(lo, hi, color=FLASH_BAND_COLOUR, alpha=0.18, zorder=1,
         label=label or band["label"])
    line(centre, color=FLASH_BAND_COLOUR, lw=1.0, ls="--", zorder=1)


def _view_limits(ev, view, hits, zoom=None):
    """(channel, time) axis limits of a wire view, time running downwards.

    `zoom` keeps that many channels either side of the vertex: the reco one,
    else the true one (used, not drawn). Ignored in views without a vertex.
    """
    lo, hi = det.CHANNEL_RANGES[view]
    vertex = None
    for v in (ev.reco_vertex_wire, *(i.wire for i in ev.interactions)):
        if v and not np.isnan(v["time_us"]) and lo <= v[view[0]] <= hi:
            vertex = v[view[0]], v["time_us"]
            break
    # The hardcoded ranges can be narrower than the real geometry, so widen
    # them to cover whatever this file actually contains.
    if len(hits):
        lo = min(lo, int(hits.channel.min()))
        hi = max(hi, int(hits.channel.max()))
    if zoom and vertex is not None:
        ch, t = vertex
        dt = zoom * 0.5 * det.SAMPLING_TIME_US * 4
        return (max(lo, ch - zoom), min(hi, ch + zoom)), (t + dt, t - dt)
    return (lo, hi), det.READOUT_WINDOW_US[::-1]


# ------------------------------------------------------------- wire views
def plot_view(ev, view="C0", ax=None, zoom=None, color_by="charge",
              show_vertex=True, log_charge=False, size=6.0,
              time_window=None, flash=None, min_pe=None,
              show_true_vertex=None, show_true_particles=None):
    """Draw one readout view: wire channel across, drift time down.

    `view` is a plane plus a TPC number, e.g. "C0" for the collection plane
    of TPC 0. `zoom` of e.g. 150 crops to that many channels either side of
    the vertex, which is usually the only way to see the interaction itself.

    `flash` (a flash number, "beam" or "brightest") shades the drift times
    at which charge from that flash's X +/- 10 cm arrives, on the
    views of the TPC the flash is in. See `flash_band`.

    The true vertex is drawn only with `show_true_vertex=True` (default:
    the global `lc.set_show_true_vertex`, off); the reco vertex always.

    `show_true_particles=True` lists the true particles at the vertex
    (default: the global `lc.set_show_true_particles`, off). Only
    those above fixed kinetic energy thresholds, see `ev.true_particles`.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    hits = ev.hits.in_view(view)
    if time_window is not None:
        hits = hits.in_time(*time_window)
    plane, tpc = view[0], view[1]

    if len(hits):
        c = hits.integral
        if color_by == "cluster" and len(hits.cluster_id) == len(hits):
            c = hits.cluster_id
            sc = ax.scatter(hits.channel, hits.time_us, c=c, s=size,
                            cmap="tab20", linewidths=0)
            label = "cluster ID"
        else:
            norm = None
            if log_charge:
                c = np.maximum(c, 1e-3)
                norm = LogNorm(vmin=max(c.min(), 1.0), vmax=c.max())
            sc = ax.scatter(hits.channel, hits.time_us, c=c, s=size,
                            cmap=CHARGE_CMAP, norm=norm, linewidths=0)
            label = "hit charge\n[ADC x tick]"
        cbar = ax.figure.colorbar(sc, ax=ax, pad=0.015, fraction=0.045)
        cbar.set_label(label, fontsize=7.5)
        cbar.ax.tick_params(labelsize=7.5)
    else:
        ax.text(0.5, 0.5, "no hits in this view", transform=ax.transAxes,
                ha="center", va="center", color="grey")

    band = flash_band(ev, flash, min_pe)
    if band is not None and band["tpc"] == int(tpc):
        _span(ax, band, "h", key="time")

    # Mark where the interaction happened.
    lo, hi = det.CHANNEL_RANGES[view]
    for label, _, vw, colour, _ in (_vertices(ev, show_true_vertex)
                                    if show_vertex else []):
        if vw and not np.isnan(vw["time_us"]) and lo <= vw[plane] <= hi:
            ax.plot(vw[plane], vw["time_us"], "*", color=colour,
                    ms=15 if colour == "red" else 13, mec="white", mew=0.7,
                    label=label, zorder=5)
            _number(ax, label, vw[plane], vw["time_us"])
    xlim, ylim = _view_limits(ev, view, hits, zoom)
    _draw_particles(ax, _particles(ev, show_true_particles),
                    _project_view(ev, plane, int(tpc)),
                    _arrow_shrink((xlim[1] - xlim[0]) * det.WIRE_PITCH_CM))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.set_xlabel("wire channel")
    ax.set_ylabel(r"drift time [$\mu$s]")
    ax.set_title(f"TPC {tpc} — {det.PLANE_NAMES[plane]}", fontsize=10)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
    return ax


def _which_views(ev, tpc, planes):
    """The TPCs and planes to draw, as in `plot_wire_planes`."""
    planes = [p for p in "UVC" if p in planes]
    if not planes:
        raise ValueError("planes must name at least one of U, V and C")
    if tpc == "auto":
        # Show only the half of the detector the vertex is in.
        centre = _zoom_centre(ev)
        tpcs = [int(det.tpc_of(centre[0]))] if centre is not None else [0, 1]
    else:
        tpcs = [0, 1] if tpc is None else [int(tpc)]
    return tpcs, planes


def plot_wire_planes(ev, tpc=None, zoom=None, color_by="charge",
                     figsize=None, planes="UVC", **kw):
    """The readout views of one or both TPCs, side by side.

    `tpc=None` shows both TPCs (six panels), `tpc=0` or `1` shows one, and
    `tpc="auto"` shows just the half containing the vertex -- which is what
    you usually want together with `zoom`. `planes` picks the planes, e.g.
    "C" for the collection plane only or "UV" for the two induction ones.
    """
    use_notebook_style()
    tpcs, planes = _which_views(ev, tpc, planes)
    nrow, ncol = len(tpcs), len(planes)
    # Fewer planes get wider, taller panels.
    figsize = figsize or {1: (10, 5.5 * nrow), 2: (15, 5.0 * nrow),
                          3: (16, 4.4 * nrow)}[ncol]
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)

    for r, t in enumerate(tpcs):
        for c, plane in enumerate(planes):
            plot_view(ev, f"{plane}{t}", ax=axes[r][c], zoom=zoom,
                      color_by=color_by, **kw)

    fig.suptitle(ev.label, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _close_and_return(fig)


# --------------------------------------------------------- 3D projections
def _draw_detector_outline(ax, xaxis, yaxis):
    """Outline the active argon, and mark the cathode and the two anodes.

    The cathode is a single plane at x = 0 with a TPC either side of it;
    the anodes are the outer walls at x = +/- ANODE_X_CM. Charge drifts
    away from the cathode, so an axis showing x is split in two by it.
    """
    av = det.ACTIVE_VOLUME
    x0, x1 = av[xaxis]
    y0, y1 = av[yaxis]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor="0.5", lw=1.2, ls="--", zorder=0))

    a = det.ANODE_X_CM
    if xaxis == "x":
        ax.axvline(det.CATHODE_X_CM, color="crimson", lw=1.6, zorder=1)
        for sign in (-1, 1):
            ax.axvline(sign * a, color="steelblue", lw=1.6, zorder=1)
        ax.text(det.CATHODE_X_CM, 0.985, " cathode", rotation=90,
                transform=ax.get_xaxis_transform(), fontsize=7,
                color="crimson", va="top", ha="left")
    elif yaxis == "x":
        ax.axhline(det.CATHODE_X_CM, color="crimson", lw=1.6, zorder=1)
        for sign in (-1, 1):
            ax.axhline(sign * a, color="steelblue", lw=1.6, zorder=1)
        ax.text(0.985, det.CATHODE_X_CM, "cathode ",
                transform=ax.get_yaxis_transform(), fontsize=7,
                color="crimson", va="bottom", ha="right")


# The (horizontal, vertical) axes of the static projections, and their names.
PROJECTIONS = (("z", "y", "side view"), ("x", "y", "beam's eye view"),
               ("z", "x", "top view"))


def _projection_panel(ax, ha, va, title, band=None, blob=None):
    """Set up one projection: the detector, the axes and the flash."""
    _draw_detector_outline(ax, ha, va)
    if "x" in (ha, va):
        _span(ax, band, "v" if ha == "x" else "h")
    _draw_flash_ellipse(ax, blob, ha, va)
    ax.set_xlabel(f"{ha.upper()} [cm]")
    ax.set_ylabel(f"{va.upper()} [cm]")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(*det.PLOT_LIMITS[ha])
    ax.set_ylim(*det.PLOT_LIMITS[va])


def _draw_tracks(ax, tr, ha, va, **style):
    """The reconstructed tracks on a projection, as straight lines."""
    a, b = "xyz".index(ha), "xyz".index(va)
    for i, (s, e) in enumerate(zip(tr.start, tr.end)):
        ax.plot([s[a], e[a]], [s[b], e[b]], "-", color="black",
                label="reco tracks" if i == 0 else None, **style)


def plot_projections(ev, figsize=(16, 4.6), show_tracks=True,
                     flash=None, min_pe=None, show_true_vertex=None,
                     show_true_particles=None):
    """The event in real space: ZY (side), XY (beam's eye) and ZX (top).

    Shows the reconstructed tracks, and the true neutrino vertex on request.
    `flash` shades that flash's X band on the panels with an X axis (see
    `flash_band`), and draws the flash as a smeared ellipse on all three, as
    in `plot_3d_interactive`.

    `show_true_particles=True` lists the true particles at the vertex
    (default: the global `lc.set_show_true_particles`, off). Only
    those above fixed kinetic energy thresholds, see `ev.true_particles`.
    """
    band = flash_band(ev, flash, min_pe)
    blob = _flash_ellipsoid(ev, band, min_pe)
    use_notebook_style()
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    parts = _particles(ev, show_true_particles)

    for ax, (ha, va, title) in zip(axes, PROJECTIONS):
        _projection_panel(ax, ha, va, title, band, blob)

        if show_tracks:
            tr = ev.tracks
            _draw_tracks(ax, tr, ha, va, lw=1.2, alpha=0.75)
            ax.plot(*_project_axes(ha, va)(tr.start), "s", ms=3, color="black")

        _true_stars(ax, ev, ha, va, show_true_vertex, ms=16)
        _draw_particles(ax, parts, _project_axes(ha, va))

    axes[0].legend(*axes[0].get_legend_handles_labels(), loc="upper left",
                   fontsize=8, framealpha=0.9, ncol=2)

    fig.suptitle(ev.label, fontsize=13)
    return _close_and_return(fig)


def plot_event(ev, zoom=None, figsize=(16, 13), **kw):
    """The full display: six wire views on top, three projections below.

    This is the picture the original ROOT macro produced.
    """
    use_notebook_style()
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.42)

    for r, tpc in enumerate((0, 1)):
        for c, plane in enumerate(("U", "V", "C")):
            ax = fig.add_subplot(gs[r, c])
            plot_view(ev, f"{plane}{tpc}", ax=ax, zoom=zoom, **kw)

    for c, (ha, va, title) in enumerate(PROJECTIONS):
        ax = fig.add_subplot(gs[2, c])
        _projection_panel(ax, ha, va, title)
        _true_stars(ax, ev, ha, va, kw.get("show_true_vertex"), ms=14)
        _draw_particles(ax, _particles(ev, kw.get("show_true_particles")),
                        _project_axes(ha, va))

    fig.suptitle(ev.label, fontsize=14)
    return _close_and_return(fig)


# ------------------------------------------------------------ calorimetry
_TEMPLATE_CACHE = {}


def load_dedx_templates(path=None):
    """Expected stopping power vs residual range, per particle type.

    Read from the ROOT template file shipped with the package. These are the
    curves a reconstruction uses to tell a proton from a muon.
    """
    path = path or os.path.join(det.DATA_DIR, "dEdxrestemplates.root")
    if path in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[path]
    if not os.path.exists(path):
        return {}

    names = {"dedx_range_pro": ("proton", "red"),
             "dedx_range_mu": ("muon", "orange"),
             "dedx_range_pi": ("pion", "green"),
             "dedx_range_ka": ("kaon", "blue")}
    out = {}
    with uproot.open(path) as f:
        for key, (label, color) in names.items():
            if key not in [k.split(";")[0] for k in f.keys()]:
                continue
            h = f[key]
            x, y = h.axis().centers(), h.values()
            m = y > 0
            out[label] = dict(x=x[m], y=y[m], color=color)
    _TEMPLATE_CACHE[path] = out
    return out


def plot_calorimetry(ev, tracks=None, figsize=(8.5, 6), show_templates=True,
                     ymax=30, xmax=None):
    """Stopping power along each track, against the PID templates.

    A particle that stops in the argon deposits more and more energy as it
    slows down: the Bragg peak. How sharp that peak is, and how far from the
    track end it sits, is what identifies the particle.
    """
    use_notebook_style()
    tr = ev.tracks
    fig, ax = plt.subplots(figsize=figsize)

    if show_templates:
        for label, t in load_dedx_templates().items():
            ax.plot(t["x"], t["y"], "--", color=t["color"], lw=2.4, alpha=0.65,
                    zorder=1, label=f"{label} (expected)")

    idx = range(len(tr)) if tracks is None else list(tracks)
    plotted = 0
    for i in idx:
        if i >= len(tr.dedx) or not len(tr.dedx[i]):
            continue
        ax.plot(tr.residual_range[i], tr.dedx[i], "o", ms=3.4, alpha=0.9,
                color=TRACK_COLORS[plotted % len(TRACK_COLORS)], zorder=3,
                label=f"track {i} (L = {tr.length[i]:.0f} cm)")
        plotted += 1

    if not plotted:
        ax.text(0.5, 0.5, "no calorimetry in this event",
                transform=ax.transAxes, ha="center", color="grey")

    ax.set_xlabel("residual range [cm]  (distance to the end of the track)")
    ax.set_ylabel("dE/dx [MeV/cm]")
    ax.set_ylim(0, ymax)
    if xmax is None:
        # Wide enough that every track is at least partly visible -- an
        # exiting muon only shows up at large residual range, and its flat
        # line is the whole point of the comparison.
        reach = max([float(np.max(r)) for r in tr.residual_range if len(r)]
                    or [0.0])
        xmax = float(np.clip(reach * 1.05, 40.0, 150.0))
    ax.set_xlim(0, xmax)
    ax.set_title(f"Stopping power — {ev.label}", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    return _close_and_return(fig)


# ---------------------------------------------------------------- optical
def _resolve_pds(pds):
    """Accept a PDSMap, a path to one, or None for the default map."""
    if pds is None:
        return det.load_pds_map()
    if isinstance(pds, str):
        return det.load_pds_map(pds)
    return pds


def _pds_outlines(pds, n_sides=24, scale=None):
    """To-scale outline of every PMT, in the (Z, Y) wall plane.

    Returns one (N, 2) array of (z, y) vertices per channel, so a
    corrected map changes the picture without changing any code here.
    `scale`, one factor per channel, shrinks each outline about its centre.
    """
    r = det.PMT_DIAMETER_CM / 2.0
    ang = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)
    circle = np.c_[r * np.cos(ang), r * np.sin(ang)]
    s = np.ones(len(pds)) if scale is None else np.asarray(scale, float)
    return [s[i] * circle + np.array([pds.z[i], pds.y[i]])
            for i in range(len(pds))]


def _pds_rings(pds, sel, n_sides=24):
    """Closed outlines of the selected PMTs as one polyline for a plotly
    Scatter3d, in (Z, X, Y) order, with None between rings."""
    outlines = _pds_outlines(pds, n_sides=n_sides)
    vz, vx, vy, text = [], [], [], []
    for i in np.where(sel)[0]:
        poly = np.vstack([outlines[i], outlines[i][:1]])
        vz.extend(list(poly[:, 0]) + [None])
        vy.extend(list(poly[:, 1]) + [None])
        vx.extend([pds.x[i]] * len(poly) + [None])
        text.extend([f"ch {int(pds.channel[i])}"] * len(poly) + [None])
    return vz, vx, vy, text


def _pds_patch(pds, i, scale=1.0):
    """One matplotlib patch for channel index `i`: to scale, times `scale`."""
    return Circle((pds.z[i], pds.y[i]), scale * det.PMT_DIAMETER_CM / 2.0)


def _flash_pe(fl, pds, flash_index):
    """Photoelectrons per channel for one flash, padded to the map length."""
    if not len(fl) or not len(fl.pe_per_channel):
        return None
    if not (0 <= flash_index < len(fl.pe_per_channel)):
        return None
    arr = np.asarray(fl.pe_per_channel[flash_index], dtype=float)
    pe = np.zeros(len(pds))
    n = min(len(arr), len(pds))
    pe[:n] = arr[:n]
    return pe


def _pds_mesh(pds, sel, n_sides=24, scale=None):
    """Flat, to-scale polygons for the selected photon detectors.

    Returns vertex arrays in the 3D display's (Z, X, Y) axis order, the
    triangle indices for a plotly Mesh3d, and which channel each triangle
    and each vertex belongs to, so light can be painted per device.
    """
    idx = np.where(sel)[0]
    outlines = _pds_outlines(pds, n_sides=n_sides, scale=scale)
    vz, vx, vy, vert_ch = [], [], [], []
    i0, i1, i2, cell = [], [], [], []
    off = 0
    for i in idx:
        poly = outlines[i]
        n = len(poly)
        vz.extend(poly[:, 0])
        vy.extend(poly[:, 1])
        vx.extend([pds.x[i]] * n)
        vert_ch.extend([i] * n)
        # Fan triangulation; every shape here is convex.
        for t in range(1, n - 1):
            i0.append(off); i1.append(off + t); i2.append(off + t + 1)
            cell.append(i)
        off += n
    return (np.array(vz), np.array(vx), np.array(vy),
            np.array(i0), np.array(i1), np.array(i2),
            np.array(cell, dtype=int), np.array(vert_ch, dtype=int))


# How sharply PMT disc size rises with PE: radius = (PE / PE_max)**power.
# 0.5 makes area proportional to PE; larger values shrink everything but
# the hottest PMTs, so they stand out.
PMT_SIZE_POWER = 1.0
PMT_MIN_SIZE = 0.1


def _disc_scale(fraction):
    """Disc radius, as a fraction of the PMT's, from `_pmt_fraction`."""
    return np.clip(fraction ** PMT_SIZE_POWER, PMT_MIN_SIZE, 1.0)


def _pmt_fraction(pe, pds):
    """Each channel's PE over that of the brightest PMT of its own type, and
    those two maxima as {"coated": PE, "uncoated": PE}.

    Uncoated PMTs see far less light than coated ones, so on a common scale
    they would all come out tiny and dark. Sizes and colours both use this.
    """
    fraction, best = np.zeros(len(pds)), {}
    uncoated = pds.sees_reflected_only()
    for kind, m in (("coated", ~uncoated), ("uncoated", uncoated)):
        m = m & pds.is_pmt()
        best[kind] = float(pe[m].max(initial=0.0))
        if best[kind] > 0:
            fraction[m] = pe[m] / best[kind]
    return fraction, best


def _no_flash_text(min_pe):
    cut = min_pe if min_pe is not None else get_flash_min_pe()
    return (f"no optical flashes above {cut:g} PE in this event" if cut > 0
            else "no optical flashes in this event")


def plot_light(ev, flash="beam", figsize=(13, 6), cmap=LIGHT_CMAP,
               pds=None, min_pe=None, show_true_vertex=None):
    """Where the scintillation light landed on the photon detectors.

    One panel per TPC, each the PMT wall seen face-on and drawn to scale:
    8 inch discs in the 4x3 grid of PDS boxes that sits behind each
    anode, four TPB-coated PMTs at the corners of a box and one uncoated
    PMT at its centre.

    Every PMT is drawn as an empty circle; a PMT that saw light gets a
    disc inside it. Its colour and its size compare its PE with the
    brightest PMT of its own type, coated or uncoated, as uncoated ones see
    far less light. The legend gives the PE of those two. The radius is
    proportional to PE, but never below a tenth of the PMT's, see
    PMT_SIZE_POWER and PMT_MIN_SIZE.

    A PMT drawn with an orange edge is uncoated, so it sees only light
    already shifted by the TPB foils on the cathode.

    `pds` takes a PDSMap or a path to one, for when a corrected map
    turns up.

    `flash` is "beam" (the flash nearest the trigger), "brightest", or a
    flash number: an index into `ev.flashes_above(min_pe)`, i.e. counted
    after the TotalPE cut. `min_pe` overrides `lc.set_flash_min_pe` for
    this plot only.
    """
    use_notebook_style()
    pds = _resolve_pds(pds)
    fl = ev.flashes_above(min_pe)

    if not len(fl):
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, _no_flash_text(min_pe),
                transform=ax.transAxes, ha="center", color="grey")
        ax.axis("off")
        return _close_and_return(fig)

    # "beam" picks the flash closest to the trigger, which is the one that
    # belongs to the beam interaction; "brightest" is often a cosmic.
    if flash == "beam":
        flash = _beam_flash_index(fl, ev)
        is_beam = True
    elif flash == "brightest":
        flash = fl.brightest()
        is_beam = abs(fl.time[flash]) < 3.0
    else:
        flash = int(flash)
        is_beam = abs(fl.time[flash]) < 3.0
    if flash >= len(fl) or not len(fl.pe_per_channel):
        flash, is_beam = 0, False

    pe = _flash_pe(fl, pds, flash)
    if pe is None:
        pe = np.zeros(len(pds))
    fraction, best = _pmt_fraction(pe, pds)
    norm = Normalize(0, 100)

    # Side by side, not stacked: at equal aspect each wall is 520 x 440 cm,
    # and two of those on top of one another will not fit on a screen.
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    reflected = pds.sees_reflected_only()

    is_pmt = pds.is_pmt()
    for t in (0, 1):
        ax = axes[t]
        side = (pds.tpc == t) & is_pmt
        idx = np.where(side)[0]
        lit = pe[idx] > 0

        # Every PMT as an empty, to-scale circle: the layout of the wall,
        # and the scale against which a lit PMT's disc is read.
        ax.add_collection(PatchCollection(
            [_pds_patch(pds, i) for i in idx], facecolors="none",
            edgecolors=["darkorange" if reflected[i] else "0.55"
                        for i in idx],
            linewidths=0.8, zorder=4))

        if lit.any():
            scale = _disc_scale(fraction[idx][lit])
            pc = PatchCollection(
                [_pds_patch(pds, i, s) for i, s in zip(idx[lit], scale)],
                cmap=cmap, norm=norm, edgecolors="none", zorder=3)
            pc.set_array(100 * fraction[idx][lit])
            ax.add_collection(pc)

        total_t = pe[side].sum()      # PE on this wall's PMTs
        # Says "on PMTs" because the flash total in the suptitle counts
        # every channel, and these panels now show only the PMTs.
        ax.set_title(f"TPC {t}   x = {pds.x[side][0]:+.0f} cm   "
                     f"({total_t:.0f} PE on PMTs)", fontsize=10)
        if total_t <= 0:
            ax.text(0.5, 0.04, "no light on this side",
                    transform=ax.transAxes, ha="center", va="bottom",
                    color="0.6", fontsize=9)
        ax.set_xlabel("Z [cm]")
        ax.set_xlim(-10, 510)
        ax.set_ylim(-220, 220)
        ax.set_aspect("equal")        # a PMT has to come out round
    axes[0].set_ylabel("Y [cm]")

    # Mark where the light says the flash was.
    for t in (0, 1):
        if int(fl.tpc[flash]) == t:
            axes[t].plot(fl.z[flash], fl.y[flash], "+", ms=18, mew=2.2,
                         color="cyan", zorder=5, label="flash centre")

    # Only show the interaction point when the flash on screen is the one
    # that interaction produced; otherwise it is just misleading.
    if is_beam:
        for label, v, _, colour, _ in _vertices(ev, show_true_vertex):
            if colour == "red":
                ax = axes[int(det.tpc_of(v[0]))]
                ax.plot(v[2], v[1], "*", ms=16, color=colour, mec="white",
                        mew=0.8, zorder=6, label=label)
                _number(ax, label, v[2], v[1])

    # Line2D proxies, because a Circle patch still draws as a rectangle
    # in a matplotlib legend, which would hide the whole distinction.
    def _key(marker, edge, size):
        return Line2D([], [], linestyle="none", marker=marker, markersize=size,
                      markerfacecolor="none", markeredgecolor=edge,
                      markeredgewidth=1.2)
    handles = [_key("o", "0.55", 10), _key("o", "darkorange", 10)]
    labels = [f"PMT {k} (max {best[k]:,.0f} PE)"
              for k in ("coated", "uncoated")]
    for t in (0, 1):
        h, l = axes[t].get_legend_handles_labels()
        if h:
            handles, labels = handles + h, labels + l
    fig.legend(handles, labels, fontsize=8, ncol=6, loc="lower center",
               frameon=False, bbox_to_anchor=(0.5, -0.01))

    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=axes,
                 pad=0.02, fraction=0.03).set_label(
                     "light, % of the brightest PMT of its type", fontsize=9)
    tag = "beam flash" if is_beam else "cosmic flash"
    fig.suptitle(f"{ev.label} — {tag} #{flash} at t = {fl.time[flash]:.2f} "
                 r"$\mu$s, " f"{fl.total_pe[flash]:.0f} PE", fontsize=12)
    return _close_and_return(fig)


def plot_flash_times(ev, figsize=(11, 4), beam_window=(0.0, 2.0),
                     min_pe=None):
    """When each flash arrived, and how bright it was.

    Cosmic rays arrive at random times; the beam only arrives in a short
    spill. Picking the flash inside the spill is how you find the neutrino.

    Only flashes above the TotalPE cut are drawn (`min_pe`, default the
    global `lc.set_flash_min_pe`); the cut is shown as a dashed line.
    """
    use_notebook_style()
    cut = get_flash_min_pe() if min_pe is None else float(min_pe)
    fl = ev.flashes_above(cut)
    fig, ax = plt.subplots(figsize=figsize)

    if not len(fl):
        ax.text(0.5, 0.5, _no_flash_text(cut), transform=ax.transAxes,
                ha="center", color="grey")
        return _close_and_return(fig)

    def draw(axis):
        axis.axvspan(*beam_window, color="gold", alpha=0.35,
                     label="beam spill", zorder=0)
        for t, marker in ((0, "o"), (1, "s")):
            m = fl.tpc == t
            if m.any():
                axis.stem(fl.time[m], fl.total_pe[m], basefmt=" ",
                          linefmt=f"C{t}-", markerfmt=f"C{t}{marker}",
                          label=f"TPC {t}")
        if cut > 0:
            axis.axhline(cut, color="0.4", ls="--", lw=1,
                         label=f"cut: {cut:g} PE")
        axis.set_yscale("log")

    draw(ax)
    ax.set_xlabel(r"flash time [$\mu$s]")
    ax.set_ylabel("flash size [PE]")
    ax.set_title(f"Optical flashes — {ev.label}"
                 + (f"   (TotalPE >= {cut:g})" if cut > 0 else ""),
                 fontsize=11)
    ax.legend(fontsize=9, loc="center right")

    # The spill is a couple of microseconds inside a window a thousand times
    # longer, so on the main axis it is an invisible sliver. Zoom into it.
    span = beam_window[1] - beam_window[0]
    full = ax.get_xlim()[1] - ax.get_xlim()[0]
    if full > 20 * span:
        inset = ax.inset_axes([0.30, 0.40, 0.30, 0.46])
        draw(inset)
        inset.set_xlim(beam_window[0] - span, beam_window[1] + span)
        inset.tick_params(labelsize=7)
        inset.set_title("the beam spill, zoomed", fontsize=8)
        inset.set_xlabel(r"t [$\mu$s]", fontsize=7)
        for sp in inset.spines.values():
            sp.set_edgecolor("goldenrod")
    return _close_and_return(fig)


def plot_light_vs_charge(ev, figsize=(7, 5)):
    """Light against charge, the two halves of a LArTPC signal."""
    use_notebook_style()
    fig, ax = plt.subplots(figsize=figsize)
    fl, hits = ev.flashes, ev.hits
    if not len(fl) or not len(hits):
        ax.text(0.5, 0.5, "need both charge and light", ha="center",
                transform=ax.transAxes, color="grey")
        return _close_and_return(fig)
    ax.plot(hits.total_charge, fl.total_pe.sum(), "o", ms=10)
    ax.set_xlabel("total hit charge [ADC x tick]")
    ax.set_ylabel("total light [PE]")
    ax.set_title(ev.label, fontsize=11)
    return _close_and_return(fig)


# ------------------------------------------------------- 3D space points
def _zoom_centre(ev):
    """Point to centre a zoom on: the reco vertex, else the first true one."""
    return ev.reco_vertex or next(
        (i.vertex for i in ev.interactions if i.in_detector), None)


def _vertices(ev, show_true_vertex=None):
    """The vertices worth drawing, as (label, (x, y, z), its place on the
    wires, colour, marker). The true ones only when `show_true_vertex` (or
    the global) allows, numbered if the event has several interactions."""
    out = []
    if _truth(show_true_vertex):
        several = len(ev.interactions) > 1
        out += [(f"true vertex {k}" if several else "true vertex",
                 i.vertex, i.wire, "red", "*")
                for k, i in enumerate(ev.interactions, start=1)
                if i.in_detector]
    rv = ev.reco_vertex
    if rv:
        out.append(("reco vertex", rv, ev.reco_vertex_wire, "magenta", "P"))
    return out


def _vertex_number(label):
    """The number at the end of a label of `_vertices`, or nothing."""
    return label.rpartition(" ")[2] if label[-1].isdigit() else ""


def _number(ax, label, h, v):
    """Write the number of a true vertex by its marker, if it has one."""
    if _vertex_number(label):
        ax.annotate(_vertex_number(label), (h, v), xytext=(-9, -9),
                    textcoords="offset points", ha="center", va="center",
                    color="red", weight="bold", zorder=7, annotation_clip=True)


def _true_stars(ax, ev, ha, va, show, ms):
    """The true vertices on a 2D projection."""
    for label, v, _, colour, marker in _vertices(ev, show):
        if colour == "red":
            p = dict(zip("xyz", v))
            ax.plot(p[ha], p[va], marker, ms=ms, color=colour, mec="white",
                    mew=0.8, label=label, zorder=6)
            _number(ax, label, p[ha], p[va])


def _draw_detector_3d(ax):
    """Cathode, anodes and the active volume on the 3D panel, as wireframes.

    Outlines rather than filled planes on purpose: a matplotlib 3D axes
    draws each artist whole, with no depth sorting, so a translucent
    surface would sit in front of every hit or behind every hit and hide
    the event either way. The rotatable plotly view can use real
    surfaces, because it sorts properly.

    Call this after the limits are set. A 3D axes does no clipping of
    its own, so anything outside them is trimmed here by hand; a plane
    that falls outside the crop is dropped rather than drawn at the edge,
    where it would suggest a wall that is not there.

    Axis order matches the panel: (Z, X, Y).
    """
    zlo, zhi = ax.get_xlim()
    xlo, xhi = ax.get_ylim()
    ylo, yhi = ax.get_zlim()
    av = det.ACTIVE_VOLUME
    z0, z1 = max(av["z"][0], zlo), min(av["z"][1], zhi)
    x0, x1 = max(av["x"][0], xlo), min(av["x"][1], xhi)
    y0, y1 = max(av["y"][0], ylo), min(av["y"][1], yhi)
    if z0 >= z1 or x0 >= x1 or y0 >= y1:
        return                      # the crop sits outside the argon

    # The cathode and the two anodes: planes of constant X.
    for xv, colour in ((det.CATHODE_X_CM, "crimson"),
                       (-det.ANODE_X_CM, "steelblue"),
                       (det.ANODE_X_CM, "steelblue")):
        if xlo <= xv <= xhi:
            ax.plot([z0, z1, z1, z0, z0], [xv] * 5,
                    [y0, y0, y1, y1, y0],
                    color=colour, lw=1.1, alpha=0.7, zorder=0)

    # The active volume, dashed, exactly as the three 2D panels draw it.
    for yv in av["y"]:
        if ylo <= yv <= yhi:
            ax.plot([z0, z1, z1, z0, z0], [x0, x0, x1, x1, x0], [yv] * 5,
                    color="0.5", lw=0.7, ls="--", alpha=0.6, zorder=0)
    for zc in av["z"]:
        for xc in av["x"]:
            if zlo <= zc <= zhi and xlo <= xc <= xhi:
                ax.plot([zc, zc], [xc, xc], [y0, y1], color="0.5", lw=0.7,
                        ls="--", alpha=0.6, zorder=0)


def _equal_3d_aspect(ax):
    """Give a 3D axes a true 1:1:1 data aspect: 1 cm is 1 cm on every axis.

    Matplotlib draws a 3D axes as a cube by default, whichever ranges the
    axes have, so a detector 510 cm long and 420 cm tall comes out looking
    cubic and every angle is wrong. Scaling the box by the axis spans
    undoes that.
    """
    spans = [abs(hi - lo) for lo, hi in
             (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())]
    if min(spans) > 0:
        ax.set_box_aspect(spans)


def _draw_band_3d(ax, band):
    """The flash X band on a matplotlib 3D axes, (Z, X, Y) order: two
    translucent walls at its edges, clipped to the current limits."""
    zl, xl, yl = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
    zz, yy = np.meshgrid(zl, yl)
    for x in band["x"]:
        if min(xl) <= x <= max(xl):
            ax.plot_surface(zz, np.full_like(zz, x), yy, color=FLASH_BAND_COLOUR,
                            alpha=0.15, linewidth=0, shade=False)
            ax.plot([zl[0], zl[1], zl[1], zl[0], zl[0]], [x] * 5,
                    [yl[0], yl[0], yl[1], yl[1], yl[0]],
                    color=FLASH_BAND_COLOUR, lw=0.8)


def plot_3d(ev, view="C", figsize=None, point_size=3.0,
            cmap="RdYlGn_r", fit_to_data=False, show_vertex=True,
            show_tracks=True, log_charge=False, zoom=None,
            time_window=None, show_detector=True, flash=None, min_pe=None,
            show_true_vertex=None, show_true_particles=None):
    """The event in real space: three projections plus a 3D scatter.

    This is the picture `lar_PlotSpacePointsHits.py` produced. It uses the
    file's `SpacePoint` collection when there is one, and otherwise the
    per-hit 3D positions of a single readout view -- taking one view avoids
    drawing the same charge three times over.

    `view` selects that fallback view: "C" (collection) is the cleanest,
    "U" and "V" are the two induction planes.

    `zoom` crops every panel to that many cm around the vertex, which is
    usually the only way to see a neutrino interaction next to a cosmic
    muon crossing the whole detector.

    `show_detector` draws the cathode, the two anodes and the active
    volume on the 3D panel too, so it is framed the same way the three
    2D panels already are.

    `flash` (a flash number, "beam" or "brightest") draws the drift region
    that flash allows, its X centre +/- 10 cm (see `flash_band`),
    and on the projections the flash itself as a smeared ellipse, as in
    `plot_3d_interactive`.

    `show_true_particles=True` lists the true particles at the vertex
    (default: the global `lc.set_show_true_particles`, off). Only
    those above fixed kinetic energy thresholds, see `ev.true_particles`.
    Each one's momentum is drawn as an arrow, 150 cm for 1 GeV/c, or less
    in a close-up.
    """
    use_notebook_style()
    sp = ev.spacepoints(view, time_window=time_window)
    band = flash_band(ev, flash, min_pe)
    blob = _flash_ellipsoid(ev, band, min_pe)

    fig = plt.figure(figsize=figsize or (13.5, 10.5))
    fig.subplots_adjust(left=0.06, bottom=0.07, right=0.94, top=0.92,
                        wspace=0.22, hspace=0.26)

    if not len(sp):
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, f"no 3D points in this event\n(looked for: {sp.source})",
                transform=ax.transAxes, ha="center", va="center", color="grey")
        ax.axis("off")
        fig.suptitle(ev.label, fontsize=13)
        return _close_and_return(fig)

    # A top that one very bright hit cannot blow out.
    vmin = float(np.min(sp.charge))
    vmax = float(np.percentile(sp.charge, 99.0))
    norm = None
    if log_charge and vmax > 0:
        norm = LogNorm(vmin=max(vmin, 1.0), vmax=vmax)
        vmin = vmax = None

    parts = _particles(ev, show_true_particles)
    coords = {"x": sp.x, "y": sp.y, "z": sp.z}
    vertices = _vertices(ev, show_true_vertex) if show_vertex else []
    centre = _zoom_centre(ev) if zoom else None
    # One arrow length for all four panels.
    shrink = _arrow_shrink(
        2 * zoom if centre is not None
        else max(np.ptp(c) for c in coords.values()) if fit_to_data
        else np.ptp(det.PLOT_LIMITS["z"]))

    for pos, (ha, va, title) in enumerate(PROJECTIONS, start=1):
        ax = fig.add_subplot(2, 2, pos)
        _projection_panel(ax, ha, va,
                          f"{title}  ({ha.upper()}-{va.upper()})", band, blob)
        sc = ax.scatter(coords[ha], coords[va], c=sp.charge, s=point_size,
                        cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
                        linewidths=0)

        if show_tracks:
            _draw_tracks(ax, ev.tracks, ha, va, lw=1.1, alpha=0.7)

        for label, v, _, colour, marker in vertices:
            p = dict(zip("xyz", v))
            ax.plot(p[ha], p[va], marker, ms=14, color=colour,
                    mec="white", mew=0.8, zorder=6, label=label)
            _number(ax, label, p[ha], p[va])
        _draw_particles(ax, parts, _project_axes(ha, va), shrink)

        if centre is not None:
            c = dict(zip("xyz", centre))
            ax.set_xlim(c[ha] - zoom, c[ha] + zoom)
            ax.set_ylim(c[va] - zoom, c[va] + zoom)
        elif fit_to_data:
            pad = 10
            ax.set_xlim(coords[ha].min() - pad, coords[ha].max() + pad)
            ax.set_ylim(coords[va].min() - pad, coords[va].max() + pad)

    # --- the 3D panel
    ax4 = fig.add_subplot(224, projection="3d")
    ax4.scatter(sp.z, sp.x, sp.y, c=sp.charge, s=point_size * 1.4, cmap=cmap,
                vmin=vmin, vmax=vmax, norm=norm, linewidths=0, depthshade=False)
    for _, v, _, colour, marker in vertices:
        ax4.scatter([v[2]], [v[0]], [v[1]], marker=marker, s=110,
                    color=colour, edgecolors="white", linewidths=0.8)
    ax4.set_xlabel("Z [cm]", fontsize=9)
    ax4.set_ylabel("X [cm]", fontsize=9)
    ax4.set_zlabel("Y [cm]", fontsize=9)
    if centre is not None:
        ax4.set_xlim(centre[2] - zoom, centre[2] + zoom)
        ax4.set_ylim(centre[0] - zoom, centre[0] + zoom)
        ax4.set_zlim(centre[1] - zoom, centre[1] + zoom)
    elif fit_to_data:
        ax4.set_xlim(sp.z.min(), sp.z.max())
        ax4.set_ylim(sp.x.min(), sp.x.max())
        ax4.set_zlim(sp.y.min(), sp.y.max())
    else:
        ax4.set_xlim(*det.PLOT_LIMITS["z"])
        ax4.set_ylim(*det.PLOT_LIMITS["x"])
        ax4.set_zlim(*det.PLOT_LIMITS["y"])
    for (x, y, z), labels in _labels_by_start(parts).items():
        for text, colour in _one_line_each(
                [("  " + text, colour) for text, colour in labels]):
            ax4.text(z, x, y, text, fontsize=8, zorder=7, color=colour)
    # After the limits, never before: the clipping reads them.
    limits = ax4.get_xlim(), ax4.get_ylim(), ax4.get_zlim()
    _draw_arrows_3d(ax4, parts, shrink)
    ax4.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
    if show_detector:
        _draw_detector_3d(ax4)
    if band is not None:
        _draw_band_3d(ax4, band)
    _equal_3d_aspect(ax4)
    ax4.tick_params(labelsize=8)
    ax4.set_title("3D", fontsize=10)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    if handles:
        fig.axes[0].legend(fontsize=8, loc="upper left", framealpha=0.9)

    # One colourbar for the whole figure, rather than four competing ones.
    cax = fig.add_axes([0.962, 0.12, 0.012, 0.74])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("charge [ADC x tick]", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.suptitle(f"{ev.label}      {len(sp)} points — {sp.source}", fontsize=12)
    return _close_and_return(fig)


AXIS_TITLES = {"x": "X, drift [cm]", "y": "Y, vertical [cm]", "z": "Z, beam [cm]"}


def plot_projections_interactive(ev, view="C", point_size=4.0,
                                 cmap=None, height=None,
                                 show_vertex=True, show_tracks=True,
                                 time_window=None, flash=None, min_pe=None,
                                 show_true_vertex=None,
                                 show_true_particles=None):
    """Side (Z-Y) and top (Z-X) views, each one zoomable. Needs plotly.

    Drag to move a panel, double-click it to go back, and hover a point to
    read its position and charge. Pick "Zoom" in the toolbar to drag a box
    around a region instead. The panels move and zoom independently.
    Clicking a legend entry hides it in both.
    Scrolling zooms in `lc.browse`; for a figure of your own use
    `fig.show(config={"scrollZoom": True})`.

    1 cm is equally long on every axis, so angles are true.

    The arguments mean the same as in `plot_3d`.
    """
    go, make_subplots = _need_plotly()
    sp = ev.spacepoints(view, time_window=time_window)
    band = flash_band(ev, flash, min_pe)
    blob = _flash_ellipsoid(ev, band, min_pe)
    parts = _particles(ev, show_true_particles)
    vertices = _vertices(ev, show_true_vertex) if show_vertex else []
    points = np.column_stack([sp.x, sp.y, sp.z])

    panels = [("z", "y", "Side view (ZY)"),
              ("z", "x", "Top view (ZX)")]
    # Each panel's width follows its axis, so that they come out equally tall.
    span = {k: hi - lo for k, (lo, hi) in det.PLOT_LIMITS.items()}
    share = span["y"] / sum(span[h] for h, _, _ in panels)
    plot_h = _panel_height(1, 0, share) * (1 - 0.16)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.16,
                        column_widths=[span[h] for h, _, _ in panels])

    for col, (ha, va, title) in enumerate(panels, start=1):
        a, b = "xyz".index(ha), "xyz".index(va)
        where = dict(row=1, col=col)

        def add(h, v, name, group=None, legend=True, **kw):
            """One trace, in the legend once for both panels."""
            fig.add_trace(go.Scatter(
                x=h, y=v, name=name, legendgroup=group or name,
                showlegend=legend and col == 1, **kw), **where)

        # --- the detector: active volume, cathode, anodes
        (h0, h1), (v0, v1) = det.ACTIVE_VOLUME[ha], det.ACTIVE_VOLUME[va]
        # Traces, not shapes: plotly draws its grid over shapes placed
        # below the data, which hides thin lines.
        add([h0, h1, h1, h0, h0], [v0, v0, v1, v1, v0], "active volume",
            legend=False, mode="lines", hoverinfo="skip",
            line=dict(color="grey", width=1, dash="dash"))
        if va == "x":
            for xv, colour, name in (
                    (det.CATHODE_X_CM, "crimson", "cathode"),
                    (-det.ANODE_X_CM, "steelblue", "anode"),
                    (det.ANODE_X_CM, "steelblue", "anode")):
                add([h0, h1], [xv, xv], name, legend=False, mode="lines",
                    hoverinfo="name", line=dict(color=colour, width=2))
            if band is not None:
                lo, hi = band["x"]
                fig.add_hrect(y0=lo, y1=hi, line_width=0,
                              fillcolor=FLASH_BAND_COLOUR, opacity=0.18,
                              layer="below", **where)

        # --- the flash, as the same clipped shells as the other displays
        if blob is not None:
            for n, (h, v) in enumerate(_flash_ellipses(blob, ha, va)):
                add(h, v, f"Flash {blob['index']}", legend=n == 0, mode="lines",
                    line=dict(width=0), fill="toself", opacity=0.18,
                    fillcolor=FLASH_BAND_COLOUR, hoveron="fills",
                    text=blob["text"], hoverinfo="text")

        if len(sp):
            add(points[:, a], points[:, b], "charge", legend=False,
                mode="markers",
                marker=dict(size=point_size, color=sp.charge, colorscale=cmap or CHARGE_SCALE,
                            cmin=0, cmax=CHARGE_MAX, showscale=col == len(panels),
                            colorbar=_charge_bar()),
                customdata=sp.charge,
                hovertemplate=(f"{ha.upper()} %{{x:.1f}} cm<br>"
                               f"{va.upper()} %{{y:.1f}} cm<br>"
                               "charge %{customdata:.0f}<extra></extra>"))

        if show_tracks and len(ev.tracks):
            tr = ev.tracks
            # One trace for all tracks: None breaks the line between them.
            h = [q for i in range(len(tr))
                 for q in (tr.start[i][a], tr.end[i][a], None)]
            v = [q for i in range(len(tr))
                 for q in (tr.start[i][b], tr.end[i][b], None)]
            add(h, v, "Reco tracks", mode="lines", hoverinfo="skip",
                line=dict(color="black", width=1.5))

        _add_particles(fig, where, parts, _project_axes(ha, va))

        for label, vtx, _, colour, marker in vertices:
            look = _vertex_look(ev, label, colour, marker)
            add([vtx[a]], [vtx[b]], look.pop("name"), **look)

        for update, axis in ((fig.update_xaxes, ha), (fig.update_yaxes, va)):
            update(title_text=AXIS_TITLES[axis],
                   range=list(det.PLOT_LIMITS[axis]), **where)
        _true_scale(fig, where)
        _panel_title(fig, title, **where)
        _beam_arrow(fig, **where)

    if not len(sp):
        fig.add_annotation(text=f"no 3D points in this event ({sp.source})",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(color="grey", size=14))
    _tidy(fig, ev, "3D projections", height=height or int(plot_h + 190),
          margin=dict(l=60, r=10, t=85, b=105),
          legend=dict(orientation="h", yanchor="top", y=-65 / plot_h, x=0))
    return fig


def _need_plotly():
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        return go, make_subplots
    except ImportError as exc:
        raise ImportError(
            "The interactive views need plotly:\n    pip install plotly"
        ) from exc


def _true_scale(fig, where, ratio=1.0):
    """Lock one panel so that a unit of y is `ratio` units of x on screen.
    The panel shrinks to fit rather than showing more than was asked for."""
    x = fig.get_subplot(**where).xaxis.plotly_name.replace("axis", "")
    fig.update_yaxes(scaleanchor=x, scaleratio=ratio, constrain="domain",
                     constraintoward="top", **where)
    fig.update_xaxes(constrain="domain", **where)


# The figure width, in pixels, the heights below are worked out for. In a
# narrower notebook the panels stay in proportion and leave some space.
FIGURE_WIDTH_PX = 1200


def _panel_height(ncol, spacing, aspect):
    """Pixels of height that suit panels of height/width `aspect`."""
    return (FIGURE_WIDTH_PX - 170) * (1 - spacing * (ncol - 1)) / ncol * aspect


def _vertex_look(ev, label, colour, marker):
    """What the plotly displays share when drawing a vertex: the marker, its
    number if there are several, and what it was when pointed at."""
    number = _vertex_number(label)
    look = dict(mode="markers", hoverinfo="name", name=label.capitalize(),
                marker=dict(size=14, color=colour,
                            line=dict(color="white", width=1),
                            symbol="star" if marker == "*" else "cross"))
    if number:
        look.update(
            mode="markers+text", text=[f"<b>{number}</b>"],
            textposition="bottom left", textfont=dict(color=colour, size=15),
            hoverinfo="text", hovertext=[
                f"{label.capitalize()}: "
                f"{ev.interactions[int(number) - 1].label}"])
    return look


def plot_wire_planes_interactive(ev, tpc=None, planes="UVC",
                                 point_size=4.0, cmap=None,
                                 height=None, time_window=None, flash=None, min_pe=None,
                                 show_vertex=True, show_true_vertex=None,
                                 show_true_particles=None):
    """`plot_wire_planes` with every panel zoomable. Needs plotly.

    Zooming works as in `plot_projections_interactive`. All panels share
    one charge scale. The arguments mean the same as in `plot_wire_planes`.

    The panels are to scale: 1 cm across the wires (one wire is 0.3 cm) is
    as long as 1 cm of drift, so angles look as they are in the argon. With
    both TPCs, each has its own column and each plane its own row.
    """
    go, make_subplots = _need_plotly()
    tpcs, planes = _which_views(ev, tpc, planes)

    # (tpc, plane, row, col) of every panel. Never more than two across:
    # drawn to scale the panels are twice as wide as they are tall.
    if len(tpcs) == 2:
        nrow, ncol = len(planes), 2
        panels = [(t, p, r, t + 1) for t in tpcs
                  for r, p in enumerate(planes, start=1)]
    else:
        ncol = min(len(planes), 2)
        nrow = (len(planes) + 1) // 2
        panels = [(tpcs[0], p, k // 2 + 1, k % 2 + 1)
                  for k, p in enumerate(planes)]
    hits = ev.hits
    if time_window is not None:
        hits = hits.in_time(*time_window)
    band = flash_band(ev, flash, min_pe)
    parts = _particles(ev, show_true_particles)
    vertices = _vertices(ev, show_true_vertex) if show_vertex else []
    shown = {f"{p}{t}": hits.in_view(f"{p}{t}") for t in tpcs for p in planes}
    seen = set()

    # us of drift per wire of the same length, on the vertical axis
    ratio = det.DRIFT_VELOCITY_CM_PER_US / det.WIRE_PITCH_CM
    limits = {v: _view_limits(ev, v, h) for v, h in shown.items()}
    aspect = max(abs(y[1] - y[0]) * ratio / (x[1] - x[0])
                 for x, y in limits.values())
    gap = 80            # pixels between rows, for a title and an axis label
    plot_h = nrow * _panel_height(ncol, 0.13, aspect) + (nrow - 1) * gap
    used = {(r, c) for _, _, r, c in panels}
    fig = make_subplots(
        rows=nrow, cols=ncol, horizontal_spacing=0.13,
        vertical_spacing=gap / plot_h if nrow > 1 else 0,
        specs=[[{} if (r, c) in used else None for c in range(1, ncol + 1)]
               for r in range(1, nrow + 1)])

    for t, plane, row, col in panels:
        where, view = dict(row=row, col=col), f"{plane}{t}"
        h = shown[view]
        # Not Scattergl: WebGL points are drawn over everything else.
        if len(h):
            fig.add_trace(go.Scatter(
                x=h.channel, y=h.time_us, mode="markers", name="hits",
                showlegend=False, meta=view,
                marker=dict(size=point_size, color=h.integral,
                            coloraxis="coloraxis"),
                customdata=h.integral,
                hovertemplate=("Channel %{x:.0f}<br>%{y:.1f} \u00b5s<br>"
                               "Charge %{customdata:.0f}"
                               "<extra></extra>")), **where)
        if band is not None and band["tpc"] == t:
            lo, hi = band["time"]
            fig.add_hrect(y0=lo, y1=hi, line_width=0, layer="below",
                          fillcolor=FLASH_BAND_COLOUR, opacity=0.18,
                          **where)
        _add_particles(fig, where, parts, _project_view(ev, plane, t), up=-1)
        lo, hi = det.CHANNEL_RANGES[view]
        for label, _, vw, colour, marker in vertices:
            if vw and not np.isnan(vw["time_us"]) \
                    and lo <= vw[plane] <= hi:
                fig.add_trace(go.Scatter(
                    x=[vw[plane]], y=[vw["time_us"]], legendgroup=label,
                    showlegend=label not in seen,
                    **_vertex_look(ev, label, colour, marker)), **where)
                seen.add(label)
        xlim, ylim = limits[view]
        fig.update_xaxes(title_text="Wire channel", range=list(xlim),
                         tickformat="d", **where)
        fig.update_yaxes(title_text="Drift time [\u00b5s]" if col == 1 else None,
                         range=list(ylim), **where)
        _true_scale(fig, where, ratio)
        _panel_title(fig, f"TPC {t} \u2014 {det.PLANE_NAMES[plane]}", **where)
        if plane == "C":        # its channels count up along the beam
            _beam_arrow(fig, **where)

    height = height or int(plot_h + 190)
    _tidy(fig, ev, "Wire planes", height=height,
          margin=dict(l=60, r=10, t=85, b=105),
          coloraxis=dict(colorscale=cmap or CHARGE_SCALE, cmin=0, cmax=CHARGE_MAX,
                         colorbar=_charge_bar()),
          legend=dict(orientation="h", yanchor="top", y=-65 / plot_h, x=0))
    return fig


# The strips of flash light next to the cathode view: their height and the
# gap to the hits, in pixels, and the bar width in cm. PMT columns are 30 cm
# apart.
FLASH_STRIP_PX = 130
FLASH_STRIP_GAP_PX = 28
FLASH_BAR_WIDTH_CM = 24.0
PMT_KIND_COLOURS = {"coated": "#8c8c8c", "uncoated": "#eb8a34"}


def flash_pe_by_z(ev, flash, min_pe=None, kind=None):
    """A flash's light summed over each column of PMTs along the beam.

    Returns {tpc: (z, pe, n_pmts)}, one entry for each side of the detector
    that saw light, with one value per PMT column. Empty without a flash or
    without PE per PMT in the file. `flash` is as in `flash_band`; `kind`
    keeps only the "coated" or the "uncoated" PMTs.
    """
    band = flash_band(ev, flash, min_pe)
    if band is None:
        return {}
    pds = det.load_pds_map()
    pe = _flash_pe(ev.flashes_above(min_pe), pds, band["index"])
    out = {}
    for tpc in (0, 1) if pe is not None else ():
        side = pds.is_pmt() & (pds.tpc == tpc)
        if kind is not None:
            side &= pds.sees_reflected_only() == (kind == "uncoated")
        if pe[side].sum() > 0:
            z, col, n = np.unique(np.round(pds.z[side], 1),
                                  return_inverse=True, return_counts=True)
            out[tpc] = z, np.bincount(col, weights=pe[side]), n
    return out


def _mirror_time(t_us, tpc):
    """Height of a drift time on the cathode view: 0 at the cathode (the full
    drift time), TPC 1 above it and TPC 0 below, anodes on the outside."""
    return (1 if tpc else -1) * (float(det.drift_time_us(0.0)) - t_us)


def _add_flash_bars(fig, ev, flash, tpc, row, min_pe=None):
    """The light on the PMTs of one TPC along Z, in a row of its own."""
    go, _ = _need_plotly()
    index = flash_band(ev, flash, min_pe)["index"]
    for kind, colour in PMT_KIND_COLOURS.items():
        sides = flash_pe_by_z(ev, flash, min_pe, kind)
        if tpc not in sides:
            continue
        z, pe, n = sides[tpc]
        # Relative to the tallest column of this type, on either side.
        top = max(v.max() for _, v, _ in sides.values())
        fig.add_trace(go.Bar(
            x=z / det.WIRE_PITCH_CM, y=100 * pe / top,
            width=FLASH_BAR_WIDTH_CM / det.WIRE_PITCH_CM,
            marker=dict(color=colour), cliponaxis=False,
            text=[f"{v:,.0f}" if v >= 0.5 else "" for v in pe],
            textposition="outside", textangle=0, textfont=dict(size=11),
            customdata=np.column_stack([z, n, pe]),
            hovertemplate=(f"TPC {tpc}, {kind} PMTs at Z = "
                           "%{customdata[0]:.0f} cm<br>%{customdata[2]:,.0f} PE in "
                           "%{customdata[1]:.0f} PMTs<br>%{y:.0f}% of the "
                           f"brightest {kind} column<extra></extra>"),
            name=f"Light, {kind} PMTs (tallest {top:,.0f} PE)",
            legendgroup=kind,
            showlegend=not any(t.legendgroup == kind for t in fig.data)),
            row=row, col=1)
    fig.update_yaxes(title_text="Light [% of max]", range=[0, 128],
                     tickvals=[0, 50, 100],
                     fixedrange=True, row=row, col=1)
    axis = fig.get_subplot(row, 1)
    fig.add_annotation(
        text=f"Flash {index}: PE per column on the TPC {tpc} PMTs, heights "
             "relative to the tallest of each type", showarrow=False,
        xref=axis.yaxis.anchor + " domain", yref=axis.xaxis.anchor + " domain",
        x=1, y=1, xanchor="right", yanchor="bottom", font=dict(size=12))


def plot_drift_view_interactive(ev, plane="C", point_size=4.0,
                                cmap=None, height=720, time_window=None,
                                flash=None, min_pe=None,
                                show_vertex=True, show_true_vertex=None,
                                show_true_particles=None):
    """Both TPCs in drift time, with the cathode in the middle. Needs plotly.

    The vertical axis is the measured drift time, with nothing assumed about
    when the particle crossed. It runs from the anode of TPC 1 at the top
    down to the cathode, then back out to the anode of TPC 0 at the bottom.
    The cathode is drawn at the full drift time. Charge that arrives later
    than that is out of time with the trigger, and falls beyond the cathode
    line, over the other TPC: hover to see which TPC a hit is in, or click a
    TPC in the legend to hide it.

    Zooming works as in `plot_projections_interactive`.

    On the collection plane, `flash` adds a strip with that flash's PE summed
    over each column of PMTs in Z: below the hits for the PMTs of TPC 0,
    above them for those of TPC 1, next to their anode. It shares the
    horizontal axis with the hits and zooms along with them. Each column
    holds PMTs of one type, shown by its colour, and its height is relative
    to the tallest column of that type; the number on top is the PE. See `flash_pe_by_z`.
    """
    go, make_subplots = _need_plotly()
    hits = ev.hits
    if time_window is not None:
        hits = hits.in_time(*time_window)
    shown = [hits.in_view(f"{plane}{t}") for t in (0, 1)]
    first = [det.CHANNEL_RANGES[f"{plane}{t}"][0] for t in (0, 1)]
    parts = _particles(ev, show_true_particles)
    band = flash_band(ev, flash, min_pe)
    is_c = plane == "C"

    lo, hi = 0, max(det.CHANNEL_RANGES[f"{plane}{t}"][1] - first[t]
                    for t in (0, 1))
    for t, h in enumerate(shown):
        if len(h):
            hi = max(hi, (h.channel - first[t]).max())

    # One row for the hits, and one on the outside of each TPC with light.
    lit = flash_pe_by_z(ev, flash, min_pe) if is_c else {}
    rows = [t for t in (1, "hits", 0) if t == "hits" or t in lit]
    hits_px = height - 155                     # less the margins, set below
    total_px = hits_px + len(lit) * (FLASH_STRIP_PX + FLASH_STRIP_GAP_PX)
    fig = make_subplots(
        rows=len(rows), cols=1, shared_xaxes=True,
        vertical_spacing=FLASH_STRIP_GAP_PX / total_px,
        row_heights=[hits_px if t == "hits" else FLASH_STRIP_PX for t in rows])
    main = dict(row=rows.index("hits") + 1, col=1)
    y_main = fig.get_subplot(**main).xaxis.anchor
    # --- the detector, named on the plot rather than in the legend
    for y, colour, name in ((0.0, "crimson", "Cathode"),
                            (_mirror_time(0.0, 1), "steelblue", "Anode, TPC 1"),
                            (_mirror_time(0.0, 0), "steelblue", "Anode, TPC 0")):
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[y, y], mode="lines", hoverinfo="skip",
            showlegend=False, line=dict(color=colour, width=2)), **main)
        fig.add_annotation(
            x=1, xref="paper", y=y, yref=y_main, text=name, showarrow=False,
            # Outside the drift volume, clear of most hits.
            xanchor="right", yanchor="top" if y < 0 else "bottom",
            font=dict(color=colour, size=12),
            bgcolor="rgba(255,255,255,0.8)")
    if band is not None:
        y0, y1 = (_mirror_time(t, band["tpc"]) for t in band["time"])
        fig.add_hrect(y0=min(y0, y1), y1=max(y0, y1), line_width=0,
                      layer="below", fillcolor=FLASH_BAND_COLOUR, opacity=0.18, **main)
    for t in lit:
        _add_flash_bars(fig, ev, flash, t, rows.index(t) + 1, min_pe)

    for t, h in enumerate(shown):
        if not len(h):
            continue
        wire = h.channel - first[t]
        where = "  (Z = %{customdata[2]:.0f} cm)" if is_c else ""
        fig.add_trace(go.Scatter(
            x=wire, y=_mirror_time(h.time_us, t), mode="markers",
            name=f"Hits, TPC {t}", meta=f"{plane}{t}",
            marker=dict(size=point_size, color=h.integral,
                        coloraxis="coloraxis"),
            customdata=np.column_stack(
                [h.integral, h.time_us, wire * det.WIRE_PITCH_CM]),
            hovertemplate=(f"TPC {t}, wire %{{x:.0f}}{where}<br>"
                           "Drift time %{customdata[1]:.1f} \u00b5s<br>"
                           "Charge %{customdata[0]:.0f}<extra></extra>")), **main)
    if not any(len(h) for h in shown):
        fig.add_annotation(text="No hits in this plane", xref="paper",
                           yref=y_main + " domain", x=0.5, y=0.5, showarrow=False)

    def place(vw, t):
        """(wire, height) of a vertex given on the wires, or None."""
        if not vw or np.isnan(vw[plane]) or np.isnan(vw["time_us"]):
            return None
        return vw[plane] - first[t], _mirror_time(vw["time_us"], t)

    if show_vertex:
        for label, v, vw, colour, marker in _vertices(ev, show_true_vertex):
            at = place(vw, int(det.tpc_of(v[0])))
            if at is not None:
                fig.add_trace(go.Scatter(
                    x=[at[0]], y=[at[1]],
                    **_vertex_look(ev, label, colour, marker)), **main)
    for t in (0, 1):
        view = _project_view(ev, plane, t)

        def project(pts, origin=None):
            ch, time = view(pts, origin)
            return ch - first[t], _mirror_time(time, t)

        _add_particles(fig, main, parts, project)

    if is_c:
        _beam_arrow(fig, **main)

    # The axis is mirrored, so its labels are written out: true drift times.
    full = float(det.drift_time_us(0.0))
    times = np.arange(det.READOUT_WINDOW_US[0], full - 60, 100.0)
    ticks = ([(_mirror_time(x, t), f"{x:.0f}") for x in times for t in (0, 1)]
             + [(0.0, f"{full:.0f}")])
    # The colour bar stands beside the hits it belongs to.
    lo_y, hi_y = fig.get_subplot(**main).yaxis.domain
    _tidy(fig, ev, f"{det.PLANE_NAMES[plane]} plane, cathode in the middle",
          height=total_px + 155, margin=dict(l=70, r=10, t=55, b=100),
          coloraxis=dict(colorscale=cmap or CHARGE_SCALE, cmin=0, cmax=CHARGE_MAX,
                         colorbar=_charge_bar(len=hi_y - lo_y, y=hi_y,
                             yanchor="top")),
          legend=dict(orientation="h", yanchor="top", y=-68 / total_px, x=0))
    top = _mirror_time(det.READOUT_WINDOW_US[0], 1)
    fig.update_yaxes(range=[-top, top], tickvals=[y for y, _ in ticks],
                     ticktext=[x for _, x in ticks], tickfont_size=11,
                     title_text="\u2190 TPC 0    Drift time [\u00b5s]    TPC 1 \u2192", **main)
    fig.update_xaxes(range=[lo, hi])
    fig.update_xaxes(row=len(rows), title_text="Wire number in the plane"
                     + (f"   (Z = wire \u00d7 {det.WIRE_PITCH_CM:g} cm)"
                        if is_c else ""), col=1)
    return fig


def plot_flash_times_interactive(ev, min_pe=None, highlight=None,
                                 beam_window=(0.0, 1.6), height=460):
    """`plot_flash_times`, zoomable. Needs plotly.

    Zoom in on the beam spill to separate the flashes around it. The
    arguments mean the same as in `plot_flash_times`; `highlight` is the
    number of a flash (counted after the cut) to circle.
    """
    go, _ = _need_plotly()
    cut = get_flash_min_pe() if min_pe is None else float(min_pe)
    fl = ev.flashes_above(cut)
    fig = go.Figure()
    if not len(fl):
        fig.add_annotation(text=_no_flash_text(cut), xref="paper",
                           yref="paper", x=0.5, y=0.5, showarrow=False)
        return _tidy(fig, ev, "Flash times", height=height)

    floor = max(cut, 0.5 * float(fl.total_pe[fl.total_pe > 0].min()), 1.0)
    fig.add_vrect(x0=beam_window[0], x1=beam_window[1], fillcolor="gold",
                  opacity=0.35, line=dict(color="goldenrod", width=1),
                  layer="below", annotation_text="Beam spill",
                  annotation_position="top right")
    for t, symbol in ((0, "circle"), (1, "square")):
        idx = np.where(fl.tpc == t)[0]
        if not len(idx):
            continue
        # A stem from the bottom of the plot to each flash.
        fig.add_trace(go.Scatter(
            x=[q for i in idx for q in (fl.time[i], fl.time[i], None)],
            y=[q for i in idx for q in (floor * 0.5, fl.total_pe[i], None)],
            mode="lines", line=dict(color=TPC_COLOURS[t], width=1),
            opacity=0.6, legendgroup=f"tpc{t}", showlegend=False,
            hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=fl.time[idx], y=fl.total_pe[idx], mode="markers",
            name=f"TPC {t}", legendgroup=f"tpc{t}", customdata=idx,
            marker=dict(color=TPC_COLOURS[t], symbol=symbol, size=9,
                        line=dict(color="white", width=1)),
            hovertemplate=(f"Flash %{{customdata}}, TPC {t}<br>"
                           "t = %{x:.2f} \u00b5s<br>%{y:,.0f} PE"
                           "<extra></extra>")))
    if highlight is not None and 0 <= int(highlight) < len(fl):
        h = int(highlight)
        fig.add_trace(go.Scatter(
            x=[fl.time[h]], y=[fl.total_pe[h]], mode="markers",
            name=f"Selected: flash {h}", hoverinfo="skip",
            marker=dict(size=20, symbol="circle-open",
                        line=dict(color="red", width=2.5), color="red")))
    if cut > 0:
        fig.add_hline(y=cut, line=dict(color="#777777", dash="dash", width=1))
        # On a log axis an annotation is placed by the log of its value.
        fig.add_annotation(text=f"Cut: {cut:g} PE", x=1, xref="paper",
                           y=np.log10(cut), xanchor="right", yanchor="top",
                           showarrow=False, font=dict(color="#555555", size=12))
    _tidy(fig, ev, "Flash times", height=height,
          margin=dict(l=70, r=10, t=60, b=90),
          legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
    fig.update_xaxes(title_text="Flash time [\u00b5s]")
    fig.update_yaxes(title_text="Total light [PE]", type="log", dtick=1,
                     range=[np.log10(floor * 0.7),
                            np.log10(float(fl.total_pe.max()) * 2)])
    return fig


def flash_picker_figure(ev, min_pe=None):
    """`plot_flash_times_interactive` as the slim strip `lc.browse` uses to
    pick a flash. The last trace is an empty circle, to put around it."""
    go, _ = _need_plotly()
    fig = plot_flash_times_interactive(ev, min_pe=min_pe, height=215)
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="markers", name="selected", showlegend=False,
        hoverinfo="skip", marker=dict(size=18, symbol="circle-open",
                                      line=dict(color="red", width=2.5),
                                      color="red")))
    fig.update_layout(
        title=dict(text="<b>Flashes</b>   click one to select it, click it "
                        "again to clear", font=dict(size=13)),
        margin=dict(l=70, r=10, t=34, b=42), hovermode="closest",
        legend=dict(orientation="h", x=1, xanchor="right", y=1.0,
                    yanchor="bottom"))
    fig.update_xaxes(title_standoff=2)
    fig.update_yaxes(title_text="PE")
    return fig


# Starting viewpoints for the plotly 3D view. The scene axes are
# (Z, X, Y), so its x is the beam direction and its z is up. `eye` is in
# units of the scene box, measured from its centre.
PLOTLY_CAMERAS = {
    # Upstream of the detector looking downstream: Z = 0 face nearest,
    # Z = 500 at the back.
    "beam": dict(eye=dict(x=-1.9, y=0.0, z=0.0), up=dict(x=0, y=0, z=1),
                 center=dict(x=0, y=0, z=0)),
    "side": dict(eye=dict(x=0.0, y=-2.2, z=0.0), up=dict(x=0, y=0, z=1),
                 center=dict(x=0, y=0, z=0)),
    "top": dict(eye=dict(x=0.0, y=0.0, z=2.2), up=dict(x=1, y=0, z=0),
                center=dict(x=0, y=0, z=0)),
}


def _plotly_camera(camera):
    """A plotly scene camera from a name, a dict, or None (plotly's own)."""
    if camera is None:
        return None
    if isinstance(camera, dict):
        return camera
    try:
        return PLOTLY_CAMERAS[camera]
    except KeyError:
        raise ValueError(f"camera must be one of {list(PLOTLY_CAMERAS)}, "
                         f"None or a plotly camera dict, not {camera!r}")


def plot_3d_interactive(ev, view="C", point_size=2.0, cmap=None,
                        height=700, show_vertex=True, show_tracks=True,
                        time_window=None, show_pds=True, pds_flash=None,
                        pds=None, min_pe=None, flash=None, camera="beam",
                        show_light=True,
                        show_true_vertex=None, show_true_particles=None):
    """A rotatable 3D view, for notebooks. Needs plotly.

    Drag to rotate, scroll to zoom, hover a point to read its charge.
    Colab has plotly preinstalled; elsewhere: pip install plotly

    `show_pds` draws the 120 PMTs on the two walls behind the anode
    planes, to scale, coated and uncoated as separate traces so the
    legend switches them on and off. If the event has flashes, the light
    each PMT saw is painted on the discs themselves; `pds_flash` picks
    which flash (default: the brightest; a number counts flashes after
    the TotalPE cut, `min_pe`) and `pds` takes a corrected map.

    PMTs are drawn as in `plot_light`: every one an empty, to-scale
    circle, and those that saw light a disc inside it, coloured and
    sized by PE relative to the brightest PMT of its kind, coated or
    uncoated.

    `flash` (a flash number, "beam" or "brightest") draws that flash as a
    smeared ellipsoid: centred on its OpFlash X/Y/Z centre, with 1-sigma
    radii of 10 cm along the drift and the flash
    widths in Y and Z. Shells at 0.5, 1 and 1.5 sigma fade outwards, cut
    off at the edges of the flash's TPC. If the file cannot give Y/Z
    widths, the allowed drift region is drawn as a slab instead (see
    `flash_band`). It also picks the PMT light shown, unless `pds_flash`
    is given.

    `show_true_vertex=True` adds the simulated vertex (default: the global
    `lc.set_show_true_vertex`, off).

    `show_true_particles=True` lists the true particles at the vertex
    (default: the global `lc.set_show_true_particles`, off). Only
    those above fixed kinetic energy thresholds, see `ev.true_particles`.
    Each one's momentum is drawn as an arrow, 150 cm for 1 GeV/c
    (`ARROW_CM_PER_GEV`), if the file has it (TruePrimariesStartP).

    `show_light=False` leaves every PMT as an empty circle.

    `camera` sets the starting viewpoint: "beam" (default) looks
    downstream along the beam, from Z = 0 towards Z = 500, with Y up;
    "side", "top", None for plotly's own oblique view, or a plotly
    camera dict.
    """
    go, _ = _need_plotly()
    sp = ev.spacepoints(view, time_window=time_window)
    traces = []

    if len(sp):
        traces.append(go.Scatter3d(
            x=sp.z, y=sp.x, z=sp.y, mode="markers", name="Charge",
            showlegend=False,
            marker=dict(size=point_size, color=sp.charge, colorscale=cmap or CHARGE_SCALE,
                        cmin=0, cmax=CHARGE_MAX, opacity=0.85,
                        colorbar=_charge_bar(len=0.42,
                                           y=0.76)),
            hovertemplate=("Z %{x:.1f} cm<br>X %{y:.1f} cm<br>"
                           "Y %{z:.1f} cm<br>charge %{marker.color:.0f}"
                           "<extra></extra>"),
        ))

    if show_tracks:
        tr = ev.tracks
        for i in range(len(tr)):
            s, e = tr.start[i], tr.end[i]
            traces.append(go.Scatter3d(
                x=[s[2], e[2]], y=[s[0], e[0]], z=[s[1], e[1]],
                mode="lines", line=dict(color="black", width=4),
                name=f"track {i} ({tr.length[i]:.0f} cm)",
            ))

    if show_vertex:
        for label, v, _, colour, marker in _vertices(ev, show_true_vertex):
            look = _vertex_look(ev, label, colour, marker)
            if not _vertex_number(label):
                del look["hoverinfo"]
            look["marker"].update(size=7, symbol="diamond")
            traces.append(go.Scatter3d(x=[v[2]], y=[v[0]], z=[v[1]], **look))

    parts = _particles(ev, show_true_particles)
    traces += _arrow_traces(go, parts)
    notes = [dict(x=z, y=x, z=y, **_particle_note(labels))
             for (x, y, z), labels in _labels_by_start(parts).items()]

    # Wireframe of the active volume, so the event has somewhere to sit.
    av = det.ACTIVE_VOLUME
    x0, x1 = av["x"]; y0, y1 = av["y"]; z0, z1 = av["z"]
    corners = [(z0, x0, y0), (z1, x0, y0), (z1, x1, y0), (z0, x1, y0),
               (z0, x0, y0), (z0, x0, y1), (z1, x0, y1), (z1, x1, y1),
               (z0, x1, y1), (z0, x0, y1)]
    extra = [((z1, x0, y0), (z1, x0, y1)), ((z1, x1, y0), (z1, x1, y1)),
             ((z0, x1, y0), (z0, x1, y1))]
    traces.append(go.Scatter3d(
        x=[c[0] for c in corners], y=[c[1] for c in corners],
        z=[c[2] for c in corners], mode="lines", name="Active volume", showlegend=False,
        line=dict(color="#aaaaaa", width=2), hoverinfo="skip"))
    for a, b in extra:
        traces.append(go.Scatter3d(
            x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]], mode="lines",
            line=dict(color="#aaaaaa", width=2), showlegend=False,
            hoverinfo="skip"))

    # The cathode plane down the middle, and the two anodes it drifts to.
    zz, yy = np.meshgrid(np.linspace(z0, z1, 2), np.linspace(y0, y1, 2))

    band = flash_band(ev, flash, min_pe)
    blob = _flash_ellipsoid(ev, band, min_pe)
    if blob is not None:
        # Nested translucent shells: dense in the middle, fading outwards.
        for n, (ez, ex, ey, i, j, k) in enumerate(blob["shells"]):
            traces.append(go.Mesh3d(
                x=ez, y=ex, z=ey, i=i, j=j, k=k,
                color=FLASH_BAND_COLOUR, opacity=FLASH_SHELL_OPACITY,
                name=f"Flash {band['index']}", legendgroup="flash",
                showlegend=n == 0, hovertext=blob["text"],
                hoverinfo="text"))
    elif band is not None:
        bx0, bx1 = band["x"]
        # A closed box from the two X edges over the active Z-Y face.
        bz = [z0, z1, z1, z0, z0, z1, z1, z0]
        bxs = [bx0, bx0, bx1, bx1, bx0, bx0, bx1, bx1]
        by = [y0, y0, y0, y0, y1, y1, y1, y1]
        traces.append(go.Mesh3d(
            x=bz, y=bxs, z=by,
            i=[0, 0, 4, 4, 0, 0, 1, 1, 0, 0, 3, 3],
            j=[1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 2, 6],
            k=[2, 3, 6, 7, 5, 4, 6, 5, 7, 4, 6, 7],
            color=FLASH_BAND_COLOUR, opacity=0.15, flatshading=True,
            name=(f"flash {band['index']} X = {band['x_centre']:+.0f} "
                  f"\u00b1 {(bx1 - bx0) / 2:.0f} cm"
                  if bx1 - bx0 > 0 else f"flash {band['index']} X"),
            showlegend=True, hoverinfo="name"))
    traces.append(go.Surface(
        x=zz, y=np.full_like(zz, det.CATHODE_X_CM), z=yy,
        showscale=False, opacity=0.12,
        colorscale=[[0, "crimson"], [1, "crimson"]],
        name="Cathode", showlegend=True, hoverinfo="skip"))
    for sign in (-1, 1):
        traces.append(go.Surface(
            x=zz, y=np.full_like(zz, sign * det.ANODE_X_CM), z=yy,
            showscale=False, opacity=0.06,
            colorscale=[[0, "steelblue"], [1, "steelblue"]],
            name="Anodes", showlegend=bool(sign == 1), hoverinfo="skip"))

    # The beam direction: an arrow lying flat on the floor, which still reads
    # as one when looking along the beam.
    tail, tip, side = z0 + 20, z0 + 200, 100.0
    traces.append(go.Scatter3d(
        x=[tail, tip, tip - 45, tip, tip - 45],
        y=[side, side, side - 18, side, side + 18], z=[y0 + 1.0] * 5,
        mode="lines+text", text=["Beam", "", "", "", ""],
        textposition="bottom center",
        textfont=dict(size=12, color=BEAM_COLOUR), showlegend=False,
        line=dict(color=BEAM_COLOUR, width=4), hoverinfo="skip"))

    # The PMTs, on the two walls just behind the anode planes, drawn to
    # scale as 8 inch discs.
    if show_pds:
        pds = _resolve_pds(pds)

        pe = None
        fl = ev.flashes_above(min_pe)
        if show_light and len(fl) and len(fl.pe_per_channel):
            if pds_flash is not None:
                idx = int(pds_flash)
            elif band is not None:
                idx = band["index"]
            else:
                idx = fl.brightest()
            pe = _flash_pe(fl, pds, idx)
        is_pmt = pds.is_pmt()
        lit = ((pe > 0) & is_pmt if pe is not None
               else np.zeros(len(pds), bool))

        # Every PMT as an empty circle, pale so that the event stands out.
        styles = [
            ("coated",   is_pmt & ~pds.sees_reflected_only(), "#b0b0b0"),
            ("uncoated", is_pmt & pds.sees_reflected_only(), "#e8b27a"),
        ]
        if lit.any():
            fraction, best = _pmt_fraction(pe, pds)
        for kind, kind_mask, colour in styles:
            label = f"PMTs, {kind}"
            if not kind_mask.any():
                continue
            vz, vx, vy, text = _pds_rings(pds, kind_mask)
            traces.append(go.Scatter3d(
                x=vz, y=vx, z=vy, mode="lines",
                line=dict(color=colour, width=2),
                name=label + (f" (max {best[kind]:,.0f} PE)" if lit.any() else
                              f" ({int(kind_mask.sum())})"), showlegend=True,
                text=[t and f"{t}  {label}" for t in text],
                hoverinfo="text",
            ))

        if lit.any():
            scale = _disc_scale(fraction)
            uncoated = pds.sees_reflected_only()
            vz, vx, vy, i, j, k, cell, vch = _pds_mesh(pds, lit, scale=scale)
            traces.append(go.Mesh3d(
                x=vz, y=vx, z=vy, i=i, j=j, k=k,
                intensity=100 * fraction[cell], intensitymode="cell",
                colorscale="Plasma", cmin=0.0, cmax=100.0,
                showscale=True, flatshading=True, opacity=1.0,
                colorbar=_colorbar("Light, % of<br>brightest PMT<br>of its type",
                                   len=0.42, y=0.27),
                name="Light seen", showlegend=False,
                hovertext=[
                    f"ch {int(pds.channel[c])}  {pe[c]:.1f} PE<br>"
                    f"{fraction[c]:.0%} of the brightest "
                    f"{'uncoated' if uncoated[c] else 'coated'} PMT"
                    for c in vch],
                hoverinfo="text",
            ))

    fig = go.Figure(traces)
    axis = dict(showbackground=False, gridcolor="#e4e4e4", zeroline=False,
                tickfont=dict(size=11), nticks=6)
    _tidy(fig, ev, "3D view", height=height, margin=dict(l=0, r=0, t=45, b=0),
          legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01,
                      itemsizing="constant", bgcolor="rgba(255,255,255,0.7)"),
          scene=dict(
              xaxis=dict(title=AXIS_TITLES["z"],
                         range=list(det.PLOT_LIMITS["z"]), **axis),
              yaxis=dict(title=AXIS_TITLES["x"],
                         range=[-220.0, 220.0] if show_pds
                         else list(det.PLOT_LIMITS["x"]), **axis),
              zaxis=dict(title=AXIS_TITLES["y"],
                         range=list(det.PLOT_LIMITS["y"]), **axis),
              # "data" draws the axes in proportion to their ranges, so
              # 1 cm of Z, X and Y is the same length on screen.
              aspectmode="data", dragmode="turntable", annotations=notes,
              camera=_plotly_camera(camera)))
    return fig


def plot_hit_times(ev, bins=120, figsize=(11, 4), window=None,
                   by_tpc=True, log=True, flash=None,
                   min_pe=None):
    """When the charge arrived, across the whole readout.

    Without a light signal this is the only timing information there is.
    Beam activity sits in a narrow band of drift time; cosmic muons arrive
    at random and spread across the full window. Shading a window here is
    the charge-only stand-in for flash matching.

    `flash` shades when charge from that flash's X +/- 10 cm
    reaches the anode (see `flash_band`).
    """
    use_notebook_style()
    fig, ax = plt.subplots(figsize=figsize)
    h = ev.hits

    if not len(h):
        ax.text(0.5, 0.5, "no hits", transform=ax.transAxes, ha="center",
                color="grey")
        return _close_and_return(fig)

    lo, hi = det.READOUT_WINDOW_US
    edges = np.linspace(lo, hi, bins + 1)

    if by_tpc:
        for t in (0, 1):
            ht = h.in_tpc(t)
            if len(ht):
                ax.hist(ht.time_us, bins=edges, histtype="step", lw=1.4,
                        label=f"TPC {t}  ({len(ht)} hits)")
    else:
        ax.hist(h.time_us, bins=edges, histtype="step", lw=1.4,
                label=f"all hits ({len(h)})")

    if window:
        ax.axvspan(window[0], window[1], color="gold", alpha=0.3, zorder=0,
                   label=f"selected {window[0]:.0f} to {window[1]:.0f} us")

    band = flash_band(ev, flash, min_pe)
    if band is not None:
        # Say which TPC: only that half's hits can come from this flash.
        _span(ax, band, "v", key="time",
              label=band["label"] + f" (TPC {band['tpc']})")

    # Where the reconstructed vertex sits in time, if there is one.
    rv = ev.reco_vertex_wire
    if rv and not np.isnan(rv["time_us"]):
        ax.axvline(rv["time_us"], color="magenta", ls="--", lw=1.5,
                   label="reco vertex time")

    if log:
        ax.set_yscale("log")
    ax.set_xlabel(r"hit drift time [$\mu$s]")
    ax.set_ylabel("hits per bin")
    ax.set_xlim(lo, hi)
    ax.set_title(f"Charge arrival time — {ev.label}", fontsize=11)
    ax.legend(fontsize=8)
    return _close_and_return(fig)
