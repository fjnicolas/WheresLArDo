"""Interactive event browsing for notebooks.

`browse(f)` steps through the events of a file (type the event number or
use the arrows) with a choice of view. Every hit is always shown.

When the file has the OpFlash (light) branches, the browser also gets a
TotalPE cut and a strip with every flash, PE against time: click one to
select it. It is then painted on the PMTs, and its allowed drift region is
drawn on the charge views. See also `select_flash`.
"""
from __future__ import annotations

import base64
import contextlib
import io
import sys
import traceback

import matplotlib.pyplot as plt
import numpy as np

from . import detector as det
from . import display
from .charge import (MAX_SELECTIONS, SELECTION_COLOURS, describe, dqdx,
                     plot_dqdx)
from .exam import ExamForm, exam_truth
from .io import (get_flash_min_pe,
                 show_true_particles as _show_particles,
                 show_true_vertex as _show_truth)


def _flash_options(fl, spill=(0.0, 1.6)):
    """(label, index) pairs for a flash dropdown, in time order."""
    return [
        (f"{i}:  t = {fl.time[i]:.2f} \u00b5s,  {fl.total_pe[i]:,.0f} PE,  "
         f"TPC {int(fl.tpc[i])}"
         + ("   \u2190 beam spill" if spill[0] <= fl.time[i] <= spill[1]
            else ""),
         int(i))
        for i in np.argsort(fl.time)
    ]


# Scrolling zooms the 2D panels too, as it does in 3D by default.
PLOTLY_CONFIG = {"scrollZoom": True}


def _figure_output(fig):
    """One notebook output (a display_data dict) for a figure."""
    if hasattr(fig, "to_plotly_json"):
        # The mimebundle of the renderer configured for this frontend
        # (Colab, Jupyter, VS Code). Not IPython's format_display_data:
        # plotly figures answer that by displaying themselves, which from
        # a widget callback lands outside the browser.
        try:
            data, md = dict(fig._repr_mimebundle_(config=PLOTLY_CONFIG)), {}
        except Exception:
            data, md = {}, {}
        if not any(k != "text/plain" for k in data):
            # No renderer answered (no live kernel): plain HTML still works.
            data = {"text/html": fig.to_html(include_plotlyjs="cdn",
                                             full_html=False,
                                             config=PLOTLY_CONFIG),
                    "text/plain": "<plotly Figure>"}
            md = {}
        return {"output_type": "display_data", "data": data, "metadata": md}
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return {"output_type": "display_data",
            "data": {"image/png": base64.b64encode(buf.getvalue()).decode(),
                     "text/plain": "<Figure>"},
            "metadata": {}}


def _render(out, build):
    """Replace everything in Output widget `out` with what `build` makes.

    `build()` may print, and returns the figures to show. The outputs are
    assembled first and swapped in with one assignment. The usual
    `with out: out.clear_output(wait=True); display(fig)` relies on the
    frontend honouring a deferred clear, and some (VS Code, Colab) do not,
    so each redraw piled its figures under the previous ones.
    """
    text = io.StringIO()
    figs, err = [], None
    with contextlib.redirect_stdout(text):
        try:
            figs = build() or []
        except Exception:
            err = traceback.format_exc()
    outputs = []
    if text.getvalue():
        outputs.append({"output_type": "stream", "name": "stdout",
                        "text": text.getvalue()})
    if err:
        outputs.append({"output_type": "stream", "name": "stderr",
                        "text": err})
    for fig in figs:
        try:
            outputs.append(_figure_output(fig))
        except Exception:
            outputs.append({"output_type": "stream", "name": "stderr",
                            "text": traceback.format_exc()})
    out.outputs = tuple(outputs)


def _widgets():
    try:
        import ipywidgets as w
        from IPython.display import display as idisplay
        return w, idisplay
    except ImportError as exc:
        raise ImportError(
            "The interactive browser needs ipywidgets:\n"
            "    pip install ipywidgets"
        ) from exc


def _figure_widget():
    """plotly's FigureWidget, whose clicks and selections reach Python.
    ImportError without the anywidget package."""
    import plotly.graph_objects as go
    if "google.colab" in sys.modules:
        from google.colab import output
        output.enable_custom_widget_manager()
    go.FigureWidget()                   # fails here if it cannot work
    return go.FigureWidget


class HitSelector:
    """A display whose hits can be selected with the mouse, up to
    MAX_SELECTIONS times, and the dQ/dx of the selections under it. `widget`
    goes in the browser."""

    HINT = ("Draw a loop around the hits of one track, on the collection "
            f"plane. Up to {MAX_SELECTIONS} selections are compared below. "
            "The toolbar has a box instead of the loop, and \"Pan\" to move "
            "around; scroll to zoom.")

    def __init__(self, w):
        self._make, self._fig, self._ev = _figure_widget(), None, None
        self._figure, self._out = w.VBox([]), w.Output()
        self._results = []              # one DQDX per selection
        last = w.Button(description="Remove last")
        clear = w.Button(description="Clear all")
        last.on_click(lambda _: self._keep(len(self._results) - 1))
        clear.on_click(lambda _: self._keep(0))
        self.widget = w.VBox([w.HTML(self.HINT), w.HBox([last, clear]),
                              self._figure, self._out])

    def show(self, ev, fig):
        old, self._ev, self._results = self._fig, ev, []
        # One halo for each selection, drawn behind the hits.
        halos = [dict(type="scatter", x=[], y=[], mode="markers",
                      name=f"Selection {n}", hoverinfo="skip",
                      showlegend=False, marker=dict(size=11, color=colour))
                 for n, colour in enumerate(SELECTION_COLOURS, start=1)]
        self._fig = self._make(data=halos + list(fig.data), layout=fig.layout)
        self._fig.update_layout(dragmode="lasso")
        self._fig._config = dict(PLOTLY_CONFIG, displaylogo=False)
        for trace in self._fig.data:
            if trace.type == "scatter":
                trace.on_selection(self._selected)
                trace.on_deselect(self._undim)
        self._figure.children, self._out.outputs = (self._fig,), ()
        if old is not None:
            old.close()

    def _undim(self, trace, *_):
        """Plotly fades whatever is not selected; the halos do that job."""
        trace.selectedpoints = None

    def _selected(self, trace, points, _):
        # Called for every trace, also for those without a selection.
        self._undim(trace)
        picked = points.point_inds
        if trace.meta is None or not picked:
            return
        # Erase the loop: the next one would drag it around when started
        # inside it. Plotly does not tell Python about the loop, so assigning
        # an empty `layout.selections` does nothing.
        self._fig._send_relayout_msg({"selections": []})
        note = ""
        if trace.meta[0] != "C":
            note = "Hits can be selected on the collection plane only."
        elif len(self._results) == MAX_SELECTIONS:
            note = (f"There are already {MAX_SELECTIONS} selections: remove "
                    "one to add another.")
        else:
            try:
                self._results.append(dqdx(self._ev, int(trace.meta[1]), picked))
            except ValueError as exc:
                note = str(exc)
        self._update(note)

    def _keep(self, n):
        """Keep only the first `n` selections."""
        del self._results[max(n, 0):]
        self._update()

    def _update(self, note=""):
        """Draw the halos and the results of the current selections."""
        hits = {t.meta: t for t in self._fig.data if t.meta is not None}
        with self._fig.batch_update():
            for n in range(MAX_SELECTIONS):
                halo, on = self._fig.data[n], n < len(self._results)
                halo.showlegend = on
                if on:
                    result = self._results[n]
                    trace = hits[f"C{result.tpc}"]
                    halo.xaxis, halo.yaxis = trace.xaxis, trace.yaxis
                    halo.x = np.asarray(trace.x)[result.selected]
                    halo.y = np.asarray(trace.y)[result.selected]
                else:
                    halo.x = halo.y = []

        def build():
            if note:
                print(note + "\n")
            if not self._results:
                return []
            print(describe(self._results))
            return [plot_dqdx(self._results)]

        _render(self._out, build)


class FlashPicker:
    """The strip of flashes above the views: PE against time, clickable.

    `widget` goes in the browser. `load(event, min_pe)` shows an event's
    flashes, `mark(i)` circles one, and `on_pick(i)` is called with the flash
    that was clicked.
    """

    def __init__(self, w, on_pick):
        self._make, self._on_pick = _figure_widget(), on_pick
        self._fig, self._flashes = None, None
        self.widget = w.VBox([])

    def load(self, ev, min_pe):
        old, self._flashes = self._fig, ev.flashes_above(min_pe)
        self._fig = self._make(display.flash_picker_figure(ev, min_pe))
        self._fig._config = dict(PLOTLY_CONFIG, displaylogo=False)
        for trace in self._fig.data:
            if trace.customdata is not None:
                trace.on_click(self._clicked)
        self.widget.children = (self._fig,)
        if old is not None:
            old.close()

    def _clicked(self, trace, points, _):
        if points.point_inds:
            self._on_pick(int(trace.customdata[points.point_inds[0]]))

    def mark(self, i):
        if self._fig is None or not len(self._flashes):
            return
        fl, on = self._flashes, i is not None and i < len(self._flashes)
        with self._fig.batch_update():
            ring = self._fig.data[-1]
            ring.x = [float(fl.time[i])] if on else []
            ring.y = [float(fl.total_pe[i])] if on else []


def _flash_picker(w, on_pick):
    """A FlashPicker, or None where plotly has no clickable figures: that
    needs the anywidget package. The flash list then does the job alone."""
    try:
        return FlashPicker(w, on_pick)
    except ImportError:
        return None


def _band(c):
    """Keyword arguments that draw the selected flash's X band, if any."""
    return dict(flash=c["flash"], min_pe=c["min_pe"])


def _truth(c):
    """Keyword argument for the browser's "true vertex" tick box."""
    return dict(show_true_vertex=c["truth"])


def _event_truth(c):
    """Keyword arguments for the true vertex and true particles, for the
    views that draw the event itself."""
    return dict(show_true_particles=c["particles"], **_truth(c))


def _summary(ev, c):
    """The lines printed above the figure.

    What only the simulation knows is left out until one of the two truth
    boxes is ticked, so that a hand scan is not given the answer.
    """
    def row(name, text):
        return f"{name:<16}{text}"

    lines = [f"Run {ev.run}, subrun {ev.subrun}, event {ev.event_id}",
             row("Charge", f"{len(ev.hits):,} hits, "
                           f"{len(ev.spacepoints()):,} 3D points")]
    if c["optical"]:
        fl = ev.flashes_above(c["min_pe"])
        lines.append(row("Light", f"{len(fl)} of {len(ev.all_flashes)} flashes "
                                  f"above {c['min_pe']:g} PE"))
        i = c["flash"]
        if i is not None and i < len(fl):
            lines.append(row("Selected flash",
                             f"{i}: t = {fl.time[i]:.2f} \u00b5s, "
                             f"{fl.total_pe[i]:,.0f} PE, TPC {int(fl.tpc[i])}, "
                             f"X = {fl.x[i]:+.0f} cm"))
    rv = ev.reco_vertex
    if rv:
        lines.append(row("Reco vertex", "X, Y, Z = "
                         "{:.1f}, {:.1f}, {:.1f} cm".format(*rv)))
    if c["truth"] or c["particles"]:
        found, shown = ev.interactions, ev.true_particles()
        if len(found) > 1:
            lines.append(row("Interactions", len(found)))
        for k, inter in enumerate(found):
            lines.append(row("True neutrino" if len(found) == 1
                             else f"Interaction {k + 1}", inter.label))
            if c["truth"]:
                lines.append(row("  True vertex", "X, Y, Z = "
                                 "{:.1f}, {:.1f}, {:.1f} cm".format(
                                     *inter.vertex)
                                 + ("" if inter.in_detector else
                                    "  (outside the active volume)")))
            if c["particles"]:
                own = [p.label for p in shown if p.interaction == k]
                lines.append(row("  Particles", ", ".join(own) or "none "
                                 "above threshold in the active volume"))
        rest = [p.label for p in shown if p.interaction is None]
        if c["particles"] and rest:
            lines.append(row("Other particles", ", ".join(rest)))
    return "\n".join(lines) + "\n"


# The one view the TPC buttons and plane boxes apply to.
WIRE_VIEW = "Wire planes"
DRIFT_VIEW = "2D collection plane"


def _wire_view(ev, c):
    if not c["planes"]:
        return None
    return display.plot_wire_planes_interactive(
        ev, tpc=c["tpc"], planes=c["planes"], **_band(c), **_event_truth(c))


# Each view is (label shown in the dropdown, function(ev, context) -> figure).
# The browser always shows every hit; `c["flash"]` is the selected flash
# number (counted after the TotalPE cut) or None.
def _views():
    return {
        "3D rotatable":
            lambda ev, c: display.plot_3d_interactive(
                ev, view=c["view"], show_light=c["flash"] is not None,
                **_band(c), **_event_truth(c)),
        DRIFT_VIEW:
            lambda ev, c: display.plot_drift_view_interactive(
                ev, plane="C", **_band(c), **_event_truth(c)),
        "Flash times":
            lambda ev, c: display.plot_flash_times_interactive(
                ev, min_pe=c["min_pe"], highlight=c["flash"]),
        WIRE_VIEW: _wire_view,
        "3D projections":
            lambda ev, c: display.plot_projections_interactive(
                ev, view=c["view"], **_band(c), **_event_truth(c)),
    }


NO_FLASH = ("none", "none")


def _find_view(name, views):
    """The view called `name`, ignoring case and anything in brackets."""
    key = str(name).split(" (")[0].strip().lower()
    for v in views:
        if v.lower() == key:
            return v
    raise ValueError(f"No view called {name!r}. Choose from {list(views)}.")


def browse(f, view="3D rotatable", plane="C", tpc=None,
           show_summary=True, min_pe=None, event=None, random=True,
           show_true_vertex=None, show_true_particles=None, planes="UVC",
           exam=False):
    """Step through the events in a file.

    Controls: the event number (type it, or step with the arrows) and
    which view. While the "Wire planes" view is chosen there are also
    buttons for TPC 0, TPC 1 or both, and a tick box for each plane; they
    start at `tpc` (0, 1 or None for both) and `planes` (e.g. "C" for
    collection only). The 3D points come from the collection plane unless
    `plane` says "U" or "V". Every hit is always shown.

    It opens on a random event and the arrows go through the file in random
    order, each event once; the left arrow goes back to the ones already
    seen. The order is new every time, unless `random` is a number: the same
    number always gives the same order. `random=False` goes through the file
    in order, from the first event. `event` sets where to start.

    `exam=True` adds a form to fill in for each event: how many neutrinos
    interacted, CC or NC, the flavour, the mode (not scored), and how many
    protons, charged pions, neutral pions, muons and electrons came out.
    Submitting marks it against the simulation and adds it to the total; an
    answer cannot be changed afterwards. The two truth boxes stay locked
    until then. The arrows skip events with no neutrino interaction inside
    the detector, see `src.exam.exam_truth`.

    In the projections, the wire planes and the cathode view, scroll over a
    panel to zoom that panel alone, drag to move it, and double-click to go
    back. "Zoom" in the plot's toolbar makes dragging select a box to zoom
    into. Changing a control redraws them.

    On the collection plane, `Select hits for dQ/dx` lets you draw a loop
    around some hits, up to three times. Their charge per wire is then
    divided by the length of track in front of that wire, which follows from
    the direction of the track there, in 3D, see `src.charge.dqdx`.

    The `True vertex` box draws the simulated vertex of each neutrino
    interaction, numbered if there are several, and adds it to the summary. It starts unticked, unless `show_true_vertex=True` or the
    global `lc.set_show_true_vertex` says otherwise.

    The `True particles` box lists the simulated particles at each vertex,
    with their kinetic energies, also unticked at first
    (`show_true_particles=True` or the global
    `lc.set_show_true_particles` change that). Only particles above fixed
    kinetic energy thresholds are listed (`TRUE_KE_THRESHOLDS` in io.py).
    Their momenta are drawn as arrows, 150 cm for 1 GeV/c, projected on
    the 2D views.

    With optical data the `Flash times` view plots every
    OpFlash passing the `Min PE` cut (starts at `min_pe`, else the global
    `lc.set_flash_min_pe`). A strip with the same plot stays above every
    view: click a flash there to select it, and again to clear it. The
    `Flash` list and its arrows do the same. None is selected at first. The
    selected flash is circled in that view, painted on the PMTs (rotatable
    3D view), and its allowed drift region -- OpFlash X +/- 10 cm -- is
    drawn on the charge views.
    The cathode view adds bars with its PE summed over each column of PMTs
    in Z. The 3D views and their projections draw the flash itself, as an
    ellipsoid with 10 cm as its drift width and the flash's own Y and Z
    widths.
    """
    w, idisplay = _widgets()
    plotters = _views()
    style = {"description_width": "80px"}
    n_events = len(f)
    optical = bool(getattr(f, "has_optical", False))

    # The order the arrows follow, starting from `event` if there is one.
    order = list(range(n_events))
    if random is not False:
        rng = np.random.default_rng(None if random is True else int(random))
        order = rng.permutation(n_events).tolist()
    if event is None:
        event = order[0] if order else 0
    event = min(max(int(event), 0), max(n_events - 1, 0))
    if random is not False and order:
        order.remove(event)
        order.insert(0, event)

    def asked(i):
        """Whether the arrows stop at this event."""
        return not exam or exam_truth(f.event(i)) is not None

    if exam:
        k = order.index(event) if order else 0
        event = next((i for i in order[k:] + order[:k] if asked(i)), None)
        if event is None:
            raise ValueError("No event in this file can be used in an exam: "
                             "it needs the simulated neutrino interaction.")

    # --- event: a number box with arrows, not a slider
    def arrow(icon, tip):
        return w.Button(icon=icon, tooltip=tip, layout=w.Layout(width="40px"))

    ev_box = w.BoundedIntText(value=event,
                              min=0, max=max(n_events - 1, 0), step=1,
                              description="Event", style=style,
                              layout=w.Layout(width="170px"))
    ev_prev = arrow("chevron-left", "previous event")
    ev_next = arrow("chevron-right", "next event")
    ev_count = w.Label(f"0 to {max(n_events - 1, 0)}"
                       + (", random order" if random is not False else ""))

    which = w.Dropdown(options=list(plotters), value=_find_view(view, plotters),
                       description="View", style=style,
                       layout=w.Layout(width="310px"))
    truth = w.Checkbox(value=_show_truth(show_true_vertex),
                       description="True vertex", indent=False,
                       layout=w.Layout(width="130px"))
    particles = w.Checkbox(value=_show_particles(show_true_particles),
                           description="True particles", indent=False,
                           layout=w.Layout(width="130px"))

    # --- only where hits can be selected
    select = w.Checkbox(value=False, description="Select hits for dQ/dx",
                        indent=False, layout=w.Layout(width="190px"))
    try:
        selector = HitSelector(w)
    except ImportError:
        selector = None
        select.disabled = True
        select.description = "Select hits for dQ/dx (needs anywidget)"
        select.layout.width = "320px"

    # --- only for the wire planes
    tpcs = w.ToggleButtons(options=[("TPC 0", 0), ("TPC 1", 1),
                                    ("Both", "both")],
                           value="both" if tpc is None else tpc,
                           description="TPC", style=style)
    tpcs.style.button_width = "60px"
    plane_boxes = {
        p: w.Checkbox(value=p in planes, description=name, indent=False,
                      layout=w.Layout(width="130px"))
        for p, name in det.PLANE_NAMES.items()}
    wire_row = w.HBox([tpcs, w.Label("Planes", layout=w.Layout(
        margin="2px 8px 2px 24px"))] + list(plane_boxes.values()))

    # --- flashes
    minpe = w.BoundedFloatText(
        value=float(get_flash_min_pe() if min_pe is None else min_pe),
        min=0.0, max=1e9, step=10.0, description="Min PE",
        style=style, layout=w.Layout(width="170px"))
    flashpick = w.Dropdown(options=[NO_FLASH], value="none",
                           description="Flash", style=style,
                           layout=w.Layout(width="460px"))
    fl_prev = arrow("chevron-left", "earlier flash")
    fl_next = arrow("chevron-right", "later flash")

    def pick(i):
        """A click on a flash selects it, or clears it if it already is."""
        flashpick.value = "none" if flashpick.value == i else i

    def flash_changed(*_):
        if picker is not None:
            picker.mark(selected())
        redraw()

    picker = _flash_picker(w, pick) if optical else None

    out = w.Output()
    busy = [False]          # True while controls are being set from code

    def current_event():
        return f.event(ev_box.value)

    def selected():
        v = flashpick.value
        return v if isinstance(v, int) else None

    def refresh_flashes():
        """Rebuild the flash list for this event and cut; nothing selected."""
        if not optical:
            return
        fl = current_event().flashes_above(minpe.value)
        busy[0] = True
        try:
            flashpick.options = [NO_FLASH] + _flash_options(fl)
            flashpick.value = "none"
        finally:
            busy[0] = False
        if picker is not None:
            picker.load(current_event(), minpe.value)

    def context():
        return dict(view=plane,
                    tpc=None if tpcs.value == "both" else tpcs.value,
                    planes="".join(p for p, b in plane_boxes.items()
                                   if b.value),
                    min_pe=minpe.value, flash=selected(),
                    truth=truth.value, particles=particles.value,
                    optical=optical)

    def redraw(*_):
        if busy[0]:
            return

        selecting = select.value and select.layout.display is None
        if selector is not None:
            selector.widget.layout.display = "none"

        def build():
            ev = current_event()
            c = context()
            if show_summary:
                print(_summary(ev, c))
            fig = plotters[which.value](ev, c)
            if fig is None:
                print("No plane selected: tick at least one of U, V and "
                      "Collection.")
                return []
            if selecting:
                selector.show(ev, fig)
                selector.widget.layout.display = None
                return []
            return [fig]

        _render(out, build)

    def lock_truth():
        """In an exam, no truth before the event is answered."""
        for box in (truth, particles):
            box.disabled = not form.answered

    form = ExamForm(w, on_submit=lock_truth) if exam else None

    def load_exam():
        if form is None:
            return
        form.load(ev_box.value, current_event())
        busy[0] = True
        try:
            truth.value = particles.value = False
        finally:
            busy[0] = False
        lock_truth()

    def new_event(change):
        if change["owner"] is ev_box:
            load_exam()
        refresh_flashes()
        redraw()

    def step_event(d):
        if order:
            k = order.index(ev_box.value) + d
            while 0 <= k < n_events and not asked(order[k]):
                k += d
            if 0 <= k < n_events:
                ev_box.value = order[k]

    def step_flash(d):
        opts = [v for _, v in flashpick.options]
        if len(opts) <= 1:
            return
        k = opts.index(flashpick.value) + d
        # "none" sits at position 0; stepping wraps through the flashes.
        if k < 1:
            k = len(opts) - 1
        elif k >= len(opts):
            k = 1
        flashpick.value = opts[k]

    def fit_controls(*_):
        """Offer only what the chosen view uses."""
        wire_row.layout.display = None if which.value == WIRE_VIEW else "none"
        select.layout.display = (
            None if which.value == DRIFT_VIEW or
            (which.value == WIRE_VIEW and plane_boxes["C"].value) else "none")

    fit_controls()
    for ctrl in (which, plane_boxes["C"]):
        ctrl.observe(fit_controls, names="value")
    for ctrl in (which, tpcs, truth, particles, select, *plane_boxes.values()):
        ctrl.observe(redraw, names="value")
    ev_box.observe(new_event, names="value")
    minpe.observe(new_event, names="value")
    flashpick.observe(flash_changed, names="value")
    ev_prev.on_click(lambda _: step_event(-1))
    ev_next.on_click(lambda _: step_event(+1))
    fl_prev.on_click(lambda _: step_flash(-1))
    fl_next.on_click(lambda _: step_flash(+1))

    rows = [w.HBox([ev_box, ev_prev, ev_next, ev_count, which]),
            w.HBox([truth, particles, select])]
    if optical:
        rows.append(w.HBox([minpe, flashpick, fl_prev, fl_next]))
        if picker is not None:
            rows.append(picker.widget)
        else:
            rows.append(w.HTML("To pick flashes by clicking on a plot, run "
                               "<code>pip install anywidget</code> and "
                               "restart the kernel."))
    rows.append(wire_row)
    if form is not None:
        rows.append(form.widget)
    rows.append(out)
    if selector is not None:
        rows.append(selector.widget)
    idisplay(w.VBox(rows))
    load_exam()
    refresh_flashes()
    redraw()


def select_flash(f, event=0, spill=(0.0, 1.6), min_pe=None):
    """Pick a flash and show the charge that arrived with it.

    This needs the OpFlash branches in the file. Choose a flash from the
    list and the wire views are cropped to the drift-time window that flash
    implies, which is flash matching done by hand.

    `min_pe` is the TotalPE cut on the list (default: the global
    `lc.set_flash_min_pe`); the `min PE` box changes it on the fly.
    """
    w, idisplay = _widgets()
    ev = f.event(event)

    if not len(ev.all_flashes):
        print("This file has no optical data, so there are no flashes to "
              "select.\nUse lc.plot_hit_times(ev) and a time "
              "window instead: it is the same idea using charge alone.")
        return

    style = {"description_width": "80px"}
    minpe = w.BoundedFloatText(
        value=float(get_flash_min_pe() if min_pe is None else min_pe),
        min=0.0, max=1e9, step=10.0, description="min PE",
        style=style, layout=w.Layout(width="180px"))
    picker = w.Dropdown(options=[], description="flash", style=style,
                        layout=w.Layout(width="620px"))
    width = w.FloatSlider(value=10.0, min=1.0, max=200.0, step=1.0,
                          description="+/- us", continuous_update=False,
                          style=style)
    out = w.Output()
    state = {"fl": None, "busy": False}

    def refresh():
        fl = ev.flashes_above(minpe.value)
        state["fl"] = fl
        state["busy"] = True
        try:
            picker.options = _flash_options(fl, spill)
            picker.value = fl.brightest() if len(fl) else None
        finally:
            state["busy"] = False

    def redraw(*_):
        if state["busy"]:
            return
        fl = state["fl"]

        def build():
            if not len(fl):
                print(f"No flash in this event has TotalPE >= "
                      f"{minpe.value:g} PE. Lower the cut.")
                return
            i = picker.value
            t0 = float(fl.time[i])
            window = (t0 - width.value, t0 + width.value)
            print(f"flash {i}: t = {t0:.2f} us, {fl.total_pe[i]:.0f} PE, "
                  f"TPC {int(fl.tpc[i])}")
            kept = len(ev.hits.in_time(*window))
            print(f"charge in {window[0]:.0f} to {window[1]:.0f} us: "
                  f"{kept} of {len(ev.hits)} hits\n")
            return [display.plot_light(ev, flash=i, min_pe=minpe.value),
                    display.plot_wire_planes(ev, tpc=int(fl.tpc[i]),
                                             time_window=window, flash=i,
                                             min_pe=minpe.value)]

        _render(out, build)

    def new_cut(_):
        refresh()
        redraw()

    for ctrl in (picker, width):
        ctrl.observe(redraw, names="value")
    minpe.observe(new_cut, names="value")

    idisplay(w.VBox([w.HBox([minpe, picker, width]), out]))
    refresh()
    redraw()
