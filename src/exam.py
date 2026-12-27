"""The exam in `lc.browse(f, exam=True)`: classify the neutrino interaction
by eye, then compare with the simulation.
"""
from __future__ import annotations

import numpy as np

from .io import LEPTONS, TRUE_KE_THRESHOLDS


def _math(letter, up="", down=""):
    """A symbol typeset as LaTeX would. In HTML, because widgets show real
    LaTeX only where the notebook has MathJax loaded for them."""
    small = "<span style='font-size:70%;vertical-align:{}'>{}</span>"
    return ("<span style='font:italic 17px \"STIX Two Text\","
            "\"Times New Roman\",serif'>" + letter
            + (small.format("super", up) if up else "")
            + (small.format("sub", down) if down else "") + "</span>")


FLAVOURS = {"numu": "\u03bd\u03bc", "nue": "\u03bde"}        # on the buttons
FLAVOUR_SYMBOLS = {"numu": _math("\u03bd", down="\u03bc"),
                   "nue": _math("\u03bd", down="e")}

# What is counted: (key as in detector.particle_species, symbol on the form).
MULTIPLICITIES = (("proton", _math("p")),
                  ("pion", _math("\u03c0", up="\u00b1")),
                  ("pi0", _math("\u03c0", up="0")),
                  ("muon", _math("\u03bc", up="\u00b1")),
                  ("electron", _math("e", up="\u00b1")))

# Buttons take plain text only, so their second letter is made a subscript by
# raising the first one. Without this style they still read correctly.
FLAVOUR_STYLE = """<style>
.exam-flavour button {font: italic 12px "STIX Two Text","Times New Roman",serif}
.exam-flavour button::first-letter {font-size: 18px; vertical-align: 4px}
</style>"""


# Interaction modes on the form. Asked for, but never scored.
MODES = ("QE", "MEC", "RES", "DIS", "COH")


def exam_truth(ev):
    """The right answers for an event, or None if it cannot be asked.

    A dict with `interactions`, the number of neutrino interactions in the
    active volume, and for the one with the most visible energy: `current`
    ("CC" or "NC"), `flavour` ("numu" or "nue", also for antineutrinos),
    `mode` (None if the file does not tell), `vertex`, and the number of each
    of MULTIPLICITIES above TRUE_KE_THRESHOLDS.

    None without truth in the file, or when no neutrino interacted in the
    active volume.
    """
    from .detector import particle_species

    inside = [k for k, i in enumerate(ev.interactions) if i.in_detector]
    if not inside:
        return None
    shown = {k: [p for p in ev.true_particles() if p.interaction == k]
             for k in inside}

    def visible(k):
        return sum(p.kinetic_energy for p in shown[k]
                   if particle_species(p.pdg) != "neutron")

    main = max(inside, key=visible)
    inter, pdg = ev.interactions[main], set(np.abs(ev.primaries_of(main)))
    # The outgoing lepton gives the flavour, and the current where the file
    # does not.
    current = inter.current
    if current not in ("CC", "NC"):
        current = "CC" if {11, 13} & pdg else "NC"
    flavours = {LEPTONS[p][1] for p in pdg
                if p in LEPTONS and LEPTONS[p][0] == current}
    if len(flavours) != 1:
        return None

    kinds = [particle_species(p.pdg) for p in shown[main]]
    return dict(interactions=len(inside), current=current,
                flavour=flavours.pop(), mode=inter.mode, vertex=inter.vertex,
                **{k: kinds.count(k) for k, _ in MULTIPLICITIES})


# Why a question may not be scored.
NOT_SCORED = {"Flavour": "not scored: it cannot be seen in an NC event",
              "Mode": "not scored"}


def grade(answer, truth):
    """[(question, answer, truth, right?)]; right is None if not scored.

    The flavour is not scored in an NC event: the outgoing neutrino leaves
    no trace, so nothing in the detector tells it. The mode never is.
    """
    rows = [("Interactions", answer["interactions"], truth["interactions"],
             answer["interactions"] == truth["interactions"]),
            ("Current", answer["current"], truth["current"],
             answer["current"] == truth["current"]),
            ("Flavour", FLAVOUR_SYMBOLS.get(answer["flavour"], "\u2013"),
             FLAVOUR_SYMBOLS[truth["flavour"]],
             None if truth["current"] == "NC"
             else answer["flavour"] == truth["flavour"]),
            ("Mode", answer["mode"] or "\u2013",
             truth["mode"] or "not in the file", None)]
    return rows + [(name, answer[k], truth[k], answer[k] == truth[k])
                   for k, name in MULTIPLICITIES]


def _score(rows):
    marks = [ok for *_, ok in rows if ok is not None]
    return sum(marks), len(marks)


class ExamForm:
    """The answer form. `widget` goes in the browser; `load(number, event)`
    shows an event's form, or its marked answers if already submitted."""

    def __init__(self, w, on_submit):
        self.answers = {}           # event number -> graded rows
        self._number, self._truth, self._on_submit = None, None, on_submit
        style = {"description_width": "100px"}

        def choice(name, options, width="280px"):
            b = w.ToggleButtons(options=options, value=None, description=name,
                                style=style, layout=w.Layout(
                                    width=width, flex="0 0 auto"))
            b.style.button_width = "60px"
            return b

        self.current = choice("Current", ["CC", "NC"])
        self.flavour = choice("Flavour", [(v, k) for k, v in FLAVOURS.items()])
        self.mode = choice("Mode (not scored)", MODES, "350px")
        self.interactions = w.BoundedIntText(
            value=1, min=1, max=20, layout=w.Layout(width="60px"))
        self.flavour.add_class("exam-flavour")
        self.current.observe(self._current_changed, names="value")
        self.counts = {
            k: w.BoundedIntText(value=0, min=0, max=50,
                                layout=w.Layout(width="60px"))
            for k, _ in MULTIPLICITIES}
        self.submit = w.Button(description="Submit answer",
                               button_style="primary")
        self.submit.on_click(self._submit)
        self.message, self.total = w.HTML(), w.HTML()
        limits = ", ".join(f"{name} {TRUE_KE_THRESHOLDS[k]:g}"
                           for k, name in MULTIPLICITIES
                           if TRUE_KE_THRESHOLDS[k])
        self.form = w.VBox([
            w.HBox([w.Label("Number of neutrino interactions"),
                    self.interactions]),
            w.HBox([self.current, self.flavour, self.mode],
                   layout=w.Layout(flex_flow="row wrap")),
            w.HBox([w.HBox([w.HTML(name, layout=w.Layout(margin="2px 4px 2px "
                                                         "24px")),
                            self.counts[k]]) for k, name in MULTIPLICITIES],
                   layout=w.Layout(flex_flow="row wrap")),
            w.HTML("If there is more than one interaction, describe the one "
                   "with the most visible energy. Count only its particles "
                   f"with a kinetic energy above, in MeV: {limits}. Count every "
                   f"{dict(MULTIPLICITIES)['pi0']}."),
            self.submit])
        self.widget = w.VBox(
            [w.HTML(FLAVOUR_STYLE
                    + "<b>Exam: what happened in this event?</b>"),
             self.form, self.message, self.total],
            layout=w.Layout(border="1px solid #bbbbbb", padding="8px",
                            margin="6px 0"))

    @property
    def answered(self):
        """Whether the event on screen has been submitted."""
        return self._number in self.answers

    def load(self, number, ev):
        self._number, self._truth = number, exam_truth(ev)
        self.current.value = self.flavour.value = self.mode.value = None
        self.interactions.value = 1
        for box in self.counts.values():
            box.value = 0
        self._show()

    def _current_changed(self, change):
        """No flavour to choose in an NC event: it cannot be seen."""
        nc = change["new"] == "NC"
        if nc:
            self.flavour.value = None
        self.flavour.disabled = nc

    def _submit(self, _):
        if self.answered or self._truth is None:
            return
        answer = dict(current=self.current.value, flavour=self.flavour.value,
                      mode=self.mode.value,
                      interactions=self.interactions.value,
                      **{k: b.value for k, b in self.counts.items()})
        if answer["current"] is None:
            self.message.value = "Choose CC or NC first."
            return
        if answer["current"] == "CC" and answer["flavour"] is None:
            self.message.value = "Choose the neutrino flavour first."
            return
        self.answers[self._number] = grade(answer, self._truth)
        self._show()
        self._on_submit()

    def _show(self):
        asked = self._truth is not None
        self.form.layout.display = \
            None if asked and not self.answered else "none"
        self.message.value = (
            self._table(self.answers[self._number]) + self._which()
            if self.answered else ""
            if asked else "This event is not part of the exam: it has no "
            "neutrino interaction inside the detector.")
        scores = [_score(r) for r in self.answers.values()]
        if scores:
            got, of = map(sum, zip(*scores))
            full = sum(a == b for a, b in scores)
            self.total.value = (
                f"<b>Total: {got} / {of}</b> ({got / of:.0%}) over "
                f"{len(scores)} event{'s' if len(scores) > 1 else ''}, "
                f"{full} fully right")

    def _which(self):
        """Which interaction the truth is about, if there are several."""
        if self._truth["interactions"] == 1:
            return ""
        return ("<br>The truth is for the interaction at X, Y, Z = "
                "{:.0f}, {:.0f}, {:.0f} cm.".format(*self._truth["vertex"]))

    @staticmethod
    def _table(rows):
        mark = {True: "<span style='color:#1a7f37'>\u2713</span>",
                False: "<span style='color:#cf222e'>\u2717</span>"}
        cell = "<td style='padding:1px 14px 1px 0'>"
        body = "".join(f"<tr>{cell}{q}</td>{cell}{a}</td>{cell}{t}</td>"
                       f"{cell}{NOT_SCORED[q] if ok is None else mark[ok]}</td></tr>" for q, a, t, ok in rows)
        got, of = _score(rows)
        return ("<table><tr>" + "".join(
            f"{cell}<b>{h}</b></td>" for h in ("", "Your answer", "Truth", ""))
            + f"</tr>{body}</table><b>This event: {got} / {of}</b>")
