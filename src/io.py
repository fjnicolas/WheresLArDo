"""Reading LArTPC analysis trees with uproot.

The classes here turn the flat branch names of the analysis tree into
something a student can explore with tab-completion:

    f = open_file("sample.root")
    ev = f.event(0)
    ev.hits.channel, ev.hits.time_us, ev.hits.integral
    ev.interactions, ev.primaries, ev.flashes
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

import numpy as np
import uproot

from . import detector

# Where the analysis tree may live, most likely first. All variables, charge
# and light, are in this one tree.
TREE_NAME = "AnaTPCTree"
TREE_CANDIDATES = [f"AnaEVD/{TREE_NAME}", f"ana/{TREE_NAME}",
                   f"anatree/{TREE_NAME}", TREE_NAME]

# OpFlash branches. The analyzer's members are fOpFlashTime etc.; the
# branches drop the "f".
OPFLASH_TIME_BRANCHES = ("OpFlashTime", "fOpFlashTime")

# Flashes dimmer than this (TotalPE) are dropped from `ev.flashes`, and so
# from every flash display. Change it with `set_flash_min_pe`.
FLASH_MIN_PE = 1000.0


def set_flash_min_pe(min_pe: float = 0.0) -> float:
    """Keep only OpFlashes with TotalPE >= `min_pe`, everywhere.

    The cut applies to `ev.flashes` and therefore to every flash display
    and picker. 0 switches it off. Returns the previous value. Any display
    also takes `min_pe=` to override the cut for one call.
    """
    global FLASH_MIN_PE
    old, FLASH_MIN_PE = FLASH_MIN_PE, max(float(min_pe), 0.0)
    return old


def get_flash_min_pe() -> float:
    """The TotalPE cut currently applied to `ev.flashes`."""
    return FLASH_MIN_PE


# Whether displays and summaries reveal the true (simulated) vertex. Off
# by default, so a hand scan is not given the answer.
SHOW_TRUE_VERTEX = False


def set_show_true_vertex(show: bool = True) -> bool:
    """Show (or hide) the true vertex in every display and summary.

    Hidden by default. Each display also takes `show_true_vertex=` to
    override this for one call. Returns the previous value.
    """
    global SHOW_TRUE_VERTEX
    old, SHOW_TRUE_VERTEX = SHOW_TRUE_VERTEX, bool(show)
    return old


def show_true_vertex(override=None) -> bool:
    """The per-call `override` if given, else the global setting."""
    return SHOW_TRUE_VERTEX if override is None else bool(override)


# A primary starting closer than this to a true vertex came from it.
SAME_VERTEX_CM = 10.0

# Whether displays draw the true particles leaving the vertex. Off by
# default, for the same reason.
SHOW_TRUE_PARTICLES = False

# Minimum kinetic energy, in MeV, for a true particle to be displayed.
# Fixed on purpose: every display of an event lists the same particles.
TRUE_KE_THRESHOLDS = MappingProxyType({
    "muon": 25.0, "proton": 50.0, "pion": 25.0, "electron": 10.0,
    "photon": 10.0, "pi0": 0.0, "neutron": 50.0, "other": 50.0,
})


def set_show_true_particles(show: bool = True) -> bool:
    """Draw (or hide) the true particles in every display.

    Hidden by default. Each display also takes `show_true_particles=` to
    override this for one call. Returns the previous value.
    """
    global SHOW_TRUE_PARTICLES
    old, SHOW_TRUE_PARTICLES = SHOW_TRUE_PARTICLES, bool(show)
    return old


def show_true_particles(override=None) -> bool:
    """The per-call `override` if given, else the global setting."""
    return SHOW_TRUE_PARTICLES if override is None else bool(override)


def _ttree_keys(handle):
    """Every TTree in the file, as (path without cycle, key)."""
    out = []
    for key, cls in handle.classnames(recursive=True).items():
        if cls == "TTree" or cls.startswith("TTree"):
            out.append((key.split(";")[0], key))
    return out


def _find_tree(handle, candidates=TREE_CANDIDATES):
    """The analysis tree: a known path, else any tree named like one, else
    the only tree in the file. None if it cannot tell."""
    trees = _ttree_keys(handle)
    paths = {p: k for p, k in trees}
    for name in candidates:
        if name in paths:
            return handle[paths[name]]
    wanted = {c.split("/")[-1] for c in candidates}
    for p, k in trees:
        if p.split("/")[-1] in wanted:
            return handle[k]
    if len({p for p, _ in trees}) == 1:
        return handle[trees[0][1]]
    return None


def _np(value):
    """Coerce an awkward/py value into a flat numpy array."""
    if value is None:
        return np.array([])
    if hasattr(value, "to_numpy"):
        try:
            return np.asarray(value.to_numpy())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        value = value.tolist()
    return np.atleast_1d(np.asarray(value))


def _scalar(value, default=np.nan):
    """Coerce a possibly-array value into a single float."""
    if value is None:
        return default
    arr = _np(value)
    if arr.size == 0:
        return default
    return float(arr.flat[0])


def _unflatten(flat, counts):
    """Rebuild a list of arrays from a flat array plus per-entry counts.

    Some files store a vector<vector<T>> directly; others store it flattened
    with a companion count branch. This handles the second case.
    """
    flat = _np(flat)
    counts = _np(counts).astype(int)
    out, start = [], 0
    for n in counts:
        out.append(flat[start:start + n])
        start += n
    return out


def _parse_view(view):
    """Normalise a view specifier into (plane letter, tpc or None)."""
    if isinstance(view, (int, np.integer)):
        return detector.INDEX_PLANE[int(view)], None
    v = str(view).strip().upper()
    if v and v[-1] in "01" and len(v) > 1:
        return v[0], int(v[-1])
    return v[0], None


# --------------------------------------------------------------- containers
@dataclass
class Hits:
    """Reconstructed TPC hits: a pulse of charge on one wire at one time.

    Where the file provides it, each hit also carries a reconstructed 3D
    position (`x`, `y`, `z`). Hits that could not be matched across the
    planes have that position set to a large negative sentinel; use
    `matched()` to drop them.
    """
    channel: np.ndarray = field(default_factory=lambda: np.array([]))
    peak_tick: np.ndarray = field(default_factory=lambda: np.array([]))
    integral: np.ndarray = field(default_factory=lambda: np.array([]))
    chi2: np.ndarray = field(default_factory=lambda: np.array([]))
    cluster_id: np.ndarray = field(default_factory=lambda: np.array([]))
    view: np.ndarray = field(default_factory=lambda: np.array([]))
    x: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))

    _FIELDS = ("channel", "peak_tick", "integral", "chi2", "cluster_id",
               "view", "x", "y", "z")

    def __len__(self):
        return len(self.channel)

    def _select(self, mask) -> "Hits":
        """Apply a boolean mask, keeping only the arrays that are filled."""
        n = len(self.channel)
        out = {}
        for name in self._FIELDS:
            arr = getattr(self, name)
            out[name] = arr[mask] if len(arr) == n else np.array([])
        return Hits(**out)

    @property
    def time_us(self) -> np.ndarray:
        """Hit time in microseconds relative to the trigger."""
        return detector.tick_to_us(self.peak_tick)

    @property
    def has_positions(self) -> bool:
        return len(self.x) == len(self.channel) and len(self.x) > 0

    def in_view(self, view) -> "Hits":
        """Select the hits of one readout view.

        `view` may be "C0" (collection plane of TPC 0), a bare plane letter
        "C" (both TPCs), or a plane index 0/1/2.

        The per-hit `HitsView` branch is used when the file has it, since it
        is authoritative; otherwise the channel ranges are used.
        """
        plane, tpc = _parse_view(view)

        if len(self.view) == len(self.channel) and len(self.view):
            m = self.view == detector.PLANE_INDEX[plane]
            if tpc is not None:
                m = m & (detector.tpc_from_channel(self.channel) == tpc)
        else:
            keys = ([f"{plane}{tpc}"] if tpc is not None
                    else [f"{plane}0", f"{plane}1"])
            m = np.zeros(len(self.channel), dtype=bool)
            for k in keys:
                if k not in detector.CHANNEL_RANGES:
                    continue
                lo, hi = detector.CHANNEL_RANGES[k]
                # Inclusive at both ends: the original macro used `> lo`,
                # which silently dropped the first wire of every view.
                m |= (self.channel >= lo) & (self.channel <= hi)
        return self._select(m)

    def in_time(self, t_min_us, t_max_us) -> "Hits":
        """Only the hits whose charge arrived inside a time window.

        With no light signal this is the one timing handle available: beam
        activity sits in a narrow band of drift time, cosmics are spread
        across the whole readout.
        """
        t = self.time_us
        return self._select((t >= t_min_us) & (t <= t_max_us))

    def in_tpc(self, tpc: int) -> "Hits":
        return self._select(detector.tpc_from_channel(self.channel) == int(tpc))

    def matched(self) -> "Hits":
        """Only the hits that have a real reconstructed 3D position."""
        if not self.has_positions:
            return Hits()
        s = detector.UNMATCHED_SENTINEL
        m = (self.x > s) & (self.y > s) & (self.z > s)
        return self._select(m)

    @property
    def total_charge(self) -> float:
        """Summed hit integral, a rough proxy for deposited energy."""
        return float(np.sum(self.integral)) if len(self.integral) else 0.0


@dataclass
class SpacePoints:
    """Reconstructed points in real 3D space, with their charge."""
    x: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))
    charge: np.ndarray = field(default_factory=lambda: np.array([]))
    source: str = ""

    def __len__(self):
        return len(self.x)

    def extent(self):
        """(dx, dy, dz) spanned by the points, in cm."""
        if not len(self):
            return (0.0, 0.0, 0.0)
        return (float(np.ptp(self.x)), float(np.ptp(self.y)), float(np.ptp(self.z)))


@dataclass
class Primaries:
    """Truth-level particles coming straight out of the interaction.

    `energy` is the total energy in GeV, rest mass included; use
    `kinetic_energy` to compare with a threshold.
    """
    pdg: np.ndarray = field(default_factory=lambda: np.array([]))
    energy: np.ndarray = field(default_factory=lambda: np.array([]))
    x: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))
    t: np.ndarray = field(default_factory=lambda: np.array([]))
    # Momentum at the start, (n, 3) in GeV/c. NaN where the file has none.
    p: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    def __len__(self):
        return len(self.pdg)

    @property
    def kinetic_energy(self) -> np.ndarray:
        """Total energy minus rest mass, in GeV. NaN for unlisted masses."""
        mass = np.array([detector.pdg_mass(p) for p in self.pdg], dtype=float)
        return self.energy - mass

    def table(self):
        """Rows of (name, PDG, energy in GeV) for printing."""
        return [(detector.pdg_name(p), int(p), float(e))
                for p, e in zip(self.pdg, self.energy)]


@dataclass
class TrueParticle:
    """One true particle chosen for display."""
    pdg: int
    kinetic_energy: float       # GeV
    start: np.ndarray           # cm
    interaction: int | None = None      # number in `ev.interactions`
    momentum: np.ndarray | None = None  # (px, py, pz), GeV/c; None if unknown

    @property
    def label(self) -> str:
        ke = self.kinetic_energy
        return (f"{detector.pdg_symbol(self.pdg)} "
                + (f"{ke * 1000:.0f} MeV" if np.isfinite(ke) else "(KE ?)"))


# IntMode and the outgoing leptons: what they say about an interaction.
MODE_NAMES = {0: "QE", 1: "RES", 2: "DIS", 3: "COH", 10: "MEC"}
LEPTONS = {13: ("CC", "numu"), 11: ("CC", "nue"),
           14: ("NC", "numu"), 12: ("NC", "nue")}


@dataclass
class Interaction:
    """One simulated neutrino interaction. An event can have several."""
    vertex: tuple               # (x, y, z), cm
    energy: float = np.nan      # of the neutrino, GeV
    time_us: float = np.nan
    current: str = "?"          # "CC" or "NC"
    mode: str | None = None     # "QE", "MEC"...; None if not in the file
    in_fiducial: bool = False
    counts: dict = field(default_factory=dict)      # particles, by name
    stored_wire: dict | None = None     # the vertex on the wires, if stored

    @property
    def in_detector(self) -> bool:
        """Whether it happened inside the active argon. Neutrinos that
        interact in the material around it have a true vertex too, but not
        one to draw as if it were part of the picture."""
        return all(lo <= c <= hi for c, (lo, hi) in zip(
            self.vertex, (detector.ACTIVE_VOLUME[k] for k in "xyz")))

    @property
    def wire(self):
        """The vertex on each readout view, as a dict of U, V, C and time_us,
        or None outside the detector. Projected from its 3D position when the
        file marks the stored channels as missing (-1)."""
        if not self.in_detector:
            return None
        vw = self.stored_wire
        if vw is None or min(vw["U"], vw["V"], vw["C"]) >= 0:
            return vw
        x, y, z = self.vertex
        ch = detector.project_to_wires(y, z, int(detector.tpc_of(x)))
        return dict({k: float(c) for k, c in ch.items()},
                    time_us=float(detector.drift_time_us(x)
                                  + np.nan_to_num(self.time_us)))

    @property
    def label(self) -> str:
        """Such as "CC QE, 0.81 GeV"."""
        kind = " ".join(t for t in (self.current, self.mode)
                        if t and t != "?")
        energy = (f"{self.energy:.2f} GeV" if np.isfinite(self.energy)
                  else "")
        return ", ".join(t for t in (kind, energy) if t)


@dataclass
class Flashes:
    """Optical flashes: bursts of scintillation light, grouped in time.

    `time` is in us. `x`, `y`, `z` are the light-weighted flash centres in
    cm (`x` is NaN when the file does not store it). `pe_per_channel[i]`
    is the PE seen by each photon detector in flash i, indexed like the
    rows of `lc.load_pds_map()`.

    `y_width`, `z_width` are the flash's 1-sigma extent in cm: the file's
    own OpFlashYWidth / ZWidth if stored, otherwise the PE^2-weighted RMS
    of the PMT positions about the flash centre (NaN without PE per PMT).
    """
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    total_pe: np.ndarray = field(default_factory=lambda: np.array([]))
    tpc: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))
    pe_per_channel: list = field(default_factory=list)
    x: np.ndarray = field(default_factory=lambda: np.array([]))
    y_width: np.ndarray = field(default_factory=lambda: np.array([]))
    z_width: np.ndarray = field(default_factory=lambda: np.array([]))

    def __len__(self):
        return len(self.time)

    def brightest(self) -> int:
        """Index of the flash with the most light. -1 if there are none."""
        return int(np.argmax(self.total_pe)) if len(self) else -1

    def select(self, mask) -> "Flashes":
        """The flashes where `mask` is true, every field kept in step."""
        mask = np.asarray(mask, dtype=bool)
        def cut(a):
            a = np.asarray(a)
            return a[mask] if len(a) == len(mask) else a
        pe = ([p for p, keep in zip(self.pe_per_channel, mask) if keep]
              if len(self.pe_per_channel) == len(mask) else [])
        return Flashes(time=cut(self.time), total_pe=cut(self.total_pe),
                       tpc=cut(self.tpc), y=cut(self.y), z=cut(self.z),
                       pe_per_channel=pe, x=cut(self.x),
                       y_width=cut(self.y_width), z_width=cut(self.z_width))

    def above(self, min_pe: float) -> "Flashes":
        """Only the flashes with total_pe >= min_pe."""
        if not len(self) or not min_pe or min_pe <= 0:
            return self
        return self.select(self.total_pe >= float(min_pe))


@dataclass
class Tracks:
    """Reconstructed particle trajectories (PFParticles)."""
    start: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    end: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pdg: np.ndarray = field(default_factory=lambda: np.array([]))
    dedx: list = field(default_factory=list)
    residual_range: list = field(default_factory=list)

    def __len__(self):
        return len(self.start)

    @property
    def length(self) -> np.ndarray:
        """Straight-line length of each track, in cm."""
        if not len(self):
            return np.array([])
        return np.linalg.norm(self.end - self.start, axis=1)

    def direction(self, i: int) -> np.ndarray:
        """Unit vector along track `i`."""
        d = self.end[i] - self.start[i]
        n = np.linalg.norm(d)
        return d / n if n > 0 else d


# ------------------------------------------------------------------- Event
class Event:
    """One readout of the detector, with everything the display needs.

    Hits, tracks, flashes and primaries are unpacked once, on first use.
    """

    def __init__(self, raw: dict, index: int):
        self._raw = raw
        self.index = index

    # -- identity -----------------------------------------------------
    def _id(self, *names):
        for n in names:
            if n in self._raw:
                return int(_scalar(self._raw[n], -1))
        return -1

    @property
    def run(self):     return self._id("RunID", "runID")
    @property
    def subrun(self):  return self._id("SubRunID", "subrunID")
    @property
    def event_id(self): return self._id("EventID", "eventID")

    @property
    def label(self) -> str:
        return f"Run {self.run}  Subrun {self.subrun}  Event {self.event_id}"

    def has(self, branch: str) -> bool:
        return branch in self._raw

    def raw(self, branch, default=None):
        """Escape hatch: the untouched branch, for anything not wrapped below."""
        return self._raw.get(branch, default)

    def branches(self):
        """Every branch name present, for students who want to go digging."""
        return sorted(self._raw.keys())

    # -- TPC ----------------------------------------------------------
    @cached_property
    def hits(self) -> Hits:
        if not self.has("HitsChannel"):
            return Hits()
        n = len(_np(self._raw["HitsChannel"]))
        def pick(name):
            a = _np(self._raw.get(name))
            return a if len(a) == n else np.array([])
        return Hits(
            channel=_np(self._raw["HitsChannel"]),
            peak_tick=pick("HitsPeakTime"),
            integral=pick("HitsIntegral"),
            chi2=pick("HitsChi2"),
            cluster_id=pick("HitsClusterID"),
            view=pick("HitsView"),
            x=pick("HitsX"), y=pick("HitsY"), z=pick("HitsZ"),
        )

    def spacepoints(self, view="C", time_window=None):
        """Reconstructed 3D points for this event.

        Prefers a real `SpacePoint*` collection if the file has one. If not,
        falls back to the per-hit 3D positions of a single readout view --
        taking one view avoids counting the same charge three times.

        Returns a `SpacePoints` record of x, y, z and charge.
        """
        if self.has("SpacePointX") and time_window is None:
            x = _np(self._raw["SpacePointX"])
            if len(x):
                return SpacePoints(
                    x=x, y=_np(self._raw.get("SpacePointY")),
                    z=_np(self._raw.get("SpacePointZ")),
                    charge=_np(self._raw.get("SpacePointIntegral")),
                    source="SpacePoint",
                )

        h = self.hits.in_view(view)
        if time_window is not None:
            h = h.in_time(*time_window)
        h = h.matched()
        tag = f"matched hits, view {view}"
        if time_window is not None:
            tag += f", t in [{time_window[0]:.0f}, {time_window[1]:.0f}] us"
        return SpacePoints(x=h.x, y=h.y, z=h.z, charge=h.integral, source=tag)

    @cached_property
    def primaries(self) -> Primaries:
        if not self.has("TruePrimariesPDG"):
            return Primaries()
        n = len(_np(self._raw["TruePrimariesPDG"]))
        def pick(name):
            a = _np(self._raw.get(name))
            return a if len(a) == n else np.zeros(n)
        return Primaries(
            pdg=_np(self._raw["TruePrimariesPDG"]), energy=pick("TruePrimariesE"),
            x=pick("TruePrimariesX"), y=pick("TruePrimariesY"),
            z=pick("TruePrimariesZ"), t=pick("TruePrimariesT"),
            p=self._start_momenta(n),
        )

    def _start_momenta(self, n):
        """TruePrimariesStartP as an (n, 3) array. The branch exists but is
        empty in older files: NaN then."""
        out = np.full((n, 3), np.nan)
        stored = self._raw.get("TruePrimariesStartP")
        if stored is not None and len(stored) == n:
            for i, p in enumerate(stored):
                if len(p) >= 3:
                    out[i] = _np(p)[:3]
        return out

    def _origins(self) -> list:
        """For each primary, the number of the interaction it came from: the
        one with the nearest vertex. None if that is not near."""
        prim, vertices = self.primaries, [i.vertex for i in self.interactions]
        if not vertices or not self.has("TruePrimariesX"):
            return [0 if vertices else None] * len(prim)
        start = np.column_stack([prim.x, prim.y, prim.z])
        far = np.linalg.norm(start[:, None] - np.array(vertices), axis=2)
        return [int(k) if d[k] < SAME_VERTEX_CM else None
                for d, k in zip(far, far.argmin(axis=1))]

    def primaries_of(self, k):
        """PDG codes of the primaries of interaction number `k`."""
        return np.array([int(p) for p, o in zip(self.primaries.pdg,
                                                self._origins()) if o == k],
                        dtype=int)

    def true_particles(self) -> list:
        """The true particles worth displaying, most energetic first.

        Keeps those above the fixed kinetic energy thresholds
        (`TRUE_KE_THRESHOLDS`) that start inside the active volume. Neutrinos,
        nuclei and generator pseudo-particles are always left out.
        """
        prim = self.primaries
        ke = prim.kinetic_energy
        origin = self._origins()
        av = detector.ACTIVE_VOLUME
        out = []
        for i, pdg in enumerate(prim.pdg):
            kind = detector.particle_species(pdg)
            if kind is None or ke[i] * 1000.0 < TRUE_KE_THRESHOLDS[kind]:
                continue
            # The stored start can sit a few cm from the stored vertex: draw
            # from the vertex then.
            k = origin[i]
            if k is not None:
                start = np.array(self.interactions[k].vertex, dtype=float)
            elif self.has("TruePrimariesX"):
                start = np.array([prim.x[i], prim.y[i], prim.z[i]], float)
            else:
                start = None
            if start is None or not all(
                    av[a][0] <= c <= av[a][1] for a, c in zip("xyz", start)):
                continue
            p = prim.p[i]
            out.append(TrueParticle(int(pdg), float(ke[i]), start, k,
                                    p if np.isfinite(p).all() else None))
        return sorted(out, key=lambda p: -np.nan_to_num(p.kinetic_energy))

    # -- vertices -----------------------------------------------------
    def _vertex(self, px, py, pz):
        if not self.has(px):
            return None
        v = (_scalar(self._raw.get(px)), _scalar(self._raw.get(py)),
             _scalar(self._raw.get(pz)))
        return None if any(np.isnan(c) for c in v) else v

    @cached_property
    def interactions(self) -> list:
        """The simulated neutrino interactions, as a list of `Interaction`.

        The truth branches are vectors with one entry per interaction. In
        older files they are single numbers, for one interaction only; any
        others are then found from where the primaries start, and only their
        position and current are known.
        """
        if not self.has("TrueVx"):
            return []
        n = len(_np(self._raw["TrueVx"]))

        def pick(name, default=np.nan):
            a = _np(self._raw.get(name))
            # Some files never clear IntInFV, so that it keeps the entries of
            # all earlier events: those of this one are the last.
            return a[len(a) - n:] if len(a) >= n else np.full(n, default)

        x, y, z = (pick("TrueV" + k) for k in "xyz")
        energy, time = pick("TrueVEnergy"), pick("TrueVt") / 1000.0     # ns
        ccnc, mode = pick("IntCCNC", -1), pick("IntMode", -1)
        fiducial = pick("IntInFV", 0)
        counts = {k[4:].lower(): pick(k, 0) for k in self._raw
                  if k.startswith("IntN")}
        wires = ({k: pick("TrueV" + k) for k in ("U", "V", "C")}
                 if self.has("TrueVU") else None)
        tick = pick("TrueVTimeTick")
        out = []
        for i in range(n):
            vertex = float(x[i]), float(y[i]), float(z[i])
            if np.isnan(vertex).any():
                continue
            out.append(Interaction(
                vertex=vertex, energy=float(energy[i]), time_us=float(time[i]),
                current={0: "CC", 1: "NC"}.get(int(ccnc[i]), "?"),
                mode=MODE_NAMES.get(int(mode[i]), f"mode {int(mode[i])}")
                if self.has("IntMode") else None,
                in_fiducial=bool(fiducial[i]),
                counts={k: int(v[i]) for k, v in counts.items() if v[i]},
                stored_wire=wires and dict(
                    {k: float(v[i]) for k, v in wires.items()},
                    time_us=float(detector.tick_to_us(tick[i])))))
        if np.ndim(self._raw["TrueVx"]) == 0:
            out += self._unlisted(out)
        return out

    def _unlisted(self, listed):
        """Interactions seen only from their primaries: a lepton starting in
        the detector, far from the vertices `listed`."""
        prim, out = self.primaries, []
        if not self.has("TruePrimariesX"):
            return out
        for pdg, *at, t in zip(prim.pdg, prim.x, prim.y, prim.z, prim.t):
            if abs(int(pdg)) not in LEPTONS or any(
                    np.linalg.norm(np.subtract(at, i.vertex)) < SAME_VERTEX_CM
                    for i in listed + out):
                continue
            new = Interaction(vertex=tuple(map(float, at)),
                              time_us=float(t) / 1000.0,
                              current=LEPTONS[abs(int(pdg))][0],
                              stored_wire=dict(U=-1, V=-1, C=-1))
            if new.in_detector:
                out.append(new)
        return out

    @property
    def has_reco_vertex(self) -> bool:
        """Whether a vertex was actually reconstructed for this event.

        A time tick of -1 is the "nothing found" marker; the position
        branches still hold leftover numbers in that case.
        """
        if self.has("RecoVTimeTick"):
            return int(_scalar(self._raw["RecoVTimeTick"], -1)) >= 0
        return self._vertex("RecoVx", "RecoVy", "RecoVz") is not None

    @property
    def reco_vertex(self):
        """Reconstructed interaction point (x, y, z) in cm, or None."""
        if not self.has_reco_vertex:
            return None
        return self._vertex("RecoVx", "RecoVy", "RecoVz")

    @property
    def true_time_us(self):
        """True time of the (first) interaction in us, or NaN."""
        return self.interactions[0].time_us if self.interactions else np.nan

    def _vertex_wire(self, prefix):
        """Vertex projected onto each readout view, as (U, V, C, time in us)."""
        if not self.has(prefix + "U"):
            return None
        tick = _scalar(self._raw.get(prefix + "TimeTick"), np.nan)
        return dict(
            U=_scalar(self._raw.get(prefix + "U")),
            V=_scalar(self._raw.get(prefix + "V")),
            C=_scalar(self._raw.get(prefix + "C")),
            time_us=float(detector.tick_to_us(tick)) if not np.isnan(tick) else np.nan,
        )

    @property
    def reco_vertex_wire(self):
        return self._vertex_wire("RecoV") if self.has_reco_vertex else None

    # -- reconstruction ----------------------------------------------
    @cached_property
    def tracks(self) -> Tracks:
        """Reconstructed tracks, from either the nested-vector branch layout
        or the flattened one."""
        start = end = None

        if self.has("PFTrackStart"):
            try:
                start = np.array([list(s) for s in self._raw["PFTrackStart"]],
                                 dtype=float).reshape(-1, 3)
                end = np.array([list(s) for s in self._raw["PFTrackEnd"]],
                               dtype=float).reshape(-1, 3)
            except Exception:
                start = end = None

        if start is None and self.has("PFTrackStartX"):
            start = np.column_stack([_np(self._raw["PFTrackStartX"]),
                                     _np(self._raw["PFTrackStartY"]),
                                     _np(self._raw["PFTrackStartZ"])])
            end = np.column_stack([_np(self._raw["PFTrackEndX"]),
                                   _np(self._raw["PFTrackEndY"]),
                                   _np(self._raw["PFTrackEndZ"])])

        if start is None or len(start) == 0:
            return Tracks()

        pdg = _np(self._raw.get("PFPDGCode"))
        dedx, rr = [], []
        if self.has("PFPTrackdEdx"):
            dedx = [_np(d) for d in self._raw["PFPTrackdEdx"]]
            rr = [_np(r) for r in self._raw.get("PFPTrackRange", [])]
        elif self.has("PFPTrackdEdxFlat"):
            counts = self._raw.get("PFPTrackNPoints")
            dedx = _unflatten(self._raw["PFPTrackdEdxFlat"], counts)
            rr = _unflatten(self._raw.get("PFPTrackRangeFlat"), counts)

        return Tracks(start=start, end=end,
                      pdg=pdg if len(pdg) == len(start) else np.zeros(len(start)),
                      dedx=dedx, residual_range=rr)

    # -- optical ------------------------------------------------------
    def _branch(self, *names):
        """The first of `names` present in this event, or None."""
        for n in names:
            if n in self._raw:
                return n
        return None

    @cached_property
    def all_flashes(self) -> Flashes:
        """Every optical flash in the event, with no TotalPE cut."""
        if not self._branch(*OPFLASH_TIME_BRANCHES):
            return Flashes()
        return self._opflashes()

    @property
    def flashes(self) -> Flashes:
        """Optical flashes passing the TotalPE cut (see set_flash_min_pe)."""
        return self.all_flashes.above(FLASH_MIN_PE)

    def flashes_above(self, min_pe=None) -> Flashes:
        """Flashes with TotalPE >= min_pe; None means the global cut."""
        return self.all_flashes.above(FLASH_MIN_PE if min_pe is None
                                      else min_pe)

    def _opflashes(self) -> Flashes:
        """Build Flashes from the OpFlash* branches."""
        def get(stem):
            b = self._branch(stem, "f" + stem)
            return _np(self._raw[b]) if b else np.array([])

        time = get("OpFlashTime")
        n = len(time)
        def pick(stem, fill=np.nan):
            a = get(stem).astype(float)
            return a if len(a) == n else np.full(n, fill)

        total_pe = pick("OpFlashTotalPE", 0.0)
        x, y, z = pick("OpFlashXCenter"), pick("OpFlashYCenter"), pick("OpFlashZCenter")

        # PE per photon detector: a vector<vector<double>> in the real files,
        # flat + per-flash count in files written by uproot (the demo).
        b = self._branch("OpFlashPEPerPMT", "fOpFlashPEPerPMT")
        if b:
            pe_list = [_np(p).astype(float) for p in self._raw[b]]
        elif self.has("OpFlashPEPerPMTFlat"):
            pe_list = _unflatten(self._raw["OpFlashPEPerPMTFlat"],
                                 self._raw.get("OpFlashPEPerPMTCount"))
        else:
            pe_list = []
        pe_list = [_pe_to_channels(p) for p in pe_list]
        if len(pe_list) != n:
            pe_list = []

        # Stored widths win; gaps are filled from the light pattern.
        y_width, z_width = pick("OpFlashYWidth"), pick("OpFlashZWidth")
        for w, calc in zip((y_width, z_width), _flash_widths(y, z, pe_list)):
            bad = ~np.isfinite(w)
            w[bad] = calc[bad]

        return Flashes(time=time.astype(float), total_pe=total_pe,
                       tpc=_flash_tpc(x, pe_list), y=y, z=z,
                       pe_per_channel=pe_list, x=x,
                       y_width=y_width, z_width=z_width)

    def __repr__(self):
        bits = [self.label, f"{len(self.hits)} hits"]
        if len(self.flashes):
            bits.append(f"{len(self.flashes)} flashes")
        if len(self.primaries):
            bits.append(f"{len(self.primaries)} primaries")
        return f"<Event {' | '.join(bits)}>"

    def summary(self, show_true_vertex=None) -> str:
        """A few lines describing what is in this event.

        The true vertices are left out unless `show_true_vertex` (default: the
        global `lc.set_show_true_vertex`) is on.
        """
        lines = [self.label, "-" * len(self.label)]
        lines.append(f"TPC hits          : {len(self.hits)}")
        if len(self.hits):
            lines.append(f"  total charge    : {self.hits.total_charge:.3g} ADC x tick")
        lines.append(f"Interactions      : {len(self.interactions)}")
        for k, inter in enumerate(self.interactions, start=1):
            bits = ", ".join(f"{v} {name}" for name, v in inter.counts.items())
            lines.append(f"  {k}: {inter.label}" + (f"  [{bits}]" if bits else ""))
            if globals()["show_true_vertex"](show_true_vertex):
                lines.append("     true vertex  : ({:.1f}, {:.1f}, {:.1f}) cm"
                             .format(*inter.vertex)
                             + ("" if inter.in_detector
                                else "   <- outside the active volume"))
        rv = self.reco_vertex
        if rv:
            lines.append(f"Reco vertex       : "
                         f"({rv[0]:.1f}, {rv[1]:.1f}, {rv[2]:.1f}) cm")
        elif self.has("RecoVTimeTick"):
            lines.append("Reco vertex       : none reconstructed")
        sp = self.spacepoints()
        if len(sp):
            lines.append(f"3D points         : {len(sp)} ({sp.source})")
        prim = self.primaries
        if len(prim):
            lines.append("Primary particles :")
            for (name, pdg, e), ke in zip(prim.table(), prim.kinetic_energy):
                lines.append(f"    {name:<12} PDG {pdg:>6}   E = {e:.3f} GeV"
                             + (f"   KE = {ke * 1000:.0f} MeV"
                                if np.isfinite(ke) else ""))
        fl = self.flashes
        if len(fl):
            b = fl.brightest()
            lines.append(f"Optical flashes   : {len(fl)}  "
                         f"(brightest {fl.total_pe[b]:.0f} PE at "
                         f"{fl.time[b]:.2f} us)")
        return "\n".join(lines)


def _pe_to_channels(pe):
    """Put a flash's PE vector on the rows of the photon detector map.

    A vector with one entry per optical channel is already in map order.
    One with one entry per PMT is spread onto the PMT rows, in channel order.
    """
    pds = detector.load_pds_map()
    pe = np.asarray(pe, dtype=float)
    if len(pe) == len(pds):
        return pe
    pmt = np.where(pds.is_pmt())[0]
    if len(pe) == len(pmt):
        out = np.zeros(len(pds))
        out[pmt] = pe
        return out
    return pe


def _flash_widths(y, z, pe_list):
    """(y_width, z_width) of each flash: the RMS distance of the PMTs from
    the flash centre, weighted by PE^2.

    PE^2 rather than PE because the stored centres follow the brightest
    PMTs: on real files a PE^2-weighted mean lands much closer to them.
    NaN where the PE per PMT or the centre is missing.
    """
    n = len(y)
    wy, wz = np.full(n, np.nan), np.full(n, np.nan)
    pds = detector.load_pds_map()
    for i, pe in enumerate(pe_list):
        m = min(len(pe), len(pds))
        w = np.asarray(pe[:m], dtype=float) ** 2
        if w.sum() > 0:
            wy[i] = np.sqrt((w * (pds.y[:m] - y[i]) ** 2).sum() / w.sum())
            wz[i] = np.sqrt((w * (pds.z[:m] - z[i]) ** 2).sum() / w.sum())
    return wy, wz


def _flash_tpc(x, pe_list):
    """Which TPC each flash belongs to.

    From the side of the detector that collected most of its light when the
    per-channel PE is known, otherwise from the sign of the flash X centre.
    """
    n = len(x)
    if len(pe_list) == n and n:
        pds = detector.load_pds_map()
        side = pds.tpc
        out = []
        for pe in pe_list:
            if len(pe) == len(pds) and pe.sum() > 0:
                out.append(int(pe[side == 1].sum() > pe[side == 0].sum()))
            else:
                out.append(-1)
        out = np.array(out, dtype=int)
    else:
        out = np.full(n, -1, dtype=int)
    bad = (out < 0) & np.isfinite(x)
    out[bad] = detector.tpc_of(x[bad]).astype(int)
    return out


# -------------------------------------------------------------- EventFile
class EventFile:
    """A ROOT file of analysis-tree events, read lazily through uproot."""

    def __init__(self, path, tree=None):
        self.path = str(path)
        self._handle = uproot.open(self.path)

        self._tree = self._handle[tree] if tree else _find_tree(self._handle)
        if self._tree is None:
            raise ValueError(
                f"No analysis tree found in {self.path}.\n"
                f"Looked for: {TREE_CANDIDATES}\n"
                f"Trees present: {[p for p, _ in _ttree_keys(self._handle)]}\n"
                f"Pass tree=... with the right name."
            )
        self.tree_name = self._tree.object_path.lstrip("/").split(";")[0]
        self._branches = list(self._tree.keys())
        self._cache: dict[int, Event] = {}
        self.n_events = self._tree.num_entries

    def __len__(self):
        return self.n_events

    @property
    def has_optical(self):
        """True if the tree has the OpFlash (light) branches."""
        return any(b in self._branches for b in OPFLASH_TIME_BRANCHES)

    def branches(self):
        """All branch names in the analysis tree."""
        return sorted(self._branches)

    def event(self, i: int) -> Event:
        """Read event number `i` (0-based)."""
        if i < 0:
            i += self.n_events
        if not 0 <= i < self.n_events:
            raise IndexError(f"Event {i} out of range (file has {self.n_events})")
        if i in self._cache:
            return self._cache[i]

        arrs = self._tree.arrays(self._branches, entry_start=i,
                                 entry_stop=i + 1, library="ak")
        raw = {name: arrs[name][0] for name in self._branches}

        ev = Event(raw, i)
        self._cache[i] = ev
        return ev

    def __getitem__(self, i):
        return self.event(i)

    def __iter__(self):
        for i in range(self.n_events):
            yield self.event(i)

    def suggest(self, n=8, verbose=True):
        """Rank the events by how much there is to look at.

        Scores each event on whether a vertex was reconstructed, how many
        3D points it has and how many tracks. Useful for picking something
        worth showing rather than opening event 0 and hoping.

        Returns the event indices, best first.
        """
        rows = []
        for i in range(self.n_events):
            ev = self.event(i)
            npts = len(ev.spacepoints())
            score = (min(npts, 2000) / 2000.0
                     + 2.0 * bool(ev.has_reco_vertex)
                     + 0.5 * min(len(ev.tracks), 6)
                     + 1.0 * any(i.in_detector for i in ev.interactions))
            rows.append((score, i, len(ev.hits), npts,
                         ev.has_reco_vertex, len(ev.tracks)))
        rows.sort(reverse=True)
        if verbose:
            print(f"Best {min(n, len(rows))} of {self.n_events} events:")
            print("   event    hits   3D pts  vertex  tracks")
            for _, i, nh, npts, hv, ntr in rows[:n]:
                print(f"    {i:4d}  {nh:6d}   {npts:6d}  "
                      f"{'yes' if hv else ' no':>6}  {ntr:6d}")
        return [r[1] for r in rows[:n]]

    def __repr__(self):
        parts = [self.tree_name, f"{self.n_events} events"]
        if self.has_optical: parts.append("optical")
        return f"<EventFile {os.path.basename(self.path)}: {', '.join(parts)}>"


def open_file(path, **kwargs) -> EventFile:
    """Open a LArTPC analysis file. Accepts a local path or an http(s) URL."""
    return EventFile(path, **kwargs)
