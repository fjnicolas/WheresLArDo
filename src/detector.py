"""Detector constants and geometry for the SBND-style LArTPC event display.

Everything a plot needs to know about the detector lives here, so the
display code stays about *drawing* and the numbers stay in one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ---------------------------------------------------------------- TPC readout
SAMPLING_TIME_US = 0.5              # one time tick, in microseconds
STAMP_TIME_US = -200.0              # time of tick 0, relative to the trigger
READOUT_WINDOW_US = (-200.0, 1500.0)
READOUT_WINDOW_TICKS = 3400

DRIFT_VELOCITY_CM_PER_US = 0.16     # nominal, at 500 V/cm in liquid argon


def tick_to_us(tick):
    """Convert a TPC time tick into microseconds relative to the trigger."""
    return np.asarray(tick) * SAMPLING_TIME_US + STAMP_TIME_US


def us_to_tick(t_us):
    """Inverse of :func:`tick_to_us`."""
    return (np.asarray(t_us) - STAMP_TIME_US) / SAMPLING_TIME_US


# ------------------------------------------------------------- wire planes
# Each readout view is a contiguous block of channel numbers, INCLUSIVE at
# both ends. Key is "<plane><tpc>": U/V are the induction planes, C the
# collection plane.
#
# These agree with data/TPCMapping.csv, which is the authoritative map;
# verify_channel_ranges() below checks them against it. Note that the
# original ROOT macro had U1 ending at 7631 and V1 starting at 7632, which
# put 16 wires per event into the wrong view.
CHANNEL_RANGES = {
    "U0": (0, 1983),
    "V0": (1984, 3967),
    "C0": (3968, 5631),
    "U1": (5632, 7615),
    "V1": (7616, 9599),
    "C1": (9600, 11263),
}

# Plane numbering of TPCMapping.csv, and of the per-hit `HitsView` branch
# that some files carry. That branch is authoritative and survives changes of
# geometry, so it is preferred over looking the channel up in CHANNEL_RANGES.
PLANE_INDEX = {"U": 0, "V": 1, "C": 2}
INDEX_PLANE = {v: k for k, v in PLANE_INDEX.items()}


def verify_channel_ranges(path=None, verbose=True):
    """Check CHANNEL_RANGES against the channel map shipped in data/.

    Returns the ranges derived from the map. Run this whenever the geometry
    changes, or before trusting the display on a new detector.
    """
    import csv
    from collections import defaultdict

    path = path or os.path.join(DATA_DIR, "TPCMapping.csv")
    if not os.path.exists(path):
        if verbose:
            print(f"No channel map at {path}; cannot verify.")
        return {}

    groups = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            try:
                plane = INDEX_PLANE[int(row["Plane"])]
                groups[f"{plane}{int(row['TPC'])}"].append(int(row["ID"]))
            except (KeyError, ValueError):
                continue

    derived = {k: (min(v), max(v)) for k, v in groups.items()}
    if verbose:
        ok = True
        for view in sorted(set(derived) | set(CHANNEL_RANGES)):
            a = CHANNEL_RANGES.get(view)
            b = derived.get(view)
            mark = "ok " if a == b else "MISMATCH"
            if a != b:
                ok = False
            print(f"  {mark} {view}: configured {a}, map says {b}")
        print("channel ranges agree with the map." if ok else
              "channel ranges DISAGREE with the map -- fix CHANNEL_RANGES.")
    return derived


PLANE_NAMES = {"U": "Induction 1 (U)", "V": "Induction 2 (V)", "C": "Collection"}


# ------------------------------------------------------------ active volume
# Bounding box of the liquid argon the detector is sensitive to, in cm.
ACTIVE_VOLUME = {
    "x": (-200.0, 200.0),   # drift direction; x=0 is the central cathode
    "y": (-200.0, 200.0),   # vertical
    "z": (0.0, 500.0),      # beam direction
}

PLOT_LIMITS = {
    "x": (-210.0, 210.0),
    "y": (-210.0, 210.0),
    "z": (-10.0, 500.0),
}

# ------------------------------------------------------------------- PDG

PDG_NAMES = {
    2212: "proton", 2112: "neutron", 211: "pion+", -211: "pion-", 111: "pion0",
    321: "kaon+", -321: "kaon-", 311: "kaon0", 13: "muon-", -13: "muon+",
    11: "electron", -11: "positron", 22: "photon",
    12: "nu_e", -12: "anti-nu_e", 14: "nu_mu", -14: "anti-nu_mu",
    2224: "Delta++", 3122: "Lambda",
}


# Rest masses in GeV, to turn a total energy into a kinetic one.
PDG_MASS_GEV = {
    11: 0.000511, 13: 0.105658, 22: 0.0, 111: 0.134977, 211: 0.139570,
    130: 0.497611, 310: 0.497611, 311: 0.497611, 321: 0.493677,
    2112: 0.939565, 2212: 0.938272, 3112: 1.197449, 3122: 1.115683,
    3212: 1.192642, 3222: 1.189370,
}

# The kinds of true particle, each with its own threshold (io.py).
PDG_SPECIES = {13: "muon", 2212: "proton", 211: "pion", 11: "electron",
               22: "photon", 111: "pi0", 2112: "neutron"}


def pdg_mass(pdg: int) -> float:
    """Rest mass in GeV, or NaN if it is not in PDG_MASS_GEV."""
    return PDG_MASS_GEV.get(abs(int(pdg)), np.nan)


def particle_species(pdg: int):
    """Which display threshold applies: "muon", "proton", ... or "other".

    None for what can never be seen as a particle in the detector:
    neutrinos, nuclei and the generator's bookkeeping entries.
    """
    p = abs(int(pdg))
    if p in (12, 14, 16) or p > 1000000000:
        return None
    return PDG_SPECIES.get(p, "other")


# Short symbols, for labels drawn on the displays.
PDG_SYMBOLS = {
    2212: "p", 2112: "n", 211: "\u03c0+", -211: "\u03c0\u2212", 111: "\u03c00",
    321: "K+", -321: "K\u2212", 311: "K0", 130: "K0", 310: "K0",
    13: "\u03bc\u2212", -13: "\u03bc+", 11: "e\u2212", -11: "e+", 22: "\u03b3",
    3122: "\u039b", 3112: "\u03a3\u2212", 3212: "\u03a30", 3222: "\u03a3+",
}


def pdg_symbol(pdg: int) -> str:
    """Short symbol for a PDG code, or its name if it has none."""
    return PDG_SYMBOLS.get(int(pdg)) or pdg_name(pdg)


def pdg_name(pdg: int) -> str:
    """Human-readable particle name for a PDG code."""
    pdg = int(pdg)
    if pdg in PDG_NAMES:
        return PDG_NAMES[pdg]
    if 1000000000 < pdg < 2000000000:         # nuclear code 10LZZZAAAI
        a = (pdg // 10) % 1000
        z = (pdg // 10000) % 1000
        return f"nucleus(Z={z}, A={a})"
    if pdg >= 2000000000:
        # Generator bookkeeping pseudo-particles, e.g. GENIE's binding
        # energy carrier and nuclear remnants.
        return f"generator pseudo-particle ({pdg})"
    return f"PDG {pdg}"


# ------------------------------------------------------- photon detectors
@dataclass
class PDSMap:
    """Positions and types of the photon detectors."""
    channel: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    kind: np.ndarray

    def __len__(self):
        return len(self.channel)

    @property
    def tpc(self) -> np.ndarray:
        """TPC each photon detector faces (0 for x<0, 1 for x>0)."""
        return (self.x > 0).astype(int)

    def is_pmt(self) -> np.ndarray:
        return np.array(["pmt" in k for k in self.kind])

    def is_xarapuca(self) -> np.ndarray:
        return np.array(["arapuca" in k for k in self.kind])

    def sees_reflected_only(self) -> np.ndarray:
        """PMTs with no TPB coating of their own.

        They see only light the foils on the cathode have already
        shifted, so they behave differently from their coated neighbours.
        """
        return np.array(["uncoated" in k for k in self.kind])


# The PMTs are 8 inch Hamamatsu R5912-MOD.
PMT_DIAMETER_CM = 20.3

# Where the photon detector map lives. LArPDS is the upstream copy, so it
# is preferred; the one bundled here is the fallback for a machine that
# has no LArMacros checkout, such as Colab.
PDS_MAP_NAME = "sbndPDSMap_v02_00.txt"
_LARPDS_SUBPATH = os.path.join("srcs", "LArPDS", "include", PDS_MAP_NAME)

_PDS_CACHE: dict[str, PDSMap] = {}


def _find_pds_map() -> str:
    """The LArPDS copy of the map if there is one, else the bundled copy."""
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.path.abspath(os.path.join(here, "..", "..", "LArMacros")),
             os.path.abspath(os.path.join(here, "..", "..", "..", "LArMacros")),
             os.path.abspath("LArMacros"),
             os.path.abspath(os.path.join("..", "LArMacros"))]
    for root in roots:
        candidate = os.path.join(root, _LARPDS_SUBPATH)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(DATA_DIR, PDS_MAP_NAME)


def load_pds_map(path: str | None = None) -> PDSMap:
    """Load the photon detector map (channel, x, y, z, type).

    One whitespace-separated row per channel. Blank lines and lines
    starting with `#` are ignored, and any columns past the fifth are,
    too, so a richer map file still loads.
    """
    path = path or _find_pds_map()
    if path in _PDS_CACHE:
        return _PDS_CACHE[path]

    channel, x, y, z, kind = [], [], [], [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                int(parts[0])
            except ValueError:
                continue                      # a header row
            channel.append(int(parts[0]))
            x.append(float(parts[1]))
            y.append(float(parts[2]))
            z.append(float(parts[3]))
            kind.append(parts[4])

    pds = PDSMap(
        channel=np.array(channel),
        x=np.array(x), y=np.array(y), z=np.array(z),
        kind=np.array(kind),
    )
    _PDS_CACHE[path] = pds
    return pds


# -------------------------------------------------- wire-plane projection
# The three readout planes measure different coordinates of the same track.
# Collection wires run vertically and measure z; the two induction planes
# are rotated by +/-60 degrees and measure a mix of y and z.
WIRE_PITCH_CM = 0.3
INDUCTION_ANGLE_DEG = 60.0
_U_OFFSET_CM = 173.2    # shifts the induction coordinate to start at wire 0


def project_to_wires(y, z, tpc=0, clip=True):
    """Project a point (y, z) in cm onto the three readout views.

    Returns a dict with the channel number seen by the U, V and collection
    planes of the given TPC. This is the geometry that makes three 2D
    pictures of one 3D track. Points beyond the last wire are put on it,
    unless `clip` is off.
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    a = np.deg2rad(INDUCTION_ANGLE_DEG)

    u_local = (z * np.cos(a) + y * np.sin(a) + _U_OFFSET_CM) / WIRE_PITCH_CM
    v_local = (z * np.cos(a) - y * np.sin(a) + _U_OFFSET_CM) / WIRE_PITCH_CM
    # The two TPCs are read out as mirror images: the wires that lean one
    # way are U in TPC 1 but V in TPC 0. Checked on matched hits of real files.
    if int(tpc) == 0:
        u_local, v_local = v_local, u_local
    c_local = z / WIRE_PITCH_CM

    out = {}
    for plane, local in (("U", u_local), ("V", v_local), ("C", c_local)):
        lo, hi = CHANNEL_RANGES[f"{plane}{tpc}"]
        ch = lo + local
        out[plane] = np.clip(ch, lo, hi) if clip else ch
    return out


def drift_time_us(x):
    """Time for ionisation at position x to drift to the anode.

    The cathode sits at x = 0 and the anodes at x = +/-200 cm, so the
    drift distance is 200 - |x|.
    """
    x = np.asarray(x, dtype=float)
    return (ANODE_X_CM - np.abs(x)) / DRIFT_VELOCITY_CM_PER_US


def tpc_of(x):
    """Which TPC half a point is in: 0 for x < 0, 1 for x > 0."""
    return (np.asarray(x) > 0).astype(int)


# Coordinates at or below this mean "this hit was never matched in 3D".
UNMATCHED_SENTINEL = -900.0


def tpc_from_channel(channel):
    """Which TPC a channel belongs to, from the channel number alone."""
    return (np.asarray(channel) >= CHANNEL_RANGES["U1"][0]).astype(int)


# ------------------------------------------------- drift / cathode geometry
# SBND-style: one cathode plane down the middle at x = 0, with an anode
# plane on each side. Ionisation drifts outward, away from the cathode, so
# charge from near the cathode arrives last.
CATHODE_X_CM = 0.0
ANODE_X_CM = 200.0        # |x| of the anode planes
