"""Toy simulation used to generate demo events.

This is not a physics generator. It makes neutrino-like interactions and
cosmic muons, pushes them through a simple model of a LArTPC, and writes
out the same branches as the real analysis file, so the notebooks have
something to display before real data is in place.

    import src as lc
    lc.demo.make_demo_file("demo_events.root", n_events=25)
"""
from __future__ import annotations

import os

import awkward as ak
import numpy as np
import uproot

from . import detector as det

STEP_CM = 0.35               # how finely we walk along a track
ADC_PER_MEV = 180.0          # charge calibration, hits are in ADC x tick
MEV_PER_PE = 0.045           # light yield, after an ad-hoc collection factor


# ------------------------------------------------------------------ physics
def dedx_proton(residual_range):
    """Textbook power-law stopping power, MeV/cm, range in cm."""
    r = np.maximum(residual_range, 0.08)
    return 17.0 * r ** -0.42


def dedx_muon(residual_range):
    r = np.maximum(residual_range, 0.08)
    return np.maximum(1.9, 14.0 * r ** -0.42)


def dedx_pion(residual_range):
    r = np.maximum(residual_range, 0.08)
    return np.maximum(1.9, 14.5 * r ** -0.42)


def muon_range_cm(ke_gev):
    """Approximate CSDA range of a muon in liquid argon."""
    return 400.0 * max(ke_gev, 0.01) ** 0.9


def proton_range_cm(ke_mev):
    return 0.0022 * max(ke_mev, 1.0) ** 1.78


def pion_range_cm(ke_mev):
    return 0.0030 * max(ke_mev, 1.0) ** 1.75


DEDX_MODEL = {2212: dedx_proton, 13: dedx_muon, 211: dedx_pion}


def random_direction(rng, forward_bias=0.0):
    """Unit vector; forward_bias pushes it along +z (the beam direction)."""
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    if forward_bias:
        v[2] += forward_bias
        v /= np.linalg.norm(v)
    return v


def in_active(p):
    av = det.ACTIVE_VOLUME
    return (av["x"][0] < p[0] < av["x"][1] and
            av["y"][0] < p[1] < av["y"][1] and
            av["z"][0] < p[2] < av["z"][1])


def make_track(rng, vertex, direction, pdg, length_cm, t0_us):
    """Walk a particle through the argon, returning its energy deposits."""
    n = max(int(length_cm / STEP_CM), 1)
    s = (np.arange(n) + 0.5) * STEP_CM
    residual = length_cm - s

    model = DEDX_MODEL.get(abs(pdg), dedx_muon)
    de = model(residual) * STEP_CM
    # Landau-like fluctuations: mostly small, occasionally a big delta ray.
    de = de * rng.lognormal(mean=0.0, sigma=0.18, size=n)

    pts = vertex[None, :] + direction[None, :] * s[:, None]
    keep = np.array([in_active(p) for p in pts])
    pts, de = pts[keep], de[keep]

    # A particle that leaves the detector stops depositing there, so the
    # visible end of the track is the last deposit, not vertex + dir*length.
    end_point = pts[-1] if len(pts) else vertex.copy()

    return dict(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], energy=de, end_point=end_point,
        t=np.full(len(de), t0_us * 1000.0),       # the tree stores ns
        pdg=np.full(len(de), pdg, dtype=np.int32),
        length=length_cm,
        residual=residual[keep] if keep.sum() else np.array([]),
    )


def deposits_to_hits(rng, dep, t0_us):
    """Project energy deposits onto the three wire planes and make hits."""
    if len(dep["x"]) == 0:
        return {k: np.array([]) for k in
                ("channel", "tick", "integral", "chi2", "ndf")}

    tpc = det.tpc_of(dep["x"])
    drift_us = det.drift_time_us(dep["x"]) + t0_us
    tick = det.us_to_tick(drift_us)

    # Electron attenuation over the drift, plus diffusion smearing in time.
    lifetime_us = 10000.0
    surviving = np.exp(-det.drift_time_us(dep["x"]) / lifetime_us)
    charge = dep["energy"] * ADC_PER_MEV * surviving
    tick = tick + rng.normal(0.0, 1.2, size=len(tick))

    channels, ticks, integrals = [], [], []
    for plane in ("U", "V", "C"):
        for t in (0, 1):
            m = tpc == t
            if not m.any():
                continue
            proj = det.project_to_wires(dep["y"][m], dep["z"][m], tpc=t)
            ch = np.round(proj[plane]).astype(int)
            # Induction planes see a bipolar pulse: less net collected charge.
            scale = 1.0 if plane == "C" else 0.55
            channels.append(ch)
            ticks.append(tick[m])
            integrals.append(charge[m] * scale)

    if not channels:
        return {k: np.array([]) for k in
                ("channel", "tick", "integral", "chi2", "ndf")}

    channel = np.concatenate(channels)
    tick = np.concatenate(ticks)
    integral = np.concatenate(integrals)

    # Merge deposits landing on the same wire at the same time into one hit.
    key_tick = np.round(tick / 4.0).astype(int)
    order = np.lexsort((key_tick, channel))
    channel, key_tick, tick, integral = (channel[order], key_tick[order],
                                         tick[order], integral[order])
    new = np.ones(len(channel), dtype=bool)
    new[1:] = (channel[1:] != channel[:-1]) | (key_tick[1:] != key_tick[:-1])
    group = np.cumsum(new) - 1
    n_groups = group[-1] + 1

    summed = np.bincount(group, weights=integral, minlength=n_groups)
    mean_tick = (np.bincount(group, weights=tick * integral, minlength=n_groups)
                 / np.maximum(summed, 1e-9))
    first_ch = channel[new]

    # The electronics only record a fixed window: charge drifting in outside
    # it is simply never read out.
    keep = (mean_tick >= 0) & (mean_tick < det.READOUT_WINDOW_TICKS)
    n_kept = int(keep.sum())

    return dict(
        channel=first_ch[keep].astype(np.int32),
        tick=mean_tick[keep].astype(np.float32),
        integral=summed[keep].astype(np.float32),
        chi2=rng.gamma(4.0, 0.5, size=n_kept).astype(np.float32),
        ndf=np.full(n_kept, 8, dtype=np.int32),
    )


def deposits_to_light(rng, dep, pds):
    """Scintillation light seen by each photon detector."""
    pe = np.zeros(len(pds))
    if len(dep["x"]) == 0:
        return pe
    # Coarse-grain the deposits, then weight by solid angle.
    step = max(len(dep["x"]) // 120, 1)
    xs, ys, zs = dep["x"][::step], dep["y"][::step], dep["z"][::step]
    es = np.add.reduceat(dep["energy"],
                         np.arange(0, len(dep["energy"]), step))[:len(xs)]

    for x, y, z, e in zip(xs, ys, zs, es):
        same_side = np.sign(pds.x) == np.sign(x) if x != 0 else np.ones(len(pds), bool)
        d2 = ((pds.x - x) ** 2 + (pds.y - y) ** 2 + (pds.z - z) ** 2)
        contrib = (e / MEV_PER_PE) * 25.0 / np.maximum(d2, 100.0)
        pe += np.where(same_side, contrib, contrib * 0.12)

    return rng.poisson(np.maximum(pe, 0)).astype(float)


# ------------------------------------------------------------------- events
def make_neutrino_event(rng):
    """One charged-current-like neutrino interaction, plus some cosmics."""
    av = det.ACTIVE_VOLUME
    vertex = np.array([
        rng.uniform(av["x"][0] + 25, av["x"][1] - 25),
        rng.uniform(av["y"][0] + 25, av["y"][1] - 25),
        rng.uniform(av["z"][0] + 25, av["z"][1] - 60),
    ])
    t0 = rng.uniform(-0.2, 1.8)        # within the beam spill, in us

    deposits, primaries, tracks = [], [], []

    # The muon from the charged-current vertex.
    mu_ke = rng.uniform(0.25, 1.6)
    mu_dir = random_direction(rng, forward_bias=1.2)
    mu_len = muon_range_cm(mu_ke)
    mu = make_track(rng, vertex, mu_dir, 13, mu_len, t0)
    deposits.append(mu)
    primaries.append((13, mu_ke, vertex, t0))
    tracks.append((vertex, mu["end_point"], 13, mu))

    # One or two protons recoiling from the struck nucleus.
    for _ in range(rng.integers(1, 3)):
        p_ke = rng.uniform(40, 350)
        p_dir = random_direction(rng, forward_bias=0.4)
        p_len = proton_range_cm(p_ke)
        pr = make_track(rng, vertex, p_dir, 2212, p_len, t0)
        deposits.append(pr)
        primaries.append((2212, p_ke / 1000.0, vertex, t0))
        tracks.append((vertex, pr["end_point"], 2212, pr))

    # Sometimes a charged pion as well.
    if rng.random() < 0.45:
        pi_ke = rng.uniform(40, 300)
        pi_dir = random_direction(rng, forward_bias=0.6)
        pi_len = pion_range_cm(pi_ke)
        pdg = 211 if rng.random() < 0.5 else -211
        pi = make_track(rng, vertex, pi_dir, pdg, pi_len, t0)
        deposits.append(pi)
        primaries.append((pdg, pi_ke / 1000.0, vertex, t0))
        tracks.append((vertex, pi["end_point"], pdg, pi))

    nu_energy = mu_ke + 0.3 + sum(p[1] for p in primaries[1:])
    return dict(vertex=vertex, t0=t0, deposits=deposits, primaries=primaries,
                tracks=tracks, nu_energy=nu_energy)


def make_cosmic(rng):
    """A cosmic muon crossing the detector at a random time."""
    av = det.ACTIVE_VOLUME
    start = np.array([
        rng.uniform(*av["x"]),
        av["y"][1],
        rng.uniform(*av["z"]),
    ])
    d = random_direction(rng)
    d[1] = -abs(d[1]) - 0.4          # cosmics come downwards
    d /= np.linalg.norm(d)
    t0 = rng.uniform(det.READOUT_WINDOW_US[0] + 50, 1100.0)
    return make_track(rng, start, d, 13, rng.uniform(150, 600), t0), t0


# ------------------------------------------------------------------- write
def build(n_events, seed, n_cosmics, noise_hits, verbose=True):
    rng = np.random.default_rng(seed)
    pds = det.load_pds_map()
    rows = []

    for i in range(n_events):
        ev = make_neutrino_event(rng)
        all_dep = list(ev["deposits"])

        cosmics = []
        for _ in range(rng.poisson(n_cosmics)):
            cd, ct0 = make_cosmic(rng)
            cosmics.append((cd, ct0))

        # --- TPC hits: signal at the beam time, cosmics at their own times
        hit_ch, hit_tick, hit_int, hit_chi2, hit_ndf, hit_cluster = \
            [], [], [], [], [], []

        for cluster_id, dep in enumerate(ev["deposits"]):
            h = deposits_to_hits(rng, dep, ev["t0"])
            hit_ch.append(h["channel"]); hit_tick.append(h["tick"])
            hit_int.append(h["integral"]); hit_chi2.append(h["chi2"])
            hit_ndf.append(h["ndf"])
            hit_cluster.append(np.full(len(h["channel"]), cluster_id, np.int32))

        for j, (cd, ct0) in enumerate(cosmics):
            h = deposits_to_hits(rng, cd, ct0)
            hit_ch.append(h["channel"]); hit_tick.append(h["tick"])
            hit_int.append(h["integral"]); hit_chi2.append(h["chi2"])
            hit_ndf.append(h["ndf"])
            hit_cluster.append(np.full(len(h["channel"]), 100 + j, np.int32))

        # --- a sprinkle of isolated noise hits
        if noise_hits:
            n_noise = rng.poisson(noise_hits)
            hit_ch.append(rng.integers(0, 11264, n_noise).astype(np.int32))
            hit_tick.append(rng.uniform(0, det.READOUT_WINDOW_TICKS,
                                        n_noise).astype(np.float32))
            hit_int.append(rng.uniform(20, 120, n_noise).astype(np.float32))
            hit_chi2.append(rng.gamma(9.0, 2.0, n_noise).astype(np.float32))
            hit_ndf.append(np.full(n_noise, 8, np.int32))
            hit_cluster.append(np.full(n_noise, -1, np.int32))

        cat = lambda xs, dt: (np.concatenate(xs).astype(dt) if xs
                              else np.array([], dtype=dt))
        HitsChannel = cat(hit_ch, np.int32)
        HitsPeakTime = cat(hit_tick, np.float32)
        HitsIntegral = cat(hit_int, np.float32)
        HitsChi2 = cat(hit_chi2, np.float32)
        HitsNDF = cat(hit_ndf, np.int32)
        HitsClusterID = cat(hit_cluster, np.int32)

        # --- concatenated deposits of the beam interaction
        dep_cat = lambda key, dt: np.concatenate(
            [d[key] for d in all_dep]).astype(dt)

        # --- vertices
        vx, vy, vz = ev["vertex"]
        tpc = int(det.tpc_of(vx))
        proj = det.project_to_wires(vy, vz, tpc=tpc)
        v_tick = float(det.us_to_tick(det.drift_time_us(vx) + ev["t0"]))

        smear = rng.normal(0, 1.1, 3)
        rvx, rvy, rvz = ev["vertex"] + smear
        rproj = det.project_to_wires(rvy, rvz, tpc=tpc)
        rv_tick = float(det.us_to_tick(det.drift_time_us(rvx) + ev["t0"]))

        # --- reconstructed tracks and their calorimetry
        # Stored as flat per-track coordinate branches plus a point count,
        # because a TTree written by uproot cannot hold vector<vector<T>>.
        pf_sx, pf_sy, pf_sz = [], [], []
        pf_ex, pf_ey, pf_ez = [], [], []
        pf_pdg, pf_rr, pf_dedx, pf_npt = [], [], [], []
        for start, end, pdg, dep in ev["tracks"]:
            s_ = start + rng.normal(0, 0.8, 3)
            e_ = end + rng.normal(0, 0.8, 3)
            pf_sx.append(float(s_[0])); pf_sy.append(float(s_[1])); pf_sz.append(float(s_[2]))
            pf_ex.append(float(e_[0])); pf_ey.append(float(e_[1])); pf_ez.append(float(e_[2]))
            pf_pdg.append(13 if abs(pdg) in (13, 211) else 2212)
            # Sample the calorimetry every ~1 cm along the track.
            every = max(int(1.0 / STEP_CM), 1)
            rr = dep["residual"][::every]
            model = DEDX_MODEL.get(abs(pdg), dedx_muon)
            vals = model(rr) * rng.lognormal(0, 0.12, size=len(rr))
            pf_rr.extend(float(v) for v in rr)
            pf_dedx.extend(float(v) for v in vals)
            pf_npt.append(len(rr))

        # --- the longest track's hits, for the overlay in the display
        longest = int(np.argmax([np.linalg.norm(np.array(e) - np.array(s))
                                 for s, e, _, _ in ev["tracks"]]))
        trk_h = deposits_to_hits(rng, ev["tracks"][longest][3], ev["t0"])

        # --- optical: one flash for the beam interaction, one per cosmic
        pe_beam = deposits_to_light(rng, {k: dep_cat(k, float)
                                          for k in ("x", "y", "z", "energy")}, pds)
        flashes = [(ev["t0"], pe_beam)]
        for cd, ct0 in cosmics:
            flashes.append((ct0, deposits_to_light(rng, cd, pds)))

        f_time, f_pe, f_x, f_y, f_z = [], [], [], [], []
        f_pe_flat, f_pe_n = [], []

        for ftime, pe in flashes:
            for t in (0, 1):
                side = pds.tpc == t
                pe_t = np.where(side, pe, 0.0)
                total = pe_t.sum()
                if total < 15:
                    continue
                f_time.append(float(ftime))
                f_pe.append(float(total))
                f_x.append(float((pds.x * pe_t).sum() / total))
                f_y.append(float((pds.y * pe_t).sum() / total))
                f_z.append(float((pds.z * pe_t).sum() / total))
                f_pe_flat.extend(float(v) for v in pe_t)
                f_pe_n.append(len(pe_t))


        rows.append(dict(
            RunID=1, SubRunID=i // 10, EventID=i,
            TrueVEnergy=float(ev["nu_energy"]), TrueVt=float(ev["t0"] * 1000.0),
            TrueVx=float(vx), TrueVy=float(vy), TrueVz=float(vz),
            TrueVU=float(proj["U"]), TrueVV=float(proj["V"]),
            TrueVC=float(proj["C"]), TrueVTimeTick=v_tick,
            RecoVx=float(rvx), RecoVy=float(rvy), RecoVz=float(rvz),
            RecoVU=float(rproj["U"]), RecoVV=float(rproj["V"]),
            RecoVC=float(rproj["C"]), RecoVTimeTick=rv_tick,
            TruePrimariesPDG=[int(p[0]) for p in ev["primaries"]],
            # Total energy, rest mass included, as in the real files.
            TruePrimariesE=[float(p[1] + det.pdg_mass(p[0]))
                            for p in ev["primaries"]],
            TruePrimariesX=[float(p[2][0]) for p in ev["primaries"]],
            TruePrimariesY=[float(p[2][1]) for p in ev["primaries"]],
            TruePrimariesZ=[float(p[2][2]) for p in ev["primaries"]],
            TruePrimariesT=[float(p[3]) for p in ev["primaries"]],
            HitsChannel=HitsChannel, HitsPeakTime=HitsPeakTime,
            HitsIntegral=HitsIntegral, HitsChi2=HitsChi2,
            HitsNDF=HitsNDF, HitsClusterID=HitsClusterID,
            TrkHitsChannel=trk_h["channel"], TrkHitsPeakTime=trk_h["tick"],
            TrkHitsIntegral=trk_h["integral"],
            HitsX=dep_cat("x", np.float32)[::17],
            HitsY=dep_cat("y", np.float32)[::17],
            HitsZ=dep_cat("z", np.float32)[::17],
            PFTrackStartX=pf_sx, PFTrackStartY=pf_sy, PFTrackStartZ=pf_sz,
            PFTrackEndX=pf_ex, PFTrackEndY=pf_ey, PFTrackEndZ=pf_ez,
            PFPDGCode=pf_pdg, PFPTrackNPoints=pf_npt,
            PFPTrackRangeFlat=pf_rr, PFPTrackdEdxFlat=pf_dedx,
            # optical flashes, in the TPC tree like the real files
            OpFlashTime=f_time, OpFlashTotalPE=f_pe,
            OpFlashXCenter=f_x, OpFlashYCenter=f_y, OpFlashZCenter=f_z,
            OpFlashPEPerPMTFlat=f_pe_flat, OpFlashPEPerPMTCount=f_pe_n,
        ))
        if verbose:
            print(f"  event {i:3d}: {len(HitsChannel):6d} hits, "
                  f"{len(f_time)} flashes, "
                  f"E_nu = {ev['nu_energy']:.2f} GeV")

    return rows


TPC_BRANCHES = [
    "RunID", "SubRunID", "EventID", "TrueVEnergy", "TrueVt",
    "TrueVx", "TrueVy", "TrueVz", "TrueVU", "TrueVV", "TrueVC", "TrueVTimeTick",
    "RecoVx", "RecoVy", "RecoVz", "RecoVU", "RecoVV", "RecoVC", "RecoVTimeTick",
    "TruePrimariesPDG", "TruePrimariesE", "TruePrimariesX", "TruePrimariesY",
    "TruePrimariesZ", "TruePrimariesT",
    "HitsChannel", "HitsPeakTime", "HitsIntegral", "HitsChi2", "HitsNDF",
    "HitsClusterID", "TrkHitsChannel", "TrkHitsPeakTime", "TrkHitsIntegral",
    "HitsX", "HitsY", "HitsZ",
    "PFTrackStartX", "PFTrackStartY", "PFTrackStartZ",
    "PFTrackEndX", "PFTrackEndY", "PFTrackEndZ",
    "PFPDGCode", "PFPTrackNPoints", "PFPTrackRangeFlat", "PFPTrackdEdxFlat",
    # The real files store OpFlashPEPerPMT as vector<vector<double>>, which
    # uproot cannot write, so the demo stores it flat plus a per-flash count.
    "OpFlashTime", "OpFlashTotalPE",
    "OpFlashXCenter", "OpFlashYCenter", "OpFlashZCenter",
    "OpFlashPEPerPMTFlat", "OpFlashPEPerPMTCount",
]


def write(rows, out):
    """Write the events as real TTrees.

    uproot's `file[name] = data` shorthand produces an RNTuple, which older
    ROOT versions cannot read, so the trees are created explicitly instead.
    """
    def column(name):
        vals = [r[name] for r in rows]
        if np.isscalar(vals[0]) or isinstance(vals[0], (int, float)):
            return np.array(vals)
        return ak.Array([list(v) for v in vals])

    def make(f, path, names):
        cols = {n: column(n) for n in names}
        types = {n: (c.type if isinstance(c, ak.Array) else c.dtype)
                 for n, c in cols.items()}
        tree = f.mktree(path, types)
        tree.extend(cols)

    with uproot.recreate(out) as f:
        make(f, "AnaEVD/AnaTPCTree", TPC_BRANCHES)

def make_demo_file(output="demo_events.root", n_events=25, seed=20261218,
                   cosmics=1.5, noise_hits=250, verbose=True):
    """Generate a demo analysis file and return its path."""
    rows = build(n_events, seed, cosmics, noise_hits, verbose=verbose)
    write(rows, output)
    if verbose:
        print(f"Wrote {output} "
              f"({os.path.getsize(output) / 1e6:.1f} MB, {n_events} events)")
    return output
