"""larcolab — a LArTPC event display for teaching, built on uproot.

Quick start::

    import src as lc

    f  = lc.open_file("demo_events.root")
    ev = f.event(0)
    print(ev.summary())

    lc.plot_event(ev)          # the full display
    lc.plot_view(ev, "C0")     # one wire plane
    lc.plot_light(ev)          # the scintillation light
    lc.browse(f)               # interactive event browser
"""
__version__ = "0.1.0"

from . import detector
from .detector import (
    CHANNEL_RANGES, ACTIVE_VOLUME, pdg_name, load_pds_map,
    PMT_DIAMETER_CM,
    tick_to_us, us_to_tick, project_to_wires, drift_time_us,
    CATHODE_X_CM, ANODE_X_CM,
    verify_channel_ranges,
)
from .io import (open_file, EventFile, Event, set_flash_min_pe,
                 get_flash_min_pe, set_show_true_vertex,
                 set_show_true_particles)
from .display import (
    plot_event, plot_view, plot_wire_planes, plot_projections,
    plot_calorimetry, plot_light, plot_flash_times, plot_light_vs_charge,
    plot_3d, plot_3d_interactive, plot_projections_interactive,
    plot_wire_planes_interactive, plot_drift_view_interactive,
    plot_flash_times_interactive,
    plot_hit_times,
    load_dedx_templates, use_notebook_style, flash_band, flash_pe_by_z,
)
from .charge import dqdx, plot_dqdx
from .data import fetch_demo_file, fetch, unlock, DEMO_URL

__all__ = [
    "detector", "open_file", "EventFile", "Event",
    "set_flash_min_pe", "get_flash_min_pe", "set_show_true_vertex",
    "set_show_true_particles",
    "plot_event", "plot_view", "plot_wire_planes", "plot_projections",
    "plot_calorimetry", "plot_light", "plot_flash_times",
    "plot_light_vs_charge", "load_dedx_templates", "use_notebook_style",
    "plot_3d", "plot_3d_interactive", "plot_projections_interactive",
    "plot_wire_planes_interactive", "plot_drift_view_interactive",
    "plot_flash_times_interactive",
    "plot_hit_times", "flash_band", "flash_pe_by_z", "browse", "select_flash",
    "dqdx", "plot_dqdx",
    "fetch_demo_file", "fetch", "unlock", "DEMO_URL",
    "CHANNEL_RANGES", "ACTIVE_VOLUME", "pdg_name", "load_pds_map",
    "PMT_DIAMETER_CM",
    "tick_to_us", "us_to_tick", "project_to_wires", "drift_time_us",
    "CATHODE_X_CM", "ANODE_X_CM",
    "verify_channel_ranges",
]


def browse(*args, **kwargs):
    """Interactive event browser (needs ipywidgets; imported lazily)."""
    from .interactive import browse as _browse
    return _browse(*args, **kwargs)


def select_flash(*args, **kwargs):
    """Interactive flash picker (needs the OpFlash branches)."""
    from .interactive import select_flash as _sf
    return _sf(*args, **kwargs)
