"""Core Magnetotelluric processing, 1D/2D/3D workflow, and ModEM engine for MapMT."""

from __future__ import annotations

import matplotlib

# Ensure non-GUI Agg backend before pyplot is imported so background QGIS Processing threads are Qt-safe
try:
    matplotlib.use("Agg", force=False)
except Exception:
    pass

from . import phoenix_mt_processing as pmt
from . import mt_survey_workflow as msw
from . import mt_3d_inversion as m3d

__all__ = ["pmt", "msw", "m3d"]
