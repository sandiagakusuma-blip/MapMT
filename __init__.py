"""MapMT — Tabbed Magnetotelluric Processing & 3D Subsurface Visualization QGIS Plugin."""

from __future__ import annotations


def classFactory(iface):  # pylint: disable=invalid-name
    """QGIS plugin entry point."""
    from .plugin import MapMTPlugin

    return MapMTPlugin(iface)
