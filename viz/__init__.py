"""PyQGIS 2D & 3D GeoPackage, Symbology, and 3D Map View visualization helpers for MapMT."""

from __future__ import annotations

from .qgis_3d_builder import (
    build_1d_columns_gpkg_layer,
    build_2d_fences_gpkg_layer,
    build_3d_clip_bounds_gpkg_layer,
    build_3d_slices_geotiff_layers,
    build_3d_voxels_gpkg_layer,
    build_lines_gpkg_layer,
    build_stations_gpkg_layer,
    detect_utm_crs,
    load_scene_into_qgis_project,
    open_and_configure_qgis_3d_view,
)

__all__ = [
    "detect_utm_crs",
    "build_stations_gpkg_layer",
    "build_lines_gpkg_layer",
    "build_1d_columns_gpkg_layer",
    "build_2d_fences_gpkg_layer",
    "build_3d_slices_geotiff_layers",
    "build_3d_voxels_gpkg_layer",
    "build_3d_clip_bounds_gpkg_layer",
    "load_scene_into_qgis_project",
    "open_and_configure_qgis_3d_view",
]
