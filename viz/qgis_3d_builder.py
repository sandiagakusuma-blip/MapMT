"""
Native PyQGIS 2D, GeoTIFF Raster & 3D Subsurface Visualization Engine for MapMT.

Generates metric UTM GeoPackage & GeoTIFF layers:
  - MT Observation Stations (2D `Point` -> labelled station markers for standard 2D map view)
  - Survey Profile Lines (2D `LineString` -> high-contrast categorized survey lines for 2D map view)
  - 1D Occam Inversion Columns (`PolygonZ` -> 3D extruded borehole columns in QGIS 3D Map View)
  - 2D LCI Inversion Fence Cross-Sections (`PolygonZ` -> vertical 3D quadrilateral curtains)
  - 3D Clipped Depth Slice Rasters (`.tif` GeoTIFF -> user-defined depths, MBG ∩ Convex Hull)
  - 3D Clipped Solid Voxel Volume (`PolygonZ` -> data-defined `dz_m` 3D extrusion)
  - 3D Clip Boundary Wireframes (`LineStringZ` -> Convex Hull & Minimum Bounding Geometry)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import matplotlib.cm as cm
import numpy as np
from osgeo import gdal, osr
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay

from qgis.PyQt.QtCore import QTimer, QVariant
from qgis.PyQt.QtGui import QColor, QFont
from qgis.PyQt.QtWidgets import QAction, QDockWidget, QWidget
from qgis.core import (
    Qgis,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsFillSymbol,
    QgsGeometry,
    QgsGraduatedSymbolRenderer,
    QgsLineString,
    QgsLineSymbol,
    QgsMapLayer,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsPoint,
    QgsPointXY,
    QgsPolygon,
    QgsProject,
    QgsProperty,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRectangle,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSimpleLineSymbolLayer,
    QgsSingleBandPseudoColorRenderer,
    QgsSingleSymbolRenderer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsVector3D,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)

try:
    import qgis._3d as q3d

    HAS_QGIS_3D = True
except Exception:
    q3d = None
    HAS_QGIS_3D = False

from ..core import msw

NODATA_RHO = -9999.0


# =============================================================================
# 1. Metric UTM Projection & Color Ramp Helpers
# =============================================================================

def detect_utm_epsg(lat0: float, lon0: float) -> int:
    """Return the integer WGS84 UTM EPSG code covering `(lat0, lon0)`."""
    zone = int(math.floor((float(lon0) + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if float(lat0) >= 0.0 else (32700 + zone)


def detect_utm_crs(lat0: float, lon0: float) -> QgsCoordinateReferenceSystem:
    """Return the WGS84 UTM `QgsCoordinateReferenceSystem` covering `(lat0, lon0)`."""
    return QgsCoordinateReferenceSystem(f"EPSG:{detect_utm_epsg(lat0, lon0)}")


class LocalToUtmTransformer:
    """Transform local survey `(x_m, y_m)` <-> metric WGS84 UTM `(E, N)`."""

    def __init__(self, origin_lat: float, origin_lon: float) -> None:
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)
        self.epsg = detect_utm_epsg(self.origin_lat, self.origin_lon)
        self.wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
        self.utm_crs = QgsCoordinateReferenceSystem(f"EPSG:{self.epsg}")
        ctx = QgsProject.instance().transformContext()
        self._to_utm = QgsCoordinateTransform(self.wgs84, self.utm_crs, ctx)
        self._to_wgs84 = QgsCoordinateTransform(self.utm_crs, self.wgs84, ctx)

    def latlon_to_utm(self, lat: float, lon: float) -> tuple[float, float]:
        pt = self._to_utm.transform(float(lon), float(lat))
        return float(pt.x()), float(pt.y())

    def local_xy_to_utm(self, x_m: float, y_m: float) -> tuple[float, float]:
        lat_arr, lon_arr = msw.local_xy_to_latlon([float(x_m)], [float(y_m)], self.origin_lat, self.origin_lon)
        return self.latlon_to_utm(float(lat_arr[0]), float(lon_arr[0]))

    def utm_to_local_xy(self, utm_e: float, utm_n: float) -> tuple[float, float]:
        pt_ll = self._to_wgs84.transform(float(utm_e), float(utm_n))
        xs, ys, _, _ = msw.latlon_to_local_xy(
            [float(pt_ll.y())], [float(pt_ll.x())], lat0=self.origin_lat, lon0=self.origin_lon
        )
        return float(xs[0]), float(ys[0])


def _jet_r_qcolor(t: float) -> QColor:
    """Sample `jet_r` colormap (low conductive = red, high resistive = blue)."""
    rgba = cm.get_cmap("jet_r")(float(np.clip(t, 0.0, 1.0)))
    return QColor(
        int(round(rgba[0] * 255)),
        int(round(rgba[1] * 255)),
        int(round(rgba[2] * 255)),
        255,
    )


def _make_opaque_phong(color: QColor) -> Any:
    """Build a vivid, 100% opaque (`opacity=1.0`) Phong 3D material that stays bright from all angles."""
    mat = q3d.QgsPhongMaterialSettings()
    mat.setDiffuse(color)
    mat.setAmbient(
        QColor(
            int(round(color.red() * 0.74)),
            int(round(color.green() * 0.74)),
            int(round(color.blue() * 0.74)),
            255,
        )
    )
    mat.setSpecular(QColor(55, 55, 55))
    mat.setShininess(18.0)
    mat.setOpacity(1.0)
    return mat


def apply_resistivity_raster_style(
    rlayer: QgsRasterLayer,
    vmin_log10: float,
    vmax_log10: float,
    n_stops: int = 17,
) -> None:
    """Apply a logarithmic `jet_r` `QgsSingleBandPseudoColorRenderer` (in Ω·m) to a GeoTIFF depth-slice raster."""
    if not np.isfinite(vmin_log10) or not np.isfinite(vmax_log10) or vmax_log10 <= vmin_log10 + 1e-4:
        vmin_log10, vmax_log10 = 0.5, 3.5

    log_vals = np.linspace(float(vmin_log10), float(vmax_log10), max(3, int(n_stops)))
    rho_min = float(10.0 ** log_vals[0])
    rho_max = float(10.0 ** log_vals[-1])

    ramp_items = []
    for idx, lv in enumerate(log_vals):
        t = idx / float(len(log_vals) - 1)
        rho_v = float(10.0 ** lv)
        ramp_items.append(QgsColorRampShader.ColorRampItem(rho_v, _jet_r_qcolor(t), f"{rho_v:.1f} Ω·m"))

    ramp_shader = QgsColorRampShader(rho_min, rho_max)
    ramp_shader.setColorRampType(QgsColorRampShader.Interpolated)
    ramp_shader.setColorRampItemList(ramp_items)

    raster_shader = QgsRasterShader()
    raster_shader.setRasterShaderFunction(ramp_shader)

    renderer = QgsSingleBandPseudoColorRenderer(rlayer.dataProvider(), 1, raster_shader)
    renderer.setClassificationMin(rho_min)
    renderer.setClassificationMax(rho_max)
    rlayer.setRenderer(renderer)


def apply_resistivity_2d_3d_style(
    layer: QgsVectorLayer,
    vmin_log10: float,
    vmax_log10: float,
    n_classes: int = 16,
    extrude_field: str | None = None,
    fixed_extrude_m: float = 0.0,
    show_2d_stroke: bool = False,
) -> None:
    """
    Apply synchronized 16-class `jet_r` `log10_rho` 2D Graduated Renderer AND
    100% opaque (`opacity=1.0`) 3D `QgsRuleBased3DRenderer` to a `PolygonZ` layer.
    """
    if not np.isfinite(vmin_log10) or not np.isfinite(vmax_log10) or vmax_log10 <= vmin_log10 + 1e-4:
        vmin_log10, vmax_log10 = 0.5, 3.5

    edges = np.linspace(float(vmin_log10), float(vmax_log10), n_classes + 1)
    ranges_2d: list[QgsRendererRange] = []

    root_rule_3d = q3d.QgsRuleBased3DRenderer.Rule(None) if HAS_QGIS_3D else None

    for i in range(n_classes):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        t = (i + 0.5) / n_classes
        qcol = _jet_r_qcolor(t)
        rho_lo, rho_hi = 10.0 ** lo, 10.0 ** hi
        label = f"{rho_lo:.1f} – {rho_hi:.1f} Ω·m"

        hex_col = qcol.name()
        props_2d = {
            "color": hex_col,
            "outline_style": "solid" if show_2d_stroke else "no",
            "outline_color": "#222222",
            "outline_width": "0.15",
        }
        sym_2d = QgsFillSymbol.createSimple(props_2d)
        ranges_2d.append(
            QgsRendererRange(
                lo - (1e-5 if i == 0 else 0.0),
                hi + (1e-5 if i == n_classes - 1 else 0.0),
                sym_2d,
                label,
            )
        )

        if HAS_QGIS_3D and root_rule_3d is not None:
            sym_3d = q3d.QgsPolygon3DSymbol()
            sym_3d.setAltitudeClamping(Qgis.AltitudeClamping.Absolute)
            if extrude_field:
                sym_3d.setAltitudeBinding(Qgis.AltitudeBinding.Centroid)
                dd = sym_3d.dataDefinedProperties()
                dd.setProperty(sym_3d.PropertyExtrusionHeight, QgsProperty.fromField(extrude_field))
                sym_3d.setDataDefinedProperties(dd)
            elif fixed_extrude_m > 0.0:
                sym_3d.setAltitudeBinding(Qgis.AltitudeBinding.Vertex)
                sym_3d.setExtrusionHeight(float(fixed_extrude_m))
            else:
                sym_3d.setAltitudeBinding(Qgis.AltitudeBinding.Vertex)
            sym_3d.setCullingMode(q3d.Qgs3DTypes.NoCulling)
            sym_3d.setAddBackFaces(True)
            sym_3d.setEdgesEnabled(False)
            sym_3d.setMaterialSettings(_make_opaque_phong(qcol))

            if i == 0:
                expr = f'"log10_rho" < {hi:.6f}'
            elif i == n_classes - 1:
                expr = f'"log10_rho" >= {lo:.6f}'
            else:
                expr = f'"log10_rho" >= {lo:.6f} AND "log10_rho" < {hi:.6f}'
            rule = q3d.QgsRuleBased3DRenderer.Rule(sym_3d, expr, label)
            root_rule_3d.appendChild(rule)

    grad_2d = QgsGraduatedSymbolRenderer("log10_rho", ranges_2d)
    layer.setRenderer(grad_2d)

    if HAS_QGIS_3D and root_rule_3d is not None:
        try:
            q3d.Qgs3D.initialize()
        except Exception:
            pass
        layer.setRenderer3D(q3d.QgsRuleBased3DRenderer(root_rule_3d))


def _write_and_style_gpkg_layer(
    mem_layer: QgsVectorLayer,
    gpkg_path: Path,
    layer_name: str,
    style_callback: Any,
) -> QgsVectorLayer:
    """
    Write an in-memory `QgsVectorLayer` into `gpkg_path` (`layer_name`), reload the
    persisted disk layer, apply `style_callback(disk_layer)`, and embed default styles
    into BOTH the GeoPackage `layer_styles` table AND a `.qml` sidecar.
    """
    gpkg_path = Path(gpkg_path)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName = "GPKG"
    opts.layerName = layer_name
    opts.actionOnExistingFile = (
        QgsVectorFileWriter.CreateOrOverwriteLayer
        if gpkg_path.exists()
        else QgsVectorFileWriter.CreateOrOverwriteFile
    )

    err, msg, _, _ = QgsVectorFileWriter.writeAsVectorFormatV3(
        mem_layer,
        str(gpkg_path),
        QgsCoordinateTransformContext(),
        opts,
    )
    if err != QgsVectorFileWriter.NoError:
        raise RuntimeError(f"Failed writing GeoPackage layer '{layer_name}' to {gpkg_path}: {msg}")

    uri = f"{gpkg_path}|layername={layer_name}"
    disk_layer = QgsVectorLayer(uri, layer_name, "ogr")
    if not disk_layer.isValid():
        raise RuntimeError(f"Reloaded GeoPackage layer is invalid: {uri}")

    style_callback(disk_layer)

    if HAS_QGIS_3D:
        try:
            q3d.Qgs3D.initialize()
        except Exception:
            pass

    try:
        disk_layer.saveStyleToDatabase(layer_name, "MapMT default style", True, "")
    except Exception:
        pass
    try:
        qml_dir = gpkg_path.parent / "styles"
        qml_dir.mkdir(parents=True, exist_ok=True)
        disk_layer.saveNamedStyle(str(qml_dir / f"{layer_name}.qml"), QgsMapLayer.AllStyleCategories)
    except Exception:
        pass

    return disk_layer


# =============================================================================
# 2. GeoPackage 2D/3D & GeoTIFF Depth-Slice Raster Builders
# =============================================================================

def build_stations_gpkg_layer(
    station_df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    gpkg_path: str | Path,
    layer_name: str = "mt_stations",
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """
    Create a standard 2D `Point` GeoPackage layer of MT observation stations with
    crisp 2D symbology & labels (no 3D spheres).
    """
    _ = (z_exaggeration, z_offset_m)
    xf = LocalToUtmTransformer(origin_lat, origin_lon)
    mem = QgsVectorLayer(f"Point?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("site_key", QVariant.String))
    fields.append(QgsField("station", QVariant.String))
    fields.append(QgsField("latitude", QVariant.Double))
    fields.append(QgsField("longitude", QVariant.Double))
    fields.append(QgsField("elevation_m", QVariant.Double))
    fields.append(QgsField("utm_e_m", QVariant.Double))
    fields.append(QgsField("utm_n_m", QVariant.Double))
    fields.append(QgsField("n_freq", QVariant.Int))
    fields.append(QgsField("f_min_hz", QVariant.Double))
    fields.append(QgsField("f_max_hz", QVariant.Double))
    fields.append(QgsField("ss_severity", QVariant.String))
    fields.append(QgsField("strike_deg", QVariant.Double))
    fields.append(QgsField("pct_1d", QVariant.Double))
    fields.append(QgsField("pct_2d", QVariant.Double))
    fields.append(QgsField("pct_3d", QVariant.Double))
    fields.append(QgsField("mean_coherence", QVariant.Double))
    fields.append(QgsField("qc_status", QVariant.String))
    fields.append(QgsField("qc_reason", QVariant.String))
    pr.addAttributes(fields)
    mem.updateFields()

    feats: list[QgsFeature] = []
    for _, r in station_df.iterrows():
        ue, un = xf.latlon_to_utm(float(r["latitude"]), float(r["longitude"]))
        raw_coh = r.get("mean_coherence", 1.0)
        try:
            coh_val = float(raw_coh)
            if not np.isfinite(coh_val):
                coh_val = 1.0
        except Exception:
            coh_val = 1.0
        qc_st = str(r.get("qc_status", "Good") or "Good").strip()
        if qc_st not in ("Good", "Check", "Re-record"):
            qc_st = "Good"
        qc_rsn = str(r.get("qc_reason", "") or "").strip()

        f = QgsFeature(mem.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(ue, un)))
        f.setAttributes([
            str(r["site_key"]),
            str(r.get("station", r["site_key"])),
            float(r["latitude"]),
            float(r["longitude"]),
            float(r["elevation_m"]),
            round(ue, 2),
            round(un, 2),
            int(r.get("n_freq", 0)),
            float(r.get("f_min_hz", 0.0)),
            float(r.get("f_max_hz", 0.0)),
            str(r.get("ss_severity", "")),
            float(r.get("strike_deg", 0.0)),
            float(r.get("pct_1d", 0.0)),
            float(r.get("pct_2d", 0.0)),
            float(r.get("pct_3d", 0.0)),
            round(coh_val, 3),
            qc_st,
            qc_rsn,
        ])
        feats.append(f)
    pr.addFeatures(feats)
    mem.updateExtents()

    def _make_qc_marker(hex_color: str) -> QgsMarkerSymbol:
        return QgsMarkerSymbol.createSimple({
            "name": "circle",
            "color": hex_color,
            "outline_color": "#0f172a",
            "outline_width": "0.55",
            "size": "4.0",
        })

    def _style_stations(lyr: QgsVectorLayer) -> None:
        cats = [
            QgsRendererCategory("Good", _make_qc_marker("#22c55e"), "Good (Ready)"),
            QgsRendererCategory("Check", _make_qc_marker("#facc15"), "Check (Noise / Static Shift)"),
            QgsRendererCategory("Re-record", _make_qc_marker("#ef4444"), "Re-record (Low Quality)"),
        ]
        lyr.setRenderer(QgsCategorizedSymbolRenderer("qc_status", cats))

        pal = QgsPalLayerSettings()
        pal.fieldName = "site_key"
        pal.enabled = True
        fmt = QgsTextFormat()
        fmt.setFont(QFont("Segoe UI", 9, QFont.Bold))
        fmt.setSize(9.0)
        fmt.setColor(QColor("#0f172a"))
        buf = QgsTextBufferSettings()
        buf.setEnabled(True)
        buf.setSize(1.0)
        buf.setColor(QColor("#ffffff"))
        fmt.setBuffer(buf)
        pal.setFormat(fmt)
        lyr.setLabeling(QgsVectorLayerSimpleLabeling(pal))
        lyr.setLabelsEnabled(True)

    return _write_and_style_gpkg_layer(mem, Path(gpkg_path), layer_name, _style_stations)


def build_lines_gpkg_layer(
    lines: list[dict[str, Any]],
    origin_lat: float,
    origin_lon: float,
    gpkg_path: str | Path,
    layer_name: str = "mt_profile_lines",
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """
    Create a standard 2D `LineString` GeoPackage layer of detected MT survey lines,
    styled with high-contrast categorized colors & white halo casing for clear 2D visualization.
    """
    _ = (z_exaggeration, z_offset_m)
    xf = LocalToUtmTransformer(origin_lat, origin_lon)
    mem = QgsVectorLayer(f"LineString?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("line_id", QVariant.String))
    fields.append(QgsField("n_stations", QVariant.Int))
    fields.append(QgsField("azimuth_deg", QVariant.Double))
    fields.append(QgsField("length_m", QVariant.Double))
    fields.append(QgsField("stations", QVariant.String))
    pr.addAttributes(fields)
    mem.updateFields()

    feats: list[QgsFeature] = []
    line_ids: list[str] = []
    for ln in lines:
        ldf = ln["stations_df"]
        pts = []
        for _, r in ldf.iterrows():
            ue, un = xf.latlon_to_utm(float(r["latitude"]), float(r["longitude"]))
            pts.append(QgsPointXY(ue, un))
        if len(pts) < 2:
            continue
        lid = str(ln["line_id"])
        line_ids.append(lid)
        f = QgsFeature(mem.fields())
        f.setGeometry(QgsGeometry.fromPolylineXY(pts))
        f.setAttributes([
            lid,
            int(ln["n_stations"]),
            round(float(ln["azimuth_deg"]), 2),
            round(float(ln["length_m"]), 1),
            ",".join(ln["station_keys"]),
        ])
        feats.append(f)
    pr.addFeatures(feats)
    mem.updateExtents()

    palette = ["#ef4444", "#38bdf8", "#22c55e", "#f97316", "#a855f7", "#eab308", "#ec4899"]

    def _make_cased_line_symbol(hex_color: str) -> QgsLineSymbol:
        sym = QgsLineSymbol.createSimple({"color": "#ffffff", "width": "1.65", "capstyle": "round", "joinstyle": "round"})
        inner = QgsSimpleLineSymbolLayer(QColor(hex_color), 1.05)
        sym.appendSymbolLayer(inner)
        return sym

    def _style_lines(lyr: QgsVectorLayer) -> None:
        if line_ids:
            cats = []
            for idx, lid in enumerate(line_ids):
                col = palette[idx % len(palette)]
                cats.append(QgsRendererCategory(lid, _make_cased_line_symbol(col), lid))
            lyr.setRenderer(QgsCategorizedSymbolRenderer("line_id", cats))
        else:
            lyr.setRenderer(QgsSingleSymbolRenderer(_make_cased_line_symbol("#ef4444")))

        pal = QgsPalLayerSettings()
        pal.fieldName = "line_id"
        pal.enabled = True
        try:
            pal.placement = Qgis.LabelPlacement.Line
        except Exception:
            pal.placement = QgsPalLayerSettings.Line
        fmt = QgsTextFormat()
        fmt.setFont(QFont("Segoe UI", 9, QFont.Bold))
        fmt.setSize(9.5)
        fmt.setColor(QColor("#111827"))
        buf = QgsTextBufferSettings()
        buf.setEnabled(True)
        buf.setSize(1.1)
        buf.setColor(QColor("#ffffff"))
        fmt.setBuffer(buf)
        pal.setFormat(fmt)
        lyr.setLabeling(QgsVectorLayerSimpleLabeling(pal))
        lyr.setLabelsEnabled(True)

    return _write_and_style_gpkg_layer(mem, Path(gpkg_path), layer_name, _style_lines)


def _auto_column_radius_m(utm_coords: list[tuple[float, float]]) -> float:
    """Choose a visually balanced 3D borehole column radius from median station spacing."""
    if len(utm_coords) < 2:
        return 110.0
    pts = np.asarray(utm_coords, dtype=np.float64)
    nn_dists = []
    for i in range(len(pts)):
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        d[i] = np.inf
        nn_dists.append(float(np.min(d)))
    med_nn = float(np.median(nn_dists))
    return float(np.clip(0.16 * med_nn, 25.0, 220.0))


def build_1d_columns_gpkg_layer(
    inv_1d_all: dict[str, dict[str, Any]],
    origin_lat: float,
    origin_lon: float,
    gpkg_path: str | Path,
    layer_name: str = "mt_1d_columns_3d",
    column_radius_m: float | None = None,
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """Create 3D borehole columns (`PolygonZ` extruded by `dz_m`) for all 1D Occam models."""
    xf = LocalToUtmTransformer(origin_lat, origin_lon)
    mem = QgsVectorLayer(f"PolygonZ?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("site_key", QVariant.String))
    fields.append(QgsField("layer_idx", QVariant.Int))
    fields.append(QgsField("depth_top_m", QVariant.Double))
    fields.append(QgsField("depth_bot_m", QVariant.Double))
    fields.append(QgsField("z_bot_m", QVariant.Double))
    fields.append(QgsField("dz_m", QVariant.Double))
    fields.append(QgsField("resistivity_ohmm", QVariant.Double))
    fields.append(QgsField("log10_rho", QVariant.Double))
    fields.append(QgsField("rms", QVariant.Double))
    pr.addAttributes(fields)
    mem.updateFields()

    sorted_keys = sorted(inv_1d_all.keys())
    utm_by_key = {
        k: xf.latlon_to_utm(float(inv_1d_all[k]["latitude"]), float(inv_1d_all[k]["longitude"]))
        for k in sorted_keys
    }
    radius_used = (
        float(column_radius_m)
        if (column_radius_m is not None and column_radius_m > 0.0)
        else _auto_column_radius_m(list(utm_by_key.values()))
    )

    angles = np.linspace(0.0, 2.0 * math.pi, 13)[:-1]
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    feats: list[QgsFeature] = []
    all_log_rho: list[float] = []

    for site_key in sorted_keys:
        inv = inv_1d_all[site_key]
        ue, un = utm_by_key[site_key]
        elev = float(inv["elevation_m"])
        depths_top = inv["depths_top_m"]
        interfaces = inv["interfaces_m"]
        res_arr = inv["resistivities_ohmm"]
        z_max = float(inv.get("z_max_m", interfaces[-1]))

        for j in range(len(res_arr)):
            d_top = float(depths_top[j])
            d_bot = float(interfaces[j]) if j < len(res_arr) - 1 else z_max
            if d_bot <= d_top:
                continue
            z_top_scaled = (elev - d_top) * float(z_exaggeration) + float(z_offset_m)
            z_bot_scaled = (elev - d_bot) * float(z_exaggeration) + float(z_offset_m)
            dz_scaled = max(z_top_scaled - z_bot_scaled, 1.0)

            rho_val = max(float(res_arr[j]), 1e-3)
            lr_val = math.log10(rho_val)
            all_log_rho.append(lr_val)

            ring_pts = [
                QgsPoint(ue + radius_used * float(c), un + radius_used * float(s), z_bot_scaled)
                for c, s in zip(cos_a, sin_a)
            ]
            ring_pts.append(ring_pts[0])
            poly = QgsPolygon(QgsLineString(ring_pts))

            f = QgsFeature(mem.fields())
            f.setGeometry(QgsGeometry(poly))
            f.setAttributes([
                site_key,
                int(j + 1),
                round(d_top, 2),
                round(d_bot, 2),
                round(z_bot_scaled, 2),
                round(dz_scaled, 2),
                round(rho_val, 3),
                round(lr_val, 4),
                round(float(inv["rms"]), 3),
            ])
            feats.append(f)

    pr.addFeatures(feats)
    mem.updateExtents()

    arr_lr = np.asarray(all_log_rho, dtype=np.float64) if all_log_rho else np.array([0.5, 3.5])
    vmin = float(np.percentile(arr_lr, 3))
    vmax = float(np.percentile(arr_lr, 97))

    return _write_and_style_gpkg_layer(
        mem,
        Path(gpkg_path),
        layer_name,
        lambda lyr: apply_resistivity_2d_3d_style(lyr, vmin, vmax, extrude_field="dz_m", show_2d_stroke=True),
    )


def build_2d_fences_gpkg_layer(
    inv_2d_list: list[dict[str, Any]],
    origin_lat: float,
    origin_lon: float,
    gpkg_path: str | Path,
    layer_name: str = "mt_2d_fences_3d",
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """
    Create true 3D vertical fence curtains (`PolygonZ` vertical quads) for all 2D LCI
    inverted lines so every 2D cross-section stands vertically in **QGIS 3D Map View**.
    """
    xf = LocalToUtmTransformer(origin_lat, origin_lon)
    mem = QgsVectorLayer(f"PolygonZ?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("line_id", QVariant.String))
    fields.append(QgsField("ix", QVariant.Int))
    fields.append(QgsField("iz", QVariant.Int))
    fields.append(QgsField("dist_m", QVariant.Double))
    fields.append(QgsField("depth_top_m", QVariant.Double))
    fields.append(QgsField("depth_bot_m", QVariant.Double))
    fields.append(QgsField("z_center_m", QVariant.Double))
    fields.append(QgsField("resistivity_ohmm", QVariant.Double))
    fields.append(QgsField("log10_rho", QVariant.Double))
    fields.append(QgsField("line_rms", QVariant.Double))
    pr.addAttributes(fields)
    mem.updateFields()

    feats: list[QgsFeature] = []
    all_log_rho: list[float] = []

    for inv in inv_2d_list:
        line_id = str(inv["line_id"])
        xg = inv["x_grid_m"]
        yg = inv["y_grid_m"]
        dg = inv["dist_grid_m"]
        tg = inv["topo_grid_m"]
        d_top_arr = inv["depths_top_m"]
        d_bot_arr = inv["interfaces_m"]
        lr_grid = inv["log_rho_grid"]
        line_rms = float(inv["rms"])

        utm_pts = [xf.local_xy_to_utm(float(x), float(y)) for x, y in zip(xg, yg)]

        for ix in range(len(xg) - 1):
            e0, n0 = utm_pts[ix]
            e1, n1 = utm_pts[ix + 1]
            t0, t1 = float(tg[ix]), float(tg[ix + 1])
            dist_mid = 0.5 * (float(dg[ix]) + float(dg[ix + 1]))

            for j in range(len(d_top_arr)):
                dt = float(d_top_arr[j])
                db = float(d_bot_arr[j])
                zt0 = (t0 - dt) * float(z_exaggeration) + float(z_offset_m)
                zt1 = (t1 - dt) * float(z_exaggeration) + float(z_offset_m)
                zb1 = (t1 - db) * float(z_exaggeration) + float(z_offset_m)
                zb0 = (t0 - db) * float(z_exaggeration) + float(z_offset_m)

                lr_val = 0.5 * (float(lr_grid[ix, j]) + float(lr_grid[ix + 1, j]))
                rho_val = 10.0 ** lr_val
                all_log_rho.append(lr_val)

                quad = [
                    QgsPoint(e0, n0, zt0),
                    QgsPoint(e1, n1, zt1),
                    QgsPoint(e1, n1, zb1),
                    QgsPoint(e0, n0, zb0),
                    QgsPoint(e0, n0, zt0),
                ]
                f = QgsFeature(mem.fields())
                f.setGeometry(QgsGeometry(QgsPolygon(QgsLineString(quad))))
                f.setAttributes([
                    line_id,
                    int(ix),
                    int(j + 1),
                    round(dist_mid, 1),
                    round(dt, 2),
                    round(db, 2),
                    round(0.25 * (zt0 + zt1 + zb0 + zb1), 2),
                    round(rho_val, 3),
                    round(lr_val, 4),
                    round(line_rms, 3),
                ])
                feats.append(f)

    pr.addFeatures(feats)
    mem.updateExtents()

    arr_lr = np.asarray(all_log_rho, dtype=np.float64) if all_log_rho else np.array([0.5, 3.5])
    vmin = float(np.percentile(arr_lr, 3))
    vmax = float(np.percentile(arr_lr, 97))

    return _write_and_style_gpkg_layer(
        mem,
        Path(gpkg_path),
        layer_name,
        lambda lyr: apply_resistivity_2d_3d_style(lyr, vmin, vmax, extrude_field=None, show_2d_stroke=True),
    )


def _grid_cell_edges(centers: np.ndarray) -> np.ndarray:
    """Compute `(N+1,)` cell edges from `(N,)` monotonic cell centers."""
    c = np.asarray(centers, dtype=np.float64)
    if len(c) == 1:
        return np.array([c[0] - 50.0, c[0] + 50.0], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate([[first], mids, [last]])


def _fill_nan_nearest_2d(arr: np.ndarray) -> np.ndarray:
    """Fill NaNs in a 2D array with nearest finite cell value for edge-free bilinear resampling."""
    mask_nan = ~np.isfinite(arr)
    if not np.any(mask_nan):
        return arr.copy()
    if np.all(mask_nan):
        return np.full_like(arr, 2.0, dtype=np.float64)
    indices = distance_transform_edt(mask_nan, return_distances=False, return_indices=True)
    return arr[tuple(indices)]


def build_3d_slices_geotiff_layers(
    model_3d: dict[str, Any],
    tiff_dir: str | Path,
    slice_depths_m: list[float] | None = None,
    file_prefix: str = "mt_3d_slice",
    hull_buffer_m: float = 0.0,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> list[tuple[float, Path, QgsRasterLayer]]:
    """
    Export each user-defined horizontal depth slice as a georeferenced UTM **GeoTIFF (`.tif`)**
    raster (storing Resistivity in Ω·m, `Float32`, `NoData = -9999.0` outside the clipped
    **Minimum Bounding Geometry ∩ Convex Hull** region) with an embedded logarithmic `jet_r` `.qml` style.
    """
    out_dir = Path(tiff_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove old slice rasters in this folder so only current user-defined depths remain
    for old_f in out_dir.glob(f"{file_prefix}_*m.*"):
        try:
            old_f.unlink()
        except Exception:
            pass

    max_depth_m = float(model_3d["max_depth_m"])
    if slice_depths_m is None:
        slice_depths_m = msw._default_slice_depths_m(max_depth_m, n_slices=6)
    slice_depths_m = [float(d) for d in slice_depths_m if 0.0 <= float(d) <= max_depth_m]
    if not slice_depths_m:
        slice_depths_m = msw._default_slice_depths_m(max_depth_m, n_slices=4)

    gx = np.asarray(model_3d["gx_m"], dtype=np.float64)
    gy = np.asarray(model_3d["gy_m"], dtype=np.float64)
    gz = np.asarray(model_3d["gz_elev_m"], dtype=np.float64)
    log_r = np.asarray(model_3d["log_rho_3d"], dtype=np.float64)

    valid_vals = log_r[np.isfinite(log_r)]
    vmin = float(np.percentile(valid_vals, 3)) if len(valid_vals) else 0.5
    vmax = float(np.percentile(valid_vals, 97)) if len(valid_vals) else 3.5

    x_edges = _grid_cell_edges(gx)
    y_edges = _grid_cell_edges(gy)
    xf = LocalToUtmTransformer(model_3d["origin_lat"], model_3d["origin_lon"])

    # Determine metric UTM bounding box covering the grid
    corner_utms = [
        xf.local_xy_to_utm(float(xe), float(ye))
        for xe in (x_edges[0], x_edges[-1])
        for ye in (y_edges[0], y_edges[-1])
    ]
    e_min = min(p[0] for p in corner_utms)
    e_max = max(p[0] for p in corner_utms)
    n_min = min(p[1] for p in corner_utms)
    n_max = max(p[1] for p in corner_utms)

    # Smooth high-resolution GeoTIFF grid (north-up: row 0 = n_max -> row ny_tif-1 = n_min)
    nx_tif = int(np.clip(len(gx) * 3, 96, 300))
    ny_tif = int(np.clip(len(gy) * 3, 96, 300))
    px_w = max((e_max - e_min) / float(nx_tif), 1.0)
    px_h = max((n_max - n_min) / float(ny_tif), 1.0)
    geotransform = (e_min, px_w, 0.0, n_max, 0.0, -px_h)

    # Bilinearly map UTM pixel centers (ny_tif, nx_tif) -> local (x_m, y_m) via exact 4-corner inverse
    x_nw, y_nw = xf.utm_to_local_xy(e_min, n_max)
    x_ne, y_ne = xf.utm_to_local_xy(e_max, n_max)
    x_sw, y_sw = xf.utm_to_local_xy(e_min, n_min)
    x_se, y_se = xf.utm_to_local_xy(e_max, n_min)

    u_col = (np.arange(nx_tif, dtype=np.float64) + 0.5) / float(nx_tif)  # (nx_tif,) West -> East
    v_row = (np.arange(ny_tif, dtype=np.float64) + 0.5) / float(ny_tif)  # (ny_tif,) North -> South
    U, V = np.meshgrid(u_col, v_row, indexing="xy")  # (ny_tif, nx_tif)
    qx = (1.0 - V) * ((1.0 - U) * x_nw + U * x_ne) + V * ((1.0 - U) * x_sw + U * x_se)
    qy = (1.0 - V) * ((1.0 - U) * y_nw + U * y_ne) + V * ((1.0 - U) * y_sw + U * y_se)
    query_pts = np.column_stack([qx.ravel(), qy.ravel()])

    # Evaluate exact pixel-level MBG & Convex Hull clip mask on the GeoTIFF grid
    station_df = model_3d.get("station_df")
    clip_mode = str(model_3d.get("clip_mode", "both")).lower().strip()
    in_bounds = (
        (qx >= float(x_edges[0])) & (qx <= float(x_edges[-1]))
        & (qy >= float(y_edges[0])) & (qy <= float(y_edges[-1]))
    )
    if station_df is not None and clip_mode != "none" and len(station_df) >= 2:
        sx = station_df["x_m"].to_numpy(dtype=np.float64)
        sy = station_df["y_m"].to_numpy(dtype=np.float64)
        obs_xy = np.unique(np.round(np.column_stack([sx, sy]), 2), axis=0)
        _, mbg_center, mbg_axes, mbg_half_ext = msw._compute_minimum_bounding_rect(obs_xy)
        mbg_pix = msw._points_in_mbg(query_pts, mbg_center, mbg_axes, mbg_half_ext, buffer_m=float(hull_buffer_m)).reshape(ny_tif, nx_tif)
        ch_pix = np.ones((ny_tif, nx_tif), dtype=bool)
        if len(obs_xy) >= 3:
            hull_poly = model_3d.get("convex_hull_xy_m")
            hull_verts = np.asarray(hull_poly[:-1], dtype=np.float64) if (hull_poly is not None and len(hull_poly) >= 4) else obs_xy
            if len(hull_verts) >= 3:
                try:
                    if float(hull_buffer_m) > 0.0:
                        hc = np.mean(hull_verts, axis=0)
                        offsets = hull_verts - hc
                        norms = np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1.0)
                        hull_verts = hull_verts + (offsets / norms) * float(hull_buffer_m)
                    ch_pix = (Delaunay(hull_verts).find_simplex(query_pts) >= 0).reshape(ny_tif, nx_tif)
                except Exception:
                    ch_pix = mbg_pix
        if clip_mode == "both":
            pix_mask = in_bounds & mbg_pix & ch_pix
        elif clip_mode == "convex_hull":
            pix_mask = in_bounds & ch_pix
        elif clip_mode == "mbg":
            pix_mask = in_bounds & mbg_pix
        else:
            pix_mask = in_bounds
    else:
        pix_mask = in_bounds

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(xf.epsg)
    wkt_proj = srs.ExportToWkt()
    gtiff_driver = gdal.GetDriverByName("GTiff")

    mean_topo = float(np.mean(model_3d["topo_2d_m"]))
    created_rasters: list[tuple[float, Path, QgsRasterLayer]] = []

    n_total_slices = len(slice_depths_m)
    for idx_s, d_m in enumerate(slice_depths_m, 1):
        if progress_cb is not None:
            progress_cb(idx_s, n_total_slices, d_m)
        target_elev = mean_topo - d_m
        idx_hi = int(np.searchsorted(gz, target_elev))
        if idx_hi <= 0:
            sl_2d = log_r[:, :, 0]
        elif idx_hi >= len(gz):
            sl_2d = log_r[:, :, -1]
        else:
            idx_lo = idx_hi - 1
            w = (target_elev - gz[idx_lo]) / max(gz[idx_hi] - gz[idx_lo], 1e-6)
            sl_2d = (1.0 - w) * log_r[:, :, idx_lo] + w * log_r[:, :, idx_hi]

        sl_filled = _fill_nan_nearest_2d(sl_2d)
        if len(gx) >= 2 and len(gy) >= 2:
            interp_fn = RegularGridInterpolator(
                (gx, gy), sl_filled, method="linear", bounds_error=False, fill_value=np.nan
            )
            lr_pix = interp_fn(query_pts).reshape(ny_tif, nx_tif)
        else:
            lr_pix = np.full((ny_tif, nx_tif), float(np.nanmean(sl_filled)), dtype=np.float64)

        valid_pix = pix_mask & np.isfinite(lr_pix)
        rho_band = np.where(valid_pix, 10.0 ** np.clip(lr_pix, -3.0, 7.0), NODATA_RHO).astype(np.float32)

        tif_name = f"{file_prefix}_{int(round(d_m))}m.tif"
        tif_path = out_dir / tif_name
        ds = gtiff_driver.Create(
            str(tif_path),
            nx_tif,
            ny_tif,
            1,
            gdal.GDT_Float32,
            options=["COMPRESS=DEFLATE", "TILED=YES"],
        )
        if ds is None:
            raise RuntimeError(f"GDAL failed creating GeoTIFF depth slice: {tif_path}")
        ds.SetGeoTransform(geotransform)
        ds.SetProjection(wkt_proj)
        ds.SetMetadataItem("DEPTH_M", f"{d_m:.2f}")
        ds.SetMetadataItem("ELEVATION_M", f"{target_elev:.2f}")
        ds.SetMetadataItem("UNITS", "Ohm.m")

        band = ds.GetRasterBand(1)
        band.SetNoDataValue(NODATA_RHO)
        band.SetDescription(f"Resistivity (Ohm.m) - Depth {d_m:.0f} m")
        band.WriteArray(rho_band)
        try:
            band.ComputeStatistics(False)
        except Exception:
            pass
        ds.FlushCache()
        ds = None

        disp_title = f"Depth Slice {d_m:.0f} m ({d_m/1000.0:.2f} km)"
        rlayer = QgsRasterLayer(str(tif_path), disp_title, "gdal")
        if not rlayer.isValid():
            raise RuntimeError(f"Reloaded GeoTIFF raster layer is invalid: {tif_path}")

        apply_resistivity_raster_style(rlayer, vmin, vmax)
        try:
            rlayer.saveNamedStyle(str(tif_path.with_suffix(".qml")))
        except Exception:
            pass

        created_rasters.append((d_m, tif_path, rlayer))

    return created_rasters


def build_3d_voxels_gpkg_layer(
    model_3d: dict[str, Any],
    gpkg_path: str | Path,
    layer_name: str = "mt_3d_voxels",
    stride_xy: int = 1,
    stride_z: int = 1,
    rho_min_filter: float | None = None,
    rho_max_filter: float | None = None,
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """
    Create a clipped 3D extruded voxel block layer (`PolygonZ` extruded by `dz_m`)
    strictly inside the **MBG ∩ Convex Hull** boundary of `model_3d`.
    """
    gx = model_3d["gx_m"][:: max(1, int(stride_xy))]
    gy = model_3d["gy_m"][:: max(1, int(stride_xy))]
    gz = model_3d["gz_elev_m"][:: max(1, int(stride_z))]
    log_r = model_3d["log_rho_3d"][:: max(1, int(stride_xy)), :: max(1, int(stride_xy)), :: max(1, int(stride_z))]

    valid_vals = log_r[np.isfinite(log_r)]
    vmin = float(np.percentile(valid_vals, 3)) if len(valid_vals) else 0.5
    vmax = float(np.percentile(valid_vals, 97)) if len(valid_vals) else 3.5

    x_edges = _grid_cell_edges(gx)
    y_edges = _grid_cell_edges(gy)
    z_edges = _grid_cell_edges(gz)

    xf = LocalToUtmTransformer(model_3d["origin_lat"], model_3d["origin_lon"])
    nx, ny, nz = len(gx), len(gy), len(gz)
    utm_e = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    utm_n = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            utm_e[i, j], utm_n[i, j] = xf.local_xy_to_utm(float(x_edges[i]), float(y_edges[j]))

    mean_topo = float(np.mean(model_3d["topo_2d_m"]))
    mem = QgsVectorLayer(f"PolygonZ?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("ix", QVariant.Int))
    fields.append(QgsField("iy", QVariant.Int))
    fields.append(QgsField("iz", QVariant.Int))
    fields.append(QgsField("depth_m", QVariant.Double))
    fields.append(QgsField("z_bot_m", QVariant.Double))
    fields.append(QgsField("dz_m", QVariant.Double))
    fields.append(QgsField("resistivity_ohmm", QVariant.Double))
    fields.append(QgsField("log10_rho", QVariant.Double))
    pr.addAttributes(fields)
    mem.updateFields()

    feats: list[QgsFeature] = []
    for k in range(nz):
        z_bot = float(z_edges[k]) * float(z_exaggeration) + float(z_offset_m)
        z_top = float(z_edges[k + 1]) * float(z_exaggeration) + float(z_offset_m)
        dz_scaled = max(z_top - z_bot, 1.0)
        depth_m = mean_topo - float(gz[k])

        for i in range(nx):
            for j in range(ny):
                lr_val = float(log_r[i, j, k])
                if not np.isfinite(lr_val):
                    continue
                rho_val = 10.0 ** lr_val
                if rho_min_filter is not None and rho_val < float(rho_min_filter):
                    continue
                if rho_max_filter is not None and rho_val > float(rho_max_filter):
                    continue

                ring = [
                    QgsPoint(utm_e[i, j], utm_n[i, j], z_bot),
                    QgsPoint(utm_e[i + 1, j], utm_n[i + 1, j], z_bot),
                    QgsPoint(utm_e[i + 1, j + 1], utm_n[i + 1, j + 1], z_bot),
                    QgsPoint(utm_e[i, j + 1], utm_n[i, j + 1], z_bot),
                    QgsPoint(utm_e[i, j], utm_n[i, j], z_bot),
                ]
                f = QgsFeature(mem.fields())
                f.setGeometry(QgsGeometry(QgsPolygon(QgsLineString(ring))))
                f.setAttributes([
                    int(i),
                    int(j),
                    int(k),
                    round(depth_m, 1),
                    round(z_bot, 2),
                    round(dz_scaled, 2),
                    round(rho_val, 3),
                    round(lr_val, 4),
                ])
                feats.append(f)

    pr.addFeatures(feats)
    mem.updateExtents()

    return _write_and_style_gpkg_layer(
        mem,
        Path(gpkg_path),
        layer_name,
        lambda lyr: apply_resistivity_2d_3d_style(lyr, vmin, vmax, extrude_field="dz_m", show_2d_stroke=False),
    )


def build_3d_clip_bounds_gpkg_layer(
    model_3d: dict[str, Any],
    gpkg_path: str | Path,
    layer_name: str = "mt_3d_clip_bounds",
    z_exaggeration: float = 1.0,
    z_offset_m: float = 0.0,
) -> QgsVectorLayer:
    """Create 3D wireframe outlines (`LineStringZ`) of the Convex Hull and Minimum Bounding Geometry."""
    xf = LocalToUtmTransformer(model_3d["origin_lat"], model_3d["origin_lon"])
    mem = QgsVectorLayer(f"LineStringZ?crs={xf.utm_crs.authid()}", layer_name, "memory")
    pr = mem.dataProvider()

    fields = QgsFields()
    fields.append(QgsField("boundary_type", QVariant.String))
    fields.append(QgsField("level", QVariant.String))
    fields.append(QgsField("elevation_m", QVariant.Double))
    pr.addAttributes(fields)
    mem.updateFields()

    gz = model_3d["gz_elev_m"]
    z_top = float(gz[-1]) * float(z_exaggeration) + float(z_offset_m)
    z_bot = float(gz[0]) * float(z_exaggeration) + float(z_offset_m)

    feats: list[QgsFeature] = []
    for btype, poly_xy in [("Convex Hull", model_3d.get("convex_hull_xy_m")), ("Minimum Bounding Geometry", model_3d.get("mbg_xy_m"))]:
        if poly_xy is None or len(poly_xy) < 2:
            continue
        utm_ring = [xf.local_xy_to_utm(float(p[0]), float(p[1])) for p in poly_xy]
        for lvl, zv in [("Top", z_top), ("Bottom", z_bot)]:
            pts = [QgsPoint(e, n, zv) for e, n in utm_ring]
            f = QgsFeature(mem.fields())
            f.setGeometry(QgsGeometry(QgsLineString(pts)))
            f.setAttributes([btype, lvl, round(zv, 2)])
            feats.append(f)

    pr.addFeatures(feats)
    mem.updateExtents()

    def _style_bounds(lyr: QgsVectorLayer) -> None:
        sym = QgsLineSymbol.createSimple({"color": "#111827", "width": "0.6", "line_style": "dash"})
        lyr.setRenderer(QgsSingleSymbolRenderer(sym))
        if HAS_QGIS_3D:
            try:
                q3d.Qgs3D.initialize()
            except Exception:
                pass
            ln3 = q3d.QgsLine3DSymbol()
            ln3.setAltitudeClamping(Qgis.AltitudeClamping.Absolute)
            ln3.setAltitudeBinding(Qgis.AltitudeBinding.Vertex)
            ln3.setWidth(22.0)
            ln3.setMaterialSettings(_make_opaque_phong(QColor("#111827")))
            r3 = q3d.QgsVectorLayer3DRenderer()
            r3.setSymbol(ln3)
            lyr.setRenderer3D(r3)

    return _write_and_style_gpkg_layer(mem, Path(gpkg_path), layer_name, _style_bounds)


# =============================================================================
# 3. Main-Thread QGIS Layer Tree Organizer & Direct 3D Map View Framing
# =============================================================================

def load_scene_into_qgis_project(
    gpkg_path: str | Path,
    utm_crs: QgsCoordinateReferenceSystem,
    group_name: str = "MapMT Subsurface Scene",
    slice_tiff_paths: list[tuple[float, str | Path]] | None = None,
    include_lines: bool = True,
    include_fences: bool = True,
    include_1d_columns: bool = False,
    include_voxels: bool = False,
    include_bounds: bool = True,
    auto_open_3d_view: bool = False,
    max_depth_m: float = 5000.0,
    mean_elev_m: float = 0.0,
    azimuth_deg: float | None = None,
    iface: Any = None,
) -> dict[str, QgsMapLayer]:
    """
    Load generated MapMT GeoPackage vector/3D layers and GeoTIFF depth-slice rasters
    into an organized QGIS Layer Tree, set Project CRS to metric UTM, and optionally
    open & auto-frame the docked QGIS 3D Map View.
    """
    project = QgsProject.instance()
    if not project.crs().isValid() or project.crs().isGeographic():
        project.setCrs(utm_crs)

    root = project.layerTreeRoot()
    existing = root.findGroup(group_name)
    if existing is not None:
        root.removeChildNode(existing)
    main_grp = root.insertGroup(0, group_name)

    gpkg = Path(gpkg_path)
    loaded: dict[str, QgsMapLayer] = {}

    def _add_vector_to_group(grp: Any, lyr_key: str, display_title: str, visible: bool = True) -> QgsVectorLayer | None:
        uri = f"{gpkg}|layername={lyr_key}"
        lyr = QgsVectorLayer(uri, display_title, "ogr")
        if not lyr.isValid():
            return None
        qml_file = gpkg.parent / "styles" / f"{lyr_key}.qml"
        if qml_file.exists():
            lyr.loadNamedStyle(str(qml_file))
        project.addMapLayer(lyr, False)
        node = grp.addLayer(lyr)
        if node is not None:
            node.setItemVisibilityChecked(visible)
        loaded[lyr_key] = lyr
        return lyr

    def _add_raster_to_group(grp: Any, tif_file: Path, display_title: str, visible: bool = True) -> QgsRasterLayer | None:
        rlyr = QgsRasterLayer(str(tif_file), display_title, "gdal")
        if not rlyr.isValid():
            return None
        qml_file = tif_file.with_suffix(".qml")
        if qml_file.exists():
            rlyr.loadNamedStyle(str(qml_file))
        project.addMapLayer(rlyr, False)
        node = grp.addLayer(rlyr)
        if node is not None:
            node.setItemVisibilityChecked(visible)
        loaded[tif_file.stem] = rlyr
        return rlyr

    grp_surf = main_grp.addGroup("Stations & Survey Lines" if include_lines else "Observation Stations")
    _add_vector_to_group(grp_surf, "mt_stations", "MT Stations", visible=True)
    if include_lines:
        _add_vector_to_group(grp_surf, "mt_profile_lines", "Survey Profile Lines", visible=True)
    if include_bounds:
        _add_vector_to_group(grp_surf, "mt_3d_clip_bounds", "3D Clip Bounds (Convex Hull & MBG)", visible=True)

    if include_1d_columns:
        grp_1d = main_grp.addGroup("1D Occam Borehole Columns (3D)")
        _add_vector_to_group(grp_1d, "mt_1d_columns_3d", "1D Occam Columns (3D)", visible=True)

    if include_fences:
        grp_2d = main_grp.addGroup("2D LCI Fence Cross-Sections (3D)")
        _add_vector_to_group(grp_2d, "mt_2d_fences_3d", "2D LCI Vertical Fences (3D)", visible=True)

    if slice_tiff_paths:
        grp_sl = main_grp.addGroup("Depth Slices (GeoTIFF Raster)")
        mid_idx = len(slice_tiff_paths) // 2
        for idx, (d_m, tif_p) in enumerate(slice_tiff_paths):
            _add_raster_to_group(
                grp_sl,
                Path(tif_p),
                f"Depth Slice {d_m:.0f} m ({d_m/1000.0:.2f} km)",
                visible=(idx == mid_idx),
            )

    if include_voxels:
        grp_vx = main_grp.addGroup("3D Clipped Voxel Volume")
        _add_vector_to_group(grp_vx, "mt_3d_voxels", "3D Clipped Voxels (Extruded)", visible=not include_fences)

    target_ext: QgsRectangle | None = None
    for key_try in ("mt_profile_lines", "mt_1d_columns_3d", "mt_2d_fences_3d", "mt_3d_voxels", "mt_stations"):
        if key_try in loaded and not loaded[key_try].extent().isEmpty():
            if target_ext is None:
                target_ext = QgsRectangle(loaded[key_try].extent())
            else:
                target_ext.combineExtentWith(loaded[key_try].extent())

    if iface is not None and target_ext is not None:
        ext_copy = QgsRectangle(target_ext)
        ext_copy.scale(1.25)
        try:
            canvas = iface.mapCanvas()
            canvas.setDestinationCrs(utm_crs)
            canvas.setExtent(ext_copy)
            canvas.refresh()
        except Exception:
            pass

        if auto_open_3d_view:
            QTimer.singleShot(
                250,
                lambda: open_and_configure_qgis_3d_view(
                    iface,
                    target_extent=ext_copy,
                    max_depth_m=max_depth_m,
                    mean_elev_m=mean_elev_m,
                    azimuth_deg=azimuth_deg,
                ),
            )

    return loaded


def open_and_configure_qgis_3d_view(
    iface: Any,
    target_extent: QgsRectangle | None = None,
    max_depth_m: float = 5000.0,
    mean_elev_m: float = 0.0,
    azimuth_deg: float | None = None,
) -> bool:
    """
    Open a docked QGIS 3D Map View (`mActionNew3DMapView`), keep the flat basemap /
    Google Satellite terrain surface ON at `z = 0`, enable Eye-Dome Lighting, and
    position the 3D camera side-on looking directly at the subsurface models.
    """
    if iface is None:
        return False
    main_win = iface.mainWindow()
    if main_win is None:
        return False

    project = QgsProject.instance()
    if not project.crs().isValid() or project.crs().isGeographic():
        for lyr in project.mapLayers().values():
            if lyr.crs().isValid() and not lyr.crs().isGeographic():
                project.setCrs(lyr.crs())
                break

    def _get_open_scenes() -> list[Any]:
        if HAS_QGIS_3D and hasattr(q3d, "Qgs3DMapScene") and hasattr(q3d.Qgs3DMapScene, "openScenes"):
            try:
                scenes_dict = q3d.Qgs3DMapScene.openScenes()
                if scenes_dict:
                    return list(scenes_dict.values())
            except Exception:
                pass
        scenes = []
        for dock in main_win.findChildren(QDockWidget):
            for child in dock.findChildren(QWidget):
                if child.__class__.__name__ == "Qgs3DMapCanvas" and hasattr(child, "scene"):
                    sc = child.scene()
                    if sc is not None:
                        scenes.append(sc)
        return scenes

    if not _get_open_scenes():
        act = main_win.findChild(QAction, "mActionNew3DMapView")
        if act is None:
            act = main_win.findChild(QAction, "mActionNew3DMapCanvas")
        if act is None:
            for candidate in main_win.findChildren(QAction):
                nm = (candidate.objectName() or "").lower()
                if "new3dmap" in nm:
                    act = candidate
                    break
        if act is not None:
            act.trigger()

    def _configure_scenes() -> bool:
        scenes = _get_open_scenes()
        if not scenes:
            return False

        ext = target_extent
        if ext is None or ext.isEmpty():
            try:
                ext = iface.mapCanvas().extent()
            except Exception:
                ext = None

        ok = False
        for sc in scenes:
            try:
                ms = sc.mapSettings() if hasattr(sc, "mapSettings") else None
                if ms is not None:
                    if hasattr(ms, "setTerrainRenderingEnabled"):
                        ms.setTerrainRenderingEnabled(True)
                    if hasattr(ms, "setTerrainElevationOffset"):
                        ms.setTerrainElevationOffset(0.0)
                    if hasattr(ms, "setEyeDomeLightingEnabled"):
                        ms.setEyeDomeLightingEnabled(True)

                if HAS_QGIS_3D and ms is not None and ext is not None and not ext.isEmpty() and hasattr(sc, "cameraController"):
                    cam_ctrl = sc.cameraController()
                    if cam_ctrl is not None and hasattr(q3d, "QgsCameraPose"):
                        cx = float(ext.center().x())
                        cy = float(ext.center().y())
                        depth_span = max(float(max_depth_m), 600.0)
                        cz = float(mean_elev_m) - 0.38 * depth_span

                        world_pt = ms.mapToWorldCoordinates(QgsVector3D(cx, cy, cz))
                        horiz_span = max(float(ext.width()), float(ext.height()), 1200.0)
                        cam_dist = max(horiz_span * 1.35, depth_span * 1.65, 2200.0)
                        heading = ((float(azimuth_deg) - 75.0) % 360.0) if azimuth_deg is not None else -25.0

                        pose = q3d.QgsCameraPose()
                        pose.setCenterPoint(world_pt)
                        pose.setPitchAngle(79.0)
                        pose.setHeadingAngle(float(heading))
                        pose.setDistanceFromCenterPoint(float(cam_dist))
                        cam_ctrl.setCameraPose(pose)
                ok = True
            except Exception:
                pass
        return ok

    configured_now = _configure_scenes()
    QTimer.singleShot(350, _configure_scenes)
    QTimer.singleShot(850, _configure_scenes)
    return configured_now
