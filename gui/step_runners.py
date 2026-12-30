"""
Independent per-tab step runners for MapMT.

Each tab executes ONLY its own processing step and persists lightweight intermediate
results into `<output_folder>/qgis_3d/_mapmt_cache.pkl` (and `<output_folder>/edi/*.edi`)
so tabs can be run step-by-step in order OR independently in any order.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import shutil
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsProject,
    QgsVectorLayer,
)

from ..core import m3d, msw, pmt
from ..viz.qgis_3d_builder import (
    build_1d_columns_gpkg_layer,
    build_2d_fences_gpkg_layer,
    build_3d_clip_bounds_gpkg_layer,
    build_3d_slices_geotiff_layers,
    build_3d_voxels_gpkg_layer,
    build_lines_gpkg_layer,
    build_stations_gpkg_layer,
    detect_utm_crs,
    load_scene_into_qgis_project,
)

StatusCallback = Callable[[str], None]
ProgressCallback = Callable[[int, str], None]
LINES_ALGO_VERSION = 2


class CancelRequestedError(Exception):
    """Raised cooperatively when the user clicks Cancel in the MapMT dialog."""


def _emit(
    progress: ProgressCallback | None,
    status: StatusCallback | None,
    pct: int,
    msg: str,
) -> None:
    if progress is not None:
        progress(max(0, min(100, int(pct))), msg)
    elif status is not None:
        status(msg)


def _compute_field_qc_metrics(batch: dict[str, Any]) -> dict[str, int]:
    """
    Score each MT station's field data quality for traffic-light symbology on `mt_stations`:
      - Re-record (Red):    n_freq < 15 or mean_coherence < 0.45
      - Check (Yellow):     mean_coherence < 0.70 or n_freq < 25 or ss_severity == 'severe'
      - Good (Green):       otherwise
    Attaches `mean_coherence`, `qc_status`, and `qc_reason` to `batch["summary_df"]`.
    """
    df = batch.get("summary_df")
    stations = batch.get("stations") or {}
    counts = {"Good": 0, "Check": 0, "Re-record": 0}
    if df is None or len(df) == 0:
        return counts

    cohs: list[float] = []
    statuses: list[str] = []
    reasons: list[str] = []

    for _, r in df.iterrows():
        sk = str(r["site_key"])
        rec = stations.get(sk) or {}
        snd = rec.get("smoothed_sounding") or rec.get("raw_sounding")

        mean_coh = 1.0
        if snd is not None:
            c_ex = getattr(snd, "coherence_ex", None)
            c_ey = getattr(snd, "coherence_ey", None)
            vals = []
            for arr in (c_ex, c_ey):
                if arr is not None:
                    a = np.asarray(arr, dtype=np.float64)
                    fin = a[np.isfinite(a)]
                    if len(fin) > 0:
                        vals.append(float(np.mean(fin)))
            if vals:
                mean_coh = float(np.clip(np.mean(vals), 0.0, 1.0))

        n_freq = int(r.get("n_freq", 0) or 0)
        ss_sev = str(r.get("ss_severity", "") or "").lower().strip()

        issues: list[str] = []
        if n_freq < 15 or mean_coh < 0.45:
            qc_st = "Re-record"
            if mean_coh < 0.45:
                issues.append(f"Low coherence ({mean_coh:.2f})")
            if n_freq < 15:
                issues.append(f"Few freqs ({n_freq})")
            if ss_sev == "severe":
                issues.append("Static shift severe")
        elif mean_coh < 0.70 or n_freq < 25 or ss_sev == "severe":
            qc_st = "Check"
            if mean_coh < 0.70:
                issues.append(f"Moderate coherence ({mean_coh:.2f})")
            if n_freq < 25:
                issues.append(f"Limited freqs ({n_freq})")
            if ss_sev == "severe":
                issues.append("Static shift severe")
        else:
            qc_st = "Good"

        qc_rsn = "; ".join(issues) if issues else f"OK (coh={mean_coh:.2f}, {n_freq} freqs)"
        cohs.append(round(mean_coh, 3))
        statuses.append(qc_st)
        reasons.append(qc_rsn)
        counts[qc_st] += 1

    df = df.copy()
    df["mean_coherence"] = cohs
    df["qc_status"] = statuses
    df["qc_reason"] = reasons
    batch["summary_df"] = df
    return counts


def _cache_path(out_root: Path) -> Path:
    p = out_root / "qgis_3d" / "_mapmt_cache.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_cache(out_root: Path) -> dict[str, Any]:
    cp = _cache_path(out_root)
    if cp.is_file():
        try:
            return pickle.loads(cp.read_bytes())
        except Exception:
            return {}
    return {}


def save_cache(out_root: Path, updates: dict[str, Any]) -> dict[str, Any]:
    state = load_cache(out_root)
    state.update(updates)
    _cache_path(out_root).write_bytes(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    return state


def parse_slice_depths(depths_str: str) -> list[float] | None:
    if not depths_str or not depths_str.strip():
        return None
    cleaned = depths_str.replace(";", ",").replace(" ", ",")
    vals: list[float] = []
    for tok in cleaned.split(","):
        tok = tok.strip()
        if tok:
            v = float(tok)
            if v >= 0.0 and v not in vals:
                vals.append(v)
    return sorted(vals) if vals else None


def resolve_slice_depths(
    depths_str: str,
    slice_interval_m: float,
    max_depth_m: float,
) -> list[float] | None:
    """Return regular depth slices every `slice_interval_m` (10/20/25/50 m) or parsed custom depths."""
    step = float(slice_interval_m or 0.0)
    if step > 0.0:
        n_steps = int(np.floor(float(max_depth_m) / step))
        vals = [round(step * i, 2) for i in range(1, max(n_steps, 1) + 1) if step * i <= float(max_depth_m) + 1e-6]
        return vals if vals else [round(float(max_depth_m) * 0.5, 1)]
    return parse_slice_depths(depths_str)


def _preview_depths(slice_depths: list[float] | None, max_panels: int = 9) -> list[float] | None:
    """Subsample slice depths for summary PNG / HTML plots so dense 10/20/25/50 m intervals stay fast."""
    if not slice_depths or len(slice_depths) <= max_panels:
        return slice_depths
    idxs = np.linspace(0, len(slice_depths) - 1, max_panels).round().astype(int)
    return [slice_depths[int(i)] for i in sorted(set(idxs.tolist()))]


def save_profile_lines_files(
    lines: list[dict[str, Any]],
    dom_az: float,
    map_dir: Path,
) -> tuple[Path, Path]:
    """
    Save detected survey profile lines (with ordered observation station keys) to:
      - `<map_dir>/profile_lines.json`
      - `<map_dir>/profile_lines.csv`
    so `2D Inversion` can directly load the exact saved profile(s) and observation points.
    """
    map_dir.mkdir(parents=True, exist_ok=True)
    json_path = map_dir / "profile_lines.json"
    csv_path = map_dir / "profile_lines.csv"

    payload_lines: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for ln in lines:
        keys = [str(k) for k in ln["station_keys"]]
        item = {
            "line_id": str(ln["line_id"]),
            "n_stations": int(ln["n_stations"]),
            "azimuth_deg": round(float(ln["azimuth_deg"]), 2),
            "length_m": round(float(ln["length_m"]), 1),
            "station_keys": keys,
        }
        payload_lines.append(item)
        csv_rows.append({
            "line_id": item["line_id"],
            "n_stations": item["n_stations"],
            "azimuth_deg": item["azimuth_deg"],
            "length_m": item["length_m"],
            "stations": ",".join(keys),
        })

    json_payload = {
        "format": "mapmt_profile_lines_v1",
        "dominant_azimuth_deg": round(float(dom_az), 2),
        "lines": payload_lines,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")
    return json_path, csv_path


def _build_ordered_line_from_keys(
    line_id: str,
    station_keys: list[str],
    station_df: pd.DataFrame,
    fallback_az: float = 0.0,
) -> dict[str, Any] | None:
    """Build a `line_info` dict preserving the exact saved observation point order."""
    key_lookup: dict[str, int] = {}
    for row_idx, r in station_df.iterrows():
        sk = str(r["site_key"]).strip().upper()
        st = str(r.get("station", sk)).strip().upper()
        key_lookup[sk] = row_idx
        if st not in key_lookup:
            key_lookup[st] = row_idx

    matched_indices: list[int] = []
    seen: set[int] = set()
    for raw_k in station_keys:
        k_norm = str(raw_k).strip().upper()
        if k_norm in key_lookup and key_lookup[k_norm] not in seen:
            idx = key_lookup[k_norm]
            matched_indices.append(idx)
            seen.add(idx)

    if len(matched_indices) < 2:
        return None

    sub = station_df.loc[matched_indices].copy().reset_index(drop=True)
    xs = sub["x_m"].to_numpy(dtype=np.float64)
    ys = sub["y_m"].to_numpy(dtype=np.float64)
    cx = xs - float(np.mean(xs))
    cy = ys - float(np.mean(ys))
    cov = np.cov(np.vstack([cx, cy]))
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, int(np.argmax(eigvals))]
    fit_az = math.degrees(math.atan2(float(v[0]), float(v[1]))) % 180.0
    az_rad = math.radians(fit_az)
    ux, uy = math.sin(az_rad), math.cos(az_rad)
    vx, vy = math.cos(az_rad), -math.sin(az_rad)
    sub["along_m"] = xs * ux + ys * uy
    sub["cross_m"] = xs * vx + ys * vy
    seg_d = np.hypot(np.diff(xs), np.diff(ys))
    sub["dist_m"] = np.concatenate([[0.0], np.cumsum(seg_d)])
    cross_rms = float(np.sqrt(np.mean((sub["cross_m"] - sub["cross_m"].mean()) ** 2)))

    return {
        "line_id": str(line_id),
        "n_stations": int(len(sub)),
        "station_keys": sub["site_key"].tolist(),
        "stations_df": sub,
        "azimuth_deg": float(fit_az if np.isfinite(fit_az) else fallback_az),
        "length_m": float(sub["dist_m"].max()) if len(sub) else 0.0,
        "cross_rms_m": cross_rms,
        "mean_cross_m": float(sub["cross_m"].mean()),
    }


def load_profile_lines_file(
    profile_file: str | Path,
    station_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], float]:
    """
    Load saved Profile of Lines Survey (`.json`, `.csv`, or `.gpkg`/`.shp` vector layer
    with a `stations` attribute column) and bind each line to `station_df`.
    """
    p = Path(profile_file)
    if not p.is_file():
        raise FileNotFoundError(f"Profile Lines file not found: {p}")

    ext = p.suffix.lower()
    raw_specs: list[tuple[str, list[str], float]] = []
    dom_az: float | None = None

    if ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        dom_az = float(data.get("dominant_azimuth_deg", 0.0))
        for idx, item in enumerate(data.get("lines", []), 1):
            lid = str(item.get("line_id", f"Line-{idx}"))
            keys = [str(k) for k in item.get("station_keys", [])]
            az = float(item.get("azimuth_deg", dom_az or 0.0))
            raw_specs.append((lid, keys, az))
    elif ext == ".csv":
        df_ln = pd.read_csv(p, encoding="utf-8")
        cols_lower = {c.lower().strip(): c for c in df_ln.columns}
        st_col = cols_lower.get("stations") or cols_lower.get("station_keys")
        lid_col = cols_lower.get("line_id") or cols_lower.get("line")
        az_col = cols_lower.get("azimuth_deg")
        if st_col is None:
            raise ValueError(f"CSV file '{p.name}' must contain a 'stations' (or 'station_keys') column.")
        for idx, r in df_ln.iterrows():
            lid = str(r[lid_col]) if lid_col and pd.notna(r[lid_col]) else f"Line-{idx + 1}"
            keys = [tok.strip() for tok in str(r[st_col]).replace(";", ",").split(",") if tok.strip()]
            az = float(r[az_col]) if az_col and pd.notna(r[az_col]) else 0.0
            raw_specs.append((lid, keys, az))
    elif ext in (".gpkg", ".shp", ".geojson"):
        uri = f"{p}|layername=mt_profile_lines" if ext == ".gpkg" else str(p)
        vlyr = QgsVectorLayer(uri, "profile_lines_in", "ogr")
        if not vlyr.isValid() and ext == ".gpkg":
            vlyr = QgsVectorLayer(str(p), "profile_lines_in", "ogr")
        if not vlyr.isValid():
            raise ValueError(f"Could not open Profile Lines vector file: {p}")
        fnames = {f.name().lower(): f.name() for f in vlyr.fields()}
        st_col = fnames.get("stations") or fnames.get("station_keys")
        lid_col = fnames.get("line_id") or fnames.get("line")
        az_col = fnames.get("azimuth_deg")
        if st_col is None:
            raise ValueError(f"Vector layer '{p.name}' has no 'stations' attribute column.")
        for idx, feat in enumerate(vlyr.getFeatures(), 1):
            lid = str(feat[lid_col]) if lid_col and feat[lid_col] else f"Line-{idx}"
            keys = [tok.strip() for tok in str(feat[st_col] or "").replace(";", ",").split(",") if tok.strip()]
            az = float(feat[az_col]) if az_col and feat[az_col] is not None else 0.0
            raw_specs.append((lid, keys, az))
    else:
        raise ValueError(f"Unsupported Profile Lines file format '{ext}'. Use .json, .csv, or .gpkg/.shp.")

    loaded_lines: list[dict[str, Any]] = []
    for lid, keys, az in raw_specs:
        rec = _build_ordered_line_from_keys(lid, keys, station_df, fallback_az=az)
        if rec is not None:
            loaded_lines.append(rec)

    if not loaded_lines:
        raise ValueError(
            f"None of the saved profile lines in '{p.name}' matched at least 2 observation stations "
            "in the current EDI dataset."
        )

    if dom_az is None:
        dom_az = float(loaded_lines[0]["azimuth_deg"])
    return loaded_lines, dom_az


def resolve_batch(
    out_root: Path,
    input_folder: str | Path | None = None,
    static_shift_method: str = "geometric_mean",
    auto_rotate: bool = False,
    status: StatusCallback | None = None,
) -> dict[str, Any]:
    """
    Resolve `batch` (`stations`, `summary_df`, `origin_lat`, `origin_lon`) from:
      1. Explicit `input_folder` (`.edi` folder or raw Phoenix `DATA_RAW` folder)
      2. Session cache in `<out_root>/qgis_3d/_mapmt_cache.pkl`
      3. `<out_root>/edi` folder
    """
    cache = load_cache(out_root)
    if input_folder and str(input_folder).strip():
        in_p = Path(input_folder)
        if not in_p.exists():
            raise FileNotFoundError(f"Input folder not found: {in_p}")
        edis = list(in_p.glob("*.edi")) + list(in_p.glob("*.EDI"))
        if edis:
            if status:
                status(f"Loading {len(edis)} EDI files from {in_p.name} ...")
            batch = msw.load_stations_from_edi_dir(
                in_p, static_shift_method=static_shift_method, auto_rotate_to_strike=auto_rotate
            )
            _compute_field_qc_metrics(batch)
            save_cache(out_root, {"batch": batch, "lines": None})
            return batch
        sub_edi = in_p / "edi"
        if sub_edi.is_dir() and (list(sub_edi.glob("*.edi")) + list(sub_edi.glob("*.EDI"))):
            if status:
                status(f"Loading EDI files from {sub_edi} ...")
            batch = msw.load_stations_from_edi_dir(
                sub_edi, static_shift_method=static_shift_method, auto_rotate_to_strike=auto_rotate
            )
            _compute_field_qc_metrics(batch)
            save_cache(out_root, {"batch": batch, "lines": None})
            return batch
        if status:
            status(f"Processing raw Phoenix MT stations in {in_p.name} ...")
        edi_dir = out_root / "edi"
        batch = msw.process_all_raw_stations(
            in_p,
            edi_dir,
            static_shift_method=static_shift_method,
            auto_rotate_to_strike=auto_rotate,
            manual_rotation_deg=manual_rotation_deg,
            prefer_subfolder="DATA",
            export_all_subfolders_edi=True,
        )
        _compute_field_qc_metrics(batch)
        save_cache(out_root, {"batch": batch, "lines": None})
        return batch

    if "batch" in cache and cache["batch"].get("stations"):
        batch = cache["batch"]
        if "qc_status" not in batch["summary_df"].columns:
            _compute_field_qc_metrics(batch)
            save_cache(out_root, {"batch": batch})
        return batch

    edi_dir = out_root / "edi"
    if edi_dir.is_dir() and (list(edi_dir.glob("*.edi")) + list(edi_dir.glob("*.EDI"))):
        if status:
            status(f"Loading processed EDI files from {edi_dir} ...")
        batch = msw.load_stations_from_edi_dir(
            edi_dir,
            static_shift_method=static_shift_method,
            auto_rotate_to_strike=auto_rotate,
            manual_rotation_deg=manual_rotation_deg,
        )
        _compute_field_qc_metrics(batch)
        save_cache(out_root, {"batch": batch})
        return batch

    raise FileNotFoundError(
        "No processed stations found in Output Folder (<Output>/edi). "
        "Run RAW to EDI first or select an Input Folder containing raw Phoenix or .edi files."
    )


def station_df_from_vector_layer(
    layer: QgsVectorLayer,
    crs_override: QgsCoordinateReferenceSystem | None,
    x_field: str | None,
    y_field: str | None,
    z_field: str | None,
    name_field: str | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """Extract a `station_df` (`site_key, latitude, longitude, elevation_m, x_m, y_m`) from a QGIS Point layer."""
    if layer is None or not layer.isValid():
        raise ValueError("Please select a valid QGIS Point Layer.")

    src_crs = crs_override if (crs_override is not None and crs_override.isValid()) else layer.crs()
    wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
    to_wgs84 = (
        QgsCoordinateTransform(src_crs, wgs84, QgsProject.instance().transformContext())
        if src_crs.isValid() and src_crs != wgs84
        else None
    )

    rows = []
    field_names = [f.name() for f in layer.fields()]
    for idx, feat in enumerate(layer.getFeatures()):
        geom = feat.geometry()
        raw_x, raw_y, raw_z = 0.0, 0.0, 0.0
        if x_field and x_field in field_names and feat[x_field] is not None:
            raw_x = float(feat[x_field])
        elif not geom.isEmpty():
            raw_x = float(geom.constGet().x())

        if y_field and y_field in field_names and feat[y_field] is not None:
            raw_y = float(feat[y_field])
        elif not geom.isEmpty():
            raw_y = float(geom.constGet().y())

        if z_field and z_field in field_names and feat[z_field] is not None:
            raw_z = float(feat[z_field])
        elif not geom.isEmpty() and geom.constGet().is3D():
            raw_z = float(geom.constGet().z())

        if to_wgs84 is not None and (abs(raw_x) > 180.0 or abs(raw_y) > 90.0):
            pt_ll = to_wgs84.transform(raw_x, raw_y)
            lon, lat = float(pt_ll.x()), float(pt_ll.y())
        else:
            lon, lat = raw_x, raw_y

        site_key = f"ST-{idx + 1:02d}"
        if name_field and name_field in field_names and feat[name_field]:
            site_key = str(feat[name_field])
        elif "site_key" in field_names and feat["site_key"]:
            site_key = str(feat["site_key"])
        elif "station" in field_names and feat["station"]:
            site_key = str(feat["station"])

        rows.append({
            "site_key": site_key,
            "station": site_key,
            "latitude": lat,
            "longitude": lon,
            "elevation_m": raw_z,
            "n_freq": int(feat["n_freq"]) if "n_freq" in field_names and feat["n_freq"] is not None else 0,
            "f_min_hz": float(feat["f_min_hz"]) if "f_min_hz" in field_names and feat["f_min_hz"] is not None else 0.001,
            "f_max_hz": float(feat["f_max_hz"]) if "f_max_hz" in field_names and feat["f_max_hz"] is not None else 320.0,
            "ss_severity": str(feat["ss_severity"]) if "ss_severity" in field_names and feat["ss_severity"] else "none",
            "strike_deg": float(feat["strike_deg"]) if "strike_deg" in field_names and feat["strike_deg"] is not None else 0.0,
            "pct_1d": float(feat["pct_1d"]) if "pct_1d" in field_names and feat["pct_1d"] is not None else 33.3,
            "pct_2d": float(feat["pct_2d"]) if "pct_2d" in field_names and feat["pct_2d"] is not None else 33.3,
            "pct_3d": float(feat["pct_3d"]) if "pct_3d" in field_names and feat["pct_3d"] is not None else 33.4,
            "mean_coherence": float(feat["mean_coherence"]) if "mean_coherence" in field_names and feat["mean_coherence"] is not None else 1.0,
            "qc_status": str(feat["qc_status"]) if "qc_status" in field_names and feat["qc_status"] else "Good",
            "qc_reason": str(feat["qc_reason"]) if "qc_reason" in field_names and feat["qc_reason"] else "",
        })

    if not rows:
        raise ValueError("Selected Vector Layer contains 0 point features.")

    df = pd.DataFrame(rows)
    xs, ys, lat0, lon0 = msw.latlon_to_local_xy(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    df["x_m"] = xs
    df["y_m"] = ys
    return df, lat0, lon0


# =============================================================================
# RAW to EDI: Preprocessing & Curve Smoothing (2D Map View Only)
# =============================================================================

def run_tab1_preprocess(
    raw_or_edi_dir: str | Path,
    out_root: str | Path,
    smooth_method: str,
    bandwidth_decades: float,
    hampel_sigma: float,
    min_coherence: float,
    static_shift_method: str,
    auto_rotate: bool,
    export_csv: bool,
    iface: Any,
    status: StatusCallback,
    export_comparison: bool = True,
    export_phase_tensor: bool = True,
    export_static_shift: bool = True,
    qc_station_filter: str = "",
    progress: ProgressCallback | None = None,
    manual_rotation_deg: float | None = None,
) -> str:
    in_path = Path(raw_or_edi_dir)
    if not in_path.exists():
        raise FileNotFoundError(f"Data Input Folder not found: {in_path}")

    out_path = Path(out_root)
    edi_dir = out_path / "edi"
    map_dir = out_path / "maps"
    gpkg_path = out_path / "qgis_3d" / "mapmt_3d_scene.gpkg"
    for d in (edi_dir, map_dir, gpkg_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    edis_existing = list(in_path.glob("*.edi")) + list(in_path.glob("*.EDI"))
    if edis_existing and in_path.resolve() == edi_dir.resolve():
        _emit(progress, status, 10, f"Reloading {len(edis_existing)} EDI files from {edi_dir} ...")
        batch = msw.load_stations_from_edi_dir(
            edi_dir,
            static_shift_method=static_shift_method,
            auto_rotate_to_strike=auto_rotate,
            manual_rotation_deg=manual_rotation_deg,
            prefer_subfolder="DATA",
        )
    elif edis_existing:
        n_edis = len(edis_existing)
        _emit(progress, status, 8, f"Importing & smoothing {n_edis} external EDI files -> {edi_dir} ...")
        for idx_e, f_edi in enumerate(edis_existing, 1):
            pct_e = 8 + int(30 * idx_e / max(n_edis, 1))
            _emit(progress, status, pct_e, f"Smoothing EDI [{idx_e}/{n_edis}]: {f_edi.name} ...")
            snd = pmt.read_edi_native(f_edi)
            snd_sm = pmt.smooth_mt_sounding(
                snd,
                method=smooth_method,
                despike=True,
                hampel_sigma=hampel_sigma,
                bandwidth_decades=bandwidth_decades,
                min_coherence=min_coherence,
            )
            pmt.write_edi(snd, edi_dir / f"{snd.station}_{f_edi.stem}_raw.edi")
            pmt.write_edi(snd_sm, edi_dir / f"{snd.station}_{f_edi.stem}_smoothed.edi")
        batch = msw.load_stations_from_edi_dir(
            edi_dir,
            static_shift_method=static_shift_method,
            auto_rotate_to_strike=auto_rotate,
            manual_rotation_deg=manual_rotation_deg,
        )
    else:
        _emit(progress, status, 10, f"Processing raw Phoenix acquisition folders in {in_path.name} -> {edi_dir} ...")
        batch = msw.process_all_raw_stations(
            in_path,
            edi_dir,
            smooth_method=smooth_method,
            bandwidth_decades=bandwidth_decades,
            hampel_sigma=hampel_sigma,
            min_coherence=min_coherence,
            static_shift_method=static_shift_method,
            auto_rotate_to_strike=auto_rotate,
            manual_rotation_deg=manual_rotation_deg,
            prefer_subfolder="DATA",
            export_all_subfolders_edi=True,
        )

    _emit(progress, status, 44, "Scoring station field quality (Good / Check / Re-record) ...")
    qc_counts = _compute_field_qc_metrics(batch)
    station_df = batch["summary_df"]
    if export_csv:
        csv_dst = map_dir / "station_summary.csv"
        if batch.get("summary_csv") and Path(batch["summary_csv"]).exists():
            try:
                Path(batch["summary_csv"]).unlink()
            except Exception:
                pass
        station_df.to_csv(csv_dst, index=False, encoding="utf-8")

    save_cache(out_path, {"batch": batch, "lines": None})

    # Integrated Diagnostic QC Plot Suite (Raw vs. Smoothed, Phase Tensor, Static Shift)
    qc_saved = 0
    if export_comparison or export_phase_tensor or export_static_shift:
        qc_stations = dict(batch["stations"])
        if qc_station_filter and qc_station_filter.strip():
            wanted = {s.strip().upper() for s in qc_station_filter.split(",") if s.strip()}
            qc_stations = {
                k: v
                for k, v in qc_stations.items()
                if k.upper() in wanted or str(v.get("station", "")).upper() in wanted
            }
            if not qc_stations:
                raise ValueError(f"No stations matched QC Station Filter: {qc_station_filter}")

        comp_dir = out_path / "qc_comparison"
        pt_dir = out_path / "qc_phase_tensor"
        ss_dir = out_path / "qc_static_shift"
        for flag, d in [(export_comparison, comp_dir), (export_phase_tensor, pt_dir), (export_static_shift, ss_dir)]:
            if flag:
                d.mkdir(parents=True, exist_ok=True)

        qc_keys = sorted(qc_stations.keys())
        n_qc = max(len(qc_keys), 1)
        for idx_q, k in enumerate(qc_keys, 1):
            pct_q = 46 + int(42 * (idx_q - 1) / n_qc)
            _emit(progress, status, pct_q, f"Rendering QC plots [{idx_q}/{len(qc_keys)}]: {k} ...")
            rec = qc_stations[k]
            if export_comparison:
                fig = pmt.plot_mt_comparison(
                    rec["raw_sounding"], rec["smoothed_sounding"], save_path=comp_dir / f"{k}_comparison.png"
                )
                plt.close(fig)
                qc_saved += 1
            if export_phase_tensor:
                fig = pmt.plot_phase_tensor(
                    rec["ss_corrected_sounding"], strike_info=rec["strike_info"], save_path=pt_dir / f"{k}_phase_tensor.png"
                )
                plt.close(fig)
                qc_saved += 1
            if export_static_shift:
                ss_info = dict(rec["ss_diag"])
                if rec.get("ss_applied"):
                    ss_info.update(rec["ss_applied"])
                fig = pmt.plot_static_shift(
                    rec["smoothed_sounding"], rec["ss_corrected_sounding"], info=ss_info, save_path=ss_dir / f"{k}_static_shift.png"
                )
                plt.close(fig)
                qc_saved += 1

    _emit(progress, status, 92, "Loading traffic-light MT Stations layer into QGIS Map View ...")
    build_stations_gpkg_layer(station_df, batch["origin_lat"], batch["origin_lon"], gpkg_path)
    utm_crs = detect_utm_crs(batch["origin_lat"], batch["origin_lon"])
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name="MapMT - MT Stations",
        slice_tiff_paths=None,
        include_lines=False,
        include_fences=False,
        include_1d_columns=False,
        include_voxels=False,
        include_bounds=False,
        auto_open_3d_view=False,
        iface=iface,
    )
    qc_suffix = f" & {qc_saved} QC plots" if qc_saved > 0 else ""
    rot_suffix = (
        f" | rot {float(manual_rotation_deg):.1f}°"
        if manual_rotation_deg is not None
        else (" | rot Auto PT" if auto_rotate else "")
    )
    tally = f"QC: {qc_counts['Good']} Good, {qc_counts['Check']} Check, {qc_counts['Re-record']} Re-record"
    return f"RAW to EDI complete: {len(batch['stations'])} stations ({tally}{rot_suffix}) -> {edi_dir}{qc_suffix}"


# =============================================================================
# QC Plots: Diagnostic Sounding, Phase Tensor & Static Shift Plots
# =============================================================================

def run_tab2_qc_plots(
    input_folder: str | Path | None,
    out_root: str | Path,
    static_shift_method: str,
    station_filter: str,
    export_comparison: bool,
    export_phase_tensor: bool,
    export_static_shift: bool,
    status: StatusCallback,
) -> str:
    out_path = Path(out_root)
    batch = resolve_batch(out_path, input_folder=input_folder, static_shift_method=static_shift_method, status=status)
    stations = dict(batch["stations"])

    if station_filter and station_filter.strip():
        wanted = {s.strip().upper() for s in station_filter.split(",") if s.strip()}
        stations = {k: v for k, v in stations.items() if k.upper() in wanted or str(v.get("station", "")).upper() in wanted}
        if not stations:
            raise ValueError(f"No stations matched filter: {station_filter}")

    comp_dir = out_path / "qc_comparison"
    pt_dir = out_path / "qc_phase_tensor"
    ss_dir = out_path / "qc_static_shift"
    for flag, d in [(export_comparison, comp_dir), (export_phase_tensor, pt_dir), (export_static_shift, ss_dir)]:
        if flag:
            d.mkdir(parents=True, exist_ok=True)

    saved = 0
    keys = sorted(stations.keys())
    for idx, k in enumerate(keys, 1):
        status(f"Rendering QC plots [{idx}/{len(keys)}]: {k} ...")
        rec = stations[k]
        if export_comparison:
            fig = pmt.plot_mt_comparison(rec["raw_sounding"], rec["smoothed_sounding"], save_path=comp_dir / f"{k}_comparison.png")
            plt.close(fig)
            saved += 1
        if export_phase_tensor:
            fig = pmt.plot_phase_tensor(rec["ss_corrected_sounding"], strike_info=rec["strike_info"], save_path=pt_dir / f"{k}_phase_tensor.png")
            plt.close(fig)
            saved += 1
        if export_static_shift:
            ss_info = dict(rec["ss_diag"])
            if rec.get("ss_applied"):
                ss_info.update(rec["ss_applied"])
            fig = pmt.plot_static_shift(rec["smoothed_sounding"], rec["ss_corrected_sounding"], info=ss_info, save_path=ss_dir / f"{k}_static_shift.png")
            plt.close(fig)
            saved += 1

    return f"QC Plots complete: saved {saved} diagnostic QC plots for {len(keys)} stations -> {out_path}"


# =============================================================================
# Profile Lines: Survey Line Detection & 2D Map Visualization
# =============================================================================

def run_tab3_profile_lines(
    use_vector_layer: bool,
    vector_layer: QgsVectorLayer | None,
    crs_override: QgsCoordinateReferenceSystem | None,
    x_field: str | None,
    y_field: str | None,
    z_field: str | None,
    input_folder: str | Path | None,
    out_root: str | Path,
    force_single_line: bool,
    auto_azimuth: bool,
    manual_azimuth_deg: float,
    cross_gap_m: float,
    max_width_m: float,
    min_stations: int,
    export_csv: bool,
    iface: Any,
    status: StatusCallback,
    progress: ProgressCallback | None = None,
) -> str:
    out_path = Path(out_root)
    map_dir = out_path / "maps"
    gpkg_path = out_path / "qgis_3d" / "mapmt_3d_scene.gpkg"
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    if use_vector_layer:
        _emit(progress, status, 15, "Reading station coordinates from QGIS Point Layer ...")
        station_df, origin_lat, origin_lon = station_df_from_vector_layer(
            vector_layer, crs_override, x_field, y_field, z_field
        )
    else:
        _emit(progress, status, 15, "Loading MT stations ...")
        batch = resolve_batch(out_path, input_folder=input_folder, status=status)
        station_df = batch["summary_df"]
        origin_lat, origin_lon = batch["origin_lat"], batch["origin_lon"]

    _emit(progress, status, 45, "Detecting MT survey profile lines ...")
    lines, dom_az = msw.detect_mt_lines(
        station_df,
        azimuth_deg=None if auto_azimuth else manual_azimuth_deg,
        cross_line_gap_m=cross_gap_m,
        max_line_width_m=max_width_m,
        min_stations=min_stations,
        force_single_line=force_single_line,
    )
    json_path, csv_path = save_profile_lines_files(lines, dom_az, map_dir)
    save_cache(
        out_path,
        {
            "lines": lines,
            "dom_azimuth": dom_az,
            "force_single_line": force_single_line,
            "lines_algo_v": LINES_ALGO_VERSION,
            "profile_lines_json": str(json_path),
            "profile_lines_csv": str(csv_path),
        },
    )

    _emit(progress, status, 70, "Exporting station map & GeoPackage profile lines ...")
    fig = msw.plot_station_map(
        station_df,
        lines=lines,
        save_png=map_dir / "station_map.png",
        save_html=None,
        title="MT Observation Stations & Survey Profile Lines",
    )
    plt.close(fig)

    if export_csv:
        station_df.to_csv(map_dir / "station_summary.csv", index=False, encoding="utf-8")

    build_stations_gpkg_layer(station_df, origin_lat, origin_lon, gpkg_path)
    build_lines_gpkg_layer(lines, origin_lat, origin_lon, gpkg_path)

    _emit(progress, status, 92, "Loading Profile Lines into QGIS Map View ...")
    utm_crs = detect_utm_crs(origin_lat, origin_lon)
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name="MapMT - Profile Lines",
        slice_tiff_paths=None,
        include_lines=True,
        include_fences=False,
        include_1d_columns=False,
        include_voxels=False,
        include_bounds=False,
        auto_open_3d_view=False,
        iface=iface,
    )
    return f"Profile Lines complete: saved {len(lines)} survey line(s) -> {json_path.name} & {csv_path.name} (azimuth {dom_az:.1f}°)"


# =============================================================================
# 1D Inversion: Skin-Depth Limited Smooth Occam + Direct 3D Map View Columns
# =============================================================================

def run_tab4_invert_1d(
    input_folder: str | Path | None,
    out_root: str | Path,
    mode: str,
    n_layers: int,
    z_min_m: float,
    depth_mode: str,
    depth_factor: float,
    aperture_factor: float,
    target_rms: float,
    error_floor_pct: float,
    z_exag: float,
    open_3d_view: bool,
    export_pngs: bool,
    export_csv: bool,
    iface: Any,
    status: StatusCallback,
    progress: ProgressCallback | None = None,
) -> str:
    out_path = Path(out_root)
    inv_1d_dir = out_path / "inversion" / "1d"
    gpkg_path = out_path / "qgis_3d" / "mapmt_3d_scene.gpkg"
    inv_1d_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    _emit(progress, status, 10, "Loading MT stations for 1D Occam Inversion ...")
    batch = resolve_batch(out_path, input_folder=input_folder, status=status)
    stations = batch["stations"]
    station_df = batch["summary_df"]

    _emit(progress, status, 25, f"Running skin-depth-limited 1D Smooth Occam Inversion ({len(stations)} stations) ...")
    use_ap = aperture_factor > 0.0
    inv_1d_all, inv_1d_df = msw.run_1d_inversion_all_stations(
        stations,
        out_dir=inv_1d_dir if (export_csv or export_pngs) else None,
        mode=mode,
        n_layers=n_layers,
        z_min_m=z_min_m,
        z_max_m=None,
        max_iter=12,
        target_rms=target_rms,
        error_floor_pct=error_floor_pct,
        save_individual_plots=export_pngs,
        depth_mode=depth_mode,
        depth_factor=depth_factor,
        use_aperture_cap=use_ap,
        aperture_factor=aperture_factor if use_ap else 0.75,
    )
    if export_pngs:
        _emit(progress, status, 72, "Rendering 1D inversion summary plot ...")
        fig = msw.plot_all_1d_inversions(inv_1d_all, max_depth_km=None, save_path=inv_1d_dir / "all_stations_1d_inversions.png")
        plt.close(fig)

    save_cache(out_path, {"inv_1d_all": inv_1d_all, "inv_1d_df": inv_1d_df})

    _emit(progress, status, 82, "Building 3D borehole columns & launching QGIS 3D Map View ...")
    build_stations_gpkg_layer(station_df, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    build_1d_columns_gpkg_layer(inv_1d_all, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)

    _emit(progress, status, 94, "Loading 1D 3D columns into QGIS ...")

    dom_az = msw._estimate_dominant_azimuth(
        station_df["x_m"].to_numpy(dtype=np.float64),
        station_df["y_m"].to_numpy(dtype=np.float64),
    )
    max_z_scaled = float(inv_1d_df["z_max_m"].max()) * float(z_exag)
    mean_elev_scaled = float(station_df["elevation_m"].mean()) * float(z_exag)

    utm_crs = detect_utm_crs(batch["origin_lat"], batch["origin_lon"])
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name="MapMT - 1D Inversion (3D)",
        slice_tiff_paths=None,
        include_lines=False,
        include_fences=False,
        include_1d_columns=True,
        include_voxels=False,
        include_bounds=False,
        auto_open_3d_view=open_3d_view,
        max_depth_m=max_z_scaled,
        mean_elev_m=mean_elev_scaled,
        azimuth_deg=dom_az,
        iface=iface,
    )
    mean_rms = float(inv_1d_df["rms"].mean())
    z_max_km = float(inv_1d_df["z_max_m"].max()) / 1000.0
    return f"1D Inversion complete: {len(inv_1d_all)} stations visualized in 3D Map View (mean RMS {mean_rms:.2f}, z_max {z_max_km:.2f} km)"


# =============================================================================
# 2D Inversion: Bend- & Gap-Tolerant LCI Occam & 3D Vertical Fences
# =============================================================================

def run_tab5_invert_2d(
    input_folder: str | Path | None,
    out_root: str | Path,
    mode: str,
    line_source_mode: str,
    profile_lines_file: str | Path | None,
    initial_rho_ohmm: float,
    n_layers: int,
    max_iter: int,
    lateral_weight: float,
    depth_mode: str,
    aperture_factor: float,
    z_exag: float,
    open_3d_view: bool,
    export_pngs: bool,
    iface: Any,
    status: StatusCallback,
    progress: ProgressCallback | None = None,
) -> str:
    out_path = Path(out_root)
    inv_2d_dir = out_path / "inversion" / "2d"
    gpkg_path = out_path / "qgis_3d" / "mapmt_3d_scene.gpkg"
    inv_2d_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    _emit(progress, status, 10, "Loading MT stations for 2D Inversion ...")
    batch = resolve_batch(out_path, input_folder=input_folder, status=status)
    stations = batch["stations"]
    station_df = batch["summary_df"]

    cache = load_cache(out_path)
    force_single_line = line_source_mode == "single"
    source_tag = line_source_mode

    if line_source_mode == "saved_file":
        if not profile_lines_file or not str(profile_lines_file).strip():
            raise ValueError("Please select a saved Profile Lines file (.json, .csv, or .gpkg/.shp).")
        _emit(progress, status, 22, f"Loading saved Profile of Lines Survey: {Path(profile_lines_file).name} ...")
        lines, dom_az = load_profile_lines_file(profile_lines_file, station_df)
        source_tag = f"saved:{Path(profile_lines_file).name}"
    elif line_source_mode == "saved_default":
        default_json = out_path / "maps" / "profile_lines.json"
        default_csv = out_path / "maps" / "profile_lines.csv"
        if default_json.is_file():
            _emit(progress, status, 22, f"Loading saved Profile of Lines Survey ({default_json.name}) ...")
            lines, dom_az = load_profile_lines_file(default_json, station_df)
            source_tag = f"saved:{default_json.name}"
        elif default_csv.is_file():
            _emit(progress, status, 22, f"Loading saved Profile of Lines Survey ({default_csv.name}) ...")
            lines, dom_az = load_profile_lines_file(default_csv, station_df)
            source_tag = f"saved:{default_csv.name}"
        else:
            lines = cache.get("lines")
            if not lines or cache.get("lines_algo_v") != LINES_ALGO_VERSION or bool(input_folder and str(input_folder).strip()):
                lines, dom_az = msw.detect_mt_lines(
                    station_df,
                    cross_line_gap_m=220.0,
                    max_line_width_m=500.0,
                    min_stations=2,
                    force_single_line=False,
                )
            else:
                dom_az = float(cache.get("dom_azimuth", lines[0]["azimuth_deg"]))
    else:
        lines, dom_az = msw.detect_mt_lines(
            station_df,
            cross_line_gap_m=220.0,
            max_line_width_m=500.0,
            min_stations=2,
            force_single_line=force_single_line,
        )

    if not lines:
        raise ValueError("Need at least 2 stations to run 2D Inversion.")

    use_ap = aperture_factor > 0.0
    aperture_m = msw.compute_survey_aperture_m(station_df) if use_ap else None

    _emit(progress, status, 32, f"Running 2D LCI Occam Inversion on {len(lines)} profile line(s) (max {int(max_iter)} iterations) ...")
    inv_2d_list = msw.run_2d_inversion_all_lines(
        lines,
        stations,
        out_dir=inv_2d_dir if export_pngs else None,
        mode=mode,
        n_layers=n_layers,
        z_min_m=15.0,
        z_max_m=None,
        max_iter=max(1, int(max_iter)),
        target_rms=1.15,
        error_floor_pct=6.0,
        lateral_weight=lateral_weight,
        nx_grid=80,
        initial_rho_ohmm=initial_rho_ohmm if initial_rho_ohmm > 0.0 else None,
        depth_mode=depth_mode,
        depth_factor=1.0,
        aperture_m=aperture_m,
        aperture_factor=aperture_factor if use_ap else 0.75,
        save_plots=export_pngs,
    )
    save_cache(
        out_path,
        {
            "lines": lines,
            "dom_azimuth": dom_az,
            "force_single_line": force_single_line,
            "lines_algo_v": LINES_ALGO_VERSION,
            "inv_2d_list": inv_2d_list,
        },
    )

    _emit(progress, status, 80, "Building continuous opaque 3D vertical fence cross-sections ...")
    build_stations_gpkg_layer(station_df, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    build_lines_gpkg_layer(lines, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    build_2d_fences_gpkg_layer(inv_2d_list, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)

    _emit(progress, status, 93, "Loading 2D 3D fence layers into QGIS ...")

    max_z_scaled = float(max(r["z_max_m"] for r in inv_2d_list)) * float(z_exag)
    mean_elev_scaled = float(station_df["elevation_m"].mean()) * float(z_exag)

    utm_crs = detect_utm_crs(batch["origin_lat"], batch["origin_lon"])
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name="MapMT - 2D Inversion (3D)",
        slice_tiff_paths=None,
        include_lines=True,
        include_fences=True,
        include_1d_columns=False,
        include_voxels=False,
        include_bounds=False,
        auto_open_3d_view=open_3d_view,
        max_depth_m=max_z_scaled,
        mean_elev_m=mean_elev_scaled,
        azimuth_deg=float(inv_2d_list[0]["azimuth_deg"]),
        iface=iface,
    )
    mean_rms = float(np.mean([r["rms"] for r in inv_2d_list]))
    z_max_km = float(max(r["z_max_m"] for r in inv_2d_list)) / 1000.0
    total_pts = sum(len(r["station_keys"]) for r in inv_2d_list)
    return (
        f"2D Inversion complete: {len(inv_2d_list)} continuous 2D fence line(s) across {total_pts} stations "
        f"(mean RMS {mean_rms:.2f}, max_iter {int(max_iter)}, z_max {z_max_km:.2f} km)"
    )


# =============================================================================
# 3D Interpolation: Auto-Clipped (MBG ∩ Convex Hull) + GeoTIFF Depth Slices
# =============================================================================

def run_tab6_model_3d(
    recompute_from_folder: bool,
    input_folder: str | Path | None,
    out_root: str | Path,
    slice_depths_str: str,
    nx: int,
    ny: int,
    nz: int,
    aperture_factor: float,
    z_exag: float,
    open_3d_view: bool,
    build_voxels: bool,
    export_html: bool,
    export_csv: bool,
    iface: Any,
    status: StatusCallback,
    slice_interval_m: float = 0.0,
    interp_source: str = "2d_plus_1d",
    progress: ProgressCallback | None = None,
) -> str:
    out_path = Path(out_root)
    inv_3d_dir = out_path / "inversion" / "3d"
    tiff_dir = inv_3d_dir / "slices_tiff"
    gpkg_path = out_path / "qgis_3d" / "mapmt_3d_scene.gpkg"
    for d in (inv_3d_dir, tiff_dir, gpkg_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    _emit(progress, status, 8, "Loading MT stations & cached inversions ...")
    batch = resolve_batch(out_path, input_folder=input_folder if recompute_from_folder else None, status=status)
    stations = batch["stations"]
    station_df = batch["summary_df"]

    cache = load_cache(out_path)
    use_ap = aperture_factor > 0.0
    aperture_m = msw.compute_survey_aperture_m(station_df) if use_ap else None

    src_mode = str(interp_source or "2d_plus_1d").lower().strip()
    need_2d = src_mode in ("2d_plus_1d", "2d_only")
    need_1d = src_mode in ("2d_plus_1d", "1d_only")

    lines = cache.get("lines")
    inv_1d_all = cache.get("inv_1d_all")
    inv_2d_list = cache.get("inv_2d_list")
    cache_updates: dict[str, Any] = {}

    if need_1d and (not inv_1d_all or recompute_from_folder):
        _emit(progress, status, 18, "Computing 1D Occam models for 3D interpolation ...")
        inv_1d_all, _ = msw.run_1d_inversion_all_stations(
            stations,
            out_dir=None,
            use_aperture_cap=use_ap,
            aperture_factor=aperture_factor if use_ap else 0.75,
        )
        cache_updates["inv_1d_all"] = inv_1d_all

    if need_2d:
        recompute_lines = (not lines) or recompute_from_folder or (cache.get("lines_algo_v") != LINES_ALGO_VERSION)
        if recompute_lines:
            default_json = out_path / "maps" / "profile_lines.json"
            if default_json.is_file() and not recompute_from_folder:
                lines, _ = load_profile_lines_file(default_json, station_df)
            else:
                lines, _ = msw.detect_mt_lines(station_df, cross_line_gap_m=220.0, max_line_width_m=500.0, min_stations=2)
            cache_updates["lines"] = lines
            cache_updates["lines_algo_v"] = LINES_ALGO_VERSION

        if not inv_2d_list or recompute_lines:
            _emit(progress, status, 34, "Computing 2D LCI line models for 3D interpolation ...")
            inv_2d_list = msw.run_2d_inversion_all_lines(
                lines,
                stations,
                out_dir=None,
                initial_rho_ohmm=100.0,
                aperture_m=aperture_m,
                aperture_factor=aperture_factor if use_ap else 0.75,
                save_plots=False,
            )
            cache_updates["inv_2d_list"] = inv_2d_list

    if cache_updates:
        save_cache(out_path, cache_updates)

    used_2d = inv_2d_list if need_2d else []
    used_1d = inv_1d_all if need_1d else None
    src_label = {"2d_plus_1d": "2D + Ungrouped 1D", "2d_only": "2D Only", "1d_only": "1D Only"}.get(src_mode, src_mode)

    # Always automatically clipped by Minimum Bounding Geometry ∩ Convex Hull ("both", buffer = 0.0 m)
    clip_mode = "both"
    _emit(progress, status, 48, f"Interpolating 3D volume ({src_label}, auto-clipped MBG ∩ Convex Hull, {nx}×{ny}×{nz}) ...")
    model_3d = msw.interpolate_2d_lines_to_3d(
        used_2d,
        station_df,
        origin_lat=batch["origin_lat"],
        origin_lon=batch["origin_lon"],
        nx=nx,
        ny=ny,
        nz=nz,
        max_depth_m=None,
        hull_buffer_m=0.0,
        include_ungrouped_1d=used_1d,
        fill_full_cube=False,
        clip_mode=clip_mode,
        clip_topography=False,
        use_aperture_cap=use_ap,
        aperture_factor=aperture_factor if use_ap else 0.75,
    )

    slice_depths = resolve_slice_depths(slice_depths_str, slice_interval_m, float(model_3d["max_depth_m"]))
    preview_d = _preview_depths(slice_depths)

    _emit(progress, status, 60, "Rendering 3D slice preview & exports ...")
    fig_s = msw.plot_3d_slices_png(model_3d, slice_depths_m=preview_d, save_path=inv_3d_dir / "mt_3d_slices.png", show_clip_bounds=True)
    plt.close(fig_s)

    if export_html:
        msw.plot_3d_interactive_html(
            model_3d,
            save_html=inv_3d_dir / "mt_3d_model.html",
            slice_depths_m=preview_d,
            title=f"MapMT 3D Interpolation ({src_label} | Clipped: MBG + Convex Hull, Opaque)",
            show_fences=bool(used_2d),
        )
    if export_csv:
        msw.export_3d_model_csv(model_3d, inv_3d_dir / "mt_3d_model.csv")

    n_sl_lbl = len(slice_depths) if slice_depths else 6
    _emit(progress, status, 68, f"Exporting {n_sl_lbl} clipped GeoTIFF (.tif) depth-slice rasters & 3D layers ...")
    build_stations_gpkg_layer(station_df, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    if need_2d and lines and used_2d:
        build_lines_gpkg_layer(lines, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
        build_2d_fences_gpkg_layer(used_2d, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    build_3d_clip_bounds_gpkg_layer(model_3d, gpkg_path, z_exaggeration=z_exag)
    # Release any locked Windows GDAL handles if previous GeoTIFF slices from this folder are open in QGIS
    project = QgsProject.instance()
    tiff_dir_res = str(tiff_dir.resolve()).lower()
    to_remove = [
        lid for lid, lyr in project.mapLayers().items()
        if tiff_dir_res in str(lyr.source()).lower() and f"mt_3d_{src_mode}_slice" in str(lyr.source()).lower()
    ]
    if to_remove:
        project.removeMapLayers(to_remove)

    def _slice_prog_6(idx_s: int, total_s: int, d_m: float) -> None:
        pct_s = 70 + int(20 * (idx_s - 1) / max(total_s, 1))
        _emit(progress, status, pct_s, f"Exporting GeoTIFF depth slice [{idx_s}/{total_s}]: {d_m:.0f} m ...")

    slice_rasters = build_3d_slices_geotiff_layers(
        model_3d,
        tiff_dir=tiff_dir,
        slice_depths_m=slice_depths,
        file_prefix=f"mt_3d_{src_mode}_slice",
        hull_buffer_m=0.0,
        progress_cb=_slice_prog_6,
    )
    if build_voxels:
        _emit(progress, status, 92, "Building 3D solid voxel layer ...")
        build_3d_voxels_gpkg_layer(model_3d, gpkg_path, stride_xy=2 if nx > 40 else 1, stride_z=1, z_exaggeration=z_exag)

    _emit(progress, status, 96, "Loading 3D Interpolation scene into QGIS ...")

    max_z_scaled = float(model_3d["max_depth_m"]) * float(z_exag)
    mean_elev_scaled = float(station_df["elevation_m"].mean()) * float(z_exag)

    utm_crs = detect_utm_crs(batch["origin_lat"], batch["origin_lon"])
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name=f"MapMT - 3D Interpolation ({src_label})",
        slice_tiff_paths=[(d, tif_p) for d, tif_p, _ in slice_rasters],
        include_lines=bool(need_2d and lines),
        include_fences=bool(used_2d),
        include_1d_columns=False,
        include_voxels=build_voxels,
        include_bounds=True,
        auto_open_3d_view=open_3d_view,
        max_depth_m=max_z_scaled,
        mean_elev_m=mean_elev_scaled,
        iface=iface,
    )
    n_valid = int(np.sum(model_3d["valid_3d"]))
    return (
        f"3D Interpolation ({src_label}) complete: {len(slice_rasters)} GeoTIFF depth slices (.tif) -> {tiff_dir} "
        f"& {n_valid:,} clipped voxels (z_max {model_3d['max_depth_m']/1000.0:.2f} km)"
    )


# =============================================================================
# 3D NLCG Inversion: Auto-Clipped (MBG ∩ Convex Hull) + GeoTIFF Depth Slices
# =============================================================================

def run_tab7_modem_3d(
    action_mode: str,
    input_folder: str | Path | None,
    modem_rho_file: str | Path | None,
    out_root: str | Path,
    core_dx_m: float,
    freqs_per_decade: float,
    initial_rho_ohmm: float,
    include_tipper: bool,
    err_offdiag_pct: float,
    err_diag_pct: float,
    err_tipper: float,
    cov_h: float,
    cov_v: float,
    target_rms: float,
    max_iter: int,
    slice_depths_str: str,
    z_exag: float,
    open_3d_view: bool,
    export_html: bool,
    export_csv: bool,
    iface: Any,
    status: StatusCallback,
    slice_interval_m: float = 0.0,
    progress: ProgressCallback | None = None,
) -> str:
    out_path = Path(out_root)
    modem_dir = out_path / "inversion" / "3d_modem"
    tiff_dir = modem_dir / "slices_tiff"
    gpkg_path = out_path / "qgis_3d" / "mapmt_modem_3d.gpkg"
    for d in (modem_dir, tiff_dir, gpkg_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    _emit(progress, status, 6, "Loading MT stations for 3D NLCG Inversion ...")
    batch = resolve_batch(out_path, input_folder=input_folder, status=status)
    stations = batch["stations"]
    station_df = batch["summary_df"]

    if action_mode == "invert":
        _emit(progress, status, 12, "Preparing subsampled 3D MT tensor dataset & rectilinear mesh ...")
        data_3d = m3d.prepare_3d_mt_data(
            stations,
            station_df,
            freqs_per_decade=freqs_per_decade,
            f_min_hz=0.002,
            f_max_hz=320.0,
            include_tipper=include_tipper,
            err_floor_offdiag_pct=err_offdiag_pct,
            err_floor_diag_pct=err_diag_pct,
            err_floor_tipper=err_tipper,
        )
        mesh_spec = m3d.build_3d_mt_mesh(data_3d, core_dx_m=core_dx_m, core_dy_m=core_dx_m)
        m3d.export_modem_3d_files(
            data_3d,
            mesh_spec,
            out_dir=modem_dir,
            origin_lat=batch["origin_lat"],
            origin_lon=batch["origin_lon"],
            initial_rho_ohmm=initial_rho_ohmm,
            cov_h=cov_h,
            cov_v=cov_v,
            target_rms=target_rms,
            max_iter=max(1, int(max_iter)),
        )
        n_max_it = max(1, int(max_iter))
        iter_seen = [0]

        def _nlcg_prog(msg_it: str) -> None:
            pct_it = 18 + int(54 * min(iter_seen[0], n_max_it) / n_max_it)
            iter_seen[0] += 1
            _emit(progress, status, pct_it, msg_it)

        _emit(progress, status, 18, f"Running iterative 3D NLCG inversion (max {n_max_it} iterations) ...")
        inv_res = m3d.run_modem_3d_inversion(
            data_3d,
            mesh_spec,
            out_dir=modem_dir,
            initial_rho_ohmm=initial_rho_ohmm,
            cov_h=cov_h,
            cov_v=cov_v,
            target_rms=target_rms,
            max_iter=n_max_it,
            progress_cb=_nlcg_prog,
        )
        rho_to_load = inv_res["inverted_rho_path"]
        summary_prefix = (
            f"3D NLCG Inversion complete: {inv_res['n_iterations']} iter "
            f"(RMS {inv_res['initial_rms']:.2f} → {inv_res['final_rms']:.2f}, "
            f"ρ={inv_res['rho_min_ohmm']:.1f}–{inv_res['rho_max_ohmm']:.1f} Ω·m)"
        )
    else:
        if modem_rho_file and str(modem_rho_file).strip() and Path(modem_rho_file).is_file():
            rho_to_load = Path(modem_rho_file)
        elif (modem_dir / "modem_inverted.rho").is_file():
            rho_to_load = modem_dir / "modem_inverted.rho"
        elif (modem_dir / "modem_model.rho").is_file():
            rho_to_load = modem_dir / "modem_model.rho"
        else:
            raise FileNotFoundError("Please select an existing .rho file to import.")
        summary_prefix = f"3D NLCG Inversion (Import) complete: loaded {rho_to_load.name}"

    # Always automatically clipped by Minimum Bounding Geometry ∩ Convex Hull ("both", buffer = 0.0 m)
    clip_mode = "both"
    _emit(progress, status, 75, "Clipping 3D volume (auto MBG ∩ Convex Hull) & exporting GeoTIFF depth-slice rasters ...")
    modem_3d = m3d.read_modem_rho(
        rho_to_load,
        station_df=station_df,
        origin_lat=batch["origin_lat"],
        origin_lon=batch["origin_lon"],
        max_depth_m=None,
        clip_mode=clip_mode,
        hull_buffer_m=0.0,
    )

    slice_depths = resolve_slice_depths(slice_depths_str, slice_interval_m, float(modem_3d["max_depth_m"]))
    preview_d = _preview_depths(slice_depths)

    fig_m = m3d.plot_3d_inversion_slices(modem_3d, slice_depths_m=preview_d, save_path=modem_dir / "modem_3d_slices.png")
    plt.close(fig_m)
    if export_html:
        m3d.plot_3d_inversion_html(modem_3d, save_html=modem_dir / "modem_3d_model.html", slice_depths_m=preview_d)
    if export_csv:
        m3d.export_3d_inversion_csv(modem_3d, modem_dir / "modem_3d_model.csv")

    build_stations_gpkg_layer(station_df, batch["origin_lat"], batch["origin_lon"], gpkg_path, z_exaggeration=z_exag)
    build_3d_clip_bounds_gpkg_layer(modem_3d, gpkg_path, z_exaggeration=z_exag)

    # Release any locked Windows GDAL handles if previous GeoTIFF slices from this folder are open in QGIS
    project = QgsProject.instance()
    tiff_dir_res = str(tiff_dir.resolve()).lower()
    to_remove = [
        lid for lid, lyr in project.mapLayers().items()
        if tiff_dir_res in str(lyr.source()).lower() and "modem_3d_slice" in str(lyr.source()).lower()
    ]
    if to_remove:
        project.removeMapLayers(to_remove)

    def _slice_prog_7(idx_s: int, total_s: int, d_m: float) -> None:
        pct_s = 80 + int(12 * (idx_s - 1) / max(total_s, 1))
        _emit(progress, status, pct_s, f"Exporting GeoTIFF depth slice [{idx_s}/{total_s}]: {d_m:.0f} m ...")

    slice_rasters = build_3d_slices_geotiff_layers(
        modem_3d,
        tiff_dir=tiff_dir,
        slice_depths_m=slice_depths,
        file_prefix="modem_3d_slice",
        hull_buffer_m=0.0,
        progress_cb=_slice_prog_7,
    )
    # Keep 3D voxel layer smooth and responsive in QGIS 3D Map View even for fine 100 m core grids
    _emit(progress, status, 94, "Building 3D NLCG voxel layer ...")
    max_xy = max(len(modem_3d["gx_m"]), len(modem_3d["gy_m"]))
    vox_stride = max(1, int(np.ceil(max_xy / 36.0)))
    build_3d_voxels_gpkg_layer(modem_3d, gpkg_path, stride_xy=vox_stride, stride_z=1, z_exaggeration=z_exag)

    _emit(progress, status, 97, "Loading 3D NLCG Inversion scene into QGIS ...")

    max_z_scaled = float(modem_3d["max_depth_m"]) * float(z_exag)
    mean_elev_scaled = float(station_df["elevation_m"].mean()) * float(z_exag)

    utm_crs = detect_utm_crs(batch["origin_lat"], batch["origin_lon"])
    load_scene_into_qgis_project(
        gpkg_path,
        utm_crs=utm_crs,
        group_name="MapMT - 3D NLCG Inversion",
        slice_tiff_paths=[(d, tif_p) for d, tif_p, _ in slice_rasters],
        include_lines=False,
        include_fences=False,
        include_1d_columns=False,
        include_voxels=True,
        include_bounds=True,
        auto_open_3d_view=open_3d_view,
        max_depth_m=max_z_scaled,
        mean_elev_m=mean_elev_scaled,
        iface=iface,
    )
    return f"{summary_prefix} | {len(slice_rasters)} GeoTIFF slices (.tif) -> {tiff_dir}"
