"""
Multi-station Magnetotelluric (MT) survey processing, mapping, 1D/2D inversion,
and 3D resistivity interpolation workflow.

Builds on `phoenix_mt_processing` and uses only NumPy, SciPy, Pandas, Matplotlib,
and Plotly (no SimPEG/pyGIMLi/pyproj/folium required).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import math
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrow
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import RBFInterpolator, griddata
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, Delaunay

from . import phoenix_mt_processing as pmt

R_EARTH_M = 6371000.0


# ---------------------------------------------------------------------------
# 0. Multi-Core Parallelization Helpers (Windows-safe spawn + single-thread BLAS)
# ---------------------------------------------------------------------------

def _resolve_n_jobs(n_jobs: int | None, n_tasks: int, reserve_cores: int = 2) -> int:
    """
    Determine a responsive worker count leaving `reserve_cores` CPU threads free.
      - `n_jobs=None` or `n_jobs=-1`: use `max(1, cpu_count - reserve_cores)` capped at `n_tasks`.
      - `n_jobs=1`: run sequentially (no process spawn overhead).
      - `n_jobs>1`: use `min(n_jobs, n_tasks)`.
    """
    if n_tasks <= 1:
        return 1
    cpu_total = os.cpu_count() or 4
    if n_jobs is None or n_jobs < 0:
        workers = max(1, cpu_total - reserve_cores)
    else:
        workers = max(1, int(n_jobs))
    return max(1, min(workers, n_tasks))


def _worker_init_single_thread_blas() -> None:
    """Pin BLAS/OpenMP threads to 1 per spawned worker process to prevent oversubscription."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    matplotlib.use("Agg")


def _is_running_in_qgis() -> bool:
    """Return True when loaded inside a QGIS process (prevents spawning qgis-bin.exe on Windows)."""
    if "qgis.core" in sys.modules or "qgis" in sys.modules:
        return True
    exe_name = Path(sys.executable).stem.lower()
    return "qgis" in exe_name


def _run_parallel_map(
    worker_fn: Any,
    items: list[Any],
    n_jobs: int | None = None,
    label: str = "task",
    thread_safe: bool = True,
) -> list[Any]:
    """
    Execute a top-level picklable `worker_fn(item)` across `items`.
    - Standalone Python: uses `ProcessPoolExecutor` across CPU cores.
    - Inside QGIS (`qgis-bin.exe` on Windows): uses `ThreadPoolExecutor` for thread-safe
      NumPy/SciPy numerical tasks (releasing the GIL) or sequential execution for Matplotlib
      tasks, avoiding spawning multiple QGIS desktop windows.
    """
    workers = _resolve_n_jobs(n_jobs, len(items))
    if workers <= 1:
        return [worker_fn(item) for item in items]
    if _is_running_in_qgis():
        if not thread_safe:
            return [worker_fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(worker_fn, items))
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init_single_thread_blas) as pool:
            return list(pool.map(worker_fn, items))
    except Exception as exc:
        print(f"[warn] Parallel {label} fallback to sequential ({exc})")
        return [worker_fn(item) for item in items]


# ---------------------------------------------------------------------------
# 1. Batch Processing of All Raw Stations
# ---------------------------------------------------------------------------

def latlon_to_local_xy(
    lats: np.ndarray | list[float],
    lons: np.ndarray | list[float],
    lat0: float | None = None,
    lon0: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Convert WGS84 (lat, lon) degrees to local tangent-plane (Easting, Northing) in meters."""
    lats_a = np.asarray(lats, dtype=np.float64)
    lons_a = np.asarray(lons, dtype=np.float64)
    if lat0 is None:
        lat0 = float(np.mean(lats_a))
    if lon0 is None:
        lon0 = float(np.mean(lons_a))
    cos_lat = math.cos(math.radians(lat0))
    x = np.radians(lons_a - lon0) * R_EARTH_M * cos_lat
    y = np.radians(lats_a - lat0) * R_EARTH_M
    return x, y, lat0, lon0


def local_xy_to_latlon(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    lat0: float,
    lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `latlon_to_local_xy`."""
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    cos_lat = math.cos(math.radians(lat0))
    lon = lon0 + np.degrees(x_a / (R_EARTH_M * cos_lat))
    lat = lat0 + np.degrees(y_a / R_EARTH_M)
    return lat, lon


def _worker_process_single_folder(args: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level worker: load, smooth, export EDIs, static shift, and strike for one folder."""
    (
        folder_str,
        raw_dir_str,
        out_dir_str,
        smooth_method,
        bandwidth_decades,
        hampel_window,
        hampel_sigma,
        min_coherence,
        static_shift_method,
        auto_rotate_to_strike,
        manual_rotation_deg,
        prefer_subfolder,
        export_all_subfolders_edi,
    ) = args
    folder = Path(folder_str)
    raw_path = Path(raw_dir_str)
    out_path = Path(out_dir_str)
    rel = folder.relative_to(raw_path)
    site_key = rel.parts[0]
    rel_tag = "_".join(rel.parts)
    is_preferred = prefer_subfolder.upper() in [p.upper() for p in rel.parts] or len(rel.parts) == 1

    try:
        snd_raw = pmt.load_phoenix_station(
            folder,
            apply_mpk_selection=True,
            drop_empty_mpk_frequencies=True,
        )
        snd_sm = pmt.smooth_mt_sounding(
            snd_raw,
            method=smooth_method,
            despike=True,
            hampel_window=hampel_window,
            hampel_sigma=hampel_sigma,
            bandwidth_decades=bandwidth_decades,
            min_coherence=min_coherence,
        )

        # Export raw & smoothed EDIs
        raw_edi = out_path / f"{snd_raw.station}_{rel_tag}_raw.edi"
        sm_edi = out_path / f"{snd_raw.station}_{rel_tag}_smoothed.edi"
        if export_all_subfolders_edi or is_preferred:
            pmt.write_edi(snd_raw, raw_edi)
            pmt.write_edi(snd_sm, sm_edi)

        # Static shift diagnosis & optional correction
        ss_diag = pmt.diagnose_static_shift(snd_sm, high_freq_min_hz=10.0)
        if static_shift_method and static_shift_method != "none":
            snd_ss, ss_applied = pmt.correct_static_shift(
                snd_sm,
                method=static_shift_method,
                high_freq_min_hz=10.0,
            )
        else:
            snd_ss = snd_sm
            ss_applied = {}

        # Phase tensor strike & dimensionality
        strike_info = pmt.estimate_strike(
            snd_ss,
            beta_3d_threshold=3.0,
            ellipticity_1d_threshold=0.1,
        )
        if manual_rotation_deg is not None:
            rot_angle = float(manual_rotation_deg)
            snd_final = pmt.rotate_mt_sounding(snd_ss, rot_angle)
        elif auto_rotate_to_strike and strike_info.get("recommended_strike_deg") is not None:
            rot_angle = float(strike_info["recommended_strike_deg"])
            snd_final = pmt.rotate_mt_sounding(snd_ss, rot_angle)
        else:
            rot_angle = 0.0
            snd_final = snd_ss

        return {
            "site_key": site_key,
            "station": snd_raw.station,
            "folder": str(folder),
            "rel_path": str(rel),
            "is_preferred": is_preferred,
            "latitude": float(snd_raw.latitude),
            "longitude": float(snd_raw.longitude),
            "elevation_m": float(snd_raw.elevation),
            "n_freq": int(len(snd_raw.frequency)),
            "f_min_hz": float(np.min(snd_raw.frequency)),
            "f_max_hz": float(np.max(snd_raw.frequency)),
            "ss_severity": str(ss_diag.get("severity", "unknown")),
            "ss_ratio": float(ss_diag.get("hf_rho_ratio_xy_yx", np.nan)),
            "strike_deg": float(strike_info.get("recommended_strike_deg", np.nan)),
            "strike_std_deg": float(strike_info.get("strike_std_deg", np.nan)),
            "pct_1d": float(strike_info.get("pct_1d", np.nan)),
            "pct_2d": float(strike_info.get("pct_2d", np.nan)),
            "pct_3d": float(strike_info.get("pct_3d", np.nan)),
            "rotation_deg": rot_angle,
            "raw_edi": str(raw_edi),
            "smoothed_edi": str(sm_edi),
            "raw_sounding": snd_raw,
            "smoothed_sounding": snd_sm,
            "ss_corrected_sounding": snd_ss,
            "ss_applied": ss_applied,
            "final_sounding": snd_final,
            "ss_diag": ss_diag,
            "strike_info": strike_info,
            "status": "ok",
        }
    except Exception as exc:
        print(f"[error] {rel}: {exc}")
        return {
            "site_key": site_key,
            "station": site_key,
            "folder": str(folder),
            "rel_path": str(rel),
            "status": f"error: {exc}",
        }


def process_all_raw_stations(
    raw_dir: str | Path,
    out_dir: str | Path,
    smooth_method: str = "loess",
    bandwidth_decades: float = 0.65,
    hampel_window: int = 2,
    hampel_sigma: float = 2.5,
    min_coherence: float = 0.0,
    static_shift_method: str = "geometric_mean",
    auto_rotate_to_strike: bool = False,
    manual_rotation_deg: float | None = None,
    prefer_subfolder: str = "DATA",
    export_all_subfolders_edi: bool = True,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """
    Scan `raw_dir` recursively for Phoenix `.MTH`/`.MTL` folders, process all of them
    in parallel (`n_jobs`, leaving 2 CPU threads free by default), export `*_raw.edi`
    and `*_smoothed.edi` to `out_dir`, and return a deduplicated dictionary of unique
    stations (preferring `DATA` over `TES` when both exist).
    """
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    acq_dirs = sorted({
        p.parent for ext in ("*.MTH", "*.MTL") for p in raw_path.rglob(ext)
    })
    if not acq_dirs:
        raise FileNotFoundError(f"No .MTH/.MTL acquisition folders found in {raw_path}")

    tasks = [
        (
            str(folder),
            str(raw_path),
            str(out_path),
            smooth_method,
            bandwidth_decades,
            hampel_window,
            hampel_sigma,
            min_coherence,
            static_shift_method,
            auto_rotate_to_strike,
            manual_rotation_deg,
            prefer_subfolder,
            export_all_subfolders_edi,
        )
        for folder in acq_dirs
    ]
    all_exports = _run_parallel_map(_worker_process_single_folder, tasks, n_jobs=n_jobs, label="station processing")

    unique_records: dict[str, dict[str, Any]] = {}
    for rec in all_exports:
        if rec.get("status") != "ok":
            continue
        site_key = rec["site_key"]
        is_preferred = rec["is_preferred"]
        # Deduplicate: keep preferred subfolder (e.g. DATA over TES)
        if site_key not in unique_records:
            unique_records[site_key] = rec
        elif is_preferred and not unique_records[site_key]["is_preferred"]:
            unique_records[site_key] = rec

    # Compute local metric coordinates (Easting/Northing) around centroid of unique stations
    sorted_keys = sorted(unique_records.keys())
    lats = [unique_records[k]["latitude"] for k in sorted_keys]
    lons = [unique_records[k]["longitude"] for k in sorted_keys]
    xs, ys, lat0, lon0 = latlon_to_local_xy(lats, lons)

    summary_rows = []
    for k, x_m, y_m in zip(sorted_keys, xs, ys):
        r = unique_records[k]
        r["x_m"] = float(x_m)
        r["y_m"] = float(y_m)
        summary_rows.append({
            "site_key": r["site_key"],
            "station": r["station"],
            "rel_path": r["rel_path"],
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "elevation_m": r["elevation_m"],
            "x_m": r["x_m"],
            "y_m": r["y_m"],
            "n_freq": r["n_freq"],
            "f_min_hz": r["f_min_hz"],
            "f_max_hz": r["f_max_hz"],
            "ss_severity": r["ss_severity"],
            "ss_ratio": r["ss_ratio"],
            "strike_deg": r["strike_deg"],
            "rotation_deg": r["rotation_deg"],
            "pct_1d": r["pct_1d"],
            "pct_2d": r["pct_2d"],
            "pct_3d": r["pct_3d"],
            "smoothed_edi": r["smoothed_edi"],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_path / "station_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    return {
        "stations": unique_records,
        "all_exports": all_exports,
        "summary_df": summary_df,
        "summary_csv": str(summary_csv),
        "origin_lat": lat0,
        "origin_lon": lon0,
    }


def load_stations_from_edi_dir(
    edi_dir: str | Path,
    static_shift_method: str = "geometric_mean",
    auto_rotate_to_strike: bool = False,
    manual_rotation_deg: float | None = None,
    prefer_subfolder: str = "DATA",
) -> dict[str, Any]:
    """
    Reload a processed `output/edi/` folder (or any folder of `.edi` files) into the same
    `batch` dictionary returned by `process_all_raw_stations()`, enabling individual
    Processing Toolbox steps (QC, Line Detection, 1D/2D/3D, ModEM) to run standalone.
    """
    edi_path = Path(edi_dir)
    all_edis = sorted({p.resolve() for ext in ("*.edi", "*.EDI") for p in edi_path.glob(ext)})
    if not all_edis:
        raise FileNotFoundError(f"No .edi files found in {edi_path}")

    sm_edis = [p for p in all_edis if p.stem.lower().endswith("_smoothed")]
    target_edis = sm_edis if sm_edis else [p for p in all_edis if not p.stem.lower().endswith("_raw")]
    if not target_edis:
        target_edis = all_edis

    unique_records: dict[str, dict[str, Any]] = {}
    for sm_file in target_edis:
        stem = sm_file.stem
        base_stem = stem[:-9] if stem.lower().endswith("_smoothed") else stem
        raw_candidate = sm_file.with_name(f"{base_stem}_raw.edi")

        snd_sm = pmt.read_edi_native(sm_file)
        snd_raw = pmt.read_edi_native(raw_candidate) if raw_candidate.exists() else snd_sm

        # Recover site_key & preference identically to process_all_raw_stations: "<STATION>_<SITE_KEY>[_<SUB>...]"
        prefix = f"{snd_sm.station}_"
        if base_stem.startswith(prefix) and len(base_stem) > len(prefix):
            rel_tag = base_stem[len(prefix):]
            rel_parts = rel_tag.split("_")
            site_key = rel_parts[0]
            is_preferred = (len(rel_parts) == 1) or (
                prefer_subfolder.upper() in [p.upper() for p in rel_parts[1:]]
            )
        else:
            site_key = base_stem
            is_preferred = True

        ss_diag = pmt.diagnose_static_shift(snd_sm, high_freq_min_hz=10.0)
        if static_shift_method and static_shift_method != "none":
            snd_ss, ss_applied = pmt.correct_static_shift(snd_sm, method=static_shift_method, high_freq_min_hz=10.0)
        else:
            snd_ss, ss_applied = snd_sm, {}

        strike_info = pmt.estimate_strike(snd_ss, beta_3d_threshold=3.0, ellipticity_1d_threshold=0.1)
        if manual_rotation_deg is not None:
            rot_angle = float(manual_rotation_deg)
            snd_final = pmt.rotate_mt_sounding(snd_ss, rot_angle)
        elif auto_rotate_to_strike and strike_info.get("recommended_strike_deg") is not None:
            rot_angle = float(strike_info["recommended_strike_deg"])
            snd_final = pmt.rotate_mt_sounding(snd_ss, rot_angle)
        else:
            rot_angle = 0.0
            snd_final = snd_ss

        rec = {
            "site_key": site_key,
            "station": snd_sm.station,
            "folder": str(edi_path),
            "rel_path": sm_file.name,
            "is_preferred": is_preferred,
            "latitude": float(snd_sm.latitude),
            "longitude": float(snd_sm.longitude),
            "elevation_m": float(snd_sm.elevation),
            "n_freq": int(len(snd_sm.frequency)),
            "f_min_hz": float(np.min(snd_sm.frequency)),
            "f_max_hz": float(np.max(snd_sm.frequency)),
            "ss_severity": str(ss_diag.get("severity", "unknown")),
            "ss_ratio": float(ss_diag.get("hf_rho_ratio_xy_yx", np.nan)),
            "strike_deg": float(strike_info.get("recommended_strike_deg", np.nan)),
            "strike_std_deg": float(strike_info.get("strike_std_deg", np.nan)),
            "pct_1d": float(strike_info.get("pct_1d", np.nan)),
            "pct_2d": float(strike_info.get("pct_2d", np.nan)),
            "pct_3d": float(strike_info.get("pct_3d", np.nan)),
            "rotation_deg": rot_angle,
            "raw_edi": str(raw_candidate if raw_candidate.exists() else sm_file),
            "smoothed_edi": str(sm_file),
            "raw_sounding": snd_raw,
            "smoothed_sounding": snd_sm,
            "ss_corrected_sounding": snd_ss,
            "ss_applied": ss_applied,
            "final_sounding": snd_final,
            "ss_diag": ss_diag,
            "strike_info": strike_info,
            "status": "ok",
        }
        if site_key not in unique_records:
            unique_records[site_key] = rec
        elif is_preferred and not unique_records[site_key]["is_preferred"]:
            unique_records[site_key] = rec

    sorted_keys = sorted(unique_records.keys())
    lats = [unique_records[k]["latitude"] for k in sorted_keys]
    lons = [unique_records[k]["longitude"] for k in sorted_keys]
    xs, ys, lat0, lon0 = latlon_to_local_xy(lats, lons)

    summary_rows = []
    for k, x_m, y_m in zip(sorted_keys, xs, ys):
        r = unique_records[k]
        r["x_m"] = float(x_m)
        r["y_m"] = float(y_m)
        summary_rows.append({
            "site_key": r["site_key"],
            "station": r["station"],
            "rel_path": r["rel_path"],
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "elevation_m": r["elevation_m"],
            "x_m": r["x_m"],
            "y_m": r["y_m"],
            "n_freq": r["n_freq"],
            "f_min_hz": r["f_min_hz"],
            "f_max_hz": r["f_max_hz"],
            "ss_severity": r["ss_severity"],
            "ss_ratio": r["ss_ratio"],
            "strike_deg": r["strike_deg"],
            "rotation_deg": r["rotation_deg"],
            "pct_1d": r["pct_1d"],
            "pct_2d": r["pct_2d"],
            "pct_3d": r["pct_3d"],
            "smoothed_edi": r["smoothed_edi"],
        })

    summary_df = pd.DataFrame(summary_rows)
    return {
        "stations": unique_records,
        "all_exports": list(unique_records.values()),
        "summary_df": summary_df,
        "summary_csv": "",
        "origin_lat": lat0,
        "origin_lon": lon0,
    }


def _worker_export_station_qc(args: tuple[Any, ...]) -> tuple[int, int, int]:
    """Top-level worker: render & save the 3 QC PNG plots for one station using Agg backend."""
    matplotlib.use("Agg")
    site_key, rec, comp_str, pt_str, ss_str = args
    comp_path, pt_path, ss_path = Path(comp_str), Path(pt_str), Path(ss_str)

    fig_c = pmt.plot_mt_comparison(
        rec["raw_sounding"],
        rec["smoothed_sounding"],
        save_path=comp_path / f"{site_key}_comparison.png",
    )
    plt.close(fig_c)

    fig_pt = pmt.plot_phase_tensor(
        rec["ss_corrected_sounding"],
        strike_info=rec["strike_info"],
        save_path=pt_path / f"{site_key}_phase_tensor.png",
    )
    plt.close(fig_pt)

    ss_info = dict(rec["ss_diag"])
    if rec.get("ss_applied"):
        ss_info.update(rec["ss_applied"])
    fig_ss = pmt.plot_static_shift(
        rec["smoothed_sounding"],
        rec["ss_corrected_sounding"],
        info=ss_info,
        save_path=ss_path / f"{site_key}_static_shift.png",
    )
    plt.close(fig_ss)
    return 1, 1, 1


def export_station_qc_plots(
    stations: dict[str, dict[str, Any]],
    comparison_dir: str | Path,
    phase_tensor_dir: str | Path,
    static_shift_dir: str | Path,
    n_jobs: int | None = None,
) -> dict[str, int]:
    """
    Generate and save QC plots for ALL unique stations in parallel into separate folders:
      - `comparison_dir`: observed vs. smoothed apparent resistivity, phase, coherence
      - `phase_tensor_dir`: phase tensor skew, ellipticity, strike & dimensionality
      - `static_shift_dir`: before vs. after static-shift correction
    """
    comp_path = Path(comparison_dir)
    pt_path = Path(phase_tensor_dir)
    ss_path = Path(static_shift_dir)
    for p in (comp_path, pt_path, ss_path):
        p.mkdir(parents=True, exist_ok=True)

    tasks = [
        (site_key, stations[site_key], str(comp_path), str(pt_path), str(ss_path))
        for site_key in sorted(stations.keys())
    ]
    results = _run_parallel_map(
        _worker_export_station_qc, tasks, n_jobs=n_jobs, label="QC plotting", thread_safe=False
    )
    return {
        "comparison": sum(r[0] for r in results),
        "phase_tensor": sum(r[1] for r in results),
        "static_shift": sum(r[2] for r in results),
    }


# ---------------------------------------------------------------------------
# 2. Station Location Map (Static PNG + Interactive Plotly HTML)
# ---------------------------------------------------------------------------

def plot_station_map(
    station_df: pd.DataFrame,
    lines: list[dict[str, Any]] | None = None,
    save_png: str | Path | None = None,
    save_html: str | Path | None = None,
    title: str = "MT Observation Station Map",
) -> plt.Figure:
    """
    Plot all MT observation points with station number labels, elevation color scale,
    optional detected profile lines, north arrow, and metric scale bar.
    """
    fig, ax = plt.subplots(figsize=(10.5, 8.2))

    # Draw detected profile lines underneath points
    line_palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    if lines:
        for idx, line in enumerate(lines):
            c = line_palette[idx % len(line_palette)]
            ldf = line["stations_df"]
            ax.plot(
                ldf["longitude"].to_numpy(dtype=np.float64),
                ldf["latitude"].to_numpy(dtype=np.float64),
                "-", lw=2.6, alpha=0.8, color=c, zorder=2,
                label=f"{line['line_id']} (n={line['n_stations']}, az={line['azimuth_deg']:.1f}°)",
            )

    sc = ax.scatter(
        station_df["longitude"].to_numpy(dtype=np.float64),
        station_df["latitude"].to_numpy(dtype=np.float64),
        c=station_df["elevation_m"].to_numpy(dtype=np.float64),
        cmap="terrain",
        s=150,
        marker="^",
        edgecolors="black",
        linewidths=1.0,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Elevation (m)")

    # Label every station with its site_key (e.g. MTBB-01)
    for _, row in station_df.iterrows():
        ax.annotate(
            str(row["site_key"]),
            xy=(row["longitude"], row["latitude"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="gray", alpha=0.85, lw=0.6),
            zorder=5,
        )

    # Approximate 1 km scale bar
    lat_mean = float(station_df["latitude"].mean())
    deg_per_km_lon = 1000.0 / (R_EARTH_M * math.cos(math.radians(lat_mean))) * (180.0 / math.pi)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    pad_x = (x1 - x0) * 0.08
    pad_y = (y1 - y0) * 0.08
    ax.set_xlim(x0 - pad_x, x1 + pad_x)
    ax.set_ylim(y0 - pad_y, y1 + pad_y)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    bar_x = x0 + 0.05 * (x1 - x0)
    bar_y = y0 + 0.05 * (y1 - y0)
    ax.plot([bar_x, bar_x + deg_per_km_lon], [bar_y, bar_y], color="black", lw=3.0, zorder=6)
    ax.text(bar_x + 0.5 * deg_per_km_lon, bar_y + 0.015 * (y1 - y0), "1 km",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

    # North arrow
    na_x = x1 - 0.07 * (x1 - x0)
    na_y = y1 - 0.14 * (y1 - y0)
    ax.add_patch(FancyArrow(na_x, na_y, 0.0, 0.065 * (y1 - y0),
                            width=0.008 * (x1 - x0), head_width=0.025 * (x1 - x0),
                            head_length=0.022 * (y1 - y0), color="black", zorder=6))
    ax.text(na_x, na_y + 0.095 * (y1 - y0), "N", ha="center", va="bottom",
            fontsize=11, fontweight="bold")

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_aspect(1.0 / math.cos(math.radians(lat_mean)))
    ax.grid(True, ls="--", alpha=0.4)
    if lines:
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()

    if save_png is not None:
        fig.savefig(Path(save_png), dpi=200, bbox_inches="tight")

    # Interactive HTML map via Plotly (works offline with no tile server required)
    if save_html is not None:
        try:
            import plotly.graph_objects as go

            pfig = go.Figure()
            if lines:
                for idx, line in enumerate(lines):
                    c = line_palette[idx % len(line_palette)]
                    ldf = line["stations_df"]
                    pfig.add_trace(go.Scatter(
                        x=ldf["longitude"],
                        y=ldf["latitude"],
                        mode="lines",
                        line=dict(color=c, width=3),
                        name=f"{line['line_id']} (n={line['n_stations']}, az={line['azimuth_deg']:.1f}°)",
                    ))

            hover = [
                (
                    f"<b>{r['site_key']}</b> ({r['station']})<br>"
                    f"Lat: {r['latitude']:.6f}° | Lon: {r['longitude']:.6f}°<br>"
                    f"Elev: {r['elevation_m']:.1f} m<br>"
                    f"Freqs: {r['n_freq']} ({r['f_min_hz']:.4f}–{r['f_max_hz']:.1f} Hz)<br>"
                    f"Strike: {r['strike_deg']:.1f}° | 1D/2D/3D: {r['pct_1d']:.0f}/{r['pct_2d']:.0f}/{r['pct_3d']:.0f}%"
                )
                for _, r in station_df.iterrows()
            ]
            pfig.add_trace(go.Scatter(
                x=station_df["longitude"],
                y=station_df["latitude"],
                mode="markers+text",
                text=station_df["site_key"],
                textposition="top center",
                textfont=dict(size=11, color="black"),
                marker=dict(
                    size=14,
                    symbol="triangle-up",
                    color=station_df["elevation_m"],
                    colorscale="Earth",
                    showscale=True,
                    colorbar=dict(title="Elevation (m)"),
                    line=dict(color="black", width=1),
                ),
                hovertext=hover,
                hoverinfo="text",
                name="MT Stations",
            ))
            pfig.update_layout(
                title=title,
                xaxis_title="Longitude (°E)",
                yaxis_title="Latitude (°N)",
                yaxis=dict(scaleanchor="x", scaleratio=1.0 / math.cos(math.radians(lat_mean))),
                template="plotly_white",
                width=1000,
                height=780,
                legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.85)"),
            )
            pfig.write_html(str(save_html), include_plotlyjs="cdn")
        except Exception as exc:
            print(f"[warn] Could not write interactive HTML map: {exc}")

    return fig


# ---------------------------------------------------------------------------
# 3. 1D Inverse Modelling for All Stations
# ---------------------------------------------------------------------------

def compute_survey_aperture_m(station_df: pd.DataFrame) -> float:
    """Return horizontal diagonal aperture (m) of the station array."""
    sx = station_df["x_m"].to_numpy(dtype=np.float64)
    sy = station_df["y_m"].to_numpy(dtype=np.float64)
    if len(sx) < 2:
        return 0.0
    dx = float(np.ptp(sx))
    dy = float(np.ptp(sy))
    return float(math.hypot(dx, dy))


def _worker_invert_1d_station(args: tuple[Any, ...]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Top-level worker: run 1D Occam inversion (+ optional PNG plot) for one station."""
    (
        site_key,
        rec,
        out_dir_str,
        mode,
        n_layers,
        z_min_m,
        z_max_m,
        max_iter,
        target_rms,
        error_floor_pct,
        save_individual_plots,
        depth_mode,
        depth_factor,
        aperture_m,
        aperture_factor,
        max_depth_cap_m,
        f_min_depth_hz,
        min_depth_coherence,
    ) = args
    inv = pmt.invert_mt_1d(
        rec["final_sounding"],
        mode=mode,
        n_layers=n_layers,
        z_min_m=z_min_m,
        z_max_m=z_max_m,
        max_iter=max_iter,
        target_rms=target_rms,
        error_floor_pct=error_floor_pct,
        depth_mode=depth_mode,
        depth_factor=depth_factor,
        aperture_m=aperture_m,
        aperture_factor=aperture_factor,
        max_depth_cap_m=max_depth_cap_m,
        f_min_depth_hz=f_min_depth_hz,
        min_depth_coherence=min_depth_coherence,
    )
    inv["site_key"] = site_key
    inv["latitude"] = rec["latitude"]
    inv["longitude"] = rec["longitude"]
    inv["elevation_m"] = rec["elevation_m"]
    inv["x_m"] = rec["x_m"]
    inv["y_m"] = rec["y_m"]

    res = inv["resistivities_ohmm"]
    sd_info = inv.get("skin_depth_info", {})
    z_used_m = float(inv.get("z_max_m", inv["interfaces_m"][-1]))
    row = {
        "site_key": site_key,
        "station": rec["station"],
        "mode": mode,
        "rms": inv["rms"],
        "mu_used": inv["mu_used"],
        "n_layers": n_layers,
        "z_max_m": z_used_m,
        "raw_skin_depth_m": float(sd_info.get("raw_skin_depth_m", np.nan)),
        "bostick_skin_depth_m": float(sd_info.get("bostick_depth_m", np.nan)),
        "depth_limit_reason": str(sd_info.get("limit_reason", "")),
        "rho_min_ohmm": float(np.min(res)),
        "rho_median_ohmm": float(np.median(res)),
        "rho_max_ohmm": float(np.max(res)),
        "bostick_max_depth_m": float(np.nanmax(inv["bostick_depth_m"])),
    }

    if save_individual_plots and out_dir_str is not None:
        matplotlib.use("Agg")
        fig = pmt.plot_1d_inversion(
            inv,
            max_depth_m=z_used_m,
            save_path=Path(out_dir_str) / f"{site_key}_1d_inversion.png",
        )
        plt.close(fig)

    return site_key, inv, row


def run_1d_inversion_all_stations(
    stations: dict[str, dict[str, Any]],
    out_dir: str | Path | None = None,
    mode: str = "det",
    n_layers: int = 24,
    z_min_m: float = 15.0,
    z_max_m: float | None = None,
    max_iter: int = 12,
    target_rms: float = 1.0,
    error_floor_pct: float = 5.0,
    save_individual_plots: bool = False,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    use_aperture_cap: bool = True,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    f_min_depth_hz: float | None = None,
    min_depth_coherence: float = 0.0,
    n_jobs: int | None = None,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """
    Run smooth 1D Occam inversion (`pmt.invert_mt_1d`) on every station in parallel
    (`n_jobs`, leaving 2 CPU threads free by default).
    When `z_max_m=None`, limits each station's depth using the EM skin-depth equation
    (optionally capped by the survey array diagonal aperture when `use_aperture_cap=True`).
    """
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    aperture_m = None
    if use_aperture_cap and len(stations) >= 2:
        xs = np.array([r["x_m"] for r in stations.values()], dtype=np.float64)
        ys = np.array([r["y_m"] for r in stations.values()], dtype=np.float64)
        aperture_m = float(math.hypot(float(np.ptp(xs)), float(np.ptp(ys))))

    tasks = [
        (
            site_key,
            stations[site_key],
            str(out_path) if out_path is not None else None,
            mode,
            n_layers,
            z_min_m,
            z_max_m,
            max_iter,
            target_rms,
            error_floor_pct,
            save_individual_plots,
            depth_mode,
            depth_factor,
            aperture_m,
            aperture_factor,
            max_depth_cap_m,
            f_min_depth_hz,
            min_depth_coherence,
        )
        for site_key in sorted(stations.keys())
    ]
    results = _run_parallel_map(
        _worker_invert_1d_station,
        tasks,
        n_jobs=n_jobs,
        label="1D inversion",
        thread_safe=not save_individual_plots,
    )

    inv_results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    for site_key, inv, row in results:
        inv_results[site_key] = inv
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if out_path is not None:
        summary_df.to_csv(out_path / "1d_inversion_summary.csv", index=False, encoding="utf-8")

    return inv_results, summary_df


def plot_all_1d_inversions(
    inv_results: dict[str, dict[str, Any]],
    max_depth_km: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a compact multi-panel grid of 1D resistivity-depth models for all stations."""
    keys = sorted(inv_results.keys())
    n = len(keys)
    ncols = min(5, max(1, n))
    nrows = math.ceil(n / ncols)

    if max_depth_km is None:
        max_z_list = [float(inv_results[k].get("z_max_m", inv_results[k]["interfaces_m"][-1])) for k in keys]
        max_depth_km = max(max_z_list) / 1000.0 if max_z_list else 10.0

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.6 * nrows), sharey=True, sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, k in zip(axes_flat, keys):
        inv = inv_results[k]
        depths_top = inv["depths_top_m"]
        interfaces = inv["interfaces_m"]
        res = inv["resistivities_ohmm"]
        max_z = max_depth_km * 1000.0

        step_z, step_r = [], []
        for j in range(len(res)):
            zt = depths_top[j]
            zb = interfaces[j] if j < len(res) - 1 else max_z
            step_z.extend([zt, zb])
            step_r.extend([res[j], res[j]])

        ax.plot(step_r, np.asarray(step_z) / 1000.0, "-", lw=2.2, color="#08519c", label="Occam 1D")
        ax.plot(
            inv["bostick_rho_ohmm"], np.asarray(inv["bostick_depth_m"]) / 1000.0,
            "o", ms=2.5, alpha=0.55, color="#2ca02c", label="Bostick",
        )
        ax.set_xscale("log")
        ax.set_xlim(0.5, 5000.0)
        ax.set_ylim(max_depth_km, 0.0)
        ax.set_title(f"{k}\nRMS={inv['rms']:.2f} | z≤{float(interfaces[-1])/1000.0:.1f} km", fontsize=9.0, fontweight="bold")
        ax.grid(True, which="both", ls="--", alpha=0.35)
        if ax == axes_flat[0]:
            ax.legend(fontsize=7, loc="lower left")

    for ax in axes_flat[n:]:
        ax.axis("off")

    for r in range(nrows):
        axes_flat[r * ncols].set_ylabel("Depth (km)")
    for c in range(ncols):
        last_idx = (nrows - 1) * ncols + c
        if last_idx < n:
            axes_flat[last_idx].set_xlabel(r"$\rho$ ($\Omega\cdot$m)")

    fig.suptitle("1D Smooth Occam Inversion — All MT Stations", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 4. Automatic Line Detection & 2D Laterally Constrained Occam Inversion
# ---------------------------------------------------------------------------

def _estimate_dominant_azimuth(x: np.ndarray, y: np.ndarray) -> float:
    """
    Estimate dominant profile orientation (degrees clockwise from North, in [0, 180))
    from nearest-neighbor pairwise vectors using a circular Gaussian KDE mode over
    axial bearings (mod 180 deg). Using the KDE mode is robust against cross-line
    and outlier station pairs that bias a simple circular mean.
    """
    n = len(x)
    if n < 2:
        return 0.0

    angles = []
    weights = []
    for i in range(n):
        dists = np.hypot(x - x[i], y - y[i])
        dists[i] = np.inf
        # Up to 3 nearest neighbors per station
        nn_idx = np.argsort(dists)[:3]
        for j in nn_idx:
            d = float(dists[j])
            if not np.isfinite(d) or d < 1.0:
                continue
            angles.append(math.degrees(math.atan2(x[j] - x[i], y[j] - y[i])) % 180.0)
            weights.append(1.0 / (d + 150.0))

    if not angles:
        return 0.0

    ang_arr = np.asarray(angles, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    grid = np.linspace(0.0, 180.0, 360, endpoint=False)
    sigma_deg = 8.0

    # Axial distance mod 180 deg (circular wrap)
    diff = np.abs(grid[:, None] - ang_arr[None, :])
    diff = np.minimum(diff, 180.0 - diff)
    density = np.sum(w_arr[None, :] * np.exp(-0.5 * (diff / sigma_deg) ** 2), axis=1)
    return float(grid[int(np.argmax(density))])


def _build_line_record(sub_df: pd.DataFrame, line_num: int, fallback_az: float) -> dict[str, Any]:
    """Order stations along their own best-fit PCA profile axis and compute cumulative piecewise `dist_m`."""
    sub = sub_df.copy()
    if len(sub) >= 2:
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
        sub = sub.sort_values("along_m").reset_index(drop=True)
        # Strictly monotonic cumulative station-to-station distance (handles river/road bends & far stations cleanly)
        sx_ord = sub["x_m"].to_numpy(dtype=np.float64)
        sy_ord = sub["y_m"].to_numpy(dtype=np.float64)
        seg_d = np.hypot(np.diff(sx_ord), np.diff(sy_ord))
        sub["dist_m"] = np.concatenate([[0.0], np.cumsum(seg_d)])
        cross_rms = float(np.sqrt(np.mean((sub["cross_m"] - sub["cross_m"].mean()) ** 2)))
    else:
        fit_az = fallback_az
        sub["dist_m"] = 0.0
        cross_rms = 0.0

    return {
        "line_id": f"Line-{line_num}",
        "n_stations": int(len(sub)),
        "station_keys": sub["site_key"].tolist(),
        "stations_df": sub,
        "azimuth_deg": float(fit_az),
        "length_m": float(sub["dist_m"].max()) if len(sub) else 0.0,
        "cross_rms_m": cross_rms,
        "mean_cross_m": float(sub["cross_m"].mean()) if "cross_m" in sub else 0.0,
    }


def detect_mt_lines(
    station_df: pd.DataFrame,
    azimuth_deg: float | None = None,
    cross_line_gap_m: float = 220.0,
    max_line_width_m: float = 500.0,
    min_stations: int = 2,
    force_single_line: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """
    Automatically group aligned MT stations into parallel profile lines (bend- & gap-tolerant).

    Fixes bent / crooked traverses and lines where one observation point is far from others:
      1. If `force_single_line=True` OR global PCA shows all stations form a single elongated
         traverse (`eig_major / eig_minor >= 10` and `cross_std <= max(max_line_width_m, 0.14 * span)`),
         all stations are connected as ONE continuous profile line (even across long gaps or bends).
      2. For multi-line grids, estimates dominant azimuth, clusters by `cross_m`, then MERGES
         adjacent clusters that are end-to-end sequential (non-overlapping in `along_m`) rather
         than genuinely parallel side-by-side lines, and absorbs far end-of-line orphan stations.
      3. Computes cumulative station-to-station `dist_m` so 2D LCI fences connect continuously
         through every station coordinate without gaps.
    """
    n_pts = len(station_df)
    if n_pts < 2:
        return [], float(azimuth_deg or 0.0)

    x = station_df["x_m"].to_numpy(dtype=np.float64)
    y = station_df["y_m"].to_numpy(dtype=np.float64)

    # Global PCA principal axis check for single-line traverses
    cx_all = x - float(np.mean(x))
    cy_all = y - float(np.mean(y))
    eigvals_all, eigvecs_all = np.linalg.eigh(np.cov(np.vstack([cx_all, cy_all])))
    eig_min = max(float(eigvals_all[0]), 1e-6)
    eig_max = max(float(eigvals_all[1]), 1e-6)
    v_pca = eigvecs_all[:, 1]
    pca_az = math.degrees(math.atan2(float(v_pca[0]), float(v_pca[1]))) % 180.0

    pca_rad = math.radians(pca_az)
    pca_along = x * math.sin(pca_rad) + y * math.cos(pca_rad)
    pca_cross = x * math.cos(pca_rad) - y * math.sin(pca_rad)
    along_span = max(float(np.ptp(pca_along)), 1.0)
    cross_std = float(np.std(pca_cross))

    is_single_traverse = force_single_line or (
        (eig_max / eig_min >= 10.0) and (cross_std <= max(float(max_line_width_m) * 0.9, 0.14 * along_span))
    )
    if is_single_traverse:
        used_az = float(azimuth_deg if azimuth_deg is not None else pca_az)
        rec = _build_line_record(station_df, 1, used_az)
        return ([rec] if rec["n_stations"] >= min_stations else []), float(rec["azimuth_deg"])

    if azimuth_deg is None:
        azimuth_deg = _estimate_dominant_azimuth(x, y)
    az_rad = math.radians(azimuth_deg)
    ux, uy = math.sin(az_rad), math.cos(az_rad)
    vx, vy = math.cos(az_rad), -math.sin(az_rad)

    df = station_df.copy()
    df["along_m"] = x * ux + y * uy
    df["cross_m"] = x * vx + y * vy
    df = df.sort_values("cross_m").reset_index(drop=True)

    clusters: list[list[int]] = [[0]]
    for i in range(1, len(df)):
        prev_cross = float(df.loc[clusters[-1][-1], "cross_m"])
        start_cross = float(df.loc[clusters[-1][0], "cross_m"])
        curr_cross = float(df.loc[i, "cross_m"])
        if (curr_cross - prev_cross) <= cross_line_gap_m and (curr_cross - start_cross) <= max_line_width_m:
            clusters[-1].append(i)
        else:
            clusters.append([i])

    # Merge adjacent cross-line clusters that are sequential end-to-end continuations (not parallel lines!)
    bend_tol = max(float(cross_line_gap_m) * 2.5, float(max_line_width_m) * 1.35, 0.35 * along_span)
    merged = True
    while merged and len(clusters) > 1:
        merged = False
        for ci in range(len(clusters) - 1):
            c1, c2 = clusters[ci], clusters[ci + 1]
            a1 = df.loc[c1, "along_m"].to_numpy(dtype=np.float64)
            a2 = df.loc[c2, "along_m"].to_numpy(dtype=np.float64)
            c1_cross = df.loc[c1, "cross_m"].to_numpy(dtype=np.float64)
            c2_cross = df.loc[c2, "cross_m"].to_numpy(dtype=np.float64)

            # Along-line overlap check: parallel lines overlap side-by-side; bent single lines are end-to-end
            ov_lo = max(float(a1.min()), float(a2.min()))
            ov_hi = min(float(a1.max()), float(a2.max()))
            overlap = max(0.0, ov_hi - ov_lo)
            min_len = max(min(float(np.ptp(a1)), float(np.ptp(a2))), 1.0)
            cross_sep = abs(float(np.mean(c2_cross)) - float(np.mean(c1_cross)))

            if overlap < 0.22 * min_len and cross_sep <= bend_tol:
                clusters[ci] = c1 + c2
                del clusters[ci + 1]
                merged = True
                break

    # Absorb isolated 1-station far-point clusters onto the best collinear multi-station line
    multi_clusters = [c for c in clusters if len(c) >= 2]
    single_clusters = [c for c in clusters if len(c) == 1]
    if multi_clusters and single_clusters:
        # When there is only 1 survey line in the dataset, allow wider bend/offset tolerance so far stations aren't dropped
        orphan_tol = (
            max(float(max_line_width_m) * 2.5, float(cross_line_gap_m) * 4.0, 0.45 * along_span)
            if len(multi_clusters) == 1
            else max(float(max_line_width_m) * 1.25, float(cross_line_gap_m) * 2.4)
        )
        for sc in single_clusters:
            idx_pt = sc[0]
            px, py = float(df.loc[idx_pt, "x_m"]), float(df.loc[idx_pt, "y_m"])
            best_ci, best_perp = -1, float("inf")
            for ci, mc in enumerate(multi_clusters):
                mx = df.loc[mc, "x_m"].to_numpy(dtype=np.float64)
                my = df.loc[mc, "y_m"].to_numpy(dtype=np.float64)
                mc_cx, mc_cy = float(np.mean(mx)), float(np.mean(my))
                ev, evec = np.linalg.eigh(np.cov(np.vstack([mx - mc_cx, my - mc_cy])))
                v_line = evec[:, int(np.argmax(ev))]
                # Perpendicular distance from orphan station to this line's principal axis
                perp = abs((px - mc_cx) * (-float(v_line[1])) + (py - mc_cy) * float(v_line[0]))
                if perp < best_perp:
                    best_perp = perp
                    best_ci = ci
            if best_ci >= 0 and best_perp <= orphan_tol:
                multi_clusters[best_ci].append(idx_pt)
        # Re-sort clusters by mean cross_m
        multi_clusters.sort(key=lambda c: float(df.loc[c, "cross_m"].mean()))
        clusters = multi_clusters

    lines: list[dict[str, Any]] = []
    line_num = 1
    for idxs in clusters:
        if len(idxs) < min_stations:
            continue
        lines.append(_build_line_record(df.iloc[idxs], line_num, float(azimuth_deg)))
        line_num += 1

    return lines, float(azimuth_deg)


def invert_mt_2d_line(
    line_info: dict[str, Any],
    stations: dict[str, dict[str, Any]],
    mode: str = "det",
    n_layers: int = 22,
    z_min_m: float = 15.0,
    z_max_m: float | None = None,
    max_iter: int = 10,
    target_rms: float = 1.15,
    error_floor_pct: float = 6.0,
    lateral_weight: float = 0.65,
    nx_grid: int = 80,
    initial_rho_ohmm: float | None = None,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    aperture_m: float | None = None,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    f_min_depth_hz: float | None = None,
    min_depth_coherence: float = 0.0,
) -> dict[str, Any]:
    """
    2D Laterally Constrained Occam Inversion (LCI) along a detected MT profile line.

    Jointly solves for log10-resistivity m(s, z) across all stations on the line
    simultaneously, minimizing:
      U(m) = sum_s ||W_d (d_s - F_1D(m_s))||^2 + mu * (||L_z m||^2 + lateral_weight * ||L_x m||^2)

    When `z_max_m=None`, automatically limits the depth mesh using the EM skin-depth
    equation (`pmt.estimate_skin_depth_limit`). When `aperture_m` is provided (e.g.,
    survey diagonal), unresolved depths exceeding `aperture_factor * aperture_m` are capped.

    If `initial_rho_ohmm` is provided (e.g., 100.0), the uniform half-space starting
    model is set to that resistivity. Otherwise it defaults to the median observed
    apparent resistivity along the line.
    """
    ldf = line_info["stations_df"].copy().sort_values("dist_m").reset_index(drop=True)
    keys = ldf["site_key"].tolist()
    n_s = len(keys)
    dists = ldf["dist_m"].to_numpy(dtype=np.float64)
    elevs = ldf["elevation_m"].to_numpy(dtype=np.float64)

    # Gather observed data per station first so skin depth can be computed from actual data
    st_data: list[dict[str, Any]] = []
    all_obs_rho = []
    all_obs_freqs = []
    all_obs_coh = []
    for k in keys:
        snd = stations[k]["final_sounding"]
        freqs, rho_obs, rho_err, phs_obs, phs_err = pmt._compute_1d_mode_data(
            snd, mode=mode, error_floor_pct=error_floor_pct
        )
        valid = np.isfinite(rho_obs) & np.isfinite(phs_obs) & (rho_obs > 0) & (phs_obs > -10) & (phs_obs < 100)
        freqs = freqs[valid]
        rho_obs = rho_obs[valid]
        rho_err = rho_err[valid]
        phs_obs = np.clip(phs_obs[valid], 1.0, 89.0)
        phs_err = phs_err[valid]
        coh_v = 0.5 * (snd.coherence_ex[valid] + snd.coherence_ey[valid])

        d_rho = np.log10(rho_obs)
        sig_rho = rho_err / (rho_obs * np.log(10.0))
        d_obs = np.concatenate([d_rho, phs_obs])
        w_d = 1.0 / np.maximum(np.concatenate([sig_rho, phs_err]), 1e-4)
        st_data.append({
            "key": k,
            "freqs": freqs,
            "rho_obs": rho_obs,
            "rho_err": rho_err,
            "phs_obs": phs_obs,
            "phs_err": phs_err,
            "d_obs": d_obs,
            "w_d": w_d,
            "n_f": len(freqs),
        })
        all_obs_rho.extend(rho_obs.tolist())
        all_obs_freqs.extend(freqs.tolist())
        all_obs_coh.extend(coh_v.tolist())

    # Compute EM skin-depth limit across all stations on the line
    skin_info = pmt.estimate_skin_depth_limit(
        np.asarray(all_obs_freqs, dtype=np.float64),
        np.asarray(all_obs_rho, dtype=np.float64),
        coherence=np.asarray(all_obs_coh, dtype=np.float64),
        min_coherence=min_depth_coherence,
        f_min_cutoff_hz=f_min_depth_hz,
        depth_mode=depth_mode,
        depth_factor=depth_factor,
        aperture_m=aperture_m,
        aperture_factor=aperture_factor,
        max_depth_cap_m=max_depth_cap_m,
    )
    if z_max_m is None:
        z_max_used = float(skin_info["z_max_m"])
    else:
        z_max_used = float(z_max_m)
        skin_info["z_max_m"] = z_max_used
        skin_info["limit_reason"] = f"user_override ({z_max_used:.0f} m)"

    interfaces = np.logspace(np.log10(z_min_m), np.log10(z_max_used), n_layers)
    depths_top = np.concatenate([[0.0], interfaces[:-1]])
    depths_mid = np.sqrt(np.maximum(depths_top, z_min_m * 0.5) * interfaces)
    depths_mid[0] = 0.5 * interfaces[0]
    thicknesses = np.diff(np.concatenate([[0.0], interfaces[:-1]]))

    n_m = n_s * n_layers
    d_obs_all = np.concatenate([sd["d_obs"] for sd in st_data])
    w_d_all = np.concatenate([sd["w_d"] for sd in st_data])

    # Build sparse vertical smoothness matrix L_z
    rows_z, cols_z, vals_z = [], [], []
    r_idx = 0
    for s in range(n_s):
        base = s * n_layers
        for j in range(n_layers - 1):
            rows_z.extend([r_idx, r_idx])
            cols_z.extend([base + j, base + j + 1])
            vals_z.extend([-1.0, 1.0])
            r_idx += 1
    L_z = sparse.csr_matrix((vals_z, (rows_z, cols_z)), shape=(r_idx, n_m))

    # Build sparse lateral smoothness matrix L_x (weighted by median_dx / dx)
    rows_x, cols_x, vals_x = [], [], []
    r_idx = 0
    if n_s >= 2:
        dx_arr = np.maximum(np.diff(dists), 1.0)
        med_dx = float(np.median(dx_arr))
        for s in range(n_s - 1):
            w_lat = math.sqrt(max(lateral_weight, 0.0)) * (med_dx / dx_arr[s])
            b0 = s * n_layers
            b1 = (s + 1) * n_layers
            for j in range(n_layers):
                rows_x.extend([r_idx, r_idx])
                cols_x.extend([b0 + j, b1 + j])
                vals_x.extend([-w_lat, w_lat])
                r_idx += 1
    L_x = sparse.csr_matrix((vals_x, (rows_x, cols_x)), shape=(max(r_idx, 1), n_m))
    LTL_sparse = (L_z.T @ L_z + L_x.T @ L_x).tocsc()
    use_sparse_solve = n_m >= 180
    LTL = None if use_sparse_solve else LTL_sparse.toarray()

    # Initial uniform half-space model (user-defined or median observed rho_a)
    med_rho = float(np.median(all_obs_rho))
    if initial_rho_ohmm is not None:
        if initial_rho_ohmm <= 0:
            raise ValueError(f"initial_rho_ohmm must be > 0, got {initial_rho_ohmm}")
        init_rho_used = float(initial_rho_ohmm)
        init_source = "user"
    else:
        init_rho_used = max(med_rho, 1.0)
        init_source = "median"
    m = np.full(n_m, np.log10(init_rho_used), dtype=np.float64)
    eps_fd = 0.015

    def _forward_all(m_vec: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        d_parts, ra_list, ph_list = [], [], []
        for s, sd in enumerate(st_data):
            m_s = m_vec[s * n_layers:(s + 1) * n_layers]
            rho_s = 10.0 ** np.clip(m_s, -1.0, 6.0)
            _, ra, ph = pmt.forward_mt_1d(sd["freqs"], rho_s, thicknesses)
            d_parts.append(np.concatenate([np.log10(np.maximum(ra, 1e-8)), ph]))
            ra_list.append(ra)
            ph_list.append(ph)
        return np.concatenate(d_parts), ra_list, ph_list

    def _rms(d_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((w_d_all * (d_obs_all - d_pred)) ** 2)))

    d_curr, ra_curr, ph_curr = _forward_all(m)
    rms_curr = _rms(d_curr)
    rms_history = [rms_curr]
    mu_used = 10.0
    mu_candidates = np.logspace(-1.5, 3.2, 14)
    layer_idx = np.arange(n_layers)

    for _ in range(max_iter):
        # Assemble block-diagonal JTJ and WJ^T (w_d * d_hat) using vectorized batched Jacobians
        JTJ = np.zeros((n_m, n_m), dtype=np.float64)
        rhs = np.zeros(n_m, dtype=np.float64)
        d_off = 0
        for s, sd in enumerate(st_data):
            b0, b1 = s * n_layers, (s + 1) * n_layers
            n_d = 2 * sd["n_f"]
            m_s = m[b0:b1]
            d_s_curr = d_curr[d_off:d_off + n_d]
            w_s = sd["w_d"]

            # Single vectorized forward pass for all n_layers perturbations simultaneously
            m_batch = np.repeat(m_s[None, :], n_layers, axis=0)
            m_batch[layer_idx, layer_idx] += eps_fd
            rho_batch = 10.0 ** np.clip(m_batch, -1.0, 6.0)
            _, ra_batch, ph_batch = pmt.forward_mt_1d_batch(sd["freqs"], rho_batch, thicknesses)
            d_batch = np.concatenate([np.log10(np.maximum(ra_batch, 1e-8)), ph_batch], axis=1)
            J_s = ((d_batch - d_s_curr[None, :]) / eps_fd).T  # (n_d, n_layers)

            WJ_s = J_s * w_s[:, None]
            JTJ[b0:b1, b0:b1] = WJ_s.T @ WJ_s
            d_hat_s = sd["d_obs"] - d_s_curr + J_s @ m_s
            rhs[b0:b1] = WJ_s.T @ (w_s * d_hat_s)
            d_off += n_d

        best_m, best_d, best_ra, best_ph = m, d_curr, ra_curr, ph_curr
        best_rms, best_mu = rms_curr, mu_used
        found_target = False
        eye_reg = sparse.eye(n_m, format="csc") * 1e-8 if use_sparse_solve else 1e-8 * np.eye(n_m)
        JTJ_csc = sparse.csc_matrix(JTJ) if use_sparse_solve else None

        for mu in mu_candidates[::-1]:
            try:
                if use_sparse_solve:
                    m_trial = np.asarray(spsolve(JTJ_csc + mu * LTL_sparse + eye_reg, rhs), dtype=np.float64)
                else:
                    m_trial = np.linalg.solve(JTJ + mu * LTL + eye_reg, rhs)
            except (np.linalg.LinAlgError, RuntimeError):
                continue
            m_trial = np.clip(m_trial, -0.5, 5.5)
            d_trial, ra_trial, ph_trial = _forward_all(m_trial)
            r_trial = _rms(d_trial)
            if r_trial <= target_rms:
                best_m, best_d, best_ra, best_ph = m_trial, d_trial, ra_trial, ph_trial
                best_rms, best_mu = r_trial, float(mu)
                found_target = True
                break
            if r_trial < best_rms:
                best_m, best_d, best_ra, best_ph = m_trial, d_trial, ra_trial, ph_trial
                best_rms, best_mu = r_trial, float(mu)

        m, d_curr, ra_curr, ph_curr = best_m, best_d, best_ra, best_ph
        mu_used = best_mu
        improvement = rms_curr - best_rms
        rms_curr = best_rms
        rms_history.append(rms_curr)

        if found_target and len(rms_history) >= 3:
            break
        if improvement < 0.005 and len(rms_history) >= 4:
            break

    log_rho_2d = m.reshape(n_s, n_layers)  # (station, layer)
    rho_2d = 10.0 ** log_rho_2d

    # Per-station RMS
    station_rms = []
    d_off = 0
    for s, sd in enumerate(st_data):
        n_d = 2 * sd["n_f"]
        r_s = sd["w_d"] * (sd["d_obs"] - d_curr[d_off:d_off + n_d])
        station_rms.append(float(np.sqrt(np.mean(r_s ** 2))))
        d_off += n_d

    # Interpolate onto a smooth 2D grid along the profile (including exact station vertices so bent fences hit every station!)
    base_grid = np.linspace(float(dists.min()), float(dists.max()), nx_grid)
    dist_grid = np.unique(np.round(np.concatenate([base_grid, dists]), 3))
    n_dg = len(dist_grid)
    topo_grid = np.interp(dist_grid, dists, elevs)
    log_rho_grid = np.empty((n_dg, n_layers), dtype=np.float64)
    for j in range(n_layers):
        log_rho_grid[:, j] = np.interp(dist_grid, dists, log_rho_2d[:, j])
    rho_grid = 10.0 ** log_rho_grid

    # Map dist_grid back to local (x, y) coordinates along the piecewise station traverse
    x_grid = np.interp(dist_grid, dists, ldf["x_m"].to_numpy(dtype=np.float64))
    y_grid = np.interp(dist_grid, dists, ldf["y_m"].to_numpy(dtype=np.float64))

    return {
        "line_id": line_info["line_id"],
        "method": "2D Laterally Constrained Occam Inversion (LCI)",
        "mode": mode,
        "station_keys": keys,
        "stations_df": ldf,
        "azimuth_deg": line_info["azimuth_deg"],
        "dists_m": dists,
        "elevs_m": elevs,
        "depths_top_m": depths_top,
        "depths_mid_m": depths_mid,
        "interfaces_m": interfaces,
        "thicknesses_m": thicknesses,
        "log_rho_2d": log_rho_2d,
        "rho_2d": rho_2d,
        "dist_grid_m": dist_grid,
        "topo_grid_m": topo_grid,
        "x_grid_m": x_grid,
        "y_grid_m": y_grid,
        "log_rho_grid": log_rho_grid,
        "rho_grid": rho_grid,
        "rms": float(rms_curr),
        "station_rms": station_rms,
        "rms_history": rms_history,
        "mu_used": float(mu_used),
        "z_max_m": float(z_max_used),
        "skin_depth_info": skin_info,
        "initial_rho_ohmm": init_rho_used,
        "initial_rho_source": init_source,
        "st_data": st_data,
        "pred_rho_list": ra_curr,
        "pred_phs_list": ph_curr,
    }


def plot_2d_line_inversion(
    inv_2d: dict[str, Any],
    max_depth_km: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot 2D line inversion results:
      - Row 1: Observed vs. Predicted Apparent Resistivity Pseudosection
      - Row 2: Observed vs. Predicted Phase Pseudosection
      - Row 3: Smooth 2D Resistivity-Depth Cross-Section with Topography & Station Labels
    """
    if max_depth_km is None:
        max_depth_km = float(inv_2d.get("z_max_m", inv_2d["interfaces_m"][-1])) / 1000.0

    fig = plt.figure(figsize=(13.5, 10.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.65], hspace=0.42, wspace=0.22)

    dists_km = inv_2d["dists_m"] / 1000.0
    st_data = inv_2d["st_data"]
    pred_rho_list = inv_2d["pred_rho_list"]
    pred_phs_list = inv_2d["pred_phs_list"]
    keys = inv_2d["station_keys"]

    # Common log-period grid for pseudosections
    all_p = np.concatenate([1.0 / sd["freqs"] for sd in st_data])
    p_grid = np.logspace(np.log10(all_p.min()), np.log10(all_p.max()), 32)
    log_p_grid = np.log10(p_grid)

    def _build_pseudo(vals_list: list[np.ndarray], is_log: bool = False) -> np.ndarray:
        mat = np.full((len(p_grid), len(st_data)), np.nan)
        for s, sd in enumerate(st_data):
            lp = np.log10(1.0 / sd["freqs"])
            order = np.argsort(lp)
            y = np.log10(np.maximum(vals_list[s][order], 1e-4)) if is_log else vals_list[s][order]
            mat[:, s] = np.interp(log_p_grid, lp[order], y, left=np.nan, right=np.nan)
        return mat

    obs_rho_ps = _build_pseudo([sd["rho_obs"] for sd in st_data], is_log=True)
    prd_rho_ps = _build_pseudo(pred_rho_list, is_log=True)
    obs_phs_ps = _build_pseudo([sd["phs_obs"] for sd in st_data], is_log=False)
    prd_phs_ps = _build_pseudo(pred_phs_list, is_log=False)

    vmin_r = float(np.nanpercentile(np.concatenate([obs_rho_ps.ravel(), prd_rho_ps.ravel()]), 3))
    vmax_r = float(np.nanpercentile(np.concatenate([obs_rho_ps.ravel(), prd_rho_ps.ravel()]), 97))

    for col, (mat, ttl) in enumerate([(obs_rho_ps, "Observed log₁₀(ρₐ)"), (prd_rho_ps, "Predicted log₁₀(ρₐ)")]):
        ax = fig.add_subplot(gs[0, col])
        im = ax.pcolormesh(dists_km, p_grid, mat, shading="nearest", cmap="jet_r", vmin=vmin_r, vmax=vmax_r)
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(ttl, fontweight="bold")
        ax.set_xlabel("Distance along line (km)")
        ax.set_ylabel("Period (s)")
        for xk in dists_km:
            ax.axvline(xk, color="k", alpha=0.18, lw=0.7)
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label(r"$\log_{10}(\Omega\cdot\mathrm{m})$")

    for col, (mat, ttl) in enumerate([(obs_phs_ps, "Observed Phase (°)"), (prd_phs_ps, "Predicted Phase (°)")]):
        ax = fig.add_subplot(gs[1, col])
        im = ax.pcolormesh(dists_km, p_grid, mat, shading="nearest", cmap="jet_r", vmin=15, vmax=80)
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(ttl, fontweight="bold")
        ax.set_xlabel("Distance along line (km)")
        ax.set_ylabel("Period (s)")
        for xk in dists_km:
            ax.axvline(xk, color="k", alpha=0.18, lw=0.7)
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("Phase (°)")

    # Bottom full-width 2D resistivity cross-section with topography (exact quad corners)
    ax_m = fig.add_subplot(gs[2, :])
    dg_km = inv_2d["dist_grid_m"] / 1000.0
    topo_km = inv_2d["topo_grid_m"] / 1000.0
    rho_grid = inv_2d["rho_grid"].T  # (n_layers, nx_grid)

    if len(dg_km) >= 2:
        x_edges_km = np.concatenate([
            [dg_km[0] - 0.5 * (dg_km[1] - dg_km[0])],
            0.5 * (dg_km[:-1] + dg_km[1:]),
            [dg_km[-1] + 0.5 * (dg_km[-1] - dg_km[-2])],
        ])
    else:
        x_edges_km = np.array([dg_km[0] - 0.05, dg_km[0] + 0.05])
    topo_edges_km = np.interp(x_edges_km, dg_km, topo_km)
    d_edges_km = np.concatenate([[0.0], inv_2d["interfaces_m"] / 1000.0])
    X_corners, D_corners = np.meshgrid(x_edges_km, d_edges_km)
    Z_corners = topo_edges_km[None, :] - D_corners

    r_lo = max(1.0, float(np.percentile(rho_grid, 2)))
    r_hi = min(5000.0, float(np.percentile(rho_grid, 98)))
    im_m = ax_m.pcolormesh(
        X_corners, Z_corners, rho_grid,
        shading="flat", cmap="jet_r", norm=LogNorm(vmin=r_lo, vmax=r_hi),
    )
    ax_m.plot(dg_km, topo_km, color="black", lw=1.8, zorder=4)
    ax_m.scatter(dists_km, inv_2d["elevs_m"] / 1000.0, marker="v", s=80, color="white", edgecolors="black", zorder=5)
    for k, xk, ek, srms in zip(keys, dists_km, inv_2d["elevs_m"] / 1000.0, inv_2d["station_rms"]):
        ax_m.text(xk, ek + 0.04 * max_depth_km, f"{k}\n({srms:.2f})", ha="center", va="bottom",
                  fontsize=8.5, fontweight="bold")

    ax_m.set_xlim(float(dg_km.min()) - 0.15, float(dg_km.max()) + 0.15)
    ax_m.set_ylim(-max_depth_km, float(topo_km.max()) + 0.14 * max_depth_km)
    ax_m.set_xlabel("Distance along profile (km)")
    ax_m.set_ylabel("Elevation (km ASL)")
    init_tag = ""
    if "initial_rho_ohmm" in inv_2d:
        init_tag = f" | ρ₀={inv_2d['initial_rho_ohmm']:.1f} Ω·m ({inv_2d.get('initial_rho_source', 'auto')})"
    ax_m.set_title(
        f"{inv_2d['line_id']} — {inv_2d['method']} ({inv_2d['mode'].upper()}) | "
        f"Az={inv_2d['azimuth_deg']:.1f}° | RMS={inv_2d['rms']:.2f} | μ={inv_2d['mu_used']:.2g}{init_tag}",
        fontweight="bold", fontsize=11.0,
    )
    ax_m.grid(True, ls="--", alpha=0.35)
    cbar_m = fig.colorbar(im_m, ax=ax_m, pad=0.015)
    cbar_m.set_label(r"Resistivity ($\Omega\cdot\mathrm{m}$)")

    if save_path is not None:
        fig.savefig(Path(save_path), dpi=200, bbox_inches="tight")
    return fig


def _worker_invert_2d_line(args: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level worker: run 2D LCI Occam inversion (+ optional PNG plot) for one profile line."""
    (
        line_info,
        line_stations,
        out_dir_str,
        mode,
        n_layers,
        z_min_m,
        z_max_m,
        max_iter,
        target_rms,
        error_floor_pct,
        lateral_weight,
        nx_grid,
        initial_rho_ohmm,
        depth_mode,
        depth_factor,
        aperture_m,
        aperture_factor,
        max_depth_cap_m,
        f_min_depth_hz,
        min_depth_coherence,
        save_plots,
    ) = args
    inv_2d = invert_mt_2d_line(
        line_info,
        line_stations,
        mode=mode,
        n_layers=n_layers,
        z_min_m=z_min_m,
        z_max_m=z_max_m,
        max_iter=max_iter,
        target_rms=target_rms,
        error_floor_pct=error_floor_pct,
        lateral_weight=lateral_weight,
        nx_grid=nx_grid,
        initial_rho_ohmm=initial_rho_ohmm,
        depth_mode=depth_mode,
        depth_factor=depth_factor,
        aperture_m=aperture_m,
        aperture_factor=aperture_factor,
        max_depth_cap_m=max_depth_cap_m,
        f_min_depth_hz=f_min_depth_hz,
        min_depth_coherence=min_depth_coherence,
    )
    if save_plots and out_dir_str is not None:
        matplotlib.use("Agg")
        fig = plot_2d_line_inversion(
            inv_2d,
            max_depth_km=None,
            save_path=Path(out_dir_str) / f"{line_info['line_id'].lower()}_2d_inversion.png",
        )
        plt.close(fig)
    return inv_2d


def run_2d_inversion_all_lines(
    lines: list[dict[str, Any]],
    stations: dict[str, dict[str, Any]],
    out_dir: str | Path | None = None,
    mode: str = "det",
    n_layers: int = 22,
    z_min_m: float = 15.0,
    z_max_m: float | None = None,
    max_iter: int = 10,
    target_rms: float = 1.15,
    error_floor_pct: float = 6.0,
    lateral_weight: float = 0.65,
    nx_grid: int = 80,
    initial_rho_ohmm: float | None = None,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    aperture_m: float | None = None,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    f_min_depth_hz: float | None = None,
    min_depth_coherence: float = 0.0,
    save_plots: bool = True,
    n_jobs: int | None = None,
) -> list[dict[str, Any]]:
    """
    Run 2D LCI Occam inversion (+ optional PNG export) across all detected lines in parallel.
    Each worker receives only the stations belonging to its own line to minimize pickling overhead.
    """
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            ln,
            {k: stations[k] for k in ln["station_keys"] if k in stations},
            str(out_path) if out_path is not None else None,
            mode,
            n_layers,
            z_min_m,
            z_max_m,
            max_iter,
            target_rms,
            error_floor_pct,
            lateral_weight,
            nx_grid,
            initial_rho_ohmm,
            depth_mode,
            depth_factor,
            aperture_m,
            aperture_factor,
            max_depth_cap_m,
            f_min_depth_hz,
            min_depth_coherence,
            save_plots,
        )
        for ln in lines
    ]
    return _run_parallel_map(
        _worker_invert_2d_line,
        tasks,
        n_jobs=n_jobs,
        label="2D inversion",
        thread_safe=not save_plots,
    )


# ---------------------------------------------------------------------------
# 5. 3D Interpolation, Spatial Clipping (MBG + Convex Hull) & Visualization
# ---------------------------------------------------------------------------

def _compute_minimum_bounding_rect(xy_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the exact minimum-area oriented bounding rectangle (Minimum Bounding Geometry / MBG)
    of a 2D point cloud using rotating calipers over its ConvexHull edges.

    Returns `(mbg_poly_closed, center, (u_axis, v_axis), (half_u, half_v))`
    where `mbg_poly_closed` has shape `(5, 2)` (4 corners + closing vertex).
    """
    unique_xy = np.unique(np.round(xy_pts, 3), axis=0)
    if len(unique_xy) < 3:
        x_min, x_max = float(unique_xy[:, 0].min()), float(unique_xy[:, 0].max())
        y_min, y_max = float(unique_xy[:, 1].min()), float(unique_xy[:, 1].max())
        poly = np.array([
            [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max], [x_min, y_min]
        ], dtype=np.float64)
        center = np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max)], dtype=np.float64)
        return poly, center, np.array([1.0, 0.0]), np.array([0.5 * (x_max - x_min), 0.5 * (y_max - y_min)])

    hull = ConvexHull(unique_xy)
    h_pts = unique_xy[hull.vertices]
    n_h = len(h_pts)

    best_area = np.inf
    best_u = np.array([1.0, 0.0])
    best_v = np.array([0.0, 1.0])
    best_bounds = (0.0, 0.0, 0.0, 0.0)

    for i in range(n_h):
        edge = h_pts[(i + 1) % n_h] - h_pts[i]
        elen = float(np.hypot(edge[0], edge[1]))
        if elen < 1e-12:
            continue
        u = edge / elen
        v = np.array([-u[1], u[0]])
        pu = h_pts @ u
        pv = h_pts @ v
        u_min, u_max = float(pu.min()), float(pu.max())
        v_min, v_max = float(pv.min()), float(pv.max())
        area = (u_max - u_min) * (v_max - v_min)
        if area < best_area:
            best_area = area
            best_u, best_v = u, v
            best_bounds = (u_min, u_max, v_min, v_max)

    u_min, u_max, v_min, v_max = best_bounds
    c0 = u_min * best_u + v_min * best_v
    c1 = u_max * best_u + v_min * best_v
    c2 = u_max * best_u + v_max * best_v
    c3 = u_min * best_u + v_max * best_v
    poly = np.vstack([c0, c1, c2, c3, c0])
    center = 0.5 * (c0 + c2)
    axes = np.vstack([best_u, best_v])
    half_ext = np.array([0.5 * (u_max - u_min), 0.5 * (v_max - v_min)], dtype=np.float64)
    return poly, center, axes, half_ext


def _points_in_mbg(
    query_xy: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
    half_ext: np.ndarray,
    buffer_m: float = 0.0,
) -> np.ndarray:
    """Return boolean mask for 2D query points inside the Minimum Bounding Geometry (MBG)."""
    rel = query_xy - center[None, :]
    pu = np.abs(rel @ axes[0])
    pv = np.abs(rel @ axes[1])
    return (pu <= (half_ext[0] + buffer_m + 1e-6)) & (pv <= (half_ext[1] + buffer_m + 1e-6))


def _default_slice_depths_m(max_depth_m: float, n_slices: int = 6) -> list[float]:
    """Generate clean, rounded user-friendly depth slice levels strictly within `max_depth_m`."""
    raw = np.geomspace(max(100.0, max_depth_m * 0.05), max_depth_m * 0.92, n_slices)
    rounded = []
    for d in raw:
        step = 50.0 if d < 500 else (100.0 if d < 2000 else 250.0)
        val = round(float(d) / step) * step
        val = min(max(val, 50.0), float(max_depth_m))
        if val not in rounded:
            rounded.append(val)
    return rounded


def interpolate_2d_lines_to_3d(
    inv_2d_list: list[dict[str, Any]],
    station_df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    nx: int = 44,
    ny: int = 44,
    nz: int = 28,
    max_depth_m: float | None = None,
    hull_buffer_m: float = 0.0,
    vertical_scale: float = 1.0,
    rbf_smoothing: float = 0.08,
    include_ungrouped_1d: dict[str, dict[str, Any]] | None = None,
    fill_full_cube: bool = False,
    clip_mode: str = "both",
    clip_topography: bool = False,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    use_aperture_cap: bool = True,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    f_min_depth_hz: float | None = None,
) -> dict[str, Any]:
    """
    Interpolate all 2D inverted line models (and optionally ungrouped 1D stations)
    into a unified 3D resistivity volume using anisotropic 3D RBF interpolation
    in log10(resistivity) space.

    Depth Limiting:
      When `max_depth_m=None`, automatically limits depth using the EM skin-depth
      equation computed from the input models/data (capped by `aperture_factor * survey_diagonal`
      when `use_aperture_cap=True`, and/or `max_depth_cap_m`).

    Spatial Clipping:
      Computes BOTH the **Minimum Bounding Geometry (MBG)** (minimum-area oriented bounding
      rectangle) and the **Convex Hull** of the observation points.
      - `clip_mode='both'` (default): intersects Convex Hull & MBG (strictly clips outer region)
      - `clip_mode='convex_hull'`   : clips to the Convex Hull polygon of observations
      - `clip_mode='mbg'`           : clips to the Minimum Bounding Geometry rectangle
      - `clip_mode='none'` (or `fill_full_cube=True`): no horizontal clipping
    """
    sx = station_df["x_m"].to_numpy(dtype=np.float64)
    sy = station_df["y_m"].to_numpy(dtype=np.float64)
    sz = station_df["elevation_m"].to_numpy(dtype=np.float64)
    survey_aperture_m = compute_survey_aperture_m(station_df)

    # Determine skin-depth-limited maximum depth if not explicitly supplied
    skin_info: dict[str, Any] = {}
    if max_depth_m is None:
        z_candidates = [float(inv.get("z_max_m", inv["interfaces_m"][-1])) for inv in inv_2d_list]
        if include_ungrouped_1d:
            z_candidates.extend([
                float(inv1.get("z_max_m", inv1["interfaces_m"][-1]))
                for inv1 in include_ungrouped_1d.values()
            ])
        if z_candidates:
            # Also verify against raw station frequencies/resistivities via skin-depth equation
            all_freqs, all_rhos = [], []
            for inv in inv_2d_list:
                for sd in inv.get("st_data", []):
                    all_freqs.extend(sd["freqs"].tolist())
                    all_rhos.extend(sd["rho_obs"].tolist())
            if all_freqs:
                skin_info = pmt.estimate_skin_depth_limit(
                    np.asarray(all_freqs, dtype=np.float64),
                    np.asarray(all_rhos, dtype=np.float64),
                    f_min_cutoff_hz=f_min_depth_hz,
                    depth_mode=depth_mode,
                    depth_factor=depth_factor,
                    aperture_m=survey_aperture_m if use_aperture_cap else None,
                    aperture_factor=aperture_factor,
                    max_depth_cap_m=max_depth_cap_m,
                )
                max_depth_m = float(min(skin_info["z_max_m"], max(z_candidates)))
            else:
                max_depth_m = float(np.median(z_candidates))
                skin_info = {"z_max_m": max_depth_m, "limit_reason": "median_model_depth"}
        else:
            max_depth_m = float(max_depth_cap_m or (survey_aperture_m * aperture_factor if survey_aperture_m > 0 else 5000.0))
            skin_info = {"z_max_m": max_depth_m, "limit_reason": "fallback_aperture"}
    else:
        max_depth_m = float(max_depth_m)
        skin_info = {"z_max_m": max_depth_m, "limit_reason": f"user_override ({max_depth_m:.0f} m)"}

    pts_x, pts_y, pts_z, pts_logr = [], [], [], []
    used_station_keys = set()

    for inv in inv_2d_list:
        used_station_keys.update(inv["station_keys"])
        xg = inv["x_grid_m"]
        yg = inv["y_grid_m"]
        tg = inv["topo_grid_m"]
        dm = inv["depths_mid_m"]
        lr = inv["log_rho_grid"]  # (nx_grid, n_layers)

        # Subsample horizontally slightly for fast, well-conditioned RBF
        stride = max(1, len(xg) // 16)
        idx_x = np.arange(0, len(xg), stride)
        if idx_x[-1] != len(xg) - 1:
            idx_x = np.append(idx_x, len(xg) - 1)

        for ix in idx_x:
            for j, d_m in enumerate(dm):
                if d_m > max_depth_m * 1.15:
                    continue
                pts_x.append(float(xg[ix]))
                pts_y.append(float(yg[ix]))
                pts_z.append(float(tg[ix] - d_m))
                pts_logr.append(float(lr[ix, j]))

    # Optionally include any stations not in a 2D line using their 1D inversion
    if include_ungrouped_1d:
        for k, inv1 in include_ungrouped_1d.items():
            if k in used_station_keys:
                continue
            dm = np.sqrt(np.maximum(inv1["depths_top_m"], 7.5) * inv1["interfaces_m"])
            dm[0] = 0.5 * inv1["interfaces_m"][0]
            for j, d_m in enumerate(dm):
                if d_m > max_depth_m * 1.15:
                    continue
                pts_x.append(float(inv1["x_m"]))
                pts_y.append(float(inv1["y_m"]))
                pts_z.append(float(inv1["elevation_m"] - d_m))
                pts_logr.append(float(np.log10(max(inv1["resistivities_ohmm"][j], 1e-2))))

    pts = np.column_stack([pts_x, pts_y, pts_z])
    vals = np.asarray(pts_logr, dtype=np.float64)

    # Normalize z coordinate so 3D RBF treats lateral vs. vertical geology smoothly
    xy_span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 100.0)
    z_span = max(float(np.ptp(pts[:, 2])), 100.0)
    z_factor = (xy_span / z_span) * float(vertical_scale)

    pts_scaled = pts.copy()
    pts_scaled[:, 2] *= z_factor

    rbf = RBFInterpolator(pts_scaled, vals, kernel="thin_plate_spline", smoothing=rbf_smoothing)

    # Build 3D target grid tightly bounding the observations (+ optional buffer)
    gx = np.linspace(float(sx.min() - hull_buffer_m), float(sx.max() + hull_buffer_m), nx)
    gy = np.linspace(float(sy.min() - hull_buffer_m), float(sy.max() + hull_buffer_m), ny)
    depth_levels = np.geomspace(50.0, max_depth_m, nz)
    z_max_topo = float(sz.max())
    gz_elev = np.linspace(z_max_topo - max_depth_m, z_max_topo, nz)

    GX, GY, GZ = np.meshgrid(gx, gy, gz_elev, indexing="ij")
    query_pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel() * z_factor])
    pred_logr = rbf(query_pts).reshape(nx, ny, nz)

    val_lo = max(-0.5, float(np.percentile(vals, 0.5)) - 0.15)
    val_hi = min(5.0, float(np.percentile(vals, 99.5)) + 0.15)
    pred_logr = np.clip(pred_logr, val_lo, val_hi)

    # Topography surface over (gx, gy)
    GX2, GY2 = np.meshgrid(gx, gy, indexing="ij")
    query_xy = np.column_stack([GX2.ravel(), GY2.ravel()])
    topo_2d = griddata((sx, sy), sz, (GX2, GY2), method="linear")
    topo_nn = griddata((sx, sy), sz, (GX2, GY2), method="nearest")
    topo_2d = np.where(np.isfinite(topo_2d), topo_2d, topo_nn)

    # Compute BOTH Convex Hull and Minimum Bounding Geometry (MBG) from observation stations
    obs_xy = np.column_stack([sx, sy])
    unique_obs_xy = np.unique(np.round(obs_xy, 2), axis=0)

    mbg_xy, mbg_center, mbg_axes, mbg_half_ext = _compute_minimum_bounding_rect(unique_obs_xy)
    mbg_mask_2d = _points_in_mbg(query_xy, mbg_center, mbg_axes, mbg_half_ext, buffer_m=hull_buffer_m).reshape(nx, ny)

    convex_hull_xy = mbg_xy.copy()
    convex_hull_mask_2d = np.ones((nx, ny), dtype=bool)
    if len(unique_obs_xy) >= 3:
        hull = ConvexHull(unique_obs_xy)
        hull_verts = unique_obs_xy[hull.vertices]
        convex_hull_xy = np.vstack([hull_verts, hull_verts[0]])
        tri = Delaunay(hull_verts)
        inside_hull = tri.find_simplex(query_xy) >= 0
        convex_hull_mask_2d = inside_hull.reshape(nx, ny)
        if hull_buffer_m > 0.0:
            # Distance to hull boundary edges / vertices for optional expansion buffer
            d_min = np.full((nx, ny), np.inf)
            for idx_e in range(len(hull_verts)):
                a = hull_verts[idx_e]
                b = hull_verts[(idx_e + 1) % len(hull_verts)]
                ab = b - a
                ab2 = max(float(np.dot(ab, ab)), 1e-12)
                t = np.clip(((GX2 - a[0]) * ab[0] + (GY2 - a[1]) * ab[1]) / ab2, 0.0, 1.0)
                px = a[0] + t * ab[0]
                py = a[1] + t * ab[1]
                d_min = np.minimum(d_min, np.hypot(GX2 - px, GY2 - py))
            convex_hull_mask_2d = convex_hull_mask_2d | (d_min <= hull_buffer_m)

    cm = "none" if fill_full_cube else clip_mode.lower().strip()
    if cm == "both":
        hull_mask = convex_hull_mask_2d & mbg_mask_2d
    elif cm == "convex_hull":
        hull_mask = convex_hull_mask_2d
    elif cm == "mbg":
        hull_mask = mbg_mask_2d
    elif cm == "none":
        hull_mask = np.ones((nx, ny), dtype=bool)
    else:
        raise ValueError(f"Unknown clip_mode '{clip_mode}'. Choose 'both', 'convex_hull', 'mbg', or 'none'.")

    if clip_topography:
        above_topo = GZ > (topo_2d[:, :, None] + 1.0)
        valid_3d = hull_mask[:, :, None] & (~above_topo)
    else:
        valid_3d = hull_mask[:, :, None] & np.ones_like(pred_logr, dtype=bool)

    log_rho_3d = np.where(valid_3d, pred_logr, np.nan)
    rho_3d = np.where(valid_3d, 10.0 ** pred_logr, np.nan)

    return {
        "gx_m": gx,
        "gy_m": gy,
        "gz_elev_m": gz_elev,
        "depth_levels_m": depth_levels,
        "topo_2d_m": topo_2d,
        "hull_mask_2d": hull_mask,
        "convex_hull_mask_2d": convex_hull_mask_2d,
        "convex_hull_xy_m": convex_hull_xy,
        "mbg_mask_2d": mbg_mask_2d,
        "mbg_xy_m": mbg_xy,
        "clip_mode": cm,
        "valid_3d": valid_3d,
        "log_rho_3d": log_rho_3d,
        "rho_3d": rho_3d,
        "fill_full_cube": fill_full_cube,
        "clip_topography": clip_topography,
        "inv_2d_list": inv_2d_list,
        "station_df": station_df,
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "max_depth_m": float(max_depth_m),
        "skin_depth_info": skin_info,
    }


def plot_3d_slices_png(
    model_3d: dict[str, Any],
    slice_depths_m: list[float] | None = None,
    save_path: str | Path | None = None,
    show_clip_bounds: bool = True,
) -> plt.Figure:
    """
    Plot horizontal depth slices from the 3D interpolated resistivity model.
    Supports user-defined `slice_depths_m` (meters below mean topography) and overlays
    the **Convex Hull** and **Minimum Bounding Geometry (MBG)** clip boundaries.
    """
    if slice_depths_m is None:
        slice_depths_m = _default_slice_depths_m(float(model_3d["max_depth_m"]), n_slices=6)
    slice_depths_m = [float(d) for d in slice_depths_m if 0.0 <= float(d) <= float(model_3d["max_depth_m"])]
    if not slice_depths_m:
        slice_depths_m = _default_slice_depths_m(float(model_3d["max_depth_m"]), n_slices=4)

    gx_km = model_3d["gx_m"] / 1000.0
    gy_km = model_3d["gy_m"] / 1000.0
    gz = model_3d["gz_elev_m"]
    log_r = model_3d["log_rho_3d"]
    sdf = model_3d["station_df"]

    valid_vals = log_r[np.isfinite(log_r)]
    vmin = float(np.percentile(valid_vals, 3))
    vmax = float(np.percentile(valid_vals, 97))

    n = len(slice_depths_m)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.1 * nrows), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    ch_xy = model_3d.get("convex_hull_xy_m")
    mbg_xy = model_3d.get("mbg_xy_m")

    mean_topo = float(np.mean(model_3d["topo_2d_m"]))
    im = None
    for idx, (ax, d_m) in enumerate(zip(axes_flat, slice_depths_m)):
        target_elev = mean_topo - d_m
        # Linearly interpolate between adjacent elevation layers for exact depth slices
        idx_hi = int(np.searchsorted(gz, target_elev))
        if idx_hi <= 0:
            sl_2d = log_r[:, :, 0]
        elif idx_hi >= len(gz):
            sl_2d = log_r[:, :, -1]
        else:
            idx_lo = idx_hi - 1
            w = (target_elev - gz[idx_lo]) / max(gz[idx_hi] - gz[idx_lo], 1e-6)
            sl_2d = (1.0 - w) * log_r[:, :, idx_lo] + w * log_r[:, :, idx_hi]
        sl = sl_2d.T  # (ny, nx)
        im = ax.pcolormesh(gx_km, gy_km, sl, shading="auto", cmap="jet_r", vmin=vmin, vmax=vmax)

        if show_clip_bounds:
            if mbg_xy is not None:
                ax.plot(mbg_xy[:, 0] / 1000.0, mbg_xy[:, 1] / 1000.0,
                        "--", color="#1f2937", lw=1.3, label="MBG" if idx == 0 else None, zorder=3)
            if ch_xy is not None:
                ax.plot(ch_xy[:, 0] / 1000.0, ch_xy[:, 1] / 1000.0,
                        "-", color="black", lw=1.6, label="Convex Hull" if idx == 0 else None, zorder=3)

        ax.scatter(
            sdf["x_m"].to_numpy(dtype=np.float64) / 1000.0,
            sdf["y_m"].to_numpy(dtype=np.float64) / 1000.0,
            marker="^", s=38,
            color="white", edgecolors="black", linewidths=0.7, zorder=4,
        )
        for _, r in sdf.iterrows():
            ax.text(r["x_m"] / 1000.0, r["y_m"] / 1000.0 + 0.08, str(r["site_key"]).replace("MTBB-", ""),
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        ax.set_title(f"Depth = {d_m/1000.0:.2f} km (z = {target_elev:.0f} m)", fontweight="bold", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(True, ls="--", alpha=0.35)
        if idx == 0 and show_clip_bounds:
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

    for ax in axes_flat[n:]:
        ax.axis("off")
    for r in range(nrows):
        axes_flat[r * ncols].set_ylabel("Northing (km)")
    for c in range(ncols):
        last_idx = (nrows - 1) * ncols + c
        if last_idx < n:
            axes_flat[last_idx].set_xlabel("Easting (km)")

    fig.subplots_adjust(right=0.88, hspace=0.28, wspace=0.14)
    if im is not None:
        cax = fig.add_axes([0.90, 0.16, 0.02, 0.68])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(r"$\log_{10}(\mathrm{Resistivity},\ \Omega\cdot\mathrm{m})$")

    clip_lbl = model_3d.get("clip_mode", "both").replace("_", " ").title()
    fig.suptitle(
        f"3D Interpolated MT Resistivity Slices (Clipped: {clip_lbl} | max depth = {model_3d['max_depth_m']/1000.0:.2f} km)",
        fontsize=12.5, fontweight="bold",
    )
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=190, bbox_inches="tight")
    return fig


def plot_3d_interactive_html(
    model_3d: dict[str, Any],
    save_html: str | Path,
    slice_depths_m: list[float] | None = None,
    title: str = "3D Interpolated MT Resistivity Model",
    show_fences: bool = True,
    show_clip_bounds: bool = True,
    show_topography: bool = False,
) -> None:
    """
    Create a fully OPAQUE (`opacity=1.0`) interactive Plotly 3D MT resistivity visualization
    with user-defined horizontal depth slices (`slice_depths_m`), interactive view/slice
    selector buttons, and clipped **Convex Hull** / **Minimum Bounding Geometry (MBG)** outlines.
    """
    import plotly.graph_objects as go

    log_r = model_3d["log_rho_3d"]
    gx_km = model_3d["gx_m"] / 1000.0
    gy_km = model_3d["gy_m"] / 1000.0
    gz_km = model_3d["gz_elev_m"] / 1000.0
    gz_m = model_3d["gz_elev_m"]
    sdf = model_3d["station_df"]
    max_depth_m = float(model_3d["max_depth_m"])

    if slice_depths_m is None:
        slice_depths_m = _default_slice_depths_m(max_depth_m, n_slices=6)
    slice_depths_m = [float(d) for d in slice_depths_m if 0.0 <= float(d) <= max_depth_m]
    if not slice_depths_m:
        slice_depths_m = _default_slice_depths_m(max_depth_m, n_slices=4)

    valid_vals = log_r[np.isfinite(log_r)]
    vmin = float(np.percentile(valid_vals, 3))
    vmax = float(np.percentile(valid_vals, 97))

    fig = go.Figure()
    fence_trace_idxs: list[int] = []
    slice_trace_idxs: list[int] = []
    always_on_idxs: list[int] = []
    colorbar_shown = False

    # 1. Opaque 2D inverted fence cross-sections (clipped to skin-depth max_depth_m)
    if show_fences:
        for inv in model_3d["inv_2d_list"]:
            xg = inv["x_grid_m"] / 1000.0
            yg = inv["y_grid_m"] / 1000.0
            tg = inv["topo_grid_m"] / 1000.0
            dm = inv["depths_mid_m"] / 1000.0
            keep = dm <= (max_depth_m / 1000.0)
            if not np.any(keep):
                continue
            dm = dm[keep]
            lr = inv["log_rho_grid"][:, keep].T  # (n_depth, nx_grid)

            X_s = np.tile(xg[None, :], (len(dm), 1))
            Y_s = np.tile(yg[None, :], (len(dm), 1))
            Z_s = tg[None, :] - dm[:, None]

            fence_trace_idxs.append(len(fig.data))
            fig.add_trace(go.Surface(
                x=X_s, y=Y_s, z=Z_s,
                surfacecolor=lr,
                colorscale="Jet_r",
                cmin=vmin, cmax=vmax,
                opacity=1.0,
                showscale=not colorbar_shown,
                colorbar=dict(title="log₁₀(ρ)<br>[Ω·m]", len=0.75) if not colorbar_shown else None,
                name=inv["line_id"],
                hovertemplate=(
                    f"{inv['line_id']}<br>"
                    "Easting: %{x:.2f} km<br>Northing: %{y:.2f} km<br>"
                    "Elev: %{z:.2f} km<br>log₁₀(ρ): %{surfacecolor:.2f}<extra></extra>"
                ),
            ))
            colorbar_shown = True

    # 2. Opaque user-defined horizontal depth slices (linearly interpolated along z, clipped by MBG + Convex Hull)
    mean_topo_m = float(np.mean(model_3d["topo_2d_m"]))
    GX2, GY2 = np.meshgrid(gx_km, gy_km, indexing="ij")
    for s_idx, d_m in enumerate(slice_depths_m):
        target_elev_m = mean_topo_m - d_m
        idx_hi = int(np.searchsorted(gz_m, target_elev_m))
        if idx_hi <= 0:
            sl_2d = log_r[:, :, 0]
        elif idx_hi >= len(gz_m):
            sl_2d = log_r[:, :, -1]
        else:
            idx_lo = idx_hi - 1
            w = (target_elev_m - gz_m[idx_lo]) / max(gz_m[idx_hi] - gz_m[idx_lo], 1e-6)
            sl_2d = (1.0 - w) * log_r[:, :, idx_lo] + w * log_r[:, :, idx_hi]

        Z_slice = np.full_like(GX2, target_elev_m / 1000.0)
        slice_trace_idxs.append(len(fig.data))
        # Default view shows the middle slice alongside fences (or all slices if fences disabled)
        default_vis = (not show_fences) or (s_idx == len(slice_depths_m) // 2)
        fig.add_trace(go.Surface(
            x=GX2, y=GY2, z=Z_slice,
            surfacecolor=sl_2d,
            colorscale="Jet_r",
            cmin=vmin, cmax=vmax,
            opacity=1.0,
            visible=default_vis,
            showscale=not colorbar_shown,
            colorbar=dict(title="log₁₀(ρ)<br>[Ω·m]", len=0.75) if not colorbar_shown else None,
            name=f"Depth {d_m:.0f} m",
            hovertemplate=(
                f"Depth = {d_m/1000.0:.2f} km (z={target_elev_m:.0f} m)<br>"
                "Easting: %{x:.2f} km<br>Northing: %{y:.2f} km<br>"
                "log₁₀(ρ): %{surfacecolor:.2f}<extra></extra>"
            ),
        ))
        colorbar_shown = True

    # 3. Optional opaque topography wireframe/surface (off by default to avoid obscuring 3D slices)
    if show_topography:
        always_on_idxs.append(len(fig.data))
        fig.add_trace(go.Surface(
            x=GX2, y=GY2, z=model_3d["topo_2d_m"] / 1000.0,
            colorscale="Greys",
            opacity=1.0,
            showscale=False,
            name="Topography",
        ))

    # 4. Crisp 3D boundary polylines for Convex Hull & Minimum Bounding Geometry (MBG)
    if show_clip_bounds:
        z_top_km = float(gz_km[-1])
        z_bot_km = float(gz_km[0])
        ch_xy = model_3d.get("convex_hull_xy_m")
        mbg_xy = model_3d.get("mbg_xy_m")

        if mbg_xy is not None:
            for lbl, z_val in [("MBG (Top)", z_top_km), ("MBG (Bottom)", z_bot_km)]:
                always_on_idxs.append(len(fig.data))
                fig.add_trace(go.Scatter3d(
                    x=mbg_xy[:, 0] / 1000.0,
                    y=mbg_xy[:, 1] / 1000.0,
                    z=np.full(len(mbg_xy), z_val),
                    mode="lines",
                    line=dict(color="#1f2937", width=4, dash="dash"),
                    name=lbl,
                    showlegend=(lbl == "MBG (Top)"),
                ))

        if ch_xy is not None:
            for lbl, z_val in [("Convex Hull (Top)", z_top_km), ("Convex Hull (Bottom)", z_bot_km)]:
                always_on_idxs.append(len(fig.data))
                fig.add_trace(go.Scatter3d(
                    x=ch_xy[:, 0] / 1000.0,
                    y=ch_xy[:, 1] / 1000.0,
                    z=np.full(len(ch_xy), z_val),
                    mode="lines",
                    line=dict(color="black", width=5),
                    name=lbl,
                    showlegend=(lbl == "Convex Hull (Top)"),
                ))

    # 5. Station markers & labels
    always_on_idxs.append(len(fig.data))
    fig.add_trace(go.Scatter3d(
        x=sdf["x_m"] / 1000.0,
        y=sdf["y_m"] / 1000.0,
        z=sdf["elevation_m"] / 1000.0 + 0.08,
        mode="markers+text",
        text=sdf["site_key"],
        textposition="top center",
        textfont=dict(size=10, color="black"),
        marker=dict(size=5, color="black", symbol="diamond"),
        name="MT Stations",
    ))

    # Build interactive buttons to slice cleanly at any user-defined depth (all opaque, zero clutter)
    n_traces = len(fig.data)

    def _vis_mask(show_fence: bool, show_slices: set[int]) -> list[bool]:
        vis = [False] * n_traces
        for i in always_on_idxs:
            vis[i] = True
        if show_fence:
            for i in fence_trace_idxs:
                vis[i] = True
        for s_pos in show_slices:
            vis[slice_trace_idxs[s_pos]] = True
        return vis

    buttons = []
    if fence_trace_idxs:
        mid_idx = len(slice_trace_idxs) // 2
        buttons.append(dict(
            label="Fences + Mid Slice",
            method="update",
            args=[{"visible": _vis_mask(True, {mid_idx})},
                  {"title": f"{title} — Fences + {slice_depths_m[mid_idx]:.0f} m Slice"}],
        ))
        buttons.append(dict(
            label="Fences Only",
            method="update",
            args=[{"visible": _vis_mask(True, set())},
                  {"title": f"{title} — 2D Fence Cross-Sections"}],
        ))
    buttons.append(dict(
        label="All Depth Slices",
        method="update",
        args=[{"visible": _vis_mask(False, set(range(len(slice_trace_idxs))))},
              {"title": f"{title} — All Depth Slices"}],
    ))
    for s_pos, d_m in enumerate(slice_depths_m):
        buttons.append(dict(
            label=f"Slice: {d_m:.0f} m",
            method="update",
            args=[{"visible": _vis_mask(False, {s_pos})},
                  {"title": f"{title} — Depth Slice = {d_m:.0f} m ({d_m/1000.0:.2f} km)"}],
        ))
        if fence_trace_idxs:
            buttons.append(dict(
                label=f"Fences + {d_m:.0f} m",
                method="update",
                args=[{"visible": _vis_mask(True, {s_pos})},
                      {"title": f"{title} — Fences + Depth Slice = {d_m:.0f} m"}],
            ))

    fig.update_layout(
        title=f"{title} (max depth = {max_depth_m/1000.0:.2f} km | clipped: {model_3d.get('clip_mode', 'both')})",
        scene=dict(
            xaxis_title="Easting (km)",
            yaxis_title="Northing (km)",
            zaxis_title="Elevation (km ASL)",
            aspectmode="data",
        ),
        updatemenus=[dict(
            type="dropdown",
            x=0.01, y=0.98,
            xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#333333",
            buttons=buttons,
        )],
        template="plotly_white",
        width=1150,
        height=820,
    )
    fig.write_html(str(save_html), include_plotlyjs="cdn")


def export_3d_model_csv(model_3d: dict[str, Any], save_csv: str | Path) -> pd.DataFrame:
    """Export valid 3D interpolated voxels to CSV (ready for ParaView/QGIS/Leapfrog)."""
    gx = model_3d["gx_m"]
    gy = model_3d["gy_m"]
    gz = model_3d["gz_elev_m"]
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    topo_3d = np.broadcast_to(model_3d["topo_2d_m"][:, :, None], GX.shape)
    valid = model_3d["valid_3d"]

    xv = GX[valid]
    yv = GY[valid]
    zv = GZ[valid]
    dv = topo_3d[valid] - zv
    lrv = model_3d["log_rho_3d"][valid]
    rv = model_3d["rho_3d"][valid]
    lats, lons = local_xy_to_latlon(xv, yv, model_3d["origin_lat"], model_3d["origin_lon"])

    df = pd.DataFrame({
        "easting_m": np.round(xv, 2),
        "northing_m": np.round(yv, 2),
        "longitude": np.round(lons, 7),
        "latitude": np.round(lats, 7),
        "elevation_m": np.round(zv, 2),
        "depth_m": np.round(dv, 2),
        "resistivity_ohmm": np.round(rv, 4),
        "log10_rho": np.round(lrv, 4),
    })
    df.to_csv(Path(save_csv), index=False, encoding="utf-8")
    return df
