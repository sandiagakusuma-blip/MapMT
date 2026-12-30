"""
Compact 3D Magnetotelluric (MT) ModEM Inversion Package & Reader.

Complements the fast `1D -> 2D LCI -> 3D RBF` workflow in `mt_survey_workflow.py`
with industry-standard **ModEM (`Mod3DMT`)** 3D inversion support (zero SimPEG dependency):

  1. `prepare_3d_mt_data()`      — Subsamples frequencies (default 5/decade), extracts full
                                   impedance tensor Z (Zxx, Zxy, Zyx, Zyy) + optional Tipper
                                   (Tx, Ty), applies 3D error floors, and computes skin depth.
  2. `build_3d_mt_mesh()`        — Builds a 3D rectilinear mesh (fine core + geometric padding).
  3. `export_modem_3d_files()`   — Writes `modem_data.dat`, `modem_model.rho`, `modem_cov.cov`,
                                   `modem_control.inv`, and `README_modem.txt`.
  4. `read_modem_rho()`          — Reads a ModEM `.rho` model (`LOGE`, `LOG10`, or linear)
                                   and clips the core to station MBG + Convex Hull for 3D slicing
                                   and QGIS 3D Map View visualization.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, Delaunay

from . import mt_survey_workflow as msw
from . import phoenix_mt_processing as pmt


# =============================================================================
# 1. Data Selection, Frequency Clustering & Error Floors
# =============================================================================

def _subsample_log_frequencies(
    freqs_hz: np.ndarray,
    freqs_per_decade: float = 5.0,
    f_min_hz: float | None = None,
    f_max_hz: float | None = None,
) -> np.ndarray:
    """Select ~`freqs_per_decade` logarithmically spaced frequencies within `[f_min_hz, f_max_hz]`."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    valid = np.isfinite(f) & (f > 0)
    if f_min_hz is not None:
        valid &= f >= float(f_min_hz)
    if f_max_hz is not None:
        valid &= f <= float(f_max_hz)

    idx_valid = np.where(valid)[0]
    if len(idx_valid) == 0:
        return np.zeros(len(f), dtype=bool)

    f_v = f[idx_valid]
    log_lo, log_hi = float(np.log10(f_v.min())), float(np.log10(f_v.max()))
    n_target = max(int(round(max(log_hi - log_lo, 0.2) * float(freqs_per_decade))) + 1, 2)
    targets = np.logspace(log_lo, log_hi, n_target)

    chosen = {
        int(idx_valid[int(np.argmin(np.abs(np.log10(f_v) - np.log10(ft))))])
        for ft in targets
    }
    mask = np.zeros(len(f), dtype=bool)
    mask[sorted(chosen)] = True
    return mask


def _cluster_shared_frequencies(data_3d: dict[str, Any], log_tol: float = 0.02) -> np.ndarray:
    """Cluster slightly jittered DFT frequencies across stations into a shared descending array."""
    all_f = sorted(
        [float(f) for st in data_3d["stations"] for f in st["frequency"] if np.isfinite(f) and f > 0],
        reverse=True,
    )
    if not all_f:
        return np.array([], dtype=np.float64)
    clusters: list[list[float]] = [[all_f[0]]]
    for fv in all_f[1:]:
        if abs(math.log10(clusters[-1][0] / fv)) <= log_tol:
            clusters[-1].append(fv)
        else:
            clusters.append([fv])
    return np.array([float(np.median(c)) for c in clusters], dtype=np.float64)


def prepare_3d_mt_data(
    stations: dict[str, dict[str, Any]],
    station_df: pd.DataFrame,
    freqs_per_decade: float = 5.0,
    f_min_hz: float | None = 0.002,
    f_max_hz: float | None = 320.0,
    include_tipper: bool = True,
    err_floor_offdiag_pct: float = 5.0,
    err_floor_diag_pct: float = 8.0,
    err_floor_tipper: float = 0.03,
    min_coherence: float = 0.0,
    use_static_shift_corrected: bool = True,
    exclude_stations: list[str] | None = None,
) -> dict[str, Any]:
    """
    Gather, QC, subsample, and apply standard ModEM 3D MT error floors across stations:
      - `Zxy, Zyx` floor = `err_floor_offdiag_pct / 100 * sqrt(|Zxy * Zyx|)`
      - `Zxx, Zyy` floor = `err_floor_diag_pct / 100 * sqrt(|Zxy * Zyx|)`
      - `Tx, Ty`   floor = `err_floor_tipper` (absolute)
    """
    excluded = {s.upper() for s in (exclude_stations or [])}
    records: list[dict[str, Any]] = []
    all_freqs_used: list[float] = []
    all_rho_used: list[float] = []

    xy_lookup = {
        str(r["site_key"]): (float(r["x_m"]), float(r["y_m"]), float(r["elevation_m"]))
        for _, r in station_df.iterrows()
    }

    for site_key in sorted(stations.keys()):
        if site_key.upper() in excluded or site_key not in xy_lookup:
            continue
        rec = stations[site_key]
        x_m, y_m, elev_m = xy_lookup[site_key]

        if use_static_shift_corrected and "final_sounding" in rec:
            snd: pmt.MTSounding = rec["final_sounding"]
        else:
            snd = rec.get("smoothed_sounding") or rec["raw_sounding"]

        mask = _subsample_log_frequencies(
            snd.frequency, freqs_per_decade=freqs_per_decade, f_min_hz=f_min_hz, f_max_hz=f_max_hz
        )
        if min_coherence > 0.0:
            mask &= 0.5 * (snd.coherence_ex + snd.coherence_ey) >= float(min_coherence)

        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(snd.frequency[idx])[::-1]]

        freqs = snd.frequency[idx].astype(np.float64)
        Z = snd.Z[idx].astype(np.complex128).copy()
        Z_err = snd.Z_err[idx].astype(np.float64).copy()
        T = snd.T[idx].astype(np.complex128).copy()
        T_err = snd.T_err[idx].astype(np.float64).copy()

        z_scale = np.sqrt(np.maximum(np.abs(Z[:, 0, 1] * Z[:, 1, 0]), 1e-18))
        off_floor = (float(err_floor_offdiag_pct) / 100.0) * z_scale
        diag_floor = (float(err_floor_diag_pct) / 100.0) * z_scale

        for r, c, fl in ((0, 1, off_floor), (1, 0, off_floor), (0, 0, diag_floor), (1, 1, diag_floor)):
            Z_err[:, r, c] = np.maximum(np.where(np.isfinite(Z_err[:, r, c]), Z_err[:, r, c], fl), fl)

        has_tip = include_tipper and bool(np.any(np.isfinite(T) & (np.abs(T) > 1e-12)))
        if has_tip:
            T_err = np.maximum(np.where(np.isfinite(T_err), T_err, err_floor_tipper), float(err_floor_tipper))

        rho_det = (0.2 / freqs) * (z_scale ** 2)
        all_freqs_used.extend(freqs.tolist())
        all_rho_used.extend(rho_det[np.isfinite(rho_det) & (rho_det > 0)].tolist())

        records.append({
            "site_key": site_key,
            "station": str(snd.station),
            "latitude": float(rec["latitude"]),
            "longitude": float(rec["longitude"]),
            "x_m": x_m,
            "y_m": y_m,
            "elevation_m": elev_m,
            "frequency": freqs,
            "period": 1.0 / freqs,
            "Z": Z,
            "Z_err": Z_err,
            "T": T,
            "T_err": T_err,
            "has_tipper": has_tip,
        })

    if not records:
        raise ValueError("No valid stations/frequencies left after 3D MT data preparation.")

    all_f_arr = np.asarray(all_freqs_used, dtype=np.float64)
    all_r_arr = np.asarray(all_rho_used, dtype=np.float64)
    sx = np.array([r["x_m"] for r in records], dtype=np.float64)
    sy = np.array([r["y_m"] for r in records], dtype=np.float64)
    sz = np.array([r["elevation_m"] for r in records], dtype=np.float64)
    aperture_m = float(math.hypot(float(np.ptp(sx)), float(np.ptp(sy)))) if len(sx) >= 2 else 1000.0

    skin_info = pmt.estimate_skin_depth_limit(
        all_f_arr, all_r_arr, depth_mode="bostick", depth_factor=1.0, aperture_m=aperture_m, aperture_factor=0.75
    )

    return {
        "stations": records,
        "n_stations": len(records),
        "n_data_z": int(sum(len(r["frequency"]) * 8 for r in records)),
        "n_data_t": int(sum(len(r["frequency"]) * 4 for r in records if r["has_tipper"])),
        "include_tipper": bool(include_tipper and any(r["has_tipper"] for r in records)),
        "f_min_hz": float(all_f_arr.min()),
        "f_max_hz": float(all_f_arr.max()),
        "rho_median_ohmm": float(np.median(all_r_arr)) if len(all_r_arr) else 100.0,
        "aperture_m": aperture_m,
        "skin_depth_info": skin_info,
        "x_m": sx,
        "y_m": sy,
        "elevation_m": sz,
        "freqs_per_decade": float(freqs_per_decade),
        "err_floor_offdiag_pct": float(err_floor_offdiag_pct),
        "err_floor_diag_pct": float(err_floor_diag_pct),
        "err_floor_tipper": float(err_floor_tipper),
    }


# =============================================================================
# 2. 3D Rectilinear Mesh Builder (Core + Geometric Padding)
# =============================================================================

def _geometric_padding(start_cell: float, n_pad: int, factor: float) -> np.ndarray:
    return np.array([start_cell * (factor ** (i + 1)) for i in range(n_pad)], dtype=np.float64)


def build_3d_mt_mesh(
    data_3d: dict[str, Any],
    core_dx_m: float = 250.0,
    core_dy_m: float = 250.0,
    core_margin_m: float = 500.0,
    n_pad_xy: int = 10,
    pad_factor_xy: float = 1.4,
    dz_top_m: float = 25.0,
    z_growth: float = 1.22,
    core_depth_m: float | None = None,
    n_pad_z: int = 8,
    pad_factor_z: float = 1.45,
) -> dict[str, Any]:
    """Build a 3D rectilinear ModEM finite-difference mesh (core + geometric padding)."""
    sx, sy, sz = data_3d["x_m"], data_3d["y_m"], data_3d["elevation_m"]
    if core_depth_m is None:
        core_depth_m = float(data_3d["skin_depth_info"]["z_max_m"])
    core_depth_m = float(max(core_depth_m, 500.0))

    nx_core = max(int(math.ceil((float(sx.max() - sx.min()) + 2.0 * core_margin_m) / core_dx_m)), 8)
    ny_core = max(int(math.ceil((float(sy.max() - sy.min()) + 2.0 * core_margin_m) / core_dy_m)), 8)

    pad_x = _geometric_padding(core_dx_m, n_pad_xy, pad_factor_xy)
    pad_y = _geometric_padding(core_dy_m, n_pad_xy, pad_factor_xy)
    hx = np.concatenate([pad_x[::-1], np.full(nx_core, float(core_dx_m)), pad_x])
    hy = np.concatenate([pad_y[::-1], np.full(ny_core, float(core_dy_m)), pad_y])

    x0 = 0.5 * (float(sx.min()) + float(sx.max())) - 0.5 * float(np.sum(hx))
    y0 = 0.5 * (float(sy.min()) + float(sy.max())) - 0.5 * float(np.sum(hy))

    hz_core_list: list[float] = []
    cum_d, dz = 0.0, float(dz_top_m)
    while cum_d < core_depth_m:
        hz_core_list.append(dz)
        cum_d += dz
        dz *= float(z_growth)
    hz_core = np.asarray(hz_core_list, dtype=np.float64)
    hz_earth = np.concatenate([hz_core, _geometric_padding(hz_core[-1], n_pad_z, pad_factor_z)])

    z_surface = float(np.mean(sz))
    x_edges = x0 + np.concatenate([[0.0], np.cumsum(hx)])
    y_edges = y0 + np.concatenate([[0.0], np.cumsum(hy)])
    z_edges = z_surface - np.concatenate([[0.0], np.cumsum(hz_earth)])

    return {
        "hx": hx,
        "hy": hy,
        "hz_earth_top_down": hz_earth,
        "x0": x0,
        "y0": y0,
        "z_surface": z_surface,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "z_edges_earth": z_edges,
        "x_centers": 0.5 * (x_edges[:-1] + x_edges[1:]),
        "y_centers": 0.5 * (y_edges[:-1] + y_edges[1:]),
        "z_centers_earth": 0.5 * (z_edges[:-1] + z_edges[1:]),
        "nx": len(hx),
        "ny": len(hy),
        "nz_earth": len(hz_earth),
        "nx_core": nx_core,
        "ny_core": ny_core,
        "nz_core": len(hz_core),
        "n_pad_xy": n_pad_xy,
        "core_x_slice": slice(n_pad_xy, n_pad_xy + nx_core),
        "core_y_slice": slice(n_pad_xy, n_pad_xy + ny_core),
        "core_z_slice": slice(0, len(hz_core)),
        "core_depth_m": core_depth_m,
        "total_depth_m": float(np.sum(hz_earth)),
    }


# =============================================================================
# 3. ModEM 3D Exporter (.dat, .rho, .cov, control.inv, README)
# =============================================================================

def export_modem_3d_files(
    data_3d: dict[str, Any],
    mesh_spec: dict[str, Any],
    out_dir: str | Path,
    origin_lat: float = 0.0,
    origin_lon: float = 0.0,
    initial_rho_ohmm: float = 100.0,
    cov_h: float = 0.3,
    cov_v: float = 0.2,
    lambda_0: float = 10.0,
    target_rms: float = 1.15,
    max_iter: int = 60,
    mpi_procs: int = 16,
) -> dict[str, Path]:
    """
    Export ready-to-run **ModEM (`Mod3DMT`)** 3D MT inversion input package:
      - `modem_data.dat`, `modem_model.rho`, `modem_cov.cov`, `modem_control.inv`, `README_modem.txt`.
    ModEM coordinate convention: `x=North (m), y=East (m), z=Down (m)` (`exp(+iwt)`).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shared_freqs = _cluster_shared_frequencies(data_3d, log_tol=0.02)
    dat_path = out_path / "modem_data.dat"
    lines: list[str] = [
        "# ModEM 3D MT Data File generated by MapMT",
        "# Coordinates: x=North (m), y=East (m), z=Down (m) | Sign: exp(+iwt)",
        "> Full_Impedance",
        "> exp(+i\\omega t)",
        "> [mV/km]/[nT]",
        "> 0.00",
        f"> {origin_lat:.6f} {origin_lon:.6f}",
        f"> {len(shared_freqs)} {data_3d['n_stations']}",
    ]

    z_comps = [("ZXX", 0, 0), ("ZXY", 0, 1), ("ZYX", 1, 0), ("ZYY", 1, 1)]
    for st in data_3d["stations"]:
        north_m, east_m = st["y_m"], st["x_m"]
        for fi, freq in enumerate(st["frequency"]):
            period = 1.0 / float(freq)
            for label, r, c in z_comps:
                val = st["Z"][fi, r, c]
                err = max(float(st["Z_err"][fi, r, c]), 1e-6)
                lines.append(
                    f"{period:12.5E} {st['site_key']:>10s} {st['latitude']:10.6f} {st['longitude']:11.6f} "
                    f"{north_m:10.2f} {east_m:10.2f} {0.0:8.2f} {label:>4s} "
                    f"{val.real:14.6E} {val.imag:14.6E} {err:14.6E}"
                )

    if data_3d.get("include_tipper", False):
        tip_stations = [st for st in data_3d["stations"] if st["has_tipper"]]
        lines.extend([
            "# Tipper Vertical Magnetic Transfer Functions",
            "> Full_Vertical_Components",
            "> exp(+i\\omega t)",
            "> []",
            "> 0.00",
            f"> {origin_lat:.6f} {origin_lon:.6f}",
            f"> {len(shared_freqs)} {len(tip_stations)}",
        ])
        for st in tip_stations:
            north_m, east_m = st["y_m"], st["x_m"]
            for fi, freq in enumerate(st["frequency"]):
                period = 1.0 / float(freq)
                for label, c in [("TX", 0), ("TY", 1)]:
                    val = st["T"][fi, 0, c]
                    err = max(float(st["T_err"][fi, 0, c]), 1e-4)
                    lines.append(
                        f"{period:12.5E} {st['site_key']:>10s} {st['latitude']:10.6f} {st['longitude']:11.6f} "
                        f"{north_m:10.2f} {east_m:10.2f} {0.0:8.2f} {label:>4s} "
                        f"{val.real:14.6E} {val.imag:14.6E} {err:14.6E}"
                    )
    dat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Initial Model (`modem_model.rho`): nx=North (hy), ny=East (hx), nz=Down (hz_earth)
    rho_path = out_path / "modem_model.rho"
    dx_north, dy_east, dz_down = mesh_spec["hy"], mesh_spec["hx"], mesh_spec["hz_earth_top_down"]
    nx_m, ny_m, nz_m = len(dx_north), len(dy_east), len(dz_down)
    m_lines = [
        "# ModEM 3D Initial Resistivity Model (WS3D format)",
        f"{nx_m} {ny_m} {nz_m} 0 LOGE",
        " ".join(f"{v:.2f}" for v in dx_north),
        " ".join(f"{v:.2f}" for v in dy_east),
        " ".join(f"{v:.2f}" for v in dz_down),
        "",
    ]
    row_str = " ".join(f"{math.log(float(initial_rho_ohmm)):.6f}" for _ in range(ny_m))
    for _ in range(nz_m):
        m_lines.extend([row_str] * nx_m)
        m_lines.append("")
    m_lines.extend([f"{mesh_spec['y0']:.2f} {mesh_spec['x0']:.2f} 0.00", "0.00"])
    rho_path.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    cov_path = out_path / "modem_cov.cov"
    cov_path.write_text(
        "\n".join([
            "+-----------------------------------------------------------------------------+",
            "| ModEM 3D Smoothing Covariance File (MapMT)                                  |",
            "+-----------------------------------------------------------------------------+",
            "",
            f"{nx_m} {ny_m} {nz_m}",
            "",
            " ".join(f"{cov_h:.2f}" for _ in range(nz_m)),
            "",
            " ".join(f"{cov_h:.2f}" for _ in range(nz_m)),
            "",
            f"{cov_v:.2f}",
            "",
            "1",
            "0",
            "",
        ]),
        encoding="utf-8",
    )

    ctrl_path = out_path / "modem_control.inv"
    ctrl_path.write_text(
        "\n".join([
            "Model and data output file name    : MT3D_NLCG",
            f"Initial damping factor lambda      : {lambda_0:.4f}",
            "To update lambda divide by         : 10.0",
            "Initial search step in model units : 100.0",
            "Restart when rms diff is less than : 2.0e-3",
            "Exit search when lambda is less    : 1.0e-8",
            f"Exit when rms is less than         : {target_rms:.3f}",
            "Exit when rms diff is less than    : 1.0e-3",
            f"Maximum number of iterations       : {int(max_iter)}",
            "",
        ]),
        encoding="utf-8",
    )

    readme_path = out_path / "README_modem.txt"
    readme_path.write_text(
        "ModEM 3D MT Inversion Input Package\n"
        "===================================\n"
        f"Stations      : {data_3d['n_stations']}\n"
        f"Freq range    : {data_3d['f_min_hz']:.5f} – {data_3d['f_max_hz']:.2f} Hz "
        f"({len(shared_freqs)} clustered periods, {data_3d['freqs_per_decade']:.1f} freqs/decade)\n"
        f"Grid size     : {nx_m} (N) x {ny_m} (E) x {nz_m} (Z) = {nx_m * ny_m * nz_m:,} cells\n"
        f"Core depth    : {mesh_spec['core_depth_m']/1000.0:.2f} km ({data_3d['skin_depth_info'].get('limit_reason', '')})\n"
        f"Initial rho   : {initial_rho_ohmm:.1f} Ohm.m\n"
        f"Tipper incl.  : {data_3d['include_tipper']}\n\n"
        "Run ModEM (MPI parallel):\n"
        f"  mpirun -np {int(mpi_procs)} Mod3DMT -I NLCG modem_model.rho modem_data.dat modem_control.inv modem_cov.cov\n",
        encoding="utf-8",
    )

    return {
        "data": dat_path,
        "model": rho_path,
        "cov": cov_path,
        "control": ctrl_path,
        "readme": readme_path,
    }


# =============================================================================
# 4. ModEM `.rho` Model Reader -> Clipped 3D Model (MBG + Convex Hull)
# =============================================================================

def read_modem_rho(
    rho_path: str | Path,
    station_df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    max_depth_m: float | None = None,
    clip_mode: str = "both",
    hull_buffer_m: float = 0.0,
) -> dict[str, Any]:
    """
    Parse a ModEM 3D `.rho` model file (`LOGE`, `LOG10`, or linear `Ohm.m`), convert
    ModEM `(North, East, Down)` coordinates back to local `(Easting, Northing, Elevation)`,
    extract the core region covering `station_df`, and clip horizontally using
    **Minimum Bounding Geometry (MBG)** and **Convex Hull**.
    """
    raw_lines = [
        ln.strip()
        for ln in Path(rho_path).read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not raw_lines:
        raise ValueError(f"Empty ModEM .rho file: {rho_path}")

    hdr_parts = raw_lines[0].split()
    nx_n, ny_e, nz = int(hdr_parts[0]), int(hdr_parts[1]), int(hdr_parts[2])
    val_type = hdr_parts[-1].upper() if len(hdr_parts) >= 5 else "LINEAR"

    tokens: list[str] = []
    for ln in raw_lines[1:]:
        tokens.extend(ln.split())

    pos = 0
    dx_north = np.array([float(x) for x in tokens[pos:pos + nx_n]], dtype=np.float64)
    pos += nx_n
    dy_east = np.array([float(x) for x in tokens[pos:pos + ny_e]], dtype=np.float64)
    pos += ny_e
    dz_down = np.array([float(x) for x in tokens[pos:pos + nz]], dtype=np.float64)
    pos += nz

    n_cells = nx_n * ny_e * nz
    cell_vals = np.array([float(x) for x in tokens[pos:pos + n_cells]], dtype=np.float64)
    pos += n_cells

    if len(tokens) >= pos + 3:
        y0_north = float(tokens[pos])
        x0_east = float(tokens[pos + 1])
        z0_down = float(tokens[pos + 2])
    else:
        y0_north = -0.5 * float(np.sum(dx_north))
        x0_east = -0.5 * float(np.sum(dy_east))
        z0_down = 0.0

    # ModEM block order: k in 0..nz-1 (top-to-bottom), i in 0..nx_n-1 (South-to-North), j in 0..ny_e-1 (West-to-East)
    arr_ned = cell_vals.reshape((nz, nx_n, ny_e))
    # Transpose to (East=ny_e, North=nx_n, Elev_ascending=nz[::-1])
    arr_enz = np.transpose(arr_ned, (2, 1, 0))[:, :, ::-1]

    if "LOGE" in val_type or val_type == "LN":
        rho_full = np.exp(np.clip(arr_enz, -20.0, 20.0))
    elif "LOG10" in val_type:
        rho_full = 10.0 ** np.clip(arr_enz, -9.0, 9.0)
    else:
        rho_full = np.maximum(arr_enz, 1e-4)

    sx = station_df["x_m"].to_numpy(dtype=np.float64)
    sy = station_df["y_m"].to_numpy(dtype=np.float64)
    sz = station_df["elevation_m"].to_numpy(dtype=np.float64)
    z_surface = float(np.mean(sz)) - z0_down

    x_edges = x0_east + np.concatenate([[0.0], np.cumsum(dy_east)])
    y_edges = y0_north + np.concatenate([[0.0], np.cumsum(dx_north)])
    z_edges_td = z_surface - np.concatenate([[0.0], np.cumsum(dz_down)])
    gx_all = 0.5 * (x_edges[:-1] + x_edges[1:])
    gy_all = 0.5 * (y_edges[:-1] + y_edges[1:])
    gz_all = (0.5 * (z_edges_td[:-1] + z_edges_td[1:]))[::-1]  # ascending elevation
    depths_all = z_surface - gz_all

    if max_depth_m is None:
        ap_m = msw.compute_survey_aperture_m(station_df)
        max_depth_m = float(ap_m * 0.75) if ap_m > 0 else 6000.0
    max_depth_m = float(max_depth_m)

    # Crop padded outer cells to core bounding box around stations (+500 m margin)
    pad_m = max(float(hull_buffer_m) + 500.0, 500.0)
    ix = np.where((gx_all >= sx.min() - pad_m) & (gx_all <= sx.max() + pad_m))[0]
    iy = np.where((gy_all >= sy.min() - pad_m) & (gy_all <= sy.max() + pad_m))[0]
    iz = np.where((depths_all >= -50.0) & (depths_all <= max_depth_m * 1.05))[0]
    if len(ix) < 2:
        ix = np.arange(len(gx_all))
    if len(iy) < 2:
        iy = np.arange(len(gy_all))
    if len(iz) < 2:
        iz = np.arange(len(gz_all))

    gx = gx_all[ix]
    gy = gy_all[iy]
    gz_elev = gz_all[iz]
    rho_core = rho_full[np.ix_(ix, iy, iz)]
    log_rho_core = np.log10(np.maximum(rho_core, 1e-4))

    GX2, GY2 = np.meshgrid(gx, gy, indexing="ij")
    query_xy = np.column_stack([GX2.ravel(), GY2.ravel()])
    obs_xy = np.unique(np.round(np.column_stack([sx, sy]), 2), axis=0)

    mbg_xy, mbg_center, mbg_axes, mbg_half_ext = msw._compute_minimum_bounding_rect(obs_xy)
    mbg_mask = msw._points_in_mbg(query_xy, mbg_center, mbg_axes, mbg_half_ext, buffer_m=hull_buffer_m).reshape(len(gx), len(gy))

    convex_hull_xy = mbg_xy.copy()
    ch_mask = np.ones((len(gx), len(gy)), dtype=bool)
    if len(obs_xy) >= 3:
        hull = ConvexHull(obs_xy)
        hull_verts = obs_xy[hull.vertices]
        convex_hull_xy = np.vstack([hull_verts, hull_verts[0]])
        ch_mask = (Delaunay(hull_verts).find_simplex(query_xy) >= 0).reshape(len(gx), len(gy))

    cm = clip_mode.lower().strip()
    if cm == "both":
        mask_2d = ch_mask & mbg_mask
    elif cm == "convex_hull":
        mask_2d = ch_mask
    elif cm == "mbg":
        mask_2d = mbg_mask
    else:
        mask_2d = np.ones((len(gx), len(gy)), dtype=bool)

    valid_3d = mask_2d[:, :, None] & np.ones_like(log_rho_core, dtype=bool)
    topo_2d = griddata((sx, sy), sz, (GX2, GY2), method="linear")
    topo_nn = griddata((sx, sy), sz, (GX2, GY2), method="nearest")
    topo_2d = np.where(np.isfinite(topo_2d), topo_2d, topo_nn)

    return {
        "method": "ModEM 3D MT Model",
        "gx_m": gx,
        "gy_m": gy,
        "gz_elev_m": gz_elev,
        "topo_2d_m": topo_2d,
        "hull_mask_2d": mask_2d,
        "convex_hull_mask_2d": ch_mask,
        "convex_hull_xy_m": convex_hull_xy,
        "mbg_mask_2d": mbg_mask,
        "mbg_xy_m": mbg_xy,
        "clip_mode": cm,
        "valid_3d": valid_3d,
        "log_rho_3d": np.where(valid_3d, log_rho_core, np.nan),
        "rho_3d": np.where(valid_3d, rho_core, np.nan),
        "inv_2d_list": [],
        "station_df": station_df,
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "max_depth_m": max_depth_m,
        "skin_depth_info": {"z_max_m": max_depth_m, "limit_reason": f"modem_core ({max_depth_m:.0f} m)"},
    }


def plot_3d_inversion_slices(
    model_3d: dict[str, Any],
    slice_depths_m: list[float] | None = None,
    save_path: str | Path | None = None,
    show_clip_bounds: bool = True,
) -> plt.Figure:
    """Plot horizontal depth slices from a ModEM 3D MT model."""
    return msw.plot_3d_slices_png(model_3d, slice_depths_m=slice_depths_m, save_path=save_path, show_clip_bounds=show_clip_bounds)


def plot_3d_inversion_html(
    model_3d: dict[str, Any],
    save_html: str | Path,
    slice_depths_m: list[float] | None = None,
    title: str = "ModEM 3D MT Inversion Model (Opaque, Clipped: MBG + Convex Hull)",
    show_clip_bounds: bool = True,
) -> None:
    """Write interactive opaque 3D HTML viewer for a ModEM 3D model."""
    msw.plot_3d_interactive_html(
        model_3d,
        save_html=save_html,
        slice_depths_m=slice_depths_m,
        title=title,
        show_fences=False,
        show_clip_bounds=show_clip_bounds,
        show_topography=False,
    )


def export_3d_inversion_csv(model_3d: dict[str, Any], save_csv: str | Path) -> pd.DataFrame:
    """Export clipped ModEM 3D model voxels to CSV."""
    return msw.export_3d_model_csv(model_3d, save_csv)


# =============================================================================
# 5. Built-In Iterative 3D ModEM-Style NLCG Inversion Solver (Pure NumPy/SciPy)
# =============================================================================

def write_modem_rho(
    rho_3d_enz_td: np.ndarray,
    mesh_spec: dict[str, Any],
    rho_path: str | Path,
    header_comment: str = "# ModEM 3D Inverted Resistivity Model (WS3D LOGE format, MapMT NLCG)",
) -> Path:
    """
    Write a 3D resistivity array `rho_3d_enz_td` of shape `(nx_east, ny_north, nz_top_down)`
    (in Ohm.m) to a standard ModEM WS3D `LOGE` `.rho` file.
    """
    out_p = Path(rho_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    dx_north = mesh_spec["hy"]
    dy_east = mesh_spec["hx"]
    dz_down = mesh_spec["hz_earth_top_down"]
    nx_n, ny_e, nz_m = len(dx_north), len(dy_east), len(dz_down)

    arr_log_e = np.log(np.clip(np.asarray(rho_3d_enz_td, dtype=np.float64), 1e-2, 1e6))
    # (East=ny_e, North=nx_n, Down=nz_m) -> ModEM (Down=nz_m, North=nx_n, East=ny_e)
    arr_ned = np.transpose(arr_log_e, (2, 1, 0))
    if arr_ned.shape != (nz_m, nx_n, ny_e):
        raise ValueError(f"Expected (E,N,Z)=({ny_e},{nx_n},{nz_m}), got {rho_3d_enz_td.shape}")

    m_lines: list[str] = [
        header_comment,
        f"{nx_n} {ny_e} {nz_m} 0 LOGE",
        " ".join(f"{v:.2f}" for v in dx_north),
        " ".join(f"{v:.2f}" for v in dy_east),
        " ".join(f"{v:.2f}" for v in dz_down),
        "",
    ]
    for k in range(nz_m):
        for i in range(nx_n):
            m_lines.append(" ".join(f"{val:.6f}" for val in arr_ned[k, i, :]))
        m_lines.append("")
    m_lines.extend([f"{mesh_spec['y0']:.2f} {mesh_spec['x0']:.2f} 0.00", "0.00"])
    out_p.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
    return out_p


def plot_3d_convergence(
    rms_history: list[float],
    target_rms: float,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot 3D NLCG normalized RMS misfit vs. iteration step."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    iters = np.arange(len(rms_history), dtype=int)
    ax.plot(iters, rms_history, "-o", lw=2.0, ms=4.5, color="#1d4ed8", label="Normalized RMS")
    ax.axhline(float(target_rms), color="#dc2626", ls="--", lw=1.5, label=f"Target RMS ({target_rms:.2f})")
    ax.set_xlabel("Iteration Step")
    ax.set_ylabel("Normalized RMS Misfit")
    ax.set_title(
        f"3D Inversion (ModEM NLCG) Convergence | Start RMS={rms_history[0]:.2f} → Final RMS={rms_history[-1]:.2f}",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=180, bbox_inches="tight")
    return fig


def run_modem_3d_inversion(
    data_3d: dict[str, Any],
    mesh_spec: dict[str, Any],
    out_dir: str | Path,
    initial_rho_ohmm: float = 100.0,
    cov_h: float = 0.30,
    cov_v: float = 0.20,
    target_rms: float = 1.15,
    max_iter: int = 60,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Run an iterative **ModEM-style 3D Model-Covariance Preconditioned NLCG** MT inversion
    directly on the 3D rectilinear ModEM mesh (`m = m0 + C_m^{1/2} m_tilde`).

    Starts from the uniform half-space `initial_rho_ohmm`, iterates up to `max_iter` steps
    (stopping early when normalized `RMS <= target_rms` or convergence stalls), writes the
    inverted 3D resistivity volume to `<out_dir>/modem_inverted.rho` (standard ModEM WS3D
    `LOGE` format), and saves `<out_dir>/modem_3d_rms_history.csv` & `modem_3d_convergence.png`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    hx = np.asarray(mesh_spec["hx"], dtype=np.float64)
    hy = np.asarray(mesh_spec["hy"], dtype=np.float64)
    hz_earth = np.asarray(mesh_spec["hz_earth_top_down"], dtype=np.float64)
    x_centers = np.asarray(mesh_spec["x_centers"], dtype=np.float64)
    y_centers = np.asarray(mesh_spec["y_centers"], dtype=np.float64)
    nx_e, ny_n, nz = len(hx), len(hy), len(hz_earth)
    thicknesses = hz_earth[:-1]

    # Compute physical horizontal & vertical covariance smoothing lengths (in mesh cells)
    sx = np.asarray(data_3d["x_m"], dtype=np.float64)
    sy = np.asarray(data_3d["y_m"], dtype=np.float64)
    if len(sx) >= 2:
        nn_list = []
        for i in range(len(sx)):
            d = np.hypot(sx - sx[i], sy - sy[i])
            d[i] = np.inf
            nn_list.append(float(np.min(d)))
        med_nn_m = float(np.median(nn_list))
    else:
        med_nn_m = 800.0

    core_dx = float(np.min(hx))
    core_dy = float(np.min(hy))
    sigma_hx = float(np.clip(max(1.2, float(cov_h) * 2.2 * med_nn_m / max(core_dx, 1.0)), 1.0, 14.0))
    sigma_hy = float(np.clip(max(1.2, float(cov_h) * 2.2 * med_nn_m / max(core_dy, 1.0)), 1.0, 14.0))
    sigma_vz = float(np.clip(max(0.6, float(cov_v) * 4.5), 0.5, 4.0))

    def _cov_apply(arr_3d: np.ndarray) -> np.ndarray:
        return gaussian_filter(arr_3d, sigma=(sigma_hx, sigma_hy, sigma_vz), mode="nearest")

    # Prepare per-station determinant apparent resistivity & phase observations mapped to mesh columns
    st_obs: list[dict[str, Any]] = []
    n_data_total = 0
    for st in data_3d["stations"]:
        freqs = np.asarray(st["frequency"], dtype=np.float64)
        Z = np.asarray(st["Z"], dtype=np.complex128)
        Z_err = np.asarray(st["Z_err"], dtype=np.float64)

        det_z = Z[:, 0, 0] * Z[:, 1, 1] - Z[:, 0, 1] * Z[:, 1, 0]
        z_det = np.sqrt(det_z)
        z_det = np.where(np.imag(z_det) < 0.0, -z_det, z_det)
        rho_obs = (0.2 / freqs) * (np.abs(z_det) ** 2)
        phs_obs = np.degrees(np.arctan2(np.imag(z_det), np.real(z_det)))

        # Fallback to off-diagonal geometric mean where det(Z) is ill-conditioned
        bad = (~np.isfinite(rho_obs)) | (rho_obs <= 0.0) | (~np.isfinite(phs_obs)) | (phs_obs <= 0.0) | (phs_obs >= 90.0)
        if np.any(bad):
            z_xy = Z[:, 0, 1]
            z_yx = -Z[:, 1, 0]
            z_gm = np.sqrt(np.maximum(np.abs(z_xy) * np.abs(z_yx), 1e-12))
            rho_gm = (0.2 / freqs) * (z_gm ** 2)
            phs_xy = np.degrees(np.arctan2(np.imag(z_xy), np.real(z_xy))) % 180.0
            phs_yx = np.degrees(np.arctan2(np.imag(z_yx), np.real(z_yx))) % 180.0
            phs_gm = 0.5 * (np.clip(phs_xy, 1.0, 89.0) + np.clip(phs_yx, 1.0, 89.0))
            rho_obs = np.where(bad, rho_gm, rho_obs)
            phs_obs = np.where(bad, phs_gm, phs_obs)

        valid = np.isfinite(rho_obs) & (rho_obs > 1e-3) & np.isfinite(phs_obs)
        if not np.any(valid):
            continue

        freqs = freqs[valid]
        rho_obs = rho_obs[valid]
        phs_obs = np.clip(phs_obs[valid], 1.0, 89.0)
        z_mag = np.sqrt(rho_obs * freqs / 0.2)
        z_err_sc = 0.5 * (Z_err[valid, 0, 1] + Z_err[valid, 1, 0])
        rel_err = np.clip(z_err_sc / np.maximum(z_mag, 1e-6), 0.025, 0.5)
        sig_log_rho = np.maximum(2.0 * rel_err / math.log(10.0), 0.025)
        sig_phs = np.maximum(np.degrees(rel_err), 1.5)

        d_obs = np.concatenate([np.log10(rho_obs), phs_obs])
        w_d = 1.0 / np.concatenate([sig_log_rho, sig_phs])
        ix_s = int(np.argmin(np.abs(x_centers - float(st["x_m"]))))
        iy_s = int(np.argmin(np.abs(y_centers - float(st["y_m"]))))

        st_obs.append({
            "site_key": st["site_key"],
            "ix": ix_s,
            "iy": iy_s,
            "freqs": freqs,
            "d_obs": d_obs,
            "w_d": w_d,
        })
        n_data_total += len(d_obs)

    if not st_obs or n_data_total == 0:
        raise ValueError("No valid MT observations available for 3D inversion.")

    m0_val = math.log10(max(float(initial_rho_ohmm), 1e-2))
    m_tilde = np.zeros((nx_e, ny_n, nz), dtype=np.float64)
    m_raw = np.full((nx_e, ny_n, nz), m0_val, dtype=np.float64)
    m_3d = m_raw.copy()
    eps_fd = 0.02
    layer_idx = np.arange(nz)
    n_cells = float(nx_e * ny_n * nz)

    def _eval_misfit(m_arr: np.ndarray) -> tuple[float, list[np.ndarray]]:
        sq_sum = 0.0
        preds: list[np.ndarray] = []
        for so in st_obs:
            m_col = m_arr[so["ix"], so["iy"], :]
            rho_col = 10.0 ** np.clip(m_col, -0.5, 5.5)
            _, ra, ph = pmt.forward_mt_1d(so["freqs"], rho_col, thicknesses)
            d_pred = np.concatenate([np.log10(np.maximum(ra, 1e-8)), ph])
            preds.append(d_pred)
            r_w = so["w_d"] * (so["d_obs"] - d_pred)
            sq_sum += float(np.dot(r_w, r_w))
        return math.sqrt(sq_sum / float(n_data_total)), preds

    def _eval_grad_tilde(m_arr: np.ndarray, m_t: np.ndarray, preds: list[np.ndarray], lam_val: float) -> np.ndarray:
        G_m = np.zeros((nx_e, ny_n, nz), dtype=np.float64)
        inv_nd = 2.0 / float(n_data_total)
        for so, d_pred in zip(st_obs, preds):
            m_col = m_arr[so["ix"], so["iy"], :]
            m_batch = np.repeat(m_col[None, :], nz, axis=0)
            m_batch[layer_idx, layer_idx] += eps_fd
            rho_batch = 10.0 ** np.clip(m_batch, -0.5, 5.5)
            _, ra_b, ph_b = pmt.forward_mt_1d_batch(so["freqs"], rho_batch, thicknesses)
            d_batch = np.concatenate([np.log10(np.maximum(ra_b, 1e-8)), ph_b], axis=1)
            J_s = ((d_batch - d_pred[None, :]) / eps_fd).T  # (n_d, nz)
            w2_res = (so["w_d"] ** 2) * (so["d_obs"] - d_pred)
            G_m[so["ix"], so["iy"], :] += -inv_nd * (J_s.T @ w2_res)
        return _cov_apply(G_m) + (2.0 * lam_val / n_cells) * m_t

    rms_curr, preds_curr = _eval_misfit(m_3d)
    lam = 0.08
    phi_curr = rms_curr ** 2 + lam * float(np.mean(m_tilde ** 2))
    rms_history: list[float] = [rms_curr]
    hist_rows: list[dict[str, Any]] = [{"iteration": 0, "rms": rms_curr, "lambda": lam, "phi_total": phi_curr}]

    if progress_cb:
        progress_cb(f"3D Inversion Iter 0/{int(max_iter)} | Initial RMS = {rms_curr:.3f} (ρ₀ = {initial_rho_ohmm:.1f} Ω·m)")

    g_prev: np.ndarray | None = None
    p_dir: np.ndarray | None = None
    stalled_cools = 0

    for it in range(1, max(1, int(max_iter)) + 1):
        g_curr = _eval_grad_tilde(m_3d, m_tilde, preds_curr, lam)
        g_norm2 = float(np.sum(g_curr * g_curr))
        if g_norm2 < 1e-20:
            break

        if g_prev is None or p_dir is None:
            p_dir = -g_curr
        else:
            prev_n2 = max(float(np.sum(g_prev * g_prev)), 1e-20)
            beta_pr = max(0.0, float(np.sum(g_curr * (g_curr - g_prev))) / prev_n2)
            p_dir = -g_curr + beta_pr * p_dir
            if float(np.sum(g_curr * p_dir)) >= 0.0:
                p_dir = -g_curr

        # Pre-compute smoothed search step in physical log10(rho) units and scale so max change <= 0.45 dec
        dm_unit = _cov_apply(p_dir)
        max_dm = float(np.max(np.abs(dm_unit)))
        if max_dm < 1e-12:
            break
        scale = 0.45 / max_dm
        step_tilde = p_dir * scale
        step_m = dm_unit * scale

        accepted = False
        best_alpha = 0.0
        best_phi = phi_curr
        best_rms = rms_curr
        best_preds = preds_curr
        best_m_tilde = m_tilde
        best_m_raw = m_raw
        best_m_3d = m_3d

        for alpha in (1.0, 0.5, 0.25, 0.12, 0.05, 0.02, 0.008):
            mt_trial = m_tilde + alpha * step_tilde
            mr_trial = m_raw + alpha * step_m
            m_trial = np.clip(mr_trial, -0.5, 5.5)
            rms_trial, preds_trial = _eval_misfit(m_trial)
            phi_trial = rms_trial ** 2 + lam * float(np.mean(mt_trial ** 2))
            if phi_trial < best_phi:
                accepted = True
                best_alpha = alpha
                best_phi = phi_trial
                best_rms = rms_trial
                best_preds = preds_trial
                best_m_tilde = mt_trial
                best_m_raw = mr_trial
                best_m_3d = m_trial
                if rms_trial < rms_curr * 0.96 or alpha <= 0.25:
                    break

        rms_prev = rms_curr
        if accepted:
            m_tilde = best_m_tilde
            m_raw = best_m_raw
            m_3d = best_m_3d
            rms_curr = best_rms
            preds_curr = best_preds
            phi_curr = best_phi
            g_prev = g_curr
        else:
            g_prev = None
            p_dir = None

        rms_history.append(rms_curr)
        hist_rows.append({"iteration": it, "rms": rms_curr, "lambda": lam, "phi_total": phi_curr})

        if progress_cb:
            progress_cb(
                f"3D Inversion Iter {it}/{int(max_iter)} | RMS = {rms_curr:.3f} "
                f"(target {target_rms:.2f}, α={best_alpha:.3g}, λ={lam:.2e})"
            )

        if rms_curr <= float(target_rms) and it >= 2:
            break

        # ModEM-style lambda cooling when progress slows
        if (not accepted) or ((rms_prev - rms_curr) < max(0.003, 0.004 * rms_prev)):
            if lam > 1e-6:
                lam *= 0.35
                phi_curr = rms_curr ** 2 + lam * float(np.mean(m_tilde ** 2))
                g_prev = None
                p_dir = None
                stalled_cools += 1
                if stalled_cools >= 6 and (rms_prev - rms_curr) < 5e-4:
                    break
            else:
                break
        else:
            stalled_cools = 0

    rho_inv_enz_td = 10.0 ** m_3d
    inv_rho_path = write_modem_rho(rho_inv_enz_td, mesh_spec, out_path / "modem_inverted.rho")
    hist_df = pd.DataFrame(hist_rows)
    hist_csv = out_path / "modem_3d_rms_history.csv"
    hist_df.to_csv(hist_csv, index=False, encoding="utf-8")

    conv_png = out_path / "modem_3d_convergence.png"
    fig_c = plot_3d_convergence(rms_history, target_rms=target_rms, save_path=conv_png)
    plt.close(fig_c)

    return {
        "inverted_rho_path": inv_rho_path,
        "rms_history": rms_history,
        "initial_rms": float(rms_history[0]),
        "final_rms": float(rms_history[-1]),
        "n_iterations": len(rms_history) - 1,
        "rms_csv": hist_csv,
        "convergence_png": conv_png,
        "rho_min_ohmm": float(np.min(rho_inv_enz_td)),
        "rho_max_ohmm": float(np.max(rho_inv_enz_td)),
    }
