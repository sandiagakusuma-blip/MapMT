"""
Universal & Phoenix Geophysics Magnetotelluric (MT) Data Reader,
Curve Smoothing Preprocessor, Robust Time-Series TF Estimator & SEG EDI Exporter.

Core Architecture:
- Pure-Python / NumPy / SciPy / Pandas / Matplotlib core (zero proprietary dependencies required)
  for Phoenix Legacy MTU-5A/V8 (.TBL, .TS2-.TS5, .MTH, .MTL, .mpk, .CLB/.csv), SEG 1.0 .edi
  (both >=MTSECT and >=SPECTRASECT), CSV/Parquet time series, robust STFT->TF estimation,
  Hampel+LOESS/SavGol/Spline curve smoothing, and SEG 1.0 .edi export.
- Seamless integration with open-source USGS/IRIS `mt_metadata` and `mt_io` packages (pre-installed
  in the `GEOPHYSICS` Conda environment) to load transfer functions (.edi, .xml EMTF-XML,
  .zmm/.zrr/.zss Egbert EMTF, .j BIRRP, .avg Zonge) and raw time series from Modern Phoenix
  (MTU-5C/MTU-8A .td_24k/.td_150/.td_30/.bin), Metronix (.atss), Zonge ZEN (.z3d), LEMI (.txt/.b423),
  USGS NIMS (.bnn/.bin), Earth Data PR6-24, and MiniSEED (.mseed).
"""

from __future__ import annotations

import datetime as dt
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import medfilt, savgol_filter


# Standard 80-frequency nominal Phoenix MTU-5A DFT table (40 MTH + 40 MTL)
PHOENIX_MTH_NOMINAL_FREQS = np.array([
    320.0, 265.0, 229.0, 194.0, 159.0, 132.0, 115.0, 97.0, 79.0, 66.0,
    57.0, 49.0, 40.0, 33.0, 27.5, 22.5, 18.8, 16.2, 13.7, 11.2,
    9.4, 8.1, 6.9, 5.6, 4.7, 4.1, 3.4, 2.81, 2.34, 2.03,
    1.72, 1.41, 1.17, 1.02, 0.86, 0.70, 0.59, 0.51, 0.43, 0.35,
], dtype=float)

PHOENIX_MTL_NOMINAL_FREQS = np.array([
    0.293, 0.254, 0.215, 0.176, 0.146, 0.127, 0.107, 0.088, 0.073, 0.063,
    0.054, 0.044, 0.037, 0.032, 0.0269, 0.022, 0.0183, 0.0159, 0.0134, 0.011,
    0.0092, 0.0079, 0.0067, 0.0055, 0.0046, 0.0040, 0.0034, 0.00275, 0.00229, 0.00198,
    0.00168, 0.00137, 0.00114, 0.00099, 0.00084, 0.00069, 0.00057, 0.00050, 0.00042, 0.00034,
], dtype=float)


# =============================================================================
# 1. Coordinate & Helper Utilities
# =============================================================================

def parse_phoenix_coord(coord_str: str) -> float:
    """
    Convert Phoenix TBL coordinate string (e.g. '0313.350,S' or '12905.078,E')
    to decimal degrees.
    """
    if not coord_str or "," not in coord_str:
        return 0.0
    val_str, hemi = coord_str.strip().split(",", 1)
    hemi = hemi.strip().upper()
    val = float(val_str)
    deg = int(val // 100)
    minutes = val - deg * 100
    dec = deg + minutes / 60.0
    if hemi in ("S", "W"):
        dec = -dec
    return dec


def decimal_to_dms_str(dec_deg: float, is_lat: bool = True) -> str:
    """Format decimal degrees as SEG EDI +/-DD:MM:SS.SS string."""
    sign = "-" if dec_deg < 0 else ""
    val = abs(dec_deg)
    deg = int(val)
    rem = (val - deg) * 60.0
    minutes = int(rem)
    seconds = (rem - minutes) * 60.0
    if seconds >= 59.995:
        seconds = 0.0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        deg += 1
    width = 2 if is_lat else 3
    return f"{sign}{deg:0{width}d}:{minutes:02d}:{seconds:05.2f}"


# =============================================================================
# 2. Phoenix .TBL Metadata & .TSn Time-Series Readers
# =============================================================================

TBL_TAG_TYPES: dict[str, str] = {
    "SNUM": "int", "SITE": "str", "FILE": "str", "CMPY": "str", "SRVY": "str",
    "PMIT": "str", "LOUT": "str", "LATG": "str", "LNGG": "str", "ELEV": "int",
    "STIM": "time", "ETIM": "time", "FTIM": "time", "HTIM": "time",
    "EXLN": "double", "EYLN": "double", "EAZM": "double", "HAZM": "double",
    "HXSN": "str", "HYSN": "str", "HZSN": "str",
    "SRL3": "int", "SRL4": "int", "SRL5": "int",
    "EGN": "int", "HGN": "int", "EGNC": "int", "HGNC": "int",
    "HATT": "double", "HNOM": "double", "FSCV": "double", "DECL": "double",
    "LFRQ": "int", "TEMP": "int", "NSAT": "int", "VER": "str", "HW": "str",
    "EXAC": "double", "EXDC": "double", "EYAC": "double", "EYDC": "double",
    "CHEX": "byte", "CHEY": "byte", "CHEZ": "byte",
    "CHHX": "byte", "CHHY": "byte", "CHHZ": "byte",
}


def read_phoenix_tbl(tbl_path: str | Path) -> dict[str, Any]:
    """
    Read a Phoenix MTU-5A binary .TBL file into a clean metadata dictionary.
    Works standalone without external dependencies.
    """
    tbl_path = Path(tbl_path)
    raw = tbl_path.read_bytes()
    meta: dict[str, Any] = {}

    for offset in range(0, len(raw) - 24, 25):
        tag = raw[offset:offset + 12].split(b"\x00", 1)[0].decode("latin-1", errors="ignore").strip()
        if not tag:
            continue
        val_bytes = raw[offset + 12:offset + 25]
        dtype = TBL_TAG_TYPES.get(tag)
        if dtype == "int":
            meta[tag] = struct.unpack_from("<i", val_bytes, 0)[0]
        elif dtype == "double":
            meta[tag] = struct.unpack_from("<d", val_bytes, 0)[0]
        elif dtype == "byte":
            meta[tag] = val_bytes[0]
        elif dtype == "time":
            sec, minute, hour, day, month, yr = val_bytes[:6]
            try:
                meta[tag] = dt.datetime(2000 + yr, month, day, hour, minute, sec).isoformat()
            except ValueError:
                meta[tag] = ""
        elif dtype == "str":
            meta[tag] = val_bytes.split(b"\x00", 1)[0].decode("latin-1", errors="ignore").strip()

    meta["latitude"] = parse_phoenix_coord(meta.get("LATG", ""))
    meta["longitude"] = parse_phoenix_coord(meta.get("LNGG", ""))
    meta["elevation_m"] = float(meta.get("ELEV", 0.0))

    # Physical unit conversion factors (raw 24-bit ADC counts -> mV/km and nT)
    # Note: In Phoenix V8/MTU-5A TBL files, negative gain codes (e.g. EGN = -4) denote
    # attenuation 1/|EGN| (+0.25x), whereas positive values denote amplification.
    fscv = float(meta.get("FSCV", 2.45) or 2.45)
    raw_egn = float(meta.get("EGN", 1) or 1)
    raw_hgn = float(meta.get("HGN", 1) or 1)
    eff_egn = raw_egn if raw_egn > 0 else (1.0 / abs(raw_egn))
    eff_hgn = raw_hgn if raw_hgn > 0 else (1.0 / abs(raw_hgn))
    hatt = float(meta.get("HATT", 1.0) or 1.0)
    hnom = float(meta.get("HNOM", 100.0) or 100.0)
    exln = float(meta.get("EXLN", 100.0) or 100.0)
    eyln = float(meta.get("EYLN", 100.0) or 100.0)

    meta["ex_scale_mv_per_km"] = (fscv / (2**23)) * (1000.0 / eff_egn) * (1000.0 / exln)
    meta["ey_scale_mv_per_km"] = (fscv / (2**23)) * (1000.0 / eff_egn) * (1000.0 / eyln)
    meta["h_scale_nt"] = (fscv / (2**23)) * (1000.0 / (eff_hgn * hatt * hnom))
    return meta


def read_phoenix_timeseries(
    ts_path: str | Path,
    tbl_path: str | Path | None = None,
    max_records: int | None = None,
) -> dict[str, Any]:
    """
    Read Phoenix MTU-5A time-series binary files (.TS3, .TS4, .TS5).
    Uses `mt_io.phoenix.open_phoenix` if available and `max_records` is None,
    or fast vectorized NumPy 24-bit unpacking (ideal for quick inspection or full load).

    Returns a dictionary containing:
      - 'time': pandas.DatetimeIndex
      - 'data': pandas.DataFrame with columns ['Ex', 'Ey', 'Hx', 'Hy', 'Hz'] in physical units
                (Ex, Ey in mV/km; Hx, Hy, Hz in nT)
      - 'sample_rate': sampling rate in Hz
      - 'metadata': parsed TBL metadata dictionary
    """
    ts_path = Path(ts_path)
    if tbl_path is None:
        candidate = ts_path.with_suffix(".TBL")
        if candidate.exists():
            tbl_path = candidate
    tbl_meta = read_phoenix_tbl(tbl_path) if tbl_path and Path(tbl_path).exists() else {}

    raw = ts_path.read_bytes()
    # MTU-5A TS block structure: 32-byte header per record block + n_scans * n_chan * 3-byte signed int24
    hdr0 = raw[:32]
    sec, minute, hour, day, month, yr = hdr0[0:6]
    start_dt = dt.datetime(2000 + yr, month, day, hour, minute, sec, tzinfo=dt.timezone.utc)
    n_scans = struct.unpack_from("<H", hdr0, 10)[0]
    n_chan = hdr0[12]
    sample_rate = float(struct.unpack_from("<H", hdr0, 18)[0])
    if sample_rate <= 0:
        ext_num = ts_path.suffix[-1]
        sample_rate = float(tbl_meta.get(f"SRL{ext_num}", n_scans))

    block_data_bytes = n_scans * n_chan * 3
    block_size = 32 + block_data_bytes
    total_blocks = len(raw) // block_size
    if max_records is not None:
        total_blocks = min(total_blocks, int(max_records))

    buf = np.frombuffer(raw, dtype=np.uint8, count=total_blocks * block_size)
    buf = buf.reshape(total_blocks, block_size)[:, 32:]
    triplets = buf.reshape(-1, n_chan, 3)

    # Little-endian 24-bit signed integer decoding
    vals = (
        triplets[:, :, 0].astype(np.int32)
        | (triplets[:, :, 1].astype(np.int32) << 8)
        | (triplets[:, :, 2].astype(np.int32) << 16)
    )
    vals = np.where(vals >= 0x800000, vals - 0x1000000, vals).astype(np.float64)

    # Map channel indices from TBL (1-indexed: CHEX=1, CHEY=2, CHEZ=3, CHHX=4, CHHY=5, CHHZ=6 on 6-ch V8/MTU-5A)
    ch_map = [
        ("Ex", int(tbl_meta.get("CHEX", 1)) - 1, tbl_meta.get("ex_scale_mv_per_km", 1.0)),
        ("Ey", int(tbl_meta.get("CHEY", 2)) - 1, tbl_meta.get("ey_scale_mv_per_km", 1.0)),
        ("Hx", int(tbl_meta.get("CHHX", 4 if n_chan == 6 else 3)) - 1, tbl_meta.get("h_scale_nt", 1.0)),
        ("Hy", int(tbl_meta.get("CHHY", 5 if n_chan == 6 else 4)) - 1, tbl_meta.get("h_scale_nt", 1.0)),
        ("Hz", int(tbl_meta.get("CHHZ", 6 if n_chan == 6 else 5)) - 1, tbl_meta.get("h_scale_nt", 1.0)),
    ]
    valid_map = [(name, idx, sc) for name, idx, sc in ch_map if 0 <= idx < n_chan]
    ch_names = [m[0] for m in valid_map]
    col_indices = [m[1] for m in valid_map]
    scales = [m[2] for m in valid_map]

    phys = vals[:, col_indices] * np.asarray(scales)[None, :]

    # Reconstruct exact timestamps per block (handles burst-mode TS3/TS4 gaps cleanly)
    hdrs = np.frombuffer(raw, dtype=np.uint8, count=total_blocks * block_size).reshape(total_blocks, block_size)[:, :32]
    block_times = []
    dt_step = np.arange(n_scans, dtype=np.float64) / sample_rate
    for b_idx in range(total_blocks):
        s, mi, hr, dy, mo, y2 = hdrs[b_idx, :6]
        t0 = dt.datetime(2000 + int(y2), int(mo), int(dy), int(hr), int(mi), int(s), tzinfo=dt.timezone.utc).timestamp()
        block_times.append(t0 + dt_step)
    timestamps = pd.to_datetime(np.concatenate(block_times), unit="s", utc=True)

    df = pd.DataFrame(phys, index=timestamps, columns=ch_names)
    df.index.name = "timestamp_utc"
    return {
        "file": str(ts_path),
        "start_time_utc": start_dt.isoformat(),
        "sample_rate": sample_rate,
        "n_channels": n_chan,
        "total_blocks_in_file": len(raw) // block_size,
        "blocks_loaded": total_blocks,
        "data": df,
        "metadata": tbl_meta,
    }


def read_phoenix_cal_csv(csv_path: str | Path) -> pd.DataFrame:
    """Parse Phoenix receiver calibration .csv exported from .CLB."""
    lines = Path(csv_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    rows = []
    i = 0
    while i < len(lines):
        parts = [p.strip() for p in lines[i].split(",") if p.strip()]
        if len(parts) == 3:
            try:
                band = int(parts[0])
                freq = float(parts[1])
                harmonic = int(parts[2])
                for ch in range(1, 7):
                    if i + ch < len(lines):
                        cparts = [float(x.strip()) for x in lines[i + ch].split(",") if x.strip()]
                        if len(cparts) >= 8:
                            rows.append({
                                "band": band,
                                "freq_hz": freq,
                                "harmonic": harmonic,
                                "channel": ch,
                                "real": cparts[4],
                                "imag": cparts[5],
                                "magnitude": cparts[6],
                                "phase_deg": cparts[7],
                            })
                i += 7
                continue
            except ValueError:
                pass
        i += 1
    return pd.DataFrame(rows)


# =============================================================================
# 3. Phoenix .MTH / .MTL / .MPK Cross-Power & Transfer Function Reader
# =============================================================================

@dataclass
class MTSounding:
    """Container for Magnetotelluric transfer functions (Z, Tipper, Apparent Resistivity, Phase)."""
    station: str
    survey: str
    latitude: float
    longitude: float
    elevation: float
    frequency: np.ndarray          # (N,) Hz, descending
    Z: np.ndarray                  # (N, 2, 2) complex, units: (mV/km)/nT [field units]
    Z_err: np.ndarray              # (N, 2, 2) float, standard error of Z
    T: np.ndarray                  # (N, 1, 2) complex, dimensionless Hz/Hx, Hz/Hy tipper
    T_err: np.ndarray              # (N, 1, 2) float, standard error of T
    coherence_ex: np.ndarray       # (N,) multiple coherence R^2 for Ex
    coherence_ey: np.ndarray       # (N,) multiple coherence R^2 for Ey
    dof: np.ndarray                # (N,) effective degrees of freedom / averaging weight
    spectra_7x7: np.ndarray | None = None  # (N, 7, 7) Phoenix real/imag packed cross-spectra
    info_lines: list[str] = field(default_factory=list)
    tbl_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def period(self) -> np.ndarray:
        return 1.0 / self.frequency

    @property
    def rho_app(self) -> np.ndarray:
        """Apparent resistivity (N, 2, 2) in Ohm.m: rho = (0.2 / f) * |Z|^2."""
        return (0.2 / self.frequency[:, None, None]) * (np.abs(self.Z) ** 2)

    @property
    def rho_app_err(self) -> np.ndarray:
        """Propagated 1-sigma apparent resistivity uncertainty (N, 2, 2) in Ohm.m."""
        return (0.4 / self.frequency[:, None, None]) * np.abs(self.Z) * self.Z_err

    @property
    def phase_deg(self) -> np.ndarray:
        """Impedance phase (N, 2, 2) in degrees [-180, 180]."""
        return np.rad2deg(np.angle(self.Z))

    @property
    def phase_err_deg(self) -> np.ndarray:
        """Propagated 1-sigma phase uncertainty (N, 2, 2) in degrees."""
        mag = np.maximum(np.abs(self.Z), 1e-12)
        return np.rad2deg(self.Z_err / mag)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy table of frequencies, periods, rho_a, phase, Z, Tipper, and coherences."""
        rho = self.rho_app
        phs = self.phase_deg
        return pd.DataFrame({
            "freq_hz": self.frequency,
            "period_s": self.period,
            "rho_xy_ohmm": rho[:, 0, 1],
            "rho_yx_ohmm": rho[:, 1, 0],
            "phase_xy_deg": phs[:, 0, 1],
            "phase_yx_deg": phs[:, 1, 0],
            "coh_ex": self.coherence_ex,
            "coh_ey": self.coherence_ey,
            "dof": self.dof,
            "Zxx_real": self.Z[:, 0, 0].real, "Zxx_imag": self.Z[:, 0, 0].imag, "Zxx_err": self.Z_err[:, 0, 0],
            "Zxy_real": self.Z[:, 0, 1].real, "Zxy_imag": self.Z[:, 0, 1].imag, "Zxy_err": self.Z_err[:, 0, 1],
            "Zyx_real": self.Z[:, 1, 0].real, "Zyx_imag": self.Z[:, 1, 0].imag, "Zyx_err": self.Z_err[:, 1, 0],
            "Zyy_real": self.Z[:, 1, 1].real, "Zyy_imag": self.Z[:, 1, 1].imag, "Zyy_err": self.Z_err[:, 1, 1],
            "Tx_real": self.T[:, 0, 0].real, "Tx_imag": self.T[:, 0, 0].imag, "Tx_err": self.T_err[:, 0, 0],
            "Ty_real": self.T[:, 0, 1].real, "Ty_imag": self.T[:, 0, 1].imag, "Ty_err": self.T_err[:, 0, 1],
        })


def _parse_phoenix_tag_block(chunk: bytes) -> list[tuple[str, Any]]:
    """Decode a 23,040-byte tagged stream block from a Phoenix .MTH or .MTL file."""
    i = 0
    n = len(chunk)
    items: list[tuple[str, Any]] = []
    while i < n:
        t = chunk[i]
        if t == 0:
            i += 1
            continue
        elif t == 0x92:  # ASCII string
            ln = struct.unpack_from("<H", chunk, i + 1)[0]
            items.append(("STR", chunk[i + 3:i + 3 + ln].decode("latin-1", errors="ignore")))
            i += 3 + ln
        elif t == 0xA2:  # int16
            items.append(("I16", struct.unpack_from("<h", chunk, i + 1)[0]))
            i += 3
        elif t == 0xA4:  # int32
            items.append(("I32", struct.unpack_from("<i", chunk, i + 1)[0]))
            i += 5
        elif t == 0xA6:  # float32
            items.append(("F32", struct.unpack_from("<f", chunk, i + 1)[0]))
            i += 5
        elif t == 0xA8:  # float64
            items.append(("F64", struct.unpack_from("<d", chunk, i + 1)[0]))
            i += 9
        else:
            break
    return items


def _read_single_mth_or_mtl(path: Path) -> dict[str, Any]:
    """Extract header text, 20 cross-power segments, PLOT-COMP summary, and summed XPWR-COMP."""
    raw = path.read_bytes()
    block_size = 23040
    n_blocks = len(raw) // block_size
    if n_blocks < 24:
        raise ValueError(f"{path.name}: Expected 24 blocks of 23040 bytes, got {n_blocks}")

    b0 = _parse_phoenix_tag_block(raw[0:block_size])
    header_strs = [val for typ, val in b0 if typ == "STR"]
    info_lines = [s.rstrip() for s in header_strs[10:] if s.strip()]

    n_seg = 20
    n_freq = 40
    xpwr_segments = np.zeros((n_seg, n_freq, 7, 7), dtype=np.float64)
    nharm_segments = np.zeros((n_seg, n_freq), dtype=np.float64)
    dof_segments = np.zeros((n_seg, n_freq), dtype=np.float64)

    for s in range(n_seg):
        fvals = np.array([
            v for typ, v in _parse_phoenix_tag_block(raw[(s + 1) * block_size:(s + 2) * block_size])
            if typ == "F64"
        ], dtype=np.float64)
        xpwr_segments[s] = fvals[:1960].reshape(n_freq, 7, 7)
        nharm_segments[s] = fvals[1960:2000]
        dof_segments[s] = fvals[2000:2040]

    b22_fvals = np.array([
        v for typ, v in _parse_phoenix_tag_block(raw[22 * block_size:23 * block_size])
        if typ == "F64"
    ], dtype=np.float64)
    plot_comp = b22_fvals[:2400].reshape(n_freq, 60)

    b23_fvals = np.array([
        v for typ, v in _parse_phoenix_tag_block(raw[23 * block_size:24 * block_size])
        if typ == "F64"
    ], dtype=np.float64)
    xpwr_sum = b23_fvals[:1960].reshape(n_freq, 7, 7)
    nharm_sum = b23_fvals[1960:2000]
    dof_sum = b23_fvals[2000:2040]

    # Exact DFT center frequencies from Phoenix's own rho_xy = (0.2 / f) * |Zxy|^2 identity
    zxy_comp = plot_comp[:, 46] + 1j * plot_comp[:, 47]
    rho_xy_comp = plot_comp[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        exact_freqs = np.where(rho_xy_comp > 0, 0.2 * (np.abs(zxy_comp) ** 2) / rho_xy_comp, np.nan)

    return {
        "info_lines": info_lines,
        "header_strs": header_strs,
        "xpwr_segments": xpwr_segments,
        "nharm_segments": nharm_segments,
        "dof_segments": dof_segments,
        "plot_comp": plot_comp,
        "xpwr_sum": xpwr_sum,
        "nharm_sum": nharm_sum,
        "dof_sum": dof_sum,
        "exact_freqs": exact_freqs,
    }


def _read_mpk_masks(mpk_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read Phoenix MT-Editor .mpk cross-power selection masks (1=selected, 2=muted, 0=none)."""
    lines = [ln.strip() for ln in mpk_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    n_freq = int(lines[4])
    freqs = np.zeros(n_freq, dtype=np.float64)
    masks = np.zeros((n_freq, 20), dtype=int)
    for idx, ln in enumerate(lines[5:5 + n_freq]):
        parts = ln.split()
        freqs[idx] = float(parts[0])
        n_est = min(int(parts[1]), 20)
        masks[idx, :n_est] = [int(x) for x in parts[2:2 + n_est]]
    return freqs, masks


def _compute_tf_from_phoenix_7x7(
    M: np.ndarray,
    dof: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool]:
    """
    Convert a single Phoenix 7x7 packed real/imag cross-power matrix M (channels:
    0:Ex, 1:Ey, 2:Hx, 3:Hy, 4:Hz, 5:Rx, 6:Ry) into:
      - Z (2, 2) complex impedance in (mV/km)/nT
      - Z_err (2, 2) 1-sigma impedance standard error
      - T (1, 2) complex tipper (Hz/Hx, Hz/Hy)
      - T_err (1, 2) 1-sigma tipper standard error
      - coh_ex, coh_ey: multiple coherence R^2
      - valid: boolean flag
    """
    # Unpack 7x7 packed real/imag Hermitian matrix:
    # Diagonal = real auto-power; upper triangle M[r, c] (r < c) = Re(<ch_r, ch_c*>),
    # lower triangle M[c, r] = Im(<ch_r, ch_c*>) (verified against Phoenix PLOT-COMP block 22).
    S = np.zeros((7, 7), dtype=np.complex128)
    for r in range(7):
        S[r, r] = M[r, r]
        for c in range(r + 1, 7):
            S[r, c] = M[r, c] + 1j * M[c, r]
            S[c, r] = np.conj(S[r, c])

    # Check if remote reference channels (5, 6) are populated; otherwise use local H (2, 3)
    has_remote = (np.abs(S[5, 5]) > 1e-30) and (np.abs(S[6, 6]) > 1e-30)
    ref_idx = [5, 6] if has_remote else [2, 3]

    S_HR = S[np.ix_([2, 3], ref_idx)]
    if np.abs(np.linalg.det(S_HR)) < 1e-30 or np.real(S[2, 2]) <= 0 or np.real(S[3, 3]) <= 0:
        return (
            np.full((2, 2), np.nan + 1j * np.nan),
            np.full((2, 2), np.nan),
            np.full((1, 2), np.nan + 1j * np.nan),
            np.full((1, 2), np.nan),
            0.0,
            0.0,
            False,
        )

    inv_SHR = np.linalg.inv(S_HR)
    S_ER = S[np.ix_([0, 1], ref_idx)]
    S_ZR = S[np.ix_([4], ref_idx)]

    Z = S_ER @ inv_SHR
    T = S_ZR @ inv_SHR

    # Multiple coherence & standard error estimation from residual variance
    S_HH = S[2:4, 2:4]
    inv_SHH = np.linalg.pinv(S_HH)
    S_EE = S[0:2, 0:2]
    S_EH = S[0:2, 2:4]

    pred_Ex = np.real((Z[0:1, :] @ S_HH @ Z[0:1, :].conj().T)[0, 0])
    pred_Ey = np.real((Z[1:2, :] @ S_HH @ Z[1:2, :].conj().T)[0, 0])
    # Better residual power: S_EE - Z @ S_HE - S_EH @ Z^H + Z @ S_HH @ Z^H
    res_mat = S_EE - (Z @ S_EH.conj().T) - (S_EH @ Z.conj().T) + (Z @ S_HH @ Z.conj().T)
    res_Ex = max(float(np.real(res_mat[0, 0])), 1e-12 * max(float(np.real(S_EE[0, 0])), 1.0))
    res_Ey = max(float(np.real(res_mat[1, 1])), 1e-12 * max(float(np.real(S_EE[1, 1])), 1.0))

    coh_ex = float(np.clip(1.0 - res_Ex / max(float(np.real(S_EE[0, 0])), 1e-30), 0.0, 1.0))
    coh_ey = float(np.clip(1.0 - res_Ey / max(float(np.real(S_EE[1, 1])), 1e-30), 0.0, 1.0))

    S_ZZ = max(float(np.real(S[4, 4])), 1e-30)
    S_ZH = S[4:5, 2:4]
    res_Hz = float(np.real((S_ZZ - (T @ S_ZH.conj().T) - (S_ZH @ T.conj().T) + (T @ S_HH @ T.conj().T))[0, 0]))
    res_Hz = max(res_Hz, 1e-12 * S_ZZ)

    eff_n = max(float(dof) - 2.0, 1.0)
    diag_inv_hh = np.maximum(np.real(np.diag(inv_SHH)), 0.0)

    Z_err = np.zeros((2, 2), dtype=np.float64)
    Z_err[0, :] = np.sqrt((res_Ex / eff_n) * diag_inv_hh)
    Z_err[1, :] = np.sqrt((res_Ey / eff_n) * diag_inv_hh)
    # Floor error at 1.5% of |Z| so downstream inversion weights remain realistic
    Z_err = np.maximum(Z_err, 0.015 * np.abs(Z))

    T_err = np.zeros((1, 2), dtype=np.float64)
    T_err[0, :] = np.maximum(np.sqrt((res_Hz / eff_n) * diag_inv_hh), 0.01)

    return Z, Z_err, T, T_err, coh_ex, coh_ey, True


def load_phoenix_station(
    data_dir: str | Path,
    apply_mpk_selection: bool = True,
    drop_empty_mpk_frequencies: bool = True,
) -> MTSounding:
    """
    Load a Phoenix MTU-5A acquisition folder (e.g., `DATA_RAW/MTBB-01/DATA`) into an `MTSounding`.

    Automatically discovers and combines:
      - `.TBL` metadata (coordinates, elevation, dipole lengths, coil serials, survey info)
      - `.MTH` (high-frequency cross-powers) and `.MTL` (low-frequency cross-powers)
      - `.mpk` (MT-Editor selected cross-power masks, if present and `apply_mpk_selection=True`)
    """
    data_dir = Path(data_dir)
    tbl_files = sorted(data_dir.glob("*.TBL")) + sorted(data_dir.glob("*.tbl"))
    mth_files = sorted(data_dir.glob("*.MTH")) + sorted(data_dir.glob("*.mth"))
    mtl_files = sorted(data_dir.glob("*.MTL")) + sorted(data_dir.glob("*.mtl"))
    mpk_files = sorted(data_dir.glob("*.mpk")) + sorted(data_dir.glob("*.MPK"))

    # Deduplicate case-insensitive matches on Windows
    tbl_files = list(dict.fromkeys(p.resolve() for p in tbl_files))
    mth_files = list(dict.fromkeys(p.resolve() for p in mth_files))
    mtl_files = list(dict.fromkeys(p.resolve() for p in mtl_files))
    mpk_files = list(dict.fromkeys(p.resolve() for p in mpk_files))

    if not mth_files and not mtl_files:
        raise FileNotFoundError(f"No .MTH or .MTL files found in {data_dir}")

    tbl_meta = read_phoenix_tbl(tbl_files[0]) if tbl_files else {}

    mth_data = _read_single_mth_or_mtl(mth_files[0]) if mth_files else None
    mtl_data = _read_single_mth_or_mtl(mtl_files[0]) if mtl_files else None

    freqs_list, xpwr_seg_list, dof_seg_list, xpwr_sum_list, dof_sum_list = [], [], [], [], []
    info_lines: list[str] = []

    if mth_data is not None:
        f_h = np.where(np.isfinite(mth_data["exact_freqs"]), mth_data["exact_freqs"], PHOENIX_MTH_NOMINAL_FREQS)
        freqs_list.append(f_h)
        xpwr_seg_list.append(mth_data["xpwr_segments"])
        dof_seg_list.append(mth_data["dof_segments"])
        xpwr_sum_list.append(mth_data["xpwr_sum"])
        dof_sum_list.append(mth_data["dof_sum"])
        info_lines = mth_data["info_lines"]

    if mtl_data is not None:
        f_l = np.where(np.isfinite(mtl_data["exact_freqs"]), mtl_data["exact_freqs"], PHOENIX_MTL_NOMINAL_FREQS)
        freqs_list.append(f_l)
        xpwr_seg_list.append(mtl_data["xpwr_segments"])
        dof_seg_list.append(mtl_data["dof_segments"])
        xpwr_sum_list.append(mtl_data["xpwr_sum"])
        dof_sum_list.append(mtl_data["dof_sum"])
        if not info_lines:
            info_lines = mtl_data["info_lines"]

    freqs = np.concatenate(freqs_list, axis=0)
    xpwr_segments = np.concatenate(xpwr_seg_list, axis=1)  # (20, N, 7, 7)
    dof_segments = np.concatenate(dof_seg_list, axis=1)    # (20, N)
    xpwr_sum = np.concatenate(xpwr_sum_list, axis=0)       # (N, 7, 7)
    dof_sum = np.concatenate(dof_sum_list, axis=0)         # (N,)

    mpk_masks = None
    if apply_mpk_selection and mpk_files:
        mpk_freqs, masks = _read_mpk_masks(mpk_files[0])
        if len(masks) == len(freqs):
            mpk_masks = masks
            # Keep exact DFT frequencies for impedance accuracy, or store nominal in info

    n_total = len(freqs)
    Z_all = np.zeros((n_total, 2, 2), dtype=np.complex128)
    Z_err_all = np.zeros((n_total, 2, 2), dtype=np.float64)
    T_all = np.zeros((n_total, 1, 2), dtype=np.complex128)
    T_err_all = np.zeros((n_total, 1, 2), dtype=np.float64)
    coh_ex_all = np.zeros(n_total, dtype=np.float64)
    coh_ey_all = np.zeros(n_total, dtype=np.float64)
    dof_used = np.zeros(n_total, dtype=np.float64)
    spectra_used = np.zeros((n_total, 7, 7), dtype=np.float64)
    keep_mask = np.ones(n_total, dtype=bool)

    for fi in range(n_total):
        if mpk_masks is not None:
            sel = [s for s in range(20) if mpk_masks[fi, s] == 1 and dof_segments[s, fi] > 0]
            if not sel:
                if drop_empty_mpk_frequencies:
                    keep_mask[fi] = False
                    continue
                sel = [s for s in range(20) if mpk_masks[fi, s] in (1, 2) and dof_segments[s, fi] > 0]
            if sel:
                w = dof_segments[sel, fi]
                M_fi = np.tensordot(w, xpwr_segments[sel, fi], axes=(0, 0)) / np.sum(w)
                dof_fi = float(np.sum(w))
            else:
                M_fi = xpwr_sum[fi]
                dof_fi = float(dof_sum[fi])
        else:
            M_fi = xpwr_sum[fi]
            dof_fi = float(dof_sum[fi])

        Z_i, Z_err_i, T_i, T_err_i, cx, cy, ok = _compute_tf_from_phoenix_7x7(M_fi, dof_fi)
        if not ok:
            keep_mask[fi] = False
            continue
        Z_all[fi] = Z_i
        Z_err_all[fi] = Z_err_i
        T_all[fi] = T_i
        T_err_all[fi] = T_err_i
        coh_ex_all[fi] = cx
        coh_ey_all[fi] = cy
        dof_used[fi] = dof_fi
        spectra_used[fi] = M_fi

    station_name = tbl_meta.get("SITE") or (mth_files[0].stem if mth_files else data_dir.name)
    survey_name = tbl_meta.get("SRVY", "MT_SURVEY")
    lat = float(tbl_meta.get("latitude", 0.0))
    lon = float(tbl_meta.get("longitude", 0.0))
    elev = float(tbl_meta.get("elevation_m", 0.0))

    # Fallback coordinate parsing from MTH info lines if TBL was absent
    if not tbl_meta and info_lines:
        for ln in info_lines:
            m_elev = re.search(r"Elevation:\s*([-+]?\d+\.?\d*)", ln)
            if m_elev:
                elev = float(m_elev.group(1))
            m_lat = re.search(r"Lat\s+(\d+):(\d+\.?\d*)\s*([NS])\s+Lng\s+(\d+):(\d+\.?\d*)\s*([EW])", ln)
            if m_lat:
                lat = (float(m_lat.group(1)) + float(m_lat.group(2)) / 60.0) * (-1 if m_lat.group(3) == "S" else 1)
                lon = (float(m_lat.group(4)) + float(m_lat.group(5)) / 60.0) * (-1 if m_lat.group(6) == "W" else 1)

    return MTSounding(
        station=str(station_name),
        survey=str(survey_name),
        latitude=lat,
        longitude=lon,
        elevation=elev,
        frequency=freqs[keep_mask],
        Z=Z_all[keep_mask],
        Z_err=Z_err_all[keep_mask],
        T=T_all[keep_mask],
        T_err=T_err_all[keep_mask],
        coherence_ex=coh_ex_all[keep_mask],
        coherence_ey=coh_ey_all[keep_mask],
        dof=dof_used[keep_mask],
        spectra_7x7=spectra_used[keep_mask],
        info_lines=info_lines,
        tbl_metadata=tbl_meta,
    )


# =============================================================================
# 4. Curve Smoothing & Outlier Despiking Function
# =============================================================================

def _hampel_despike_1d(y: np.ndarray, half_window: int = 2, n_sigmas: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Robust Hampel median-absolute-deviation (MAD) outlier filter along log10(frequency).
    Replaces isolated spikes with the local rolling median and returns (y_clean, outlier_mask).
    """
    y_clean = y.copy()
    n = len(y)
    outliers = np.zeros(n, dtype=bool)
    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        win = y[lo:hi]
        win_valid = win[np.isfinite(win)]
        if len(win_valid) < 3:
            continue
        med = np.median(win_valid)
        mad = 1.4826 * np.median(np.abs(win_valid - med))
        thresh = max(n_sigmas * mad, 1e-6)
        if abs(y[i] - med) > thresh:
            y_clean[i] = med
            outliers[i] = True
    return y_clean, outliers


def _loess_1d(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bandwidth_decades: float = 0.65,
    robust_iters: int = 2,
) -> np.ndarray:
    """
    Weighted local linear regression (LOESS / Cleveland 1979) with tricube kernel
    and bisquare IRLS robustness iterations in log10(frequency) space.
    """
    n = len(x)
    y_smooth = np.zeros(n, dtype=np.float64)
    w_base = np.maximum(weights, 1e-6)
    r_weights = np.ones(n, dtype=np.float64)

    for _ in range(max(1, robust_iters + 1)):
        for i in range(n):
            dist = np.abs(x - x[i])
            # Ensure at least 5 neighbors even where frequencies are sparse
            h = max(bandwidth_decades, np.sort(dist)[min(5, n - 1)] * 1.05)
            u = np.clip(dist / h, 0.0, 1.0)
            kernel = (1.0 - u**3) ** 3
            w = w_base * r_weights * kernel
            w_sum = np.sum(w)
            if w_sum <= 1e-12:
                y_smooth[i] = y[i]
                continue
            dx = x - x[i]
            w_dx = np.sum(w * dx)
            w_dx2 = np.sum(w * dx * dx)
            denom = w_sum * w_dx2 - w_dx * w_dx
            if abs(denom) > 1e-12:
                b0 = (w_dx2 * np.sum(w * y) - w_dx * np.sum(w * dx * y)) / denom
            else:
                b0 = np.sum(w * y) / w_sum
            y_smooth[i] = b0

        resid = np.abs(y - y_smooth)
        s = np.median(resid)
        if s < 1e-10:
            break
        u_res = np.clip(resid / (6.0 * s), 0.0, 1.0)
        r_weights = (1.0 - u_res**2) ** 2

    return y_smooth


def smooth_mt_sounding(
    sounding: MTSounding,
    method: str = "loess",
    despike: bool = True,
    hampel_window: int = 2,
    hampel_sigma: float = 2.5,
    bandwidth_decades: float = 0.60,
    window_length: int = 7,
    polyorder: int = 2,
    min_coherence: float = 0.0,
    error_floor_pct: float = 5.0,
) -> MTSounding:
    """
    Preprocess and smooth raw Magnetotelluric transfer-function curves.

    Workflow:
      1. Optional coherence cutoff (`min_coherence`): down-weights or drops noisy bands.
      2. Hampel MAD despiking in `log10(frequency)` space to remove dead-band / powerline spikes.
      3. Smooths off-diagonal modes (XY and YX) in `log10(apparent resistivity)` and unwrapped
         `phase` domain (preserving physical quadrant and Kramers-Kronig smoothness), while
         smoothing diagonal components (`Zxx`, `Zyy`) and Tipper (`Tx`, `Ty`) in real/imag space.
      4. Reconstructs the full complex impedance tensor `Z_smooth` and sets realistic error floors.

    Parameters
    ----------
    sounding : MTSounding
        Input raw MT sounding loaded from Phoenix files.
    method : {'loess', 'savgol', 'spline', 'gaussian'}
        Smoothing algorithm:
        - 'loess'    : Coherence & variance-weighted robust local linear regression (recommended for MT).
        - 'savgol'   : Savitzky-Golay polynomial filter along log-spaced frequencies.
        - 'spline'   : Weighted cubic smoothing spline in log10(freq).
        - 'gaussian' : Gaussian kernel filter along frequency indices.
    despike : bool
        Apply Hampel MAD spike removal prior to curve smoothing.
    bandwidth_decades : float
        Smoothing kernel half-width in decades of frequency (used by 'loess' and 'spline').
    window_length : int
        Odd window size in frequency points (used by 'savgol' and 'gaussian').
    error_floor_pct : float
        Minimum relative impedance error floor (%) stored in the smoothed output (e.g. 5% for Zxy/Zyx).
    """
    # Filter out frequencies below hard coherence threshold if requested
    if min_coherence > 0.0:
        coh_mean = 0.5 * (sounding.coherence_ex + sounding.coherence_ey)
        valid = coh_mean >= min_coherence
        if np.sum(valid) >= 8:
            sounding = MTSounding(
                station=sounding.station,
                survey=sounding.survey,
                latitude=sounding.latitude,
                longitude=sounding.longitude,
                elevation=sounding.elevation,
                frequency=sounding.frequency[valid],
                Z=sounding.Z[valid].copy(),
                Z_err=sounding.Z_err[valid].copy(),
                T=sounding.T[valid].copy(),
                T_err=sounding.T_err[valid].copy(),
                coherence_ex=sounding.coherence_ex[valid].copy(),
                coherence_ey=sounding.coherence_ey[valid].copy(),
                dof=sounding.dof[valid].copy(),
                spectra_7x7=sounding.spectra_7x7[valid].copy() if sounding.spectra_7x7 is not None else None,
                info_lines=list(sounding.info_lines),
                tbl_metadata=dict(sounding.tbl_metadata),
            )

    freqs = sounding.frequency
    n = len(freqs)
    # Sort ascending in x = log10(freq) for spline/interpolation stability, then restore descending order
    order = np.argsort(freqs)
    inv_order = np.argsort(order)
    x = np.log10(freqs[order])

    Z_ord = sounding.Z[order].copy()
    Z_err_ord = sounding.Z_err[order].copy()
    T_ord = sounding.T[order].copy()
    T_err_ord = sounding.T_err[order].copy()
    coh_ex_ord = sounding.coherence_ex[order]
    coh_ey_ord = sounding.coherence_ey[order]
    f_ord = freqs[order]

    def _apply_1d_smoother(y_in: np.ndarray, w_in: np.ndarray) -> np.ndarray:
        y_work = y_in.copy()
        if despike:
            y_work, _ = _hampel_despike_1d(y_work, half_window=hampel_window, n_sigmas=hampel_sigma)

        m = method.lower()
        if m == "loess":
            return _loess_1d(x, y_work, w_in, bandwidth_decades=bandwidth_decades, robust_iters=2)
        elif m == "savgol":
            wl = min(window_length, n if n % 2 == 1 else n - 1)
            wl = max(wl, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
            return savgol_filter(y_work, window_length=wl, polyorder=min(polyorder, wl - 1), mode="interp")
        elif m == "spline":
            w_norm = np.sqrt(np.maximum(w_in, 1e-4))
            w_norm = w_norm / np.median(w_norm)
            # s scales with number of points and bandwidth
            s_factor = n * (0.08 * bandwidth_decades) ** 2 * np.var(y_work)
            spl = UnivariateSpline(x, y_work, w=w_norm, k=min(3, n - 1), s=max(s_factor, 1e-6))
            return spl(x)
        elif m == "gaussian":
            sigma = max(window_length / 4.0, 0.75)
            return gaussian_filter1d(y_work, sigma=sigma, mode="nearest")
        else:
            raise ValueError(f"Unknown smoothing method '{method}'. Choose 'loess', 'savgol', 'spline', or 'gaussian'.")

    Z_smooth = np.zeros_like(Z_ord)
    Z_err_smooth = np.zeros_like(Z_err_ord)

    # Smooth principal off-diagonal components (Zxy=[0,1], Zyx=[1,0]) in log10(rho_a) + unwrapped phase
    for r, c, coh_vec in [(0, 1, coh_ex_ord), (1, 0, coh_ey_ord)]:
        z_comp = Z_ord[:, r, c]
        z_err_comp = Z_err_ord[:, r, c]
        mag = np.maximum(np.abs(z_comp), 1e-12)
        rho = (0.2 / f_ord) * (mag ** 2)
        log_rho = np.log10(np.maximum(rho, 1e-8))
        phs_rad = np.unwrap(np.angle(z_comp))

        rel_err = np.clip(z_err_comp / mag, 0.01, 2.0)
        dof_factor = np.sqrt(np.clip(sounding.dof[order], 1.0, 5000.0))
        weights = (np.clip(coh_vec, 0.1, 1.0) ** 2) * dof_factor / (rel_err ** 2)

        log_rho_sm = _apply_1d_smoother(log_rho, weights)
        phs_rad_sm = _apply_1d_smoother(phs_rad, weights)

        rho_sm = 10.0 ** log_rho_sm
        mag_sm = np.sqrt(rho_sm * f_ord / 0.2)
        Z_smooth[:, r, c] = mag_sm * np.exp(1j * phs_rad_sm)

        floor_err = (error_floor_pct / 100.0) * mag_sm
        resid_err = 0.5 * np.abs(z_comp - Z_smooth[:, r, c])
        Z_err_smooth[:, r, c] = np.maximum.reduce([z_err_comp, floor_err, np.minimum(resid_err, 0.35 * mag_sm)])

    # Smooth diagonal components (Zxx=[0,0], Zyy=[1,1]) in Real / Imag domain
    for r, c, coh_vec in [(0, 0, coh_ex_ord), (1, 1, coh_ey_ord)]:
        z_comp = Z_ord[:, r, c]
        z_err_comp = Z_err_ord[:, r, c]
        off_mag = np.maximum(np.abs(Z_smooth[:, r, 1 - c]), 1e-6)
        weights = (np.clip(coh_vec, 0.1, 1.0) ** 2) / np.clip((z_err_comp / off_mag) ** 2, 1e-4, 10.0)

        re_sm = _apply_1d_smoother(z_comp.real, weights)
        im_sm = _apply_1d_smoother(z_comp.imag, weights)
        Z_smooth[:, r, c] = re_sm + 1j * im_sm
        Z_err_smooth[:, r, c] = np.maximum(z_err_comp, (error_floor_pct / 100.0) * off_mag)

    # Smooth Tipper (Tx=[0,0], Ty=[0,1]) in Real / Imag domain
    T_smooth = np.zeros_like(T_ord)
    T_err_smooth = np.zeros_like(T_err_ord)
    coh_mean = 0.5 * (coh_ex_ord + coh_ey_ord)
    for c in range(2):
        t_comp = T_ord[:, 0, c]
        t_err_comp = T_err_ord[:, 0, c]
        weights = (np.clip(coh_mean, 0.1, 1.0) ** 2) / np.clip(t_err_comp ** 2, 1e-4, 10.0)
        re_sm = _apply_1d_smoother(t_comp.real, weights)
        im_sm = _apply_1d_smoother(t_comp.imag, weights)
        T_smooth[:, 0, c] = re_sm + 1j * im_sm
        T_err_smooth[:, 0, c] = np.maximum(t_err_comp, 0.02)

    return MTSounding(
        station=sounding.station,
        survey=sounding.survey,
        latitude=sounding.latitude,
        longitude=sounding.longitude,
        elevation=sounding.elevation,
        frequency=freqs,
        Z=Z_smooth[inv_order],
        Z_err=Z_err_smooth[inv_order],
        T=T_smooth[inv_order],
        T_err=T_err_smooth[inv_order],
        coherence_ex=sounding.coherence_ex.copy(),
        coherence_ey=sounding.coherence_ey.copy(),
        dof=sounding.dof.copy(),
        spectra_7x7=None,  # Smoothed impedance is stored directly as >=MTSECT
        info_lines=sounding.info_lines + [
            f"PREPROCESSED IN PYTHON: method={method}, despike={despike}, bw_decades={bandwidth_decades}"
        ],
        tbl_metadata=dict(sounding.tbl_metadata),
    )


# =============================================================================
# 5. SEG 1.0 EDI Writer (Compatible with MTpy, WinGLink, ModEM, ZondMT)
# =============================================================================

def _format_edi_block(tag: str, values: np.ndarray, per_line: int = 6) -> list[str]:
    """Format a 1D numeric array as an SEG 1.0 EDI data block (`>TAG // N`)."""
    n = len(values)
    lines = [f">{tag} // {n}"]
    clean_vals = np.where(np.isfinite(values), values, 1.0e32)
    for i in range(0, n, per_line):
        chunk = " ".join(f"{v:13.6E}" for v in clean_vals[i:i + per_line])
        lines.append(f" {chunk}")
    return lines


def write_edi(
    sounding: MTSounding,
    output_path: str | Path,
    progvers: str = "Python-Phoenix-MT 1.0",
) -> Path:
    """
    Export an `MTSounding` (raw or smoothed) to an industry-standard SEG 1.0 `.edi` file
    using the `>=MTSECT` impedance & tipper representation (`UNITS = (mV/km)/nT`).

    Also validates seamlessly with `mt_metadata` / `mtpy`!
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = sounding.tbl_metadata
    lat_dms = decimal_to_dms_str(sounding.latitude, is_lat=True)
    lon_dms = decimal_to_dms_str(sounding.longitude, is_lat=False)
    now_str = dt.datetime.now().strftime("%m/%d/%y")

    acq_date = now_str
    if meta.get("STIM"):
        try:
            acq_date = dt.datetime.fromisoformat(meta["STIM"]).strftime("%m/%d/%y")
        except ValueError:
            pass

    ex_len = float(meta.get("EXLN", 100.0) or 100.0)
    ey_len = float(meta.get("EYLN", 100.0) or 100.0)
    acq_by = meta.get("CMPY") or "Phoenix"

    nfreq = len(sounding.frequency)
    zeros = np.zeros(nfreq, dtype=np.float64)

    lines: list[str] = [
        ">HEAD",
        f'  DATAID="{sounding.station}"',
        f'  ACQBY="{acq_by}"',
        '  FILEBY="Python Phoenix MT Pipeline"',
        f"  ACQDATE={acq_date}",
        f"  FILEDATE={now_str}",
        f'  SURVEY="{sounding.survey}"',
        f"  LAT={lat_dms}",
        f"  LONG={lon_dms}",
        f"  ELEV={sounding.elevation:.1f}",
        '  STDVERS="SEG 1.0"',
        f'  PROGVERS="{progvers}"',
        f'  PROGDATE="{dt.datetime.now().strftime("%Y-%m-%d")}"',
        "  MAXSECT=999",
        "  EMPTY=1.0E+32",
        "",
        ">INFO",
    ]
    if sounding.info_lines:
        for inf in sounding.info_lines:
            lines.append(f"  {inf}")
    else:
        lines.append(f"  Station: {sounding.station} | Survey: {sounding.survey}")
    lines.extend([
        "",
        ">=DEFINEMEAS",
        "  MAXCHAN=5",
        "  MAXRUN=999",
        "  MAXMEAS=5",
        "  UNITS=M",
        "  REFTYPE=CART",
        f"  REFLAT={lat_dms}",
        f"  REFLONG={lon_dms}",
        f"  REFELEV={sounding.elevation:.1f}",
        "",
        f">HMEAS ID=101.001 CHTYPE=HX X=0.0 Y=0.0 Z=0.0 AZM=0.0 DIP=0.0 ACQCHAN=CH3",
        f">HMEAS ID=102.001 CHTYPE=HY X=0.0 Y=0.0 Z=0.0 AZM=90.0 DIP=0.0 ACQCHAN=CH4",
        f">HMEAS ID=103.001 CHTYPE=HZ X=0.0 Y=0.0 Z=0.0 AZM=0.0 DIP=0.0 ACQCHAN=CH5",
        f">EMEAS ID=104.001 CHTYPE=EX X={-ex_len/2:.1f} Y=0.0 Z=0.0 X2={ex_len/2:.1f} Y2=0.0 Z2=0.0 ACQCHAN=CH1",
        f">EMEAS ID=105.001 CHTYPE=EY X=0.0 Y={-ey_len/2:.1f} Z=0.0 X2=0.0 Y2={ey_len/2:.1f} Z2=0.0 ACQCHAN=CH2",
        "",
        ">=MTSECT",
        f'  SECTID="{sounding.station}"',
        f"  NFREQ={nfreq}",
        "  HX=101.001",
        "  HY=102.001",
        "  HZ=103.001",
        "  EX=104.001",
        "  EY=105.001",
        "",
    ])

    lines.extend(_format_edi_block("FREQ", sounding.frequency))
    lines.extend(_format_edi_block("ZROT", zeros))

    # Standard SEG EDI impedance variance (.VAR = sigma^2) and real/imag components in (mV/km)/nT
    z_tags = [
        ("ZXX", 0, 0),
        ("ZXY", 0, 1),
        ("ZYX", 1, 0),
        ("ZYY", 1, 1),
    ]
    for prefix, r, c in z_tags:
        lines.extend(_format_edi_block(f"{prefix}R ROT=ZROT", sounding.Z[:, r, c].real))
        lines.extend(_format_edi_block(f"{prefix}I ROT=ZROT", sounding.Z[:, r, c].imag))
        lines.extend(_format_edi_block(f"{prefix}.VAR ROT=ZROT", sounding.Z_err[:, r, c] ** 2))

    # Tipper components
    lines.extend(_format_edi_block("TROT", zeros))
    t_tags = [("TX", 0), ("TY", 1)]
    for prefix, c in t_tags:
        lines.extend(_format_edi_block(f"{prefix}R.EXP ROT=TROT", sounding.T[:, 0, c].real))
        lines.extend(_format_edi_block(f"{prefix}I.EXP ROT=TROT", sounding.T[:, 0, c].imag))
        lines.extend(_format_edi_block(f"{prefix}VAR.EXP ROT=TROT", sounding.T_err[:, 0, c] ** 2))

    lines.append("")
    lines.append(">END")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


# =============================================================================
# 6. Diagnostic Plotting Utilities
# =============================================================================

def plot_mt_comparison(
    raw: MTSounding,
    smoothed: MTSounding | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot standard MT Apparent Resistivity, Phase, Tipper Magnitude, and Multiple Coherence
    comparing Raw Phoenix data (error bars) against Smoothed curves (solid lines).
    """
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 10), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.5, 1.1]},
    )

    p_raw = raw.period
    rho_raw = raw.rho_app
    rho_err_raw = raw.rho_app_err
    phs_raw = raw.phase_deg
    phs_err_raw = raw.phase_err_deg

    # Panel 1: Apparent Resistivity
    ax = axes[0]
    ax.errorbar(
        p_raw, rho_raw[:, 0, 1], yerr=rho_err_raw[:, 0, 1],
        fmt="o", ms=4, alpha=0.45, color="#1f77b4", ecolor="#9ecae1", label=r"Raw $\rho_{xy}$ (TE)",
    )
    ax.errorbar(
        p_raw, rho_raw[:, 1, 0], yerr=rho_err_raw[:, 1, 0],
        fmt="s", ms=4, alpha=0.45, color="#d62728", ecolor="#fcae91", label=r"Raw $\rho_{yx}$ (TM)",
    )
    if smoothed is not None:
        ax.plot(smoothed.period, smoothed.rho_app[:, 0, 1], "-", lw=2.2, color="#08519c", label=r"Smoothed $\rho_{xy}$")
        ax.plot(smoothed.period, smoothed.rho_app[:, 1, 0], "-", lw=2.2, color="#a50f15", label=r"Smoothed $\rho_{yx}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"Apparent Resistivity ($\Omega\cdot\mathrm{m}$)", fontsize=11)
    ax.set_title(
        f"Station {raw.station} ({raw.survey}) | Lat {raw.latitude:.4f}°, Lon {raw.longitude:.4f}°, Elev {raw.elevation:.0f} m",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9, loc="upper left")

    # Panel 2: Impedance Phase (fold YX phase +180 deg into [0, 90] quadrant for standard comparison)
    ax = axes[1]
    phs_xy_raw = phs_raw[:, 0, 1]
    phs_yx_raw = (phs_raw[:, 1, 0] + 180.0) % 360.0
    phs_yx_raw = np.where(phs_yx_raw > 180.0, phs_yx_raw - 360.0, phs_yx_raw)

    ax.errorbar(
        p_raw, phs_xy_raw, yerr=np.minimum(phs_err_raw[:, 0, 1], 45.0),
        fmt="o", ms=4, alpha=0.45, color="#1f77b4", ecolor="#9ecae1", label=r"Raw $\phi_{xy}$",
    )
    ax.errorbar(
        p_raw, phs_yx_raw, yerr=np.minimum(phs_err_raw[:, 1, 0], 45.0),
        fmt="s", ms=4, alpha=0.45, color="#d62728", ecolor="#fcae91", label=r"Raw $\phi_{yx} + 180^\circ$",
    )
    if smoothed is not None:
        phs_sm = smoothed.phase_deg
        phs_yx_sm = (phs_sm[:, 1, 0] + 180.0) % 360.0
        phs_yx_sm = np.where(phs_yx_sm > 180.0, phs_yx_sm - 360.0, phs_yx_sm)
        ax.plot(smoothed.period, phs_sm[:, 0, 1], "-", lw=2.2, color="#08519c", label=r"Smoothed $\phi_{xy}$")
        ax.plot(smoothed.period, phs_yx_sm, "-", lw=2.2, color="#a50f15", label=r"Smoothed $\phi_{yx} + 180^\circ$")

    ax.set_ylabel("Phase (degrees)", fontsize=11)
    ax.set_ylim(-15, 105)
    ax.axhline(45.0, color="gray", ls=":", lw=1)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9, loc="upper right")

    # Panel 3: Multiple Coherence & Tipper Magnitude
    ax = axes[2]
    ax.semilogx(p_raw, raw.coherence_ex, "o--", ms=3.5, alpha=0.75, color="#1f77b4", label=r"$R^2(E_x)$ Coherence")
    ax.semilogx(p_raw, raw.coherence_ey, "s--", ms=3.5, alpha=0.75, color="#d62728", label=r"$R^2(E_y)$ Coherence")
    tip_mag_raw = np.sqrt(np.abs(raw.T[:, 0, 0]) ** 2 + np.abs(raw.T[:, 0, 1]) ** 2)
    ax.semilogx(p_raw, np.clip(tip_mag_raw, 0, 1.2), "^:", ms=3.5, alpha=0.6, color="#2ca02c", label="|Tipper| (raw)")
    if smoothed is not None:
        tip_mag_sm = np.sqrt(np.abs(smoothed.T[:, 0, 0]) ** 2 + np.abs(smoothed.T[:, 0, 1]) ** 2)
        ax.semilogx(smoothed.period, np.clip(tip_mag_sm, 0, 1.2), "-", lw=1.8, color="#006d2c", label="|Tipper| (smoothed)")

    ax.set_ylabel("Coherence / |T|", fontsize=11)
    ax.set_xlabel("Period T (seconds)  [1 / Frequency]", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9, loc="lower left")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# =============================================================================
# 7. Universal Multi-Vendor MT Loader & Robust Time-Series -> TF Estimator
# =============================================================================

SUPPORTED_MT_FORMATS: list[dict[str, str]] = [
    {
        "manufacturer_or_standard": "Phoenix Geophysics (Legacy MTU-5A / V8)",
        "extensions": ".MTH, .MTL, .mpk, .TBL",
        "data_level": "Cross-Power / Transfer Function",
        "backend": "Built-in (Pure NumPy/struct)",
    },
    {
        "manufacturer_or_standard": "Phoenix Geophysics (Legacy MTU-5A / V8)",
        "extensions": ".TS2, .TS3, .TS4, .TS5 (+ .TBL)",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "Built-in (Pure NumPy/SciPy)",
    },
    {
        "manufacturer_or_standard": "SEG 1.0 Standard EDI (MTSECT & Phoenix SPECTRASECT)",
        "extensions": ".edi",
        "data_level": "Transfer Function / Cross-Spectra",
        "backend": "Built-in (Pure NumPy) + mt_metadata",
    },
    {
        "manufacturer_or_standard": "EarthScope / IRIS EMTF-XML",
        "extensions": ".xml",
        "data_level": "Transfer Function",
        "backend": "mt_metadata (GEOPHYSICS env)",
    },
    {
        "manufacturer_or_standard": "Egbert EMTF (Z-files)",
        "extensions": ".zmm, .zrr, .zss",
        "data_level": "Transfer Function",
        "backend": "mt_metadata (GEOPHYSICS env)",
    },
    {
        "manufacturer_or_standard": "Alan Chave BIRRP",
        "extensions": ".j",
        "data_level": "Transfer Function",
        "backend": "mt_metadata (GEOPHYSICS env)",
    },
    {
        "manufacturer_or_standard": "Zonge International (MTAvg)",
        "extensions": ".avg",
        "data_level": "Transfer Function",
        "backend": "mt_metadata (GEOPHYSICS env)",
    },
    {
        "manufacturer_or_standard": "Phoenix Geophysics (Modern MTU-5C / MTU-8A / EMpower)",
        "extensions": ".td_24k, .td_150, .td_30, .bin",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "mt_io (GEOPHYSICS env) + Built-in Robust TF",
    },
    {
        "manufacturer_or_standard": "Metronix Geophysics (ADU-07e / ADU-08e / ADU-10e)",
        "extensions": ".atss",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "mt_io (GEOPHYSICS env) + Built-in Robust TF",
    },
    {
        "manufacturer_or_standard": "Zonge International (ZEN)",
        "extensions": ".z3d",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "mt_io (GEOPHYSICS env) + Built-in Robust TF",
    },
    {
        "manufacturer_or_standard": "LEMI (LEMI-417 / LEMI-423 / LEMI-424)",
        "extensions": ".txt, .b423",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "mt_io (GEOPHYSICS env) + Built-in Robust TF",
    },
    {
        "manufacturer_or_standard": "USGS NIMS / ASCII & IRIS MiniSEED",
        "extensions": ".bnn, .bin, .asc, .mseed, .ms",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "mt_io (GEOPHYSICS env) + Built-in Robust TF",
    },
    {
        "manufacturer_or_standard": "Generic Tabular Time Series",
        "extensions": ".csv, .parquet",
        "data_level": "Raw Time Series -> Robust TF",
        "backend": "Built-in (Pandas + Pure NumPy/SciPy)",
    },
]


def list_supported_formats() -> pd.DataFrame:
    """Return a summary table of all MT instrument manufacturers and file formats supported."""
    return pd.DataFrame(SUPPORTED_MT_FORMATS)


def _parse_dms_or_float(val_str: str) -> float:
    """Parse SEG EDI coordinate string (`-03:13:18.3` or `-3.22175`) into decimal degrees."""
    s = val_str.strip().strip('"').strip("'")
    if not s:
        return 0.0
    if ":" in s:
        neg = s.startswith("-") or s[-1].upper() in ("S", "W")
        s_clean = s.lstrip("+-").rstrip("NSEWnsew").strip()
        parts = [float(p) for p in s_clean.split(":")]
        deg = parts[0]
        minutes = parts[1] if len(parts) > 1 else 0.0
        seconds = parts[2] if len(parts) > 2 else 0.0
        dec = deg + minutes / 60.0 + seconds / 3600.0
        return -dec if neg else dec
    return float(s)


def read_edi_native(edi_path: str | Path) -> MTSounding:
    """
    Pure-Python / NumPy reader for SEG 1.0 `.edi` files.
    Supports BOTH:
      1. `>=MTSECT` standard impedance & tipper blocks (`>FREQ`, `>ZXXR`, `>ZXXI`, `>ZXX.VAR`, ...)
      2. `>=SPECTRASECT` Phoenix / WinGLink cross-power spectra blocks (`>SPECTRA FREQ=... // 49`),
         automatically mapping channel IDs (`HX`, `HY`, `HZ`, `EX`, `EY`, `RHX`, `RHY`) and solving
         remote-referenced or local-H impedance Z, tipper T, multiple coherence R^2, and errors!
    """
    edi_path = Path(edi_path)
    text = edi_path.read_text(encoding="latin-1", errors="ignore")
    lines = text.splitlines()

    station = edi_path.stem
    survey = "MT_SURVEY"
    lat, lon, elev = 0.0, 0.0, 0.0
    empty_val = 1.0e32
    info_lines: list[str] = []

    # Channel ID -> role mapping from >=DEFINEMEAS (>HMEAS / >EMEAS)
    meas_channels: list[tuple[str, str]] = []  # [(id_str, chtype_upper), ...]
    section = ""
    blocks: dict[str, list[float]] = {}
    spectra_entries: list[tuple[float, float, list[float]]] = []
    spectra_chan_ids: list[str] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        raw_ln = lines[i].strip()
        if not raw_ln or raw_ln.startswith(">!"):
            i += 1
            continue

        if raw_ln.startswith(">"):
            upper_ln = raw_ln.upper()
            if upper_ln.startswith(">HEAD"):
                section = "HEAD"
                i += 1
                continue
            elif upper_ln.startswith(">INFO"):
                section = "INFO"
                i += 1
                continue
            elif upper_ln.startswith(">=DEFINEMEAS"):
                section = "DEFINEMEAS"
                i += 1
                continue
            elif upper_ln.startswith(">=MTSECT"):
                section = "MTSECT"
                i += 1
                continue
            elif upper_ln.startswith(">=SPECTRASECT"):
                section = "SPECTRASECT"
                i += 1
                continue
            elif upper_ln.startswith(">END"):
                break

            if upper_ln.startswith((">HMEAS", ">EMEAS")):
                m_id = re.search(r"ID\s*=\s*([^\s]+)", raw_ln, flags=re.I)
                m_ch = re.search(r"CHTYPE\s*=\s*([^\s]+)", raw_ln, flags=re.I)
                if m_id and m_ch:
                    meas_channels.append((m_id.group(1).strip(), m_ch.group(1).strip().upper()))
                i += 1
                continue

            if upper_ln.startswith(">SPECTRA"):
                m_f = re.search(r"FREQ\s*=\s*([+-]?\d+\.?\d*(?:[Ee][+-]?\d+)?)", raw_ln, flags=re.I)
                m_a = re.search(r"AVGT\s*=\s*([+-]?\d+\.?\d*(?:[Ee][+-]?\d+)?)", raw_ln, flags=re.I)
                freq_val = float(m_f.group(1)) if m_f else np.nan
                avgt_val = float(m_a.group(1)) if m_a else 100.0
                vals: list[float] = []
                i += 1
                while i < n_lines and not lines[i].strip().startswith(">"):
                    s_ln = lines[i].strip()
                    if s_ln:
                        vals.extend(float(x) for x in s_ln.split())
                    i += 1
                spectra_entries.append((freq_val, avgt_val, vals))
                continue

            # Standard MTSECT array block like `>ZXYR ROT=ZROT // 73` or `>FREQ // 73`
            tag_token = upper_ln[1:].split()[0]
            vals = []
            i += 1
            while i < n_lines and not lines[i].strip().startswith(">"):
                s_ln = lines[i].strip()
                if s_ln and "=" not in s_ln:
                    try:
                        vals.extend(float(x) for x in s_ln.split())
                    except ValueError:
                        pass
                i += 1
            if vals:
                blocks[tag_token] = vals
            continue

        # Inside non-`>` lines of a section
        if section == "HEAD" and "=" in raw_ln:
            k, v = raw_ln.split("=", 1)
            k = k.strip().upper()
            v = v.strip().strip('"')
            if k == "DATAID":
                station = v
            elif k == "SURVEY":
                survey = v
            elif k == "LAT":
                lat = _parse_dms_or_float(v)
            elif k in ("LONG", "LON"):
                lon = _parse_dms_or_float(v)
            elif k == "ELEV":
                try:
                    elev = float(v)
                except ValueError:
                    pass
            elif k == "EMPTY":
                try:
                    empty_val = float(v)
                except ValueError:
                    pass
        elif section == "INFO":
            info_lines.append(raw_ln)
        elif section == "DEFINEMEAS" and "=" in raw_ln:
            k, v = raw_ln.split("=", 1)
            k = k.strip().upper()
            v = v.strip().strip('"')
            if k == "REFLAT" and lat == 0.0:
                lat = _parse_dms_or_float(v)
            elif k in ("REFLONG", "REFLON") and lon == 0.0:
                lon = _parse_dms_or_float(v)
            elif k == "REFELEV" and elev == 0.0:
                try:
                    elev = float(v)
                except ValueError:
                    pass
        elif section == "SPECTRASECT":
            if "=" not in raw_ln and not raw_ln.startswith("//"):
                spectra_chan_ids.extend(raw_ln.split())
        i += 1

    # Case A: Standard >=MTSECT EDI file
    if "FREQ" in blocks and ("ZXYR" in blocks or "ZXXR" in blocks):
        freqs = np.asarray(blocks["FREQ"], dtype=np.float64)
        n = len(freqs)

        def _get_arr(name: str, default: float = 0.0) -> np.ndarray:
            if name not in blocks:
                return np.full(n, default, dtype=np.float64)
            arr = np.asarray(blocks[name][:n], dtype=np.float64)
            return np.where(np.abs(arr) >= 0.9 * abs(empty_val), np.nan, arr)

        Z = np.zeros((n, 2, 2), dtype=np.complex128)
        Z_err = np.zeros((n, 2, 2), dtype=np.float64)
        for prefix, r, c in [("ZXX", 0, 0), ("ZXY", 0, 1), ("ZYX", 1, 0), ("ZYY", 1, 1)]:
            Z[:, r, c] = _get_arr(f"{prefix}R") + 1j * _get_arr(f"{prefix}I")
            if f"{prefix}.VAR" in blocks:
                Z_err[:, r, c] = np.sqrt(np.maximum(_get_arr(f"{prefix}.VAR"), 0.0))
            elif f"{prefix}.ERR" in blocks:
                Z_err[:, r, c] = np.maximum(_get_arr(f"{prefix}.ERR"), 0.0)
            else:
                Z_err[:, r, c] = 0.05 * np.abs(Z[:, r, c])

        T = np.zeros((n, 1, 2), dtype=np.complex128)
        T_err = np.full((n, 1, 2), 0.02, dtype=np.float64)
        for prefix, c in [("TX", 0), ("TY", 1)]:
            r_key = f"{prefix}R.EXP" if f"{prefix}R.EXP" in blocks else f"{prefix}R"
            i_key = f"{prefix}I.EXP" if f"{prefix}I.EXP" in blocks else f"{prefix}I"
            v_key = f"{prefix}VAR.EXP" if f"{prefix}VAR.EXP" in blocks else f"{prefix}.VAR"
            if r_key in blocks:
                T[:, 0, c] = _get_arr(r_key) + 1j * _get_arr(i_key)
            if v_key in blocks:
                T_err[:, 0, c] = np.sqrt(np.maximum(_get_arr(v_key), 1e-6))

        # Sort descending by frequency
        order = np.argsort(freqs)[::-1]
        return MTSounding(
            station=station,
            survey=survey,
            latitude=lat,
            longitude=lon,
            elevation=elev,
            frequency=freqs[order],
            Z=Z[order],
            Z_err=Z_err[order],
            T=T[order],
            T_err=T_err[order],
            coherence_ex=np.ones(n, dtype=np.float64),
            coherence_ey=np.ones(n, dtype=np.float64),
            dof=np.full(n, 100.0, dtype=np.float64),
            info_lines=info_lines,
        )

    # Case B: >=SPECTRASECT EDI file (e.g., Phoenix MT-Editor SPECTRA EDI like MTBB-30.edi)
    if spectra_entries:
        id_to_type = dict(meas_channels)
        ch_types = [id_to_type.get(cid, "") for cid in spectra_chan_ids]
        if not ch_types:
            ch_types = [ctype for _, ctype in meas_channels]
        n_ch = len(ch_types) if ch_types else int(round(np.sqrt(len(spectra_entries[0][2]))))

        # Locate indices of HX, HY, HZ, EX, EY, and optional remote RHX, RHY (2nd HX/HY)
        hx_indices = [idx for idx, ct in enumerate(ch_types) if ct in ("HX", "RHX")]
        hy_indices = [idx for idx, ct in enumerate(ch_types) if ct in ("HY", "RHY")]
        hz_indices = [idx for idx, ct in enumerate(ch_types) if ct == "HZ"]
        ex_indices = [idx for idx, ct in enumerate(ch_types) if ct == "EX"]
        ey_indices = [idx for idx, ct in enumerate(ch_types) if ct == "EY"]

        i_hx = hx_indices[0] if hx_indices else 0
        i_hy = hy_indices[0] if hy_indices else 1
        i_hz = hz_indices[0] if hz_indices else 2
        i_ex = ex_indices[0] if ex_indices else 3
        i_ey = ey_indices[0] if ey_indices else 4
        i_rx = hx_indices[1] if len(hx_indices) > 1 else i_hx
        i_ry = hy_indices[1] if len(hy_indices) > 1 else i_hy

        freqs_list, Z_list, Z_err_list, T_list, T_err_list, cx_list, cy_list, dof_list = (
            [], [], [], [], [], [], [], []
        )
        for freq_val, avgt_val, vals in spectra_entries:
            if len(vals) < n_ch * n_ch:
                continue
            M_raw = np.asarray(vals[: n_ch * n_ch], dtype=np.float64).reshape(n_ch, n_ch)
            # SEG SPECTRASECT convention: lower triangle M_raw[c, r] (c > r) is Real part,
            # upper triangle M_raw[r, c] (r < c) is -Imaginary part for e^{+iwt} (so S[r, c] = M[c, r] - 1j*M[r, c])
            S_full = np.zeros((n_ch, n_ch), dtype=np.complex128)
            for r in range(n_ch):
                S_full[r, r] = M_raw[r, r]
                for c in range(r + 1, n_ch):
                    S_full[r, c] = M_raw[c, r] - 1j * M_raw[r, c]
                    S_full[c, r] = np.conj(S_full[r, c])

            # Reorder to [Ex, Ey, Hx, Hy, Hz, Rx, Ry] and repack to Phoenix 7x7 convention
            perm = [i_ex, i_ey, i_hx, i_hy, i_hz, i_rx, i_ry]
            S7 = S_full[np.ix_(perm, perm)]
            M7 = np.zeros((7, 7), dtype=np.float64)
            for r in range(7):
                M7[r, r] = np.real(S7[r, r])
                for c in range(r + 1, 7):
                    M7[r, c] = np.real(S7[r, c])
                    M7[c, r] = np.imag(S7[r, c])

            Z_i, Z_err_i, T_i, T_err_i, cx, cy, ok = _compute_tf_from_phoenix_7x7(M7, avgt_val)
            if ok:
                freqs_list.append(freq_val)
                Z_list.append(Z_i)
                Z_err_list.append(Z_err_i)
                T_list.append(T_i)
                T_err_list.append(T_err_i)
                cx_list.append(cx)
                cy_list.append(cy)
                dof_list.append(avgt_val)

        freqs = np.asarray(freqs_list, dtype=np.float64)
        order = np.argsort(freqs)[::-1]
        return MTSounding(
            station=station,
            survey=survey,
            latitude=lat,
            longitude=lon,
            elevation=elev,
            frequency=freqs[order],
            Z=np.asarray(Z_list)[order],
            Z_err=np.asarray(Z_err_list)[order],
            T=np.asarray(T_list)[order],
            T_err=np.asarray(T_err_list)[order],
            coherence_ex=np.asarray(cx_list)[order],
            coherence_ey=np.asarray(cy_list)[order],
            dof=np.asarray(dof_list)[order],
            info_lines=info_lines,
        )

    raise ValueError(f"Could not find >=MTSECT or >=SPECTRASECT data in {edi_path}")


def _tf_object_to_mtsounding(tf_obj: Any, source_path: Path) -> MTSounding:
    """Convert an `mt_metadata.transfer_functions.core.TF` object into an `MTSounding`."""
    freqs = np.asarray(tf_obj.frequency, dtype=np.float64)
    n = len(freqs)

    Z = (
        np.asarray(tf_obj.impedance.values, dtype=np.complex128)
        if tf_obj.has_impedance()
        else np.zeros((n, 2, 2), dtype=np.complex128)
    )
    if tf_obj.has_impedance() and tf_obj.impedance_error is not None:
        Z_err = np.asarray(tf_obj.impedance_error.values, dtype=np.float64)
        Z_err = np.where((~np.isfinite(Z_err)) | (Z_err <= 0), 0.05 * np.abs(Z), Z_err)
    else:
        Z_err = 0.05 * np.abs(Z)

    if tf_obj.has_tipper():
        T = np.asarray(tf_obj.tipper.values, dtype=np.complex128)
        T_err = (
            np.asarray(tf_obj.tipper_error.values, dtype=np.float64)
            if tf_obj.tipper_error is not None
            else np.full((n, 1, 2), 0.02, dtype=np.float64)
        )
        T_err = np.where((~np.isfinite(T_err)) | (T_err <= 0), 0.02, T_err)
    else:
        T = np.zeros((n, 1, 2), dtype=np.complex128)
        T_err = np.full((n, 1, 2), 0.02, dtype=np.float64)

    order = np.argsort(freqs)[::-1]
    return MTSounding(
        station=str(tf_obj.station or source_path.stem),
        survey=str(tf_obj.survey or "MT_SURVEY"),
        latitude=float(tf_obj.latitude or 0.0),
        longitude=float(tf_obj.longitude or 0.0),
        elevation=float(tf_obj.elevation or 0.0),
        frequency=freqs[order],
        Z=Z[order],
        Z_err=Z_err[order],
        T=T[order],
        T_err=T_err[order],
        coherence_ex=np.ones(n, dtype=np.float64),
        coherence_ey=np.ones(n, dtype=np.float64),
        dof=np.full(n, 100.0, dtype=np.float64),
        info_lines=[f"Loaded via mt_metadata.TF from {source_path.name}"],
    )


_CHANNEL_ALIAS_MAP: dict[str, str] = {
    "ex": "Ex", "e1": "Ex",
    "ey": "Ey", "e2": "Ey",
    "hx": "Hx", "h1": "Hx", "bx": "Hx",
    "hy": "Hy", "h2": "Hy", "by": "Hy",
    "hz": "Hz", "h3": "Hz", "bz": "Hz",
    "rhx": "Rx", "rx": "Rx",
    "rhy": "Ry", "ry": "Ry",
}


def read_universal_timeseries(
    source: str | Path | list[str | Path],
    file_type: str | None = None,
    sample_rate: float | None = None,
    max_records: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Universal multi-vendor MT raw time-series reader.

    Supports:
      - Phoenix Legacy MTU-5A (`.TS2`, `.TS3`, `.TS4`, `.TS5`) -> built-in pure-NumPy reader
      - Tabular CSV / Parquet (`.csv`, `.parquet`) -> built-in Pandas reader
      - Modern Phoenix MTU-5C/8A (`.td_24k`, `.td_150`, `.td_30`, `.bin`),
        Metronix ADU (`.atss`), Zonge ZEN (`.z3d` single file or list of channel files),
        LEMI (`.txt`, `.b423`), USGS NIMS (`.bnn`, `.bin`), PR6-24, MiniSEED (`.mseed`)
        -> via `mt_io.read_file` (available in the `GEOPHYSICS` Conda kernel).

    Returns a standardized dict with `'data'` (`DataFrame` of `['Ex', 'Ey', 'Hx', 'Hy', 'Hz']`),
    `'sample_rate'`, `'start_time_utc'`, and `'metadata'`.
    """
    # 1. Single path checks for built-in readers
    if not isinstance(source, (list, tuple)):
        p = Path(source)
        ext = p.suffix.lower()
        if ext in (".ts2", ".ts3", ".ts4", ".ts5"):
            return read_phoenix_timeseries(p, max_records=max_records)

        if ext in (".csv", ".parquet"):
            df_raw = pd.read_csv(p) if ext == ".csv" else pd.read_parquet(p)
            rename_map = {}
            for col in df_raw.columns:
                key = col.strip().lower()
                if key in _CHANNEL_ALIAS_MAP:
                    rename_map[col] = _CHANNEL_ALIAS_MAP[key]
            df = df_raw.rename(columns=rename_map)
            keep_cols = [c for c in ["Ex", "Ey", "Hx", "Hy", "Hz", "Rx", "Ry"] if c in df.columns]
            if not keep_cols:
                raise ValueError(f"Tabular file {p.name} has no recognized MT channels (Ex, Ey, Hx, Hy, Hz).")
            if sample_rate is None:
                time_cols = [c for c in df_raw.columns if "time" in c.lower() or c.lower() == "t"]
                if time_cols:
                    t_idx = pd.to_datetime(df_raw[time_cols[0]], utc=True)
                    dt_sec = (t_idx.iloc[1] - t_idx.iloc[0]).total_seconds()
                    sample_rate = round(1.0 / dt_sec, 6) if dt_sec > 0 else 1.0
                    df.index = t_idx
                else:
                    raise ValueError("Pass `sample_rate=...` when loading a CSV/Parquet without a timestamp column.")
            return {
                "file": str(p),
                "start_time_utc": str(df.index[0]),
                "sample_rate": float(sample_rate),
                "n_channels": len(keep_cols),
                "data": df[keep_cols].astype(np.float64),
                "metadata": {"SITE": p.stem},
            }

    # 2. Delegate multi-vendor binary formats to USGS/IRIS `mt_io`
    try:
        import mt_io
    except ImportError as exc:
        raise ImportError(
            "Reading non-Phoenix-MTU5A vendor time series (Metronix, Zonge ZEN, LEMI, NIMS, Modern Phoenix, MiniSEED) "
            "requires `mt_io`, which is installed in your `Python 3 (GEOPHYSICS)` Jupyter kernel."
        ) from exc

    # Support passing a list of single-channel files (e.g. Zonge .z3d channels for one run)
    if isinstance(source, (list, tuple)) and len(source) > 1:
        first_ext = Path(source[0]).suffix.lower()
        if first_ext == ".z3d":
            series_dict: dict[str, pd.Series] = {}
            sr_val = sample_rate or 1.0
            meta_out: dict[str, Any] = {}
            for fn in source:
                ch_obj = mt_io.read_file(fn, file_type=file_type, **kwargs)
                comp = _CHANNEL_ALIAS_MAP.get(str(ch_obj.component).lower(), str(ch_obj.component))
                da = ch_obj.data_array
                sr_val = float(ch_obj.sample_rate)
                s = pd.Series(np.asarray(da.values, dtype=np.float64), index=pd.to_datetime(da.time.values, utc=True))
                series_dict[comp] = s
                if not meta_out and hasattr(ch_obj, "station_metadata"):
                    sm = ch_obj.station_metadata
                    meta_out = {
                        "SITE": getattr(sm, "id", Path(fn).stem),
                        "latitude": float(getattr(sm.location, "latitude", 0.0) or 0.0),
                        "longitude": float(getattr(sm.location, "longitude", 0.0) or 0.0),
                        "elevation_m": float(getattr(sm.location, "elevation", 0.0) or 0.0),
                    }
            df_merged = pd.DataFrame(series_dict).dropna()
            ordered = [c for c in ["Ex", "Ey", "Hx", "Hy", "Hz", "Rx", "Ry"] if c in df_merged.columns]
            return {
                "file": str(source[0]),
                "start_time_utc": df_merged.index[0].isoformat(),
                "sample_rate": sr_val,
                "n_channels": len(ordered),
                "data": df_merged[ordered],
                "metadata": meta_out,
            }

    ts_obj = mt_io.read_file(source, file_type=file_type, **kwargs)
    # Handle RunTS (multi-channel xarray Dataset) vs ChannelTS (single-channel DataArray)
    if hasattr(ts_obj, "dataset"):
        ds = ts_obj.dataset
        col_dict = {}
        for var in ds.data_vars:
            std_name = _CHANNEL_ALIAS_MAP.get(var.lower(), var)
            col_dict[std_name] = np.asarray(ds[var].values, dtype=np.float64)
        idx = pd.to_datetime(ds.time.values, utc=True)
        df = pd.DataFrame(col_dict, index=idx)
        ordered = [c for c in ["Ex", "Ey", "Hx", "Hy", "Hz", "Rx", "Ry"] if c in df.columns]
        sm = getattr(ts_obj, "station_metadata", None)
        sv = getattr(ts_obj, "survey_metadata", None)
        loc = getattr(sm, "location", None)
        meta_out = {
            "SITE": getattr(sm, "id", "STATION") if sm else "STATION",
            "SRVY": getattr(sv, "id", "MT_SURVEY") if sv else "MT_SURVEY",
            "latitude": float(getattr(loc, "latitude", 0.0) or 0.0) if loc else 0.0,
            "longitude": float(getattr(loc, "longitude", 0.0) or 0.0) if loc else 0.0,
            "elevation_m": float(getattr(loc, "elevation", 0.0) or 0.0) if loc else 0.0,
        }
        if max_records is not None:
            df = df.iloc[: int(max_records * float(ts_obj.sample_rate))]
        return {
            "file": str(source),
            "start_time_utc": df.index[0].isoformat() if len(df) else "",
            "sample_rate": float(ts_obj.sample_rate),
            "n_channels": len(ordered),
            "data": df[ordered],
            "metadata": meta_out,
        }
    else:
        da = ts_obj.data_array
        comp = _CHANNEL_ALIAS_MAP.get(str(ts_obj.component).lower(), str(ts_obj.component))
        df = pd.DataFrame({comp: np.asarray(da.values, dtype=np.float64)}, index=pd.to_datetime(da.time.values, utc=True))
        return {
            "file": str(source),
            "start_time_utc": df.index[0].isoformat() if len(df) else "",
            "sample_rate": float(ts_obj.sample_rate),
            "n_channels": 1,
            "data": df,
            "metadata": {"SITE": Path(str(source)).stem},
        }


def _robust_irls_complex_regression(
    X: np.ndarray,
    R: np.ndarray,
    y: np.ndarray,
    n_huber: int = 4,
    n_bisquare: int = 3,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """
    Robust complex M-estimator (Huber + Tukey Bisquare IRLS) with instrumental variables `R`
    (where `R = X` for local-H reference or `R = [Rx, Ry]` for remote-reference MT).

    Solves `y = X @ beta` for complex transfer-function row `beta` (shape `(2,)`), returning:
      `(beta, beta_std_err, coherence_r2, effective_dof)`.
    """
    n_win = X.shape[0]
    w = np.ones(n_win, dtype=np.float64)
    beta = np.zeros(2, dtype=np.complex128)

    for it in range(n_huber + n_bisquare):
        wR = R * w[:, None]
        lhs = wR.conj().T @ X
        if np.abs(np.linalg.det(lhs)) < 1e-30:
            break
        rhs = wR.conj().T @ y
        beta = np.linalg.solve(lhs, rhs)

        resid = y - X @ beta
        abs_r = np.abs(resid)
        sigma = 1.4826 * np.median(abs_r)
        if sigma < 1e-15:
            break

        if it < n_huber:
            # Huber weights (c = 1.5)
            c = 1.5 * sigma
            w = np.where(abs_r <= c, 1.0, c / np.maximum(abs_r, 1e-30))
        else:
            # Tukey bisquare weights (c = 4.685) to reject strong cultural noise bursts
            u = abs_r / (4.685 * sigma)
            w = np.where(u < 1.0, (1.0 - u**2) ** 2, 0.0)
            if np.sum(w > 0.05) < 6:
                w = np.ones(n_win, dtype=np.float64)
                break

    # Weighted residual variance, coherence, and parameter standard error
    w_norm = w / max(np.max(w), 1e-12)
    eff_dof = max(int(round(np.sum(w_norm))), 3)
    wX = X * np.sqrt(w_norm)[:, None]
    wy = y * np.sqrt(w_norm)
    y_hat = wX @ beta
    res_power = float(np.real(np.vdot(wy - y_hat, wy - y_hat)))
    tot_power = max(float(np.real(np.vdot(wy, wy))), 1e-30)
    coh_r2 = float(np.clip(1.0 - res_power / tot_power, 0.0, 1.0))

    s2 = res_power / max(eff_dof - 2, 1)
    xtx_inv = np.linalg.pinv(wX.conj().T @ wX)
    se = np.sqrt(np.maximum(s2 * np.real(np.diag(xtx_inv)), 0.0))
    return beta, se, coh_r2, eff_dof


def read_phoenix_clc(clc_path: str | Path) -> dict[str, Any]:
    """
    Decode a binary Phoenix `.CLC` magnetic induction coil sensor calibration file
    (e.g., `MT5C3308.CLC`). Returns frequency array, raw complex coil transfer function
    `response` (`V_out / B_in` normalized), high-pass feedback corner frequency `fc_hz`,
    and an evaluator function `eval_response(freqs_hz)` for exact frequency-domain deconvolution.
    """
    clc_path = Path(clc_path)
    raw = clc_path.read_bytes()
    sensor_id = raw[56:72].replace(b"\x00", b"").decode("latin-1", errors="ignore").strip() or clc_path.stem
    n_recs = (len(raw) - 132) // 32
    recs = [struct.unpack_from("<hfhffffff", raw, 132 + k * 32) for k in range(max(n_recs, 0))]
    freqs = np.array([r[1] for r in recs], dtype=np.float64)
    c_raw = np.array([r[3] + 1j * r[4] for r in recs], dtype=np.complex128)
    c_cal = np.array([r[7] + 1j * r[8] for r in recs], dtype=np.complex128)
    order = np.argsort(freqs)
    freqs, c_raw, c_cal = freqs[order], c_raw[order], c_cal[order]
    fc_hz = float(abs(freqs[0] * np.imag(c_cal[0] / c_raw[0] - 1.0))) if len(freqs) else 0.254

    def eval_response(f_hz: np.ndarray) -> np.ndarray:
        f_arr = np.asarray(f_hz, dtype=np.float64)
        out = np.ones_like(f_arr, dtype=np.complex128)
        if len(freqs) == 0:
            return out
        hi = f_arr >= freqs[0]
        lo = (f_arr > 0) & (~hi)
        if np.any(hi):
            out[hi] = np.interp(f_arr[hi], freqs, c_raw.real) + 1j * np.interp(f_arr[hi], freqs, c_raw.imag)
        if np.any(lo):
            out[lo] = c_cal[0] / (1.0 - 1j * fc_hz / f_arr[lo])
        # Scale factor 10.0 converts 0.1 V/nT normalized CLC curve to HNOM (100 mV/nT)
        return 10.0 * np.conj(out)

    return {
        "sensor_id": sensor_id,
        "freq_hz": freqs,
        "response_raw": c_raw,
        "corner_freq_hz": fc_hz,
        "eval_response": eval_response,
    }


def _find_clc_calibrators(run: dict[str, Any], cal_dir: str | Path | None = None) -> dict[str, Any]:
    """Locate Phoenix `.CLC` coil files matching `HXSN`, `HYSN`, `HZSN` in nearby `CAL` folders."""
    meta = run.get("metadata", {})
    file_str = run.get("file", "")
    if not file_str or Path(file_str).suffix.lower() not in (".ts2", ".ts3", ".ts4", ".ts5"):
        return {}

    search_dirs: list[Path] = []
    if cal_dir is not None:
        search_dirs.append(Path(cal_dir))
    p = Path(file_str).resolve().parent
    for anc in [p, p.parent, p.parent.parent]:
        for sub in ("CAL", "cal", "."):
            cand = anc / sub
            if cand.is_dir() and cand not in search_dirs:
                search_dirs.append(cand)

    cal_map: dict[str, Any] = {}
    for ch_name, tag in [("Hx", "HXSN"), ("Hy", "HYSN"), ("Hz", "HZSN")]:
        sn = str(meta.get(tag, "")).strip()
        if not sn:
            continue
        for sdir in search_dirs:
            matches = list(sdir.glob(f"{sn}.CLC")) + list(sdir.glob(f"{sn}.clc"))
            if matches:
                cal_map[ch_name] = read_phoenix_clc(matches[0])["eval_response"]
                break
    return cal_map


def estimate_tf_from_timeseries(
    ts_inputs: dict[str, Any] | list[dict[str, Any]],
    freqs_per_decade: int = 8,
    window_lengths_pow2: tuple[int, ...] = (256, 1024, 4096),
    cal_dir: str | Path | None = None,
) -> MTSounding:
    """
    Estimate broadband Magnetotelluric transfer functions (Impedance Z, Tipper T,
    Multiple Coherence, and uncertainties) directly from one or more calibrated
    time-series runs (`Ex, Ey, Hx, Hy[, Hz, Rx, Ry]`) using multi-scale Hann STFT
    and Huber/Bisquare robust IRLS regression.

    Automatically applies binary `.CLC` induction coil frequency-response deconvolution
    when given raw Phoenix `.TSn` files alongside a `CAL/` directory, and works out-of-the-box
    on calibrated time series from any instrument (Metronix, Zonge, Modern Phoenix, LEMI, NIMS, CSV).
    """
    runs = ts_inputs if isinstance(ts_inputs, list) else [ts_inputs]
    runs = sorted(runs, key=lambda r: float(r["sample_rate"]), reverse=True)

    meta0 = runs[0].get("metadata", {})
    station = str(meta0.get("SITE", "MT_STATION"))
    survey = str(meta0.get("SRVY", "MT_SURVEY"))
    lat = float(meta0.get("latitude", 0.0))
    lon = float(meta0.get("longitude", 0.0))
    elev = float(meta0.get("elevation_m", 0.0))

    freq_results: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []

    for run in runs:
        fs = float(run["sample_rate"])
        df: pd.DataFrame = run["data"]
        for req in ("Ex", "Ey", "Hx", "Hy"):
            if req not in df.columns:
                raise ValueError(f"Time-series run (fs={fs} Hz) is missing required channel '{req}'.")

        clc_evaluators = _find_clc_calibrators(run, cal_dir=cal_dir)
        has_hz = "Hz" in df.columns
        has_rr = ("Rx" in df.columns) and ("Ry" in df.columns)
        cols = ["Ex", "Ey", "Hx", "Hy"] + (["Hz"] if has_hz else []) + (["Rx", "Ry"] if has_rr else [])
        arr = df[cols].to_numpy(dtype=np.float64)

        # Split burst recordings (e.g., Phoenix .TS3/.TS4) into contiguous gap-free segments
        if isinstance(df.index, pd.DatetimeIndex) and len(df) > 2:
            t_sec = df.index.asi8.astype(np.float64) * 1e-9
            gaps = np.where(np.diff(t_sec) > (1.6 / fs))[0] + 1
            contiguous_chunks = np.split(arr, gaps)
        else:
            contiguous_chunks = [arr]

        for nperseg in sorted(set(window_lengths_pow2)):
            valid_chunks = [c for c in contiguous_chunks if len(c) >= nperseg]
            if not valid_chunks:
                continue

            step = max(nperseg // 2, 1)
            win_1d = np.hanning(nperseg)
            win_norm = float(np.sqrt(np.sum(win_1d ** 2)))
            win_3d = win_1d[None, None, :]
            max_windows = 1500
            fft_batch_size = 256

            # Batched STFT via sliding_window_view (mathematically identical to per-window rfft loop)
            fft_batches: list[np.ndarray] = []
            win_collected = 0
            for ch_arr in valid_chunks:
                remaining = max_windows - win_collected
                if remaining <= 0:
                    break
                # sliding_window_view along axis=0 -> (n_win_all, n_cols, nperseg)
                w_view = np.lib.stride_tricks.sliding_window_view(ch_arr, nperseg, axis=0)[::step]
                n_take = min(w_view.shape[0], remaining)
                for b_start in range(0, n_take, fft_batch_size):
                    seg = np.array(w_view[b_start:min(b_start + fft_batch_size, n_take)], dtype=np.float64, copy=True)
                    seg -= np.mean(seg, axis=2, keepdims=True)
                    spec = np.fft.rfft(seg * win_3d, axis=2) / win_norm  # (batch, n_cols, n_rfft)
                    fft_batches.append(np.swapaxes(spec, 1, 2))          # (batch, n_rfft, n_cols)
                win_collected += n_take

            if win_collected < 8:
                continue

            F_cube = np.concatenate(fft_batches, axis=0)  # (n_win, n_rfft, n_cols)
            fft_freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)

            # Apply Phoenix .CLC induction coil complex sensor deconvolution if present
            if clc_evaluators:
                safe_f = np.maximum(fft_freqs, 1e-6)
                for col_idx, ch_label in enumerate(cols):
                    if ch_label in clc_evaluators:
                        resp = clc_evaluators[ch_label](safe_f)
                        F_cube[:, 1:, col_idx] = F_cube[:, 1:, col_idx] / resp[None, 1:]

            # Restrict each window length to its optimal well-resolved octave/decade band
            f_min = max(6.0 * fs / nperseg, fft_freqs[2])
            f_max = 0.28 * fs if nperseg == min(window_lengths_pow2) else min(0.12 * fs, 48.0 * fs / nperseg)
            if f_max <= f_min:
                continue

            n_targets = max(int(round(np.log10(f_max / f_min) * freqs_per_decade)), 2)
            target_freqs = np.logspace(np.log10(f_max), np.log10(f_min), n_targets)

            for fc in target_freqs:
                # 15% fractional bandwidth spectral pooling around target frequency fc
                bw_mask = (fft_freqs >= fc * 0.86) & (fft_freqs <= fc * 1.16)
                if not np.any(bw_mask):
                    nearest = int(np.argmin(np.abs(fft_freqs - fc)))
                    if nearest == 0:
                        continue
                    bw_mask[nearest] = True

                f_actual = float(np.mean(fft_freqs[bw_mask]))
                sub = F_cube[:, bw_mask, :].reshape(-1, F_cube.shape[-1])
                if sub.shape[0] < 8:
                    continue

                Ex_f = sub[:, 0]
                Ey_f = sub[:, 1]
                H_f = sub[:, 2:4]
                idx_cursor = 4
                Hz_f = sub[:, idx_cursor] if has_hz else None
                if has_hz:
                    idx_cursor += 1
                R_f = sub[:, idx_cursor:idx_cursor + 2] if has_rr else H_f

                z_x, se_x, cx, dof_x = _robust_irls_complex_regression(H_f, R_f, Ex_f)
                z_y, se_y, cy, dof_y = _robust_irls_complex_regression(H_f, R_f, Ey_f)

                Z_i = np.vstack([z_x, z_y])
                Z_err_i = np.maximum(np.vstack([se_x, se_y]), 0.02 * np.abs(Z_i))

                T_i = np.zeros((1, 2), dtype=np.complex128)
                T_err_i = np.full((1, 2), 0.02, dtype=np.float64)
                if Hz_f is not None:
                    t_z, se_t, _, _ = _robust_irls_complex_regression(H_f, R_f, Hz_f)
                    T_i[0, :] = t_z
                    T_err_i[0, :] = np.maximum(se_t, 0.01)

                freq_results.append((f_actual, Z_i, Z_err_i, T_i, T_err_i, cx, cy, float(min(dof_x, dof_y))))

    if not freq_results:
        raise RuntimeError("Insufficient contiguous time-series samples to estimate MT transfer functions.")

    # Deduplicate overlapping frequencies across multi-rate bands / window lengths (keep highest DOF * coherence)
    freq_results.sort(key=lambda item: item[0], reverse=True)
    merged: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []
    for item in freq_results:
        if not merged:
            merged.append(item)
            continue
        prev = merged[-1]
        if abs(np.log10(prev[0] / item[0])) < (0.45 / freqs_per_decade):
            score_prev = (prev[5] + prev[6]) * np.sqrt(prev[7])
            score_curr = (item[5] + item[6]) * np.sqrt(item[7])
            if score_curr > score_prev:
                merged[-1] = item
        else:
            merged.append(item)

    return MTSounding(
        station=station,
        survey=survey,
        latitude=lat,
        longitude=lon,
        elevation=elev,
        frequency=np.array([m[0] for m in merged], dtype=np.float64),
        Z=np.array([m[1] for m in merged], dtype=np.complex128),
        Z_err=np.array([m[2] for m in merged], dtype=np.float64),
        T=np.array([m[3] for m in merged], dtype=np.complex128),
        T_err=np.array([m[4] for m in merged], dtype=np.float64),
        coherence_ex=np.array([m[5] for m in merged], dtype=np.float64),
        coherence_ey=np.array([m[6] for m in merged], dtype=np.float64),
        dof=np.array([m[7] for m in merged], dtype=np.float64),
        info_lines=[f"Estimated from raw time series via robust Huber/Bisquare STFT ({len(runs)} band(s))"],
        tbl_metadata=meta0,
    )


def load_universal_mt(
    source: str | Path | list[str | Path],
    apply_mpk_selection: bool = True,
    max_ts_records: int | None = 600,
    **kwargs: Any,
) -> MTSounding:
    """
    Universal Magnetotelluric Loader — accepts ANY supported MT file, list of files, or station folder
    and returns a standardized `MTSounding` ready for `smooth_mt_sounding()` and `write_edi()`.

    Auto-detects:
      1. Phoenix Legacy folder or `.MTH`/`.MTL` cross-power files -> `load_phoenix_station()`
      2. SEG `.edi` (`MTSECT` or `SPECTRASECT`) -> `read_edi_native()` (or `mt_metadata.TF`)
      3. Processed transfer functions (`.xml` EMTF-XML, `.zmm`/`.zrr`/`.zss` Egbert EMTF,
         `.j` BIRRP, `.avg` Zonge) -> `mt_metadata.transfer_functions.core.TF`
      4. Raw time-series files or station folders from Phoenix (`.TS3/.TS4/.TS5` or `.td_*`/`.bin`),
         Metronix (`.atss`), Zonge ZEN (`.z3d`), LEMI (`.txt`/`.b423`), NIMS (`.bnn`),
         MiniSEED (`.mseed`), or tabular `.csv`/`.parquet` -> `read_universal_timeseries()`
         followed by `estimate_tf_from_timeseries()`!
    """
    # List of raw time-series files (e.g. multi-band .TS3/.TS4/.TS5 or multi-channel .z3d)
    if isinstance(source, (list, tuple)):
        first_ext = Path(source[0]).suffix.lower()
        if first_ext == ".z3d":
            ts_run = read_universal_timeseries(list(source), **kwargs)
            return estimate_tf_from_timeseries(ts_run)
        ts_runs = [read_universal_timeseries(p, max_records=max_ts_records, **kwargs) for p in source]
        return estimate_tf_from_timeseries(ts_runs)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"MT source not found: {path}")

    # Directory auto-discovery
    if path.is_dir():
        if list(path.glob("*.MTH")) or list(path.glob("*.mth")) or list(path.glob("*.MTL")) or list(path.glob("*.mtl")):
            return load_phoenix_station(path, apply_mpk_selection=apply_mpk_selection)

        for tf_ext in ("*.edi", "*.EDI", "*.zmm", "*.zrr", "*.zss", "*.xml", "*.j", "*.avg"):
            matches = sorted(path.glob(tf_ext))
            if matches:
                return load_universal_mt(matches[0], **kwargs)

        # Look for raw time-series runs inside the folder
        tsn_files = sorted({
            p.resolve() for ext in ("*.TS3", "*.TS4", "*.TS5", "*.ts3", "*.ts4", "*.ts5") for p in path.glob(ext)
        })
        if tsn_files:
            runs = [read_phoenix_timeseries(f, max_records=max_ts_records) for f in tsn_files]
            return estimate_tf_from_timeseries(runs)

        z3d_files = sorted({p.resolve() for ext in ("*.z3d", "*.Z3D") for p in path.glob(ext)})
        if z3d_files:
            ts_run = read_universal_timeseries(list(z3d_files), **kwargs)
            return estimate_tf_from_timeseries(ts_run)

        for vendor_ext in ("*.td_24k", "*.td_150", "*.td_30", "*.atss", "*.b423", "*.bnn", "*.mseed", "*.csv"):
            v_files = sorted(path.glob(vendor_ext))
            if v_files:
                runs = [read_universal_timeseries(f, max_records=max_ts_records, **kwargs) for f in v_files[:3]]
                return estimate_tf_from_timeseries(runs)

        raise ValueError(f"No recognized MT transfer-function or time-series files found in directory: {path}")

    # Single file dispatch
    ext = path.suffix.lower()
    if ext in (".mth", ".mtl"):
        return load_phoenix_station(path.parent, apply_mpk_selection=apply_mpk_selection)

    if ext == ".edi":
        return read_edi_native(path)

    if ext in (".xml", ".zmm", ".zrr", ".zss", ".j", ".avg"):
        try:
            from mt_metadata.transfer_functions.core import TF
        except ImportError as exc:
            raise ImportError(
                f"Loading '{ext}' transfer-function files requires `mt_metadata` "
                "(available in your `Python 3 (GEOPHYSICS)` Jupyter kernel)."
            ) from exc
        tf_obj = TF(fn=path)
        tf_obj.read()
        return _tf_object_to_mtsounding(tf_obj, path)

    # Otherwise treat as raw time-series file and compute robust MT transfer functions
    ts_run = read_universal_timeseries(path, max_records=max_ts_records, **kwargs)
    return estimate_tf_from_timeseries(ts_run)


# =============================================================================
# 8. Static Shift Diagnosis & Correction
# =============================================================================

def _fold_phase_xy_yx(phase_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (phase_xy, phase_yx + 180 folded into [-180, 180]) in degrees."""
    p_xy = phase_deg[:, 0, 1].copy()
    p_yx = (phase_deg[:, 1, 0] + 180.0) % 360.0
    p_yx = np.where(p_yx > 180.0, p_yx - 360.0, p_yx)
    return p_xy, p_yx


def diagnose_static_shift(
    sounding: MTSounding,
    high_freq_min_hz: float = 10.0,
    split_ratio_mild: float = 1.35,
    split_ratio_severe: float = 2.5,
    phase_agree_deg: float = 12.0,
) -> dict[str, Any]:
    """
    Diagnose potential galvanic static shifts on an `MTSounding`.

    Evaluates:
      1. High-frequency split between TE (`rho_xy`) and TM (`rho_yx`) apparent resistivity.
      2. High-frequency phase agreement `|phi_xy - (phi_yx + 180)|` (parallel resistivity offset
         with matching phases is the classic hallmark of near-surface galvanic static shift).
      3. Broad-band median log10(`rho_xy / rho_yx`) offset and consistency (IQR).
      4. Suggested multiplicative shift factors `S_xy`, `S_yx` (so `rho_corr = rho / S`).

    Returns a dictionary with diagnostic metrics, `severity` ('none', 'mild', 'moderate',
    'severe'), `is_static_shift_likely`, `recommended_method`, and a human-readable `summary`.
    """
    freqs = sounding.frequency
    rho = sounding.rho_app
    rho_xy = rho[:, 0, 1]
    rho_yx = rho[:, 1, 0]
    p_xy, p_yx = _fold_phase_xy_yx(sounding.phase_deg)

    # Select reliable high-frequency band (default f >= 10 Hz, or top 25% of frequencies)
    hf_mask = (freqs >= high_freq_min_hz) & np.isfinite(rho_xy) & np.isfinite(rho_yx) & (rho_xy > 0) & (rho_yx > 0)
    if np.sum(hf_mask) < 4:
        n_top = max(4, int(round(0.25 * len(freqs))))
        order = np.argsort(freqs)[::-1]
        hf_mask = np.zeros(len(freqs), dtype=bool)
        hf_mask[order[: min(n_top, len(freqs))]] = True

    ratio_hf = rho_xy[hf_mask] / np.maximum(rho_yx[hf_mask], 1e-12)
    med_ratio = float(np.nanmedian(ratio_hf))
    inv_ratio = max(med_ratio, 1.0 / max(med_ratio, 1e-12))
    log_split_iqr = float(np.nanpercentile(np.log10(ratio_hf), 75) - np.nanpercentile(np.log10(ratio_hf), 25))
    phase_diff_hf = float(np.nanmedian(np.abs(p_xy[hf_mask] - p_yx[hf_mask])))

    hf_rho_xy = float(np.nanmedian(rho_xy[hf_mask]))
    hf_rho_yx = float(np.nanmedian(rho_yx[hf_mask]))
    hf_rho_geom = float(np.sqrt(hf_rho_xy * hf_rho_yx))

    # Suggested geometric-mean shift factors S (rho_corr = rho_raw / S)
    suggested_shift_xy = hf_rho_xy / max(hf_rho_geom, 1e-12)
    suggested_shift_yx = hf_rho_yx / max(hf_rho_geom, 1e-12)

    # Classify severity & distinguish static shift from genuine 2D/3D induction
    if inv_ratio < split_ratio_mild:
        severity = "none"
        likely_static = False
        rec_method = "none"
        note = "High-frequency TE/TM curves converge closely; no significant static shift detected."
    elif phase_diff_hf <= phase_agree_deg:
        likely_static = True
        if inv_ratio >= split_ratio_severe:
            severity = "severe"
        elif inv_ratio >= 1.8:
            severity = "moderate"
        else:
            severity = "mild"
        rec_method = "geometric_mean" if log_split_iqr < 0.25 else "target_rho"
        note = (
            f"Classic static shift signature: high-frequency rho_xy/rho_yx={med_ratio:.2f} "
            f"(factor {inv_ratio:.2f}x) while phases agree within {phase_diff_hf:.1f}°. "
            f"Use TEM/VES 'target_rho' if available, otherwise 'geometric_mean' or 'spatial_filter'."
        )
    else:
        likely_static = False
        severity = "mild" if inv_ratio < split_ratio_severe else "moderate"
        rec_method = "none"
        note = (
            f"High-frequency rho split is {inv_ratio:.2f}x BUT phases also diverge by {phase_diff_hf:.1f}° "
            f"(> {phase_agree_deg:.1f}°). This may indicate genuine shallow 2D/3D structure or noise "
            f"rather than a pure galvanic static shift. Inspect phase tensor before shifting."
        )

    return {
        "station": sounding.station,
        "high_freq_band_hz": (float(np.min(freqs[hf_mask])), float(np.max(freqs[hf_mask]))),
        "n_hf_points": int(np.sum(hf_mask)),
        "hf_rho_xy_ohmm": hf_rho_xy,
        "hf_rho_yx_ohmm": hf_rho_yx,
        "hf_rho_geom_ohmm": hf_rho_geom,
        "hf_rho_ratio_xy_yx": med_ratio,
        "split_factor": inv_ratio,
        "hf_log_split_iqr": log_split_iqr,
        "hf_phase_diff_deg": phase_diff_hf,
        "is_static_shift_likely": likely_static,
        "severity": severity,
        "recommended_method": rec_method,
        "suggested_shift_xy": suggested_shift_xy,
        "suggested_shift_yx": suggested_shift_yx,
        "summary": note,
    }


def correct_static_shift(
    sounding: MTSounding,
    method: str = "geometric_mean",
    high_freq_min_hz: float = 10.0,
    shift_xy: float = 1.0,
    shift_yx: float = 1.0,
    target_rho_ohmm: float | None = None,
    reference_soundings: list[MTSounding] | None = None,
) -> tuple[MTSounding, dict[str, Any]]:
    """
    Apply static shift correction to an `MTSounding` (`rho_corr = rho / S`, `Z_corr = Z / sqrt(S)`).

    Supported `method` options:
      - `'geometric_mean'` : Shifts both TE (`xy`) and TM (`yx`) to match their high-frequency geometric mean.
      - `'xy_to_yx'`       : Shifts `xy` mode to align with `yx` at high frequency.
      - `'yx_to_xy'`       : Shifts `yx` mode to align with `xy` at high frequency.
      - `'target_rho'`     : Shifts both `xy` and `yx` to match `target_rho_ohmm` (e.g. from TEM or VES/DC).
      - `'spatial_filter'` : Shifts both modes to the spatial median high-frequency resistivity across
                             `reference_soundings` (neighboring unshifted stations).
      - `'manual'`         : Applies explicit multiplicative shift factors `shift_xy` and `shift_yx`
                             (where `S > 1` lowers apparent resistivity, `S < 1` raises it).
      - `'none'`           : Returns an unmodified copy (`S_xy = S_yx = 1.0`).

    Returns `(corrected_sounding, info_dict)`.
    """
    diag = diagnose_static_shift(sounding, high_freq_min_hz=high_freq_min_hz)
    m = method.lower().strip()

    s_xy, s_yx = 1.0, 1.0
    if m == "none":
        pass
    elif m == "geometric_mean":
        s_xy = diag["suggested_shift_xy"]
        s_yx = diag["suggested_shift_yx"]
    elif m == "xy_to_yx":
        s_xy = diag["hf_rho_xy_ohmm"] / max(diag["hf_rho_yx_ohmm"], 1e-12)
        s_yx = 1.0
    elif m == "yx_to_xy":
        s_xy = 1.0
        s_yx = diag["hf_rho_yx_ohmm"] / max(diag["hf_rho_xy_ohmm"], 1e-12)
    elif m == "target_rho":
        if target_rho_ohmm is None or target_rho_ohmm <= 0:
            raise ValueError("Method 'target_rho' requires a positive `target_rho_ohmm` value (e.g. from TEM/VES).")
        s_xy = diag["hf_rho_xy_ohmm"] / float(target_rho_ohmm)
        s_yx = diag["hf_rho_yx_ohmm"] / float(target_rho_ohmm)
    elif m == "spatial_filter":
        if not reference_soundings:
            raise ValueError("Method 'spatial_filter' requires `reference_soundings=[...]`.")
        ref_rhos = [
            diagnose_static_shift(rs, high_freq_min_hz=high_freq_min_hz)["hf_rho_geom_ohmm"]
            for rs in reference_soundings
        ]
        spatial_ref = float(np.nanmedian(ref_rhos))
        s_xy = diag["hf_rho_xy_ohmm"] / max(spatial_ref, 1e-12)
        s_yx = diag["hf_rho_yx_ohmm"] / max(spatial_ref, 1e-12)
    elif m == "manual":
        if shift_xy <= 0 or shift_yx <= 0:
            raise ValueError("Static shift factors `shift_xy` and `shift_yx` must be positive.")
        s_xy = float(shift_xy)
        s_yx = float(shift_yx)
    else:
        raise ValueError(
            f"Unknown static shift method '{method}'. Choose from "
            "'geometric_mean', 'xy_to_yx', 'yx_to_xy', 'target_rho', 'spatial_filter', 'manual', 'none'."
        )

    # Galvanic distortion scales rows of Z: E_obs = C * E_true -> Z_obs = C * Z_true
    # For diagonal shift matrix diag(sqrt(S_xy), sqrt(S_yx)), divide row 0 (Ex) by sqrt(S_xy)
    # and row 1 (Ey) by sqrt(S_yx).
    g_x = 1.0 / np.sqrt(s_xy)
    g_y = 1.0 / np.sqrt(s_yx)

    Z_corr = sounding.Z.copy()
    Z_err_corr = sounding.Z_err.copy()
    Z_corr[:, 0, :] *= g_x
    Z_corr[:, 1, :] *= g_y
    Z_err_corr[:, 0, :] *= g_x
    Z_err_corr[:, 1, :] *= g_y

    info = {
        "method": m,
        "shift_xy_applied": float(s_xy),
        "shift_yx_applied": float(s_yx),
        "pre_diagnosis": diag,
    }
    corrected = MTSounding(
        station=sounding.station,
        survey=sounding.survey,
        latitude=sounding.latitude,
        longitude=sounding.longitude,
        elevation=sounding.elevation,
        frequency=sounding.frequency.copy(),
        Z=Z_corr,
        Z_err=Z_err_corr,
        T=sounding.T.copy(),
        T_err=sounding.T_err.copy(),
        coherence_ex=sounding.coherence_ex.copy(),
        coherence_ey=sounding.coherence_ey.copy(),
        dof=sounding.dof.copy(),
        spectra_7x7=None,
        info_lines=sounding.info_lines + [
            f"STATIC SHIFT CORRECTION: method={m}, S_xy={s_xy:.4f}, S_yx={s_yx:.4f}"
        ],
        tbl_metadata=dict(sounding.tbl_metadata),
    )
    return corrected, info


def plot_static_shift(
    original: MTSounding,
    corrected: MTSounding,
    info: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot apparent resistivity & phase before vs. after static shift correction."""
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.8, 1.0]})

    ax = axes[0]
    ax.loglog(original.period, original.rho_app[:, 0, 1], "o--", ms=3.5, alpha=0.5, color="#1f77b4", label=r"Original $\rho_{xy}$")
    ax.loglog(original.period, original.rho_app[:, 1, 0], "s--", ms=3.5, alpha=0.5, color="#d62728", label=r"Original $\rho_{yx}$")
    ax.loglog(corrected.period, corrected.rho_app[:, 0, 1], "-", lw=2.2, color="#08519c", label=r"Corrected $\rho_{xy}$")
    ax.loglog(corrected.period, corrected.rho_app[:, 1, 0], "-", lw=2.2, color="#a50f15", label=r"Corrected $\rho_{yx}$")
    ax.set_ylabel(r"Apparent Resistivity ($\Omega\cdot\mathrm{m}$)")
    title_extra = ""
    if info:
        title_extra = f" | {info['method']} (S_xy={info['shift_xy_applied']:.2f}, S_yx={info['shift_yx_applied']:.2f})"
    ax.set_title(f"Station {original.station} — Static Shift Correction{title_extra}", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9)

    ax = axes[1]
    p_xy, p_yx = _fold_phase_xy_yx(corrected.phase_deg)
    ax.semilogx(corrected.period, p_xy, "o-", ms=3.5, color="#08519c", label=r"Phase $\phi_{xy}$ (unchanged)")
    ax.semilogx(corrected.period, p_yx, "s-", ms=3.5, color="#a50f15", label=r"Phase $\phi_{yx} + 180^\circ$ (unchanged)")
    ax.set_ylabel("Phase (deg)")
    ax.set_xlabel("Period T (seconds)")
    ax.set_ylim(-10, 100)
    ax.axhline(45.0, color="gray", ls=":", lw=1)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# =============================================================================
# 9. Impedance Tensor Rotation, Phase Tensor Analysis & Strike Estimation
# =============================================================================

def rotate_mt_sounding(sounding: MTSounding, angle_deg: float) -> MTSounding:
    """
    Rotate impedance tensor `Z` and tipper `T` clockwise from North by `angle_deg` degrees.

    Standard MT coordinate rotation:
      `R(theta) = [[cos(t), sin(t)], [-sin(t), cos(t)]]`
      `Z' = R @ Z @ R.T`
      `T' = T @ R.T`
    Propagates impedance and tipper variances consistently.
    """
    theta = np.deg2rad(float(angle_deg))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, s], [-s, c]], dtype=np.float64)

    Z_rot = np.einsum("ij,njk,lk->nil", R, sounding.Z, R)
    # Propagate variances assuming uncorrelated component errors: Var(Z'_il) = sum_{j,k} (R_ij R_lk)^2 Var(Z_jk)
    W2 = np.einsum("ij,lk->iljk", R**2, R**2)
    Z_var = sounding.Z_err ** 2
    Z_err_rot = np.sqrt(np.maximum(np.einsum("iljk,njk->nil", W2, Z_var), 0.0))

    T_rot = np.einsum("nik,lk->nil", sounding.T, R)
    T_var = sounding.T_err ** 2
    T_err_rot = np.sqrt(np.maximum(np.einsum("lk,nik->nil", R**2, T_var), 0.0))

    prev_rot = float(sounding.tbl_metadata.get("rotation_angle_deg", 0.0))
    new_meta = dict(sounding.tbl_metadata)
    new_meta["rotation_angle_deg"] = (prev_rot + float(angle_deg)) % 360.0

    return MTSounding(
        station=sounding.station,
        survey=sounding.survey,
        latitude=sounding.latitude,
        longitude=sounding.longitude,
        elevation=sounding.elevation,
        frequency=sounding.frequency.copy(),
        Z=Z_rot,
        Z_err=Z_err_rot,
        T=T_rot,
        T_err=T_err_rot,
        coherence_ex=sounding.coherence_ex.copy(),
        coherence_ey=sounding.coherence_ey.copy(),
        dof=sounding.dof.copy(),
        spectra_7x7=None,
        info_lines=sounding.info_lines + [
            f"ROTATED: +{float(angle_deg):.2f} deg CW from North (cumulative={new_meta['rotation_angle_deg']:.2f} deg)"
        ],
        tbl_metadata=new_meta,
    )


def compute_phase_tensor(
    sounding: MTSounding,
    beta_3d_threshold: float = 3.0,
    ellipticity_1d_threshold: float = 0.1,
) -> pd.DataFrame:
    """
    Compute the galvanic-distortion-free Phase Tensor `Phi = X^{-1} Y` (Caldwell, Bibby & Brown, 2004),
    where `Z = X + iY`, for every frequency in `sounding`.

    Returns a DataFrame with:
      - `freq_hz`, `period_s`
      - `phi_min_deg`, `phi_max_deg` (principal phase angles)
      - `alpha_deg`, `beta_deg` (skew angle; `|beta| >= 3°` suggests 3D structure)
      - `ellipticity` (`(Phi_max - Phi_min) / (Phi_max + Phi_min)`)
      - `pt_azimuth_deg` (`alpha - beta`, major axis azimuth mod 180°)
      - `pt_strike_deg` (`(alpha - beta) mod 90°`, accounting for 90° TE/TM ambiguity)
      - `swift_strike_deg` (classic Swift impedance-invariant strike mod 90°)
      - `tipper_strike_deg` (strike perpendicular to real induction arrow mod 180°, if Hz present)
      - `dimensionality` (`'1D'`, `'2D'`, or `'3D'`)
    """
    n = len(sounding.frequency)
    rows = []

    for i in range(n):
        f = float(sounding.frequency[i])
        Zi = sounding.Z[i]
        X = Zi.real
        Y = Zi.imag

        # Swift strike (mod 90 deg)
        z_diff = Zi[0, 0] - Zi[1, 1]
        z_sum = Zi[0, 1] + Zi[1, 0]
        denom_sw = np.abs(z_diff) ** 2 - np.abs(z_sum) ** 2
        numer_sw = 2.0 * np.real(z_diff * np.conj(z_sum))
        swift_deg = float(np.rad2deg(0.25 * np.arctan2(numer_sw, denom_sw)) % 90.0)

        # Real Tipper induction arrow strike (perpendicular to Parkinson arrow)
        Ti = sounding.T[i, 0, :]
        t_mag_re = float(np.hypot(Ti[0].real, Ti[1].real))
        if t_mag_re > 0.02:
            arrow_az = np.rad2deg(np.arctan2(Ti[1].real, Ti[0].real))
            tip_strike = float((arrow_az + 90.0) % 180.0)
        else:
            tip_strike = np.nan

        det_X = float(np.linalg.det(X))
        if not np.isfinite(det_X) or abs(det_X) < 1e-24:
            rows.append({
                "freq_hz": f, "period_s": 1.0 / f,
                "phi_min_deg": np.nan, "phi_max_deg": np.nan,
                "alpha_deg": np.nan, "beta_deg": np.nan,
                "ellipticity": np.nan, "pt_azimuth_deg": np.nan,
                "pt_strike_deg": np.nan, "swift_strike_deg": swift_deg,
                "tipper_strike_deg": tip_strike, "dimensionality": "invalid",
            })
            continue

        Phi = np.linalg.solve(X, Y)
        tr = Phi[0, 0] + Phi[1, 1]
        skew_diff = Phi[0, 1] - Phi[1, 0]
        sym_diff = Phi[0, 0] - Phi[1, 1]
        sym_sum = Phi[0, 1] + Phi[1, 0]

        alpha_rad = 0.5 * np.arctan2(sym_sum, sym_diff)
        beta_rad = 0.5 * np.arctan2(skew_diff, tr)

        phi1 = 0.5 * np.hypot(tr, skew_diff)
        phi2 = 0.5 * np.hypot(sym_diff, sym_sum)
        phi_max_val = max(phi1 + phi2, 1e-12)
        phi_min_val = abs(phi1 - phi2)

        # Preserve sign of determinant for principal phase angle direction
        det_phi = float(np.linalg.det(Phi))
        if det_phi < 0:
            phi_min_val = -phi_min_val

        ellip = float((phi_max_val - abs(phi_min_val)) / max(phi_max_val + abs(phi_min_val), 1e-12))
        alpha_deg = float(np.rad2deg(alpha_rad))
        beta_deg = float(np.rad2deg(beta_rad))
        pt_az = float((alpha_deg - beta_deg) % 180.0)
        pt_strike = float(pt_az % 90.0)

        if abs(beta_deg) >= beta_3d_threshold:
            dim = "3D"
        elif ellip < ellipticity_1d_threshold:
            dim = "1D"
        else:
            dim = "2D"

        rows.append({
            "freq_hz": f,
            "period_s": 1.0 / f,
            "phi_min_deg": float(np.rad2deg(np.arctan(phi_min_val))),
            "phi_max_deg": float(np.rad2deg(np.arctan(phi_max_val))),
            "alpha_deg": alpha_deg,
            "beta_deg": beta_deg,
            "ellipticity": ellip,
            "pt_azimuth_deg": pt_az,
            "pt_strike_deg": pt_strike,
            "swift_strike_deg": swift_deg,
            "tipper_strike_deg": tip_strike,
            "dimensionality": dim,
        })

    return pd.DataFrame(rows)


def _circular_mean_std_deg(angles_deg: np.ndarray, period_deg: float = 90.0) -> tuple[float, float]:
    """Circular mean and standard deviation for axial angles modulo `period_deg`."""
    valid = angles_deg[np.isfinite(angles_deg)]
    if len(valid) == 0:
        return 0.0, 0.0
    scale = 2.0 * np.pi / period_deg
    rad = valid * scale
    mean_c = np.mean(np.cos(rad))
    mean_s = np.mean(np.sin(rad))
    R = float(np.hypot(mean_c, mean_s))
    mean_ang = float((np.arctan2(mean_s, mean_c) / scale) % period_deg)
    std_ang = float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(R, 1e-12)), 0.0))) * (period_deg / 360.0))
    return mean_ang, std_ang


def estimate_strike(
    sounding: MTSounding,
    beta_3d_threshold: float = 3.0,
    ellipticity_1d_threshold: float = 0.1,
    min_coherence: float = 0.4,
) -> dict[str, Any]:
    """
    Automatic geoelectric strike & dimensionality estimation combining:
      - Phase Tensor strike (`alpha - beta`, galvanic-distortion-free)
      - Swift Z-invariant strike
      - Real Tipper induction arrow strike (used to break the 90° ambiguity when reliable)

    Returns a dictionary containing `recommended_strike_deg`, `strike_std_deg`,
    `pt_strike_deg`, `swift_strike_deg`, `tipper_strike_deg`, dimensionality percentages
    (`pct_1d`, `pct_2d`, `pct_3d`), and the full per-frequency `phase_tensor` DataFrame.
    """
    pt_df = compute_phase_tensor(
        sounding,
        beta_3d_threshold=beta_3d_threshold,
        ellipticity_1d_threshold=ellipticity_1d_threshold,
    )

    coh_mean = 0.5 * (sounding.coherence_ex + sounding.coherence_ey)
    good = (coh_mean >= min_coherence) & np.isfinite(pt_df["pt_strike_deg"].to_numpy())
    if np.sum(good) < 3:
        good = np.isfinite(pt_df["pt_strike_deg"].to_numpy())

    dim_sub = pt_df.loc[good, "dimensionality"]
    n_good = max(len(dim_sub), 1)
    pct_1d = 100.0 * float((dim_sub == "1D").sum()) / n_good
    pct_2d = 100.0 * float((dim_sub == "2D").sum()) / n_good
    pct_3d = 100.0 * float((dim_sub == "3D").sum()) / n_good

    # Prefer 2D frequencies for strike estimation; fall back to all reliable frequencies if few 2D bands
    strike_mask = good & (pt_df["dimensionality"] == "2D").to_numpy()
    if np.sum(strike_mask) < 3:
        strike_mask = good

    pt_strike, pt_std = _circular_mean_std_deg(pt_df.loc[strike_mask, "pt_strike_deg"].to_numpy(), period_deg=90.0)
    sw_strike, _ = _circular_mean_std_deg(pt_df.loc[strike_mask, "swift_strike_deg"].to_numpy(), period_deg=90.0)

    tip_vals = pt_df.loc[good, "tipper_strike_deg"].to_numpy()
    if np.sum(np.isfinite(tip_vals)) >= 3:
        tip_strike, _ = _circular_mean_std_deg(tip_vals, period_deg=180.0)
        # Resolve 90 deg ambiguity of pt_strike by choosing pt_strike or pt_strike + 90 closest to tip_strike
        cand1 = pt_strike
        cand2 = (pt_strike + 90.0) % 180.0
        d1 = min(abs(cand1 - tip_strike), 180.0 - abs(cand1 - tip_strike))
        d2 = min(abs(cand2 - tip_strike), 180.0 - abs(cand2 - tip_strike))
        rec_strike = cand1 if d1 <= d2 else cand2
    else:
        tip_strike = np.nan
        rec_strike = pt_strike

    return {
        "station": sounding.station,
        "recommended_strike_deg": float(rec_strike),
        "strike_std_deg": float(pt_std),
        "pt_strike_deg": float(pt_strike),
        "swift_strike_deg": float(sw_strike),
        "tipper_strike_deg": float(tip_strike) if np.isfinite(tip_strike) else None,
        "pct_1d": pct_1d,
        "pct_2d": pct_2d,
        "pct_3d": pct_3d,
        "phase_tensor": pt_df,
    }


def plot_phase_tensor(
    sounding: MTSounding,
    strike_info: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot Phase Tensor ellipses colored by skew angle `beta`, principal phase angles
    (`phi_max`, `phi_min`) with ellipticity, and a geoelectric strike rose diagram.
    """
    from matplotlib.patches import Ellipse

    if strike_info is None:
        strike_info = estimate_strike(sounding)
    pt_df: pd.DataFrame = strike_info["phase_tensor"]
    valid = pt_df.dropna(subset=["phi_max_deg", "phi_min_deg", "beta_deg", "pt_azimuth_deg"]).copy()

    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0], height_ratios=[1.0, 1.2])

    # Panel 1: Phase tensor ellipses vs log10(period)
    ax_el = fig.add_subplot(gs[0, 0])
    log_p = np.log10(valid["period_s"].to_numpy())
    beta_vals = valid["beta_deg"].to_numpy()
    norm = plt.Normalize(vmin=-10, vmax=10)
    cmap = plt.get_cmap("RdBu_r")

    # Subsample slightly if dense so ellipses remain readable
    step = max(1, len(valid) // 28)
    for idx in range(0, len(valid), step):
        row = valid.iloc[idx]
        x_pos = float(np.log10(row["period_s"]))
        major = 0.28
        minor = major * (1.0 - np.clip(float(row["ellipticity"]), 0.0, 0.9))
        # Display angle: North up (90 deg in matplotlib polar convention)
        mpl_angle = 90.0 - float(row["pt_azimuth_deg"])
        el = Ellipse(
            xy=(x_pos, 0.0), width=major, height=minor, angle=mpl_angle,
            facecolor=cmap(norm(float(row["beta_deg"]))), edgecolor="k", lw=0.6, alpha=0.92,
        )
        ax_el.add_patch(el)

    ax_el.set_xlim(log_p.min() - 0.35, log_p.max() + 0.35)
    ax_el.set_ylim(-0.55, 0.55)
    ax_el.set_yticks([])
    ax_el.set_xlabel(r"$\log_{10}(\mathrm{Period}\ T\ [\mathrm{s}])$")
    ax_el.set_title(
        f"Station {sounding.station} — Phase Tensor Ellipses (colored by Skew $\\beta$)",
        fontweight="bold",
    )
    ax_el.grid(True, axis="x", ls="--", alpha=0.35)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_el, pad=0.02, aspect=14)
    cbar.set_label(r"Skew $\beta$ (deg)", fontsize=9)

    # Panel 2: Principal phases & ellipticity
    ax_ph = fig.add_subplot(gs[1, 0])
    p = valid["period_s"].to_numpy()
    ax_ph.semilogx(p, valid["phi_max_deg"].to_numpy(), "o-", ms=3.5, color="#08519c", label=r"$\phi_{\max}$ (deg)")
    ax_ph.semilogx(p, valid["phi_min_deg"].to_numpy(), "s-", ms=3.5, color="#3182bd", label=r"$\phi_{\min}$ (deg)")
    ax_ph.set_ylabel("Principal Phase (deg)", color="#08519c")
    ax_ph.set_xlabel("Period T (seconds)")
    ax_ph.grid(True, which="both", ls="--", alpha=0.35)

    ax_ell = ax_ph.twinx()
    ax_ell.semilogx(p, valid["ellipticity"].to_numpy(), "^:", ms=3.5, color="#d62728", alpha=0.75, label="Ellipticity")
    ax_ell.set_ylabel("Ellipticity", color="#d62728")
    ax_ell.set_ylim(0, 1.0)
    lines1, labels1 = ax_ph.get_legend_handles_labels()
    lines2, labels2 = ax_ell.get_legend_handles_labels()
    ax_ph.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left", ncol=3)

    # Panel 3: Strike Rose Diagram
    ax_rose = fig.add_subplot(gs[:, 1], projection="polar")
    ax_rose.set_theta_zero_location("N")
    ax_rose.set_theta_direction(-1)
    strikes_mod90 = valid["pt_strike_deg"].to_numpy()
    # Mirror +180 deg for clean axial rose display
    all_ang = np.deg2rad(np.concatenate([strikes_mod90, strikes_mod90 + 180.0]))
    bins = np.linspace(0, 2 * np.pi, 37)
    counts, _ = np.histogram(all_ang, bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax_rose.bar(centers, counts, width=(2 * np.pi / 36) * 0.9, color="#2b8cbe", alpha=0.75, edgecolor="k", lw=0.4)

    rec = strike_info["recommended_strike_deg"]
    rec_orth = (rec + 90.0) % 180.0
    r_max = max(float(counts.max()), 1.0) * 1.15
    for ang in (rec_orth, rec_orth + 180.0):
        ax_rose.plot([np.deg2rad(ang), np.deg2rad(ang)], [0, r_max], color="#d62728", lw=1.4, ls="--", alpha=0.65)
    for ang in (rec, rec + 180.0):
        ax_rose.plot([np.deg2rad(ang), np.deg2rad(ang)], [0, r_max], color="#d62728", lw=2.3)
    ax_rose.set_title(
        f"Strike Rose (PT mod 90°)\nRec: {rec:.1f}° ± {strike_info['strike_std_deg']:.1f}° (dashed: {rec_orth:.1f}°)\n"
        f"1D:{strike_info['pct_1d']:.0f}% | 2D:{strike_info['pct_2d']:.0f}% | 3D:{strike_info['pct_3d']:.0f}%",
        fontsize=9.5, fontweight="bold", pad=14,
    )

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# =============================================================================
# 10. 1D MT Forward & Occam Smooth Inverse Modelling
# =============================================================================

MU_0 = 4.0 * np.pi * 1.0e-7  # Magnetic permeability of free space (H/m)
SI_TO_FIELD_Z = 1.0 / (4.0 * np.pi * 1.0e-4)  # Ohm -> (mV/km)/nT (~795.7747)


def forward_mt_1d_batch(
    frequencies_hz: np.ndarray,
    resistivities_batch: np.ndarray,
    thicknesses_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized batched 1D layered-earth MT forward response (Wait 1954 / Cagniard).

    Evaluates `B` resistivity models simultaneously over `N` frequencies — used to
    compute finite-difference Occam Jacobians in a single vectorized NumPy pass.

    Parameters
    ----------
    frequencies_hz : array (N,)
        Frequencies in Hz.
    resistivities_batch : array (B, M)
        Layer resistivities in Ohm.m for `B` models and `M` layers.
    thicknesses_m : array (M-1,)
        Shared layer thicknesses in meters (last layer is infinite half-space).

    Returns
    -------
    Z_field : complex array (B, N)
    rho_app : float array (B, N)
    phase_deg : float array (B, N)
    """
    f = np.asarray(frequencies_hz, dtype=np.float64)[None, :]      # (1, N)
    rho = np.asarray(resistivities_batch, dtype=np.float64)        # (B, M)
    thk = np.asarray(thicknesses_m, dtype=np.float64)              # (M-1,)
    if rho.ndim != 2:
        raise ValueError(f"Expected resistivities_batch to be 2D (B, M), got shape {rho.shape}.")
    n_layers = rho.shape[1]
    if len(thk) != n_layers - 1:
        raise ValueError(f"Expected len(thicknesses_m) == {n_layers - 1}, got {len(thk)}.")

    omega = 2.0 * np.pi * f
    iwm = 1j * omega * MU_0                                        # (1, N)
    Z_si = np.sqrt(iwm * rho[:, -1:])                              # (B, N)

    for j in range(n_layers - 2, -1, -1):
        rho_j = rho[:, j:j + 1]                                    # (B, 1)
        k_j = np.sqrt(iwm / rho_j)
        z_0j = np.sqrt(iwm * rho_j)
        exp_term = np.exp(-2.0 * k_j * thk[j])
        r_j = (z_0j - Z_si) / (z_0j + Z_si)
        Z_si = z_0j * (1.0 - r_j * exp_term) / (1.0 + r_j * exp_term)

    rho_app = (np.abs(Z_si) ** 2) / (omega * MU_0)
    phase_deg = np.rad2deg(np.angle(Z_si))
    Z_field = Z_si * SI_TO_FIELD_Z
    return Z_field, rho_app, phase_deg


def forward_mt_1d(
    frequencies_hz: np.ndarray,
    resistivities_ohmm: np.ndarray,
    thicknesses_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact recursive 1D layered-earth MT forward response (Wait 1954 / Cagniard).

    Parameters
    ----------
    frequencies_hz : array (N,)
        Frequencies in Hz.
    resistivities_ohmm : array (M,)
        Layer resistivities in Ohm.m (top layer to bottom half-space).
    thicknesses_m : array (M-1,)
        Layer thicknesses in meters (last layer is infinite half-space).

    Returns
    -------
    Z_field : complex array (N,)
        1D surface impedance in field units `(mV/km)/nT` (e^{+iwt} convention).
    rho_app : float array (N,)
        Apparent resistivity in Ohm.m.
    phase_deg : float array (N,)
        Impedance phase in degrees (0 to 90 deg for passive 1D earth).
    """
    f = np.asarray(frequencies_hz, dtype=np.float64)
    rho = np.asarray(resistivities_ohmm, dtype=np.float64)
    thk = np.asarray(thicknesses_m, dtype=np.float64)
    n_layers = len(rho)
    if len(thk) != n_layers - 1:
        raise ValueError(f"Expected len(thicknesses_m) == len(resistivities_ohmm) - 1, got {len(thk)} vs {n_layers}.")

    Z_field, rho_app, phase_deg = forward_mt_1d_batch(f, rho[None, :], thk)
    return Z_field[0], rho_app[0], phase_deg[0]


def _compute_1d_mode_data(
    sounding: MTSounding,
    mode: str = "det",
    error_floor_pct: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (freqs, rho_obs, rho_err, phase_obs_deg, phase_err_deg) for 1D inversion mode."""
    freqs = sounding.frequency
    Z = sounding.Z
    Z_err = sounding.Z_err
    m = mode.lower().strip()

    if m == "det":
        z_eff = np.sqrt(Z[:, 0, 0] * Z[:, 1, 1] - Z[:, 0, 1] * Z[:, 1, 0])
        # Propagate rough determinant error from off-diagonals
        z_err_eff = 0.5 * np.hypot(Z_err[:, 0, 1], Z_err[:, 1, 0])
    elif m == "xy":
        z_eff = Z[:, 0, 1]
        z_err_eff = Z_err[:, 0, 1]
    elif m == "yx":
        z_eff = -Z[:, 1, 0]
        z_err_eff = Z_err[:, 1, 0]
    else:
        raise ValueError(f"Unknown 1D inversion mode '{mode}'. Choose 'det', 'xy', or 'yx'.")

    # Fold phase into [0, 90] quadrant for passive 1D earth (flip sign of z_eff if in 3rd quadrant)
    phs = np.rad2deg(np.angle(z_eff))
    flip = phs < -45.0
    z_eff = np.where(flip, -z_eff, z_eff)
    phs = np.rad2deg(np.angle(z_eff))

    mag = np.maximum(np.abs(z_eff), 1e-12)
    rho_obs = (0.2 / freqs) * (mag ** 2)
    rel_err = np.maximum(z_err_eff / mag, error_floor_pct / 100.0)
    rho_err = 2.0 * rho_obs * rel_err
    phs_err = np.maximum(np.rad2deg(rel_err), error_floor_pct * 0.573)  # ~2.86 deg for 5% Z error

    return freqs, rho_obs, rho_err, phs, phs_err


def compute_skin_depth_m(
    rho_ohmm: float | np.ndarray,
    freq_hz: float | np.ndarray,
    effective_bostick: bool = False,
) -> float | np.ndarray:
    """
    Compute electromagnetic MT skin depth from the exact Cagniard / Maxwell relation:
      delta = sqrt(2 * rho / (omega * mu_0)) = 503.2921 * sqrt(rho / f)   [meters]

    When `effective_bostick=True`, returns the effective Niblett-Bostick penetration depth:
      z_B = delta / sqrt(2) = 355.8813 * sqrt(rho / f)   [meters]
    """
    rho = np.maximum(np.asarray(rho_ohmm, dtype=np.float64), 1e-6)
    f = np.maximum(np.asarray(freq_hz, dtype=np.float64), 1e-12)
    omega = 2.0 * np.pi * f
    delta = np.sqrt((2.0 * rho) / (omega * MU_0))
    if effective_bostick:
        delta = delta / np.sqrt(2.0)
    return float(delta) if np.ndim(rho_ohmm) == 0 and np.ndim(freq_hz) == 0 else delta


def estimate_skin_depth_limit(
    freqs_hz: np.ndarray,
    rho_ohmm: np.ndarray,
    coherence: np.ndarray | None = None,
    min_coherence: float = 0.0,
    f_min_cutoff_hz: float | None = None,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    aperture_m: float | None = None,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    min_depth_m: float = 500.0,
) -> dict[str, Any]:
    """
    Estimate a physically useful maximum model depth using the MT skin-depth equation
    with optional coherence filtering, survey/line aperture cap, and hard depth cap.

    Uses the robust median apparent resistivity (`rho_ref`) so isolated noisy low-frequency
    spikes cannot push the mesh to unrealistic depths (e.g., hundreds/thousands of km).
    """
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    r = np.asarray(rho_ohmm, dtype=np.float64).ravel()
    valid = np.isfinite(f) & np.isfinite(r) & (f > 0) & (r > 0)

    if coherence is not None and min_coherence > 0.0:
        c = np.asarray(coherence, dtype=np.float64).ravel()
        coh_mask = valid & np.isfinite(c) & (c >= min_coherence)
        if np.sum(coh_mask) >= 4:
            valid = coh_mask

    if f_min_cutoff_hz is not None and f_min_cutoff_hz > 0.0:
        f_mask = valid & (f >= float(f_min_cutoff_hz))
        if np.sum(f_mask) >= 3:
            valid = f_mask

    if not np.any(valid):
        z_fallback = float(max(min_depth_m, max_depth_cap_m or 5000.0))
        return {
            "z_max_m": z_fallback,
            "raw_skin_depth_m": z_fallback,
            "bostick_depth_m": z_fallback / np.sqrt(2.0),
            "rho_ref_ohmm": np.nan,
            "f_min_used_hz": np.nan,
            "depth_mode": depth_mode,
            "depth_factor": float(depth_factor),
            "aperture_cap_m": float(aperture_m * aperture_factor) if aperture_m else None,
            "max_depth_cap_m": float(max_depth_cap_m) if max_depth_cap_m else None,
            "limit_reason": "fallback_no_valid_data",
        }

    f_v = f[valid]
    r_v = r[valid]
    f_min_used = float(np.min(f_v))
    rho_ref = float(np.median(r_v))

    delta_m = float(compute_skin_depth_m(rho_ref, f_min_used, effective_bostick=False))
    bostick_m = float(compute_skin_depth_m(rho_ref, f_min_used, effective_bostick=True))

    mode_l = depth_mode.lower().strip()
    if mode_l == "skin_depth":
        z_cand = delta_m * float(depth_factor)
        reason = f"skin_depth ({depth_factor:.2f} x delta)"
    elif mode_l == "bostick":
        z_cand = bostick_m * float(depth_factor)
        reason = f"bostick ({depth_factor:.2f} x delta/sqrt(2))"
    else:
        raise ValueError(f"Unknown depth_mode '{depth_mode}'. Choose 'bostick' or 'skin_depth'.")

    ap_cap = None
    if aperture_m is not None and aperture_m > 0.0:
        ap_cap = float(aperture_m) * float(aperture_factor)
        if z_cand > ap_cap:
            z_cand = ap_cap
            reason = f"aperture_cap ({aperture_factor:.2f} x {aperture_m:.0f} m)"

    if max_depth_cap_m is not None and max_depth_cap_m > 0.0 and z_cand > float(max_depth_cap_m):
        z_cand = float(max_depth_cap_m)
        reason = f"max_depth_cap ({max_depth_cap_m:.0f} m)"

    z_max_final = float(max(z_cand, min_depth_m))
    return {
        "z_max_m": z_max_final,
        "raw_skin_depth_m": delta_m,
        "bostick_depth_m": bostick_m,
        "rho_ref_ohmm": rho_ref,
        "f_min_used_hz": f_min_used,
        "depth_mode": mode_l,
        "depth_factor": float(depth_factor),
        "aperture_cap_m": ap_cap,
        "max_depth_cap_m": float(max_depth_cap_m) if max_depth_cap_m else None,
        "limit_reason": reason,
    }


def _compute_bostick_transform(
    freqs: np.ndarray,
    rho_obs: np.ndarray,
    phase_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast analytic Bostick 1D resistivity-depth approximation for quick comparison."""
    order = np.argsort(freqs)[::-1]
    f = freqs[order]
    rho = rho_obs[order]
    phs = np.clip(phase_deg[order], 2.0, 88.0)
    depth_m = compute_skin_depth_m(rho, f, effective_bostick=True)
    # Phase-based Bostick formula: rho_B = rho_a * ((90 / phi) - 1)
    rho_b = np.clip(rho * ((90.0 / phs) - 1.0), 0.1, 1e6)
    return depth_m, rho_b


def invert_mt_1d(
    sounding: MTSounding,
    mode: str = "det",
    n_layers: int = 25,
    z_min_m: float = 15.0,
    z_max_m: float | None = None,
    max_iter: int = 12,
    target_rms: float = 1.0,
    error_floor_pct: float = 5.0,
    depth_mode: str = "bostick",
    depth_factor: float = 1.0,
    aperture_m: float | None = None,
    aperture_factor: float = 0.75,
    max_depth_cap_m: float | None = None,
    f_min_depth_hz: float | None = None,
    min_depth_coherence: float = 0.0,
) -> dict[str, Any]:
    """
    Smooth 1D Magnetotelluric Occam Inversion (Constable, Parker & Constable, 1987).

    Minimizes the regularized objective:
      `U(m) = ||W_d (d_obs - F(m))||^2 + mu * ||L m||^2`
    with log10-resistivity model parameters `m = log10(rho)` on a logarithmically spaced
    layered-earth mesh, fitting both `log10(rho_a)` and `phase` simultaneously.

    When `z_max_m=None`, automatically limits the model depth using the EM skin-depth
    equation (`estimate_skin_depth_limit`).

    Returns a dictionary containing the inverted layered model (`depths_m`, `thicknesses_m`,
    `resistivities_ohmm`, `model_df`), observed vs. predicted data, `rms`, `rms_history`,
    `mu_used`, `skin_depth_info`, and the analytic Bostick transform (`bostick_depth_m`, `bostick_rho_ohmm`).
    """
    freqs, rho_obs, rho_err, phs_obs, phs_err = _compute_1d_mode_data(
        sounding, mode=mode, error_floor_pct=error_floor_pct
    )

    valid = np.isfinite(rho_obs) & np.isfinite(phs_obs) & (rho_obs > 0) & (phs_obs > -10) & (phs_obs < 100)
    freqs = freqs[valid]
    rho_obs = rho_obs[valid]
    rho_err = rho_err[valid]
    phs_obs = np.clip(phs_obs[valid], 1.0, 89.0)
    phs_err = phs_err[valid]
    coh_valid = 0.5 * (sounding.coherence_ex[valid] + sounding.coherence_ey[valid])
    n_f = len(freqs)

    # Always compute skin-depth diagnostics; apply automatically when z_max_m is None
    med_rho = float(np.median(rho_obs))
    skin_info = estimate_skin_depth_limit(
        freqs,
        rho_obs,
        coherence=coh_valid,
        min_coherence=min_depth_coherence,
        f_min_cutoff_hz=f_min_depth_hz,
        depth_mode=depth_mode,
        depth_factor=depth_factor,
        aperture_m=aperture_m,
        aperture_factor=aperture_factor,
        max_depth_cap_m=max_depth_cap_m,
    )
    if z_max_m is None:
        z_max_m = float(skin_info["z_max_m"])
    else:
        z_max_m = float(z_max_m)
        skin_info["z_max_m"] = z_max_m
        skin_info["limit_reason"] = f"user_override ({z_max_m:.0f} m)"

    interfaces = np.logspace(np.log10(z_min_m), np.log10(z_max_m), n_layers)
    depths_top = np.concatenate([[0.0], interfaces[:-1]])
    thicknesses = np.diff(np.concatenate([[0.0], interfaces[:-1]]))  # n_layers - 1 finite layers + half-space below last

    # Data vector: [log10(rho_a), phase_deg / 45] weighted by uncertainties
    d_rho = np.log10(rho_obs)
    sig_rho = rho_err / (rho_obs * np.log(10.0))
    d_phs = phs_obs
    sig_phs = phs_err
    d_obs = np.concatenate([d_rho, d_phs])
    w_d = 1.0 / np.maximum(np.concatenate([sig_rho, sig_phs]), 1e-4)

    # First-difference smoothness regularization matrix L
    L = np.zeros((n_layers - 1, n_layers), dtype=np.float64)
    for j in range(n_layers - 1):
        L[j, j] = -1.0
        L[j, j + 1] = 1.0
    LTL = L.T @ L

    # Initial uniform half-space model at median apparent resistivity
    m = np.full(n_layers, np.log10(max(med_rho, 1.0)), dtype=np.float64)
    eps_fd = 0.015  # log10 finite-difference perturbation

    def _forward_vec(m_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho_m = 10.0 ** np.clip(m_vec, -1.0, 6.0)
        _, ra, ph = forward_mt_1d(freqs, rho_m, thicknesses)
        return np.concatenate([np.log10(np.maximum(ra, 1e-8)), ph]), ra, ph

    def _rms(d_pred_vec: np.ndarray) -> float:
        r = w_d * (d_obs - d_pred_vec)
        return float(np.sqrt(np.mean(r ** 2)))

    d_curr, ra_curr, ph_curr = _forward_vec(m)
    rms_curr = _rms(d_curr)
    rms_history = [rms_curr]
    mu_used = 10.0
    mu_candidates = np.logspace(-2.0, 3.5, 16)

    for _ in range(max_iter):
        # Compute vectorized finite-difference Jacobian J (2*n_f, n_layers) in one batch call
        m_batch = np.repeat(m[None, :], n_layers, axis=0)
        m_batch[np.arange(n_layers), np.arange(n_layers)] += eps_fd
        rho_batch = 10.0 ** np.clip(m_batch, -1.0, 6.0)
        _, ra_batch, ph_batch = forward_mt_1d_batch(freqs, rho_batch, thicknesses)
        d_batch = np.concatenate([np.log10(np.maximum(ra_batch, 1e-8)), ph_batch], axis=1)  # (n_layers, 2*n_f)
        J = ((d_batch - d_curr[None, :]) / eps_fd).T  # (2*n_f, n_layers)

        WJ = J * w_d[:, None]
        JTJ = WJ.T @ WJ
        d_hat = d_obs - d_curr + J @ m
        rhs = WJ.T @ (w_d * d_hat)

        # Occam sweep over Lagrange multiplier mu: pick smoothest model meeting target_rms
        # or minimum RMS model if target_rms is not yet reached.
        best_m = m
        best_d = d_curr
        best_ra, best_ph = ra_curr, ph_curr
        best_rms = rms_curr
        best_mu = mu_used
        found_target = False

        for mu in mu_candidates[::-1]:  # largest (smoothest) mu first
            try:
                m_trial = np.linalg.solve(JTJ + mu * LTL + 1e-8 * np.eye(n_layers), rhs)
            except np.linalg.LinAlgError:
                continue
            m_trial = np.clip(m_trial, -0.5, 5.5)
            d_trial, ra_trial, ph_trial = _forward_vec(m_trial)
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

    res_final = 10.0 ** m
    depths_bottom = np.concatenate([interfaces[:-1], [np.inf]])
    thk_full = np.concatenate([thicknesses, [np.inf]])
    model_df = pd.DataFrame({
        "layer": np.arange(1, n_layers + 1),
        "top_m": depths_top,
        "bottom_m": depths_bottom,
        "thickness_m": thk_full,
        "resistivity_ohmm": res_final,
    })

    b_depth, b_rho = _compute_bostick_transform(freqs, rho_obs, phs_obs)

    return {
        "station": sounding.station,
        "mode": mode,
        "frequencies_hz": freqs,
        "periods_s": 1.0 / freqs,
        "obs_rho": rho_obs,
        "obs_rho_err": rho_err,
        "pred_rho": ra_curr,
        "obs_phase_deg": phs_obs,
        "obs_phase_err_deg": phs_err,
        "pred_phase_deg": ph_curr,
        "depths_top_m": depths_top,
        "interfaces_m": interfaces,
        "thicknesses_m": thicknesses,
        "resistivities_ohmm": res_final,
        "rms": float(rms_curr),
        "rms_history": rms_history,
        "mu_used": float(mu_used),
        "z_max_m": float(z_max_m),
        "skin_depth_info": skin_info,
        "bostick_depth_m": b_depth,
        "bostick_rho_ohmm": b_rho,
        "model_df": model_df,
    }


def plot_1d_inversion(
    inv_result: dict[str, Any],
    max_depth_m: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot 1D MT Occam inversion results:
      - Left top: Observed vs. Predicted Apparent Resistivity
      - Left bottom: Observed vs. Predicted Phase
      - Right: 1D Resistivity-Depth step model overlaid with Bostick transform
    """
    fig = plt.figure(figsize=(11.5, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], height_ratios=[1.35, 1.0])

    p = inv_result["periods_s"]
    mode_lbl = inv_result["mode"].upper()
    st_lbl = inv_result.get("station", "")

    # Panel 1: Apparent Resistivity fit
    ax_r = fig.add_subplot(gs[0, 0])
    ax_r.errorbar(
        p, inv_result["obs_rho"], yerr=inv_result["obs_rho_err"],
        fmt="o", ms=4, alpha=0.65, color="#1f77b4", ecolor="#9ecae1", label=f"Observed ({mode_lbl})",
    )
    ax_r.loglog(p, inv_result["pred_rho"], "-", lw=2.3, color="#d62728", label="1D Occam Fit")
    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_ylabel(r"Apparent Resistivity ($\Omega\cdot\mathrm{m}$)")
    ax_r.set_title(
        f"Station {st_lbl} — 1D Occam Inversion ({mode_lbl}) | RMS = {inv_result['rms']:.2f} | $\\mu$ = {inv_result['mu_used']:.2g}",
        fontweight="bold",
    )
    ax_r.grid(True, which="both", ls="--", alpha=0.35)
    ax_r.legend(fontsize=9)

    # Panel 2: Phase fit
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_r)
    ax_p.errorbar(
        p, inv_result["obs_phase_deg"], yerr=inv_result["obs_phase_err_deg"],
        fmt="o", ms=4, alpha=0.65, color="#1f77b4", ecolor="#9ecae1", label="Observed Phase",
    )
    ax_p.semilogx(p, inv_result["pred_phase_deg"], "-", lw=2.3, color="#d62728", label="1D Occam Fit")
    ax_p.set_ylabel("Phase (degrees)")
    ax_p.set_xlabel("Period T (seconds)")
    ax_p.set_ylim(0, 90)
    ax_p.axhline(45.0, color="gray", ls=":", lw=1)
    ax_p.grid(True, which="both", ls="--", alpha=0.35)
    ax_p.legend(fontsize=9)

    # Panel 3: Resistivity vs Depth step profile
    ax_m = fig.add_subplot(gs[:, 1])
    depths_top = inv_result["depths_top_m"]
    interfaces = inv_result["interfaces_m"]
    res = inv_result["resistivities_ohmm"]

    if max_depth_m is None:
        max_depth_m = float(interfaces[-1])

    # Build step coordinates for plotting
    step_z = []
    step_r = []
    for j in range(len(res)):
        z_top = depths_top[j]
        z_bot = interfaces[j] if j < len(res) - 1 else max_depth_m
        step_z.extend([z_top, z_bot])
        step_r.extend([res[j], res[j]])

    ax_m.plot(step_r, np.asarray(step_z) / 1000.0, "-", lw=2.5, color="#08519c", label="1D Occam Model")
    ax_m.plot(
        inv_result["bostick_rho_ohmm"], np.asarray(inv_result["bostick_depth_m"]) / 1000.0,
        "o--", ms=3.5, alpha=0.65, color="#2ca02c", label="Bostick Approx.",
    )
    ax_m.set_xscale("log")
    ax_m.invert_yaxis()
    ax_m.set_ylim(max_depth_m / 1000.0, 0.0)
    ax_m.set_xlabel(r"Resistivity ($\Omega\cdot\mathrm{m}$)")
    ax_m.set_ylabel("Depth (km)")
    ax_m.set_title("1D Resistivity-Depth Profile", fontweight="bold")
    ax_m.grid(True, which="both", ls="--", alpha=0.35)
    ax_m.legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig
