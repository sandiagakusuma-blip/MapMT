"""
Multi-Tabbed PyQt5 Dialog for MapMT.

Toolbar / Plugin Name: "MapMT"
Dialog Window Title:   "MapMT - Magnetotelluric Data Analysis & Modelling"

Separated unnumbered tabs:
  - RAW to EDI
  - QC Plots
  - Profile Lines
  - 1D Inversion
  - 2D Inversion
  - 3D Interpolation
  - 3D Inversion Model (ModEM)
"""

from __future__ import annotations

from pathlib import Path
import traceback
from typing import Any

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qgis.gui import (
    QgsDoubleSpinBox,
    QgsFieldComboBox,
    QgsMapLayerComboBox,
    QgsProjectionSelectionWidget,
    QgsSpinBox,
)

try:
    from qgis.core import QgsMapLayerProxyModel

    POINT_FILTER = QgsMapLayerProxyModel.PointLayer
except Exception:
    from qgis.core import Qgis

    POINT_FILTER = Qgis.LayerFilter.PointLayer

from . import step_runners as sr

PLUGIN_TOOLBAR_NAME = "MapMT"
PLUGIN_WINDOW_TITLE = "MapMT - Magnetotelluric Data Analysis & Modelling"


def _bold_group(title: str) -> QGroupBox:
    grp = QGroupBox(title)
    f = grp.font()
    f.setBold(True)
    grp.setFont(f)
    return grp


def _unbold_children_style() -> str:
    return "QLabel, QComboBox, QLineEdit, QCheckBox, QPushButton, QDoubleSpinBox, QSpinBox { font-weight: normal; }"


def _make_path_row(
    parent: QWidget,
    placeholder: str = "",
    is_file: bool = False,
    file_filter: str = "All Files (*.*)",
    on_selected: Any = None,
) -> tuple[QWidget, QLineEdit, QPushButton]:
    row = QWidget(parent)
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    edit = QLineEdit(row)
    edit.setPlaceholderText(placeholder)
    btn = QPushButton("...", row)
    btn.setFixedWidth(34)

    def _browse() -> None:
        start_dir = edit.text().strip() or ""
        if is_file:
            chosen, _ = QFileDialog.getOpenFileName(parent, "Select File", start_dir, file_filter)
        else:
            chosen = QFileDialog.getExistingDirectory(parent, "Select Folder", start_dir)
        if chosen:
            edit.setText(chosen)
            if on_selected is not None:
                on_selected(chosen)

    btn.clicked.connect(_browse)
    lay.addWidget(edit, 1)
    lay.addWidget(btn, 0)
    return row, edit, btn


def _make_dspin(
    val: float,
    lo: float,
    hi: float,
    decimals: int = 2,
    step: float = 1.0,
    suffix: str = "",
) -> QgsDoubleSpinBox:
    sp = QgsDoubleSpinBox()
    sp.setDecimals(decimals)
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setValue(val)
    if suffix:
        sp.setSuffix(suffix)
    sp.setShowClearButton(True)
    return sp


def _make_ispin(val: int, lo: int, hi: int, step: int = 1, suffix: str = "") -> QgsSpinBox:
    sp = QgsSpinBox()
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setValue(val)
    if suffix:
        sp.setSuffix(suffix)
    sp.setShowClearButton(True)
    return sp


class MapMTDialog(QDialog):
    """Separated multi-tab dialog for MapMT - Magnetotelluric Data Analysis & Modelling."""

    def __init__(self, iface: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle(PLUGIN_WINDOW_TITLE)
        icon_path = Path(__file__).resolve().parents[1] / "icon.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowCloseButtonHint
        )
        self.resize(960, 665)
        self.setStyleSheet(_unbold_children_style())

        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(10, 10, 10, 10)
        main_lay.setSpacing(8)

        # 1. Top Separated Unnumbered Processing Step Tabs (6 unified steps)
        self.tabs = QTabWidget(self)
        self.tabs.setUsesScrollButtons(False)
        self._build_tab1_preprocess()
        self._build_tab3_profile_lines()
        self._build_tab4_invert_1d()
        self._build_tab5_invert_2d()
        self._build_tab6_model_3d()
        self._build_tab7_modem_3d()
        main_lay.addWidget(self.tabs, 1)

        # 2. Shared Output Folder Box
        out_grp = _bold_group("Output")
        out_form = QFormLayout(out_grp)
        out_form.setContentsMargins(12, 12, 12, 12)
        out_row, self.out_folder_edit, _ = _make_path_row(
            out_grp, placeholder="Select output root folder (single edi/ + maps/ + inversion/ + qgis_3d/)"
        )
        out_form.addRow("Output Folder:", out_row)
        main_lay.addWidget(out_grp, 0)

        # 3. Progress Bar + Status Label + Bottom-Right [ Run ] [ Cancel ] [ Close ] Buttons
        self._cancel_requested = False
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(18)
        main_lay.addWidget(self.progress_bar, 0)

        self.status_label = QLabel("Ready.", self)
        self.status_label.setWordWrap(True)
        main_lay.addWidget(self.status_label, 0)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_run = QPushButton("Run", self)
        self.btn_run.setMinimumWidth(92)
        self.btn_run.setDefault(True)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.setMinimumWidth(92)
        self.btn_cancel.setEnabled(False)
        self.btn_close = QPushButton("Close", self)
        self.btn_close.setMinimumWidth(92)

        self.btn_run.clicked.connect(self.run_active_tab)
        self.btn_cancel.clicked.connect(self._request_cancel)
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_close)
        main_lay.addLayout(btn_row)

    # -------------------------------------------------------------------------
    # RAW to EDI (Unified Preprocessing, Smoothing, Static Shift & QC Plots)
    # -------------------------------------------------------------------------
    def _build_tab1_preprocess(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        r_dir, self.t1_input_edit, _ = _make_path_row(
            g_in, "Select raw Phoenix MT folder (.MTH / .MTL / .TBL / .mpk) or .edi folder..."
        )
        f_in.addRow("Data Input Folder:", r_dir)
        v.addWidget(g_in)

        g_par = _bold_group("Preprocessing, Curve Smoothing && Static Shift")
        f_par = QFormLayout(g_par)
        self.t1_smooth_combo = QComboBox()
        self.t1_smooth_combo.addItems(["loess", "savgol", "spline", "gaussian"])
        self.t1_bw_spin = _make_dspin(0.65, 0.15, 2.00, 2, 0.05, " dec")
        self.t1_sigma_spin = _make_dspin(2.50, 1.00, 6.00, 2, 0.25, " σ")
        self.t1_coh_spin = _make_dspin(0.00, 0.00, 0.95, 2, 0.05)
        self.t1_ss_combo = QComboBox()
        self.t1_ss_combo.addItems(["geometric_mean", "xy_to_yx", "yx_to_xy", "none"])

        self.t1_rot_combo = QComboBox()
        self.t1_rot_combo.addItems([
            "None",
            "Auto (Phase Tensor Strike)",
            "Manual Strike Azimuth (°)",
        ])
        self.t1_rot_spin = _make_dspin(0.0, -180.0, 360.0, 1, 5.0, " °")
        self.t1_rot_spin.setEnabled(False)
        self.t1_rot_combo.currentIndexChanged.connect(lambda i: self.t1_rot_spin.setEnabled(i == 2))
        rot_row = QWidget(g_par)
        rl = QHBoxLayout(rot_row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(self.t1_rot_combo, 1)
        rl.addWidget(self.t1_rot_spin, 0)

        f_par.addRow("Smoothing Method:", self.t1_smooth_combo)
        f_par.addRow("Bandwidth:", self.t1_bw_spin)
        f_par.addRow("Hampel Despike Threshold:", self.t1_sigma_spin)
        f_par.addRow("Min Coherence Cutoff:", self.t1_coh_spin)
        f_par.addRow("Static Shift Correction:", self.t1_ss_combo)
        f_par.addRow("Impedance Rotation:", rot_row)

        self.t1_chk_csv = QCheckBox("Export station summary CSV (maps/station_summary.csv)")
        self.t1_chk_csv.setChecked(True)
        f_par.addRow(self.t1_chk_csv)
        v.addWidget(g_par)

        g_qc = _bold_group("Diagnostic QC Plot Suite (RAW vs. Smoothed)")
        f_qc = QFormLayout(g_qc)
        self.t1_qc_filter_edit = QLineEdit()
        self.t1_qc_filter_edit.setPlaceholderText("All stations (or comma-separated e.g. MTBB-01, MTBB-05)")
        f_qc.addRow("QC Station Filter:", self.t1_qc_filter_edit)

        self.t1_chk_comp = QCheckBox("Export Raw vs. Smoothed Comparison PNGs (qc_comparison/)")
        self.t1_chk_comp.setChecked(True)
        self.t1_chk_pt = QCheckBox("Export Phase Tensor Ellipses && Strike Rose PNGs (qc_phase_tensor/)")
        self.t1_chk_pt.setChecked(True)
        self.t1_chk_ss = QCheckBox("Export Static Shift Before/After PNGs (qc_static_shift/)")
        self.t1_chk_ss.setChecked(True)
        f_qc.addRow(self.t1_chk_comp)
        f_qc.addRow(self.t1_chk_pt)
        f_qc.addRow(self.t1_chk_ss)
        v.addWidget(g_qc)

        v.addStretch(1)
        self.tabs.addTab(tab, "RAW to EDI")

    # -------------------------------------------------------------------------
    # Profile Lines (2D QGIS Map View Visualization)
    # -------------------------------------------------------------------------
    def _build_tab3_profile_lines(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        self.t3_source_combo = QComboBox()
        self.t3_source_combo.addItems([
            "Processed EDI Folder (<Output Folder>/edi)",
            "Vector Layer (QGIS Point Layer)",
            "Input Folder (EDI or Raw MT)",
        ])
        self.t3_layer_combo = QgsMapLayerComboBox(g_in)
        self.t3_layer_combo.setFilters(POINT_FILTER)
        self.t3_crs_widget = QgsProjectionSelectionWidget(g_in)
        self.t3_x_field = QgsFieldComboBox(g_in)
        self.t3_y_field = QgsFieldComboBox(g_in)
        self.t3_z_field = QgsFieldComboBox(g_in)
        r_dir, self.t3_input_edit, _ = _make_path_row(g_in, "Optional EDI / Raw MT input folder...")

        def _sync_layer(lyr: Any) -> None:
            self.t3_x_field.setLayer(lyr)
            self.t3_y_field.setLayer(lyr)
            self.t3_z_field.setLayer(lyr)
            if lyr is not None and lyr.crs().isValid():
                self.t3_crs_widget.setCrs(lyr.crs())

        def _sync_t3_mode(idx: int) -> None:
            is_vec = idx == 1
            self.t3_layer_combo.setEnabled(is_vec)
            self.t3_crs_widget.setEnabled(is_vec)
            self.t3_x_field.setEnabled(is_vec)
            self.t3_y_field.setEnabled(is_vec)
            self.t3_z_field.setEnabled(is_vec)
            r_dir.setEnabled(idx == 2)

        self.t3_layer_combo.layerChanged.connect(_sync_layer)
        self.t3_source_combo.currentIndexChanged.connect(_sync_t3_mode)
        _sync_layer(self.t3_layer_combo.currentLayer())
        _sync_t3_mode(0)

        f_in.addRow("Data Source:", self.t3_source_combo)
        f_in.addRow("Point Layer:", self.t3_layer_combo)
        f_in.addRow("Input CRS:", self.t3_crs_widget)
        f_in.addRow("X / Longitude:", self.t3_x_field)
        f_in.addRow("Y / Latitude:", self.t3_y_field)
        f_in.addRow("Height (Z):", self.t3_z_field)
        f_in.addRow("Input Folder:", r_dir)
        v.addWidget(g_in)

        g_par = _bold_group("Survey Line Detection && 2D Map Visualization")
        f_par = QFormLayout(g_par)
        self.t3_line_mode = QComboBox()
        self.t3_line_mode.addItems([
            "Auto-Detect Survey Lines (Bend & Far-Point Tolerant)",
            "Single Continuous Survey Line (Connect All Stations)",
        ])
        self.t3_az_mode = QComboBox()
        self.t3_az_mode.addItems(["Automatic (Circular Gaussian KDE / PCA)", "Manual Azimuth (° CW from North)"])
        self.t3_az_spin = _make_dspin(35.50, 0.0, 180.0, 2, 1.0, " °")
        self.t3_az_spin.setEnabled(False)
        self.t3_az_mode.currentIndexChanged.connect(lambda i: self.t3_az_spin.setEnabled(i == 1))

        self.t3_gap_spin = _make_dspin(220.00, 20.0, 5000.0, 2, 20.0, " m")
        self.t3_width_spin = _make_dspin(500.00, 50.0, 10000.0, 2, 50.0, " m")
        self.t3_min_spin = _make_ispin(2, 2, 50)

        def _sync_t3_line_mode(idx: int) -> None:
            is_multi = idx == 0
            self.t3_gap_spin.setEnabled(is_multi)
            self.t3_width_spin.setEnabled(is_multi)
            self.t3_min_spin.setEnabled(is_multi)

        self.t3_line_mode.currentIndexChanged.connect(_sync_t3_line_mode)

        f_par.addRow("Line Detection Mode:", self.t3_line_mode)
        f_par.addRow("Azimuth Estimation:", self.t3_az_mode)
        f_par.addRow("Manual Azimuth:", self.t3_az_spin)
        f_par.addRow("Cross-Line Gap:", self.t3_gap_spin)
        f_par.addRow("Max Line Spread:", self.t3_width_spin)
        f_par.addRow("Min Stations per Line:", self.t3_min_spin)

        self.t3_chk_csv = QCheckBox("Export station summary CSV && Profile of Lines Survey (maps/profile_lines.json && .csv)")
        self.t3_chk_csv.setChecked(True)
        f_par.addRow(self.t3_chk_csv)
        v.addWidget(g_par)
        v.addStretch(1)
        self.tabs.addTab(tab, "Profile Lines")

    # -------------------------------------------------------------------------
    # 1D Inversion (Direct 3D Map View Borehole Columns)
    # -------------------------------------------------------------------------
    def _build_tab4_invert_1d(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        self.t4_source_combo = QComboBox()
        self.t4_source_combo.addItems(["Processed EDI Folder (<Output Folder>/edi)", "Input Folder (EDI or Raw MT)"])
        r_dir, self.t4_input_edit, _ = _make_path_row(g_in, "Optional EDI / Raw MT input folder...")
        r_dir.setEnabled(False)
        self.t4_source_combo.currentIndexChanged.connect(lambda i: r_dir.setEnabled(i == 1))
        self.t4_mode_combo = QComboBox()
        self.t4_mode_combo.addItems(["det", "xy", "yx"])
        f_in.addRow("Data Source:", self.t4_source_combo)
        f_in.addRow("Input Folder:", r_dir)
        f_in.addRow("Impedance Mode:", self.t4_mode_combo)
        v.addWidget(g_in)

        g_par = _bold_group("1D Smooth Occam Inversion && Direct 3D Map View")
        f_par = QFormLayout(g_par)
        self.t4_dmode_combo = QComboBox()
        self.t4_dmode_combo.addItems(["bostick", "skin_depth"])
        self.t4_dfac_spin = _make_dspin(1.00, 0.1, 3.0, 2, 0.1, " ×")
        self.t4_apfac_spin = _make_dspin(0.75, 0.0, 3.0, 2, 0.05, " ×")
        self.t4_rms_spin = _make_dspin(1.00, 0.5, 5.0, 2, 0.05)
        self.t4_err_spin = _make_dspin(5.00, 1.0, 30.0, 2, 0.5, " %")
        self.t4_zexag_spin = _make_dspin(1.00, 0.2, 10.0, 2, 0.2, " ×")

        f_par.addRow("Skin-Depth Equation:", self.t4_dmode_combo)
        f_par.addRow("Skin-Depth Multiplier:", self.t4_dfac_spin)
        f_par.addRow("Survey Aperture Cap (0 = off):", self.t4_apfac_spin)
        f_par.addRow("Target Normalized RMS:", self.t4_rms_spin)
        f_par.addRow("Impedance Error Floor:", self.t4_err_spin)
        f_par.addRow("3D Vertical Exaggeration:", self.t4_zexag_spin)

        self.t4_chk_3d = QCheckBox("Visualize directly in QGIS 3D Map View (3D borehole columns beneath basemap)")
        self.t4_chk_3d.setChecked(True)
        self.t4_chk_png = QCheckBox("Export per-station && summary 1D inversion PNGs")
        self.t4_chk_png.setChecked(True)
        self.t4_chk_csv = QCheckBox("Export 1D inversion summary CSV")
        self.t4_chk_csv.setChecked(True)
        f_par.addRow(self.t4_chk_3d)
        f_par.addRow(self.t4_chk_png)
        f_par.addRow(self.t4_chk_csv)
        v.addWidget(g_par)

        self.t4_adv_group = _bold_group("Advanced Parameters (Check to Customize Layer Mesh)")
        self.t4_adv_group.setCheckable(True)
        self.t4_adv_group.setChecked(False)
        f_adv = QFormLayout(self.t4_adv_group)
        self.t4_layers_spin = _make_ispin(24, 2, 60)
        self.t4_zmin_spin = _make_dspin(15.00, 1.0, 500.0, 2, 5.0, " m")
        f_adv.addRow("Number of Layers:", self.t4_layers_spin)
        f_adv.addRow("Top Layer Thickness:", self.t4_zmin_spin)
        v.addWidget(self.t4_adv_group)

        v.addStretch(1)
        self.tabs.addTab(tab, "1D Inversion")

    # -------------------------------------------------------------------------
    # 2D Inversion (with User-Defined Maximum Iteration Step)
    # -------------------------------------------------------------------------
    def _build_tab5_invert_2d(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        self.t5_source_combo = QComboBox()
        self.t5_source_combo.addItems(["Processed EDI Folder (<Output Folder>/edi)", "Input Folder (EDI or Raw MT)"])
        r_dir, self.t5_input_edit, _ = _make_path_row(g_in, "Optional EDI / Raw MT input folder...")
        r_dir.setEnabled(False)
        self.t5_source_combo.currentIndexChanged.connect(lambda i: r_dir.setEnabled(i == 1))
        self.t5_mode_combo = QComboBox()
        self.t5_mode_combo.addItems(["det", "xy", "yx"])
        self.t5_line_mode = QComboBox()
        self.t5_line_mode.addItems([
            "Saved Profile of Lines (<Output Folder>/maps/profile_lines.json)",
            "Load Saved Profile Lines File (.json / .csv / .gpkg)",
            "Single Continuous Survey Line (Connect All Stations)",
            "Auto-Detect Survey Lines (Bend & Far-Point Tolerant)",
        ])
        r_prof, self.t5_profile_edit, _ = _make_path_row(
            g_in,
            "Select saved profile_lines.json, profile_lines.csv, or .gpkg/.shp...",
            is_file=True,
            file_filter="Profile Lines Survey (*.json *.csv *.gpkg *.shp);;All Files (*.*)",
            on_selected=lambda _: self.t5_line_mode.setCurrentIndex(1),
        )
        r_prof.setEnabled(False)
        self.t5_line_mode.currentIndexChanged.connect(lambda i: r_prof.setEnabled(i == 1))

        f_in.addRow("Data Source:", self.t5_source_combo)
        f_in.addRow("Input Folder:", r_dir)
        f_in.addRow("Impedance Mode:", self.t5_mode_combo)
        f_in.addRow("Profile Line Mode:", self.t5_line_mode)
        f_in.addRow("Profile Lines File:", r_prof)
        v.addWidget(g_in)

        g_par = _bold_group("2D Laterally Constrained Occam && 3D Fence Cross-Sections")
        f_par = QFormLayout(g_par)
        self.t5_rho0_spin = _make_dspin(100.00, 0.0, 100000.0, 2, 10.0, " Ω·m")
        self.t5_layers_spin = _make_ispin(22, 8, 50)
        self.t5_max_iter_spin = _make_ispin(10, 1, 100, 1)
        self.t5_lat_spin = _make_dspin(0.65, 0.05, 5.0, 2, 0.05)
        self.t5_dmode_combo = QComboBox()
        self.t5_dmode_combo.addItems(["bostick", "skin_depth"])
        self.t5_apfac_spin = _make_dspin(0.75, 0.0, 3.0, 2, 0.05, " ×")
        self.t5_zexag_spin = _make_dspin(1.00, 0.2, 10.0, 2, 0.2, " ×")

        f_par.addRow("Initial Half-Space ρ₀ (0 = auto):", self.t5_rho0_spin)
        f_par.addRow("Vertical Layers:", self.t5_layers_spin)
        f_par.addRow("Maximum Iteration Step:", self.t5_max_iter_spin)
        f_par.addRow("Lateral Smoothness Weight:", self.t5_lat_spin)
        f_par.addRow("Skin-Depth Equation:", self.t5_dmode_combo)
        f_par.addRow("Survey Aperture Cap (0 = off):", self.t5_apfac_spin)
        f_par.addRow("3D Vertical Exaggeration:", self.t5_zexag_spin)

        self.t5_chk_3d = QCheckBox("Visualize directly in QGIS 3D Map View (opaque 3D vertical fence curtains)")
        self.t5_chk_3d.setChecked(True)
        self.t5_chk_png = QCheckBox("Export 2D cross-section && pseudosection PNGs")
        self.t5_chk_png.setChecked(True)
        f_par.addRow(self.t5_chk_3d)
        f_par.addRow(self.t5_chk_png)
        v.addWidget(g_par)
        v.addStretch(1)
        self.tabs.addTab(tab, "2D Inversion")

    # -------------------------------------------------------------------------
    # 3D Interpolation (Auto-Clipped MBG ∩ Convex Hull + GeoTIFF Depth Slices)
    # -------------------------------------------------------------------------
    def _build_tab6_model_3d(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        self.t6_source_combo = QComboBox()
        self.t6_source_combo.addItems([
            "Cached Inversions in Output Folder",
            "Recompute from Input Folder (EDI or Raw MT)",
        ])
        r_dir, self.t6_input_edit, _ = _make_path_row(g_in, "Optional EDI / Raw MT input folder...")
        r_dir.setEnabled(False)
        self.t6_source_combo.currentIndexChanged.connect(lambda i: r_dir.setEnabled(i == 1))
        self.t6_interp_input_combo = QComboBox()
        self.t6_interp_input_combo.addItems([
            "2D + Ungrouped 1D (Default)",
            "2D Only",
            "1D Only",
        ])
        f_in.addRow("Data Source:", self.t6_source_combo)
        f_in.addRow("Input Folder:", r_dir)
        f_in.addRow("Inversion Input:", self.t6_interp_input_combo)
        v.addWidget(g_in)

        g_par = _bold_group("3D Volume Interpolation && GeoTIFF Depth Slicing (Auto MBG ∩ Convex Hull)")
        f_par = QFormLayout(g_par)

        grid_row = QWidget(g_par)
        gl = QHBoxLayout(grid_row)
        gl.setContentsMargins(0, 0, 0, 0)
        self.t6_nx = _make_ispin(44, 16, 120, 2, " nx")
        self.t6_ny = _make_ispin(44, 16, 120, 2, " ny")
        self.t6_nz = _make_ispin(28, 10, 80, 2, " nz")
        gl.addWidget(self.t6_nx)
        gl.addWidget(self.t6_ny)
        gl.addWidget(self.t6_nz)

        self.t6_slice_mode = QComboBox()
        self.t6_slice_mode.addItems([
            "Custom Depths",
            "Every 10 m",
            "Every 20 m",
            "Every 25 m",
            "Every 50 m",
        ])
        self.t6_slices_edit = QLineEdit("250, 500, 1000, 2000, 3500, 5000")
        self.t6_slices_edit.setPlaceholderText("e.g. 250, 500, 1000, 2000, 3500, 5000")
        self.t6_slice_mode.currentIndexChanged.connect(lambda i: self.t6_slices_edit.setEnabled(i == 0))
        slice_row_6 = QWidget(g_par)
        sl6 = QHBoxLayout(slice_row_6)
        sl6.setContentsMargins(0, 0, 0, 0)
        sl6.setSpacing(6)
        sl6.addWidget(self.t6_slice_mode, 0)
        sl6.addWidget(self.t6_slices_edit, 1)

        self.t6_apfac_spin = _make_dspin(0.75, 0.0, 3.0, 2, 0.05, " ×")
        self.t6_zexag_spin = _make_dspin(1.00, 0.2, 10.0, 2, 0.2, " ×")

        f_par.addRow("3D Grid Resolution:", grid_row)
        f_par.addRow("Slicing Depths (GeoTIFF, m):", slice_row_6)
        f_par.addRow("Skin-Depth Aperture Cap:", self.t6_apfac_spin)
        f_par.addRow("3D Vertical Exaggeration:", self.t6_zexag_spin)

        self.t6_chk_3d = QCheckBox("Visualize directly in QGIS 3D Map View (3D voxels, 2D fences && GeoTIFF depth slices)")
        self.t6_chk_3d.setChecked(True)
        self.t6_chk_vox = QCheckBox("Build extruded 3D solid voxel layer (mt_3d_voxels)")
        self.t6_chk_vox.setChecked(True)
        self.t6_chk_html = QCheckBox("Export 3D interactive HTML (Plotly, opaque)")
        self.t6_chk_html.setChecked(True)
        self.t6_chk_csv = QCheckBox("Export clipped 3D model CSV")
        self.t6_chk_csv.setChecked(True)
        f_par.addRow(self.t6_chk_3d)
        f_par.addRow(self.t6_chk_vox)
        f_par.addRow(self.t6_chk_html)
        f_par.addRow(self.t6_chk_csv)
        v.addWidget(g_par)
        v.addStretch(1)
        self.tabs.addTab(tab, "3D Interpolation")

    # -------------------------------------------------------------------------
    # 3D NLCG Inversion (Auto-Clipped MBG ∩ Convex Hull + GeoTIFF Slices)
    # -------------------------------------------------------------------------
    def _build_tab7_modem_3d(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)

        g_in = _bold_group("Input Data")
        f_in = QFormLayout(g_in)
        self.t7_action_combo = QComboBox()
        self.t7_action_combo.addItems([
            "Run 3D Inversion (NLCG)",
            "Import External .rho Model into QGIS 3D Map View",
        ])
        r_dir, self.t7_input_edit, _ = _make_path_row(
            g_in, "Leave empty to use <Output Folder>/edi or select Input Folder..."
        )
        r_rho, self.t7_rho_edit, _ = _make_path_row(
            g_in,
            "Select inverted .rho file (Import Mode)...",
            is_file=True,
            file_filter="Resistivity Model (*.rho *.ws *.model);;All Files (*.*)",
        )
        r_rho.setEnabled(False)
        self.t7_action_combo.currentIndexChanged.connect(lambda i: r_rho.setEnabled(i == 1))

        f_in.addRow("3D Action:", self.t7_action_combo)
        f_in.addRow("Input Folder:", r_dir)
        f_in.addRow("External .rho File:", r_rho)
        v.addWidget(g_in)

        g_par = _bold_group("3D NLCG Mesh, Smoothing, Error Floors && GeoTIFF Slicing (Auto MBG ∩ Convex Hull)")
        f_par = QFormLayout(g_par)
        self.t7_dx_spin = _make_dspin(250.00, 50.0, 2000.0, 2, 25.0, " m")
        self.t7_fdec_spin = _make_dspin(5.00, 1.0, 12.0, 1, 0.5, " /dec")
        self.t7_rho0_spin = _make_dspin(100.00, 1.0, 100000.0, 2, 10.0, " Ω·m")

        err_row = QWidget(g_par)
        el = QHBoxLayout(err_row)
        el.setContentsMargins(0, 0, 0, 0)
        self.t7_err_off = _make_dspin(5.0, 0.5, 50.0, 1, 0.5, " % off")
        self.t7_err_diag = _make_dspin(8.0, 0.5, 50.0, 1, 0.5, " % diag")
        self.t7_err_tip = _make_dspin(0.03, 0.005, 0.5, 3, 0.005, " T")
        el.addWidget(self.t7_err_off)
        el.addWidget(self.t7_err_diag)
        el.addWidget(self.t7_err_tip)

        cov_row = QWidget(g_par)
        cl = QHBoxLayout(cov_row)
        cl.setContentsMargins(0, 0, 0, 0)
        self.t7_cov_h = _make_dspin(0.30, 0.05, 1.0, 2, 0.05, " H")
        self.t7_cov_v = _make_dspin(0.20, 0.05, 1.0, 2, 0.05, " V")
        self.t7_rms = _make_dspin(1.15, 0.8, 5.0, 2, 0.05, " RMS")
        cl.addWidget(self.t7_cov_h)
        cl.addWidget(self.t7_cov_v)
        cl.addWidget(self.t7_rms)

        self.t7_iter = _make_ispin(60, 1, 500, 5)

        self.t7_slice_mode = QComboBox()
        self.t7_slice_mode.addItems([
            "Custom Depths",
            "Every 10 m",
            "Every 20 m",
            "Every 25 m",
            "Every 50 m",
        ])
        self.t7_slices_edit = QLineEdit("250, 500, 1000, 2000, 3500, 5000")
        self.t7_slices_edit.setPlaceholderText("e.g. 250, 500, 1000, 2000, 3500, 5000")
        self.t7_slice_mode.currentIndexChanged.connect(lambda i: self.t7_slices_edit.setEnabled(i == 0))
        slice_row_7 = QWidget(g_par)
        sl7 = QHBoxLayout(slice_row_7)
        sl7.setContentsMargins(0, 0, 0, 0)
        sl7.setSpacing(6)
        sl7.addWidget(self.t7_slice_mode, 0)
        sl7.addWidget(self.t7_slices_edit, 1)

        self.t7_zexag_spin = _make_dspin(1.00, 0.2, 10.0, 2, 0.2, " ×")

        f_par.addRow("Core Cell Size (dx = dy):", self.t7_dx_spin)
        f_par.addRow("Subsampled Frequencies:", self.t7_fdec_spin)
        f_par.addRow("Initial Half-Space ρ₀:", self.t7_rho0_spin)
        f_par.addRow("Error Floors (Zxy / Zxx / T):", err_row)
        f_par.addRow("Covariance Smoothing (H/V) && Target RMS:", cov_row)
        f_par.addRow("Maximum Iteration Step:", self.t7_iter)
        f_par.addRow("Slicing Depths (GeoTIFF, m):", slice_row_7)
        f_par.addRow("3D Vertical Exaggeration:", self.t7_zexag_spin)

        self.t7_chk_tip = QCheckBox("Include Tipper (Tx, Ty)")
        self.t7_chk_tip.setChecked(True)
        self.t7_chk_3d = QCheckBox("Visualize directly in QGIS 3D Map View (3D voxels && GeoTIFF depth slices)")
        self.t7_chk_3d.setChecked(True)
        self.t7_chk_html = QCheckBox("Export 3D interactive HTML (Plotly)")
        self.t7_chk_html.setChecked(True)
        self.t7_chk_csv = QCheckBox("Export clipped 3D inversion CSV")
        self.t7_chk_csv.setChecked(True)
        f_par.addRow(self.t7_chk_tip)
        f_par.addRow(self.t7_chk_3d)
        f_par.addRow(self.t7_chk_html)
        f_par.addRow(self.t7_chk_csv)
        v.addWidget(g_par)
        v.addStretch(1)
        self.tabs.addTab(tab, "3D NLCG Inversion")

    # -------------------------------------------------------------------------
    # Execution Dispatcher — Runs ONLY the Active Tab
    # -------------------------------------------------------------------------
    def _request_cancel(self) -> None:
        self._cancel_requested = True
        self.btn_cancel.setEnabled(False)
        self.status_label.setText("Cancelling ...")
        QApplication.processEvents()

    def _set_status(self, msg: str) -> None:
        self.status_label.setText(msg)
        QApplication.processEvents()
        if self._cancel_requested:
            raise sr.CancelRequestedError("Cancelled by user.")

    def _set_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(pct))))
        self.status_label.setText(msg)
        QApplication.processEvents()
        if self._cancel_requested:
            raise sr.CancelRequestedError("Cancelled by user.")

    def run_active_tab(self) -> None:
        out_str = self.out_folder_edit.text().strip()
        if not out_str:
            QMessageBox.warning(self, PLUGIN_WINDOW_TITLE, "Please select an Output Folder at the bottom first.")
            return
        out_root = Path(out_str)
        out_root.mkdir(parents=True, exist_ok=True)

        idx = self.tabs.currentIndex()
        self._cancel_requested = False
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(5)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if idx == 0:
                in_str = self.t1_input_edit.text().strip()
                if not in_str:
                    raise ValueError("Please select a Data Input Folder in RAW to EDI.")
                rot_idx = self.t1_rot_combo.currentIndex()
                msg = sr.run_tab1_preprocess(
                    raw_or_edi_dir=in_str,
                    out_root=out_root,
                    smooth_method=self.t1_smooth_combo.currentText(),
                    bandwidth_decades=self.t1_bw_spin.value(),
                    hampel_sigma=self.t1_sigma_spin.value(),
                    min_coherence=self.t1_coh_spin.value(),
                    static_shift_method=self.t1_ss_combo.currentText(),
                    auto_rotate=(rot_idx == 1),
                    manual_rotation_deg=self.t1_rot_spin.value() if rot_idx == 2 else None,
                    export_csv=self.t1_chk_csv.isChecked(),
                    export_comparison=self.t1_chk_comp.isChecked(),
                    export_phase_tensor=self.t1_chk_pt.isChecked(),
                    export_static_shift=self.t1_chk_ss.isChecked(),
                    qc_station_filter=self.t1_qc_filter_edit.text().strip(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            elif idx == 1:
                src_mode = self.t3_source_combo.currentIndex()
                msg = sr.run_tab3_profile_lines(
                    use_vector_layer=(src_mode == 1),
                    vector_layer=self.t3_layer_combo.currentLayer(),
                    crs_override=self.t3_crs_widget.crs(),
                    x_field=self.t3_x_field.currentField(),
                    y_field=self.t3_y_field.currentField(),
                    z_field=self.t3_z_field.currentField(),
                    input_folder=self.t3_input_edit.text().strip() if src_mode == 2 else None,
                    out_root=out_root,
                    force_single_line=(self.t3_line_mode.currentIndex() == 1),
                    auto_azimuth=(self.t3_az_mode.currentIndex() == 0),
                    manual_azimuth_deg=self.t3_az_spin.value(),
                    cross_gap_m=self.t3_gap_spin.value(),
                    max_width_m=self.t3_width_spin.value(),
                    min_stations=self.t3_min_spin.value(),
                    export_csv=self.t3_chk_csv.isChecked(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            elif idx == 2:
                custom_in = self.t4_input_edit.text().strip() if self.t4_source_combo.currentIndex() == 1 else None
                use_adv = self.t4_adv_group.isChecked()
                msg = sr.run_tab4_invert_1d(
                    input_folder=custom_in,
                    out_root=out_root,
                    mode=self.t4_mode_combo.currentText(),
                    n_layers=self.t4_layers_spin.value() if use_adv else 24,
                    z_min_m=self.t4_zmin_spin.value() if use_adv else 15.0,
                    depth_mode=self.t4_dmode_combo.currentText(),
                    depth_factor=self.t4_dfac_spin.value(),
                    aperture_factor=self.t4_apfac_spin.value(),
                    target_rms=self.t4_rms_spin.value(),
                    error_floor_pct=self.t4_err_spin.value(),
                    z_exag=self.t4_zexag_spin.value(),
                    open_3d_view=self.t4_chk_3d.isChecked(),
                    export_pngs=self.t4_chk_png.isChecked(),
                    export_csv=self.t4_chk_csv.isChecked(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            elif idx == 3:
                custom_in = self.t5_input_edit.text().strip() if self.t5_source_combo.currentIndex() == 1 else None
                line_modes = ["saved_default", "saved_file", "single", "auto"]
                l_mode = line_modes[self.t5_line_mode.currentIndex()]
                prof_file = self.t5_profile_edit.text().strip() if l_mode == "saved_file" else None
                msg = sr.run_tab5_invert_2d(
                    input_folder=custom_in,
                    out_root=out_root,
                    mode=self.t5_mode_combo.currentText(),
                    line_source_mode=l_mode,
                    profile_lines_file=prof_file,
                    initial_rho_ohmm=self.t5_rho0_spin.value(),
                    n_layers=self.t5_layers_spin.value(),
                    max_iter=self.t5_max_iter_spin.value(),
                    lateral_weight=self.t5_lat_spin.value(),
                    depth_mode=self.t5_dmode_combo.currentText(),
                    aperture_factor=self.t5_apfac_spin.value(),
                    z_exag=self.t5_zexag_spin.value(),
                    open_3d_view=self.t5_chk_3d.isChecked(),
                    export_pngs=self.t5_chk_png.isChecked(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            elif idx == 4:
                recomp = self.t6_source_combo.currentIndex() == 1
                interval_map = [0.0, 10.0, 20.0, 25.0, 50.0]
                slice_interval = interval_map[self.t6_slice_mode.currentIndex()]
                interp_modes = ["2d_plus_1d", "2d_only", "1d_only"]
                interp_src = interp_modes[self.t6_interp_input_combo.currentIndex()]
                msg = sr.run_tab6_model_3d(
                    recompute_from_folder=recomp,
                    input_folder=self.t6_input_edit.text().strip() if recomp else None,
                    out_root=out_root,
                    slice_depths_str=self.t6_slices_edit.text(),
                    slice_interval_m=slice_interval,
                    interp_source=interp_src,
                    nx=self.t6_nx.value(),
                    ny=self.t6_ny.value(),
                    nz=self.t6_nz.value(),
                    aperture_factor=self.t6_apfac_spin.value(),
                    z_exag=self.t6_zexag_spin.value(),
                    open_3d_view=self.t6_chk_3d.isChecked(),
                    build_voxels=self.t6_chk_vox.isChecked(),
                    export_html=self.t6_chk_html.isChecked(),
                    export_csv=self.t6_chk_csv.isChecked(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            else:
                action_mode = "invert" if self.t7_action_combo.currentIndex() == 0 else "import"
                interval_map = [0.0, 10.0, 20.0, 25.0, 50.0]
                slice_interval = interval_map[self.t7_slice_mode.currentIndex()]
                msg = sr.run_tab7_modem_3d(
                    action_mode=action_mode,
                    input_folder=self.t7_input_edit.text().strip() or None,
                    modem_rho_file=self.t7_rho_edit.text().strip() or None,
                    out_root=out_root,
                    core_dx_m=self.t7_dx_spin.value(),
                    freqs_per_decade=self.t7_fdec_spin.value(),
                    initial_rho_ohmm=self.t7_rho0_spin.value(),
                    include_tipper=self.t7_chk_tip.isChecked(),
                    err_offdiag_pct=self.t7_err_off.value(),
                    err_diag_pct=self.t7_err_diag.value(),
                    err_tipper=self.t7_err_tip.value(),
                    cov_h=self.t7_cov_h.value(),
                    cov_v=self.t7_cov_v.value(),
                    target_rms=self.t7_rms.value(),
                    max_iter=self.t7_iter.value(),
                    slice_depths_str=self.t7_slices_edit.text(),
                    slice_interval_m=slice_interval,
                    z_exag=self.t7_zexag_spin.value(),
                    open_3d_view=self.t7_chk_3d.isChecked(),
                    export_html=self.t7_chk_html.isChecked(),
                    export_csv=self.t7_chk_csv.isChecked(),
                    iface=self.iface,
                    status=self._set_status,
                    progress=self._set_progress,
                )
            self.progress_bar.setValue(100)
            self.status_label.setText(msg)
        except sr.CancelRequestedError:
            self.progress_bar.setValue(0)
            self.status_label.setText("Cancelled by user.")
        except Exception as exc:
            self.progress_bar.setValue(0)
            err_txt = f"Error: {exc}"
            self.status_label.setText(err_txt)
            QMessageBox.critical(self, PLUGIN_WINDOW_TITLE, f"{exc}\n\n{traceback.format_exc()}")
        finally:
            QApplication.restoreOverrideCursor()
            self._cancel_requested = False
            self.btn_run.setEnabled(True)
            self.btn_cancel.setEnabled(False)
