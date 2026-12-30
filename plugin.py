"""Main QGIS Desktop plugin entry registering the 'MapMT' toolbar action."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

from .gui.mapmt_dialog import PLUGIN_TOOLBAR_NAME, MapMTDialog
from .viz.qgis_3d_builder import open_and_configure_qgis_3d_view


class MapMTPlugin:
    """Registers the 'MapMT' toolbar button and Plugins -> MapMT menu."""

    def __init__(self, iface: Any) -> None:
        self.iface = iface
        self.plugin_dir = Path(__file__).resolve().parent
        self.menu_name = f"&{PLUGIN_TOOLBAR_NAME}"
        self.actions: list[QAction] = []
        self.dialog: MapMTDialog | None = None

    def initGui(self) -> None:
        icon = QIcon(str(self.plugin_dir / "icon.png"))

        act_main = QAction(icon, PLUGIN_TOOLBAR_NAME, self.iface.mainWindow())
        act_main.setToolTip(PLUGIN_TOOLBAR_NAME)
        act_main.triggered.connect(self.show_dialog)
        self.iface.addPluginToMenu(self.menu_name, act_main)
        self.iface.addToolBarIcon(act_main)
        self.actions.append(act_main)

        act_3d = QAction(icon, "Open QGIS 3D Subsurface View", self.iface.mainWindow())
        act_3d.triggered.connect(lambda: open_and_configure_qgis_3d_view(self.iface))
        self.iface.addPluginToMenu(self.menu_name, act_3d)
        self.actions.append(act_3d)

    def unload(self) -> None:
        if self.dialog is not None:
            self.dialog.close()
            self.dialog.deleteLater()
            self.dialog = None
        for act in self.actions:
            self.iface.removePluginMenu(self.menu_name, act)
            self.iface.removeToolBarIcon(act)
        self.actions.clear()

    def show_dialog(self) -> None:
        if self.dialog is None:
            self.dialog = MapMTDialog(self.iface, parent=self.iface.mainWindow())
            self.dialog.setWindowModality(Qt.NonModal)
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
