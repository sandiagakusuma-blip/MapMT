# MapMT (`MapMT - Magnetotelluric Data Analysis & Modelling`)

**MapMT** registers a clean **`MapMT`** toolbar button in QGIS opening the **`MapMT - Magnetotelluric Data Analysis & Modelling`** multi-tabbed dialog, with standard 2D QGIS map visualization for station/survey layout, **GeoTIFF (`.tif`) depth-slice rasters**, and direct **QGIS 3D Map View** visualization for 1D, 2D, and 3D subsurface resistivity models.

## Installation
1. **From ZIP (Recommended)**: Open **QGIS → Plugins → Manage and Install Plugins… → Install from ZIP**, select `MapMT.zip`, and click **Install Plugin**.
2. **One-Click Script**: Run `install_to_qgis.bat` to copy `MapMT/` directly to `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\MapMT`, then enable **MapMT** in the Plugin Manager.

## Processing Tabs
- **RAW to EDI** — Reads raw Phoenix (`.MTH`/`.MTL`/`.TBL`/`.mpk`) or `.edi` files from **Data Input Folder**, applies despiking, curve smoothing & static-shift correction, exports `<Output Folder>/edi/` + integrated diagnostic QC plots (`qc_comparison/`, `qc_phase_tensor/`, `qc_static_shift/`), and displays 2D station points on the standard QGIS map canvas.
- **Profile Lines** — Detects survey profile lines (bend- & far-point-tolerant auto-detection or single continuous survey line) and visualizes survey lines on the standard 2D QGIS map canvas.
- **1D Inversion** — Runs skin-depth-limited 1D Smooth Occam Inversion and directly frames **QGIS 3D Map View** showing opaque 3D borehole columns beneath the 2D basemap surface.
- **2D Inversion** — Runs skin-depth-limited 2D Laterally Constrained Occam Inversion (with user-defined **Maximum Iteration Step**) and renders continuous 3D vertical fence cross-sections in **QGIS 3D Map View**.
- **3D Interpolation** — Builds a 3D RBF resistivity volume automatically clipped by **Minimum Bounding Geometry (MBG) $\cap$ Convex Hull**, exporting georeferenced **GeoTIFF (`.tif`) depth-slice rasters** (every `10`, `20`, `25`, `50` m or custom depths) and extruded 3D voxels.
- **3D NLCG Inversion** — Runs the built-in iterative **3D Nonlinear Conjugate Gradient (NLCG)** inversion (auto-clipped by **MBG $\cap$ Convex Hull**, user-defined **Maximum Iteration Step**, **Covariance Smoothing (H/V)** & **Target RMS**) and exports georeferenced **GeoTIFF (`.tif`) depth-slice rasters** (every `10`, `20`, `25`, `50` m or custom depths) plus 3D voxels. Also supports importing external `.rho` models.
