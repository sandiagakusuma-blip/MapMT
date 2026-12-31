<p align="center">
  <img width="412" height="353" alt="image" src="https://github.com/user-attachments/assets/c455752d-ec20-49cb-b1a3-439e7d108ff6" />
</p>

**MapMT** is a Comprehensive Workflow QGIS Plugin for Magnetotelluric Data Processing and Analysis tailored specifically for the automated fast processing, focussed on during field acquisition, especially in situations where access to advanced needed processing software, computational resources, or needed-hardware is limited to conducting QC and processing data comprehensivly. 

>[!IMPORTANT]
>The plugin is my fun personal experiment, tailored on my specific needs, has been tested in QGIS 3.34 LTS, and the data tested is RAW data output from Phoenix Manufacturer equipment.

## Processing Tabs
What MapMT offers : 
- **RAW to EDI** — Reads raw Phoenix (`.MTH`/`.MTL`/`.TBL`/`.mpk`) or `.edi` files from **Data Input Folder**, provides despiking, curve smoothing & static-shift correction features, exports `<Output Folder>/edi/` + integrated diagnostic QC plots (`qc_comparison/`, `qc_phase_tensor/`, `qc_static_shift/`), and displays 2D station points on the QGIS main map canvas. It primarily provides an automated and fast workflow for the essential pre-processing steps required to prepare raw data for further processing and analysis. Impedance tensor rotation is also incorporated as one of the available processing features here.
- **Profile Lines** — Detects survey profile lines (bend- & far-point-tolerant auto-detection or single continuous survey line) and visualizes survey lines on the standard QGIS main map canvas, used as input for 2D Inversion step.
- **1D Inversion** — Runs skin-depth-limited 1D Smooth Occam Inversion and directly visualize the result on **QGIS 3D Map View** showing opaque 3D borehole columns.
- **2D Inversion** — Runs skin-depth-limited 2D Laterally Constrained Occam Inversion and renders continuous 3D vertical fence cross-sections in **QGIS 3D Map View**.
- **3D Interpolation** — Builds a 3D RBF resistivity model, exporting georeferenced **GeoTIFF (`.tif`) depth-slice rasters** and extruded 3D voxels. This feature is intended for cases where 3D inversion is not required, allowing users to generate 3D visualizations based on 1D and/or 2D inversion results. It also provides greater flexibility in applying impedance tensor rotation at other processing stage, depending on the specific requirements of the analysis.
- **3D NLCG Inversion** — Runs the built-in iterative **3D Nonlinear Conjugate Gradient (NLCG)** inversion and exports georeferenced **GeoTIFF (`.tif`) depth-slice rasters** (every predetermined depth or custom depths) plus 3D voxels. 

## Installation
**From ZIP (Recommended)**: Open **QGIS → Plugins → Manage and Install Plugins… → Install from ZIP**, select `MapMT.zip` on your directory, and click **Install Plugin**.

## Documentations
### 1. RAW to EDI
> This is the preprocessing stage, in short it convert the RAW data to smmothed EDI FILES
<img width="960" height="540" alt="MapMT" src="https://github.com/user-attachments/assets/d623b003-f165-4395-b604-6e26685b540b" />
<img width="960" height="540" alt="MapMT (1)" src="https://github.com/user-attachments/assets/44e9e5eb-e435-476a-9b95-a3606d011d55" />
<img width="960" height="540" alt="MapMT (2)" src="https://github.com/user-attachments/assets/5f16b8d3-aea2-4d64-93a9-1b921c1a61e7" />
<img width="960" height="540" alt="MapMT (3)" src="https://github.com/user-attachments/assets/936b0caf-0a7c-4af1-8d95-965b918f12a0" />

> Unfortunately i dont have a red/bad example of data observation

### 2. Profile Lines
> Automated line detection, that will be used for 2D inverse modelling, better to process each individual line of survey and rotate the impedance tensor to most dominant geological fault strike in the area.
<img width="960" height="540" alt="MapMT (4)" src="https://github.com/user-attachments/assets/b9df1490-d816-4df4-bf2f-f2d35234c4dc" />

### 3. 1D Inversion
> The 1D inversion uses the Occam smooth inversion method with skin depth limitation calculation of model depth. The n_layers input controls the vertical mesh resolution (a higher value gives finer, smoother-looking depth steps, while a lower value gives a coarser mesh). The impedance error floor sets the minimum assumed data uncertainty and effectively controls how tightly the model fits the observed curve: a lower error floor forces a tighter fit (use only when data is clean), while a higher error floor relaxes the fit (better for noisy data).
<img width="960" height="540" alt="MapMT (6)" src="https://github.com/user-attachments/assets/9508c1e4-cf96-4ea8-80bc-b94bc9621a6f" />

### 4. 2D Inversion
> The 2D inversion uses a Laterally Constrained Occam Inversion (LCI) method with the model depth automatically limited by the skin-depth equation. The n_layers input controls the vertical mesh resolution (a higher value gives finer, smoother-looking depth steps, while a lower value gives a coarser mesh). The maximum iteration step sets the upper limit on iterations, and the inversion stops early once it reaches the target RMS or when RMS improvement falls below 0.005."
<img width="960" height="540" alt="MapMT (7)" src="https://github.com/user-attachments/assets/1297a120-1e09-4dfa-92b2-85e74bffba8e" />

### 6. 3D NLCG Inversion
<img width="960" height="540" alt="MapMT (8)" src="https://github.com/user-attachments/assets/65360200-5507-44f4-995b-0ff065b5b75e" />

