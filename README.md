<img width="1920" height="1080" alt="Inverse-Path Distance Weighting (5)" src="https://github.com/user-attachments/assets/3088a15f-da3b-409f-bb96-725779d0dcc6" />


# MapMT
MapMT - Magnetotelluric Data Analysis &amp; Modelling is a QGIS plugin intended for comprehensive Magnetotelluric (MT) processing workflow. 

The MapMT offers :

1. Automated RAW data to EDI, Automated Smoothing and Data QC (tested by using PHOENIX equipment data)
2. Automated Line Survey detection (to become an input for 2D inversion)
3. 1D Inversion (Occam), with 3D borehole 1D visualization
4. 2D Inversion (Occam), with 3D fence visualization
5. 3D interpolation (RBF) based on 1D inversion result (and/or) 2D inversion Result with depth slicing feature export as tiff
6. 3D Simplified NLCG Inversion, with 3D visualization, and also slicing depth feature export as .tiff

# RAW DATA TO EDI FILES (Preprocessing steps)
Automated RAW data to EDI, Automated Smoothing and Data QC  
<img width="960" height="540" alt="Untitled presentation" src="https://github.com/user-attachments/assets/09e8b5c2-8fcb-4b8b-b5c2-b74f8cefa389" />
<img width="960" height="540" alt="Untitled presentation (2)" src="https://github.com/user-attachments/assets/b4ee47cf-ddd9-4070-b2d1-1140f72e225a" />
<img width="960" height="540" alt="Untitled presentation (3)" src="https://github.com/user-attachments/assets/1f96b6e5-d3ee-48b8-91bd-35b9e45d0771" />
<img width="960" height="540" alt="Untitled presentation (4)" src="https://github.com/user-attachments/assets/b07dea4d-4f8d-4ea6-88ce-3c06f53493b6" />

# Profile Lines Detection
Profile line survey automated detection as an input for 2D Inversion modelling. 
<img width="960" height="540" alt="Untitled presentation (7)" src="https://github.com/user-attachments/assets/8cd82750-79d8-42ad-8a9b-8804fe1e3a4b" />

# 1D Inversion Modelling 
1D inversion using  Occam Inversion try to find the smoothest layered resistivity model beneath each station that fits the observed MT sounding data.
<img width="960" height="540" alt="Untitled presentation (5)" src="https://github.com/user-attachments/assets/9fbef179-1ac4-4369-81de-f1c98562f946" />
<img width="960" height="540" alt="Untitled presentation (6)" src="https://github.com/user-attachments/assets/332cb4fb-067d-4c8a-b4b8-e7eef1048bd6" />

# 2D Inversion Modelling
2D LCI Occam Inversion simultaneously inverts all stations along a profile line with vertical and horizontal smoothness constraints to produce a fast, continuous 2D subsurface resistivity section.
<img width="960" height="540" alt="Untitled presentation (8)" src="https://github.com/user-attachments/assets/c176fa2a-35a0-42c9-8310-d7fd0e992345" />

# 3D NLCG Inversion Modelling 
3D NLCG (Nonlinear Conjugate Gradient) Inversion starts with a uniform 3D block of rock (initial model) and repeatedly adjusts the resistivity of every 3D cell or grid using gradient-based optimization and 3D covariance smoothing (horizontal and vertical) until the predicted MT responses match the field observations down to the target RMS misfit
<img width="960" height="540" alt="MapMT (2)" src="https://github.com/user-attachments/assets/e9acc0b9-827b-46e3-9c8e-632fcc09c2a2" />




