# Post-Earthquake Building Damage Segmentation (Mandalay–Sagaing, 2025)

End-to-end geospatial deep learning pipeline for pixel- and building-level structural damage segmentation following the **March 28, 2025 ($M_w$ 7.7) Mandalay–Sagaing earthquake** in central Myanmar using Copernicus **Sentinel-2** optical imagery, **Sentinel-1** C-band Synthetic Aperture Radar (SAR), **OpenStreetMap** building footprints, and **UNOSAT** rapid damage assessments.

---

## Author, Thesis Attribution & Copyright

- **Author:** Zaw Lin Maung
- **Supervisor:** doc. Ing. Jan Komárek, Ph.D.
- **Institution:** Czech University of Life Sciences Prague (**CZU**), Faculty of Environmental Sciences (**FZP / FES**), Department of Spatial Sciences

> **Copyright & Originality Notice:**  
> All code, data pipelines, model implementations, and experimental workflows in this repository are the original work of **Zaw Lin Maung**, developed for his Bachelor's Thesis at the Faculty of Environmental Sciences, Czech University of Life Sciences Prague (CZU FZP).  
> The Bachelor's Thesis manuscript and associated academic deliverables are under the **copyright of CZU FZP (Czech University of Life Sciences Prague, Faculty of Environmental Sciences)** in accordance with Act No. 121/2000 Coll. (Czech Copyright Act) and Act No. 111/1998 Coll. (Higher Education Act).

---

## Overview

Rapid post-earthquake damage assessment at open-access **10 m** satellite resolution faces four compounding challenges:
1. Dry-season optical spectral confusion (dust-coated corrugated/masonry roofs resembling rubble)
2. SAR speckle noise and side-looking layover/shadow distortions
3. Extreme class imbalance (**1.24%** confirmed damaged pixels inside building footprints; **0.11%** of the full scene) and Positive–Unlabeled (PU) omission noise
4. Spatial autocorrelation leakage under random patch splits

This project benchmarks **Unimodal Optical (8 ch)**, **Unimodal SAR (4 ch)**, and **Early-Fusion Bimodal (12 ch)** 2D U-Net models under **Spatial Block Cross-Validation (SBCV)** across the Ayeyarwady River.

---

## Study Area & Geomatics Frame

| Parameter | Specification |
| :--- | :--- |
| **Focal Center** | $96.0350^\circ\text{E},\ 21.9350^\circ\text{N}$ (Mandalay–Amarapura–Sagaing corridor) |
| **Coordinate Reference System** | WGS 84 / UTM Zone 46N (`EPSG:32646`) |
| **Spatial Resolution (GSD)** | $10.0\text{ m} \times 10.0\text{ m}$ ($100\text{ m}^2/\text{pixel}$) |
| **Grid-Snapped Extent** | $20,480\text{ m} \times 20,480\text{ m}$ ($419.43\text{ km}^2$) |
| **Master Raster Dimensions** | $2,048 \times 2,048$ pixels ($8 \times 8 = 64$ non-overlapping $256 \times 256$ tiles) |

---

## Methodology Summary

### 1. Satellite Data Acquisition & Preprocessing (Google Earth Engine)
- **Optical (Sentinel-2 MSI, `COPERNICUS/S2_SR_HARMONIZED`):**
  - Paired single-date scenes: Pre-event (`2025-03-25`) and Post-event (`2025-03-30`)
  - Multi-stage masking (`s2cloudless` probability $> 90\%$, 8-connected rooftop false-positive filter $\ge 25$ px, 1.0 km directional ray-marched shadow projection intersected with $\text{B8} < 0.1$, 10 m focal dilation) executed on unclipped granules
  - Native 10 m bands only (`B4, B3, B2, B8`), scaled by $1/10{,}000$ to surface reflectance, stacked into an 8-band `float32` GeoTIFF (`S2_Optical_PrePost_10m.tif`)
- **SAR (Sentinel-1 GRD IW, `COPERNICUS/S1_GRD`):**
  - Orbit-matched **Ascending Track 70** dual-polarization (`VV`, `VH`): Pre-event (`2025-03-22`) and Post-event (`2025-04-03`)
  - $3 \times 3$ speckle suppression (`focal_median(radius=1.5, units='pixels')`)
  - Clamped and linearly normalized from $[-25.0,\ 0.0]\text{ dB}$ to $[0.0, 1.0]$, stacked into a 4-band `float32` GeoTIFF (`S1_SAR_PrePost_10m.tif`)
- **Bimodal Tensor (`bimodal_cube.tif`):**
  - Verified spatial/CRS alignment and concatenated along channel axis (`12 × 2,048 × 2,048`, `float32`)

### 2. Ground-Truth Labels & Spatial Block Cross-Validation
- **Building Footprints:** 429,393 OpenStreetMap (OSM) polygons (Geofabrik Myanmar extract), rasterized to `ground_truth_mask.tif` (`1` = Confirmed Damage [4,489 px], `0` = Intact/Unannotated Built Fabric [357,297 px], `255` = Non-Building Terrain [3,832,518 px])
- **Damage Reference:** UNOSAT `EQ20250328MMR` points filtered to confirmed `Main_Dmg = 'Damage'` with a 10 m point-to-polygon spatial attribution tolerance
- **SBCV Partition (`dataset_splits.json`):**
  - **Train (North Mandalay, $r \le 3, c \ge 4$):** 16 tiles (2,083 damage px; $w_{\text{pos}} = \sqrt{164{,}930 / 2{,}083} \approx 8.90$)
  - **Validation (Amarapura / South Mandalay, $r \ge 4, c \ge 4$):** 16 tiles (812 damage px)
  - **Held-Out Test (Sagaing / Western Riverbank, $c \le 3$):** 32 tiles (1,594 damage px across 59,979 building px)

### 3. Model Architecture & Training Protocol
- **Architecture:** Parameter-matched symmetric 4-stage 2D U-Net (`64 → 128 → 256 → 512 → 1024`, ~31.04M parameters across all 3 streams via dynamic input channel adaptation)
- **Objective**: Building-Masked Compound Loss evaluated strictly inside $\Omega_{\text{built}}$ (`built_mask == 1.0`): $\mathcal{L}$<sub>Compound</sub> $= 1.0 \cdot \mathcal{L}$<sub>BCE-Weighted</sub>$(w$<sub>pos</sub>$=8.90) + 2.0 \cdot \mathcal{L}$<sub>SoftDice</sub>$(\epsilon=1.0)$
- **Optimization:** `AdamW` ($\text{lr}=10^{-4}$, $\text{weight decay}=10^{-2}$), `ReduceLROnPlateau` ($\gamma=0.5$, patience=4), global $L$<sub>2</sub> gradient clipping ($\tau$<sub>clip</sub>$=1.0$), $D$<sub>4</sub> synchronized flips/90° rotations (train only), early stopping (patience=10), max 40 epochs

---

## Key Results (Held-Out Sagaing Test Sector)

| Stream | PR-AUC | Random Baseline | Object-Level TP / FP ($N=23,846$, $\tau=0.25, \theta=0.20$) | Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Optical (8 ch)** | `0.0215` | `0.0266` | `634` / `23,212` (100% flagged) | Complete mask saturation due to dry-season dust & sub-pixel mixing |
| **SAR (4 ch)** | **`0.0301`** | `0.0266` | `103` / `4,793` (79.4% intact rejected) | Only stream exceeding random baseline; penetrates dust plumes |
| **Bimodal (12 ch)** | `0.0252` | `0.0266` | `123` / `5,792` (24.8% flagged) | Early-fusion consensus penalty from conflicting optical/SAR gradients |

Full-scene wall-to-wall inference ($2,048 \times 2,048$) was exported as LZW-compressed `float32` probability and `uint8` binary GeoTIFFs for township-level zonal risk aggregation in ArcGIS Pro (`τ = 0.20` for SAR).

---

## Repository Structure

```text
├── Data Collection and Preprocessing (Optical).ipynb   # GEE Sentinel-2 acquisition, cloud/shadow masking, 10m export
├── Data Collection and Preprocessing (Radar).ipynb     # GEE Sentinel-1 Track 70 filtering, median speckle filter, dB scaling
├── Bimodal Fusion.ipynb                                # Spatial/CRS assertions & 12-channel cube concatenation
├── U-Net Analysis Part I.ipynb                         # 256x256 patch slicing (64 tiles) & SBCV split manifest
├── U-Net Analysis Part II.ipynb                        # PyTorch Dataset, U-Net, Masked Compound Loss, training, PR/object eval, GIS export
├── U-Net Analysis Part III.ipynb                       # PU label audit & training/threshold-sweep log visualization
└── Earthquake_Thesis_Data/
    ├── S2_Optical_PrePost_10m.tif                      # [Git LFS] 8-band pre/post Sentinel-2 float32 raster (103.6 MB)
    ├── S1_SAR_PrePost_10m.tif                          # [Git LFS] 4-band pre/post Sentinel-1 float32 raster (139.7 MB)
    ├── bimodal_cube.tif                                # [Git LFS] 12-band stacked bimodal tensor (283.7 MB)
    ├── ground_truth_mask.tif                           # Rasterized OSM + UNOSAT ground-truth mask (uint8)
    ├── mandalay_roi_box.*                              # Snapped EPSG:32646 ROI shapefile
    ├── patch_manifest.json                             # Metadata for all 64 (256x256) tiles
    ├── dataset_splits.json                             # SBCV Train (16) / Val (16) / Test (32) split manifest
    ├── patches_256/                                    # 64 compressed .npz tiles (image, mask, built_mask)
    ├── best_unet_optical_masked.pt                     # [Git LFS] Best validation checkpoint — Stream A (118.5 MB)
    ├── best_unet_sar_masked.pt                         # [Git LFS] Best validation checkpoint — Stream B (118.5 MB)
    ├── best_unet_bimodal_masked.pt                     # [Git LFS] Best validation checkpoint — Stream C (118.5 MB)
    ├── pr_curves_comparison.png                        # Precision-Recall curves on held-out Sagaing test sector
    └── gis_deliverables/                               # Full-scene 2048x2048 LZW GeoTIFF probability & binary maps
```

---

## Cloning & Usage

Large GeoTIFFs and PyTorch model checkpoints (`.pt`) are stored via **Git LFS**. To clone the full repository including weights and imagery:

```bash
git lfs install
git clone https://github.com/zawlinmaung6684/mandalay-sagaing-earthquake-damage-unet.git
```

### Notebook Execution Order
1. `Data Collection and Preprocessing (Optical).ipynb`
2. `Data Collection and Preprocessing (Radar).ipynb`
3. `Bimodal Fusion.ipynb`
4. `U-Net Analysis Part I.ipynb`
5. `U-Net Analysis Part II.ipynb`
6. `U-Net Analysis Part III.ipynb`

---

## Acknowledgments & Third-Party Data Sources
- **Copernicus Sentinel-1 & Sentinel-2** data processed via Google Earth Engine (ESA)
- **OpenStreetMap** building footprints via Geofabrik
- **UNOSAT** rapid emergency damage assessment (`EQ20250328MMR`)
- **MIMU** (Myanmar Information Management Unit) administrative township boundaries
