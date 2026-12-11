# 404: Iron Not Found

**404: Iron Not Found** is an experimental, 100% browser-based medical AI research prototype for non-invasive hemoglobin (Hb) colorimetry and computer-vision evaluation using fingernail bed and ocular images.

> **Research & Clinical Safety Notice:** Personal hemoglobin predictions and diagnostic recommendations are **disabled** (`CLINICAL_VALIDATED = false`). This project has **not** undergone external clinical validation and must **not** be used for medical diagnosis or treatment decisions.

---

## Key Features

- **Multi-Model Image Validation**: Uses **CLIP ViT-B/32** (`@xenova/transformers`), **Handpose**, **BlazeFace**, **COCO-SSD**, and **MobileNet v2** to verify nail or eye regions while rejecting cartoons/anime, whiteboards/paper, and unrelated objects, with region-lock protection.
- **Interactive ROI & Quality Assessment**: Drag/resize the Region of Interest (ROI) box with real-time **Sharpness (Laplacian)**, **Brightness/Exposure**, and **Color Cast / Distortion** checks, plus a toggleable spatial activation heatmap.
- **Exact V3 & V2 Python-Matched Feature Extraction**:
  - **V3 Primary Robust Pipeline (16-d)**: von Kries / skin-patch colour constancy + illumination-invariant CIELAB (`a*`, `b*`), HSV (`H`, `S`), chromaticity, and nail-vs-skin deltas.
  - **V2 Comparison Pipeline (26-d)**: Raw normalized RGB, CIELAB, HSV, and relative skin features.
  - Loads exported `v3_weights.json` / `v2_weights.json` (from `./models/` or file picker) without synthetic fallback predictions.
- **Research Evaluation Dashboard**: Automatically loads `evaluation_report_v3.json` and `evaluation_report_v2.json` to display held-out patient-level `MAE`, `RMSE`, `R²`, dataset audit statistics, a model comparison table, and a **Lighting & Blur Robustness** bar chart.
- **Approved Research Demo**: Includes a 1-click **🧪 Demo Nail Sample** (`nail.webp`) and works as a static site compatible with **Vercel**.

---

## Measured Research Results (Held-Out Patient Split)

Evaluated on Figshare DOI [`10.6084/m9.figshare.25867432`](https://doi.org/10.6084/m9.figshare.25867432) (**CC0 Public Domain**, 250 unique patients: 212 development / 38 held-out test, **0 patient overlap**):

| Experiment / Model | Clean MAE (g/dL) | Clean RMSE (g/dL) | Clean R² | Warm Cast MAE (g/dL) | Dim -25% MAE (g/dL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V3 Robust Ridge (`4_Ridge_Constancy_Plus_Aug`)** | `1.6083` | `2.1594` | `0.2426` | `1.6229` | `1.6044` |
| **V2 Raw Ridge (`Ridge (Color)`)** | `1.2792` | `1.7498` | `0.5027` | `2.0795` | `1.8839` |
| **V2 XGBoost (Color)** | `1.4052` | `1.9354` | `0.3916` | — | — |
| **V2 SVR (Color)** | `1.3802` | `1.9525` | `0.3808` | — | — |
| **V2 Random Forest (Color)** | `1.4530` | `2.0031` | `0.3483` | — | — |
| **V1 MobileNet V2 Transfer** | `1.6405` | `2.2259` | `0.1701` | — | — |

> **Key Finding:** V3 colour constancy + training-only illumination augmentation trades clean-light R² (`0.2426` vs. V2 `0.5027`) for stable error across dim (`1.6044`), bright (`1.7040`), warm (`1.6229`), cool (`1.6112`), and blurred (`1.6179`) conditions.

---

## Research Datasets Investigated

| Dataset | Official Location | Licence | Access & Format |
| :--- | :--- | :--- | :--- |
| **Human Skin & Fingernails** *(Used)* | [GitHub](https://github.com/biophotonics-msu/photo-haemoglobin) · [Figshare `10.6084/m9.figshare.25867432`](https://doi.org/10.6084/m9.figshare.25867432) | **CC0** (Public Domain) | Open `data.zip` (`photo_data/*.jpg` + `metadata.csv`, `HB_LEVEL_GperL`) |
| **Conjunctiva Hemoglobin Dataset** | [Zenodo `10.5281/zenodo.4926651`](https://doi.org/10.5281/zenodo.4926651) | **CC BY 4.0** | Open Zenodo archive |
| **SEWA Rural Anemia Dataset** | [Hugging Face `sewa-rural-care/anemia-survey-dataset`](https://huggingface.co/datasets/sewa-rural-care/anemia-survey-dataset) | **CC BY-NC 4.0** | **Gated** (Data Access Agreement + HF token required) |

---

## Training Notebooks (Google Colab · Python 3.13)

1. **[train_model.ipynb](train_model.ipynb)** (V1): Initial `MobileNet V2` transfer learning vs. `Ridge` baseline.
2. **[train_model_v2.ipynb](train_model_v2.ipynb)** (V2): 26-d CIELAB/HSV/RGB + `NAIL_BOUNDING_BOXES` inner trim + `SKIN_BOUNDING_BOXES`, comparing Ridge, SVR, Random Forest, XGBoost, and PCA+MobileNet via 5-fold `GroupKFold` CV.
3. **[train_model_v3.ipynb](train_model_v3.ipynb)** (V3): Colour constancy (von Kries white balance) + training-only brightness/colour augmentation + patient-overlap audit.

To export browser-ready Ridge weights from Colab without retraining, dump `scaler_mean`, `scaler_scale`, `coef`, and `intercept` into `models/v3_weights.json` and `models/v2_weights.json` (or load them via the Research Dashboard buttons).

---

## Tech Stack & Dependencies

- **Frontend:** Static HTML5, CSS3 (Swiss-clinical flat UI), Vanilla JS (Vercel-ready, zero build step)
- **Browser ML (CDN, zero tokens):** `@tensorflow/tfjs@4.22.0`, `@tensorflow-models/mobilenet@2.1.1`, `@tensorflow-models/coco-ssd@2.2.3`, `@tensorflow-models/blazeface@0.0.7`, `@tensorflow-models/handpose@0.0.7`, `@xenova/transformers@2.17.2`
- **Colab Training:** Python 3.13, TensorFlow, scikit-learn, XGBoost, OpenCV, Pandas, Matplotlib

---

## Local Setup & Vercel Deployment

1. **Run Locally** (serve over `http://localhost` so ES module imports and `fetch('./evaluation_report_v3.json')` work):
   ```bash
   cd d:\anemia-detect\anemia-detect
   python -m http.server 8080
   ```
   Open `http://localhost:8080`.
2. **Deploy to Vercel**: Deploy `d:\anemia-detect\anemia-detect` as a static site (no build command or output directory override needed).

---

## Project Structure

```text
anemia-detect/
├── index.html                  # App layout, Research Evaluation Dashboard, AI Calibration modal
├── style.css                   # Responsive Swiss-clinical flat UI (phone & PC)
├── app.js                      # Multi-model validation, V3/V2 feature extraction, charts & loaders
├── evaluation_report.json      # V1 measured evaluation metrics
├── evaluation_report_v2.json   # V2 measured evaluation metrics (Ridge, SVR, RF, XGBoost, MobileNet)
├── evaluation_report_v3.json   # V3 measured evaluation metrics (robustness & patient audit)
├── train_model.ipynb           # V1 Colab notebook
├── train_model_v2.ipynb        # V2 Colab notebook
├── train_model_v3.ipynb        # V3 Colab notebook
├── nail.webp                   # Approved demo nail sample
├── .gitignore                  # Blocks medical datasets, CSVs, zips, and tokens
└── README.md                   # Project documentation
```
