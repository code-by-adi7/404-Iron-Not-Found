# 404: Iron Not Found
 
**Browser-based AI & machine learning research prototype for non-invasive hemoglobin estimation from fingernail and palpebral conjunctiva images.**

![JavaScript](https://img.shields.io/badge/JavaScript-ES6+-F7DF1E?logo=javascript&logoColor=black) ![Python](https://img.shields.io/badge/Python-ML-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Computer%20Vision-FF6F00?logo=tensorflow) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue) ![Validation](https://img.shields.io/badge/Clinical%20validation-Not%20established-orange)

> **Experimental research prototype — not for clinical diagnosis.** This project is not a medical device or substitute for a laboratory Complete Blood Count (CBC) blood test. All models remain experimental (`±1.39–1.85 g/dL` typical dataset MAE) and are not clinically validated.

## Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Features](#features)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [How it works](#how-it-works)
- [Dataset](#dataset)
- [Model training](#model-training)
- [Evaluation results](#evaluation-results)
- [Browser inference and verification](#browser-inference-and-verification)
- [Project structure](#project-structure)
- [Installation and deployment](#installation-and-deployment)
- [Limitations](#limitations)
- [Future scope](#future-scope)
- [References and credits](#references-and-credits)

## Overview

404: Iron Not Found explores whether colour information extracted from fingernail images can support experimental estimation of hemoglobin concentration. It combines pretrained computer vision models, colour feature engineering and supervised machine learning in a browser-based application.

The project investigates a practical research challenge: image colour changes with illumination, camera characteristics and capture conditions. Three successive training experiments compare classical regression, deep learning features and illumination-robust preprocessing. The final V3 research model is a trained Ridge regression model exported as JSON for client-side inference.

Unlike a rule-based calculator, the regression coefficients are learned from labelled research data. The project also demonstrates that a simpler classical ML model can be preferable to a more complex neural architecture for a particular dataset and objective.

## Objectives

- Explore the relationship between fingernail colour features and laboratory hemoglobin measurements.
- Compare classical ML algorithms and pretrained deep learning features.
- Reduce sensitivity to simulated illumination changes.
- Prevent patient overlap between development and held-out evaluation groups.
- Reproduce trained-model inference in JavaScript without a dedicated prediction server.
- Communicate results, uncertainty and research limitations through accessible visualizations.

## Features

- Browser-based image upload, preview, and multi-model computer vision analysis.
- Automatic modality recognition (fingernail vs. eye vs. unrelated/cartoon images) and movable/resizable ROI with Manual ROI override.
- Automatic nail & adjacent skin-reference (`SKIN REF`) localization using MediaPipe `HandLandmarker`, `OWL-ViT`, and border-contrast refinement.
- Bottom inner-eyelid localization using `U-Net V2` (with upper-lid rejection), MediaPipe `FaceLandmarker`, iris-guided lower-lid scanning, and `OWL-ViT`.
- RGB, HSV, and CIELAB colour feature extraction with skin-reference von Kries colour constancy.
- Dual-modality hemoglobin research models: **Nail V4 Random Forest + Nail V3 Ridge Ensemble** for user nail uploads, **Nail V3 Ridge** for approved CC0 fingernail samples, and **Eye V1 Random Forest** for conjunctiva images.
- Optional AnemoCheck-style **Personal Baseline CBC Calibration** stored locally in `localStorage` for repeat trend tracking.
- Research dashboard covering dataset distribution, model performance, lighting robustness, and JS-vs-Python numerical parity checks.
- Static hosting compatibility; no dedicated inference backend required.

The intended final interface places upload, analysis and understandable results on the main page, with advanced research metrics separated from the ordinary user experience. Final frontend redesign and responsive browser testing remain to be confirmed.

## Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | HTML5, CSS3, JavaScript | Interface, image preview and application logic |
| Browser image processing | Canvas API | Pixel extraction and region cropping |
| Computer vision | CLIP ViT-B/32, MediaPipe HandLandmarker & FaceLandmarker, OWL-ViT, BlazeFace, Handpose, U-Net V2 / V1 (TF.js) | Modality classification, fingertip/eyelid landmarking, zero-shot nail/lid detection, and experimental conjunctiva segmentation |
| Deep feature experiments | MobileNet V2, TensorFlow / Keras | Transfer learning and image embeddings |
| ML training | Python, scikit-learn, XGBoost | Ridge, SVR, Random Forest and boosted regression comparisons |
| Data processing | NumPy, pandas, OpenCV | Metadata, colour transformations and feature extraction |
| Dimensionality reduction | PCA | Reduced MobileNet embeddings in combined experiments |
| Training environment | Google Colab, Jupyter notebooks | Reproducible research experiments |
| Model serialization | Joblib, JSON | Python model persistence and browser inference parameters |
| Development and hosting | GitHub, Google Antigravity, Vercel-compatible static hosting | Development, version control and deployment |

Pretrained vision models are not claimed to have been trained from scratch. The final regression model is custom-trained on the research dataset. Some vision components belong to the original application architecture; their final browser loading status should be checked during deployment.

## System architecture

```mermaid
flowchart TD
    A[Image input] --> B{Modality & source}
    B -->|Fingernail upload| C[HandLandmarker / OWL-ViT nail & skin ROI]
    C --> D[16-d colour constancy features]
    D --> E[Nail V4 RF + V3 Ridge Ensemble]
    B -->|Approved CC0 nail sample| F[Annotated nail & skin ROIs]
    F --> G[16-d features -> Nail V3 Ridge]
    B -->|Eye / conjunctiva| H[U-Net V2 / FaceLandmarker / Iris-guided ROI]
    H --> I[23-d segmented eye features -> Eye V1 RF]
    E --> J[Experimental Hb report + optional local CBC calibration]
    G --> J
    I --> J
    K[Evaluation JSON & CSV reports] --> L[Research dashboard]
```

## How it works

1. **Input:** A visitor uploads an image for non-diagnostic analysis or selects an approved fingernail research sample.
2. **Computer vision:** Pretrained models help identify image content and relevant regions. Eye images are supported only as a vision and colour-analysis demonstration, not by the fingernail regression model.
3. **Region extraction:** Approved samples use original nail and skin bounding boxes. The reported preprocessing trims nail regions by 12% and skin regions by 10%.
4. **Colour processing:** The robust pipeline uses skin-reference colour constancy with a Gray-World fallback, together with chromaticity and LAB/HSV features.
5. **Feature extraction:** V3 uses the following ordered 16-dimensional vector:

| Group | Features |
|---|---|
| Chromaticity and ratios | `r_chrom`, `g_chrom`, `b_chrom`, `rg_ratio`, `rb_ratio`, `erythema` |
| LAB | `a_mean`, `b_mean`, `a_std`, `b_std` |
| HSV | `H_mean`, `S_mean`, `S_std` |
| Nail-to-skin relative features | `rel_r_chrom`, `rel_L`, `rel_a` |

6. **Inference:** The exported scaler and Ridge parameters reproduce the trained regression calculation for approved samples.
7. **Presentation:** Personal uploads receive only image recognition, colour and quality information. Approved research samples may display experimental output and laboratory reference values, with research limitations. The analytics dashboard presents aggregate evaluation metrics.

## Dataset

**Dataset of human skin and fingernails images for non-invasive haemoglobin level assessment**, Yakimov et al.

- Dataset DOI: [10.6084/m9.figshare.25867432](https://doi.org/10.6084/m9.figshare.25867432)
- Supporting repository: [biophotonics-msu/photo-haemoglobin](https://github.com/biophotonics-msu/photo-haemoglobin)
- Reported license: CC0 1.0
- Unique patients: 250
- Reported training/evaluation samples: 750 (not necessarily 750 independent patients)
- V3 development group: 212 patients
- V3 held-out group: 38 patients
- Reported patient overlap: 0

Metadata fields include `PATIENT_ID`, `MEASUREMENT_DATE`, `HB_LEVEL_GperL`, `NAIL_BOUNDING_BOXES` and `SKIN_BOUNDING_BOXES`. Hemoglobin labels are converted from g/L to g/dL by dividing by 10.

```mermaid
pie showData
    title V3 patient distribution
    "Development" : 212
    "Held-out evaluation" : 38
```

## Model training

### Training workflow

```mermaid
flowchart TD
    A[Research dataset] --> B[Metadata and image matching]
    B --> C[Unit conversion and ROI extraction]
    C --> D[Patient-independent split]
    D --> E[Development patients]
    D --> F[Held-out patients]
    E --> G[Five-fold grouped cross-validation]
    G --> H[Training-fold preprocessing and augmentation]
    H --> I[Feature extraction and model fitting]
    I --> J[Development model selection]
    J --> K[Fit selected configuration]
    K --> L[Held-out evaluation]
    F --> L
    K --> M[Export trained parameters]
    L --> N[Evaluation report]
    M --> O[Browser research inference]
```

### V1 — Initial baseline

The initial experiment compared MobileNet V2 transfer learning with a colour-based Ridge baseline. The dataset report lists 525 training, 111 validation and 114 test samples. The simpler baseline achieved lower error than MobileNet.

### V2 — Feature engineering and algorithm comparison

V2 introduced normalized RGB, HSV and CIELAB features, annotated regions, patient-independent five-fold development cross-validation, and comparison of Ridge, SVR, Random Forest, XGBoost and combined MobileNet PCA + colour features. The report lists 636 development and 114 test samples. Ridge (Color) was the reported selected model; the combined model had a slightly lower development CV MAE, so the selection criterion should be documented explicitly in the notebook.

### V3 — Illumination robustness

V3 compared raw Ridge, illumination-invariant features, skin-reference colour constancy, and colour constancy plus augmentation. The selected robust configuration uses 16 features and Ridge alpha = 10. Training-only preprocessing and augmentation are intended to reduce sensitivity to brightness and colour casts. The report records 212 development and 38 held-out patients with no overlap.

The robust configuration achieved a mean development CV MAE across simulated conditions of 1.7865 g/dL, compared with 2.0182 g/dL for the raw baseline. V3 was selected for consistency rather than the lowest clean-image error.

### V4 — Bounded Random Forest + Smartphone Augmentation (`train_nail_v4.ipynb`)

To prevent linear Ridge extrapolation spikes on arbitrary smartphone photos, `train_nail_v4.ipynb` trains a **100-tree Random Forest** (`max_depth = 6` selected via 5-fold patient-independent CV on the 212 development patients) using the same 16-d `constancy` features with multi-condition photometric augmentation (`clean`, `dim_-25pct`, `bright_+25pct`, `warm_cast`, `cool_cast`, `blur_5x5`). Because tree leaf predictions are bounded by training targets (`[7.82, 15.54] g/dL` across tested holdout conditions), V4 avoids extreme out-of-distribution spikes and is ensembled (`50/50` when V3 is in-distribution) with V3 Ridge for user-uploaded nail photos.

| Nail V4 RF Holdout Condition | MAE (g/dL) | RMSE (g/dL) | R² | Pred Range (g/dL) |
|---|---:|---:|---:|---|
| Clean | 1.8494 | 2.6062 | -0.1032 | `[7.91, 14.89]` |
| Cool cast | 1.6858 | 2.3332 | 0.1158 | `[7.82, 14.17]` |
| Warm cast | 1.9814 | 2.7558 | -0.2335 | `[7.95, 15.54]` |

## Evaluation results

MAE measures average absolute error; RMSE penalizes larger errors; R² measures explained variation relative to a mean-value baseline. None is a diagnostic accuracy percentage.

### Initial and subsequent experiments

| Experiment / model | MAE (g/dL) ↓ | RMSE (g/dL) ↓ | R² ↑ |
|---|---:|---:|---:|
| V1 MobileNet V2 | 1.6405 | 2.2259 | 0.1701 |
| V1 Ridge colour baseline | 1.5304 | 2.2001 | 0.1893 |
| V2 Ridge (patient level) | 1.3215 | 1.7543 | 0.5002 |
| V3 robust Ridge (clean, patient level) | 1.6083 | 2.1594 | 0.2426 |

V1 aggregation is unspecified in its report; V2 and V3 patient-level results should not be treated as strictly comparable to V1. The V3 experiment also re-evaluates its own raw baseline, shown below.

### V2 patient-level model comparison

| Model | MAE (g/dL) | RMSE (g/dL) | R² |
|---|---:|---:|---:|
| Ridge (Color) | 1.3215 | 1.7543 | 0.5002 |
| SVR (Color) | 1.3802 | 1.9525 | 0.3808 |
| Random Forest (Color) | 1.4530 | 2.0031 | 0.3483 |
| XGBoost (Color) | 1.4052 | 1.9354 | 0.3916 |
| MobileNet PCA + Color | 1.4803 | 1.9918 | 0.3557 |

### V3 lighting robustness — matched internal comparison

| Simulated condition | Raw baseline MAE | Robust V3 MAE |
|---|---:|---:|
| Clean | 1.2792 | 1.6083 |
| Dim (-25%) | 1.8839 | 1.6044 |
| Bright (+25%) | 2.0810 | 1.7040 |
| Warm cast | 2.0795 | 1.6229 |
| Cool cast | 1.7605 | 1.6112 |
| Gaussian blur | 1.2676 | 1.6179 |

All errors are in g/dL. Worst-case MAE across these six conditions decreased by approximately 18.1%, while clean-image error increased. The result is a robustness trade-off, not a universal accuracy improvement.

### Eye Conjunctival & Segmentation Pipelines

- **Eye V1 Random Forest**: Trained on manually segmented palpebral conjunctiva images from the **Eyes Defy Anemia (Kaggle)** dataset (217 patients: 173 development / 44 held-out test, 0 overlap; 100 trees, max depth 5, 23 colorimetry features). Held-out test: **MAE 1.388171 g/dL**, **RMSE 1.795412 g/dL**, **R² 0.445328**. Cross-country generalization yields negative R² (`-0.2031` Italy→India, `-0.3144` India→Italy) and cool-light sensitivity (`2.247154 g/dL` MAE).
- **U-Net V2 & V1 Segmentation**: 26-layer TensorFlow.js U-Net (`487,297` parameters, `256×256×3` RGB letterbox input, `0.5` mask threshold) trained on 83 train / 21 validation / 28 test images from **Eyes Defy Anemia (Kaggle)**. **U-Net V2** (best epoch `35`, preferred in browser with V1 fallback) adds training-only illumination/brightness/colour augmentation, eliminating all empty and small masks across Original, Dim, Bright, Warm, and Cool conditions:

| Condition | V1 Dice | V2 Dice | V1 Empty / Small | V2 Empty / Small |
|---|---:|---:|---:|---:|
| Original | 80.13% | 79.05% | 0 / 0 | 0 / 0 |
| Dim | 60.96% | 79.38% | 2 / 2 | 0 / 0 |
| Bright | 76.59% | 75.94% | 0 / 0 | 0 / 0 |
| Warm | 75.61% | 75.23% | 0 / 0 | 0 / 0 |
| Cool | 63.30% | 75.05% | 1 / 3 | 0 / 0 |

*Note: V2 slightly trades off Original-condition Dice (`79.05%` vs `80.13%`) in exchange for substantially stronger robustness under Dim (`79.38%` vs `60.96%`) and Cool (`75.05%` vs `63.30%`) lighting. Uncropped out-of-distribution personal eye photos still remain experimental and non-diagnostic (`clinical_validated = false`).*
- **End-to-End Eye Pipeline (U-Net V1 + Eye V1 RF)** on 28 held-out patients (`0` dev overlap):

| Pipeline | Samples | MAE (g/dL) | RMSE (g/dL) | R² |
|---|---:|---:|---:|---:|
| Original manual segmentation | 28 | 1.387408 | 1.816958 | 0.445554 |
| Resized manual segmentation | 28 | 1.337089 | 1.780321 | 0.467688 |
| Automatic U-Net segmentation | 28 | 1.302572 | 1.765853 | 0.476305 |

### End-to-End Eye Pipeline Simulated Lighting Robustness

| Simulated Condition | Mean Dice | Evaluated | Rejected | MAE (g/dL) | RMSE (g/dL) | R² |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.8013 | 28 | 0 | 1.3026 | 1.7659 | 0.4763 |
| Dim | 0.6096 | 26 | 2 | 1.6366 | 2.1154 | 0.2194 |
| Bright | 0.7659 | 28 | 0 | 1.3255 | 1.9181 | 0.3821 |
| Warm | 0.7561 | 28 | 0 | 1.6077 | 2.1007 | 0.2589 |
| Cool | 0.6330 | 25 | 3 | 2.2703 | 2.6975 | -0.3205 |

*Note: Cool and dim lighting significantly degrade both U-Net segmentation Dice and hemoglobin MAE (with rejected samples). Simulated lighting tests are not a substitute for real-world clinical validation.*

## Browser inference and verification

The V3 JSON contains the ordered feature names, preprocessing configuration, scaler means, scaler scales, learned coefficients and intercept. The browser uses the trained parameters rather than random or synthetic outputs.

Reported verification:

- Five pre-extracted Nail V3 reference vectors matched Python predictions within `6.88e-7`.
- Five Nail V4 Random Forest holdout vectors (`models/nail_v4_reference_parity.json`) matched Python predictions with `0.000e+0` max difference.
- Five Eye V1 feature vectors and all five full segmented PNG images (decoded via lossless pure-JS `decodePngRgba` matching 3-channel `cv2.imread()`) matched Python RF predictions with `0` difference.
- U-Net V1 (`487,297` parameters) matched Python parity outputs within `6.33e-8` max (`1.84e-11` mean) in Chrome.
- Computational parity confirms implementation consistency, **not** clinical accuracy. Personal uploads remain non-diagnostic (`clinical_validated = false`), and private eye parity images (`models/eye_image_parity/`) are excluded via `.gitignore`.

## Project structure

The following reflects the reported core files; exact layout may change during frontend polishing.

```text
404-Iron-Not-Found/
├── index.html
├── style.css
├── app.js
├── README.md
├── train_model.ipynb
├── train_model_v2.ipynb
├── train_model_v3.ipynb
├── train_nail_v4.ipynb
├── evaluation_report_v2.json
├── evaluation_report_v3.json
├── models/
│   ├── v3_weights.json
│   ├── reference_parity_check.json
│   ├── nail_v4_weights.json
│   ├── nail_v4_reference_parity.json
│   ├── evaluation_report_v4.json
│   ├── eye_export/
│   ├── unet_export/
│   └── unet_v2_export/
└── samples/
    ├── approved_samples.json
    ├── cc0_sample_low_2.jpg
    └── cc0_sample_normal_1.jpg
```

V2 weights are optional and were reported missing. Keep the V1 evaluation report and original training artifacts as research records. Do not commit the full dataset or unapproved personal images.

## Installation and deployment

### Run locally

Prerequisites: Git, Python 3 and a modern browser. Internet access may be needed for pretrained model assets.

```bash
git clone https://github.com/code-by-adi7/404-Iron-Not-Found.git
cd 404-Iron-Not-Found
python -m http.server 8080
```

Open `http://localhost:8080`. Use an HTTP server rather than opening the HTML directly, because the application fetches JSON and image assets.

### Reproduce training

Open the relevant notebook in Google Colab, inspect its dependency and dataset setup cells, and run the notebook in order. A GPU is useful for MobileNet experiments. Save the evaluation report, trained Joblib artifact and exported JSON before disconnecting. Colab runtime storage is temporary; keep persistent backups. Reproduction may depend on library versions, dataset availability and the exact split and random seeds recorded in the notebooks.

### Deploy to Vercel

Import the GitHub repository into Vercel as a static project. Select the repository root containing `index.html` and retain relative asset paths. Confirm that the deployed site can load the model JSON, evaluation reports and approved samples. Test image analysis, research sample inference, error states and mobile layout. No live deployment URL is asserted here.

## Limitations

- Not clinically validated; no personal medical predictions or diagnostic recommendations.
- Single dataset of 250 patients; no independent external clinical validation.
- Simulated lighting perturbations do not establish real-world camera robustness.
- Repeated internal evaluation is not equivalent to an untouched external test cohort.
- V3 sacrifices some clean-image performance for improved consistency under tested lighting changes.
- Fingernail-trained regression is not validated for conjunctival or other image types.
- Image-to-feature parity was tested on only two approved images; small numerical differences remain.
- Dataset diversity, camera generalization and subgroup performance require further investigation.
- Final frontend and deployment testing remain to be confirmed.

## Future scope

- Independent external research evaluation with appropriately governed datasets.
- More comprehensive camera and illumination robustness experiments.
- Patient-level uncertainty and subgroup error analysis.
- Expanded automated preprocessing parity and browser regression tests.
- Accessible, responsive interface and clearer research visualizations.
- Clinical collaboration and appropriate validation before considering any medical use.

## References and credits

- Yakimov et al., [research dataset](https://doi.org/10.6084/m9.figshare.25867432) and [supporting code](https://github.com/biophotonics-msu/photo-haemoglobin).
- [scikit-learn](https://scikit-learn.org/), [OpenCV](https://opencv.org/), [TensorFlow](https://www.tensorflow.org/), [TensorFlow.js](https://www.tensorflow.org/js), [XGBoost](https://xgboost.readthedocs.io/), [CLIP](https://github.com/openai/CLIP).
- Project repository: [code-by-adi7/404-Iron-Not-Found](https://github.com/code-by-adi7/404-Iron-Not-Found).

**Author:** Adithya (code-by-adi7)

Dataset licensing is distinct from application source-code licensing. Refer to the repository's license, if provided, for software reuse terms.

---

*404: Iron Not Found — an exploration of computer vision, colour science and supervised machine learning.*
