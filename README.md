# 404: Iron Not Found

**404: Iron Not Found** is a 100% on-device, browser-based AI web application for non-invasive anemia screening using photos of a **fingernail bed**, **eye sclera**, or **inner lower eyelid (conjunctiva)**. It runs entirely in the user's browser using TensorFlow.js and Transformers.js (CLIP) with zero backend servers, zero API keys, and zero tokens.

> **Medical Disclaimer:** This project is a research and educational prototype only. Results are AI estimates and must **not** be used for clinical diagnosis or medical decisions. Always consult a qualified healthcare professional for a blood test (CBC).

---

## Key Features

- **Multi-Model Image Validation & Auto-Detection**: Automatically identifies whether an uploaded photo is a **Nail Bed** or **Eye**, while rejecting cartoons/anime, whiteboards/paper, and unrelated objects.
- **Region Lock Protection**: Prevents scanning a nail photo as an eye (and vice versa).
- **Interactive ROI (Region of Interest) Box**: Drag and resize the focus box (mouse & touch) directly over the nail bed, sclera, or inner eyelid.
- **ROI Quality Check**: Real-time Laplacian sharpness (blur) and exposure (under/over-exposure) checks via TensorFlow.js.
- **Spatial Feature Activation Heatmap**: Toggleable canvas heatmap overlay visualizing red chromaticity, erythema index, and vascular edge energy over the ROI.
- **Auto-Detected Lighting & Skin Tone**: Automatically infers lighting (`Natural`, `Indoor`, `Flash`, `Low`) and skin tone (`Very Light` to `Dark`) when set to `✨ Auto-Detect`, with manual override support.
- **Trainable `tf.sequential` Neural Head**: Supports fine-tuning on labeled hemoglobin samples with `Dropout` and `L2` regularization, `indexeddb://` persistence, and JSON weight export/import.
- **Responsive Phone & PC UI**: Clean flat split-pane layout on desktop and stacked touch-friendly layout on mobile.

---

## AI Models Used

| Model | Package / Source | Purpose |
| :--- | :--- | :--- |
| **CLIP ViT-B/32** (`Xenova/clip-vit-base-patch32`, quantized) | `@xenova/transformers@2.17.2` | Primary zero-shot semantic classifier (Nail vs. Eye vs. Cartoon/Anime vs. Whiteboard vs. Other Objects) |
| **MobileNet v2** (`version: 2, alpha: 1.0`) | `@tensorflow-models/mobilenet@2.1.1` | Extracts 1280-d visual embeddings (`infer(roi, true)`) + fallback ImageNet classification |
| **Handpose** | `@tensorflow-models/handpose@0.0.7` | Detects 21 3D hand/finger landmarks to confirm nail/hand photos |
| **BlazeFace** | `@tensorflow-models/blazeface@0.0.7` | Detects face and eye landmarks to confirm eye photos |
| **COCO-SSD** (`lite_mobilenet_v2`) | `@tensorflow-models/coco-ssd@2.2.3` | Detects 80 everyday object classes to filter out non-medical photos |
| **Custom `tf.sequential` Head** | `@tensorflow/tfjs@4.22.0` | Trainable MLP (`Dense(128, relu, L2)` → `Dropout(0.3)` → `Dense(64, relu, L2)` → `Dropout(0.2)` → `Dense(5, linear)`) predicting Hb (g/dL) and 4-class WHO risk probabilities |

---

## System Flowchart

```mermaid
flowchart TD
    A["Page Load: Loading Screen"] --> B["Load TF.js Models (MobileNet v2, COCO-SSD, BlazeFace, Handpose)"]
    B --> C["Load CLIP ViT-B/32 in Background (No Tokens)"]
    C --> D["User Uploads or Captures Photo"]
    D --> E["Run AI Detection (CLIP + Handpose + BlazeFace + COCO-SSD + MobileNet)"]
    E --> F{"Valid Nail or Eye?"}
    F -- "No (Cartoon / Whiteboard / Object)" --> G["Show Error Banner & Block Analysis"]
    F -- "Yes (Nail or Eye)" --> H["Auto-Select & Lock Compatible Region"]
    H --> I["Adjust ROI Box & Check Quality (Blur / Exposure)"]
    I --> J["Extract ROI Features: 1280-d MobileNet Embedding + 10 Color Features + 13 Metadata Features"]
    J --> K{"Trained tf.sequential Model?"}
    K -- "Yes" --> L["Predict Hb & Risk Probabilities via tf.sequential"]
    K -- "No (Default)" --> M["Estimate Hb via Clinical Pallor Prior + Soft Risk Probabilities"]
    L --> N["Display Hb Gauge, Summary, Risk Breakdown & Optional Heatmap"]
    M --> N
```

---

## How It Works

1. **Initialization**: On startup, a loading screen displays model download progress and usage tips while TensorFlow.js loads `MobileNet v2`, `COCO-SSD`, `BlazeFace`, and `Handpose`. Any previously saved `tf.sequential` weights are restored from `indexeddb://hemoscan-model-v2`. `CLIP ViT-B/32` loads in the background via Transformers.js.
2. **Validation & Auto-Detection**: When a photo is uploaded, the vision models verify it is a real camera photo of a **nail bed** or **eye** (rejecting cartoons, anime, whiteboards, and random objects) and lock incompatible body-region options.
3. **ROI Feature Extraction**: The user-adjustable ROI box is cropped to an offscreen canvas. Inside `tf.tidy()` blocks (with explicit `.dispose()` on async tensor readbacks), the app extracts:
   - **1280-d MobileNet v2 embedding** (`infer(roiCanvas, true)`, L2-normalized)
   - **10 normalized color features** (RGB means, red/green chromaticity, R/G ratio, luminance, saturation, red-channel std, erythema index)
   - **13 metadata features** (one-hot region, lighting, and skin tone + normalized Fitzpatrick index)
4. **Prediction & Results**: Outputs an estimated Hemoglobin value (`5.0 – 18.0 g/dL`), WHO severity classification (`Normal`, `Mild`, `Moderate`, `Severe`), 4-class probability bars, a plain-English summary, and a copyable report.

---

## Tech Stack

- **Frontend**: HTML5, CSS3 (Responsive Swiss-Clinical layout), Vanilla JavaScript (ES2020+)
- **ML & Computer Vision**:
  - TensorFlow.js (`@tensorflow/tfjs@4.22.0`, WebGL backend)
  - Transformers.js (`@xenova/transformers@2.17.2`, ONNX Runtime Web / WASM)
- **Storage**: Browser `IndexedDB` (`indexeddb://hemoscan-model-v2`), `localStorage`, and JSON weight export/import
- **Fonts**: `Inter` and `JetBrains Mono` (Google Fonts)

---

## Dependencies

All ML libraries and fonts are loaded via CDN — **no `npm install` or build step is required**:

- `@tensorflow/tfjs@4.22.0`
- `@tensorflow-models/mobilenet@2.1.1`
- `@tensorflow-models/coco-ssd@2.2.3`
- `@tensorflow-models/blazeface@0.0.7`
- `@tensorflow-models/handpose@0.0.7`
- `@xenova/transformers@2.17.2` (dynamically imported in `app.js`)

---

## Installation & Setup Guide

### Prerequisites (Required Software)
- **Modern Web Browser**: Chrome, Edge, Firefox, or Safari (with WebGL enabled).
- **Internet Connection**: Required on first load to fetch CDN scripts and cache the AI models in the browser.
- **Local Static Web Server** (choose **one**):
  - **Python 3** (built-in `http.server`), **or**
  - **Node.js** (`npx serve`), **or**
  - **VS Code** with the **Live Server** extension.

> **Note:** Opening `index.html` directly via `file://` may block ES module dynamic imports (`@xenova/transformers`) due to browser CORS rules. Always serve the folder over `http://localhost`.

### Run Locally

1. **Clone or open the project folder**:
   ```bash
   cd d:\anemia-detect\anemia-detect
   ```

2. **Start a local HTTP server** (pick one option):
   - **Using Python 3**:
     ```bash
     python -m http.server 8080
     ```
   - **Using Node.js**:
     ```bash
     npx serve -l 8080 .
     ```
   - **Using VS Code Live Server**: Right-click `index.html` → **Open with Live Server**.

3. **Open in browser**:
   - On PC: Visit `http://localhost:8080`
   - On Phone (same Wi-Fi): Visit `http://<YOUR_PC_LOCAL_IP>:8080` (for camera capture on mobile over LAN, HTTPS or `localhost` via port-forwarding is recommended).

---

## Project Structure

```text
anemia-detect/
├── index.html   # App layout, CDN model scripts, loading screen, calibration modal
├── style.css    # Responsive Swiss-clinical styles (phone & PC)
├── app.js       # Multi-model AI detection, ROI, quality check, heatmap, tf.sequential training
└── README.md    # Documentation
```
