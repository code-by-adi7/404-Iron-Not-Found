/**
 * 404: Iron Not Found — Clean, Responsive TensorFlow.js Anemia Screening App
 * ===============================================================
 * - MobileNet v2 (alpha 1.0) semantic classification + 1280-d embeddings
 * - Automatic Nail vs Eye vs Non-Medical image detection
 * - User-adjustable ROI box (mouse & touch) + toggleable spatial heatmap
 * - ROI image quality check (Laplacian blur + exposure)
 * - Trainable tf.sequential model (Dense + L2 + Dropout)
 * - Persistence via indexeddb://hemoscan-model-v1 + JSON weight export/import
 * - Strict tf.tidy() & explicit .dispose() for zero WebGL memory leaks
 */

'use strict';

/* ── Constants ──────────────────────────────────────────────── */
const IDB_MODEL_URL    = 'indexeddb://hemoscan-model-v2';
const META_STORAGE_KEY = 'hemoscan-model-meta-v2';
const SOURCES = ['nail', 'sclera', 'conjunctiva'];
const LIGHTINGS = ['natural', 'indoor', 'flash', 'low'];
const SKIN_TONES = ['very-light', 'light', 'medium', 'olive', 'dark'];
const COLOR_DIM = 10;
const META_DIM = SOURCES.length + LIGHTINGS.length + SKIN_TONES.length + 1; // 13
const DEFAULT_ROI = { x: 0.175, y: 0.175, w: 0.65, h: 0.65 };
const MIN_ROI_SIZE = 0.12;
const CLINICAL_VALIDATED = false; // Personal medical predictions disabled until clinical validation is completed

/* ── DOM References ─────────────────────────────────────────── */
const uploadZone = document.getElementById('upload-zone');
const browseBtn = document.getElementById('browse-btn');
const fileInput = document.getElementById('file-input');
const cameraInput = document.getElementById('camera-input');
const uploadIdle = document.getElementById('upload-idle');
const uploadPreview = document.getElementById('upload-preview');
const previewStage = document.getElementById('preview-stage');
const previewImg = document.getElementById('preview-img');
const heatmapCanvas = document.getElementById('heatmap-canvas');
const roiBox = document.getElementById('roi-box');
const roiReadout = document.getElementById('roi-readout');
const resetRoiBtn = document.getElementById('reset-roi-btn');
const heatmapToggleBtn = document.getElementById('heatmap-toggle-btn');
const removeImgBtn = document.getElementById('remove-img-btn');

const detectBanner = document.getElementById('detect-banner');
const detectIcon = document.getElementById('detect-icon');
const detectTitle = document.getElementById('detect-title');
const detectDesc = document.getElementById('detect-desc');
const autoSourceHint = document.getElementById('auto-source-hint');

const qualityBar = document.getElementById('quality-bar');
const qualityBlurEl = document.getElementById('quality-blur');
const qualityExpEl = document.getElementById('quality-exposure');
const qualityColorEl = document.getElementById('quality-color');
const qualityTissueEl = document.getElementById('quality-tissue');
const demoNailBtn = document.getElementById('demo-nail-btn');

const analyzeBtn = document.getElementById('analyze-btn');
const analyzeLabel = document.getElementById('analyze-label');
const analyzeSpinner = document.getElementById('analyze-spinner');
const resultsSection = document.getElementById('results-section');
const hbValue = document.getElementById('hb-value');
const ringFill = document.getElementById('ring-fill');
const riskBadge = document.getElementById('risk-badge');
const hbSourceLabel = document.getElementById('hb-source-label');
const hbConfidence = document.getElementById('hb-confidence');
const scaleMarker = document.getElementById('scale-marker');
const imagingNotes = document.getElementById('imaging-notes');
const rescanBtn = document.getElementById('rescan-btn');
const shareBtn = document.getElementById('share-btn');
const toast = document.getElementById('toast');

const sourceRadios = document.querySelectorAll('input[name="source"]');
const lightingSelect = document.getElementById('lighting');
const skinToneSelect = document.getElementById('skin-tone');

const modelStatusBar = document.getElementById('model-status-bar');
const modelStatusTxt = document.getElementById('model-status-text');
const modelModePill = document.getElementById('model-mode-pill');
const mlPanelBadge = document.getElementById('ml-panel-badge');

/* Loading Screen & Result Summary */
const loadingScreen = document.getElementById('loading-screen');
const loadingModelStep = document.getElementById('loading-model-step');
const loadingProgFill = document.getElementById('loading-progress-fill');
const loadingPct = document.getElementById('loading-pct');
const loadingTipBadge = document.getElementById('loading-tip-badge');
const loadingTipText = document.getElementById('loading-tip-text');
const resultSummaryBox = document.getElementById('result-summary-box');
const resultSummaryText = document.getElementById('result-summary-text');
const hbRing = document.getElementById('hb-ring');
const hbScale = document.getElementById('hb-scale');
const riskProbsEl = document.getElementById('risk-probs');

/* Research Evaluation Dashboard */
const loadV3WeightsBtn = document.getElementById('load-v3-weights-btn');
const v3WeightsInput = document.getElementById('v3-weights-input');
const loadV2WeightsBtn = document.getElementById('load-v2-weights-btn');
const v2WeightsInput = document.getElementById('v2-weights-input');
const loadEvalBtn = document.getElementById('load-eval-btn');
const evalFileInput = document.getElementById('eval-file-input');
const loadTfjsBtn = document.getElementById('load-tfjs-btn');
const tfjsFilesInput = document.getElementById('tfjs-files-input');
const evalStatusEl = document.getElementById('eval-status');
const evalMaeEl = document.getElementById('eval-mae');
const evalRmseEl = document.getElementById('eval-rmse');
const evalR2El = document.getElementById('eval-r2');
const evalBaseMaeEl = document.getElementById('eval-base-mae');
const evalSplitsEl = document.getElementById('eval-splits');
const robustnessChartCanvas = document.getElementById('robustness-chart-canvas');
const modelCompTbody = document.getElementById('model-comp-tbody');

/* AI Studio Modal */
const mlModal = document.getElementById('ml-modal');
const openMlModalBtn = document.getElementById('open-ml-modal-btn');
const closeMlModalBtn = document.getElementById('close-ml-modal-btn');
const labelHbInput = document.getElementById('label-hb-input');
const addSampleBtn = document.getElementById('add-sample-btn');
const sampleCountBadge = document.getElementById('sample-count-badge');
const trainModelBtn = document.getElementById('train-model-btn');
const pretrainBtn = document.getElementById('pretrain-btn');
const resetModelBtn = document.getElementById('reset-model-btn');
const trainProgressWrap = document.getElementById('train-progress-wrap');
const trainProgressFill = document.getElementById('train-progress-fill');
const trainStatusText = document.getElementById('train-status-text');
const saveIdbBtn = document.getElementById('save-idb-btn');
const loadIdbBtn = document.getElementById('load-idb-btn');
const exportJsonBtn = document.getElementById('export-json-btn');
const importJsonBtn = document.getElementById('import-json-btn');
const importWeightsIn = document.getElementById('import-weights-input');

/* ── Application State ──────────────────────────────────────── */
let hasImage = false;
let imageValidated = false;
let lastResult = null;
let lastQuality = null;
let lastDetection = null;
let heatmapEnabled = false;

let roi = { ...DEFAULT_ROI };
let roiDebounceId = null;
let heatmapRafId = null;

let mobilenetModel = null;
let cocoSsdModel = null;
let blazefaceModel = null;
let handposeModel = null;
let clipClassifier = null;
let embeddingDim = 1280;
let sequentialModel = null;
let modelReady = false;
let isModelTrained = false;
let isTraining = false;
let trainedSamplesCount = 0;
const trainingSamples = [];

/* ═══════════════════════════════════════════════════════════════
   1. TensorFlow.js & Multi-Model AI Initialization
   ═══════════════════════════════════════════════════════════════ */
const LOADING_TIPS = [
  { badge: '💡 Photo Tip', text: 'Take your photo in bright natural daylight without camera flash for the most accurate color reading.' },
  { badge: '🧠 How It Works', text: '404: Iron Not Found runs 4 TensorFlow.js neural networks locally to verify your nail or eye and measure hemoglobin pallor.' },
  { badge: '🔒 100% Private', text: 'Your photos never leave your phone or computer — all AI analysis happens right inside your browser.' },
  { badge: '🎯 Focus Box Tip', text: 'After uploading, drag the teal focus box directly over your pink nail bed or inner lower eyelid.' },
  { badge: '📊 Reading Results', text: 'Normal hemoglobin is typically ≥ 12.0 g/dL. Lower values indicate mild, moderate, or severe pallor.' },
];

async function initModels() {
  setModelStatus('loading', 'Loading AI models…');

  let tipIdx = 0;
  const tipTimer = setInterval(() => {
    tipIdx = (tipIdx + 1) % LOADING_TIPS.length;
    const tip = LOADING_TIPS[tipIdx];
    if (loadingTipBadge) loadingTipBadge.textContent = tip.badge;
    if (loadingTipText) loadingTipText.textContent = tip.text;
  }, 3000);

  let completed = 0;
  const totalSteps = 4;
  function markStepDone(label, chkId) {
    completed++;
    const pct = Math.round((completed / totalSteps) * 90);
    if (loadingProgFill) loadingProgFill.style.width = `${pct}%`;
    if (loadingPct) loadingPct.textContent = `${pct}%`;
    if (loadingModelStep) loadingModelStep.textContent = label;
    const el = chkId ? document.getElementById(chkId) : null;
    if (el) {
      el.classList.add('is-done');
      el.textContent = el.textContent.replace('○', '✓');
    }
  }

  const results = await Promise.allSettled([
    mobilenet.load({ version: 2, alpha: 1.0 }).then(m => { markStepDone('Loaded MobileNet v2…', 'chk-mn'); return m; }),
    (typeof cocoSsd !== 'undefined' ? cocoSsd.load({ base: 'lite_mobilenet_v2' }) : Promise.reject('no cocoSsd')).then(m => { markStepDone('Loaded Object Detector…', 'chk-coco'); return m; }),
    (typeof blazeface !== 'undefined' ? blazeface.load() : Promise.reject('no blazeface')).then(m => { markStepDone('Loaded Eye/Face Detector…', 'chk-face'); return m; }),
    (typeof handpose !== 'undefined' ? handpose.load() : Promise.reject('no handpose')).then(m => { markStepDone('Loaded Hand/Nail Detector…', 'chk-hand'); return m; }),
  ]);

  if (results[0].status === 'fulfilled') {
    mobilenetModel = results[0].value;
    try {
      const probedDim = tf.tidy(() => {
        const dummy = tf.zeros([1, 224, 224, 3]);
        return mobilenetModel.infer(dummy, true).shape[1];
      });
      if (probedDim && probedDim > 0) embeddingDim = probedDim;
    } catch { }
  } else {
    console.warn('MobileNet load failed:', results[0].reason);
  }

  if (results[1].status === 'fulfilled') cocoSsdModel = results[1].value;
  if (results[2].status === 'fulfilled') blazefaceModel = results[2].value;
  if (results[3].status === 'fulfilled') handposeModel = results[3].value;

  const totalDim = embeddingDim + COLOR_DIM + META_DIM;
  const loaded = await tryLoadFromIndexedDB(totalDim);
  if (!loaded) {
    sequentialModel = buildSequentialModel(totalDim);
    isModelTrained = false;
    trainedSamplesCount = 0;
  }

  modelReady = true;
  enableMLControls();
  updateModelModeUI();
  updateAnalyzeBtn();

  const activeDetectors = [mobilenetModel && 'MobileNet', cocoSsdModel && 'COCO-SSD', blazefaceModel && 'BlazeFace', handposeModel && 'Handpose'].filter(Boolean);
  setModelStatus(activeDetectors.length > 0 ? 'ready' : 'error', activeDetectors.length > 0 ? `AI Ready (${activeDetectors.length} models)` : 'Models Offline');

  if (loadingProgFill) loadingProgFill.style.width = '100%';
  if (loadingPct) loadingPct.textContent = '100%';
  if (loadingModelStep) loadingModelStep.textContent = 'All AI models ready!';
  clearInterval(tipTimer);

  setTimeout(() => {
    if (loadingScreen) loadingScreen.classList.add('is-hidden');
  }, 350);

  // Load powerful zero-shot CLIP Vision model in background (free CDN, zero API keys/tokens)
  loadClipVisionModel();
}

async function loadClipVisionModel() {
  try {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
    env.allowLocalModels = false;
    clipClassifier = await pipeline('zero-shot-image-classification', 'Xenova/clip-vit-base-patch32', {
      quantized: true,
    });
    setModelStatus('ready', 'AI Ready + CLIP');
  } catch (err) {
    console.warn('CLIP background load skipped/failed:', err);
  }
}

function buildSequentialModel(inputDim) {
  const model = tf.sequential();
  model.add(tf.layers.dense({
    inputShape: [inputDim],
    units: 128,
    activation: 'relu',
    kernelInitializer: 'heNormal',
    kernelRegularizer: tf.regularizers.l2({ l2: 1e-3 }),
  }));
  model.add(tf.layers.dropout({ rate: 0.3 }));
  model.add(tf.layers.dense({
    units: 64,
    activation: 'relu',
    kernelInitializer: 'heNormal',
    kernelRegularizer: tf.regularizers.l2({ l2: 1e-3 }),
  }));
  model.add(tf.layers.dropout({ rate: 0.2 }));
  model.add(tf.layers.dense({
    units: 5,
    activation: 'linear',
    kernelRegularizer: tf.regularizers.l2({ l2: 1e-4 }),
  }));

  compileSequentialModel(model);
  return model;
}

function compileSequentialModel(model) {
  model.compile({
    optimizer: tf.train.adam(0.002),
    loss: combinedHbRiskLoss,
  });
}

function combinedHbRiskLoss(yTrue, yPred) {
  return tf.tidy(() => {
    const hbTrue = yTrue.slice([0, 0], [-1, 1]);
    const hbPred = tf.sigmoid(yPred.slice([0, 0], [-1, 1]));
    const hbLoss = tf.losses.meanSquaredError(hbTrue, hbPred);

    const riskTrue = yTrue.slice([0, 1], [-1, 4]);
    const riskPred = yPred.slice([0, 1], [-1, 4]);
    const riskLoss = tf.losses.softmaxCrossEntropy(riskTrue, riskPred);

    return hbLoss.add(riskLoss.mul(0.35));
  });
}

function setModelStatus(state, text) {
  modelStatusTxt.textContent = text;
  modelStatusBar.dataset.state = state;
}

function updateModelModeUI() {
  if (isModelTrained) {
    const label = `Trained (${trainedSamplesCount})`;
    modelModePill.textContent = label;
    modelModePill.classList.add('is-trained');
    mlPanelBadge.textContent = `Trained (${trainedSamplesCount} samples)`;
  } else {
    modelModePill.textContent = 'Prior';
    modelModePill.classList.remove('is-trained');
    mlPanelBadge.textContent = 'Prior Mode';
  }
}

function enableMLControls() {
  pretrainBtn.disabled = false;
  resetModelBtn.disabled = false;
  saveIdbBtn.disabled = false;
  loadIdbBtn.disabled = false;
  exportJsonBtn.disabled = false;
  importJsonBtn.disabled = false;
  updateTrainingButtons();
}

function updateTrainingButtons() {
  addSampleBtn.disabled = !(hasImage && modelReady && !isTraining);
  trainModelBtn.disabled = !(trainingSamples.length > 0 && modelReady && !isTraining);
  sampleCountBadge.textContent = `${trainingSamples.length} sample${trainingSamples.length === 1 ? '' : 's'}`;
}

initModels();

/* ── AI Studio Modal Controls ───────────────────────────────── */
openMlModalBtn.addEventListener('click', () => mlModal.classList.remove('hidden'));
closeMlModalBtn.addEventListener('click', () => mlModal.classList.add('hidden'));
mlModal.addEventListener('click', (e) => {
  if (e.target === mlModal) mlModal.classList.add('hidden');
});

/* ═══════════════════════════════════════════════════════════════
   2. Upload, Preview & Interactive ROI Box
   ═══════════════════════════════════════════════════════════════ */
browseBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});

if (demoNailBtn) {
  demoNailBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    loadSampleImageUrl('./nail.webp', 'Approved Nail Research Sample');
  });
}

function loadSampleImageUrl(url, label) {
  previewImg.onload = async () => {
    roi = { ...DEFAULT_ROI };
    applyRoiBoxStyles();
    qualityBar.classList.remove('hidden');
    detectBanner.classList.remove('hidden');
    detectBanner.classList.remove('is-valid', 'is-invalid');
    detectIcon.textContent = '🧪';
    detectTitle.textContent = `Loading ${label}…`;
    detectDesc.textContent = 'Running multi-model validation & quality checks.';
    await evaluateImageAndQuality(true);
    if (heatmapEnabled) scheduleHeatmapRender();
    updateTrainingButtons();
  };
  previewImg.src = url;
  uploadIdle.classList.add('hidden');
  uploadPreview.classList.remove('hidden');
  hasImage = true;
  imageValidated = false;
  updateAnalyzeBtn();
}

uploadZone.addEventListener('click', (e) => {
  if (hasImage) return;
  if (e.target.closest('.upload-camera-btn') || e.target.closest('#browse-btn') || e.target.closest('#demo-nail-btn')) return;
  fileInput.click();
});

uploadZone.addEventListener('keydown', (e) => {
  if (hasImage) return;
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});

fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));
cameraInput.addEventListener('change', () => handleFile(cameraInput.files[0]));

uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => { uploadZone.classList.remove('drag-over'); });
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) { showToast('⚠️ Please upload an image file.'); return; }
  if (file.size > 10 * 1024 * 1024) { showToast('⚠️ File too large (max 10 MB).'); return; }

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.onload = async () => {
      roi = { ...DEFAULT_ROI };
      applyRoiBoxStyles();
      qualityBar.classList.remove('hidden');
      detectBanner.classList.remove('hidden');
      detectBanner.classList.remove('is-valid', 'is-invalid');
      detectIcon.textContent = '🔍';
      detectTitle.textContent = 'Running AI detection…';
      detectDesc.textContent = 'Checking with Handpose, BlazeFace, COCO-SSD & MobileNet.';
      await evaluateImageAndQuality(true);
      if (heatmapEnabled) scheduleHeatmapRender();
      updateTrainingButtons();
    };
    previewImg.src = e.target.result;
    uploadIdle.classList.add('hidden');
    uploadPreview.classList.remove('hidden');
    hasImage = true;
    imageValidated = false;
    updateAnalyzeBtn();
  };
  reader.readAsDataURL(file);
}

removeImgBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  clearCurrentImage();
});

function clearCurrentImage() {
  previewImg.src = '';
  uploadIdle.classList.remove('hidden');
  uploadPreview.classList.add('hidden');
  qualityBar.classList.add('hidden');
  detectBanner.classList.add('hidden');
  heatmapCanvas.classList.add('hidden');
  heatmapEnabled = false;
  heatmapToggleBtn.setAttribute('aria-pressed', 'false');
  heatmapToggleBtn.textContent = '🔥 Heatmap';
  hasImage = false;
  imageValidated = false;
  lastQuality = null;
  lastDetection = null;
  fileInput.value = '';
  cameraInput.value = '';
  autoSourceHint.textContent = 'Auto-detected from photo';
  updateSourceLock(null);
  updateAnalyzeBtn();
  updateTrainingButtons();
}

/* ── ROI Box Pointer Drag & Resize ──────────────────────────── */
let roiDragState = null;

roiBox.addEventListener('pointerdown', (e) => {
  if (!hasImage) return;
  e.preventDefault();
  e.stopPropagation();

  const handle = e.target.dataset.handle || 'move';
  const rect = previewStage.getBoundingClientRect();
  if (!rect.width || !rect.height) return;

  roiDragState = {
    handle,
    startX: e.clientX,
    startY: e.clientY,
    stageW: rect.width,
    stageH: rect.height,
    startRoi: { ...roi },
  };
  roiBox.setPointerCapture(e.pointerId);
});

roiBox.addEventListener('pointermove', (e) => {
  if (!roiDragState) return;
  const dx = (e.clientX - roiDragState.startX) / roiDragState.stageW;
  const dy = (e.clientY - roiDragState.startY) / roiDragState.stageH;
  const s = roiDragState.startRoi;
  let { x, y, w, h } = s;

  if (roiDragState.handle === 'move') {
    x = clamp(s.x + dx, 0, 1 - s.w);
    y = clamp(s.y + dy, 0, 1 - s.h);
  } else {
    if (roiDragState.handle.includes('e')) w = clamp(s.w + dx, MIN_ROI_SIZE, 1 - s.x);
    if (roiDragState.handle.includes('s')) h = clamp(s.h + dy, MIN_ROI_SIZE, 1 - s.y);
    if (roiDragState.handle.includes('w')) {
      const newX = clamp(s.x + dx, 0, s.x + s.w - MIN_ROI_SIZE);
      w = s.x + s.w - newX;
      x = newX;
    }
    if (roiDragState.handle.includes('n')) {
      const newY = clamp(s.y + dy, 0, s.y + s.h - MIN_ROI_SIZE);
      h = s.y + s.h - newY;
      y = newY;
    }
  }

  roi = { x, y, w, h };
  applyRoiBoxStyles();
  if (heatmapEnabled) scheduleHeatmapRender();

  clearTimeout(roiDebounceId);
  roiDebounceId = setTimeout(() => {
    evaluateRoiQualityOnly();
  }, 150);
});

function endRoiDrag(e) {
  if (!roiDragState) return;
  try { roiBox.releasePointerCapture(e.pointerId); } catch { }
  roiDragState = null;
  clearTimeout(roiDebounceId);
  evaluateRoiQualityOnly();
  if (heatmapEnabled) scheduleHeatmapRender();
}

roiBox.addEventListener('pointerup', endRoiDrag);
roiBox.addEventListener('pointercancel', endRoiDrag);

resetRoiBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  roi = { ...DEFAULT_ROI };
  applyRoiBoxStyles();
  evaluateRoiQualityOnly();
  if (heatmapEnabled) scheduleHeatmapRender();
});

function applyRoiBoxStyles() {
  roiBox.style.left = `${(roi.x * 100).toFixed(2)}%`;
  roiBox.style.top = `${(roi.y * 100).toFixed(2)}%`;
  roiBox.style.width = `${(roi.w * 100).toFixed(2)}%`;
  roiBox.style.height = `${(roi.h * 100).toFixed(2)}%`;
  roiReadout.textContent = `Focus Area: ${Math.round(roi.w * 100)}% × ${Math.round(roi.h * 100)}%`;
}

function getRoiCanvas(targetMaxDim = 224) {
  const natW = previewImg.naturalWidth || previewImg.width;
  const natH = previewImg.naturalHeight || previewImg.height;
  const sx = Math.max(0, Math.floor(roi.x * natW));
  const sy = Math.max(0, Math.floor(roi.y * natH));
  const sw = Math.max(8, Math.floor(roi.w * natW));
  const sh = Math.max(8, Math.floor(roi.h * natH));

  const scale = Math.min(1, targetMaxDim / Math.max(sw, sh));
  const dw = Math.max(16, Math.round(sw * scale));
  const dh = Math.max(16, Math.round(sh * scale));

  const canvas = document.createElement('canvas');
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(previewImg, sx, sy, sw, sh, 0, 0, dw, dh);
  return canvas;
}

sourceRadios.forEach(r => {
  const label = r.closest('.source-btn');
  if (label) {
    label.addEventListener('click', (e) => {
      if (r.disabled) {
        e.preventDefault();
        if (lastDetection?.type === 'nail') {
          showToast('🚫 Uploaded photo is a Nail Bed — cannot scan as Eye.');
        } else if (lastDetection?.type === 'eye') {
          showToast('🚫 Uploaded photo is an Eye — cannot scan as Nail Bed.');
        }
      }
    });
  }

  r.addEventListener('change', () => {
    if (lastDetection?.valid) {
      if (lastDetection.type === 'nail' && r.value !== 'nail') {
        setSelectedSource('nail');
        showToast('🚫 Uploaded photo is a Nail Bed — cannot scan as Eye.');
      } else if (lastDetection.type === 'eye' && r.value === 'nail') {
        setSelectedSource('sclera');
        showToast('🚫 Uploaded photo is an Eye — cannot scan as Nail Bed.');
      }
    }
    updateAnalyzeBtn();
  });
});

function updateSourceLock(detection) {
  for (const r of sourceRadios) {
    const label = r.closest('.source-btn');
    let shouldDisable = false;

    if (detection && detection.valid) {
      if (detection.type === 'nail' && r.value !== 'nail') {
        shouldDisable = true;
      } else if (detection.type === 'eye' && r.value === 'nail') {
        shouldDisable = true;
      }
    }

    r.disabled = shouldDisable;
    if (label) {
      label.classList.toggle('is-disabled', shouldDisable);
      label.setAttribute('aria-disabled', String(shouldDisable));
    }
  }
}

function getSelectedSource() {
  for (const r of sourceRadios) { if (r.checked) return r.value; }
  return null;
}

function setSelectedSource(val) {
  for (const r of sourceRadios) {
    r.checked = (r.value === val);
  }
}

function updateAnalyzeBtn() {
  const src = getSelectedSource();
  const mismatch =
    (lastDetection?.valid && lastDetection.type === 'nail' && src !== 'nail') ||
    (lastDetection?.valid && lastDetection.type === 'eye' && src === 'nail');
  const ready = hasImage && imageValidated && modelReady && !isTraining && src !== null && !mismatch;
  analyzeBtn.disabled = !ready;
}

/* ═══════════════════════════════════════════════════════════════
   3. Multi-Model AI Detection (Handpose + BlazeFace + COCO-SSD + MobileNet)
   ═══════════════════════════════════════════════════════════════ */
const NAIL_ALLOWLIST = [
  'nail', 'fingernail', 'hand', 'finger', 'thumb', 'palm', 'band aid',
  'manicure', 'ring', 'thimble', 'knuckle', 'wrist', 'lotion'
];

const EYE_ALLOWLIST = [
  'sunglass', 'glasses', 'eyeglass', 'goggle', 'loupe', 'face powder', 'lipstick'
];

const CARTOON_TERMS = [
  'comic book', 'book jacket', 'web site', 'jigsaw puzzle', 'toy', 'doll',
  'teddy', 'wig', 'mask', 'ski mask', 'kimono', 'poster', 'menu', 'balloon',
  'envelope', 'carton', 'vestment', 'rubber eraser'
];

async function detectCartoonOrIllustration(imgEl, mnPreds) {
  // 1. MobileNet semantic check for illustration/cartoon/doll/comic classes
  for (const p of (mnPreds || [])) {
    const lbl = (p.className || '').toLowerCase();
    if (p.probability >= 0.08 && CARTOON_TERMS.some(t => lbl.includes(t))) {
      return { isCartoon: true, reason: `looks like ${p.className.split(',')[0]}` };
    }
  }

  // 2. TensorFlow.js cel-shading / flat-fill / digital-art detector
  let statsTensor = null;
  try {
    statsTensor = tf.tidy(() => {
      const SIZE = 128;
      const img = tf.image.resizeBilinear(tf.browser.fromPixels(imgEl).toFloat(), [SIZE, SIZE]);

      // Horizontal & vertical neighbor RGB L1 difference
      const dx = img.slice([0, 1, 0], [SIZE, SIZE - 1, 3]).sub(img.slice([0, 0, 0], [SIZE, SIZE - 1, 3])).abs().sum(2);
      const dy = img.slice([1, 0, 0], [SIZE - 1, SIZE, 3]).sub(img.slice([0, 0, 0], [SIZE - 1, SIZE, 3])).abs().sum(2);

      // Digital cel-shaded / flat fills have near-zero neighbor difference (< 2.5 across RGB)
      const flatX = dx.less(2.5).toFloat().mean();
      const flatY = dy.less(2.5).toFloat().mean();
      const flatFrac = flatX.add(flatY).mul(0.5);

      // High-saturation vivid colors (anime hair/eyes/clothes)
      const maxC = img.max(2);
      const minC = img.min(2);
      const sat = maxC.sub(minC).div(maxC.add(1e-5));
      const highSatFrac = sat.greater(0.52).toFloat().mean();

      // Pure black ink outlines (R,G,B < 22)
      const inkFrac = maxC.less(22).toFloat().mean();

      return tf.stack([flatFrac, highSatFrac, inkFrac]);
    });

    const [flatFrac, highSatFrac, inkFrac] = await statsTensor.data();

    // Cel-shaded / digital illustration signature
    if (flatFrac > 0.34 || (flatFrac > 0.22 && (highSatFrac > 0.22 || inkFrac > 0.08))) {
      return {
        isCartoon: true,
        reason: 'flat digital/cel-shaded colors detected',
      };
    }

    return { isCartoon: false };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

async function evaluateRoiQualityOnly() {
  if (!hasImage || !previewImg.naturalWidth) return;
  const roiCanvas = getRoiCanvas(160);
  const quality = await computeImageQuality(roiCanvas);
  lastQuality = quality;
  setQualityItem(qualityBlurEl, quality.blurState, `Sharpness: ${quality.blurLabel}`);
  setQualityItem(qualityExpEl, quality.exposureState, `Brightness: ${quality.exposureLabel}`);
  if (qualityColorEl) setQualityItem(qualityColorEl, quality.colorState, `Color Cast: ${quality.colorLabel}`);
}

async function evaluateImageAndQuality(autoSelectSource = false) {
  if (!hasImage || !previewImg.naturalWidth) return;

  const roiCanvas = getRoiCanvas(160);
  const [quality, detection] = await Promise.all([
    computeImageQuality(roiCanvas),
    detectNailOrEyeWithModels(previewImg),
  ]);

  lastQuality = quality;
  lastDetection = detection;
  imageValidated = detection.valid;

  setQualityItem(qualityBlurEl, quality.blurState, `Sharpness: ${quality.blurLabel}`);
  setQualityItem(qualityExpEl, quality.exposureState, `Brightness: ${quality.exposureLabel}`);
  if (qualityColorEl) setQualityItem(qualityColorEl, quality.colorState, `Color Cast: ${quality.colorLabel}`);
  setQualityItem(
    qualityTissueEl,
    detection.valid ? 'good' : 'bad',
    detection.valid ? `AI: ${detection.shortLabel}` : 'Not Nail / Eye'
  );

  renderDetectBanner(detection);
  updateSourceLock(detection);

  if (detection.valid && autoSelectSource) {
    if (detection.type === 'nail') {
      setSelectedSource('nail');
      autoSourceHint.textContent = `AI detected: Nail Bed (${detection.modelSource})`;
    } else if (detection.type === 'eye') {
      const current = getSelectedSource();
      if (current !== 'conjunctiva') setSelectedSource('sclera');
      autoSourceHint.textContent = `AI detected: Eye (${detection.modelSource})`;
    }
  } else if (!detection.valid) {
    autoSourceHint.textContent = 'Upload a valid nail or eye photo';
  }

  updateAnalyzeBtn();
}

const CLIP_LABELS = [
  'a real photograph of a human fingernail or finger',
  'a real photograph of a human eye, sclera, or inner eyelid',
  'a cartoon, anime, or digital illustration',
  'a whiteboard, paper, or text document',
  'a photo of an everyday object, animal, food, or scenery',
];

async function detectNailOrEyeWithModels(imgEl) {
  // 0. If CLIP zero-shot ViT is loaded, use it for high-accuracy semantic understanding (zero tokens)
  if (clipClassifier && imgEl.src) {
    try {
      const clipOut = await clipClassifier(imgEl.src, CLIP_LABELS);
      if (Array.isArray(clipOut) && clipOut.length > 0) {
        const top = clipOut[0];
        if (top.label === CLIP_LABELS[2] && top.score >= 0.30) {
          return {
            valid: false,
            type: 'invalid',
            shortLabel: 'Cartoon / Anime',
            title: 'Cartoon or Illustration Detected',
            desc: `CLIP AI (${Math.round(top.score * 100)}%) identified a cartoon/anime/illustration. Please upload a real camera photo.`,
          };
        }
        if ((top.label === CLIP_LABELS[3] || top.label === CLIP_LABELS[4]) && top.score >= 0.30) {
          return {
            valid: false,
            type: 'invalid',
            shortLabel: 'Other Image',
            title: 'Not a Nail or Eye Photo',
            desc: `CLIP AI (${Math.round(top.score * 100)}%) detected a non-medical image (${top.label.replace('a ', '')}). Please upload a nail or eye photo.`,
          };
        }
        if (top.label === CLIP_LABELS[0] && top.score >= 0.32) {
          return {
            valid: true,
            type: 'nail',
            shortLabel: 'Nail / Hand',
            modelSource: `CLIP ViT ${Math.round(top.score * 100)}%`,
            title: 'Nail / Hand Detected',
            desc: `Verified by CLIP Vision AI (${Math.round(top.score * 100)}%). Drag the ROI box over the fingernail bed.`,
          };
        }
        if (top.label === CLIP_LABELS[1] && top.score >= 0.32) {
          return {
            valid: true,
            type: 'eye',
            shortLabel: 'Eye',
            modelSource: `CLIP ViT ${Math.round(top.score * 100)}%`,
            title: 'Eye Region Detected',
            desc: `Verified by CLIP Vision AI (${Math.round(top.score * 100)}%). Position the ROI box over the sclera or inner lower eyelid.`,
          };
        }
      }
    } catch (err) {
      console.warn('CLIP inference fallback to TF.js models:', err);
    }
  }

  // Run all loaded TensorFlow.js vision models in parallel
  const [cocoPreds, facePreds, handPreds, mnPreds] = await Promise.all([
    cocoSsdModel ? cocoSsdModel.detect(imgEl).catch(() => []) : Promise.resolve([]),
    blazefaceModel ? blazefaceModel.estimateFaces(imgEl, false).catch(() => []) : Promise.resolve([]),
    handposeModel ? handposeModel.estimateHands(imgEl).catch(() => []) : Promise.resolve([]),
    mobilenetModel ? mobilenetModel.classify(imgEl, 5).catch(() => []) : Promise.resolve([]),
  ]);

  // 0. Reject cartoon, anime, or digital illustration images
  const cartoonCheck = await detectCartoonOrIllustration(imgEl, mnPreds);
  if (cartoonCheck.isCartoon) {
    return {
      valid: false,
      type: 'invalid',
      shortLabel: 'Cartoon / Anime',
      title: 'Cartoon or Illustration Detected',
      desc: `This appears to be a cartoon/anime/digital image (${cartoonCheck.reason}). Please upload a real camera photo of a fingernail bed or eye.`,
    };
  }

  // 1. Check Handpose (real 21-keypoint hand/finger landmark model)
  const handConf = handPreds.length > 0 ? (handPreds[0].handInViewConfidence ?? 1) : 0;
  const hasHandModel = handConf >= 0.65;

  // 2. Check BlazeFace (real face & eye landmark model)
  let faceConf = 0;
  if (facePreds.length > 0) {
    const p = facePreds[0].probability;
    faceConf = Array.isArray(p) ? p[0] : (p ?? 0);
  }
  const hasFaceModel = faceConf >= 0.70;

  // 3. Check COCO-SSD for non-person objects (bottle, cup, laptop, phone, dog, book, etc.)
  const nonPersonObjects = (cocoPreds || [])
    .filter(o => o.class !== 'person' && o.score >= 0.35)
    .sort((a, b) => b.score - a.score);

  if (nonPersonObjects.length > 0 && !hasHandModel && !hasFaceModel) {
    const topObj = nonPersonObjects[0];
    return {
      valid: false,
      type: 'invalid',
      shortLabel: topObj.class,
      title: 'Not a Nail or Eye Photo',
      desc: `AI detected "${topObj.class}" (${Math.round(topObj.score * 100)}%). Please upload a photo of a fingernail bed or eye.`,
    };
  }

  // 4. Check MobileNet v2 allowlist (for macro close-ups where full hand/face isn't visible)
  let mnNailScore = 0;
  let mnEyeScore = 0;
  for (const p of (mnPreds || [])) {
    const lbl = (p.className || '').toLowerCase();
    if (NAIL_ALLOWLIST.some(t => lbl.includes(t))) mnNailScore += p.probability;
    if (EYE_ALLOWLIST.some(t => lbl.includes(t))) mnEyeScore += p.probability;
  }

  // 5. Decide Nail vs Eye vs Invalid strictly from ML model outputs
  const totalNailScore = (hasHandModel ? handConf * 1.5 : 0) + mnNailScore;
  const totalEyeScore = (hasFaceModel ? faceConf * 1.5 : 0) + mnEyeScore;

  if (hasHandModel || (mnNailScore >= 0.10 && totalNailScore >= totalEyeScore)) {
    const src = hasHandModel ? `Handpose ${Math.round(handConf * 100)}%` : 'MobileNet';
    return {
      valid: true,
      type: 'nail',
      shortLabel: 'Nail / Hand',
      modelSource: src,
      title: 'Nail / Hand Detected',
      desc: `Verified by ${src}. Drag the ROI box over the fingernail bed.`,
    };
  }

  if (hasFaceModel || mnEyeScore >= 0.10) {
    const src = hasFaceModel ? `BlazeFace ${Math.round(faceConf * 100)}%` : 'MobileNet';
    return {
      valid: true,
      type: 'eye',
      shortLabel: 'Eye / Face',
      modelSource: src,
      title: 'Eye Region Detected',
      desc: `Verified by ${src}. Position the ROI box over the sclera or inner lower eyelid.`,
    };
  }

  // 6. Reject anything not confirmed by Handpose, BlazeFace, or MobileNet allowlist
  const topGuess = nonPersonObjects[0]?.class
    || (mnPreds[0]?.className ? mnPreds[0].className.split(',')[0] : 'unrecognized object');

  return {
    valid: false,
    type: 'invalid',
    shortLabel: 'Other',
    title: 'Not a Nail or Eye Photo',
    desc: `AI saw "${topGuess}" instead of a hand/nail or eye. Please upload a clear photo of your fingernail or eye.`,
  };
}

function renderDetectBanner(det) {
  detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
  detectBanner.classList.add(det.valid ? 'is-valid' : 'is-invalid');
  detectIcon.textContent = det.valid ? (det.type === 'eye' ? '👁️' : '💅') : '🚫';
  detectTitle.textContent = det.title;
  detectDesc.textContent = det.desc;
  if (!det.valid) {
    showToast('🚫 Please upload a fingernail or eye photo.');
  }
}

async function computeImageQuality(canvas) {
  let statsTensor = null;
  try {
    statsTensor = tf.tidy(() => {
      const img = tf.browser.fromPixels(canvas).toFloat();
      const r = img.slice([0, 0, 0], [-1, -1, 1]);
      const g = img.slice([0, 0, 1], [-1, -1, 1]);
      const b = img.slice([0, 0, 2], [-1, -1, 1]);
      const gray = r.mul(0.299).add(g.mul(0.587)).add(b.mul(0.114));

      const meanLum = gray.mean();
      const darkFrac = gray.less(30).toFloat().mean();
      const clipFrac = gray.greater(245).toFloat().mean();

      const rMean = r.mean();
      const gMean = g.mean();
      const bMean = b.mean();

      const kernel = tf.tensor4d([0, 1, 0, 1, -4, 1, 0, 1, 0], [3, 3, 1, 1]);
      const lap = tf.conv2d(gray.expandDims(0), kernel, 1, 'valid');
      const lapMean = lap.mean();
      const lapVar = lap.sub(lapMean).square().mean();

      return tf.stack([meanLum, darkFrac, clipFrac, lapVar, rMean, gMean, bMean]);
    });

    const [meanLum, darkFrac, clipFrac, lapVar, rMean, gMean, bMean] = await statsTensor.data();

    let blurState = 'good', blurLabel = 'Sharp';
    if (lapVar < 45) { blurState = 'bad'; blurLabel = 'Blurry'; }
    else if (lapVar < 100) { blurState = 'warn'; blurLabel = 'Soft'; }

    let exposureState = 'good', exposureLabel = 'Good';
    if (meanLum < 55 || darkFrac > 0.45) { exposureState = 'bad'; exposureLabel = 'Too Dark'; }
    else if (meanLum > 215 || clipFrac > 0.30) { exposureState = 'bad'; exposureLabel = 'Too Bright'; }
    else if (meanLum < 75 || meanLum > 195) { exposureState = 'warn'; exposureLabel = meanLum < 75 ? 'Dim' : 'Bright'; }

    const maxCh = Math.max(rMean, gMean, bMean);
    const minCh = Math.max(1, Math.min(rMean, gMean, bMean));
    const colorCastRatio = maxCh / minCh;
    let colorState = 'good', colorLabel = 'Neutral';
    if (colorCastRatio > 2.05) {
      colorState = 'bad';
      colorLabel = rMean > bMean ? 'Strong Warm Cast' : 'Strong Cool Cast';
    } else if (colorCastRatio > 1.55) {
      colorState = 'warn';
      colorLabel = rMean > bMean ? 'Mild Warm Cast' : 'Mild Cool Cast';
    }

    return { meanLum, darkFrac, clipFrac, lapVar, colorCastRatio, blurState, blurLabel, exposureState, exposureLabel, colorState, colorLabel };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

function setQualityItem(el, state, text) {
  el.classList.remove('is-good', 'is-warn', 'is-bad');
  el.classList.add(`is-${state}`);
  el.querySelector('.quality-text').textContent = text;
}

function isSkinPixel(r, g, b) {
  if (r < 40 && g < 40 && b < 40) return false;
  if (r <= g || r <= b) return false;
  const rgDiff = r - g, rbDiff = r - b;
  return rgDiff >= 10 && rgDiff <= 180 &&
    rbDiff >= 10 && rbDiff <= 190 &&
    r >= 60 && r <= 255 &&
    g >= 30 && g <= 220 &&
    b >= 10 && b <= 200;
}

/* ═══════════════════════════════════════════════════════════════
   4. Toggleable Spatial Feature Activation Heatmap over ROI
   ═══════════════════════════════════════════════════════════════ */
heatmapToggleBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  heatmapEnabled = !heatmapEnabled;
  heatmapToggleBtn.setAttribute('aria-pressed', String(heatmapEnabled));
  heatmapToggleBtn.textContent = heatmapEnabled ? '🔥 Heatmap: On' : '🔥 Heatmap';

  if (heatmapEnabled) {
    heatmapCanvas.classList.remove('hidden');
    scheduleHeatmapRender();
  } else {
    heatmapCanvas.classList.add('hidden');
  }
});

function scheduleHeatmapRender() {
  if (!heatmapEnabled || !hasImage) return;
  if (heatmapRafId) cancelAnimationFrame(heatmapRafId);
  heatmapRafId = requestAnimationFrame(() => {
    renderHeatmapOverlay().catch(err => console.warn('Heatmap render error:', err));
  });
}

async function renderHeatmapOverlay() {
  if (!heatmapEnabled || !hasImage || !previewImg.naturalWidth) return;

  const dispW = previewImg.clientWidth;
  const dispH = previewImg.clientHeight;
  if (!dispW || !dispH) return;

  heatmapCanvas.width = dispW;
  heatmapCanvas.height = dispH;
  const ctx = heatmapCanvas.getContext('2d');
  ctx.clearRect(0, 0, dispW, dispH);

  const GRID = 48;
  const roiCanvas = getRoiCanvas(GRID);
  let actTensor = null;

  try {
    actTensor = tf.tidy(() => {
      const resized = tf.image.resizeBilinear(tf.browser.fromPixels(roiCanvas).toFloat(), [GRID, GRID]);
      const r = resized.slice([0, 0, 0], [-1, -1, 1]);
      const g = resized.slice([0, 0, 1], [-1, -1, 1]);
      const b = resized.slice([0, 0, 2], [-1, -1, 1]);

      const sum = r.add(g).add(b).add(1e-5);
      const rChrom = r.div(sum);
      const erythema = r.sub(g).div(r.add(g).add(1e-5)).add(1).mul(0.5);

      const gray = r.mul(0.299).add(g.mul(0.587)).add(b.mul(0.114)).div(255);
      const gxKernel = tf.tensor4d([-1, 0, 1, -2, 0, 2, -1, 0, 1], [3, 3, 1, 1]);
      const gyKernel = tf.tensor4d([-1, -2, -1, 0, 0, 0, 1, 2, 1], [3, 3, 1, 1]);
      const g4 = gray.expandDims(0);
      const gx = tf.conv2d(g4, gxKernel, 1, 'same');
      const gy = tf.conv2d(g4, gyKernel, 1, 'same');
      const edge = gx.square().add(gy.square()).sqrt().squeeze([0]).clipByValue(0, 1);

      const rawMap = rChrom.mul(0.50).add(erythema.mul(0.35)).add(edge.mul(0.15)).squeeze([2]);
      const minVal = rawMap.min();
      const maxVal = rawMap.max();
      return rawMap.sub(minVal).div(maxVal.sub(minVal).add(1e-5));
    });

    const actData = await actTensor.data();
    const off = document.createElement('canvas');
    off.width = GRID;
    off.height = GRID;
    const offCtx = off.getContext('2d');
    const imgData = offCtx.createImageData(GRID, GRID);

    for (let i = 0; i < actData.length; i++) {
      const [cr, cg, cb] = jetColormap(actData[i]);
      const p = i * 4;
      imgData.data[p] = cr;
      imgData.data[p + 1] = cg;
      imgData.data[p + 2] = cb;
      imgData.data[p + 3] = 140;
    }
    offCtx.putImageData(imgData, 0, 0);

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(
      off,
      Math.round(roi.x * dispW),
      Math.round(roi.y * dispH),
      Math.round(roi.w * dispW),
      Math.round(roi.h * dispH)
    );
  } finally {
    if (actTensor) actTensor.dispose();
  }
}

function jetColormap(t) {
  const v = clamp(t, 0, 1);
  return [
    Math.round(255 * clamp(1.5 - Math.abs(4 * v - 3), 0, 1)),
    Math.round(255 * clamp(1.5 - Math.abs(4 * v - 2), 0, 1)),
    Math.round(255 * clamp(1.5 - Math.abs(4 * v - 1), 0, 1)),
  ];
}

/* ═══════════════════════════════════════════════════════════════
   5. Feature Extraction (MobileNet v2 + Color + Metadata)
   ═══════════════════════════════════════════════════════════════ */
async function extractRoiColorFeatures(roiCanvas) {
  let statsTensor = null;
  try {
    statsTensor = tf.tidy(() => {
      const cropped = tf.browser.fromPixels(roiCanvas).toFloat();
      const rCh = cropped.slice([0, 0, 0], [-1, -1, 1]).reshape([-1]);
      const gCh = cropped.slice([0, 0, 1], [-1, -1, 1]).reshape([-1]);
      const bCh = cropped.slice([0, 0, 2], [-1, -1, 1]).reshape([-1]);

      const rMean = rCh.mean();
      const gMean = gCh.mean();
      const bMean = bCh.mean();
      const rStd = rCh.sub(rMean).square().mean().sqrt();

      return tf.stack([rMean, gMean, bMean, rStd]);
    });

    const [R, G, B, rStd] = await statsTensor.data();
    const total = (R + G + B) || 1;
    const rChromaticity = R / total;
    const gChromaticity = G / total;
    const rgRatio = R / (G || 1);
    const luminance = 0.299 * R + 0.587 * G + 0.114 * B;
    const maxC = Math.max(R, G, B), minC = Math.min(R, G, B);
    const saturation = (maxC - minC) / (maxC || 1);
    const erythemaIndex = clamp(((R - G) / (R + G + 1) + 1) / 2, 0, 1);

    const normalizedVector = new Float32Array([
      clamp(R / 255, 0, 1),
      clamp(G / 255, 0, 1),
      clamp(B / 255, 0, 1),
      clamp(rChromaticity, 0, 1),
      clamp(gChromaticity, 0, 1),
      clamp(rgRatio / 3, 0, 1),
      clamp(luminance / 255, 0, 1),
      clamp(saturation, 0, 1),
      clamp(rStd / 128, 0, 1),
      erythemaIndex,
    ]);

    return {
      R, G, B,
      rChromaticity,
      gChromaticity,
      rgRatio,
      luminance,
      saturation,
      rStd,
      erythemaIndex,
      normalizedVector,
    };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

async function extractMobileNetEmbedding(roiCanvas) {
  if (!mobilenetModel) return new Float32Array(embeddingDim);
  let embTensor = null;
  try {
    embTensor = tf.tidy(() => {
      const rawEmb = mobilenetModel.infer(roiCanvas, true);
      const norm = tf.norm(rawEmb, 'euclidean', 1, true).add(1e-6);
      return rawEmb.div(norm).squeeze([0]);
    });
    const data = await embTensor.data();
    return new Float32Array(data);
  } catch (err) {
    console.warn('MobileNet infer(img, true) failed:', err);
    return new Float32Array(embeddingDim);
  } finally {
    if (embTensor) embTensor.dispose();
  }
}

function encodeMetadata(source, lighting, skinTone) {
  const vec = new Float32Array(META_DIM);
  let offset = 0;

  const sIdx = SOURCES.indexOf(source);
  if (sIdx >= 0) vec[offset + sIdx] = 1;
  offset += SOURCES.length;

  const lIdx = LIGHTINGS.indexOf(lighting);
  if (lIdx >= 0) vec[offset + lIdx] = 1;
  offset += LIGHTINGS.length;

  const kIdx = SKIN_TONES.indexOf(skinTone);
  if (kIdx >= 0) vec[offset + kIdx] = 1;
  offset += SKIN_TONES.length;

  vec[offset] = kIdx >= 0 ? kIdx / (SKIN_TONES.length - 1) : 0.5;
  return vec;
}

function buildCombinedFeatureVector(embVec, colorNormVec, metaVec) {
  const out = new Float32Array(embeddingDim + COLOR_DIM + META_DIM);
  out.set(embVec, 0);
  out.set(colorNormVec, embeddingDim);
  out.set(metaVec, embeddingDim + COLOR_DIM);
  return out;
}

async function extractAllRoiFeatures(source, lighting, skinTone) {
  const roiCanvas = getRoiCanvas(224);
  const [colorFeat, embVec] = await Promise.all([
    extractRoiColorFeatures(roiCanvas),
    extractMobileNetEmbedding(roiCanvas),
  ]);
  const metaVec = encodeMetadata(source, lighting, skinTone);
  const featureVector = buildCombinedFeatureVector(embVec, colorFeat.normalizedVector, metaVec);
  return { colorFeat, featureVector };
}

/* ═══════════════════════════════════════════════════════════════
   6. Exact V3 & V2 Python-Matched Preprocessing + Ridge Inference
   ═══════════════════════════════════════════════════════════════ */
let v3Weights = null; // { scaler_mean, scaler_scale, coef, intercept }
let v2Weights = null;

function rgbToLabOpenCV(r, g, b) {
  // Exact D65 sRGB -> XYZ -> CIELAB scaled to OpenCV uint8 range (L*2.55, a+128, b+128)
  const sr = r / 255, sg = g / 255, sb = b / 255;
  const lr = sr <= 0.04045 ? sr / 12.92 : Math.pow((sr + 0.055) / 1.055, 2.4);
  const lg = sg <= 0.04045 ? sg / 12.92 : Math.pow((sg + 0.055) / 1.055, 2.4);
  const lb = sb <= 0.04045 ? sb / 12.92 : Math.pow((sb + 0.055) / 1.055, 2.4);

  const X = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) / 0.950456;
  const Y = (0.212671 * lr + 0.715160 * lg + 0.072169 * lb) / 1.000000;
  const Z = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) / 1.088754;

  const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  const L = Y > 0.008856 ? 116 * Math.cbrt(Y) - 16 : 903.3 * Y;
  const a = 500 * (fx - fy);
  const bVal = 200 * (fy - fz);
  return [
    Math.round(clamp(L * 2.55, 0, 255)),
    Math.round(clamp(a + 128, 0, 255)),
    Math.round(clamp(bVal + 128, 0, 255)),
  ];
}

function rgbToHsvOpenCV(r, g, b) {
  // Exact OpenCV COLOR_RGB2HSV uint8 scaling (H in [0..180], S,V in [0..255])
  const rf = r / 255, gf = g / 255, bf = b / 255;
  const maxC = Math.max(rf, gf, bf), minC = Math.min(rf, gf, bf);
  const diff = maxC - minC;
  let H = 0;
  if (diff > 1e-6) {
    if (maxC === rf) H = 60 * (((gf - bf) / diff) % 6);
    else if (maxC === gf) H = 60 * ((bf - rf) / diff + 2);
    else H = 60 * ((rf - gf) / diff + 4);
  }
  if (H < 0) H += 360;
  const S = maxC > 0 ? (diff / maxC) * 255 : 0;
  const V = maxC * 255;
  return [
    Math.round(clamp(H / 2, 0, 180)),
    Math.round(clamp(S, 0, 255)),
    Math.round(clamp(V, 0, 255)),
  ];
}

function vonKriesColourConstancyBytes(nailData, skinData = null) {
  const ref = skinData || nailData;
  let sR = 0, sG = 0, sB = 0;
  const nRef = ref.length / 4;
  for (let i = 0; i < ref.length; i += 4) {
    sR += ref[i]; sG += ref[i + 1]; sB += ref[i + 2];
  }
  const mR = sR / nRef + 1e-5, mG = sG / nRef + 1e-5, mB = sB / nRef + 1e-5;
  const gray = (mR + mG + mB) / 3;
  const gR = gray / mR, gG = gray / mG, gB = gray / mB;

  const out = new Uint8ClampedArray(nailData.length);
  for (let i = 0; i < nailData.length; i += 4) {
    out[i]     = Math.min(255, Math.max(0, Math.round(nailData[i] * gR)));
    out[i + 1] = Math.min(255, Math.max(0, Math.round(nailData[i + 1] * gG)));
    out[i + 2] = Math.min(255, Math.max(0, Math.round(nailData[i + 2] * gB)));
    out[i + 3] = 255;
  }
  return out;
}

function extractPythonMatchedFeatures(nailCanvas, skinCanvas, mode) {
  const ctx = nailCanvas.getContext('2d');
  const rawBytes = ctx.getImageData(0, 0, nailCanvas.width, nailCanvas.height).data;
  const skinBytes = skinCanvas
    ? skinCanvas.getContext('2d').getImageData(0, 0, skinCanvas.width, skinCanvas.height).data
    : null;

  const bytes = mode === 'constancy' ? vonKriesColourConstancyBytes(rawBytes, skinBytes) : rawBytes;
  const n = bytes.length / 4;

  let sR = 0, sG = 0, sB = 0, sL = 0, sA = 0, sBv = 0, sH = 0, sS = 0, sV = 0;
  const arrR = new Float32Array(n), arrG = new Float32Array(n), arrB = new Float32Array(n);
  const arrL = new Float32Array(n), arrA = new Float32Array(n), arrBv = new Float32Array(n);
  const arrS = new Float32Array(n), arrV = new Float32Array(n);

  for (let i = 0, p = 0; i < bytes.length; i += 4, p++) {
    const r = bytes[i], g = bytes[i + 1], b = bytes[i + 2];
    const [L, a, bv] = rgbToLabOpenCV(r, g, b);
    const [H, S, V] = rgbToHsvOpenCV(r, g, b);
    arrR[p] = r; arrG[p] = g; arrB[p] = b;
    arrL[p] = L; arrA[p] = a; arrBv[p] = bv;
    arrS[p] = S; arrV[p] = V;
    sR += r; sG += g; sB += b;
    sL += L; sA += a; sBv += bv;
    sH += H; sS += S; sV += V;
  }

  const stdOf = (arr, mean) => {
    let acc = 0;
    for (let i = 0; i < arr.length; i++) { const d = arr[i] - mean; acc += d * d; }
    return Math.sqrt(acc / arr.length);
  };

  const Rm = sR / n, Gm = sG / n, Bm = sB / n;
  const Rs = stdOf(arrR, Rm), Gs = stdOf(arrG, Gm), Bs = stdOf(arrB, Bm);
  const tot = Rm + Gm + Bm + 1e-5;
  const r_ch = Rm / tot, g_ch = Gm / tot, b_ch = Bm / tot;
  const rg_rat = Rm / (Gm + 1.0), rb_rat = Rm / (Bm + 1.0);
  const ery = (Rm - Gm) / (Rm + Gm + 1.0);

  const Lraw = sL / n, araw = sA / n, braw = sBv / n;
  const Lm = Lraw / 2.55, am = araw - 128.0, bm = braw - 128.0;
  const Ls = stdOf(arrL, Lraw) / 2.55, a_s = stdOf(arrA, araw), bs = stdOf(arrBv, braw);

  const Hm = (sH / n) / 180.0, Sm = (sS / n) / 255.0, Vm = (sV / n) / 255.0;
  const Ss = stdOf(arrS, sS / n) / 255.0, Vs = stdOf(arrV, sV / n) / 255.0;

  let rel_r_ch = 0.0, rel_L = 0.0, rel_a = 0.0;
  if (skinBytes) {
    const ns = skinBytes.length / 4;
    let skR = 0, skG = 0, skB = 0, skL = 0, skA = 0;
    for (let i = 0; i < skinBytes.length; i += 4) {
      const r = skinBytes[i], g = skinBytes[i + 1], b = skinBytes[i + 2];
      skR += r; skG += g; skB += b;
      const [L, a] = rgbToLabOpenCV(r, g, b);
      skL += L; skA += a;
    }
    const sRm = skR / ns, sGm = skG / ns, sBm = skB / ns;
    const s_r_ch = sRm / (sRm + sGm + sBm + 1e-5);
    const sLm = (skL / ns) / 2.55, sam = (skA / ns) - 128.0;
    rel_r_ch = r_ch - s_r_ch; rel_L = Lm - sLm; rel_a = am - sam;
  }

  if (mode === 'raw') {
    return new Float32Array([
      Rm / 255, Gm / 255, Bm / 255, Rs / 128, Gs / 128, Bs / 128,
      r_ch, g_ch, b_ch, rg_rat, rb_rat, ery,
      Lm, am, bm, Ls, a_s, bs, Hm, Sm, Vm, Ss, Vs,
      rel_r_ch, rel_L, rel_a
    ]);
  }
  // Exact 16-d V3 illumination-invariant / colour-constancy feature order
  return new Float32Array([
    r_ch, g_ch, b_ch, rg_rat, rb_rat, ery,
    am, bm, a_s, bs, Hm, Sm, Ss,
    rel_r_ch, rel_L, rel_a
  ]);
}

function predictRidgeFromWeights(features, weightsObj) {
  if (!weightsObj || !Array.isArray(weightsObj.coef)) return null;
  if (features.length !== weightsObj.coef.length) return null;
  let sum = Number(weightsObj.intercept) || 0;
  for (let i = 0; i < features.length; i++) {
    const mu = weightsObj.scaler_mean[i] ?? 0;
    const sc = weightsObj.scaler_scale[i] || 1;
    sum += ((features[i] - mu) / sc) * weightsObj.coef[i];
  }
  return sum;
}

async function predictWithSequentialModel(featureVector) {
  let predTensor = null;
  try {
    predTensor = tf.tidy(() => {
      const x = tf.tensor2d(featureVector, [1, featureVector.length]);
      const out = sequentialModel.predict(x);
      const hbNorm = tf.sigmoid(out.slice([0, 0], [1, 1])).squeeze();
      const probs = tf.softmax(out.slice([0, 1], [1, 4])).squeeze();
      return tf.concat([hbNorm.reshape([1]), probs]);
    });
    const arr = await predTensor.data();
    return {
      hb: clamp(5.0 + arr[0] * 13.0, 5.0, 18.0),
      probs: { severe: arr[1], moderate: arr[2], mild: arr[3], normal: arr[4] },
    };
  } finally {
    if (predTensor) predTensor.dispose();
  }
}

function classifyRisk(hb) {
  if (hb >= 12.0) return { label: 'Normal', cls: 'normal', emoji: '✅', idx: 3 };
  if (hb >= 11.0) return { label: 'Mild Anemia', cls: 'mild', emoji: '🟡', idx: 2 };
  if (hb >= 8.0) return { label: 'Moderate Anemia', cls: 'moderate', emoji: '🟠', idx: 1 };
  return { label: 'Severe Anemia', cls: 'severe', emoji: '🔴', idx: 0 };
}

function inferLightingFromImage(quality, colorFeat) {
  const meanLum  = quality?.meanLum ?? colorFeat?.luminance ?? 130;
  const darkFrac = quality?.darkFrac ?? 0;
  const clipFrac = quality?.clipFrac ?? 0;
  const rToB     = colorFeat ? (colorFeat.R / (colorFeat.B || 1)) : 1.2;

  if (meanLum < 70 || darkFrac > 0.35) return 'low';
  if (clipFrac > 0.12 || meanLum > 202) return 'flash';
  if (rToB > 1.52 && meanLum < 165) return 'indoor';
  return 'natural';
}

function inferSkinToneFromImage(imgEl) {
  try {
    const SIZE = 64;
    const canvas = document.createElement('canvas');
    canvas.width = SIZE;
    canvas.height = SIZE;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imgEl, 0, 0, SIZE, SIZE);
    const { data } = ctx.getImageData(0, 0, SIZE, SIZE);

    let lumSum = 0;
    let count = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      // Sample warm skin-like pixels (excluding dark shadows and bright white sclera)
      if (r > g && r > b && (r - g) >= 8 && !(r > 210 && g > 205 && b > 200)) {
        lumSum += 0.299 * r + 0.587 * g + 0.114 * b;
        count++;
      }
    }

    if (count < 25) return 'medium';
    const avgY = lumSum / count;
    if (avgY >= 190) return 'very-light';
    if (avgY >= 160) return 'light';
    if (avgY >= 128) return 'medium';
    if (avgY >= 92)  return 'olive';
    return 'dark';
  } catch {
    return 'medium';
  }
}

function resolveConditions(imgEl, colorFeat, quality) {
  const lightingAuto = lightingSelect.value === 'auto';
  const skinAuto     = skinToneSelect.value === 'auto';
  const lighting     = lightingAuto ? inferLightingFromImage(quality, colorFeat) : lightingSelect.value;
  const skinTone     = skinAuto ? inferSkinToneFromImage(imgEl) : skinToneSelect.value;
  return { lighting, skinTone, lightingAuto, skinAuto };
}

/* ── Analyze Button Handler ─────────────────────────────────── */
analyzeBtn.addEventListener('click', async () => {
  if (!hasImage || !imageValidated || !modelReady || isTraining || !getSelectedSource()) return;

  analyzeLabel.textContent = 'Analyzing…';
  analyzeSpinner.classList.remove('hidden');
  analyzeBtn.disabled = true;

  try {
    const source = getSelectedSource();
    const roiCanvas = getRoiCanvas(224);
    const colorFeat = await extractRoiColorFeatures(roiCanvas);
    const { lighting, skinTone, lightingAuto, skinAuto } = resolveConditions(previewImg, colorFeat, lastQuality);

    // Exact V3 (16-d colour constancy) and V2 (26-d raw) Python-matched feature extraction
    const v3Feat = extractPythonMatchedFeatures(roiCanvas, null, 'constancy');
    const v2Feat = extractPythonMatchedFeatures(roiCanvas, null, 'raw');
    const v3Pred = predictRidgeFromWeights(v3Feat, v3Weights);
    const v2Pred = predictRidgeFromWeights(v2Feat, v2Weights);

    const engineMode = v3Weights
      ? 'V3 Robust Ridge (Research Only)'
      : 'ROI Telemetry Mode (Personal Predictions Disabled)';

    lastResult = {
      hb: null,
      v3ResearchOut: v3Pred,
      v2ResearchOut: v2Pred,
      risk: { label: 'Research Only', cls: 'normal', emoji: '🔬', idx: 3 },
      source,
      lighting,
      skinTone,
      lightingAuto,
      skinAuto,
      features: colorFeat,
      v3Features: v3Feat,
      quality: lastQuality,
      detection: lastDetection,
      roi: { ...roi },
      engineMode,
    };

    renderResults(lastResult);
  } catch (err) {
    console.error('Analysis error:', err);
    showToast('⚠️ Analysis failed. Please try again.');
  } finally {
    analyzeLabel.textContent = 'Inspect ROI (Research Telemetry)';
    analyzeSpinner.classList.add('hidden');
    updateAnalyzeBtn();
  }
});

/* ═══════════════════════════════════════════════════════════════
   7. Trainable tf.sequential Workflow & Weight Persistence
   ═══════════════════════════════════════════════════════════════ */
addSampleBtn.addEventListener('click', async () => {
  if (!hasImage || !modelReady || isTraining) return;
  const source = getSelectedSource() || 'nail';
  const hbVal = parseFloat(labelHbInput.value);
  if (Number.isNaN(hbVal) || hbVal < 4.0 || hbVal > 20.0) {
    showToast('⚠️ Enter a valid Lab Hb between 4.0 and 20.0 g/dL.');
    return;
  }

  addSampleBtn.disabled = true;
  try {
    const roiCanvas = getRoiCanvas(224);
    const colorFeat = await extractRoiColorFeatures(roiCanvas);
    const { lighting, skinTone } = resolveConditions(previewImg, colorFeat, lastQuality);
    const embVec = await extractMobileNetEmbedding(roiCanvas);
    const featureVector = buildCombinedFeatureVector(embVec, colorFeat.normalizedVector, encodeMetadata(source, lighting, skinTone));
    trainingSamples.push({ x: featureVector, hb: clamp(hbVal, 5.0, 18.0), riskIdx: classifyRisk(hbVal).idx });
    updateTrainingButtons();
    showToast(`✅ Added sample (${hbVal.toFixed(1)} g/dL).`);
  } catch (err) {
    console.error('Add sample error:', err);
    showToast('⚠️ Failed to extract features.');
  } finally {
    updateTrainingButtons();
  }
});

trainModelBtn.addEventListener('click', async () => {
  if (trainingSamples.length === 0 || isTraining) return;
  await runTraining(trainingSamples, 25, 'Training on samples');
});

pretrainBtn.addEventListener('click', () => {
  showToast('ℹ️ Synthetic prior pre-training is disabled. Use real Colab weights.');
});

resetModelBtn.addEventListener('click', () => {
  if (isTraining) return;
  const totalDim = embeddingDim + COLOR_DIM + META_DIM;
  if (sequentialModel) sequentialModel.dispose();
  sequentialModel = buildSequentialModel(totalDim);
  isModelTrained = false;
  trainedSamplesCount = 0;
  localStorage.removeItem(META_STORAGE_KEY);
  updateModelModeUI();
  showToast('↺ Model weights reset.');
});

async function runTraining(samples, epochs, label) {
  isTraining = true;
  updateAnalyzeBtn();
  updateTrainingButtons();
  trainProgressWrap.classList.remove('hidden');
  trainProgressFill.style.width = '0%';
  trainStatusText.textContent = `${label}…`;

  let xs = null;
  let ys = null;

  try {
    const dim = embeddingDim + COLOR_DIM + META_DIM;
    const n = samples.length;
    const xFlat = new Float32Array(n * dim);
    const yFlat = new Float32Array(n * 5);

    for (let i = 0; i < n; i++) {
      xFlat.set(samples[i].x, i * dim);
      yFlat[i * 5] = clamp((samples[i].hb - 5.0) / 13.0, 0, 1);
      yFlat[i * 5 + 1 + samples[i].riskIdx] = 1.0;
    }

    xs = tf.tensor2d(xFlat, [n, dim]);
    ys = tf.tensor2d(yFlat, [n, 5]);

    await sequentialModel.fit(xs, ys, {
      epochs,
      batchSize: Math.min(8, n),
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const pct = Math.round(((epoch + 1) / epochs) * 100);
          trainProgressFill.style.width = `${pct}%`;
          trainStatusText.textContent = `${label}: Epoch ${epoch + 1}/${epochs} · Loss ${logs.loss.toFixed(4)}`;
          await tf.nextFrame();
        },
      },
    });

    isModelTrained = true;
    trainedSamplesCount += n;
    updateModelModeUI();
    await saveToIndexedDB(true);
    showToast(`✅ Training complete & saved to IndexedDB.`);
  } catch (err) {
    console.error('Training error:', err);
    showToast('⚠️ Training failed.');
  } finally {
    if (xs) xs.dispose();
    if (ys) ys.dispose();
    isTraining = false;
    updateAnalyzeBtn();
    updateTrainingButtons();
  }
}

/* ── Persistence: indexeddb:// & JSON Export/Import ─────────── */
async function saveToIndexedDB(silent = false) {
  if (!sequentialModel) return;
  try {
    await sequentialModel.save(IDB_MODEL_URL);
    localStorage.setItem(META_STORAGE_KEY, JSON.stringify({
      inputDim: embeddingDim + COLOR_DIM + META_DIM,
      isModelTrained,
      trainedSamplesCount,
      savedAt: new Date().toISOString(),
    }));
    if (!silent) showToast('💾 Saved weights to IndexedDB.');
  } catch (err) {
    console.error('IndexedDB save failed:', err);
    if (!silent) showToast('⚠️ Could not save to IndexedDB.');
  }
}

async function tryLoadFromIndexedDB(expectedDim, notify = false) {
  try {
    const models = await tf.io.listModels();
    if (!models[IDB_MODEL_URL]) {
      if (notify) showToast('ℹ️ No saved model found in IndexedDB.');
      return false;
    }

    const loaded = await tf.loadLayersModel(IDB_MODEL_URL);
    const loadedDim = loaded.inputs[0].shape[1];
    if (loadedDim !== expectedDim) {
      loaded.dispose();
      if (notify) showToast(`⚠️ Saved model dim (${loadedDim}) mismatches (${expectedDim}).`);
      return false;
    }

    compileSequentialModel(loaded);
    if (sequentialModel) sequentialModel.dispose();
    sequentialModel = loaded;

    const metaRaw = localStorage.getItem(META_STORAGE_KEY);
    if (metaRaw) {
      const meta = JSON.parse(metaRaw);
      isModelTrained = Boolean(meta.isModelTrained);
      trainedSamplesCount = Number(meta.trainedSamplesCount) || 0;
    } else {
      isModelTrained = true;
    }

    updateModelModeUI();
    if (notify) showToast('📂 Loaded weights from IndexedDB.');
    return true;
  } catch (err) {
    console.warn('IndexedDB load failed:', err);
    if (notify) showToast('⚠️ Failed to load from IndexedDB.');
    return false;
  }
}

saveIdbBtn.addEventListener('click', () => saveToIndexedDB(false));
loadIdbBtn.addEventListener('click', () => tryLoadFromIndexedDB(embeddingDim + COLOR_DIM + META_DIM, true));

exportJsonBtn.addEventListener('click', () => {
  if (!sequentialModel) return;
  const serialized = {
    app: '404: Iron Not Found',
    version: 1,
    inputDim: embeddingDim + COLOR_DIM + META_DIM,
    isModelTrained,
    trainedSamplesCount,
    exportedAt: new Date().toISOString(),
    weights: sequentialModel.getWeights().map(w => ({
      shape: w.shape,
      dtype: w.dtype,
      data: Array.from(w.dataSync()),
    })),
  };

  const blob = new Blob([JSON.stringify(serialized)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `hemoscan-weights-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('⬇ Exported JSON weights.');
});

importJsonBtn.addEventListener('click', () => importWeightsIn.click());

importWeightsIn.addEventListener('change', async () => {
  const file = importWeightsIn.files[0];
  importWeightsIn.value = '';
  if (!file) return;

  try {
    const parsed = JSON.parse(await file.text());
    const expectedDim = embeddingDim + COLOR_DIM + META_DIM;

    if (!parsed || !Array.isArray(parsed.weights) || parsed.inputDim !== expectedDim) {
      showToast(`⚠️ Invalid weights file or inputDim mismatch (expected ${expectedDim}).`);
      return;
    }

    if (parsed.weights.length !== sequentialModel.getWeights().length) {
      showToast('⚠️ Weight tensor count mismatch.');
      return;
    }

    const tensors = parsed.weights.map(w => tf.tensor(w.data, w.shape, w.dtype || 'float32'));
    try {
      sequentialModel.setWeights(tensors);
    } finally {
      tensors.forEach(t => t.dispose());
    }

    isModelTrained = Boolean(parsed.isModelTrained ?? true);
    trainedSamplesCount = Number(parsed.trainedSamplesCount) || 0;
    updateModelModeUI();
    await saveToIndexedDB(true);
    showToast('⬆ Imported JSON weights & saved to IndexedDB.');
  } catch (err) {
    console.error('JSON weight import failed:', err);
    showToast('⚠️ Failed to import JSON weights.');
  }
});

/* ═══════════════════════════════════════════════════════════════
   8. Render Results, Research Telemetry & Evaluation Dashboard
   ═══════════════════════════════════════════════════════════════ */
function renderResults(r) {
  const sourceNames = { nail: 'Nail Bed', sclera: 'Eye Sclera', conjunctiva: 'Inner Eyelid' };
  hbSourceLabel.textContent = `Region: ${sourceNames[r.source]} · ${r.engineMode}`;

  if (!CLINICAL_VALIDATED) {
    // Keep personal medical predictions disabled until clinical validation is completed
    if (hbRing) hbRing.classList.add('hidden');
    if (hbScale) hbScale.classList.add('hidden');
    if (riskProbsEl) riskProbsEl.classList.add('hidden');

    riskBadge.textContent = '🔬 Research Telemetry Only';
    riskBadge.className = 'risk-badge';
    hbConfidence.textContent = 'Status: Experimental Prototype (Personal Predictions Disabled)';

    if (resultSummaryBox && resultSummaryText) {
      resultSummaryBox.className = 'result-summary-box';
      resultSummaryText.textContent =
        'Personal hemoglobin predictions are disabled because this prototype has not completed clinical validation. ' +
        'Below is non-diagnostic ROI color, quality, and MobileNet V2 feature telemetry.';
    }
  } else {
    if (hbRing) hbRing.classList.remove('hidden');
    if (hbScale) hbScale.classList.remove('hidden');
    if (riskProbsEl) riskProbsEl.classList.remove('hidden');

    animateNumber(hbValue, r.hb);
    const pct = Math.min(r.hb / 18, 1);
    const circumference = 314;
    ringFill.style.strokeDashoffset = circumference - pct * circumference;
    const riskColors = { normal: '#16a34a', mild: '#eab308', moderate: '#ea580c', severe: '#dc2626' };
    ringFill.style.stroke = riskColors[r.risk.cls];

    riskBadge.textContent = `${r.risk.emoji} ${r.risk.label}`;
    riskBadge.className = `risk-badge ${r.risk.cls}`;
    hbConfidence.textContent = 'Status: Evaluated Research Model';
    scaleMarker.style.left = `${clamp(((r.hb - 5) / 13) * 100, 0, 100)}%`;

    for (const cls of ['normal', 'mild', 'moderate', 'severe']) {
      const p = clamp((r.probs?.[cls] ?? 0) * 100, 0, 100);
      const barEl = document.getElementById(`prob-bar-${cls}`);
      const pctEl = document.getElementById(`prob-pct-${cls}`);
      if (barEl) barEl.style.width = `${p.toFixed(1)}%`;
      if (pctEl) pctEl.textContent = `${p.toFixed(0)}%`;
    }
  }

  buildImagingNotes(r);
  resultsSection.classList.remove('hidden');
  setTimeout(() => resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 100);
}

function buildImagingNotes(r) {
  const notes = [];
  const f = r.features;

  if (f) {
    notes.push(`🔬 <strong>ROI Colorimetry</strong>: Red chrom <b>${f.rChromaticity.toFixed(3)}</b> · R/G <b>${f.rgRatio.toFixed(2)}</b> · Erythema <b>${f.erythemaIndex.toFixed(2)}</b> · Lum <b>${f.luminance.toFixed(0)}</b>`);
  }
  if (r.v3ResearchOut !== null || r.v2ResearchOut !== null) {
    const v3Txt = r.v3ResearchOut !== null ? `V3 Robust Ridge (Default): <b>${r.v3ResearchOut.toFixed(2)}</b>` : 'V3: weights not loaded';
    const v2Txt = r.v2ResearchOut !== null ? `V2 Raw Ridge: <b>${r.v2ResearchOut.toFixed(2)}</b>` : 'V2 Inference: disabled (historical metrics only)';
    notes.push(`🧪 <strong>Research Model Telemetry (Non-Diagnostic)</strong>: ${v3Txt} · ${v2Txt}`);
  } else {
    notes.push('⚖️ <strong>Model Weights</strong>: Load <code>v3_weights.json</code> in the Research Dashboard below to inspect raw regression telemetry.');
  }
  if (r.quality) {
    notes.push(`📷 <strong>Image Quality</strong>: ${r.quality.blurLabel} (Laplacian ${Math.round(r.quality.lapVar)}) · ${r.quality.exposureLabel} · ${r.quality.colorLabel}`);
  }
  if (r.lightingAuto || r.skinAuto) {
    const lightLabels = { natural: 'Natural Daylight', indoor: 'Indoor Light', flash: 'Camera Flash', low: 'Low Light' };
    const skinLabels = { 'very-light': 'Very Light', light: 'Light', medium: 'Medium', olive: 'Olive / Brown', dark: 'Dark' };
    const parts = [];
    if (r.lightingAuto) parts.push(`Lighting: <b>${lightLabels[r.lighting] || r.lighting}</b>`);
    if (r.skinAuto) parts.push(`Skin Tone: <b>${skinLabels[r.skinTone] || r.skinTone}</b>`);
    notes.push(`✨ <strong>Auto-Detected</strong>: ${parts.join(' · ')}`);
  }
  if (r.lighting === 'low') notes.push('⚠️ Low light reduces ROI color fidelity. Natural daylight is recommended.');
  if (r.lighting === 'flash') notes.push('📷 Flash can wash out ROI color cues. Natural light is preferred.');

  imagingNotes.innerHTML = notes.map(n => `<p>${n}</p>`).join('');
}

rescanBtn.addEventListener('click', () => {
  clearCurrentImage();
  resultsSection.classList.add('hidden');
  document.getElementById('scan').scrollIntoView({ behavior: 'smooth', block: 'start' });
});

shareBtn.addEventListener('click', () => {
  if (!lastResult) return;
  const r = lastResult;
  const sourceNames = { nail: 'Nail Bed', sclera: 'Eye Sclera', conjunctiva: 'Inner Eyelid' };
  const f = r.features;

  const report = [
    '=== 404: Iron Not Found — Research Telemetry Report ===',
    `Date: ${new Date().toLocaleString()}`,
    `Status: Experimental Research Prototype (Personal Predictions Disabled)`,
    `Region: ${sourceNames[r.source]}`,
    ...(f ? [`Red Chromaticity: ${f.rChromaticity.toFixed(4)} | R/G: ${f.rgRatio.toFixed(3)} | Erythema: ${f.erythemaIndex.toFixed(3)}`] : []),
    ...(r.quality ? [`Quality: ${r.quality.blurLabel} (Laplacian ${Math.round(r.quality.lapVar)}) | ${r.quality.exposureLabel}`] : []),
    '⚠️ Experimental research prototype only. Not clinically validated.',
  ].join('\n');

  navigator.clipboard.writeText(report)
    .then(() => showToast('✅ Telemetry report copied!'))
    .catch(() => showToast('⚠️ Could not copy report.'));
});

/* ── Research Evaluation Dashboard Loaders & Charts ─────────── */
let exportedKerasModel = null;
let loadedV3Report = null;
let loadedV2Report = null;

function renderDashboardFromReports() {
  const v3 = loadedV3Report;
  const v2 = loadedV2Report;
  if (!v3 && !v2) return;

  if (v3) {
    const cleanV3 = v3.independent_holdout_robust_v3?.clean || {};
    const cleanV2 = v3.independent_holdout_raw_v2?.clean || {};
    const audit = v3.audit || {};
    evalStatusEl.textContent = v3.clinical_validated ? 'Clinically Validated' : 'Evaluated (Unvalidated Prototype)';
    evalMaeEl.textContent = typeof cleanV3.mae_g_dl === 'number' ? `${cleanV3.mae_g_dl.toFixed(4)} g/dL` : '—';
    evalRmseEl.textContent = (typeof cleanV3.rmse_g_dl === 'number' && typeof cleanV3.r2 === 'number')
      ? `${cleanV3.rmse_g_dl.toFixed(4)} / R² ${cleanV3.r2.toFixed(4)}` : '—';
    evalBaseMaeEl.textContent = typeof cleanV2.mae_g_dl === 'number' ? `${cleanV2.mae_g_dl.toFixed(4)} g/dL` : '—';
    evalSplitsEl.textContent = audit.dev_patients
      ? `${audit.dev_patients} dev / ${audit.holdout_patients} holdout (${audit.patient_overlap_dev_vs_holdout} overlap)` : '—';

    renderRobustnessChart(v3.independent_holdout_raw_v2, v3.independent_holdout_robust_v3);
  }

  if (v2) {
    const mn = v2.mobilenet_v2_transfer || {};
    evalR2El.textContent = (typeof mn.r2 === 'number' && typeof mn.mae_g_dl === 'number')
      ? `R² ${mn.r2.toFixed(4)} / ${mn.mae_g_dl.toFixed(4)}` : '—';
  }

  renderModelComparisonTable(v3, v2);
}

function renderModelComparisonTable(v3, v2) {
  if (!modelCompTbody) return;
  const rows = [];

  if (v3?.independent_holdout_robust_v3) {
    const c = v3.independent_holdout_robust_v3.clean || {};
    const w = v3.independent_holdout_robust_v3.warm_cast || {};
    rows.push(['V3 Constancy + Aug (Primary)', c.mae_g_dl, w.mae_g_dl, c.r2]);
  }
  if (v3?.independent_holdout_raw_v2) {
    const c = v3.independent_holdout_raw_v2.clean || {};
    const w = v3.independent_holdout_raw_v2.warm_cast || {};
    rows.push(['V2 Raw Ridge (Comparison)', c.mae_g_dl, w.mae_g_dl, c.r2]);
  }
  if (v2?.held_out_test) {
    for (const [name, obj] of Object.entries(v2.held_out_test)) {
      if (name === 'Ridge (Color)') continue;
      const p = obj.patient_level || {};
      rows.push([`V2 ${name}`, p.mae_g_dl, null, p.r2]);
    }
  }
  if (v2?.mobilenet_v2_transfer) {
    const m = v2.mobilenet_v2_transfer;
    rows.push(['V2 MobileNet V2 Transfer', m.mae_g_dl, null, m.r2]);
  }

  modelCompTbody.innerHTML = rows.length
    ? rows.map(([n, cm, wm, r2]) => `<tr>
        <td>${n}</td>
        <td>${typeof cm === 'number' ? cm.toFixed(4) : '—'}</td>
        <td>${typeof wm === 'number' ? wm.toFixed(4) : '—'}</td>
        <td>${typeof r2 === 'number' ? r2.toFixed(4) : '—'}</td>
      </tr>`).join('')
    : '<tr><td colspan="4">No evaluation reports loaded.</td></tr>';
}

function renderRobustnessChart(rawV2, robustV3) {
  if (!robustnessChartCanvas || !rawV2 || !robustV3) return;
  const ctx = robustnessChartCanvas.getContext('2d');
  const W = robustnessChartCanvas.width;
  const H = robustnessChartCanvas.height;
  ctx.clearRect(0, 0, W, H);

  const conds = ['clean', 'dim_-25pct', 'bright_+25pct', 'warm_cast', 'cool_cast', 'blur_5x5'];
  const labels = ['Clean', 'Dim -25%', 'Bright +25%', 'Warm', 'Cool', 'Blur 5x5'];
  const v2Vals = conds.map(c => rawV2[c]?.mae_g_dl ?? 0);
  const v3Vals = conds.map(c => robustV3[c]?.mae_g_dl ?? 0);
  const maxVal = Math.max(2.4, ...v2Vals, ...v3Vals) * 1.1;

  const padL = 42, padR = 16, padT = 28, padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = '#e2e8f0';
  ctx.fillStyle = '#64748b';
  ctx.font = '11px JetBrains Mono, monospace';
  for (let g = 0; g <= 4; g++) {
    const val = (maxVal / 4) * g;
    const y = padT + plotH - (val / maxVal) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(val.toFixed(1), 6, y + 4);
  }

  const groupW = plotW / conds.length;
  const barW = Math.min(24, groupW * 0.34);

  conds.forEach((_, i) => {
    const cx = padL + groupW * i + groupW / 2;
    const h2 = (v2Vals[i] / maxVal) * plotH;
    const h3 = (v3Vals[i] / maxVal) * plotH;

    ctx.fillStyle = '#94a3b8';
    ctx.fillRect(cx - barW - 2, padT + plotH - h2, barW, h2);

    ctx.fillStyle = '#0f766e';
    ctx.fillRect(cx + 2, padT + plotH - h3, barW, h3);

    ctx.fillStyle = '#475569';
    ctx.textAlign = 'center';
    ctx.fillText(labels[i], cx, H - 12);
  });

  // Legend
  ctx.textAlign = 'left';
  ctx.fillStyle = '#94a3b8'; ctx.fillRect(padL, 8, 10, 10);
  ctx.fillStyle = '#0f172a'; ctx.fillText('V2 Raw Ridge', padL + 14, 17);
  ctx.fillStyle = '#0f766e'; ctx.fillRect(padL + 125, 8, 10, 10);
  ctx.fillStyle = '#0f172a'; ctx.fillText('V3 Robust Ridge', padL + 139, 17);
}

async function autoLoadLocalResearchArtifacts() {
  try {
    const [r3, r2] = await Promise.allSettled([
      fetch('./evaluation_report_v3.json').then(r => (r.ok ? r.json() : null)),
      fetch('./evaluation_report_v2.json').then(r => (r.ok ? r.json() : null)),
    ]);
    if (r3.status === 'fulfilled' && r3.value) loadedV3Report = r3.value;
    if (r2.status === 'fulfilled' && r2.value) loadedV2Report = r2.value;
    renderDashboardFromReports();
  } catch {}

  try {
    const [w3, w2, ref] = await Promise.allSettled([
      fetch('./models/v3_weights.json').then(r => (r.ok ? r.json() : null)),
      fetch('./models/v2_weights.json').then(r => (r.ok ? r.json() : null)),
      fetch('./models/reference_parity_check.json').then(r => (r.ok ? r.json() : null)),
    ]);

    if (w3.status === 'fulfilled' && w3.value?.coef) {
      v3Weights = w3.value;
      if (loadV3WeightsBtn) loadV3WeightsBtn.textContent = '✅ V3 Weights Active';
    }

    if (w2.status === 'fulfilled' && w2.value?.coef) {
      v2Weights = w2.value;
      if (loadV2WeightsBtn) loadV2WeightsBtn.textContent = '✅ V2 Weights Active';
    } else {
      v2Weights = null;
      if (loadV2WeightsBtn) {
        loadV2WeightsBtn.textContent = '⚠️ V2 Weights Missing (Metrics Only)';
        loadV2WeightsBtn.title = 'V2 inference disabled; historical V2 evaluation metrics remain displayed below.';
      }
    }

    if (v3Weights && ref.status === 'fulfilled' && Array.isArray(ref.value?.features)) {
      let maxDiff = 0;
      ref.value.features.forEach((feat, i) => {
        const jsOut = predictRidgeFromWeights(feat, v3Weights);
        const pyOut = ref.value.python_outputs[i];
        if (jsOut !== null && typeof pyOut === 'number') {
          maxDiff = Math.max(maxDiff, Math.abs(jsOut - pyOut));
        }
      });
      if (evalStatusEl) {
        evalStatusEl.textContent = `V3 Default · Parity ${maxDiff.toExponential(2)} (Unvalidated)`;
      }
    }
  } catch {}
}

autoLoadLocalResearchArtifacts();

if (loadV3WeightsBtn && v3WeightsInput) {
  loadV3WeightsBtn.addEventListener('click', () => v3WeightsInput.click());
  v3WeightsInput.addEventListener('change', async () => {
    const f = v3WeightsInput.files[0]; v3WeightsInput.value = '';
    if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      if (!Array.isArray(parsed.coef) || parsed.coef.length !== 16) {
        showToast('⚠️ Expected 16-d V3 Ridge weights.'); return;
      }
      v3Weights = parsed;
      showToast('⚖️ Loaded V3 Robust Ridge weights (16-d).');
    } catch { showToast('⚠️ Invalid v3_weights.json.'); }
  });
}

if (loadV2WeightsBtn && v2WeightsInput) {
  loadV2WeightsBtn.addEventListener('click', () => v2WeightsInput.click());
  v2WeightsInput.addEventListener('change', async () => {
    const f = v2WeightsInput.files[0]; v2WeightsInput.value = '';
    if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      if (!Array.isArray(parsed.coef) || parsed.coef.length !== 26) {
        showToast('⚠️ Expected 26-d V2 Ridge weights.'); return;
      }
      v2Weights = parsed;
      showToast('⚖️ Loaded V2 Raw Ridge weights (26-d).');
    } catch { showToast('⚠️ Invalid v2_weights.json.'); }
  });
}

if (loadEvalBtn && evalFileInput) {
  loadEvalBtn.addEventListener('click', () => evalFileInput.click());
  evalFileInput.addEventListener('change', async () => {
    const file = evalFileInput.files[0];
    evalFileInput.value = '';
    if (!file) return;
    try {
      const rep = JSON.parse(await file.text());
      if (rep.independent_holdout_robust_v3) loadedV3Report = rep;
      else loadedV2Report = rep;
      renderDashboardFromReports();
      showToast('📊 Loaded evaluation report JSON.');
    } catch (err) {
      console.error('Failed to parse report JSON:', err);
      showToast('⚠️ Invalid evaluation report JSON.');
    }
  });
}

if (loadTfjsBtn && tfjsFilesInput) {
  loadTfjsBtn.addEventListener('click', () => tfjsFilesInput.click());
  tfjsFilesInput.addEventListener('change', async () => {
    const files = Array.from(tfjsFilesInput.files || []);
    tfjsFilesInput.value = '';
    if (files.length === 0) return;

    const jsonFile = files.find(f => f.name.endsWith('.json'));
    const binFiles = files.filter(f => f.name.endsWith('.bin'));
    if (!jsonFile || binFiles.length === 0) {
      showToast('⚠️ Select both model.json and its .bin weight file(s) together.');
      return;
    }

    try {
      const loaded = await tf.loadLayersModel(tf.io.browserFiles([jsonFile, ...binFiles]));
      const inDim = loaded.inputs?.[0]?.shape?.[1];
      if (inDim !== embeddingDim) {
        loaded.dispose();
        showToast(`⚠️ Model input dim (${inDim}) does not match MobileNet V2 (${embeddingDim}).`);
        return;
      }
      if (exportedKerasModel) exportedKerasModel.dispose();
      exportedKerasModel = loaded;
      showToast(`📦 Loaded Colab TF.js model (${inDim}-d input) for research inspection.`);
    } catch (err) {
      console.error('Failed to load TF.js model files:', err);
      showToast('⚠️ Failed to load TF.js model.json + .bin files.');
    }
  });
}

/* ── Helpers ────────────────────────────────────────────────── */
function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function animateNumber(el, target) {
  const duration = 850, start = performance.now(), from = 0;
  function frame(now) {
    const t = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (from + (target - from) * eased).toFixed(1);
    if (t < 1) requestAnimationFrame(frame);
    else el.textContent = target.toFixed(1);
  }
  requestAnimationFrame(frame);
}

let toastTimer;
function showToast(msg) {
  toast.textContent = msg;
  toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.add('hidden'), 3500);
}
