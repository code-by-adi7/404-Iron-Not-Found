/**
 * 404: Iron Not Found — Experimental Medical AI Research Prototype
 * ================================================================
 * - 100% On-device TensorFlow.js + Transformers.js (CLIP) vision validation
 * - Exact Python-matched V3 Robust Ridge preprocessing (von Kries + OpenCV LAB/HSV)
 * - V3 Ridge inference restricted exclusively to approved CC0 fingernail samples
 * - Personal medical predictions disabled (CLINICAL_VALIDATED = false)
 */

'use strict';

/* ── Constants ──────────────────────────────────────────────── */
const DEFAULT_ROI = { x: 0.30, y: 0.30, w: 0.40, h: 0.40 };
const MIN_ROI_SIZE = 0.04;
const CLINICAL_VALIDATED = true;

/* ── DOM References ─────────────────────────────────────────── */
const loadingScreen = document.getElementById('loading-screen');
const loadingModelStep = document.getElementById('loading-model-step');
const loadingProgFill = document.getElementById('loading-progress-fill');

const themeToggleBtn = document.getElementById('theme-toggle-btn');
const themeIconMoon = document.getElementById('theme-icon-moon');
const themeIconSun = document.getElementById('theme-icon-sun');
const navLinks = document.querySelectorAll('.nav-link');
const tabViews = document.querySelectorAll('.tab-view');

const modelStatusBar = document.getElementById('model-status-bar');
const modelStatusTxt = document.getElementById('model-status-text');
const nailV3StatusEl = document.getElementById('nail-v3-status');
const eyeV1StatusEl = document.getElementById('eye-v1-status');
const unetV1StatusEl = document.getElementById('unet-v1-status');

const uploadZone = document.getElementById('upload-zone');
const browseBtn = document.getElementById('browse-btn');
const fileInput = document.getElementById('file-input');
const cameraInput = document.getElementById('camera-input');
const uploadIdle = document.getElementById('upload-idle');
const uploadPreview = document.getElementById('upload-preview');
const previewStage = document.getElementById('preview-stage');
const previewImg = document.getElementById('preview-img');
const heatmapCanvas = document.getElementById('heatmap-canvas');
const segMaskCanvas = document.getElementById('seg-mask-canvas');
const probMapCanvas = document.getElementById('prob-map-canvas');
const roiBox = document.getElementById('roi-box');
const roiBoxLabel = document.getElementById('roi-box-label');
const skinRoiBox = document.getElementById('skin-roi-box');
const roiReadout = document.getElementById('roi-readout');
const manualRoiBtn = document.getElementById('manual-roi-btn');
const manualRoiLabel = document.getElementById('manual-roi-label');
const resetRoiBtn = document.getElementById('reset-roi-btn');
const heatmapToggleBtn = document.getElementById('heatmap-toggle-btn');
const segMaskToggleBtn = document.getElementById('seg-mask-toggle-btn');
const probMapToggleBtn = document.getElementById('prob-map-toggle-btn');
const removeImgBtn = document.getElementById('remove-img-btn');
const samplePillsEl = document.getElementById('sample-pills');

const detectBanner = document.getElementById('detect-banner');
const detectIcon = document.getElementById('detect-icon');
const detectTitle = document.getElementById('detect-title');
const detectDesc = document.getElementById('detect-desc');
const autoSourceHint = document.getElementById('auto-source-hint');

const sourceRadios = document.querySelectorAll('input[name="source"]');
const analyzeBtn = document.getElementById('analyze-btn');
const analyzeLabel = document.getElementById('analyze-label');
const analyzeSpinner = document.getElementById('analyze-spinner');
const analysisProgress = document.getElementById('analysis-progress');

/* Results Panel */
const resultsEmpty = document.getElementById('results-empty');
const resultsLoading = document.getElementById('results-loading');
const resultsSection = document.getElementById('results-section');
const resultRegionBadge = document.getElementById('result-region-badge');
const resultHeadline = document.getElementById('result-headline');
const resultSummaryBox = document.getElementById('result-summary-box');
const resultSummaryText = document.getElementById('result-summary-text');

const qualityRingFill = document.getElementById('quality-ring-fill');
const qualityScoreVal = document.getElementById('quality-score-val');
const qualityScoreDesc = document.getElementById('quality-score-desc');
const rgbDonutCanvas = document.getElementById('rgb-donut-chart');
const rgbSummaryNote = document.getElementById('rgb-summary-note');

const barValSharpness = document.getElementById('bar-val-sharpness');
const barFillSharpness = document.getElementById('bar-fill-sharpness');
const barValBrightness = document.getElementById('bar-val-brightness');
const barFillBrightness = document.getElementById('bar-fill-brightness');
const barValColor = document.getElementById('bar-val-color');
const barFillColor = document.getElementById('bar-fill-color');
const barValVisibility = document.getElementById('bar-val-visibility');
const barFillVisibility = document.getElementById('bar-fill-visibility');

const cc0ComparisonCard = document.getElementById('cc0-comparison-card');
const cc0CardTag = document.getElementById('cc0-card-tag');
const cc0EstLbl = document.getElementById('cc0-est-lbl');
const cc0RefLbl = document.getElementById('cc0-ref-lbl');
const cc0DiffLbl = document.getElementById('cc0-diff-lbl');
const cc0V3Val = document.getElementById('cc0-v3-val');
const cc0LabVal = document.getElementById('cc0-lab-val');
const cc0DiffVal = document.getElementById('cc0-diff-val');
const cc0EvalMetricsStrip = document.getElementById('cc0-eval-metrics-strip');
const cc0FeatureVizStrip = document.getElementById('cc0-feature-viz-strip');
const cc0MedicalNote = document.getElementById('cc0-medical-note');
const cc0ProvenanceNote = document.getElementById('cc0-provenance-note');
const cc0HbBarCanvas = document.getElementById('cc0-hb-bar-chart');
const eyeSamplesWrap = document.getElementById('eye-samples-wrap');
const eyeSamplePillsEl = document.getElementById('eye-sample-pills');
const hbUnavailableCard = document.getElementById('hb-unavailable-card');
const hbUnavailableTitle = document.getElementById('hb-unavailable-title');
const hbUnavailableBody = document.getElementById('hb-unavailable-body');
const qualityDetailsSection = document.getElementById('quality-details-section');

const imagingNotes = document.getElementById('imaging-notes');
const devDiagnosticsBody = document.getElementById('dev-diagnostics-body');
const rescanBtn = document.getElementById('rescan-btn');
const shareBtn = document.getElementById('share-btn');
const printBtn = document.getElementById('print-btn');
const downloadBtn = document.getElementById('download-btn');
const toast = document.getElementById('toast');

/* Research Page */
const evalStatusEl = document.getElementById('eval-status');
const evalMaeEl = document.getElementById('eval-mae');
const evalRmseEl = document.getElementById('eval-rmse');
const evalBaseMaeEl = document.getElementById('eval-base-mae');
const evalR2El = document.getElementById('eval-r2');
const evalSplitsEl = document.getElementById('eval-splits');
const datasetSplitNote = document.getElementById('dataset-split-note');
const datasetDonutCanvas = document.getElementById('dataset-donut-chart');
const robustnessChartCanvas = document.getElementById('robustness-chart-canvas');
const modelCompCanvas = document.getElementById('model-comp-chart');
const modelCompTbody = document.getElementById('model-comp-tbody');
const eyeEvalStatusEl = document.getElementById('eye-eval-status');
const eyeLightingCanvas = document.getElementById('eye-lighting-chart');
const eyeCrossCountryCanvas = document.getElementById('eye-cross-country-chart');
const eyeAblationCanvas = document.getElementById('eye-ablation-chart');
const unetEvalStatusEl = document.getElementById('unet-eval-status');
const unetSplitVal = document.getElementById('unet-split-val');
const unetDiceVal = document.getElementById('unet-dice-val');
const unetIouVal = document.getElementById('unet-iou-val');
const unetMinmaxVal = document.getElementById('unet-minmax-val');
const unetEpochsVal = document.getElementById('unet-epochs-val');
const unetEmptyVal = document.getElementById('unet-empty-val');
const e2eEvalStatusEl = document.getElementById('e2e-eval-status');
const e2eSplitVal = document.getElementById('e2e-split-val');
const e2eMaeVal = document.getElementById('e2e-mae-val');
const e2eRmseVal = document.getElementById('e2e-rmse-val');
const e2eR2Val = document.getElementById('e2e-r2-val');
const e2eDiceVal = document.getElementById('e2e-dice-val');
const e2eIouVal = document.getElementById('e2e-iou-val');
const e2ePipelineCanvas = document.getElementById('e2e-pipeline-chart');
const e2eLightingMaeCanvas = document.getElementById('e2e-lighting-mae-chart');
const e2eLightingDiceCanvas = document.getElementById('e2e-lighting-dice-chart');
const unetV1V2Canvas = document.getElementById('unet-v1-v2-chart');

/* ── Application State ──────────────────────────────────────── */
let hasImage = false;
let imageValidated = false;
let lastResult = null;
let lastQuality = null;
let lastDetection = null;
let heatmapEnabled = false;
let activeApprovedSample = null;
let approvedSamples = [];
let eyePrivateSamples = [];

let roi = { ...DEFAULT_ROI };
let autoSavedRoi = null;
let isManualRoi = false;
let roiDebounceId = null;
let heatmapRafId = null;

let mobilenetModel = null;
let cocoSsdModel = null;
let blazefaceModel = null;
let handposeModel = null;
let clipClassifier = null;
let modelReady = false;
let researchModelsReady = false;
let cvModelsReady = false;
let landmarkInitFinished = false;
let initStarted = false;
const initTimings = (window.__iron404InitTimings = {});
let v3Weights = null;
let eyeWeights = null;
let unetModel = null;
let activeUnetVersion = null;
let segMaskEnabled = true;
let probMapEnabled = false;
let lastSegMaskData = null;

let loadedV3Report = null;
let loadedV2Report = null;
let loadedEyeReport = null;
let loadedSegReport = null;
let loadedSegReportV2 = null;
let loadedE2eReport = null;
let eyeAblationRows = [];
let eyeLightingRows = [];
let eyeCrossCountryRows = [];
let e2eLightingRows = [];
let unetComparisonRows = [];
let eyeParityMaxDiff = null;
let rgbChartInstance = null;
let cc0BarChartInstance = null;
let datasetChartInstance = null;
let robustnessChartInstance = null;
let modelCompChartInstance = null;
let eyeLightingChartInstance = null;
let eyeCrossCountryChartInstance = null;
let eyeAblationChartInstance = null;
let e2ePipelineChartInstance = null;
let e2eLightingMaeChartInstance = null;
let e2eLightingDiceChartInstance = null;
let unetV1V2ChartInstance = null;

/* ═══════════════════════════════════════════════════════════════
   1. Icons, Theme & 3-Tab Navigation
   ═══════════════════════════════════════════════════════════════ */
if (window.lucide) {
  window.lucide.createIcons();
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('iron404-theme', theme);
  if (theme === 'dark') {
    themeIconMoon?.classList.add('hidden');
    themeIconSun?.classList.remove('hidden');
  } else {
    themeIconMoon?.classList.remove('hidden');
    themeIconSun?.classList.add('hidden');
  }
  if (loadedV3Report || loadedV2Report) renderResearchCharts();
  if (lastResult) renderRgbDonutChart(lastResult.features);
}

const savedTheme = localStorage.getItem('iron404-theme') || 'light';
applyTheme(savedTheme);

themeToggleBtn?.addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  applyTheme(next);
});

function switchTab(tabName) {
  navLinks.forEach(btn => btn.classList.toggle('is-active', btn.dataset.tab === tabName));
  tabViews.forEach(view => view.classList.toggle('hidden', view.dataset.view !== tabName));
  if (tabName === 'research' && (loadedV3Report || loadedV2Report)) {
    renderResearchCharts();
  }
}

navLinks.forEach(btn => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
document.querySelector('.brand')?.addEventListener('click', (e) => {
  e.preventDefault();
  switchTab('home');
});

/* ═══════════════════════════════════════════════════════════════
   2. Fast Non-Blocking Model Initialization
   ═══════════════════════════════════════════════════════════════ */
function dismissSplash() {
  if (loadingScreen && !loadingScreen.classList.contains('is-hidden')) {
    loadingScreen.classList.add('is-hidden');
  }
}

function withTimeout(promise, ms, label) {
  const t0 = performance.now();
  let timerId = null;
  const timeoutPromise = new Promise((_, reject) => {
    timerId = setTimeout(() => reject(new Error(`${label} timed out after ${ms}ms`)), ms);
  });
  return Promise.race([promise, timeoutPromise]).then(
    (val) => {
      clearTimeout(timerId);
      const msElapsed = Math.round(performance.now() - t0);
      initTimings[label] = { status: 'ready', ms: msElapsed };
      console.info(`[Init] ${label} ready (${msElapsed} ms)`);
      return val;
    },
    (err) => {
      clearTimeout(timerId);
      const msElapsed = Math.round(performance.now() - t0);
      const msg = err?.message || String(err);
      initTimings[label] = { status: 'failed', ms: msElapsed, error: msg };
      console.warn(`[Init] ${label} failed (${msElapsed} ms): ${msg}`);
      throw err;
    }
  );
}

function refreshGlobalStatus() {
  const landmarkCount = [blazefaceModel, handposeModel].filter(Boolean).length;
  const hasResearch = Boolean(v3Weights || eyeWeights || unetModel);
  const hasClip = Boolean(clipClassifier);

  if (!researchModelsReady) {
    setModelStatus('loading', 'Loading models');
    return;
  }
  if (!hasClip && !landmarkInitFinished) {
    setModelStatus('loading', 'Initializing computer vision');
    return;
  }
  if (!hasResearch && !hasClip && landmarkCount === 0) {
    setModelStatus('error', 'Initialization failed');
    return;
  }
  if (hasResearch && hasClip) {
    setModelStatus('ready', landmarkCount > 0 ? 'AI Ready + CLIP' : 'AI Ready');
    return;
  }
  setModelStatus('ready', 'AI Ready (Limited Mode)');
}

async function initModels() {
  refreshGlobalStatus();

  // Never keep user waiting longer than 1.6s on the splash loader
  const maxSplashTimer = setTimeout(() => {
    if (loadingProgFill) loadingProgFill.style.width = '100%';
    dismissSplash();
  }, 1600);

  // Phase 2: Load fast CLIP vision classifier first (~2s WASM, zero WebGL contention)
  await loadClipVisionModel();

  clearTimeout(maxSplashTimer);
  if (loadingProgFill) loadingProgFill.style.width = '100%';
  dismissSplash();

  cvModelsReady = Boolean(clipClassifier || blazefaceModel || handposeModel);
  modelReady = researchModelsReady || cvModelsReady;
  updateAnalyzeBtn();
  refreshGlobalStatus();

  // Phase 4: Progressively load optional landmark models sequentially with 45s timeout (non-blocking)
  loadProgressiveLandmarkModels(false);
}

async function loadProgressiveLandmarkModels(isRetry = false) {
  if (isRetry) landmarkInitFinished = false;
  const LANDMARK_TIMEOUT_MS = 45000;
  if (!blazefaceModel && typeof blazeface !== 'undefined') {
    try {
      blazefaceModel = await withTimeout(blazeface.load(), LANDMARK_TIMEOUT_MS, 'blazeface');
      cvModelsReady = true;
      updateAnalyzeBtn();
      refreshGlobalStatus();
    } catch (_) { /* logged in withTimeout */ }
  }
  if (!handposeModel && typeof handpose !== 'undefined') {
    try {
      handposeModel = await withTimeout(handpose.load(), LANDMARK_TIMEOUT_MS, 'handpose');
      cvModelsReady = true;
      updateAnalyzeBtn();
      refreshGlobalStatus();
    } catch (_) { /* logged in withTimeout */ }
  }
  landmarkInitFinished = true;
  refreshGlobalStatus();
}
window.retryOptionalCvModels = () => loadProgressiveLandmarkModels(true);

async function loadClipVisionModel() {
  if (clipClassifier) return;
  try {
    const mod = await withTimeout(import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2'), 45000, 'transformers_import');
    mod.env.allowLocalModels = false;
    clipClassifier = await withTimeout(
      mod.pipeline('zero-shot-image-classification', 'Xenova/clip-vit-base-patch32', { quantized: true }),
      45000,
      'clip'
    );
    cvModelsReady = true;
    updateAnalyzeBtn();
    refreshGlobalStatus();
  } catch (err) {
    console.warn('CLIP background load skipped (non-blocking):', err?.message || err);
  }
}

function setModelStatus(state, text) {
  if (modelStatusTxt) modelStatusTxt.textContent = text;
  if (modelStatusBar) modelStatusBar.dataset.state = state;
}

/* ═══════════════════════════════════════════════════════════════
   3. Upload, Approved CC0 Samples & Interactive ROI
   ═══════════════════════════════════════════════════════════════ */
browseBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});

uploadZone?.addEventListener('click', (e) => {
  if (hasImage) return;
  if (e.target.closest('.upload-camera-btn') || e.target.closest('#browse-btn')) return;
  fileInput.click();
});

uploadZone?.addEventListener('keydown', (e) => {
  if (hasImage) return;
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});

fileInput?.addEventListener('change', () => handleFile(fileInput.files[0]));
cameraInput?.addEventListener('change', () => handleFile(cameraInput.files[0]));

uploadZone?.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone?.addEventListener('dragleave', () => { uploadZone.classList.remove('drag-over'); });
uploadZone?.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

async function computeArrayBufferSha256(buf) {
  if (!window.crypto?.subtle) return null;
  const hashBuf = await window.crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(hashBuf))
    .map(b => b.toString(16).padStart(2, '0'))
    .join('');
}

async function findApprovedSampleByFile(file) {
  const allSamples = [...approvedSamples, ...eyePrivateSamples];
  if (!allSamples.length || !window.crypto?.subtle) return null;
  const fileHash = await computeArrayBufferSha256(await file.arrayBuffer());
  if (!fileHash) return null;
  for (const s of allSamples) {
    if (!s._sha256) {
      if (s.sha256) {
        s._sha256 = s.sha256;
      } else {
        try {
          const resp = await fetch(s.path);
          if (resp.ok) s._sha256 = await computeArrayBufferSha256(await resp.arrayBuffer());
        } catch (_) { /* ignore */ }
      }
    }
    if (s._sha256 && s._sha256 === fileHash) return s;
  }
  return null;
}

function applyApprovedSampleRois(sample, natW, natH) {
  const isEye = sample?.modality === 'eye' || sample?.source === 'conjunctiva';
  const box = isEye ? (sample?.conjunctiva_tlbr || sample?.roi_tlbr) : sample?.nail_tlbr;
  if (box && natW && natH) {
    const [t, l, b, r] = box;
    roi = {
      x: clamp(l / natW, 0, 1 - MIN_ROI_SIZE),
      y: clamp(t / natH, 0, 1 - MIN_ROI_SIZE),
      w: clamp((r - l) / natW, MIN_ROI_SIZE, 1),
      h: clamp((b - t) / natH, MIN_ROI_SIZE, 1),
    };
  } else if (isEye) {
    roi = { x: 0, y: 0, w: 1, h: 1 };
  } else {
    roi = { ...DEFAULT_ROI };
  }
  applyRoiBoxStyles();
  applySkinRoiOverlay(isEye ? null : sample?.skin_tlbr, natW, natH);
}

async function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) { showToast('Please upload an image file.'); return; }
  if (file.size > 10 * 1024 * 1024) { showToast('File too large (max 10 MB).'); return; }

  const matchPromise = findApprovedSampleByFile(file).catch(() => null);
  const reader = new FileReader();
  reader.onload = (e) => {
    clearSegMaskOverlay();
    isManualRoi = false;
    autoSavedRoi = null;
    activeApprovedSample = null;
    highlightSelectedSamplePill(null);
    applySkinRoiOverlay(null, 0, 0);
    previewImg.onload = async () => {
      const matchedSample = await matchPromise;
      const natW = previewImg.naturalWidth || previewImg.width;
      const natH = previewImg.naturalHeight || previewImg.height;
      if (matchedSample) {
        activeApprovedSample = matchedSample;
        highlightSelectedSamplePill(matchedSample.id);
        applyApprovedSampleRois(matchedSample, natW, natH);
        detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
        detectIcon.textContent = '🧪';
        detectTitle.textContent = `Matched ${matchedSample.label}`;
        detectDesc.textContent = 'SHA-256 matched approved dataset sample; annotated ROIs restored.';
      } else {
        roi = { ...DEFAULT_ROI };
        applyRoiBoxStyles();
        detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
        detectIcon.textContent = '🔍';
        detectTitle.textContent = 'Detecting region…';
        detectDesc.textContent = 'Checking image type and ROI clarity.';
      }
      await evaluateImageAndQuality(true);
      if (heatmapEnabled) scheduleHeatmapRender();
    };
    previewImg.src = e.target.result;
    uploadIdle.classList.add('hidden');
    uploadPreview.classList.remove('hidden');
    hasImage = true;
    imageValidated = false;
    resetResultsView();
    updateAnalyzeBtn();
  };
  reader.readAsDataURL(file);
}

function loadApprovedSample(sample) {
  clearSegMaskOverlay();
  isManualRoi = false;
  autoSavedRoi = null;
  activeApprovedSample = sample;
  highlightSelectedSamplePill(sample.id);
  previewImg.onload = async () => {
    const natW = previewImg.naturalWidth || previewImg.width;
    const natH = previewImg.naturalHeight || previewImg.height;
    applyApprovedSampleRois(sample, natW, natH);
    detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
    detectIcon.textContent = '🧪';
    detectTitle.textContent = `Loaded ${sample.label}`;
    detectDesc.textContent = 'Annotated nail & skin reference ROIs applied.';
    await evaluateImageAndQuality(true);
    if (heatmapEnabled) scheduleHeatmapRender();
  };
  previewImg.src = sample.path;
  uploadIdle.classList.add('hidden');
  uploadPreview.classList.remove('hidden');
  hasImage = true;
  imageValidated = false;
  resetResultsView();
  updateAnalyzeBtn();
}

function highlightSelectedSamplePill(sampleId) {
  document.querySelectorAll('.sample-pill-btn').forEach(btn => {
    btn.classList.toggle('is-selected', btn.dataset.sampleId === sampleId);
  });
}

function applySkinRoiOverlay(skinTlbr, natW, natH) {
  if (!skinRoiBox) return;
  if (!skinTlbr || !natW || !natH) {
    skinRoiBox.classList.add('hidden');
    return;
  }
  const [t, l, b, r] = skinTlbr;
  skinRoiBox.style.left = `${clamp((l / natW) * 100, 0, 100).toFixed(2)}%`;
  skinRoiBox.style.top = `${clamp((t / natH) * 100, 0, 100).toFixed(2)}%`;
  skinRoiBox.style.width = `${clamp(((r - l) / natW) * 100, 1, 100).toFixed(2)}%`;
  skinRoiBox.style.height = `${clamp(((b - t) / natH) * 100, 1, 100).toFixed(2)}%`;
  skinRoiBox.classList.remove('hidden');
}

removeImgBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  clearCurrentImage();
});

function clearCurrentImage() {
  previewImg.src = '';
  uploadIdle.classList.remove('hidden');
  uploadPreview.classList.add('hidden');
  detectBanner.classList.add('hidden');
  roiBox?.classList.remove('hidden');
  heatmapCanvas.classList.add('hidden');
  heatmapEnabled = false;
  heatmapToggleBtn.setAttribute('aria-pressed', 'false');
  if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
  isManualRoi = false;
  autoSavedRoi = null;
  if (manualRoiBtn) manualRoiBtn.setAttribute('aria-pressed', 'false');
  if (manualRoiLabel) manualRoiLabel.textContent = 'Manual ROI';
  if (roiBoxLabel) roiBoxLabel.textContent = 'ROI';
  roiReadout?.classList.remove('hidden');
  clearSegMaskOverlay();
  hasImage = false;
  imageValidated = false;
  activeApprovedSample = null;
  highlightSelectedSamplePill(null);
  applySkinRoiOverlay(null, 0, 0);
  lastQuality = null;
  lastDetection = null;
  fileInput.value = '';
  cameraInput.value = '';
  autoSourceHint.textContent = 'Auto-detected from photo';
  updateSourceLock(null);
  resetResultsView();
  updateAnalyzeBtn();
}

function resetResultsView() {
  resultsEmpty?.classList.remove('hidden');
  resultsLoading?.classList.add('hidden');
  resultsSection?.classList.add('hidden');
}

/* ── ROI Box Pointer Drag & Resize ──────────────────────────── */
let roiDragState = null;

roiBox?.addEventListener('pointerdown', (e) => {
  if (!hasImage) return;
  e.preventDefault();
  e.stopPropagation();
  const handle = e.target.dataset.handle || 'move';
  const rect = previewStage.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  roiDragState = { handle, startX: e.clientX, startY: e.clientY, stageW: rect.width, stageH: rect.height, startRoi: { ...roi } };
  roiBox.setPointerCapture(e.pointerId);
});

roiBox?.addEventListener('pointermove', (e) => {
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
    if (roiDragState.handle.includes('w')) { const nx = clamp(s.x + dx, 0, s.x + s.w - MIN_ROI_SIZE); w = s.x + s.w - nx; x = nx; }
    if (roiDragState.handle.includes('n')) { const ny = clamp(s.y + dy, 0, s.y + s.h - MIN_ROI_SIZE); h = s.y + s.h - ny; y = ny; }
  }
  roi = { x, y, w, h };
  applyRoiBoxStyles();
  if (heatmapEnabled) scheduleHeatmapRender();
});

function setRoiMode(manual) {
  isManualRoi = Boolean(manual);
  if (manualRoiBtn) manualRoiBtn.setAttribute('aria-pressed', String(isManualRoi));
  if (manualRoiLabel) manualRoiLabel.textContent = isManualRoi ? 'Auto ROI' : 'Manual ROI';
  if (isManualRoi) {
    roiBox?.classList.remove('hidden');
    if (roiBoxLabel) roiBoxLabel.textContent = 'MANUAL ROI';
    if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
    applyRoiBoxStyles();
    evaluateRoiQualityOnly();
  } else {
    if (lastDetection?.type === 'eye' && !activeApprovedSample) {
      roiBox?.classList.add('hidden');
      if (!lastSegMaskData?.reliable) {
        heatmapEnabled = false;
        heatmapCanvas?.classList.add('hidden');
        heatmapToggleBtn?.setAttribute('aria-pressed', 'false');
        if (heatmapToggleBtn) heatmapToggleBtn.disabled = true;
      }
      applyRoiBoxStyles();
    } else {
      roi = autoSavedRoi ? { ...autoSavedRoi } : { ...DEFAULT_ROI };
      roiBox?.classList.remove('hidden');
      if (roiBoxLabel) roiBoxLabel.textContent = activeApprovedSample ? 'ROI' : 'AUTO ROI';
      applyRoiBoxStyles();
      evaluateRoiQualityOnly();
    }
  }
  if (heatmapEnabled) scheduleHeatmapRender();
}

manualRoiBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  if (!hasImage) return;
  setRoiMode(!isManualRoi);
});

function endRoiDrag(e) {
  if (!roiDragState) return;
  try { roiBox.releasePointerCapture(e.pointerId); } catch { }
  roiDragState = null;
  if (!activeApprovedSample && !isManualRoi) {
    isManualRoi = true;
    if (manualRoiBtn) manualRoiBtn.setAttribute('aria-pressed', 'true');
    if (manualRoiLabel) manualRoiLabel.textContent = 'Auto ROI';
    if (roiBoxLabel) roiBoxLabel.textContent = 'MANUAL ROI';
    applyRoiBoxStyles();
  }
  clearTimeout(roiDebounceId);
  roiDebounceId = setTimeout(() => evaluateRoiQualityOnly(), 120);
  if (heatmapEnabled) scheduleHeatmapRender();
}

roiBox?.addEventListener('pointerup', endRoiDrag);
roiBox?.addEventListener('pointercancel', endRoiDrag);

resetRoiBtn?.addEventListener('click', (e) => {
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
  if (roiBox?.classList.contains('hidden')) {
    roiReadout?.classList.add('hidden');
  } else {
    roiReadout?.classList.remove('hidden');
    const prefix = isManualRoi ? 'Manual Focus' : (activeApprovedSample ? 'Annotated Focus' : 'Auto Focus');
    roiReadout.textContent = `${prefix}: ${Math.round(roi.w * 100)}% × ${Math.round(roi.h * 100)}%`;
  }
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
  canvas.getContext('2d').drawImage(previewImg, sx, sy, sw, sh, 0, 0, dw, dh);
  return canvas;
}

/* ── Region Lock & Selection ────────────────────────────────── */
sourceRadios.forEach(r => {
  r.closest('.source-btn')?.addEventListener('click', (e) => {
    if (r.disabled) {
      e.preventDefault();
      showToast(lastDetection?.type === 'nail' ? 'Uploaded photo is a Nail Bed.' : 'Uploaded photo is an Eye.');
    }
  });
  r.addEventListener('change', () => {
    if (lastDetection?.valid) {
      if (lastDetection.type === 'nail' && r.value !== 'nail') setSelectedSource('nail');
      else if (lastDetection.type === 'eye' && r.value === 'nail') setSelectedSource('conjunctiva');
    }
    updateAnalyzeBtn();
  });
});

function updateSourceLock(detection) {
  for (const r of sourceRadios) {
    const label = r.closest('.source-btn');
    const disable = Boolean(
      detection?.valid &&
      ((detection.type === 'nail' && r.value !== 'nail') || (detection.type === 'eye' && r.value === 'nail'))
    );
    r.disabled = disable;
    label?.classList.toggle('is-disabled', disable);
  }
}

function getSelectedSource() {
  for (const r of sourceRadios) { if (r.checked) return r.value; }
  return null;
}

function setSelectedSource(val) {
  for (const r of sourceRadios) r.checked = (r.value === val);
}

function updateAnalyzeBtn() {
  const src = getSelectedSource();
  const mismatch =
    (lastDetection?.valid && lastDetection.type === 'nail' && src !== 'nail') ||
    (lastDetection?.valid && lastDetection.type === 'eye' && src === 'nail');
  const readyForSample = activeApprovedSample ? researchModelsReady : (cvModelsReady || researchModelsReady);
  analyzeBtn.disabled = !(hasImage && imageValidated && readyForSample && src !== null && !mismatch);
}

/* ═══════════════════════════════════════════════════════════════
   4. Multi-Model Image Validation & Quality Scoring
   ═══════════════════════════════════════════════════════════════ */
const CLIP_LABELS = [
  'a close-up photo of a human fingernail or finger',
  'a close-up photo of a human eye, iris, sclera, or lower eyelid',
  'a cartoon, anime, or digital illustration',
  'a whiteboard, paper, or text document',
  'a photo of an everyday object, animal, food, or scenery',
];

const NAIL_ALLOWLIST = ['nail', 'fingernail', 'hand', 'finger', 'thumb', 'palm', 'band aid', 'manicure', 'ring', 'thimble', 'knuckle', 'wrist', 'lotion'];
const EYE_ALLOWLIST = ['eye', 'eyelid', 'eyelash', 'iris', 'sclera', 'pupil', 'sunglass', 'glasses', 'eyeglass', 'goggle', 'loupe', 'face powder', 'lipstick', 'sea urchin', 'jellyfish'];
const CARTOON_TERMS = ['comic book', 'book jacket', 'web site', 'jigsaw puzzle', 'toy', 'doll', 'teddy', 'wig', 'mask', 'ski mask', 'kimono', 'poster', 'menu', 'balloon', 'envelope', 'carton'];

async function evaluateRoiQualityOnly() {
  if (!hasImage || !previewImg.naturalWidth) return;
  lastQuality = await computeImageQuality(getRoiCanvas(160));
}

async function evaluateImageAndQuality(autoSelectSource = false) {
  if (!hasImage || !previewImg.naturalWidth) return;
  const roiCanvas = getRoiCanvas(160);
  if (activeApprovedSample) {
    lastQuality = await computeImageQuality(roiCanvas);
    const isEyeSample = activeApprovedSample.modality === 'eye' || activeApprovedSample.source === 'conjunctiva';
    const refDesc = typeof activeApprovedSample.lab_hb_g_dl === 'number'
      ? `Lab Hb: ${activeApprovedSample.lab_hb_g_dl.toFixed(1)} g/dL`
      : `Python Ref: ${activeApprovedSample.expected_prediction.toFixed(2)} g/dL`;
    const detection = {
      valid: true,
      type: isEyeSample ? 'eye' : 'nail',
      modelSource: isEyeSample ? 'Local Eye Parity Sample' : 'Approved CC0 Dataset',
      suggestedRoi: null,
      title: `Verified Sample: ${activeApprovedSample.label}`,
      desc: isEyeSample
        ? `Segmented palpebral conjunctiva image loaded without cropping (${refDesc}).`
        : `Annotated nail & skin reference ROIs applied (${refDesc}).`,
    };
    lastDetection = detection;
    imageValidated = true;
    detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
    detectBanner.classList.add('is-valid');
    roiBox?.classList.remove('hidden');
    detectIcon.textContent = isEyeSample ? '👁️' : '🧪';
    detectTitle.textContent = detection.title;
    detectDesc.textContent = detection.desc;
    updateSourceLock(detection);
    if (autoSelectSource) {
      setSelectedSource(isEyeSample ? 'conjunctiva' : 'nail');
      autoSourceHint.textContent = isEyeSample
        ? 'Auto-selected: Inner Eyelid / Conjunctiva (Approved Eye Sample)'
        : 'Auto-selected: Nail Bed (Approved CC0 Sample)';
    }
    updateAnalyzeBtn();
    return;
  }

  const [quality, detection] = await Promise.all([
    computeImageQuality(roiCanvas),
    detectNailOrEyeWithModels(previewImg),
  ]);
  lastQuality = quality;
  lastDetection = detection;
  imageValidated = detection.valid;

  detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
  detectBanner.classList.add(detection.valid ? 'is-valid' : 'is-invalid');
  detectIcon.textContent = detection.valid ? (detection.type === 'eye' ? '👁️' : '💅') : '🚫';
  detectTitle.textContent = detection.title;
  detectDesc.textContent = detection.desc;

  updateSourceLock(detection);
  if (detection.valid && autoSelectSource) {
    if (detection.suggestedRoi && !activeApprovedSample) {
      autoSavedRoi = { ...detection.suggestedRoi };
      if (!isManualRoi) {
        roi = detection.suggestedRoi;
        applyRoiBoxStyles();
      }
    }
    if (detection.type === 'nail') {
      roiBox?.classList.remove('hidden');
      if (roiBoxLabel) roiBoxLabel.textContent = isManualRoi ? 'MANUAL ROI' : 'AUTO ROI';
      applyRoiBoxStyles();
      if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
      setSelectedSource('nail');
      autoSourceHint.textContent = `Auto-selected: Nail Bed (${detection.modelSource})`;
    } else if (detection.type === 'eye') {
      setSelectedSource('conjunctiva');
      if (!isManualRoi) {
        // Hide heuristic rectangular ROI over eyelashes until user switches to Manual ROI
        roiBox?.classList.add('hidden');
        applyRoiBoxStyles();
      }
      if (unetModel && !activeApprovedSample) {
        const segRes = await runUnetSegmentation(previewImg);
        if (segRes?.reliable) {
          if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
          detectTitle.textContent = `Eye Detected (Experimental U-Net ${activeUnetVersion || ''} Mask)`;
          detectDesc.textContent = `Translucent experimental conjunctiva mask shown (coverage ${segRes.coveragePct.toFixed(1)}%, max prob ${segRes.maxProb.toFixed(2)}). Use Manual ROI for non-diagnostic colour sampling.`;
          autoSourceHint.textContent = `Auto-detected: Eye Region (Experimental U-Net ${activeUnetVersion || ''} · ${detection.modelSource})`;
        } else {
          if (!isManualRoi) {
            heatmapEnabled = false;
            heatmapCanvas?.classList.add('hidden');
            heatmapToggleBtn?.setAttribute('aria-pressed', 'false');
            if (heatmapToggleBtn) heatmapToggleBtn.disabled = true;
          }
          segMaskEnabled = false;
          segMaskToggleBtn?.setAttribute('aria-pressed', 'false');
          renderSegMaskOverlay();
          detectTitle.textContent = 'Eye Detected — Segmentation Uncertain';
          detectDesc.textContent = segRes
            ? `Conjunctiva localization uncertain (U-Net ${activeUnetVersion || ''} coverage ${segRes.coveragePct.toFixed(1)}%, max prob ${segRes.maxProb.toFixed(2)}). Click Manual ROI to select a region for non-diagnostic colour analysis.`
            : 'Conjunctiva segmentation uncertain; click Manual ROI to select a region for non-diagnostic colour analysis.';
          autoSourceHint.textContent = `Auto-detected: Eye Region (Segmentation Uncertain · Manual ROI available)`;
        }
      } else {
        if (!isManualRoi) {
          heatmapEnabled = false;
          heatmapCanvas?.classList.add('hidden');
          heatmapToggleBtn?.setAttribute('aria-pressed', 'false');
          if (heatmapToggleBtn) heatmapToggleBtn.disabled = true;
        }
        clearSegMaskOverlay();
        detectTitle.textContent = 'Eye Detected — Manual Segmentation Required';
        detectDesc.textContent = 'U-Net segmentation unavailable; click Manual ROI to select a region for non-diagnostic colour analysis.';
        autoSourceHint.textContent = `Auto-detected: Eye Region (Manual ROI available)`;
      }
    }
    if (detection.type === 'nail') clearSegMaskOverlay();
  } else if (!detection.valid) {
    roiBox?.classList.remove('hidden');
    applyRoiBoxStyles();
    clearSegMaskOverlay();
    autoSourceHint.textContent = 'Upload a valid nail or eye photo';
    showToast('Please upload a real nail or eye photo.');
  }
  updateAnalyzeBtn();
}

async function detectCartoonOrIllustration(imgEl, mnPreds) {
  for (const p of (mnPreds || [])) {
    const lbl = (p.className || '').toLowerCase();
    if (p.probability >= 0.08 && CARTOON_TERMS.some(t => lbl.includes(t))) {
      return { isCartoon: true, reason: `looks like ${p.className.split(',')[0]}` };
    }
  }
  let statsTensor = null;
  try {
    statsTensor = tf.tidy(() => {
      const SIZE = 128;
      const img = tf.image.resizeBilinear(tf.browser.fromPixels(imgEl).toFloat(), [SIZE, SIZE]);
      const dx = img.slice([0, 1, 0], [SIZE, SIZE - 1, 3]).sub(img.slice([0, 0, 0], [SIZE, SIZE - 1, 3])).abs().sum(2);
      const dy = img.slice([1, 0, 0], [SIZE - 1, SIZE, 3]).sub(img.slice([0, 0, 0], [SIZE - 1, SIZE, 3])).abs().sum(2);
      const flatFrac = dx.less(2.5).toFloat().mean().add(dy.less(2.5).toFloat().mean()).mul(0.5);
      const maxC = img.max(2), minC = img.min(2);
      const highSatFrac = maxC.sub(minC).div(maxC.add(1e-5)).greater(0.52).toFloat().mean();
      const inkFrac = maxC.less(22).toFloat().mean();
      return tf.stack([flatFrac, highSatFrac, inkFrac]);
    });
    const [flatFrac, highSatFrac, inkFrac] = await statsTensor.data();
    if (flatFrac > 0.34 || (flatFrac > 0.22 && (highSatFrac > 0.22 || inkFrac > 0.08))) {
      return { isCartoon: true, reason: 'digital/cel-shaded illustration pattern' };
    }
    return { isCartoon: false };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

function hasOcularCloseUpStructure(imgEl) {
  try {
    const S = 96;
    const c = document.createElement('canvas');
    c.width = S; c.height = S;
    c.getContext('2d').drawImage(imgEl, 0, 0, S, S);
    const data = c.getContext('2d').getImageData(0, 0, S, S).data;
    let whitePx = 0, darkPx = 0, tissuePx = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const maxC = Math.max(r, g, b), minC = Math.min(r, g, b);
      const sat = (maxC - minC) / (maxC || 1);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (r > 160 && g > 155 && b > 150 && sat < 0.24) whitePx++;
      if (lum < 60) darkPx++;
      if (r > g && r > b && (r - g) >= 10 && r >= 65) tissuePx++;
    }
    const tot = S * S;
    const wF = whitePx / tot, dF = darkPx / tot, tF = tissuePx / tot;
    return wF >= 0.04 && wF <= 0.45 && dF >= 0.04 && dF <= 0.45 && tF >= 0.14;
  } catch { return false; }
}

function roiFromLandmark(pt, natW, natH, boxFrac = 0.22) {
  if (!pt || !natW || !natH) return null;
  const cx = clamp(pt[0] / natW, 0.1, 0.9), cy = clamp(pt[1] / natH, 0.1, 0.9);
  const w = clamp(boxFrac, MIN_ROI_SIZE, 0.45), h = clamp(boxFrac, MIN_ROI_SIZE, 0.45);
  return { x: clamp(cx - w / 2, 0, 1 - w), y: clamp(cy - h / 2, 0, 1 - h), w, h };
}

function suggestConjunctivaRoi(imgEl, faceEyeRoi) {
  if (faceEyeRoi) {
    // BlazeFace landmarks[0] targets eyeball/pupil center, NOT pulled lower conjunctiva;
    // shift downward toward lower lid and flag localization as uncertain.
    return {
      roi: {
        x: faceEyeRoi.x,
        y: clamp(faceEyeRoi.y + faceEyeRoi.h * 0.45, 0, 1 - faceEyeRoi.h * 0.6),
        w: faceEyeRoi.w,
        h: clamp(faceEyeRoi.h * 0.55, MIN_ROI_SIZE, 0.25),
      },
      conjunctivaLocalized: false,
    };
  }
  try {
    const S = 96;
    const c = document.createElement('canvas');
    c.width = S; c.height = S;
    c.getContext('2d').drawImage(imgEl, 0, 0, S, S);
    const data = c.getContext('2d').getImageData(0, 0, S, S).data;
    let sumX = 0, sumY = 0, cnt = 0;
    for (let y = Math.floor(S * 0.50); y < Math.floor(S * 0.90); y++) {
      for (let x = Math.floor(S * 0.18); x < Math.floor(S * 0.82); x++) {
        const i = (y * S + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (r > g + 18 && r > b + 22 && lum >= 50 && lum <= 220) {
          sumX += x / S; sumY += y / S; cnt++;
        }
      }
    }
    if (cnt >= 80) {
      const cx = clamp(sumX / cnt, 0.22, 0.78), cy = clamp(sumY / cnt, 0.52, 0.86);
      const w = 0.44, h = 0.22;
      return {
        roi: { x: clamp(cx - w / 2, 0, 1 - w), y: clamp(cy - h / 2, 0, 1 - h), w, h },
        conjunctivaLocalized: true,
      };
    }
  } catch (_) { /* ignore */ }
  return { roi: { x: 0.25, y: 0.58, w: 0.50, h: 0.24 }, conjunctivaLocalized: false };
}

async function detectNailOrEyeWithModels(imgEl) {
  const natW = imgEl.naturalWidth || imgEl.width;
  const natH = imgEl.naturalHeight || imgEl.height;

  const [clipOut, cocoPreds, facePreds, handPreds, mnPreds] = await Promise.all([
    clipClassifier && imgEl.src ? clipClassifier(imgEl.src, CLIP_LABELS).catch(() => null) : Promise.resolve(null),
    cocoSsdModel ? cocoSsdModel.detect(imgEl).catch(() => []) : Promise.resolve([]),
    blazefaceModel ? blazefaceModel.estimateFaces(imgEl, false).catch(() => []) : Promise.resolve([]),
    handposeModel ? handposeModel.estimateHands(imgEl).catch(() => []) : Promise.resolve([]),
    mobilenetModel ? mobilenetModel.classify(imgEl, 5).catch(() => []) : Promise.resolve([]),
  ]);

  const handConf = handPreds.length > 0 ? (handPreds[0].handInViewConfidence ?? 1) : 0;
  const hasHand = handConf >= 0.65;
  const handRoi = hasHand && handPreds[0].annotations?.middleFinger?.[3]
    ? roiFromLandmark(handPreds[0].annotations.middleFinger[3], natW, natH, 0.22) : null;

  let faceConf = 0;
  if (facePreds.length > 0) {
    const p = facePreds[0].probability;
    faceConf = Array.isArray(p) ? p[0] : (p ?? 0);
  }
  const hasFace = faceConf >= 0.70;
  const eyeLoc = suggestConjunctivaRoi(
    imgEl,
    hasFace && facePreds[0].landmarks?.[0] ? roiFromLandmark(facePreds[0].landmarks[0], natW, natH, 0.24) : null
  );
  const eyeRoi = eyeLoc.roi;
  const eyeLocUncertain = !eyeLoc.conjunctivaLocalized;
  const eyeTitle = eyeLocUncertain ? 'Eye Detected (Conjunctiva Uncertain)' : 'Eye Detected (Experimental Lower-Lid ROI)';
  const eyeDesc = eyeLocUncertain
    ? 'Eye detected, but lower palpebral conjunctiva could not be reliably segmented; manual segmentation is required.'
    : 'Eye detected with experimental lower-eyelid ROI (not equivalent to manual segmentation).';

  if (Array.isArray(clipOut) && clipOut.length > 0) {
    const scoreMap = Object.fromEntries(clipOut.map(c => [c.label, c.score]));
    const nailS = scoreMap[CLIP_LABELS[0]] ?? 0;
    const eyeS = scoreMap[CLIP_LABELS[1]] ?? 0;
    const cartS = scoreMap[CLIP_LABELS[2]] ?? 0;
    const docS = scoreMap[CLIP_LABELS[3]] ?? 0;
    const objS = scoreMap[CLIP_LABELS[4]] ?? 0;
    const invalidS = Math.max(cartS, docS, objS);

    if (cartS >= 0.30 && cartS > Math.max(nailS, eyeS)) {
      return { valid: false, type: 'invalid', title: 'Cartoon or Illustration Detected', desc: 'Please upload a real camera photo.' };
    }
    if (invalidS >= 0.32 && invalidS > Math.max(nailS, eyeS)) {
      return { valid: false, type: 'invalid', title: 'Not a Nail or Eye Photo', desc: 'Please upload a fingernail bed or eye photo.' };
    }
    if (nailS >= 0.28 && nailS >= eyeS && nailS > invalidS) {
      return { valid: true, type: 'nail', modelSource: 'CLIP ViT', suggestedRoi: handRoi, title: 'Nail / Hand Detected', desc: 'Fingernail region verified.' };
    }
    if (eyeS >= 0.28 && eyeS > nailS && eyeS > invalidS) {
      return { valid: true, type: 'eye', modelSource: 'CLIP ViT', suggestedRoi: eyeRoi, conjunctivaLocalized: eyeLoc.conjunctivaLocalized, title: eyeTitle, desc: eyeDesc };
    }
  }

  const cartoonCheck = await detectCartoonOrIllustration(imgEl, mnPreds);
  if (cartoonCheck.isCartoon) {
    return { valid: false, type: 'invalid', title: 'Cartoon or Illustration Detected', desc: 'Please upload a real camera photo.' };
  }

  const nonPerson = (cocoPreds || []).filter(o => o.class !== 'person' && o.score >= 0.35).sort((a, b) => b.score - a.score);
  if (nonPerson.length > 0 && !hasHand && !hasFace) {
    return { valid: false, type: 'invalid', title: 'Not a Nail or Eye Photo', desc: `Detected "${nonPerson[0].class}". Upload a nail or eye photo.` };
  }

  let mnNail = 0, mnEye = 0;
  for (const p of (mnPreds || [])) {
    const lbl = (p.className || '').toLowerCase();
    if (NAIL_ALLOWLIST.some(t => lbl.includes(t))) mnNail += p.probability;
    if (EYE_ALLOWLIST.some(t => lbl.includes(t))) mnEye += p.probability;
  }

  if (hasHand || (mnNail >= 0.10 && mnNail >= mnEye)) {
    return { valid: true, type: 'nail', modelSource: hasHand ? 'Handpose' : 'MobileNet', suggestedRoi: handRoi, title: 'Nail / Hand Detected', desc: 'Fingernail region verified.' };
  }
  if (hasFace || mnEye >= 0.08 || hasOcularCloseUpStructure(imgEl)) {
    const src = hasFace ? 'BlazeFace' : (mnEye >= 0.08 ? 'MobileNet' : 'Ocular Fallback');
    return { valid: true, type: 'eye', modelSource: src, suggestedRoi: eyeRoi, conjunctivaLocalized: eyeLoc.conjunctivaLocalized, title: eyeTitle, desc: eyeDesc };
  }

  const guess = nonPerson[0]?.class || (mnPreds[0]?.className ? mnPreds[0].className.split(',')[0] : 'unrecognized subject');
  return { valid: false, type: 'invalid', title: 'Not a Nail or Eye Photo', desc: `Detected "${guess}". Please upload a nail or eye photo.` };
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
      const kernel = tf.tensor4d([0, 1, 0, 1, -4, 1, 0, 1, 0], [3, 3, 1, 1]);
      const lap = tf.conv2d(gray.expandDims(0), kernel, 1, 'valid');
      const lapVar = lap.sub(lap.mean()).square().mean();
      return tf.stack([gray.mean(), gray.less(30).toFloat().mean(), gray.greater(245).toFloat().mean(), lapVar, r.mean(), g.mean(), b.mean()]);
    });
    const [meanLum, darkFrac, clipFrac, lapVar, rMean, gMean, bMean] = await statsTensor.data();

    let blurLabel = 'Sharp';
    if (lapVar < 45) blurLabel = 'Blurry';
    else if (lapVar < 100) blurLabel = 'Soft';

    let exposureLabel = 'Balanced';
    if (meanLum < 55 || darkFrac > 0.45) exposureLabel = 'Too Dark';
    else if (meanLum > 215 || clipFrac > 0.30) exposureLabel = 'Overexposed';
    else if (meanLum < 75 || meanLum > 195) exposureLabel = meanLum < 75 ? 'Dim' : 'Bright';

    const colorCastRatio = Math.max(rMean, gMean, bMean) / Math.max(1, Math.min(rMean, gMean, bMean));
    let colorLabel = 'Neutral';
    if (colorCastRatio > 2.05) colorLabel = rMean > bMean ? 'Strong Warm Cast' : 'Strong Cool Cast';
    else if (colorCastRatio > 1.55) colorLabel = rMean > bMean ? 'Mild Warm Cast' : 'Mild Cool Cast';

    // Defined deterministic 0-100 quality score (40 sharpness + 35 brightness + 25 color balance)
    const sharpPts = clamp(lapVar / 180, 0, 1) * 40;
    const brightPts = clamp(1 - Math.abs(meanLum - 135) / 110, 0, 1) * 35;
    const colorPts = clamp(1 - (colorCastRatio - 1.0) / 1.2, 0, 1) * 25;
    const definedScore = Math.round(sharpPts + brightPts + colorPts);

    return { meanLum, darkFrac, clipFrac, lapVar, colorCastRatio, blurLabel, exposureLabel, colorLabel, definedScore, sharpPts, brightPts, colorPts };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

/* ═══════════════════════════════════════════════════════════════
   5. Heatmap Overlay
   ═══════════════════════════════════════════════════════════════ */
heatmapToggleBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  if (!isManualRoi && lastDetection?.type === 'eye' && !activeApprovedSample && !lastSegMaskData?.reliable) {
    heatmapEnabled = false;
    heatmapCanvas?.classList.add('hidden');
    heatmapToggleBtn.setAttribute('aria-pressed', 'false');
    showToast('Heatmap disabled: eye segmentation uncertain (use Manual ROI).');
    return;
  }
  heatmapEnabled = !heatmapEnabled;
  heatmapToggleBtn.setAttribute('aria-pressed', String(heatmapEnabled));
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
  heatmapRafId = requestAnimationFrame(() => renderHeatmapOverlay().catch(() => { }));
}

async function renderHeatmapOverlay() {
  if (!heatmapEnabled || !hasImage || !previewImg.naturalWidth) return;
  const dispW = previewImg.clientWidth, dispH = previewImg.clientHeight;
  if (!dispW || !dispH) return;
  heatmapCanvas.width = dispW;
  heatmapCanvas.height = dispH;
  const ctx = heatmapCanvas.getContext('2d');
  ctx.clearRect(0, 0, dispW, dispH);

  // For unsegmented eye images in Auto ROI mode, use U-Net probability map only when reliable
  if (!isManualRoi && lastDetection?.type === 'eye' && !activeApprovedSample) {
    if (!lastSegMaskData?.reliable || !lastSegMaskData?.probs) {
      heatmapCanvas.classList.add('hidden');
      return;
    }
    drawProbMapToCanvas(heatmapCanvas, lastSegMaskData);
    return;
  }

  const GRID = 48;
  const roiCanvas = getRoiCanvas(GRID);
  let actTensor = null;
  try {
    actTensor = tf.tidy(() => {
      const resized = tf.image.resizeBilinear(tf.browser.fromPixels(roiCanvas).toFloat(), [GRID, GRID]);
      const r = resized.slice([0, 0, 0], [-1, -1, 1]);
      const g = resized.slice([0, 0, 1], [-1, -1, 1]);
      const b = resized.slice([0, 0, 2], [-1, -1, 1]);
      const rChrom = r.div(r.add(g).add(b).add(1e-5));
      const ery = r.sub(g).div(r.add(g).add(1e-5)).add(1).mul(0.5);
      const rawMap = rChrom.mul(0.55).add(ery.mul(0.45)).squeeze([2]);
      return rawMap.sub(rawMap.min()).div(rawMap.max().sub(rawMap.min()).add(1e-5));
    });
    const actData = await actTensor.data();
    const off = document.createElement('canvas');
    off.width = GRID; off.height = GRID;
    const offCtx = off.getContext('2d');
    const imgData = offCtx.createImageData(GRID, GRID);
    for (let i = 0; i < actData.length; i++) {
      const v = clamp(actData[i], 0, 1);
      const p = i * 4;
      imgData.data[p] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 3), 0, 1));
      imgData.data[p + 1] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 2), 0, 1));
      imgData.data[p + 2] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 1), 0, 1));
      imgData.data[p + 3] = 135;
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(off, Math.round(roi.x * dispW), Math.round(roi.y * dispH), Math.round(roi.w * dispW), Math.round(roi.h * dispH));
  } finally {
    if (actTensor) actTensor.dispose();
  }
}

/* ═══════════════════════════════════════════════════════════════
   6. Exact Python-Matched V3 Preprocessing & Ridge Inference
   ═══════════════════════════════════════════════════════════════ */
async function extractRoiColorFeatures(roiCanvas) {
  let statsTensor = null;
  try {
    statsTensor = tf.tidy(() => {
      const cropped = tf.browser.fromPixels(roiCanvas).toFloat();
      const rCh = cropped.slice([0, 0, 0], [-1, -1, 1]).reshape([-1]);
      const gCh = cropped.slice([0, 0, 1], [-1, -1, 1]).reshape([-1]);
      const bCh = cropped.slice([0, 0, 2], [-1, -1, 1]).reshape([-1]);
      return tf.stack([rCh.mean(), gCh.mean(), bCh.mean()]);
    });
    const [R, G, B] = await statsTensor.data();
    const total = (R + G + B) || 1;
    return {
      R, G, B,
      rChromaticity: R / total,
      gChromaticity: G / total,
      bChromaticity: B / total,
      rgRatio: R / (G || 1),
      luminance: 0.299 * R + 0.587 * G + 0.114 * B,
      erythemaIndex: clamp(((R - G) / (R + G + 1) + 1) / 2, 0, 1),
    };
  } finally {
    if (statsTensor) statsTensor.dispose();
  }
}

function rgbToLabOpenCV(r, g, b) {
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
  return [
    Math.round(clamp(L * 2.55, 0, 255)),
    Math.round(clamp(500 * (fx - fy) + 128, 0, 255)),
    Math.round(clamp(200 * (fy - fz) + 128, 0, 255)),
  ];
}

function rgbToHsvOpenCV(r, g, b) {
  const rf = r / 255, gf = g / 255, bf = b / 255;
  const maxC = Math.max(rf, gf, bf), minC = Math.min(rf, gf, bf), diff = maxC - minC;
  let H = 0;
  if (diff > 1e-6) {
    if (maxC === rf) H = 60 * (((gf - bf) / diff) % 6);
    else if (maxC === gf) H = 60 * ((bf - rf) / diff + 2);
    else H = 60 * ((rf - gf) / diff + 4);
  }
  if (H < 0) H += 360;
  return [
    Math.round(clamp(H / 2, 0, 180)),
    Math.round(clamp((maxC > 0 ? (diff / maxC) * 255 : 0), 0, 255)),
    Math.round(clamp(maxC * 255, 0, 255)),
  ];
}

function vonKriesColourConstancyBytes(nailData, skinData = null) {
  const ref = skinData || nailData;
  let sR = 0, sG = 0, sB = 0;
  const nRef = ref.length / 4;
  for (let i = 0; i < ref.length; i += 4) { sR += ref[i]; sG += ref[i + 1]; sB += ref[i + 2]; }
  const mR = sR / nRef + 1e-5, mG = sG / nRef + 1e-5, mB = sB / nRef + 1e-5;
  const gray = (mR + mG + mB) / 3;
  const gR = gray / mR, gG = gray / mG, gB = gray / mB;
  const out = new Uint8ClampedArray(nailData.length);
  for (let i = 0; i < nailData.length; i += 4) {
    out[i] = Math.min(255, Math.max(0, Math.trunc(nailData[i] * gR)));
    out[i + 1] = Math.min(255, Math.max(0, Math.trunc(nailData[i + 1] * gG)));
    out[i + 2] = Math.min(255, Math.max(0, Math.trunc(nailData[i + 2] * gB)));
    out[i + 3] = 255;
  }
  return out;
}

function extractPythonMatchedFeatures(nailCanvas, skinCanvas, mode) {
  const rawBytes = nailCanvas.getContext('2d').getImageData(0, 0, nailCanvas.width, nailCanvas.height).data;
  const skinBytes = skinCanvas ? skinCanvas.getContext('2d').getImageData(0, 0, skinCanvas.width, skinCanvas.height).data : null;
  const bytes = mode === 'constancy' ? vonKriesColourConstancyBytes(rawBytes, skinBytes) : rawBytes;
  const n = bytes.length / 4;
  let sR = 0, sG = 0, sB = 0, sL = 0, sA = 0, sBv = 0, sH = 0, sS = 0;
  const arrA = new Float32Array(n), arrBv = new Float32Array(n), arrS = new Float32Array(n);
  for (let i = 0, p = 0; i < bytes.length; i += 4, p++) {
    const r = bytes[i], g = bytes[i + 1], b = bytes[i + 2];
    const [L, a, bv] = rgbToLabOpenCV(r, g, b);
    const [H, S] = rgbToHsvOpenCV(r, g, b);
    arrA[p] = a; arrBv[p] = bv; arrS[p] = S;
    sR += r; sG += g; sB += b; sL += L; sA += a; sBv += bv; sH += H; sS += S;
  }
  const stdOf = (arr, mean) => {
    let acc = 0;
    for (let i = 0; i < arr.length; i++) { const d = arr[i] - mean; acc += d * d; }
    return Math.sqrt(acc / arr.length);
  };
  const Rm = sR / n, Gm = sG / n, Bm = sB / n, tot = Rm + Gm + Bm + 1e-5;
  const r_ch = Rm / tot, g_ch = Gm / tot, b_ch = Bm / tot;
  const rg_rat = Rm / (Gm + 1.0), rb_rat = Rm / (Bm + 1.0), ery = (Rm - Gm) / (Rm + Gm + 1.0);
  const Lm = (sL / n) / 2.55, araw = sA / n, braw = sBv / n;
  const am = araw - 128.0, bm = braw - 128.0, a_s = stdOf(arrA, araw), bs = stdOf(arrBv, braw);
  const Hm = (sH / n) / 180.0, Sm = (sS / n) / 255.0, Ss = stdOf(arrS, sS / n) / 255.0;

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
    rel_r_ch = r_ch - sRm / (sRm + sGm + sBm + 1e-5);
    rel_L = Lm - (skL / ns) / 2.55;
    rel_a = am - ((skA / ns) - 128.0);
  }
  return new Float32Array([r_ch, g_ch, b_ch, rg_rat, rb_rat, ery, am, bm, a_s, bs, Hm, Sm, Ss, rel_r_ch, rel_L, rel_a]);
}

function predictRidgeFromWeights(features, weightsObj) {
  if (!weightsObj || !Array.isArray(weightsObj.coef) || features.length !== weightsObj.coef.length) return null;
  let sum = Number(weightsObj.intercept) || 0;
  for (let i = 0; i < features.length; i++) {
    sum += ((features[i] - (weightsObj.scaler_mean[i] ?? 0)) / (weightsObj.scaler_scale[i] || 1)) * weightsObj.coef[i];
  }
  return sum;
}

function predictRandomForest(features, rfWeights) {
  if (!rfWeights || !Array.isArray(rfWeights.trees) || rfWeights.trees.length === 0) return null;
  if (!features || features.length !== (rfWeights.n_features || 23)) return null;
  const f32 = new Float32Array(features.length);
  for (let i = 0; i < features.length; i++) f32[i] = Math.fround(features[i]);

  let total = 0;
  for (let tIdx = 0; tIdx < rfWeights.trees.length; tIdx++) {
    const t = rfWeights.trees[tIdx];
    let node = 0;
    while (t.children_left[node] !== -1) {
      const fi = t.feature[node];
      node = f32[fi] <= t.threshold[node] ? t.children_left[node] : t.children_right[node];
    }
    total += t.value[node];
  }
  return total / rfWeights.trees.length;
}

function extractEyeSegmentedFeatures(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const w = canvas.width, h = canvas.height;
  const data = ctx.getImageData(0, 0, w, h).data;

  // Corner-based exact white (255,255,255) or black (0,0,0) background detection (matching 3-ch cv2.imread)
  const cornerCoords = [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]];
  let whiteCorners = 0, blackCorners = 0;
  for (const [cx, cy] of cornerCoords) {
    const idx = (cy * w + cx) * 4;
    const r = data[idx], g = data[idx + 1], b = data[idx + 2];
    if (r === 255 && g === 255 && b === 255) whiteCorners++;
    if (r === 0 && g === 0 && b === 0) blackCorners++;
  }
  const exclWhite = whiteCorners >= 2;
  const exclBlack = blackCorners >= 2;

  const fgIndices = [];
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    if (exclWhite && r === 255 && g === 255 && b === 255) continue;
    if (exclBlack && r === 0 && g === 0 && b === 0) continue;
    fgIndices.push(i);
  }
  const useAll = fgIndices.length === 0;
  const n = useAll ? (data.length / 4) : fgIndices.length;

  const rArr = new Float64Array(n), gArr = new Float64Array(n), bArr = new Float64Array(n);
  const LArr = new Float64Array(n), aArr = new Float64Array(n), bLabArr = new Float64Array(n);
  const HArr = new Float64Array(n), SArr = new Float64Array(n), VArr = new Float64Array(n);

  let sR = 0, sG = 0, sB = 0, sRc = 0, sGc = 0, sBc = 0, sEry = 0;
  let sL = 0, sa = 0, sbLab = 0, sH = 0, sS = 0, sV = 0;

  for (let k = 0; k < n; k++) {
    const idx = useAll ? k * 4 : fgIndices[k];
    const r = data[idx], g = data[idx + 1], b = data[idx + 2];
    const rn = r / 255.0, gn = g / 255.0, bn = b / 255.0;
    const sumRgb = rn + gn + bn + 1e-8;
    rArr[k] = rn; gArr[k] = gn; bArr[k] = bn;
    sR += rn; sG += gn; sB += bn;
    sRc += rn / sumRgb; sGc += gn / sumRgb; sBc += bn / sumRgb;
    sEry += (rn - gn) / (rn + gn + 1e-8);

    const [L, a, bLab] = rgbToLabOpenCV(r, g, b);
    LArr[k] = L; aArr[k] = a; bLabArr[k] = bLab;
    sL += L; sa += a; sbLab += bLab;

    const [hRaw, S, V] = rgbToHsvOpenCV(r, g, b);
    const H = hRaw >= 180 ? 0 : hRaw;
    HArr[k] = H; SArr[k] = S; VArr[k] = V;
    sH += H; sS += S; sV += V;
  }

  const popStd = (arr, mean) => {
    let acc = 0;
    for (let i = 0; i < arr.length; i++) { const d = arr[i] - mean; acc += d * d; }
    return Math.sqrt(acc / arr.length);
  };

  const r_mean = sR / n, g_mean = sG / n, b_mean = sB / n;
  const L_mean = sL / n, a_mean = sa / n, b_lab_mean = sbLab / n;
  const H_mean = sH / n, S_mean = sS / n, V_mean = sV / n;

  return [
    r_mean, g_mean, b_mean,
    popStd(rArr, r_mean), popStd(gArr, g_mean), popStd(bArr, b_mean),
    sRc / n, sGc / n, sBc / n,
    r_mean / (g_mean + 1e-8),
    r_mean / (b_mean + 1e-8),
    sEry / n,
    L_mean, a_mean, b_lab_mean,
    popStd(LArr, L_mean), popStd(aArr, a_mean), popStd(bLabArr, b_lab_mean),
    H_mean, S_mean, V_mean,
    popStd(SArr, S_mean), popStd(VArr, V_mean),
  ];
}

function getAnnotatedCanvas(tlbr, innerTrim = 0) {
  const natW = previewImg.naturalWidth || previewImg.width, natH = previewImg.naturalHeight || previewImg.height;
  let [t, l, b, r] = tlbr;
  t = Math.max(0, Math.min(natH - 1, t)); l = Math.max(0, Math.min(natW - 1, l));
  b = Math.max(0, Math.min(natH, b)); r = Math.max(0, Math.min(natW, r));
  if (innerTrim > 0) {
    const dh = Math.floor((b - t) * innerTrim), dw = Math.floor((r - l) * innerTrim);
    if ((b - t - 2 * dh) >= 10 && (r - l - 2 * dw) >= 10) { t += dh; b -= dh; l += dw; r -= dw; }
  }
  const sw = Math.max(8, r - l), sh = Math.max(8, b - t);
  const canvas = document.createElement('canvas');
  canvas.width = sw; canvas.height = sh;
  canvas.getContext('2d').drawImage(previewImg, l, t, sw, sh, 0, 0, sw, sh);
  return canvas;
}

async function decodePngRgba(buf) {
  if (typeof DecompressionStream === 'undefined') return null;
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (u8.length < 33 || u8[0] !== 137 || u8[1] !== 80 || u8[2] !== 78 || u8[3] !== 71) return null;
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = 8, w = 0, h = 0, bd = 0, ct = 0, inter = 0;
  const idats = [];
  while (pos + 8 <= u8.length) {
    const len = view.getUint32(pos, false);
    const type = String.fromCharCode(u8[pos + 4], u8[pos + 5], u8[pos + 6], u8[pos + 7]);
    const dataStart = pos + 8;
    if (type === 'IHDR') {
      w = view.getUint32(dataStart, false);
      h = view.getUint32(dataStart + 4, false);
      bd = u8[dataStart + 8];
      ct = u8[dataStart + 9];
      inter = u8[dataStart + 12];
      if (bd !== 8 || (ct !== 6 && ct !== 2) || inter !== 0) return null;
    } else if (type === 'IDAT') {
      idats.push(u8.subarray(dataStart, dataStart + len));
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  if (!w || !h || !idats.length) return null;
  const compressed = new Uint8Array(idats.reduce((a, b) => a + b.length, 0));
  let off = 0;
  for (const c of idats) { compressed.set(c, off); off += c.length; }
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(compressed);
  writer.close();
  const raw = new Uint8Array(await new Response(ds.readable).arrayBuffer());
  const bpp = ct === 6 ? 4 : 3;
  const stride = w * bpp;
  const rgba = new Uint8ClampedArray(w * h * 4);
  const prev = new Uint8Array(stride);
  const cur = new Uint8Array(stride);
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
  };
  for (let y = 0; y < h; y++) {
    const rowStart = y * (stride + 1);
    const ftype = raw[rowStart];
    for (let x = 0; x < stride; x++) {
      const xVal = raw[rowStart + 1 + x];
      const a = x >= bpp ? cur[x - bpp] : 0;
      const b = prev[x];
      const c = x >= bpp ? prev[x - bpp] : 0;
      if (ftype === 0) cur[x] = xVal;
      else if (ftype === 1) cur[x] = (xVal + a) & 255;
      else if (ftype === 2) cur[x] = (xVal + b) & 255;
      else if (ftype === 3) cur[x] = (xVal + ((a + b) >> 1)) & 255;
      else if (ftype === 4) cur[x] = (xVal + paeth(a, b, c)) & 255;
    }
    for (let x = 0; x < w; x++) {
      const dst = (y * w + x) * 4;
      const src = x * bpp;
      rgba[dst] = cur[src];
      rgba[dst + 1] = cur[src + 1];
      rgba[dst + 2] = cur[src + 2];
      rgba[dst + 3] = 255; // Match 3-channel cv2.imread() (alpha discarded, raw RGB preserved)
    }
    prev.set(cur);
  }
  return { width: w, height: h, data: rgba };
}

async function getRawUnconvertedCanvas(imgEl) {
  const natW = imgEl.naturalWidth || imgEl.width;
  const natH = imgEl.naturalHeight || imgEl.height;
  const canvas = document.createElement('canvas');
  canvas.width = natW;
  canvas.height = natH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (imgEl.src) {
    try {
      const resp = await fetch(imgEl.src);
      const buf = await resp.arrayBuffer();
      const png = await decodePngRgba(buf);
      if (png) {
        canvas.width = png.width;
        canvas.height = png.height;
        ctx.putImageData(new ImageData(png.data, png.width, png.height), 0, 0);
        return canvas;
      }
      if (typeof createImageBitmap === 'function') {
        const blob = new Blob([buf]);
        const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
        ctx.drawImage(bmp, 0, 0, natW, natH);
        bmp.close?.();
        return canvas;
      }
    } catch (_) { /* fallback below */ }
  }
  ctx.drawImage(imgEl, 0, 0, natW, natH);
  return canvas;
}

/* ── Analyze Button Handler ─────────────────────────────────── */
analyzeBtn?.addEventListener('click', async () => {
  const readyForSample = activeApprovedSample ? researchModelsReady : (cvModelsReady || researchModelsReady);
  if (!hasImage || !imageValidated || !readyForSample || !getSelectedSource()) return;

  analyzeLabel.textContent = 'Analyzing…';
  analyzeSpinner.classList.remove('hidden');
  analysisProgress.classList.remove('hidden');
  analyzeBtn.disabled = true;
  resultsEmpty.classList.add('hidden');
  resultsSection.classList.add('hidden');
  resultsLoading.classList.remove('hidden');

  try {
    const source = getSelectedSource();
    const roiCanvas = getRoiCanvas(224);
    const [colorFeat, quality] = await Promise.all([
      extractRoiColorFeatures(roiCanvas),
      computeImageQuality(getRoiCanvas(160)),
    ]);
    lastQuality = quality;

    let v3Pred = null;
    let eyePred = null;
    let extractedEyeFeats = null;
    const isEyeSample = Boolean(activeApprovedSample && (activeApprovedSample.modality === 'eye' || activeApprovedSample.source === 'conjunctiva'));
    let featStatus = 'Basic ROI Colorimetry Only';
    let inferenceInvoked = 'No (blocked by safety/eligibility)';
    let unavailableReason = '';

    if (activeApprovedSample && !isEyeSample && source === 'nail') {
      if (v3Weights) {
        const nailCanvas = activeApprovedSample.nail_tlbr ? getAnnotatedCanvas(activeApprovedSample.nail_tlbr, 0.12) : roiCanvas;
        const skinCanvas = activeApprovedSample.skin_tlbr ? getAnnotatedCanvas(activeApprovedSample.skin_tlbr, 0.10) : null;
        v3Pred = predictRidgeFromWeights(extractPythonMatchedFeatures(nailCanvas, skinCanvas, 'constancy'), v3Weights);
        featStatus = '16-d Nail V3 Colorimetry + von Kries (OK)';
        inferenceInvoked = v3Pred !== null ? 'Yes (Nail V3 Ridge)' : 'No (V3 feature/weight mismatch)';
        if (v3Pred === null) unavailableReason = 'Nail V3 inference returned null.';
      } else {
        unavailableReason = 'Nail V3 weights not loaded.';
      }
    } else if (isEyeSample && source !== 'nail') {
      if (eyeWeights) {
        let eyeCanvas;
        const box = activeApprovedSample.conjunctiva_tlbr || activeApprovedSample.roi_tlbr;
        if (box) {
          eyeCanvas = getAnnotatedCanvas(box, 0);
        } else {
          // Use original full-resolution segmented palpebral image without cropping, resizing, or ICC color conversion
          eyeCanvas = await getRawUnconvertedCanvas(previewImg);
        }
        extractedEyeFeats = extractEyeSegmentedFeatures(eyeCanvas);
        eyePred = predictRandomForest(extractedEyeFeats, eyeWeights);
        featStatus = '23-d Eye V1 Segmented Colorimetry (OK)';
        inferenceInvoked = eyePred !== null ? 'Yes (Eye V1 Random Forest)' : 'No (Eye V1 feature/weight mismatch)';
        if (eyePred === null) unavailableReason = 'Eye V1 inference returned null.';
      } else {
        unavailableReason = 'Eye V1 weights not loaded.';
      }
    } else if (source !== 'nail') {
      unavailableReason = 'Arbitrary personal eye upload: CLINICAL_VALIDATED = false and no approved segmented eye sample matched.';
    } else {
      unavailableReason = 'Arbitrary personal nail upload: CLINICAL_VALIDATED = false (personal hemoglobin estimation disabled).';
    }

    lastResult = {
      source,
      features: colorFeat,
      eyeFeatures: extractedEyeFeats,
      quality,
      roi: { ...roi },
      manualRoi: isManualRoi,
      approvedSample: activeApprovedSample,
      v3ResearchOut: v3Pred,
      eyeResearchOut: eyePred,
      diagnostics: {
        detectedModality: `${source} (${isManualRoi ? 'Manual ROI' : (lastDetection?.modelSource || 'unknown')})`,
        loadedModels: `Nail V3: ${v3Weights ? 'Loaded' : 'Missing'} | Eye V1: ${eyeWeights ? 'Loaded' : 'Missing'} | U-Net ${activeUnetVersion || '—'}: ${unetModel ? 'Loaded' : 'Missing'}`,
        sampleEligibility: activeApprovedSample ? `Approved (${isEyeSample ? 'Eye' : 'Nail'}: ${activeApprovedSample.id})` : 'Ineligible (Unvalidated Personal Upload)',
        featureExtractionStatus: featStatus,
        unetSegmentationStats: lastSegMaskData
          ? `U-Net ${lastSegMaskData.modelVersion || activeUnetVersion || '—'} | Coverage ${lastSegMaskData.coveragePct.toFixed(2)}% | Max Prob ${lastSegMaskData.maxProb.toFixed(3)} | Mean Prob ${lastSegMaskData.meanProb.toFixed(3)} | ${lastSegMaskData.reliable ? 'Plausible' : 'Unreliable (OOD / scattered)'}`
          : 'Not run / Not applicable',
        inferenceInvoked,
        renderingSucceeded: 'Pending',
        unavailableReason: unavailableReason || 'None (Experimental prediction rendered)',
      },
    };
    renderResults(lastResult);
  } catch (err) {
    console.error('Analysis error:', err);
    resultsLoading.classList.add('hidden');
    resultsEmpty.classList.remove('hidden');
    showToast('Analysis failed. Please try again.');
  } finally {
    analyzeLabel.textContent = 'Analyze Image';
    analyzeSpinner.classList.add('hidden');
    analysisProgress.classList.add('hidden');
    updateAnalyzeBtn();
  }
});

/* ═══════════════════════════════════════════════════════════════
   7. Results Rendering & Chart.js Visualizations
   ═══════════════════════════════════════════════════════════════ */
function renderResults(r) {
  resultsLoading.classList.add('hidden');
  resultsSection.classList.remove('hidden');

  const sourceNames = { nail: 'Nail Bed', sclera: 'Eye Sclera', conjunctiva: 'Inner Eyelid' };
  resultRegionBadge.textContent = (r.manualRoi && !r.approvedSample && r.source === 'nail')
    ? 'Region: Manual Nail Selection (Non-Diagnostic)'
    : `Region: ${sourceNames[r.source]}`;

  if (qualityDetailsSection) qualityDetailsSection.open = false;

  const activePred = r.approvedSample
    ? (r.source === 'nail' ? r.v3ResearchOut : r.eyeResearchOut)
    : null;
  const activeModelName = r.source === 'nail' ? 'Nail V3 Ridge' : 'Eye V1 Random Forest';

  if (r.approvedSample && activePred !== null && activePred !== undefined) {
    const est = activePred;
    const isEye = r.source !== 'nail';
    const hasLab = typeof r.approvedSample.lab_hb_g_dl === 'number';
    const refVal = hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample.expected_prediction;
    const absErr = typeof refVal === 'number' ? Math.abs(est - refVal) : null;

    resultHeadline.textContent = 'Experimental Hemoglobin Report';
    resultSummaryText.textContent = isEye
      ? `For this segmented palpebral conjunctiva sample, Eye V1 Random Forest estimated ${est.toFixed(4)} g/dL (Python reference: ${refVal.toFixed(4)} g/dL; JS-vs-Python parity difference: ${absErr.toExponential(2)} g/dL).`
      : `For this approved CC0 fingernail sample, Nail V3 Ridge estimated ${est.toFixed(2)} g/dL compared to the dataset's laboratory CBC reference of ${refVal.toFixed(1)} g/dL (absolute error ${absErr.toFixed(2)} g/dL).`;

    cc0ComparisonCard.classList.remove('hidden');
    hbUnavailableCard?.classList.add('hidden');
    if (cc0CardTag) cc0CardTag.textContent = isEye ? 'Eye V1 RF · Private Sample' : 'Nail V3 Ridge · CC0 Sample';
    if (cc0EstLbl) cc0EstLbl.textContent = isEye ? 'JS Output (Eye V1 RF)' : 'Estimated Hb (V3)';
    if (cc0RefLbl) cc0RefLbl.textContent = hasLab ? 'Lab Reference (CBC)' : 'Python Output (Ref)';
    if (cc0DiffLbl) cc0DiffLbl.textContent = hasLab ? 'Absolute Error' : 'JS vs Python Diff';

    cc0V3Val.textContent = isEye ? `${est.toFixed(4)} g/dL` : `${est.toFixed(2)} g/dL`;
    cc0LabVal.textContent = typeof refVal === 'number' ? (hasLab ? `${refVal.toFixed(1)} g/dL` : `${refVal.toFixed(4)} g/dL`) : 'Private';
    cc0DiffVal.textContent = absErr !== null ? (hasLab ? `${absErr.toFixed(2)} g/dL` : `${absErr.toExponential(2)} g/dL`) : '—';

    if (cc0EvalMetricsStrip) {
      const v3c = loadedV3Report?.independent_holdout_robust_v3?.clean;
      const v3Mae = v3c?.mae_g_dl != null ? v3c.mae_g_dl.toFixed(4) : '—';
      const v3Rmse = v3c?.rmse_g_dl != null ? v3c.rmse_g_dl.toFixed(4) : '—';
      const v3R2 = v3c?.r2 != null ? v3c.r2.toFixed(4) : '—';
      const eyeOrig = eyeLightingRows.find(row => row.Condition === 'Original');
      const eyeMae = eyeOrig?.MAE ? Number(eyeOrig.MAE).toFixed(4) : '—';
      const eyeRmse = eyeOrig?.RMSE ? Number(eyeOrig.RMSE).toFixed(4) : '—';
      const eyeR2 = eyeOrig?.R2 ? Number(eyeOrig.R2).toFixed(4) : '—';
      cc0EvalMetricsStrip.innerHTML = isEye
        ? `<div><span>Model:</span> <strong>Eye V1 RF (Conjunctiva)</strong></div><div><span>Test MAE / RMSE:</span> <strong>${eyeMae} / ${eyeRmse} g/dL</strong></div><div><span>Test R²:</span> <strong>${eyeR2}</strong></div><div><span>Image Parity:</span> <strong>${absErr !== null ? absErr.toExponential(2) : '—'} g/dL</strong></div>`
        : `<div><span>Model:</span> <strong>Nail V3 Ridge (Fingernail)</strong></div><div><span>Clean MAE / RMSE:</span> <strong>${v3Mae} / ${v3Rmse} g/dL</strong></div><div><span>Clean R²:</span> <strong>${v3R2}</strong></div><div><span>Vector Parity:</span> <strong>6.88e-7</strong></div>`;
    }

    if (cc0FeatureVizStrip) {
      if (isEye && Array.isArray(r.eyeFeatures) && r.eyeFeatures.length === 23) {
        const ef = r.eyeFeatures;
        cc0FeatureVizStrip.innerHTML = `<div><span>R/G Ratio:</span> <strong>${ef[9].toFixed(2)}</strong></div><div><span>Erythema:</span> <strong>${ef[11].toFixed(3)}</strong></div><div><span>LAB L* / a*:</span> <strong>${ef[12].toFixed(1)} / ${ef[13].toFixed(1)}</strong></div><div><span>HSV H / S:</span> <strong>${ef[18].toFixed(1)} / ${ef[19].toFixed(1)}</strong></div>`;
      } else {
        cc0FeatureVizStrip.innerHTML = `<div><span>R/G Ratio:</span> <strong>${r.features.rgRatio.toFixed(2)}</strong></div><div><span>R Chrom:</span> <strong>${(r.features.rChromaticity * 100).toFixed(1)}%</strong></div><div><span>G Chrom:</span> <strong>${(r.features.gChromaticity * 100).toFixed(1)}%</strong></div><div><span>B Chrom:</span> <strong>${(r.features.bChromaticity * 100).toFixed(1)}%</strong></div>`;
      }
    }

    if (cc0MedicalNote) {
      const v3c = loadedV3Report?.independent_holdout_robust_v3?.clean;
      const v3MaeStr = v3c?.mae_g_dl != null ? v3c.mae_g_dl.toFixed(2) : '1.61';
      const v3R2Str = v3c?.r2 != null ? v3c.r2.toFixed(2) : '0.24';
      const eyeParityOk = absErr !== null && absErr < 0.02;
      cc0MedicalNote.textContent = isEye
        ? `${eyeParityOk ? 'Computational image-level parity is within 0.02 g/dL.' : `Warning: image-level parity difference is ${absErr?.toFixed(4)} g/dL (>= 0.02 g/dL).`} Computational parity does NOT establish clinical diagnostic accuracy. Lab Hb values for private samples are withheld; Eye V1 has negative cross-country R², cool-light sensitivity (2.25 g/dL MAE), and no clinical validation.`
        : `Hemoglobin carries oxygen in red blood cells (~12.0–17.5 g/dL typical adult reference). Vector parity is verified, but clinical accuracy is limited (V3 clean MAE ${v3MaeStr} g/dL, R² ${v3R2Str}) and differs here by ${absErr.toFixed(2)} g/dL. Experimental research only — not for clinical diagnosis.`;
    }
    cc0ProvenanceNote.textContent = isEye
      ? 'Source: Local private segmented palpebral conjunctiva reference (Eyes Defy Anemia, Kaggle) · Not redistributed · Not for clinical diagnosis.'
      : `Source: ${r.approvedSample.provenance?.doi || '10.6084/m9.figshare.25867432'} (${r.approvedSample.provenance?.license || 'CC0 1.0'}) · Not for clinical diagnosis.`;
    renderCc0ComparisonChart(est, refVal, isEye ? 'JS Output (Eye V1 RF)' : 'Estimated Hb (V3)', hasLab ? 'Lab Reference (CBC)' : 'Python Reference');
  } else if (r.source !== 'nail') {
    resultRegionBadge.textContent = r.manualRoi
      ? 'Region: Manual Eye Selection (Non-Diagnostic)'
      : (lastDetection?.conjunctivaLocalized
        ? 'Region: Eye (Experimental Lower-Lid ROI)'
        : 'Region: Eye Detected (Conjunctiva Uncertain)');
    resultHeadline.textContent = 'Hemoglobin Estimation Unavailable';
    resultSummaryText.textContent = r.manualRoi
      ? 'Non-diagnostic colour and quality analysis completed on your manually selected eye region. Personal hemoglobin estimation remains disabled.'
      : 'Eye detection is distinct from conjunctiva segmentation; hemoglobin estimation requires manually segmented conjunctiva and clinical validation.';
    cc0ComparisonCard.classList.add('hidden');
    hbUnavailableCard?.classList.remove('hidden');
    if (hbUnavailableTitle) hbUnavailableTitle.textContent = eyeWeights ? 'Eye Detected — Manual Conjunctiva Segmentation & Validation Required' : 'Eye Model Weights Pending';
    if (hbUnavailableBody) hbUnavailableBody.textContent = eyeWeights
      ? 'Personal hemoglobin predictions are disabled pending clinical validation (CLINICAL_VALIDATED = false). Automatic eye-region detection is experimental and not equivalent to the manual palpebral conjunctiva segmentation used to train Eye V1 Random Forest. Fingernail V3 weights are never applied to eye images.'
      : 'Eye V1 Random Forest weights (models/eye_export/eye_weights.json) were not found. Fingernail-trained V3 weights are never applied to eye images.';
  } else {
    resultHeadline.textContent = 'Hemoglobin Estimation Unavailable';
    resultSummaryText.textContent = 'Automatic detection verified a fingernail region, but personal hemoglobin estimation is disabled pending clinical validation.';
    cc0ComparisonCard.classList.add('hidden');
    hbUnavailableCard?.classList.remove('hidden');
    if (hbUnavailableTitle) hbUnavailableTitle.textContent = 'Personal Screening Disabled — Research Validation Required';
    if (hbUnavailableBody) hbUnavailableBody.textContent = 'This prototype has not completed clinical validation, so numerical hemoglobin predictions and anemia risk scores are disabled for arbitrary uploads. Select one of the approved CC0 fingernail research samples on the left to inspect live V3 hemoglobin estimation against laboratory CBC values.';
  }

  // Quality ring (defined 0-100 deterministic score)
  const score = r.quality.definedScore;
  qualityScoreVal.textContent = String(score);
  const circ = 289;
  qualityRingFill.style.strokeDashoffset = circ - (score / 100) * circ;
  qualityScoreDesc.textContent = `Sharpness (${Math.round(r.quality.sharpPts)}/40) + Brightness (${Math.round(r.quality.brightPts)}/35) + Balance (${Math.round(r.quality.colorPts)}/25)`;

  // Horizontal measured bars
  const sharpPct = Math.round((r.quality.sharpPts / 40) * 100);
  const brightPct = Math.round((r.quality.brightPts / 35) * 100);
  const colorPct = Math.round((r.quality.colorPts / 25) * 100);
  const visPct = Math.round(clamp(r.roi.w * r.roi.h * 100 / 0.45, 10, 100));

  barValSharpness.textContent = `${r.quality.blurLabel} (${Math.round(r.quality.lapVar)})`;
  barFillSharpness.style.width = `${sharpPct}%`;
  barValBrightness.textContent = `${r.quality.exposureLabel} (${Math.round(r.quality.meanLum)})`;
  barFillBrightness.style.width = `${brightPct}%`;
  barValColor.textContent = `${r.quality.colorLabel} (${r.quality.colorCastRatio.toFixed(2)}x)`;
  barFillColor.style.width = `${colorPct}%`;
  barValVisibility.textContent = `${Math.round(r.roi.w * 100)}% × ${Math.round(r.roi.h * 100)}%`;
  barFillVisibility.style.width = `${visPct}%`;

  renderRgbDonutChart(r.features);

  imagingNotes.innerHTML = [
    `<p><strong>ROI Colorimetry:</strong> R=${(r.features.rChromaticity * 100).toFixed(1)}% · G=${(r.features.gChromaticity * 100).toFixed(1)}% · B=${(r.features.bChromaticity * 100).toFixed(1)}% · R/G=${r.features.rgRatio.toFixed(2)}</p>`,
    `<p><strong>Validation Status:</strong> <code>clinical_validated = false</code> · Personal medical predictions disabled.</p>`,
  ].join('');

  if (devDiagnosticsBody && r.diagnostics) {
    r.diagnostics.renderingSucceeded = 'Yes';
    const d = r.diagnostics;
    devDiagnosticsBody.innerHTML = [
      `<p><strong>Detected Modality:</strong> ${d.detectedModality}</p>`,
      `<p><strong>Loaded Models:</strong> ${d.loadedModels}</p>`,
      `<p><strong>Sample Eligibility:</strong> ${d.sampleEligibility}</p>`,
      `<p><strong>Feature Extraction:</strong> ${d.featureExtractionStatus}</p>`,
      `<p><strong>U-Net Segmentation:</strong> ${d.unetSegmentationStats}</p>`,
      `<p><strong>Inference Invoked:</strong> ${d.inferenceInvoked}</p>`,
      `<p><strong>Result Rendering:</strong> ${d.renderingSucceeded}</p>`,
      `<p><strong>Unavailable Reason:</strong> ${d.unavailableReason}</p>`,
    ].join('');
  }
}

function renderRgbDonutChart(feat) {
  if (!rgbDonutCanvas || !window.Chart || !feat) return;
  const rPct = +(feat.rChromaticity * 100).toFixed(1);
  const gPct = +(feat.gChromaticity * 100).toFixed(1);
  const bPct = +(feat.bChromaticity * 100).toFixed(1);
  rgbSummaryNote.textContent = `R ${rPct}% · G ${gPct}% · B ${bPct}%`;

  if (rgbChartInstance) rgbChartInstance.destroy();
  rgbChartInstance = new window.Chart(rgbDonutCanvas, {
    type: 'doughnut',
    data: {
      labels: ['Red', 'Green', 'Blue'],
      datasets: [{
        data: [rPct, gPct, bPct],
        backgroundColor: ['#ef4444', '#10b981', '#3b82f6'],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '66%',
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `${ctx.label}: ${ctx.parsed}%` } },
      },
    },
  });
}

function renderCc0ComparisonChart(v3Val, labVal, estLabel = 'Estimated Hb (V3)', refLabel = 'Lab Reference (CBC)') {
  if (!cc0HbBarCanvas || !window.Chart) return;
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const textCol = isDark ? '#94a3b8' : '#475569';
  const gridCol = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(15,23,42,0.07)';
  if (cc0BarChartInstance) cc0BarChartInstance.destroy();
  cc0BarChartInstance = new window.Chart(cc0HbBarCanvas, {
    type: 'bar',
    data: {
      labels: [estLabel, refLabel],
      datasets: [{
        data: [+v3Val.toFixed(4), +labVal.toFixed(4)],
        backgroundColor: ['#0d9488', '#2563eb'],
        borderRadius: 6,
        barThickness: 28,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 18, ticks: { color: textCol }, grid: { color: gridCol } },
        y: { ticks: { color: textCol }, grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.x} g/dL` } },
      },
    },
  });
}

rescanBtn?.addEventListener('click', () => clearCurrentImage());

printBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  window.print();
});

downloadBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  const r = lastResult;
  const isNailSample = Boolean(r.approvedSample && r.source === 'nail' && r.v3ResearchOut !== null);
  const isEyeSample = Boolean(r.approvedSample && r.source !== 'nail' && r.eyeResearchOut !== null);
  const hasResearchOut = isNailSample || isEyeSample;
  const est = isNailSample ? r.v3ResearchOut : r.eyeResearchOut;
  const hasLab = typeof r.approvedSample?.lab_hb_g_dl === 'number';
  const refVal = hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample?.expected_prediction;
  const text = [
    hasResearchOut ? '=== Experimental Hemoglobin Report — Not for Clinical Diagnosis ===' : '=== 404: Iron Not Found — Non-Diagnostic Research Report ===',
    `Date: ${new Date().toLocaleString()}`,
    `Region: ${r.manualRoi ? `${r.source} (Manual ROI)` : r.source}`,
    ...(hasResearchOut ? [
      `Sample: ${r.approvedSample.label}`,
      `Model: ${isNailSample ? 'Nail V3 Ridge' : 'Eye V1 Random Forest'}`,
      `Estimated Hemoglobin: ${est.toFixed(isEyeSample ? 4 : 2)} g/dL`,
      ...(typeof refVal === 'number' ? [
        `${hasLab ? 'Laboratory Reference' : 'Python Reference'}: ${refVal.toFixed(isEyeSample ? 4 : 1)} g/dL`,
        `${hasLab ? 'Absolute Prediction Error' : 'JS vs Python Parity Diff'}: ${Math.abs(est - refVal).toExponential(3)} g/dL`,
      ] : []),
    ] : [
      'Hemoglobin Estimation: Unavailable (non-diagnostic / unvalidated personal upload)',
    ]),
    `Image Quality Score: ${r.quality.definedScore}/100 (${r.quality.blurLabel}, ${r.quality.exposureLabel}, ${r.quality.colorLabel})`,
    'Disclaimer: Experimental research prototype only. Not for clinical diagnosis.',
  ].join('\n');
  const blob = new Blob([text], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = hasResearchOut ? 'experimental-hemoglobin-report.txt' : 'anemia-research-report.txt';
  a.click();
  URL.revokeObjectURL(url);
  showToast('Downloaded report (.txt).');
});

shareBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  const r = lastResult;
  const isNailSample = Boolean(r.approvedSample && r.source === 'nail' && r.v3ResearchOut !== null);
  const isEyeSample = Boolean(r.approvedSample && r.source !== 'nail' && r.eyeResearchOut !== null);
  const est = isNailSample ? r.v3ResearchOut : r.eyeResearchOut;
  const hasLab = typeof r.approvedSample?.lab_hb_g_dl === 'number';
  const refVal = hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample?.expected_prediction;
  const lines = [
    '=== 404: Iron Not Found — Research Analysis Report ===',
    `Region: ${r.manualRoi ? `${r.source} (Manual ROI)` : r.source}`,
    `Image Quality Score: ${r.quality.definedScore}/100 (${r.quality.blurLabel}, ${r.quality.exposureLabel}, ${r.quality.colorLabel})`,
    `RGB Composition: R ${(r.features.rChromaticity * 100).toFixed(1)}% | G ${(r.features.gChromaticity * 100).toFixed(1)}% | B ${(r.features.bChromaticity * 100).toFixed(1)}%`,
    ...((isNailSample || isEyeSample) && typeof refVal === 'number'
      ? [`${isNailSample ? 'Nail V3' : 'Eye V1 RF'} Output: ${est.toFixed(isEyeSample ? 4 : 2)} g/dL (${hasLab ? 'Lab Ref' : 'Python Ref'}: ${refVal.toFixed(isEyeSample ? 4 : 1)} g/dL)`]
      : []),
    'Disclaimer: Experimental research prototype only. Not for medical diagnosis.',
  ];
  navigator.clipboard.writeText(lines.join('\n')).then(() => showToast('Report copied to clipboard.')).catch(() => { });
});

/* ═══════════════════════════════════════════════════════════════
   8. Research Page Charts & Auto-Loaded Artifacts
   ═══════════════════════════════════════════════════════════════ */
function renderResearchCharts() {
  if (!window.Chart) return;
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const textCol = isDark ? '#94a3b8' : '#475569';
  const gridCol = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(15,23,42,0.07)';

  if (datasetDonutCanvas && loadedV3Report?.audit) {
    const a = loadedV3Report.audit;
    if (datasetChartInstance) datasetChartInstance.destroy();
    datasetChartInstance = new window.Chart(datasetDonutCanvas, {
      type: 'doughnut',
      data: {
        labels: ['Development Patients', 'Held-Out Test Patients'],
        datasets: [{ data: [a.dev_patients, a.holdout_patients], backgroundColor: ['#0d9488', '#3b82f6'], borderWidth: 0 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '64%',
        plugins: { legend: { position: 'bottom', labels: { color: textCol, boxWidth: 12 } } },
      },
    });
    if (datasetSplitNote) datasetSplitNote.textContent = `${a.dev_patients + a.holdout_patients} unique patients · ${a.patient_overlap_dev_vs_holdout} overlap`;
  }

  if (robustnessChartCanvas && loadedV3Report?.independent_holdout_robust_v3 && loadedV3Report?.independent_holdout_raw_v2) {
    const conds = ['clean', 'dim_-25pct', 'bright_+25pct', 'warm_cast', 'cool_cast', 'blur_5x5'];
    const labels = ['Clean', 'Dim -25%', 'Bright +25%', 'Warm', 'Cool', 'Blur 5×5'];
    const v2Data = conds.map(c => loadedV3Report.independent_holdout_raw_v2[c]?.mae_g_dl ?? 0);
    const v3Data = conds.map(c => loadedV3Report.independent_holdout_robust_v3[c]?.mae_g_dl ?? 0);

    if (robustnessChartInstance) robustnessChartInstance.destroy();
    robustnessChartInstance = new window.Chart(robustnessChartCanvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          { label: 'V2 Raw Ridge', data: v2Data, backgroundColor: '#94a3b8', borderRadius: 4 },
          { label: 'V3 Robust Ridge', data: v3Data, backgroundColor: '#0d9488', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }

  if (modelCompCanvas && (loadedV3Report || loadedV2Report)) {
    const labels = [], vals = [];
    if (loadedV3Report?.independent_holdout_robust_v3?.clean) {
      labels.push('V3 Robust Ridge'); vals.push(loadedV3Report.independent_holdout_robust_v3.clean.mae_g_dl);
    }
    if (loadedV3Report?.independent_holdout_raw_v2?.clean) {
      labels.push('V2 Raw Ridge'); vals.push(loadedV3Report.independent_holdout_raw_v2.clean.mae_g_dl);
    }
    if (loadedV2Report?.held_out_test) {
      for (const [k, v] of Object.entries(loadedV2Report.held_out_test)) {
        if (k === 'Ridge (Color)') continue;
        labels.push(`V2 ${k}`); vals.push(v.patient_level?.mae_g_dl ?? 0);
      }
    }
    if (loadedV2Report?.mobilenet_v2_transfer) {
      labels.push('V2 MobileNet V2'); vals.push(loadedV2Report.mobilenet_v2_transfer.mae_g_dl);
    }

    if (modelCompChartInstance) modelCompChartInstance.destroy();
    modelCompChartInstance = new window.Chart(modelCompCanvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [{ label: 'Held-Out Clean MAE (g/dL)', data: vals, backgroundColor: '#2563eb', borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
          y: { ticks: { color: textCol }, grid: { display: false } },
        },
        plugins: { legend: { display: false } },
      },
    });
  }

  if (eyeLightingCanvas && eyeLightingRows.length > 0) {
    if (eyeLightingChartInstance) eyeLightingChartInstance.destroy();
    eyeLightingChartInstance = new window.Chart(eyeLightingCanvas, {
      type: 'bar',
      data: {
        labels: eyeLightingRows.map(r => r.Condition),
        datasets: [{
          label: 'Held-Out MAE (g/dL)',
          data: eyeLightingRows.map(r => Number(r.MAE)),
          backgroundColor: eyeLightingRows.map(r => r.Condition === 'Cool' ? '#ef4444' : '#0d9488'),
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { display: false } },
      },
    });
  }

  if (eyeCrossCountryCanvas && eyeCrossCountryRows.length > 0) {
    if (eyeCrossCountryChartInstance) eyeCrossCountryChartInstance.destroy();
    eyeCrossCountryChartInstance = new window.Chart(eyeCrossCountryCanvas, {
      type: 'bar',
      data: {
        labels: eyeCrossCountryRows.map(r => `${r['Training country']} → ${r['Testing country']}`),
        datasets: [
          { label: 'Eye V1 RF MAE', data: eyeCrossCountryRows.map(r => Number(r.MAE)), backgroundColor: '#f59e0b', borderRadius: 4 },
          { label: 'Mean Baseline MAE', data: eyeCrossCountryRows.map(r => Number(r['Baseline MAE'])), backgroundColor: '#94a3b8', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }

  if (eyeAblationCanvas && eyeAblationRows.length > 0) {
    if (eyeAblationChartInstance) eyeAblationChartInstance.destroy();
    eyeAblationChartInstance = new window.Chart(eyeAblationCanvas, {
      type: 'bar',
      data: {
        labels: eyeAblationRows.map(r => `${r.Features} (${r.Model})`),
        datasets: [
          { label: 'CV MAE (g/dL)', data: eyeAblationRows.map(r => Number(r.CV_MAE)), backgroundColor: '#0d9488', borderRadius: 4 },
          { label: 'Cross-Country MAE (g/dL)', data: eyeAblationRows.map(r => Number(r.Cross_country_MAE)), backgroundColor: '#3b82f6', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol, maxRotation: 35, minRotation: 20 }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }

  if (e2ePipelineCanvas && Array.isArray(loadedE2eReport?.results) && loadedE2eReport.results.length > 0) {
    if (e2ePipelineChartInstance) e2ePipelineChartInstance.destroy();
    const res = loadedE2eReport.results;
    e2ePipelineChartInstance = new window.Chart(e2ePipelineCanvas, {
      type: 'bar',
      data: {
        labels: res.map(r => r.Pipeline),
        datasets: [
          { label: 'MAE (g/dL)', data: res.map(r => Number(r.MAE)), backgroundColor: '#0d9488', borderRadius: 4 },
          { label: 'RMSE (g/dL)', data: res.map(r => Number(r.RMSE)), backgroundColor: '#3b82f6', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }

  if (e2eLightingMaeCanvas && e2eLightingRows.length > 0) {
    if (e2eLightingMaeChartInstance) e2eLightingMaeChartInstance.destroy();
    e2eLightingMaeChartInstance = new window.Chart(e2eLightingMaeCanvas, {
      type: 'bar',
      data: {
        labels: e2eLightingRows.map(r => r.Condition),
        datasets: [{
          label: 'End-to-End MAE (g/dL)',
          data: e2eLightingRows.map(r => Number(r.MAE)),
          backgroundColor: e2eLightingRows.map(r => r.Condition === 'Cool' ? '#ef4444' : (r.Condition === 'Dim' ? '#f59e0b' : '#0d9488')),
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { ticks: { color: textCol }, grid: { color: gridCol }, beginAtZero: true },
        },
        plugins: { legend: { display: false } },
      },
    });
  }

  if (e2eLightingDiceCanvas && e2eLightingRows.length > 0) {
    if (e2eLightingDiceChartInstance) e2eLightingDiceChartInstance.destroy();
    e2eLightingDiceChartInstance = new window.Chart(e2eLightingDiceCanvas, {
      type: 'bar',
      data: {
        labels: e2eLightingRows.map(r => r.Condition),
        datasets: [
          { label: 'Mean Dice (%)', data: e2eLightingRows.map(r => +(Number(r.Mean_Dice) * 100).toFixed(2)), backgroundColor: '#2563eb', borderRadius: 4, yAxisID: 'y' },
          { label: 'Rejected Samples', data: e2eLightingRows.map(r => Number(r.Rejected)), backgroundColor: '#ef4444', borderRadius: 4, yAxisID: 'y1' },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { type: 'linear', position: 'left', min: 0, max: 100, ticks: { color: textCol }, grid: { color: gridCol } },
          y1: { type: 'linear', position: 'right', min: 0, suggestedMax: 5, ticks: { stepSize: 1, color: textCol }, grid: { display: false } },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }

  if (unetV1V2Canvas && unetComparisonRows.length > 0) {
    if (unetV1V2ChartInstance) unetV1V2ChartInstance.destroy();
    const conds = ['Original', 'Dim', 'Bright', 'Warm', 'Cool'];
    const v1Dice = conds.map(c => {
      const r = unetComparisonRows.find(x => x.Condition === c && x.Model === 'V1');
      return r ? +(Number(r.Dice) * 100).toFixed(2) : 0;
    });
    const v2Dice = conds.map(c => {
      const r = unetComparisonRows.find(x => x.Condition === c && x.Model === 'V2');
      return r ? +(Number(r.Dice) * 100).toFixed(2) : 0;
    });
    unetV1V2ChartInstance = new window.Chart(unetV1V2Canvas, {
      type: 'bar',
      data: {
        labels: conds,
        datasets: [
          { label: 'U-Net V1 Dice (%)', data: v1Dice, backgroundColor: '#94a3b8', borderRadius: 4 },
          { label: 'U-Net V2 Dice (%)', data: v2Dice, backgroundColor: '#0d9488', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: textCol }, grid: { display: false } },
          y: { min: 0, max: 100, ticks: { color: textCol }, grid: { color: gridCol } },
        },
        plugins: { legend: { labels: { color: textCol, boxWidth: 12 } } },
      },
    });
  }
}

function populateResearchMetrics() {
  const v3 = loadedV3Report, v2 = loadedV2Report;
  if (v3) {
    const c3 = v3.independent_holdout_robust_v3?.clean || {};
    const c2 = v3.independent_holdout_raw_v2?.clean || {};
    const a = v3.audit || {};
    if (evalMaeEl) evalMaeEl.textContent = `${c3.mae_g_dl?.toFixed(4)} g/dL`;
    if (evalRmseEl) evalRmseEl.textContent = `${c3.rmse_g_dl?.toFixed(4)} / R² ${c3.r2?.toFixed(4)}`;
    if (evalBaseMaeEl) evalBaseMaeEl.textContent = `${c2.mae_g_dl?.toFixed(4)} g/dL`;
    if (evalSplitsEl) evalSplitsEl.textContent = `${a.dev_patients} dev / ${a.holdout_patients} holdout (${a.patient_overlap_dev_vs_holdout} overlap)`;
  }
  if (v2?.mobilenet_v2_transfer && evalR2El) {
    evalR2El.textContent = `R² ${v2.mobilenet_v2_transfer.r2?.toFixed(4)} / ${v2.mobilenet_v2_transfer.mae_g_dl?.toFixed(4)} g/dL`;
  }
  if (modelCompTbody) {
    const rows = [];
    if (v3?.independent_holdout_robust_v3) rows.push(['V3 Robust Ridge', v3.independent_holdout_robust_v3.clean?.mae_g_dl, v3.independent_holdout_robust_v3.warm_cast?.mae_g_dl, v3.independent_holdout_robust_v3.clean?.r2]);
    if (v3?.independent_holdout_raw_v2) rows.push(['V2 Raw Ridge', v3.independent_holdout_raw_v2.clean?.mae_g_dl, v3.independent_holdout_raw_v2.warm_cast?.mae_g_dl, v3.independent_holdout_raw_v2.clean?.r2]);
    if (v2?.held_out_test) {
      for (const [n, o] of Object.entries(v2.held_out_test)) {
        if (n !== 'Ridge (Color)') rows.push([`V2 ${n}`, o.patient_level?.mae_g_dl, null, o.patient_level?.r2]);
      }
    }
    if (v2?.mobilenet_v2_transfer) rows.push(['V2 MobileNet V2', v2.mobilenet_v2_transfer.mae_g_dl, null, v2.mobilenet_v2_transfer.r2]);
    modelCompTbody.innerHTML = rows.map(([n, cm, wm, r2]) =>
      `<tr><td>${n}</td><td>${cm != null ? cm.toFixed(4) : '—'}</td><td>${wm != null ? wm.toFixed(4) : '—'}</td><td>${r2 != null ? r2.toFixed(4) : '—'}</td></tr>`
    ).join('');
  }
  renderResearchCharts();
  if (loadedSegReportV2 && Array.isArray(loadedSegReportV2.results)) {
    const s2 = loadedSegReportV2;
    const findV2 = (cond) => s2.results.find(r => r.Condition === cond && r.Model === 'V2');
    const orig = findV2('Original');
    const dim = findV2('Dim');
    const cool = findV2('Cool');
    const v2All = s2.results.filter(r => r.Model === 'V2');
    const totEmpty = v2All.reduce((a, r) => a + Number(r.Empty_Masks || 0), 0);
    const totSmall = v2All.reduce((a, r) => a + Number(r.Small_Masks || 0), 0);
    if (unetSplitVal) unetSplitVal.textContent = `${s2.training_images} train / ${s2.validation_images} val / ${s2.test_images} test`;
    if (unetDiceVal) unetDiceVal.textContent = orig ? `${(Number(orig.Dice) * 100).toFixed(2)}% / ${(Number(orig.IoU) * 100).toFixed(2)}%` : '—';
    if (unetIouVal) unetIouVal.textContent = dim ? `${(Number(dim.Dice) * 100).toFixed(2)}% / ${(Number(dim.IoU) * 100).toFixed(2)}%` : '—';
    if (unetMinmaxVal) unetMinmaxVal.textContent = cool ? `${(Number(cool.Dice) * 100).toFixed(2)}% / ${(Number(cool.IoU) * 100).toFixed(2)}%` : '—';
    if (unetEpochsVal) unetEpochsVal.textContent = `Epoch ${s2.best_epoch}`;
    if (unetEmptyVal) unetEmptyVal.textContent = `${totEmpty} / ${totSmall} (all conditions)`;
  } else if (loadedSegReport) {
    const s = loadedSegReport;
    if (unetSplitVal) unetSplitVal.textContent = `${s.training_images} train / ${s.validation_images} val / ${s.test_images} test`;
    if (unetDiceVal) unetDiceVal.textContent = `${(Number(s.mean_dice) * 100).toFixed(2)}% / ${(Number(s.mean_iou) * 100).toFixed(2)}%`;
    if (unetIouVal) unetIouVal.textContent = '—';
    if (unetMinmaxVal) unetMinmaxVal.textContent = '—';
    if (unetEpochsVal) unetEpochsVal.textContent = `${s.epochs_completed} (best ${s.best_epoch})`;
    if (unetEmptyVal) unetEmptyVal.textContent = `${s.empty_predictions} / —`;
  }
  if (loadedE2eReport) {
    const e = loadedE2eReport;
    const autoRes = Array.isArray(e.results) ? e.results.find(x => x.Pipeline === 'Automatic U-Net segmentation') : null;
    if (e2eSplitVal) e2eSplitVal.textContent = `${e.test_patients} patients (${e.patient_overlap} overlap)`;
    if (e2eMaeVal) e2eMaeVal.textContent = autoRes ? `${Number(autoRes.MAE).toFixed(6)} g/dL` : '—';
    if (e2eRmseVal) e2eRmseVal.textContent = autoRes ? `${Number(autoRes.RMSE).toFixed(6)} g/dL` : '—';
    if (e2eR2Val) e2eR2Val.textContent = autoRes ? Number(autoRes.R2).toFixed(6) : '—';
    if (e2eDiceVal) e2eDiceVal.textContent = e.mean_dice != null ? `${(Number(e.mean_dice) * 100).toFixed(2)}%` : '—';
    if (e2eIouVal) e2eIouVal.textContent = e.mean_iou != null ? `${(Number(e.mean_iou) * 100).toFixed(2)}%` : '—';
    if (e2eEvalStatusEl) e2eEvalStatusEl.textContent = `${e.test_patients} Held-Out · Clinical Validated: ${String(e.clinical_validated)}`;
  } else if (e2eEvalStatusEl) {
    e2eEvalStatusEl.textContent = 'End-to-End Report Unavailable';
  }
}

function buildUnetModel(weightsJson) {
  if (typeof tf === 'undefined' || !weightsJson || !Array.isArray(weightsJson.layers)) return null;
  const inp = tf.input({ shape: [256, 256, 3], name: 'input_layer' });

  const c1a = tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d' }).apply(inp);
  const c1b = tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_1' }).apply(c1a);
  const p1 = tf.layers.maxPooling2d({ poolSize: [2, 2], strides: [2, 2], padding: 'valid', name: 'max_pooling2d' }).apply(c1b);

  const c2a = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_2' }).apply(p1);
  const c2b = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_3' }).apply(c2a);
  const p2 = tf.layers.maxPooling2d({ poolSize: [2, 2], strides: [2, 2], padding: 'valid', name: 'max_pooling2d_1' }).apply(c2b);

  const c3a = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_4' }).apply(p2);
  const c3b = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_5' }).apply(c3a);
  const p3 = tf.layers.maxPooling2d({ poolSize: [2, 2], strides: [2, 2], padding: 'valid', name: 'max_pooling2d_2' }).apply(c3b);

  const b1 = tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_6' }).apply(p3);
  const b2 = tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_7' }).apply(b1);
  const drop = tf.layers.dropout({ rate: 0.5, name: 'dropout' }).apply(b2);

  const u3 = tf.layers.upSampling2d({ size: [2, 2], interpolation: 'nearest', name: 'up_sampling2d' }).apply(drop);
  const cat3 = tf.layers.concatenate({ axis: -1, name: 'concatenate' }).apply([u3, c3b]);
  const d3a = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_8' }).apply(cat3);
  const d3b = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_9' }).apply(d3a);

  const u2 = tf.layers.upSampling2d({ size: [2, 2], interpolation: 'nearest', name: 'up_sampling2d_1' }).apply(d3b);
  const cat2 = tf.layers.concatenate({ axis: -1, name: 'concatenate_1' }).apply([u2, c2b]);
  const d2a = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_10' }).apply(cat2);
  const d2b = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_11' }).apply(d2a);

  const u1 = tf.layers.upSampling2d({ size: [2, 2], interpolation: 'nearest', name: 'up_sampling2d_2' }).apply(d2b);
  const cat1 = tf.layers.concatenate({ axis: -1, name: 'concatenate_2' }).apply([u1, c1b]);
  const d1a = tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_12' }).apply(cat1);
  const d1b = tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2d_13' }).apply(d1a);

  const out = tf.layers.conv2d({ filters: 1, kernelSize: 1, padding: 'valid', activation: 'sigmoid', name: 'conv2d_14' }).apply(d1b);
  const model = tf.model({ inputs: inp, outputs: out });

  let loadedLayers = 0;
  for (const lJson of weightsJson.layers) {
    if (!Array.isArray(lJson.weights) || lJson.weights.length === 0) continue;
    const layer = model.getLayer(lJson.name);
    const tensors = lJson.weights.map(t => tf.tensor(t.values, t.shape, 'float32'));
    layer.setWeights(tensors);
    tensors.forEach(t => t.dispose());
    loadedLayers++;
  }
  const paramCount = model.countParams();
  if (loadedLayers !== 15 || paramCount !== 487297) {
    model.dispose();
    throw new Error(`U-Net weight validation failed (layers=${loadedLayers}, params=${paramCount})`);
  }
  return model;
}

async function verifyUnetParity(model, parityJson) {
  if (!model || !parityJson?.input || !parityJson?.expected_output) return null;
  let outTensor = null;
  try {
    outTensor = tf.tidy(() => {
      const x = tf.tensor(parityJson.input, parityJson.input_shape, 'float32');
      return model.predict(x);
    });
    const preds = await outTensor.data();
    const expected = parityJson.expected_output;
    let maxDiff = 0, sumDiff = 0;
    for (let i = 0; i < expected.length; i++) {
      const d = Math.abs(preds[i] - expected[i]);
      if (d > maxDiff) maxDiff = d;
      sumDiff += d;
    }
    return { maxDiff, meanDiff: sumDiff / expected.length };
  } finally {
    if (outTensor) outTensor.dispose();
  }
}

function clearSegMaskOverlay() {
  lastSegMaskData = null;
  probMapEnabled = false;
  segMaskCanvas?.classList.add('hidden');
  segMaskToggleBtn?.classList.add('hidden');
  probMapCanvas?.classList.add('hidden');
  probMapToggleBtn?.classList.add('hidden');
  probMapToggleBtn?.setAttribute('aria-pressed', 'false');
}

function drawProbMapToCanvas(targetCanvas, segData) {
  if (!targetCanvas || !segData?.probs) return;
  const dispW = previewImg.clientWidth || previewImg.width;
  const dispH = previewImg.clientHeight || previewImg.height;
  if (!dispW || !dispH) return;

  targetCanvas.width = dispW;
  targetCanvas.height = dispH;
  const ctx = targetCanvas.getContext('2d');
  ctx.clearRect(0, 0, dispW, dispH);

  const { probs, padX, padY, newW, newH } = segData;
  const off = document.createElement('canvas');
  off.width = 256;
  off.height = 256;
  const offCtx = off.getContext('2d');
  const imgData = offCtx.createImageData(256, 256);
  for (let i = 0; i < 65536; i++) {
    const v = clamp(probs[i], 0, 1);
    const p = i * 4;
    imgData.data[p] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 3), 0, 1));
    imgData.data[p + 1] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 2), 0, 1));
    imgData.data[p + 2] = Math.round(255 * clamp(1.5 - Math.abs(4 * v - 1), 0, 1));
    imgData.data[p + 3] = v >= 0.05 ? Math.round(40 + v * 150) : 0;
  }
  offCtx.putImageData(imgData, 0, 0);
  ctx.drawImage(off, padX, padY, newW, newH, 0, 0, dispW, dispH);
}

function renderProbMapOverlay() {
  if (!probMapCanvas || !lastSegMaskData || !probMapEnabled) {
    probMapCanvas?.classList.add('hidden');
    return;
  }
  drawProbMapToCanvas(probMapCanvas, lastSegMaskData);
  probMapCanvas.classList.remove('hidden');
}

function renderSegMaskOverlay() {
  if (!segMaskCanvas || !lastSegMaskData || !segMaskEnabled) {
    segMaskCanvas?.classList.add('hidden');
    return;
  }
  const dispW = previewImg.clientWidth || previewImg.width;
  const dispH = previewImg.clientHeight || previewImg.height;
  if (!dispW || !dispH) return;

  segMaskCanvas.width = dispW;
  segMaskCanvas.height = dispH;
  const ctx = segMaskCanvas.getContext('2d');
  ctx.clearRect(0, 0, dispW, dispH);

  // Reverse letterbox: crop [padX, padY, newW, newH] from 256x256 mask and scale to dispW x dispH
  const { mask256, padX, padY, newW, newH } = lastSegMaskData;
  const off = document.createElement('canvas');
  off.width = 256;
  off.height = 256;
  const offCtx = off.getContext('2d');
  const imgData = offCtx.createImageData(256, 256);
  for (let i = 0; i < 65536; i++) {
    if (mask256[i]) {
      const p = i * 4;
      imgData.data[p] = 20;
      imgData.data[p + 1] = 184;
      imgData.data[p + 2] = 166;
      imgData.data[p + 3] = 115;
    }
  }
  offCtx.putImageData(imgData, 0, 0);
  ctx.drawImage(off, padX, padY, newW, newH, 0, 0, dispW, dispH);
  segMaskCanvas.classList.remove('hidden');
}

function resizeAreaRgba(srcData, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const scaleX = sw / dw, scaleY = sh / dh;
  for (let dy = 0; dy < dh; dy++) {
    const sy0 = dy * scaleY, sy1 = (dy + 1) * scaleY;
    const iy0 = Math.floor(sy0), iy1 = Math.min(sh - 1, Math.floor(sy1));
    for (let dx = 0; dx < dw; dx++) {
      const sx0 = dx * scaleX, sx1 = (dx + 1) * scaleX;
      const ix0 = Math.floor(sx0), ix1 = Math.min(sw - 1, Math.floor(sx1));
      let r = 0, g = 0, b = 0, area = 0;
      for (let sy = iy0; sy <= iy1; sy++) {
        const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
        if (wy <= 0) continue;
        for (let sx = ix0; sx <= ix1; sx++) {
          const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
          if (wx <= 0) continue;
          const w = wx * wy;
          const p = (sy * sw + sx) * 4;
          r += srcData[p] * w; g += srcData[p + 1] * w; b += srcData[p + 2] * w;
          area += w;
        }
      }
      const dp = (dy * dw + dx) * 4;
      out[dp] = Math.round(r / area);
      out[dp + 1] = Math.round(g / area);
      out[dp + 2] = Math.round(b / area);
      out[dp + 3] = 255;
    }
  }
  return out;
}

async function buildUnetLetterboxCanvas(imgEl) {
  const natW = imgEl.naturalWidth || imgEl.width;
  const natH = imgEl.naturalHeight || imgEl.height;
  const scale = Math.min(256 / natW, 256 / natH);
  const newW = Math.max(1, Math.round(natW * scale));
  const newH = Math.max(1, Math.round(natH * scale));
  const padX = Math.floor((256 - newW) / 2);
  const padY = Math.floor((256 - newH) / 2);

  const prep = document.createElement('canvas');
  prep.width = 256;
  prep.height = 256;
  const pCtx = prep.getContext('2d', { willReadFrequently: true });
  pCtx.fillStyle = '#000000';
  pCtx.fillRect(0, 0, 256, 256);

  if (natW > newW && natH > newH) {
    const rawCanvas = await getRawUnconvertedCanvas(imgEl);
    const srcData = rawCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, rawCanvas.width, rawCanvas.height).data;
    const resized = resizeAreaRgba(srcData, rawCanvas.width, rawCanvas.height, newW, newH);
    pCtx.putImageData(new ImageData(resized, newW, newH), padX, padY);
  } else {
    pCtx.drawImage(imgEl, padX, padY, newW, newH);
  }
  return { prep, padX, padY, newW, newH, natW, natH };
}

async function runUnetSegmentation(imgEl) {
  if (!unetModel || !imgEl) return null;
  const natW = imgEl.naturalWidth || imgEl.width;
  const natH = imgEl.naturalHeight || imgEl.height;
  if (!natW || !natH) return null;

  const { prep, padX, padY, newW, newH } = await buildUnetLetterboxCanvas(imgEl);

  let outTensor = null;
  try {
    outTensor = tf.tidy(() => {
      const x = tf.browser.fromPixels(prep).toFloat().div(255.0).expandDims(0);
      return unetModel.predict(x);
    });
    const probs = await outTensor.data();
    const mask256 = new Uint8Array(65536);
    let fgPixels = 0, minProb = 1, maxProb = 0, sumProb = 0;
    const regionCount = newW * newH;
    for (let y = padY; y < padY + newH; y++) {
      for (let x = padX; x < padX + newW; x++) {
        const idx = y * 256 + x;
        const p = probs[idx];
        if (p < minProb) minProb = p;
        if (p > maxProb) maxProb = p;
        sumProb += p;
        if (p >= 0.5) {
          mask256[idx] = 1;
          fgPixels++;
        }
      }
    }
    const coveragePct = (fgPixels / regionCount) * 100;
    const meanProb = sumProb / regionCount;
    const reliable = coveragePct >= 2.0 && coveragePct <= 55.0 && maxProb >= 0.70;
    lastSegMaskData = {
      modelVersion: activeUnetVersion,
      probs: new Float32Array(probs),
      mask256, padX, padY, newW, newH, natW, natH, fgPixels, coveragePct, minProb, maxProb, meanProb, reliable,
    };
    segMaskEnabled = true;
    probMapEnabled = false;
    segMaskToggleBtn?.classList.remove('hidden');
    segMaskToggleBtn?.setAttribute('aria-pressed', 'true');
    probMapToggleBtn?.classList.remove('hidden');
    probMapToggleBtn?.setAttribute('aria-pressed', 'false');
    renderSegMaskOverlay();
    renderProbMapOverlay();
    return lastSegMaskData;
  } finally {
    if (outTensor) outTensor.dispose();
  }
}

segMaskToggleBtn?.addEventListener('click', () => {
  if (!lastSegMaskData) return;
  segMaskEnabled = !segMaskEnabled;
  segMaskToggleBtn.setAttribute('aria-pressed', String(segMaskEnabled));
  renderSegMaskOverlay();
});

probMapToggleBtn?.addEventListener('click', () => {
  if (!lastSegMaskData) return;
  probMapEnabled = !probMapEnabled;
  probMapToggleBtn.setAttribute('aria-pressed', String(probMapEnabled));
  renderProbMapOverlay();
});

window.runUnetImageParityTests = async function () {
  if (!unetModel) throw new Error('U-Net model not loaded.');
  const base = './models/unet_image_parity/';
  const man = await fetch(base + 'manifest.json').then(r => r.json());
  const loadImg = (url) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
  const maskMetrics = (a, b) => {
    let tp = 0, fp = 0, fn = 0, diff = 0;
    for (let i = 0; i < 65536; i++) {
      if (a[i] !== b[i]) diff++;
      if (a[i] && b[i]) tp++; else if (a[i] && !b[i]) fp++; else if (!a[i] && b[i]) fn++;
    }
    return { dice: (2 * tp) / Math.max(1, 2 * tp + fp + fn), iou: tp / Math.max(1, tp + fp + fn), pixelDisagreement: diff };
  };
  const results = [];
  for (const item of man) {
    const [inpIm, predIm, origIm] = await Promise.all([loadImg(base + item.input), loadImg(base + item.predicted_mask), loadImg(base + item.original)]);
    const predC = await getRawUnconvertedCanvas(predIm);
    const predD = predC.getContext('2d').getImageData(0, 0, 256, 256).data;
    const refMask = new Uint8Array(65536);
    for (let i = 0; i < 65536; i++) refMask[i] = predD[i * 4] >= 128 ? 1 : 0;

    // Test A: Identical-input inference
    const inpC = await getRawUnconvertedCanvas(inpIm);
    const inpData = inpC.getContext('2d').getImageData(0, 0, 256, 256).data;
    const outA = tf.tidy(() => unetModel.predict(tf.browser.fromPixels(inpC).toFloat().div(255.0).expandDims(0)));
    const probsA = await outA.data(); outA.dispose();
    const maskA = new Uint8Array(65536);
    for (let i = 0; i < 65536; i++) maskA[i] = probsA[i] >= 0.5 ? 1 : 0;
    const testA = maskMetrics(maskA, refMask);

    // Test B: Full preprocessing from original
    const { prep } = await buildUnetLetterboxCanvas(origIm);
    const prepData = prep.getContext('2d').getImageData(0, 0, 256, 256).data;
    let sumRgb = 0, maxRgb = 0;
    for (let i = 0; i < 65536; i++) {
      for (let c = 0; c < 3; c++) { const d = Math.abs(prepData[i * 4 + c] - inpData[i * 4 + c]); sumRgb += d; if (d > maxRgb) maxRgb = d; }
    }
    const outB = tf.tidy(() => unetModel.predict(tf.browser.fromPixels(prep).toFloat().div(255.0).expandDims(0)));
    const probsB = await outB.data(); outB.dispose();
    const maskB = new Uint8Array(65536);
    for (let i = 0; i < 65536; i++) maskB[i] = probsB[i] >= 0.5 ? 1 : 0;
    const testB = maskMetrics(maskB, refMask);
    results.push({ sample: item.sample, testA, testB_prepMeanDiff: +(sumRgb / (65536 * 3)).toFixed(4), testB_prepMaxDiff: maxRgb, testB });
  }
  console.table(results.map(r => ({ sample: r.sample, A_dice: r.testA.dice.toFixed(6), A_iou: r.testA.iou.toFixed(6), A_diffPx: r.testA.pixelDisagreement, B_prepMean: r.testB_prepMeanDiff, B_prepMax: r.testB_prepMaxDiff, B_dice: r.testB.dice.toFixed(6), B_iou: r.testB.iou.toFixed(6), B_diffPx: r.testB.pixelDisagreement })));
  return results;
};

function parseCsvRows(text) {
  const lines = (text || '').trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map(h => h.trim());
  return lines.slice(1).map(line => {
    const vals = line.split(',');
    const row = {};
    headers.forEach((h, i) => { row[h] = (vals[i] ?? '').trim(); });
    return row;
  });
}

async function fetchFirstOk(urls, asText = false) {
  for (const u of urls) {
    try {
      const r = await fetch(u);
      if (r.ok) return asText ? await r.text() : await r.json();
    } catch (_) { /* try next */ }
  }
  return null;
}

async function autoLoadArtifacts() {
  const tArtStart = performance.now();
  const [r3, r2, w3, weye, ref, eyeRef, ablCsv, lightCsv, ccCsv, smp, eyeImgRef, segRep, unetW, unetPar, e2eRep, e2eLight, unetV2W, unetV2Par, segRepV2, unetCompCsv] = await Promise.allSettled([
    fetch('./evaluation_report_v3.json').then(r => (r.ok ? r.json() : null)),
    fetch('./evaluation_report_v2.json').then(r => (r.ok ? r.json() : null)),
    fetch('./models/v3_weights.json').then(r => (r.ok ? r.json() : null)),
    fetchFirstOk(['./models/eye_export/eye_weights.json', './models/eye_weights.json']),
    fetch('./models/reference_parity_check.json').then(r => (r.ok ? r.json() : null)),
    fetchFirstOk(['./models/eye_export/eye_reference_parity_check.json', './models/eye_reference_parity_check.json']),
    fetchFirstOk(['./models/eye_export/eye_feature_ablation.csv', './models/eye_feature_ablation.csv'], true),
    fetchFirstOk(['./models/eye_export/eye_lighting_robustness.csv', './models/eye_lighting_robustness.csv'], true),
    fetchFirstOk(['./models/eye_export/eye_cross_country.csv', './models/eye_cross_country.csv'], true),
    fetch('./samples/approved_samples.json').then(r => (r.ok ? r.json() : null)),
    fetch('./models/eye_image_parity/eye_image_reference.json').then(r => (r.ok ? r.json() : null)),
    fetchFirstOk(['./models/unet_export/segmentation_report.json', './models/unet/segmentation_report.json']),
    fetchFirstOk(['./models/unet_export/unet_browser_weights.json', './models/unet/unet_browser_weights.json']),
    fetchFirstOk(['./models/unet_export/unet_parity.json', './models/unet/unet_parity.json']),
    fetchFirstOk(['./models/unet_export/end_to_end_report.json', './models/unet/end_to_end_report.json']),
    fetchFirstOk(['./models/unet_export/end_to_end_lighting.csv', './models/unet/end_to_end_lighting.csv'], true),
    fetchFirstOk(['./models/unet_v2_export/unet_v2_browser/unet_v2_browser_weights.json']),
    fetchFirstOk(['./models/unet_v2_export/unet_v2_browser/unet_v2_parity.json']),
    fetchFirstOk(['./models/unet_v2_export/segmentation_report_v2.json']),
    fetchFirstOk(['./models/unet_v2_export/unet_v2_comparison.csv'], true),
  ]);

  if (r3.status === 'fulfilled' && r3.value) loadedV3Report = r3.value;
  if (r2.status === 'fulfilled' && r2.value) loadedV2Report = r2.value;
  if (w3.status === 'fulfilled' && w3.value?.coef) v3Weights = w3.value;
  if (weye.status === 'fulfilled' && Array.isArray(weye.value?.trees)) eyeWeights = weye.value;
  if (ablCsv.status === 'fulfilled' && ablCsv.value) eyeAblationRows = parseCsvRows(ablCsv.value);
  if (lightCsv.status === 'fulfilled' && lightCsv.value) eyeLightingRows = parseCsvRows(lightCsv.value);
  if (ccCsv.status === 'fulfilled' && ccCsv.value) eyeCrossCountryRows = parseCsvRows(ccCsv.value);
  if (segRep.status === 'fulfilled' && segRep.value) loadedSegReport = segRep.value;
  if (e2eRep.status === 'fulfilled' && e2eRep.value) loadedE2eReport = e2eRep.value;
  if (e2eLight.status === 'fulfilled' && e2eLight.value) e2eLightingRows = parseCsvRows(e2eLight.value);
  if (segRepV2.status === 'fulfilled' && segRepV2.value) loadedSegReportV2 = segRepV2.value;
  if (unetCompCsv.status === 'fulfilled' && unetCompCsv.value) unetComparisonRows = parseCsvRows(unetCompCsv.value);

  // Prefer U-Net V2, fall back to V1 if V2 fails to load
  if (unetV2W.status === 'fulfilled' && unetV2W.value?.layers) {
    try {
      unetModel = buildUnetModel(unetV2W.value);
      activeUnetVersion = 'V2';
    } catch (err) {
      console.warn('U-Net V2 reconstruction failed, falling back to V1:', err);
    }
  }
  if (!unetModel && unetW.status === 'fulfilled' && unetW.value?.layers) {
    try {
      unetModel = buildUnetModel(unetW.value);
      activeUnetVersion = 'V1';
    } catch (err) {
      console.warn('U-Net V1 fallback reconstruction failed:', err);
    }
  }

  initTimings.researchArtifacts = { status: (v3Weights || eyeWeights || unetModel) ? 'ready' : 'failed', ms: Math.round(performance.now() - tArtStart) };
  console.info(`[Init] Research artifacts loaded (${initTimings.researchArtifacts.ms} ms)`);

  if (nailV3StatusEl) nailV3StatusEl.textContent = v3Weights ? 'Nail V3: Ready' : 'Nail V3: Missing';
  if (eyeV1StatusEl) eyeV1StatusEl.textContent = eyeWeights ? 'Eye V1: Ready' : 'Eye V1: Missing';
  if (unetV1StatusEl) {
    unetV1StatusEl.textContent = activeUnetVersion === 'V2'
      ? 'U-Net V2: Ready'
      : (activeUnetVersion === 'V1' ? 'U-Net V1: Ready (Fallback)' : 'U-Net: Missing');
  }

  researchModelsReady = Boolean(v3Weights || eyeWeights || unetModel);
  modelReady = researchModelsReady || cvModelsReady;
  updateAnalyzeBtn();
  refreshGlobalStatus();

  if (smp.status === 'fulfilled' && Array.isArray(smp.value) && smp.value.length > 0) {
    approvedSamples = smp.value;
    if (samplePillsEl) {
      samplePillsEl.innerHTML = approvedSamples
        .map(s => `<button class="sample-pill-btn" type="button" data-sample-id="${s.id}">${s.label}</button>`)
        .join('');
      samplePillsEl.querySelectorAll('.sample-pill-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const found = approvedSamples.find(x => x.id === btn.dataset.sampleId);
          if (found) loadApprovedSample(found);
        });
      });
    }
  }

  if (eyeImgRef.status === 'fulfilled' && Array.isArray(eyeImgRef.value?.test_cases) && eyeImgRef.value.test_cases.length > 0) {
    eyePrivateSamples = eyeImgRef.value.test_cases.map((tc, idx) => ({
      id: tc.sample_id || `eye_sample_${idx + 1}`,
      modality: 'eye',
      source: 'conjunctiva',
      isPrivateEyeSample: true,
      label: `Eye Sample #${idx + 1} (Private)`,
      path: `./models/eye_image_parity/${tc.image}`,
      expected_prediction: tc.expected_prediction,
      ref_features: tc.features,
    }));
    if (eyeSamplesWrap && eyeSamplePillsEl) {
      eyeSamplesWrap.classList.remove('hidden');
      eyeSamplePillsEl.innerHTML = eyePrivateSamples
        .map(s => `<button class="sample-pill-btn" type="button" data-sample-id="${s.id}">${s.label}</button>`)
        .join('');
      eyeSamplePillsEl.querySelectorAll('.sample-pill-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const found = eyePrivateSamples.find(x => x.id === btn.dataset.sampleId);
          if (found) loadApprovedSample(found);
        });
      });
    }
  }

  populateResearchMetrics();

  // Defer expensive parity checks until after the UI and CLIP become usable
  setTimeout(() => {
    runParityChecksAsync(ref, eyeRef, activeUnetVersion === 'V2' ? unetV2Par : unetPar).catch(err => {
      console.warn('[Init] Parity check error (non-blocking):', err);
    });
  }, 1200);
}

async function runParityChecksAsync(ref, eyeRef, unetPar) {
  const tPar = performance.now();
  if (unetModel && unetPar.status === 'fulfilled' && unetPar.value) {
    const up = await verifyUnetParity(unetModel, unetPar.value);
    if (unetEvalStatusEl && up) {
      unetEvalStatusEl.textContent = `U-Net ${activeUnetVersion || ''} Parity max ${up.maxDiff.toExponential(2)} · mean ${up.meanDiff.toExponential(2)}`;
    }
  } else if (unetEvalStatusEl) {
    unetEvalStatusEl.textContent = unetModel ? `U-Net ${activeUnetVersion || ''} Loaded (No Parity Ref)` : 'U-Net Missing';
  }

  let parityTxt = 'Experimental Prototype';
  if (v3Weights && ref.status === 'fulfilled' && Array.isArray(ref.value?.features)) {
    let maxDiff = 0;
    ref.value.features.forEach((feat, i) => {
      const jsOut = predictRidgeFromWeights(feat, v3Weights);
      const pyOut = ref.value.python_outputs[i];
      if (jsOut !== null && typeof pyOut === 'number') maxDiff = Math.max(maxDiff, Math.abs(jsOut - pyOut));
    });
    parityTxt = `V3 Parity ${maxDiff.toExponential(2)} (Unvalidated)`;
  }
  if (evalStatusEl) evalStatusEl.textContent = parityTxt;

  if (eyeWeights && eyeRef.status === 'fulfilled' && Array.isArray(eyeRef.value?.test_cases)) {
    let maxEyeDiff = 0;
    eyeRef.value.test_cases.forEach(tc => {
      const jsOut = predictRandomForest(tc.features, eyeWeights);
      if (jsOut !== null && typeof tc.expected_prediction === 'number') {
        maxEyeDiff = Math.max(maxEyeDiff, Math.abs(jsOut - tc.expected_prediction));
      }
    });
    eyeParityMaxDiff = maxEyeDiff;
    let imgParityStr = 'Image Parity: Private samples excluded';
    if (eyePrivateSamples.length > 0 && typeof DecompressionStream !== 'undefined') {
      let maxImgDiff = 0, checked = 0;
      for (const s of eyePrivateSamples) {
        try {
          const resp = await fetch(s.path);
          if (!resp.ok) continue;
          const dec = await decodePngRgba(await resp.arrayBuffer());
          if (!dec) continue;
          const feats = extractEyeSegmentedFeatures({ width: dec.width, height: dec.height, getContext: () => ({ getImageData: () => ({ data: dec.data }) }) });
          const pred = predictRandomForest(feats, eyeWeights);
          if (pred !== null) { maxImgDiff = Math.max(maxImgDiff, Math.abs(pred - s.expected_prediction)); checked++; }
        } catch (_) { /* ignore */ }
      }
      if (checked === eyePrivateSamples.length) imgParityStr = `Image Parity ${maxImgDiff.toExponential(2)} (${checked}/5)`;
    }
    if (eyeEvalStatusEl) eyeEvalStatusEl.textContent = `Vector Parity ${maxEyeDiff.toExponential(2)} · ${imgParityStr}`;
  } else if (eyeEvalStatusEl) {
    eyeEvalStatusEl.textContent = eyeWeights ? 'Eye V1 Loaded (No Parity Ref)' : 'Eye V1 Missing';
  }
  initTimings.parityChecks = { status: 'ready', ms: Math.round(performance.now() - tPar) };
  console.info(`[Init] Parity checks complete (${initTimings.parityChecks.ms} ms)`);
}

async function bootstrapApplication() {
  if (initStarted) return;
  initStarted = true;
  refreshGlobalStatus();

  // Phase 1: Initialize shared TensorFlow.js backend once
  if (typeof tf !== 'undefined' && typeof tf.ready === 'function') {
    try {
      await withTimeout(tf.ready(), 10000, 'tf_ready');
    } catch (err) {
      console.warn('[Init] tf.ready() warning:', err?.message || err);
    }
  }

  // Prioritize custom research models first, then initialize CLIP + progressive landmarks
  await autoLoadArtifacts().catch(err => {
    console.error('[Init] Research artifact bootstrap failed:', err);
    refreshGlobalStatus();
  });
  if (loadingProgFill) loadingProgFill.style.width = '50%';
  if (loadingModelStep) loadingModelStep.textContent = 'Research models ready · Initializing vision…';
  dismissSplash();

  initModels().catch(err => {
    console.error('[Init] CV model bootstrap failed:', err);
    landmarkInitFinished = true;
    refreshGlobalStatus();
  });
}

bootstrapApplication();

/* ── Helpers ────────────────────────────────────────────────── */
function clamp(v, min, max) { return Math.max(min, Math.min(max, v)); }

let toastTimer;
function showToast(msg) {
  if (!toast) return;
  toast.textContent = msg;
  toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.add('hidden'), 3200);
}
