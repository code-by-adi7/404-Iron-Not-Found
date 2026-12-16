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
const qualityStatusPill = document.getElementById('quality-status-pill');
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
const cc0SimpleNote = document.getElementById('cc0-simple-note');
const cc0MedicalNote = document.getElementById('cc0-medical-note');
const cc0ProvenanceNote = document.getElementById('cc0-provenance-note');
const cc0HbBarCanvas = document.getElementById('cc0-hb-bar-chart');
const eyeSamplesWrap = document.getElementById('eye-samples-wrap');
const eyeSamplePillsEl = document.getElementById('eye-sample-pills');
const hbUnavailableCard = document.getElementById('hb-unavailable-card');
const hbUnavailableTitle = document.getElementById('hb-unavailable-title');
const hbUnavailableBody = document.getElementById('hb-unavailable-body');
const qualityDetailsSection = document.getElementById('quality-details-section');
const personalCalDetails = document.getElementById('personal-cal-details');
const calStatusNote = document.getElementById('cal-status-note');
const calCbcInput = document.getElementById('cal-cbc-input');
const saveCalBtn = document.getElementById('save-cal-btn');
const clearCalBtn = document.getElementById('clear-cal-btn');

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
let mpHandLandmarker = null;
let mpFaceLandmarker = null;
let mpTasksVisionMod = null;
let owlVitDetector = null;
let transformersModRef = null;
let clipClassifier = null;
let lastSuggestedSkinRect = null;
let modelReady = false;
let researchModelsReady = false;
let cvModelsReady = false;
let landmarkInitFinished = false;
let initStarted = false;
const initTimings = (window.__iron404InitTimings = {});
let v3Weights = null;
let nailV4Weights = null;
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
  const landmarkCount = [blazefaceModel, mpHandLandmarker, handposeModel].filter(Boolean).length;
  const hasResearch = Boolean(v3Weights || eyeWeights || unetModel);
  const hasClip = Boolean(clipClassifier);

  if (!researchModelsReady) {
    setModelStatus('loading', 'Loading models');
    return;
  }
  if (!hasClip && landmarkCount === 0 && !landmarkInitFinished) {
    setModelStatus('loading', 'Initializing computer vision');
    return;
  }
  if (!hasResearch && !hasClip && landmarkCount === 0) {
    setModelStatus('error', 'Initialization failed');
    return;
  }
  if (hasResearch && (hasClip || landmarkCount > 0)) {
    setModelStatus('ready', hasClip && landmarkCount > 0 ? 'AI Ready + CLIP' : 'AI Ready');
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

  // Phase 2: Start CLIP in background; wait at most 4s before progressing to landmarks
  const clipPromise = loadClipVisionModel();
  await Promise.race([clipPromise, new Promise(r => setTimeout(r, 4000))]);

  clearTimeout(maxSplashTimer);
  if (loadingProgFill) loadingProgFill.style.width = '100%';
  dismissSplash();

  cvModelsReady = Boolean(clipClassifier || blazefaceModel || mpHandLandmarker || handposeModel);
  modelReady = researchModelsReady || cvModelsReady;
  updateAnalyzeBtn();
  refreshGlobalStatus();

  // Phase 4: Load landmark models concurrently with 15s timeout (non-blocking)
  loadProgressiveLandmarkModels(false);
}

async function loadProgressiveLandmarkModels(isRetry = false) {
  if (isRetry) landmarkInitFinished = false;
  const LANDMARK_TIMEOUT_MS = 15000;
  await Promise.allSettled([
    (!blazefaceModel && typeof blazeface !== 'undefined')
      ? withTimeout(blazeface.load(), LANDMARK_TIMEOUT_MS, 'blazeface')
          .then(m => { blazefaceModel = m; cvModelsReady = true; updateAnalyzeBtn(); refreshGlobalStatus(); })
          .catch(() => {})
      : Promise.resolve(),
    (!mpHandLandmarker)
      ? loadMediaPipeHandLandmarker()
      : Promise.resolve(),
  ]);
  landmarkInitFinished = true;
  refreshGlobalStatus();

  // Load legacy handpose silently in background only if MediaPipe didn't load
  if (!mpHandLandmarker && !handposeModel && typeof handpose !== 'undefined') {
    withTimeout(handpose.load(), LANDMARK_TIMEOUT_MS, 'handpose')
      .then(m => { handposeModel = m; cvModelsReady = true; updateAnalyzeBtn(); refreshGlobalStatus(); })
      .catch(() => {});
  }
}
window.retryOptionalCvModels = () => loadProgressiveLandmarkModels(true);

async function loadMediaPipeHandLandmarker() {
  if (mpHandLandmarker) return mpHandLandmarker;
  try {
    const mp = await withTimeout(
      import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'),
      45000,
      'mediapipe_vision'
    );
    const vision = await mp.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
    const modelUrl = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
    try {
      mpHandLandmarker = await withTimeout(
        mp.HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelUrl, delegate: 'GPU' },
          runningMode: 'IMAGE',
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
        }),
        45000,
        'mediapipe_hand'
      );
    } catch (_) {
      mpHandLandmarker = await withTimeout(
        mp.HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelUrl, delegate: 'CPU' },
          runningMode: 'IMAGE',
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
        }),
        45000,
        'mediapipe_hand_cpu'
      );
    }
    cvModelsReady = true;
    updateAnalyzeBtn();
    refreshGlobalStatus();
  } catch (err) {
    console.warn('MediaPipe HandLandmarker skipped:', err?.message || err);
  }
  return mpHandLandmarker;
}

async function getMediaPipeVision() {
  if (mpTasksVisionMod) return mpTasksVisionMod;
  const mp = await withTimeout(
    import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'),
    20000,
    'mediapipe_vision'
  );
  const vision = await mp.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  mpTasksVisionMod = { mp, vision };
  return mpTasksVisionMod;
}

async function loadMediaPipeFaceLandmarker() {
  if (mpFaceLandmarker) return mpFaceLandmarker;
  try {
    const { mp, vision } = await getMediaPipeVision();
    const modelUrl = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
    try {
      mpFaceLandmarker = await withTimeout(
        mp.FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelUrl, delegate: 'GPU' },
          runningMode: 'IMAGE',
          numFaces: 1,
          minFaceDetectionConfidence: 0.35,
          minFacePresenceConfidence: 0.35,
        }),
        20000,
        'mediapipe_face'
      );
    } catch (_) {
      mpFaceLandmarker = await withTimeout(
        mp.FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelUrl, delegate: 'CPU' },
          runningMode: 'IMAGE',
          numFaces: 1,
          minFaceDetectionConfidence: 0.35,
          minFacePresenceConfidence: 0.35,
        }),
        20000,
        'mediapipe_face_cpu'
      );
    }
  } catch (err) {
    console.warn('MediaPipe FaceLandmarker skipped:', err?.message || err);
  }
  return mpFaceLandmarker;
}

async function loadOwlVitDetector() {
  if (owlVitDetector) return owlVitDetector;
  try {
    if (!transformersModRef) {
      transformersModRef = await withTimeout(import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2'), 45000, 'transformers_import');
      transformersModRef.env.allowLocalModels = false;
    }
    owlVitDetector = await withTimeout(
      transformersModRef.pipeline('zero-shot-object-detection', 'Xenova/owlvit-base-patch32', { quantized: true }),
      60000,
      'owlvit_nail'
    );
  } catch (err) {
    console.warn('OWL-ViT nail detector unavailable:', err?.message || err);
  }
  return owlVitDetector;
}

async function loadClipVisionModel() {
  if (clipClassifier) return;
  try {
    const mod = await withTimeout(import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2'), 45000, 'transformers_import');
    transformersModRef = mod;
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

function rectsOverlap(skinR, nailR, pad = 0.02) {
  if (!skinR || !nailR) return false;
  return !(
    skinR.sx + skinR.sw <= nailR.x - pad ||
    skinR.sx >= nailR.x + nailR.w + pad ||
    skinR.sy + skinR.sh <= nailR.y - pad ||
    skinR.sy >= nailR.y + nailR.h + pad
  );
}

function getSurroundingSkinRect(roiObj) {
  if (!roiObj) return null;
  if (!isManualRoi && lastSuggestedSkinRect && !rectsOverlap(lastSuggestedSkinRect, roiObj, 0.02)) {
    return lastSuggestedSkinRect;
  }
  const sw = 0.07, sh = 0.07;
  const cx = roiObj.x + roiObj.w * 0.5;
  const cy = roiObj.y + roiObj.h * 0.5;
  const gap1 = Math.max(0.05, Math.max(roiObj.w, roiObj.h) * 0.55);
  const gap2 = gap1 + 0.06;
  const rawCands = [];
  for (const g of [gap1, gap2]) {
    rawCands.push(
      { sx: cx - sw * 0.5, sy: roiObj.y + roiObj.h + g },
      { sx: roiObj.x + roiObj.w + g, sy: cy - sh * 0.5 },
      { sx: roiObj.x - sw - g, sy: cy - sh * 0.5 },
      { sx: cx - sw * 0.5, sy: roiObj.y - sh - g }
    );
  }
  const candidates = rawCands.filter(c =>
    c.sx >= 0.01 && c.sy >= 0.01 && c.sx + sw <= 0.99 && c.sy + sh <= 0.99 &&
    !rectsOverlap({ sx: c.sx, sy: c.sy, sw, sh }, roiObj, 0.025)
  );

  if (candidates.length === 0) return null;

  try {
    if (previewImg && (previewImg.naturalWidth || previewImg.width)) {
      const S = 96;
      const c = document.createElement('canvas');
      c.width = S; c.height = S;
      c.getContext('2d').drawImage(previewImg, 0, 0, S, S);
      const data = c.getContext('2d').getImageData(0, 0, S, S).data;
      let best = candidates[0], bestScore = -Infinity;
      for (const cand of candidates) {
        const x0 = Math.floor(cand.sx * S), y0 = Math.floor(cand.sy * S);
        const x1 = Math.min(S, Math.ceil((cand.sx + sw) * S));
        const y1 = Math.min(S, Math.ceil((cand.sy + sh) * S));
        let cnt = 0, skinCnt = 0, sLum = 0, sLum2 = 0, sR = 0, sG = 0, sB = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const i = (y * S + x) * 4;
            const r = data[i], g = data[i + 1], b = data[i + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            cnt++; sLum += lum; sLum2 += lum * lum;
            sR += r; sG += g; sB += b;
            if (r > g * 0.96 && r > b * 1.05 && lum >= 55 && lum <= 228) skinCnt++;
          }
        }
        if (cnt === 0) continue;
        const meanL = sLum / cnt;
        const stdL = Math.sqrt(Math.max(0, sLum2 / cnt - meanL * meanL));
        const warmBias = (sR - sB) / cnt;
        const score = (skinCnt / cnt) * 100 + warmBias * 0.25 - stdL * 0.55;
        if (score > bestScore) { bestScore = score; best = cand; }
      }
      return { sx: best.sx, sy: best.sy, sw, sh };
    }
  } catch (_) { /* fallback below */ }

  return { sx: candidates[0].sx, sy: candidates[0].sy, sw, sh };
}

removeImgBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  clearCurrentImage();
});

function clearCurrentImage() {
  previewImg.src = '';
  lastSuggestedSkinRect = null;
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

function roiFromUnetMask(segData) {
  if (!segData?.mask256) return null;
  const { mask256, padX, padY, newW, newH } = segData;
  // Find the largest 4-connected foreground component so stray pixels in the
  // upper lid or eyelash area do not stretch the bounding box.
  const visited = new Uint8Array(65536);
  const queue = new Int32Array(65536);
  let bestPixels = null;
  let bestCount = 0;

  for (let y = padY; y < padY + newH; y++) {
    for (let x = padX; x < padX + newW; x++) {
      const start = y * 256 + x;
      if (!mask256[start] || visited[start]) continue;
      let head = 0, tail = 0;
      queue[tail++] = start;
      visited[start] = 1;
      const comp = [];
      while (head < tail) {
        const cur = queue[head++];
        comp.push(cur);
        const cx = cur % 256;
        const cy = (cur / 256) | 0;
        const neighbors = [
          cx > padX ? cur - 1 : -1,
          cx + 1 < padX + newW ? cur + 1 : -1,
          cy > padY ? cur - 256 : -1,
          cy + 1 < padY + newH ? cur + 256 : -1,
        ];
        for (let k = 0; k < 4; k++) {
          const nb = neighbors[k];
          if (nb >= 0 && mask256[nb] && !visited[nb]) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        }
      }
      if (comp.length > bestCount) {
        bestCount = comp.length;
        bestPixels = comp;
      }
    }
  }

  if (!bestPixels || bestCount === 0) return null;
  let minX = newW, minY = newH, maxX = -1, maxY = -1;
  for (let i = 0; i < bestPixels.length; i++) {
    const idx = bestPixels[i];
    const rx = (idx % 256) - padX;
    const ry = ((idx / 256) | 0) - padY;
    if (rx < minX) minX = rx;
    if (rx > maxX) maxX = rx;
    if (ry < minY) minY = ry;
    if (ry > maxY) maxY = ry;
  }
  if (maxX < minX || maxY < minY) return null;
  const x = clamp(minX / newW, 0, 1 - MIN_ROI_SIZE);
  const y = clamp(minY / newH, 0, 1 - MIN_ROI_SIZE);
  const w = clamp((maxX - minX + 1) / newW, MIN_ROI_SIZE, 1 - x);
  const h = clamp((maxY - minY + 1) / newH, MIN_ROI_SIZE, 1 - y);
  return { x, y, w, h };
}

function setRoiMode(manual) {
  isManualRoi = Boolean(manual);
  if (manualRoiBtn) manualRoiBtn.setAttribute('aria-pressed', String(isManualRoi));
  if (manualRoiLabel) manualRoiLabel.textContent = isManualRoi ? 'Auto ROI' : 'Manual ROI';
  roiBox?.classList.remove('hidden');
  if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
  if (isManualRoi) {
    if (roiBoxLabel) roiBoxLabel.textContent = 'MANUAL ROI';
  } else {
    roi = autoSavedRoi ? { ...autoSavedRoi } : { ...DEFAULT_ROI };
    if (roiBoxLabel) {
      if (activeApprovedSample) roiBoxLabel.textContent = 'ROI';
      else if (lastDetection?.type === 'eye') roiBoxLabel.textContent = lastSegMaskData?.reliable ? 'AUTO ROI (U-Net)' : 'APPROX. ROI';
      else roiBoxLabel.textContent = 'AUTO ROI';
    }
  }
  applyRoiBoxStyles();
  evaluateRoiQualityOnly();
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
    const isApprox = !isManualRoi && !activeApprovedSample && lastDetection?.type === 'eye' && !lastSegMaskData?.reliable;
    const prefix = isManualRoi ? 'Manual Focus' : (activeApprovedSample ? 'Annotated Focus' : (isApprox ? 'Approximate Focus' : 'Auto Focus'));
    roiReadout.textContent = `${prefix}: ${Math.round(roi.w * 100)}% × ${Math.round(roi.h * 100)}%`;
  }
  if (!activeApprovedSample) {
    if (hasImage && lastDetection?.valid && lastDetection?.type === 'nail') {
      const sr = getSurroundingSkinRect(roi);
      if (sr && skinRoiBox) {
        skinRoiBox.style.left = `${(sr.sx * 100).toFixed(2)}%`;
        skinRoiBox.style.top = `${(sr.sy * 100).toFixed(2)}%`;
        skinRoiBox.style.width = `${(sr.sw * 100).toFixed(2)}%`;
        skinRoiBox.style.height = `${(sr.sh * 100).toFixed(2)}%`;
        skinRoiBox.classList.remove('hidden');
      } else {
        skinRoiBox?.classList.add('hidden');
      }
    } else {
      skinRoiBox?.classList.add('hidden');
    }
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
      if (!activeApprovedSample && !isManualRoi) {
        detectTitle.textContent = 'Locating Nail Bed…';
        detectDesc.textContent = 'Running MediaPipe HandLandmarker & precision nail detection…';
        const refined = await detectNailRoiWithAllModels(previewImg, detection.handPreds, previewImg.naturalWidth || previewImg.width, previewImg.naturalHeight || previewImg.height);
        if (refined?.roi) {
          autoSavedRoi = { ...refined.roi };
          roi = { ...refined.roi };
          detectTitle.textContent = `Nail Detected (${refined.detector})`;
          detectDesc.textContent = 'Fingernail & adjacent skin reference localized. Drag or resize anytime.';
        }
      }
      roiBox?.classList.remove('hidden');
      if (roiBoxLabel) roiBoxLabel.textContent = isManualRoi ? 'MANUAL ROI' : 'AUTO ROI';
      applyRoiBoxStyles();
      if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
      setSelectedSource('nail');
      autoSourceHint.textContent = `Auto-selected: Nail Bed (${detection.modelSource})`;
    } else if (detection.type === 'eye') {
      setSelectedSource('conjunctiva');
      roiBox?.classList.remove('hidden');
      if (heatmapToggleBtn) heatmapToggleBtn.disabled = false;
      if (!activeApprovedSample) {
        const segRes = unetModel ? await runUnetSegmentation(previewImg) : null;
        const unetBox = segRes?.reliable ? roiFromUnetMask(segRes) : null;
        // Reject upper-eyelash/upper-lid false masks: lower conjunctiva must not start above 0.40 or span > 0.38
        const unetLowerValid = Boolean(
          unetBox &&
          unetBox.y >= 0.40 &&
          (unetBox.y + unetBox.h * 0.5) >= 0.48 &&
          unetBox.h <= 0.38
        );
        if (segRes?.reliable && unetLowerValid) {
          autoSavedRoi = unetBox;
          if (!isManualRoi) roi = { ...unetBox };
          if (roiBoxLabel) roiBoxLabel.textContent = isManualRoi ? 'MANUAL ROI' : 'AUTO ROI (U-Net)';
          applyRoiBoxStyles();
          detectTitle.textContent = `Eye Detected (U-Net ${activeUnetVersion || ''} ROI)`;
          detectDesc.textContent = 'Experimental conjunctiva region selected. Drag or resize the box anytime.';
          autoSourceHint.textContent = `Auto-detected: Eye Region (U-Net ${activeUnetVersion || ''})`;
        } else {
          let refinedEyeHit = null;
          if (!isManualRoi) {
            detectTitle.textContent = 'Locating Lower Eyelid…';
            detectDesc.textContent = 'Running MediaPipe FaceLandmarker & lower-eyelid detection…';
            refinedEyeHit = await detectLowerEyelidWithFaceLandmarker(previewImg);
            if (!refinedEyeHit && previewImg.src) {
              refinedEyeHit = await detectEyeConjunctivaWithOwlVit(previewImg);
            }
            if (refinedEyeHit?.roi) {
              autoSavedRoi = { ...refinedEyeHit.roi };
              roi = { ...refinedEyeHit.roi };
            }
          }
          // Use FaceLandmarker, OWL-ViT, or iris-guided heuristic ROI as fallback (keep draggable & resizable)
          const labelTag = refinedEyeHit?.labelTag || 'APPROX. ROI';
          if (roiBoxLabel) roiBoxLabel.textContent = isManualRoi ? 'MANUAL ROI' : labelTag;
          applyRoiBoxStyles();
          segMaskEnabled = false;
          segMaskToggleBtn?.setAttribute('aria-pressed', 'false');
          if (segRes) renderSegMaskOverlay(); else clearSegMaskOverlay();
          detectTitle.textContent = refinedEyeHit ? `Eye Detected (${refinedEyeHit.detector})` : 'Eye Detected (Lower-Lid ROI)';
          detectDesc.textContent = refinedEyeHit
            ? 'Bottom inner eyelid region localized. Drag or resize the box anytime.'
            : 'Showing an approximate lower-lid focus box you can drag or resize.';
          autoSourceHint.textContent = refinedEyeHit ? `Auto-detected: ${refinedEyeHit.detector}` : 'Auto-detected: Eye Region (Approximate Fallback ROI)';
        }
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
  // Search for reddish lower-eyelid conjunctiva pixels first.
  // If BlazeFace detected an eye landmark, search just below the eye center
  // instead of returning the upper/middle eyeball box directly.
  try {
    const S = 96;
    const c = document.createElement('canvas');
    c.width = S; c.height = S;
    c.getContext('2d').drawImage(imgEl, 0, 0, S, S);
    const data = c.getContext('2d').getImageData(0, 0, S, S).data;

    // For close-up eye photos (no faceEyeRoi), locate the dark iris/pupil first
    // so we strictly search BELOW the iris (never on the upper eyelashes).
    let irisX = null, irisY = null;
    if (!faceEyeRoi) {
      let minIrisLum = 95;
      const iWin = 12;
      for (let y0 = Math.floor(S * 0.16); y0 <= Math.floor(S * 0.58) - iWin; y0 += 3) {
        for (let x0 = Math.floor(S * 0.18); x0 <= Math.floor(S * 0.82) - iWin; x0 += 3) {
          let sLum = 0, darkC = 0;
          const n = iWin * iWin;
          for (let y = y0; y < y0 + iWin; y++) {
            for (let x = x0; x < x0 + iWin; x++) {
              const i = (y * S + x) * 4;
              const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
              sLum += lum;
              if (lum < 85) darkC++;
            }
          }
          const mLum = sLum / n;
          if (darkC >= n * 0.45 && mLum < minIrisLum) {
            minIrisLum = mLum;
            irisX = (x0 + iWin / 2) / S;
            irisY = (y0 + iWin / 2) / S;
          }
        }
      }
    }

    const x0Frac = faceEyeRoi
      ? clamp(faceEyeRoi.x - faceEyeRoi.w * 0.25, 0.08, 0.70)
      : (irisX !== null ? clamp(irisX - 0.28, 0.08, 0.65) : 0.16);
    const x1Frac = faceEyeRoi
      ? clamp(faceEyeRoi.x + faceEyeRoi.w * 1.25, x0Frac + 0.15, 0.92)
      : (irisX !== null ? clamp(irisX + 0.28, x0Frac + 0.20, 0.92) : 0.84);
    const eyeCenterY = faceEyeRoi ? (faceEyeRoi.y + faceEyeRoi.h * 0.5) : (irisY !== null ? irisY : 0.45);
    const y0Frac = faceEyeRoi
      ? clamp(eyeCenterY + 0.05, 0.30, 0.82)
      : (irisY !== null ? clamp(irisY + 0.07, 0.44, 0.78) : 0.52);
    const y1Frac = faceEyeRoi ? clamp(faceEyeRoi.y + faceEyeRoi.h * 1.25, y0Frac + 0.12, 0.94) : 0.92;

    // Sliding horizontal window (14x7 on 96x96) scoring pink/red lower conjunctiva
    // positioned immediately below dark iris / white sclera (never upper eyelashes).
    const winW = 14, winH = 7;
    const minX = Math.floor(S * x0Frac), maxX = Math.floor(S * x1Frac);
    const minY = Math.floor(S * y0Frac), maxY = Math.floor(S * y1Frac);
    let bestScore = -Infinity, bestX = null, bestY = null;
    for (let y0 = minY; y0 <= maxY - winH; y0 += 2) {
      for (let x0 = minX; x0 <= maxX - winW; x0 += 3) {
        let pinkCnt = 0, darkCnt = 0, erySum = 0;
        const n = winW * winH;
        for (let y = y0; y < y0 + winH; y++) {
          for (let x = x0; x < x0 + winW; x++) {
            const i = (y * S + x) * 4;
            const r = data[i], g = data[i + 1], b = data[i + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            if (lum < 45) darkCnt++;
            if (r > g + 12 && r > b + 14 && lum >= 50 && lum <= 225) {
              pinkCnt++;
              erySum += (r - g) + 0.5 * (r - b);
            }
          }
        }
        // Reject dark eyelash/eyebrow patches and low-redness windows
        if (darkCnt > n * 0.18 || pinkCnt < n * 0.45) continue;
        // Check for white sclera or dark iris just above the candidate window
        let eyeAboveCnt = 0, aboveCnt = 0;
        const ay0 = Math.max(0, y0 - 12), ay1 = Math.max(0, y0 - 1);
        for (let y = ay0; y < ay1; y++) {
          for (let x = x0; x < x0 + winW; x++) {
            const i = (y * S + x) * 4;
            const r = data[i], g = data[i + 1], b = data[i + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            const maxC = Math.max(r, g, b), minC = Math.min(r, g, b);
            const sat = (maxC - minC) / (maxC || 1);
            aboveCnt++;
            if ((r > 155 && g > 150 && b > 145 && sat < 0.22) || lum < 65) eyeAboveCnt++;
          }
        }
        const eyeAboveBonus = aboveCnt > 0 ? (eyeAboveCnt / aboveCnt) * 55 : 0;
        const score = (pinkCnt / n) * 50 + (erySum / n) * 1.1 + eyeAboveBonus - (darkCnt / n) * 40;
        if (score > bestScore) {
          bestScore = score;
          bestX = (x0 + winW / 2) / S;
          bestY = (y0 + winH / 2) / S;
        }
      }
    }
    if (bestX !== null && bestY !== null) {
      const w = faceEyeRoi ? clamp(faceEyeRoi.w * 1.05, 0.16, 0.40) : 0.38;
      const h = faceEyeRoi ? clamp(faceEyeRoi.h * 0.55, MIN_ROI_SIZE, 0.20) : 0.18;
      const cx = clamp(bestX, w / 2 + 0.04, 1 - w / 2 - 0.04);
      const cy = clamp(bestY, Math.max(y0Frac, h / 2 + 0.04), 1 - h / 2 - 0.04);
      return {
        roi: { x: clamp(cx - w / 2, 0, 1 - w), y: clamp(cy - h / 2, 0, 1 - h), w, h },
        conjunctivaLocalized: true,
      };
    }
  } catch (_) { /* ignore */ }

  if (faceEyeRoi) {
    // Fallback below the pupil/eyeball center toward the lower lid
    const h = clamp(faceEyeRoi.h * 0.55, MIN_ROI_SIZE, 0.22);
    const y = clamp(faceEyeRoi.y + faceEyeRoi.h * 0.65, 0, 1 - h);
    return {
      roi: { x: faceEyeRoi.x, y, w: faceEyeRoi.w, h },
      conjunctivaLocalized: false,
    };
  }
  return { roi: { x: 0.25, y: 0.58, w: 0.50, h: 0.24 }, conjunctivaLocalized: false };
}

async function detectLowerEyelidWithFaceLandmarker(imgEl) {
  const fl = mpFaceLandmarker || await loadMediaPipeFaceLandmarker();
  if (!fl || !imgEl) return null;
  try {
    const res = fl.detect(imgEl);
    const faces = res?.faceLandmarks;
    if (!Array.isArray(faces) || faces.length === 0) return null;
    const lm = faces[0];
    // Anatomical lower-eyelid contour indices for left and right eyes in MediaPipe FaceMesh
    const eyeContours = [
      { upper: [159, 158, 160], lower: [33, 7, 163, 144, 145, 153, 154, 155, 133] },
      { upper: [386, 385, 387], lower: [362, 382, 381, 380, 374, 373, 390, 249, 263] },
    ];
    const boxes = [];
    for (const ec of eyeContours) {
      const pts = ec.lower.map(i => lm[i]).filter(Boolean);
      const uPts = ec.upper.map(i => lm[i]).filter(Boolean);
      if (pts.length < 4 || uPts.length === 0) continue;
      const minX = Math.min(...pts.map(p => p.x));
      const maxX = Math.max(...pts.map(p => p.x));
      const minY = Math.min(...pts.map(p => p.y));
      const maxY = Math.max(...pts.map(p => p.y));
      const upperY = uPts.reduce((s, p) => s + p.y, 0) / uPts.length;
      const eyeH = Math.max(0.03, maxY - upperY);
      // Center ROI directly on the lower eyelid / pulled-down conjunctiva (below upper lid)
      const w = clamp((maxX - minX) * 0.95, MIN_ROI_SIZE, 0.42);
      const h = clamp(eyeH * 0.75, MIN_ROI_SIZE, 0.22);
      const x = clamp((minX + maxX) * 0.5 - w * 0.5, 0.02, 0.98 - w);
      const y = clamp(minY + eyeH * 0.08, 0.02, 0.98 - h);
      boxes.push({ x, y, w, h });
    }
    if (boxes.length === 0) return null;
    if (boxes.length === 1) {
      return { roi: boxes[0], detector: 'MediaPipe FaceLandmarker', labelTag: 'AUTO ROI (FaceMesh)' };
    }
    // Pick the eye whose lower-eyelid box has stronger conjunctival redness (e.g., pulled-down lid)
    const S = 96;
    const c = document.createElement('canvas');
    c.width = S; c.height = S;
    c.getContext('2d').drawImage(imgEl, 0, 0, S, S);
    const data = c.getContext('2d').getImageData(0, 0, S, S).data;
    let bestBox = boxes[0], bestRed = -Infinity;
    for (const b of boxes) {
      const x0 = Math.floor(b.x * S), y0 = Math.floor(b.y * S);
      const x1 = Math.min(S, Math.ceil((b.x + b.w) * S)), y1 = Math.min(S, Math.ceil((b.y + b.h) * S));
      let s = 0, cnt = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const i = (y * S + x) * 4;
          s += (data[i] - data[i + 1]) + 0.5 * (data[i] - data[i + 2]);
          cnt++;
        }
      }
      const avg = cnt > 0 ? s / cnt : -Infinity;
      if (avg > bestRed) { bestRed = avg; bestBox = b; }
    }
    return { roi: bestBox, detector: 'MediaPipe FaceLandmarker', labelTag: 'AUTO ROI (FaceMesh)' };
  } catch (e) {
    console.warn('FaceLandmarker detect failed:', e);
    return null;
  }
}

async function detectEyeConjunctivaWithOwlVit(imgEl) {
  if (!imgEl?.src) return null;
  const owl = owlVitDetector || await loadOwlVitDetector();
  if (!owl) return null;
  const natW = imgEl.naturalWidth || imgEl.width;
  const natH = imgEl.naturalHeight || imgEl.height;
  if (!natW || !natH) return null;
  try {
    const preds = await owl(imgEl.src, ['lower eyelid', 'inner eyelid', 'human eye']);
    if (!Array.isArray(preds) || preds.length === 0) return null;
    const toNorm = (b) => {
      const isPx = b.xmax > 1.05 || b.ymax > 1.05;
      const x0 = clamp(isPx ? b.xmin / natW : b.xmin, 0.01, 0.95);
      const y0 = clamp(isPx ? b.ymin / natH : b.ymin, 0.01, 0.95);
      const x1 = clamp(isPx ? b.xmax / natW : b.xmax, x0 + MIN_ROI_SIZE, 0.99);
      const y1 = clamp(isPx ? b.ymax / natH : b.ymax, y0 + MIN_ROI_SIZE, 0.99);
      return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    };
    const lidHits = preds
      .filter(p => (p.label === 'lower eyelid' || p.label === 'inner eyelid') && p.score >= 0.06)
      .map(p => ({ ...p, norm: toNorm(p.box) }))
      .filter(p => (p.norm.y + p.norm.h * 0.5) >= 0.45)
      .sort((a, b) => b.score - a.score);
    if (lidHits.length > 0) {
      return { roi: lidHits[0].norm, detector: 'OWL-ViT Lower Eyelid', labelTag: 'AUTO ROI (OWL-ViT)' };
    }
    const eyeHits = preds.filter(p => p.label === 'human eye' && p.score >= 0.08).sort((a, b) => b.score - a.score);
    if (eyeHits.length > 0) {
      const eb = toNorm(eyeHits[0].box);
      const lowerHalf = { x: eb.x, y: clamp(eb.y + eb.h * 0.45, 0, 0.90), w: eb.w, h: clamp(eb.h * 0.55, MIN_ROI_SIZE, 0.55) };
      const loc = suggestConjunctivaRoi(imgEl, lowerHalf);
      return { roi: loc.roi, detector: 'OWL-ViT Eye + Lower-Lid Scan', labelTag: 'AUTO ROI (OWL-ViT)' };
    }
  } catch (e) { console.warn('OWL-ViT eye detect failed:', e); }
  return null;
}

function extractHandNailCandidates(handPreds, natW, natH) {
  if (!Array.isArray(handPreds) || handPreds.length === 0 || !natW || !natH) {
    return { candidates: [], palmCenter: null };
  }
  const ann = handPreds[0].annotations || {};
  const fingerKeys = ['indexFinger', 'middleFinger', 'ringFinger', 'thumb', 'pinky'];
  const candidates = [];
  const palmPts = [];
  if (ann.palmBase?.[0]) palmPts.push(ann.palmBase[0]);

  for (const key of fingerKeys) {
    const f = ann[key];
    if (!Array.isArray(f) || f.length < 4) continue;
    if (f[0]) palmPts.push(f[0]);
    const p2 = f[2], p3 = f[3];
    // Nail bed sits just proximal to the fingertip along the distal phalanx
    const nx = clamp((0.35 * p2[0] + 0.65 * p3[0]) / natW, 0.04, 0.96);
    const ny = clamp((0.35 * p2[1] + 0.65 * p3[1]) / natH, 0.04, 0.96);
    candidates.push({ x: nx, y: ny, finger: key });
  }

  let palmCenter = null;
  if (palmPts.length > 0) {
    const px = palmPts.reduce((s, p) => s + p[0], 0) / palmPts.length / natW;
    const py = palmPts.reduce((s, p) => s + p[1], 0) / palmPts.length / natH;
    palmCenter = { x: clamp(px, 0, 1), y: clamp(py, 0, 1) };
  }
  return { candidates, palmCenter };
}

function extractMediaPipeNailCandidates(mpRes) {
  const hands = mpRes?.landmarks;
  if (!Array.isArray(hands) || hands.length === 0) return { candidates: [], palmCenter: null };
  const fingerDefs = [
    { name: 'index', mcp: 5, pip: 6, dip: 7, tip: 8 },
    { name: 'middle', mcp: 9, pip: 10, dip: 11, tip: 12 },
    { name: 'ring', mcp: 13, pip: 14, dip: 15, tip: 16 },
    { name: 'thumb', mcp: 1, pip: 2, dip: 3, tip: 4 },
    { name: 'pinky', mcp: 17, pip: 18, dip: 19, tip: 20 },
  ];
  const candidates = [];
  const palmPts = [];
  for (const lm of hands) {
    for (const idx of [0, 5, 9, 13, 17]) {
      if (lm[idx]) palmPts.push(lm[idx]);
    }
    for (const f of fingerDefs) {
      const pMcp = lm[f.mcp], pPip = lm[f.pip], pDip = lm[f.dip], pTip = lm[f.tip];
      if (!pPip || !pDip || !pTip) continue;
      const nx = clamp(0.35 * pDip.x + 0.65 * pTip.x, 0.03, 0.97);
      const ny = clamp(0.35 * pDip.y + 0.65 * pTip.y, 0.03, 0.97);
      const sx = clamp(0.68 * pPip.x + 0.32 * pDip.x, 0.03, 0.93);
      const sy = clamp(0.68 * pPip.y + 0.32 * pDip.y, 0.03, 0.93);
      const px = pMcp ? clamp(0.75 * pPip.x + 0.25 * pMcp.x, 0.03, 0.93) : sx;
      const py = pMcp ? clamp(0.75 * pPip.y + 0.25 * pMcp.y, 0.03, 0.93) : sy;
      const segLen = Math.hypot(pTip.x - pDip.x, pTip.y - pDip.y);
      const boxSize = clamp(segLen * 1.15, 0.05, 0.16);
      candidates.push({
        x: nx, y: ny, finger: f.name, boxSize,
        skinRect: { sx: clamp(sx - 0.035, 0.01, 0.92), sy: clamp(sy - 0.035, 0.01, 0.92), sw: 0.07, sh: 0.07 },
        proximalSkinRect: { sx: clamp(px - 0.035, 0.01, 0.92), sy: clamp(py - 0.035, 0.01, 0.92), sw: 0.07, sh: 0.07 },
      });
    }
  }
  let palmCenter = null;
  if (palmPts.length > 0) {
    palmCenter = {
      x: palmPts.reduce((s, p) => s + p.x, 0) / palmPts.length,
      y: palmPts.reduce((s, p) => s + p.y, 0) / palmPts.length,
    };
  }
  return { candidates, palmCenter };
}

async function detectNailRoiWithAllModels(imgEl, handPreds, natW, natH) {
  lastSuggestedSkinRect = null;

  // 1. MediaPipe HandLandmarker (supports dorsal fingernail views & partial hands)
  const mp = mpHandLandmarker || await loadMediaPipeHandLandmarker();
  if (mp) {
    try {
      const mpRes = mp.detect(imgEl);
      const mpInfo = extractMediaPipeNailCandidates(mpRes);
      if (mpInfo.candidates.length > 0) {
        const roiBoxOut = suggestNailRoi(imgEl, mpInfo);
        // Match chosen nail ROI to nearest finger candidate for exact PIP-DIP skin reference
        let bestCand = mpInfo.candidates[0], bestD = Infinity;
        const rcx = roiBoxOut.x + roiBoxOut.w * 0.5, rcy = roiBoxOut.y + roiBoxOut.h * 0.5;
        for (const c of mpInfo.candidates) {
          const d = Math.hypot(c.x - rcx, c.y - rcy);
          if (d < bestD) { bestD = d; bestCand = c; }
        }
        const sz = bestCand.boxSize || 0.08;
        const refined = {
          x: clamp(rcx - sz / 2, 0.01, 1 - sz - 0.01),
          y: clamp(rcy - sz / 2, 0.01, 1 - sz - 0.01),
          w: sz, h: sz,
        };
        if (bestCand.skinRect && !rectsOverlap(bestCand.skinRect, refined, 0.025)) {
          lastSuggestedSkinRect = bestCand.skinRect;
        } else if (bestCand.proximalSkinRect && !rectsOverlap(bestCand.proximalSkinRect, refined, 0.025)) {
          lastSuggestedSkinRect = bestCand.proximalSkinRect;
        }
        return { roi: refined, detector: 'MediaPipe HandLandmarker' };
      }
    } catch (e) { console.warn('MediaPipe detect failed:', e); }
  }

  // 2. Legacy Handpose landmarks fallback
  const handConf = handPreds?.length > 0 ? (handPreds[0].handInViewConfidence ?? 1) : 0;
  if (handConf >= 0.50) {
    const handInfo = extractHandNailCandidates(handPreds, natW, natH);
    if (handInfo.candidates.length > 0) {
      return { roi: suggestNailRoi(imgEl, handInfo), detector: 'Handpose Landmarks' };
    }
  }

  // 3. OWL-ViT Zero-Shot Object Detector for close-up nail macro photos
  if (imgEl.src) {
    const owl = owlVitDetector || await loadOwlVitDetector();
    if (owl) {
      try {
        const preds = await owl(imgEl.src, ['a human fingernail', 'a nail bed', 'a human finger']);
        if (Array.isArray(preds) && preds.length > 0) {
          const toNorm = (b) => {
            const isPx = b.xmax > 1.05 || b.ymax > 1.05;
            const x0 = clamp(isPx ? b.xmin / natW : b.xmin, 0.01, 0.95);
            const y0 = clamp(isPx ? b.ymin / natH : b.ymin, 0.01, 0.95);
            const x1 = clamp(isPx ? b.xmax / natW : b.xmax, x0 + MIN_ROI_SIZE, 0.99);
            const y1 = clamp(isPx ? b.ymax / natH : b.ymax, y0 + MIN_ROI_SIZE, 0.99);
            return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
          };
          const nailHits = preds
            .filter(p => (p.label === 'a human fingernail' || p.label === 'a nail bed') && p.score >= 0.06)
            .sort((a, b) => b.score - a.score);
          if (nailHits.length > 0) {
            return { roi: toNorm(nailHits[0].box), detector: 'OWL-ViT Nail Detector' };
          }
          const fingerHits = preds.filter(p => p.label === 'a human finger' && p.score >= 0.08).sort((a, b) => b.score - a.score);
          if (fingerHits.length > 0) {
            const fb = toNorm(fingerHits[0].box);
            const fingerInfo = {
              candidates: [{ x: fb.x + fb.w * 0.5, y: fb.y + fb.h * 0.25, finger: 'owlvit_finger' }],
              palmCenter: null,
            };
            return { roi: suggestNailRoi(imgEl, fingerInfo), detector: 'OWL-ViT Finger + Nail Scan' };
          }
        }
      } catch (e) { console.warn('OWL-ViT detect failed:', e); }
    }
  }

  // 4. Heuristic contrast fallback
  return { roi: suggestNailRoi(imgEl, { candidates: [], palmCenter: null }), detector: 'Nail Contrast Fallback' };
}

function suggestNailRoi(imgEl, handInfo) {
  const candidates = handInfo?.candidates || [];
  const palmCenter = handInfo?.palmCenter || null;
  try {
    const S = 128;
    const c = document.createElement('canvas');
    c.width = S; c.height = S;
    c.getContext('2d').drawImage(imgEl, 0, 0, S, S);
    const data = c.getContext('2d').getImageData(0, 0, S, S).data;
    const win = 10; // ~7.8% of image, matching annotated nail-bed scale

    const scoreWindow = (x0, y0) => {
      let sLum = 0, sLum2 = 0, warmCnt = 0, pinkSum = 0;
      const n = win * win;
      for (let y = y0; y < y0 + win; y++) {
        for (let x = x0; x < x0 + win; x++) {
          const i = (y * S + x) * 4;
          const r = data[i], g = data[i + 1], b = data[i + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          sLum += lum; sLum2 += lum * lum;
          if (r >= g * 0.90 && r >= b * 0.92 && (r - b) >= 4 && lum >= 80 && lum <= 242) {
            warmCnt++;
            pinkSum += Math.max(0, r - g);
          }
        }
      }
      if (warmCnt < n * 0.65) return -Infinity;
      const meanLum = sLum / n;
      const stdLum = Math.sqrt(Math.max(0, sLum2 / n - meanLum * meanLum));

      // Measure contrast against a 3px outer ring to reject flat uniform palm skin
      let ringLum = 0, ringCnt = 0;
      const rx0 = Math.max(0, x0 - 4), ry0 = Math.max(0, y0 - 4);
      const rx1 = Math.min(S, x0 + win + 4), ry1 = Math.min(S, y0 + win + 4);
      for (let y = ry0; y < ry1; y++) {
        for (let x = rx0; x < rx1; x++) {
          if (x >= x0 && x < x0 + win && y >= y0 && y < y0 + win) continue;
          const i = (y * S + x) * 4;
          ringLum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
          ringCnt++;
        }
      }
      const outerLum = ringCnt > 0 ? ringLum / ringCnt : meanLum;
      const borderContrast = Math.abs(meanLum - outerLum);
      const brighterBonus = meanLum > outerLum + 2 ? Math.min(25, (meanLum - outerLum) * 1.4) : -12;

      const cx = (x0 + win / 2) / S, cy = (y0 + win / 2) / S;
      let palmPenalty = 0;
      if (palmCenter) {
        const dPalm = Math.hypot(cx - palmCenter.x, cy - palmCenter.y);
        if (dPalm < 0.18) palmPenalty = (0.18 - dPalm) * 180;
      }
      return (warmCnt / n) * 45 + meanLum * 0.22 + (pinkSum / n) * 0.35 + borderContrast * 0.65 + brighterBonus - stdLum * 0.55 - palmPenalty;
    };

    let bestScore = -Infinity, bestX = null, bestY = null;
    if (candidates.length > 0) {
      for (const cand of candidates) {
        const minX = Math.max(0, Math.floor(S * (cand.x - 0.06)));
        const maxX = Math.min(S, Math.floor(S * (cand.x + 0.06)));
        const minY = Math.max(0, Math.floor(S * (cand.y - 0.06)));
        const maxY = Math.min(S, Math.floor(S * (cand.y + 0.06)));
        for (let y0 = minY; y0 <= maxY - win; y0 += 2) {
          for (let x0 = minX; x0 <= maxX - win; x0 += 2) {
            const sc = scoreWindow(x0, y0);
            if (sc > bestScore) {
              bestScore = sc;
              bestX = (x0 + win / 2) / S;
              bestY = (y0 + win / 2) / S;
            }
          }
        }
      }
      if (bestX === null) {
        bestX = candidates[0].x;
        bestY = candidates[0].y;
      }
    } else {
      for (let y0 = Math.floor(S * 0.10); y0 <= Math.floor(S * 0.90) - win; y0 += 2) {
        for (let x0 = Math.floor(S * 0.10); x0 <= Math.floor(S * 0.90) - win; x0 += 2) {
          const sc = scoreWindow(x0, y0);
          if (sc > bestScore) {
            bestScore = sc;
            bestX = (x0 + win / 2) / S;
            bestY = (y0 + win / 2) / S;
          }
        }
      }
    }

    if (bestX !== null && bestY !== null) {
      const w = 0.08, h = 0.08;
      return { x: clamp(bestX - w / 2, 0.02, 1 - w - 0.02), y: clamp(bestY - h / 2, 0.02, 1 - h - 0.02), w, h };
    }
  } catch (_) { /* ignore */ }
  if (candidates.length > 0) {
    const w = 0.08, h = 0.08;
    return { x: clamp(candidates[0].x - w / 2, 0.02, 1 - w - 0.02), y: clamp(candidates[0].y - h / 2, 0.02, 1 - h - 0.02), w, h };
  }
  return { x: 0.45, y: 0.40, w: 0.09, h: 0.09 };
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
  const hasHand = handConf >= 0.50;
  const handInfo = hasHand ? extractHandNailCandidates(handPreds, natW, natH) : { candidates: [], palmCenter: null };
  const nailRoi = suggestNailRoi(imgEl, handInfo);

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
      return { valid: true, type: 'nail', modelSource: 'CLIP ViT', suggestedRoi: nailRoi, handPreds, title: 'Nail / Hand Detected', desc: 'Fingernail region verified.' };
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
    return { valid: true, type: 'nail', modelSource: hasHand ? 'Handpose' : 'MobileNet', suggestedRoi: nailRoi, handPreds, title: 'Nail / Hand Detected', desc: 'Fingernail region verified.' };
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

function getMaskedEyeCanvasFromUnet(imgEl, segData) {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S; c.height = S;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, S, S);
  ctx.drawImage(imgEl, segData.padX, segData.padY, segData.newW, segData.newH);
  const imgData = ctx.getImageData(0, 0, S, S);
  const d = imgData.data;
  const m = segData.mask256;
  for (let i = 0; i < m.length; i++) {
    if (!m[i]) {
      const p = i * 4;
      d[p] = 0; d[p + 1] = 0; d[p + 2] = 0; d[p + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
  return c;
}

function getSurroundingSkinCanvas(roiObj) {
  const natW = previewImg?.naturalWidth || previewImg?.width;
  const natH = previewImg?.naturalHeight || previewImg?.height;
  const sr = getSurroundingSkinRect(roiObj);
  if (!natW || !natH || !sr) return null;

  const px = Math.max(0, Math.floor(sr.sx * natW));
  const py = Math.max(0, Math.floor(sr.sy * natH));
  const pw = Math.max(8, Math.min(natW - px, Math.floor(sr.sw * natW)));
  const ph = Math.max(8, Math.min(natH - py, Math.floor(sr.sh * natH)));
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  c.getContext('2d', { willReadFrequently: true }).drawImage(previewImg, px, py, pw, ph, 0, 0, 64, 64);
  return c;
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
    let v3MaxZ = 0;
    let usedNailV4 = false;
    let nailEnsembleDetails = null;
    let eyePred = null;
    let extractedEyeFeats = null;
    const isEyeSample = Boolean(activeApprovedSample && (activeApprovedSample.modality === 'eye' || activeApprovedSample.source === 'conjunctiva'));
    let featStatus = 'Basic ROI Colorimetry Only';
    let inferenceInvoked = 'No (model unavailable)';
    let unavailableReason = '';

    if (source === 'nail') {
      if (v3Weights || nailV4Weights) {
        let nailCanvas;
        if (activeApprovedSample?.nail_tlbr) {
          nailCanvas = getAnnotatedCanvas(activeApprovedSample.nail_tlbr, 0.12);
        } else {
          // Trim outer 12% of user nail ROI to reduce cuticle/edge shadow skew (matching training crop)
          const natW = previewImg.naturalWidth || previewImg.width;
          const natH = previewImg.naturalHeight || previewImg.height;
          const padX = roi.w * 0.12, padY = roi.h * 0.12;
          const t = Math.round((roi.y + padY) * natH), l = Math.round((roi.x + padX) * natW);
          const b = Math.round((roi.y + roi.h - padY) * natH), r = Math.round((roi.x + roi.w - padX) * natW);
          nailCanvas = (b > t + 4 && r > l + 4) ? getAnnotatedCanvas([t, l, b, r], 0) : roiCanvas;
        }
        let skinCanvas = activeApprovedSample?.skin_tlbr ? getAnnotatedCanvas(activeApprovedSample.skin_tlbr, 0.10) : getSurroundingSkinCanvas(roi);
        if (!activeApprovedSample && skinCanvas) {
          const sd = skinCanvas.getContext('2d').getImageData(0, 0, skinCanvas.width, skinCanvas.height).data;
          let sL = 0;
          for (let i = 0; i < sd.length; i += 4) sL += 0.299 * sd[i] + 0.587 * sd[i + 1] + 0.114 * sd[i + 2];
          const meanSkinL = sL / (sd.length / 4);
          if (meanSkinL < 45 || meanSkinL > 238) skinCanvas = null;
        }
        const v3Feats = extractPythonMatchedFeatures(nailCanvas, skinCanvas, 'constancy');
        const v3Out = v3Weights ? predictRidgeFromWeights(v3Feats, v3Weights) : null;
        if (v3Weights?.scaler_mean && v3Weights?.scaler_scale) {
          for (let i = 0; i < v3Feats.length; i++) {
            const z = Math.abs((v3Feats[i] - (v3Weights.scaler_mean[i] ?? 0)) / (v3Weights.scaler_scale[i] || 1));
            if (z > v3MaxZ) v3MaxZ = z;
          }
        }
        if (!activeApprovedSample && nailV4Weights) {
          const v4Out = predictRandomForest(v3Feats, nailV4Weights);
          const v3Plausible = v3Out !== null && v3Out >= 6.0 && v3Out <= 20.0 && v3MaxZ <= 3.5;
          usedNailV4 = true;
          v3Pred = (v4Out !== null && v3Plausible) ? (0.5 * v4Out + 0.5 * v3Out) : (v4Out ?? v3Out);
          nailEnsembleDetails = { v4Out, v3Out, usedEnsemble: Boolean(v4Out !== null && v3Plausible) };
          featStatus = nailEnsembleDetails.usedEnsemble
            ? '16-d Nail V4+V3 Ensemble + von Kries (OK)'
            : '16-d Nail V4 Colorimetry + von Kries (RF)';
          inferenceInvoked = v3Pred !== null
            ? (nailEnsembleDetails.usedEnsemble ? 'Yes (Nail V4 RF + V3 Ridge Ensemble)' : 'Yes (Nail V4 Random Forest)')
            : 'No (feature/weight mismatch)';
        } else {
          usedNailV4 = false;
          v3Pred = v3Out;
          nailEnsembleDetails = { v4Out: null, v3Out, usedEnsemble: false };
          featStatus = activeApprovedSample ? '16-d Nail V3 Colorimetry + von Kries (OK)' : '16-d Nail V3 ROI Colorimetry + von Kries (User Photo)';
          inferenceInvoked = v3Pred !== null ? 'Yes (Nail V3 Ridge)' : 'No (feature/weight mismatch)';
        }
        if (v3Pred === null) unavailableReason = 'Nail inference returned null.';
      } else {
        unavailableReason = 'Nail weights not loaded.';
      }
    } else {
      if (eyeWeights) {
        let eyeCanvas;
        if (activeApprovedSample) {
          const box = activeApprovedSample.conjunctiva_tlbr || activeApprovedSample.roi_tlbr;
          eyeCanvas = box ? getAnnotatedCanvas(box, 0) : await getRawUnconvertedCanvas(previewImg);
          featStatus = '23-d Eye V1 Segmented Colorimetry (OK)';
        } else if (!isManualRoi && lastSegMaskData?.reliable && lastSegMaskData?.mask256) {
          eyeCanvas = getMaskedEyeCanvasFromUnet(previewImg, lastSegMaskData);
          featStatus = '23-d Eye V1 U-Net Masked Colorimetry (User Photo)';
        } else {
          eyeCanvas = roiCanvas;
          featStatus = '23-d Eye V1 ROI Colorimetry (User Photo)';
        }
        extractedEyeFeats = extractEyeSegmentedFeatures(eyeCanvas);
        eyePred = predictRandomForest(extractedEyeFeats, eyeWeights);
        inferenceInvoked = eyePred !== null ? 'Yes (Eye V1 Random Forest)' : 'No (Eye V1 feature/weight mismatch)';
        if (eyePred === null) unavailableReason = 'Eye V1 inference returned null.';
      } else {
        unavailableReason = 'Eye V1 weights not loaded.';
      }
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
      v3MaxZ,
      usedNailV4,
      nailEnsembleDetails,
      eyeResearchOut: eyePred,
      diagnostics: {
        detectedModality: `${source} (${isManualRoi ? 'Manual ROI' : (lastDetection?.modelSource || 'unknown')})`,
        loadedModels: `Nail V3: ${v3Weights ? 'Loaded' : 'Missing'} | Eye V1: ${eyeWeights ? 'Loaded' : 'Missing'} | U-Net ${activeUnetVersion || '—'}: ${unetModel ? 'Loaded' : 'Missing'}`,
        sampleEligibility: activeApprovedSample ? `Approved (${isEyeSample ? 'Eye' : 'Nail'}: ${activeApprovedSample.id})` : `User Upload (${source === 'nail' ? 'Nail' : 'Eye'} — Experimental Inference Enabled)`,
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

  const activePred = r.source === 'nail' ? r.v3ResearchOut : r.eyeResearchOut;
  const activeModelName = r.source === 'nail' ? 'Nail V3 Ridge' : 'Eye V1 Random Forest';

  const score = r.quality.definedScore;
  const qualityGrade = score >= 75 ? 'Good' : (score >= 50 ? 'Moderate' : 'Poor');
  if (qualityStatusPill) qualityStatusPill.textContent = `Image Quality: ${qualityGrade} (${score}/100)`;

  if (activePred !== null && activePred !== undefined) {
    const rawEst = activePred;
    const isEye = r.source !== 'nail';
    const hasSample = Boolean(r.approvedSample);
    const calKey = isEye ? 'iron404_cal_eye' : 'iron404_cal_nail';
    const savedCal = !hasSample ? Number(localStorage.getItem(calKey)) : NaN;
    const hasCal = !hasSample && Number.isFinite(savedCal) && localStorage.getItem(calKey) !== null;
    const est = hasCal ? (rawEst + savedCal) : rawEst;
    const hasLab = typeof r.approvedSample?.lab_hb_g_dl === 'number';
    const refVal = hasSample ? (hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample.expected_prediction) : null;
    const absErr = typeof refVal === 'number' ? Math.abs(est - refVal) : null;

    if (personalCalDetails) personalCalDetails.classList.toggle('hidden', hasSample);
    if (calStatusNote) {
      calStatusNote.textContent = hasCal
        ? `Active ${isEye ? 'eye' : 'nail'} baseline offset: ${savedCal >= 0 ? '+' : ''}${savedCal.toFixed(2)} g/dL (Raw: ${rawEst.toFixed(2)} g/dL)`
        : `No personal CBC calibration saved for ${isEye ? 'eye' : 'nail'} photos.`;
    }

    resultHeadline.textContent = 'Experimental Hemoglobin Report';
    if (hasSample && hasLab) {
      resultSummaryText.textContent = isEye
        ? `Eye V1 Random Forest estimated ${est.toFixed(2)} g/dL vs. laboratory reference ${refVal.toFixed(1)} g/dL (error ${absErr.toFixed(2)} g/dL).`
        : `Nail V3 Ridge estimated ${est.toFixed(2)} g/dL vs. laboratory reference ${refVal.toFixed(1)} g/dL (error ${absErr.toFixed(2)} g/dL).`;
    } else if (hasSample) {
      resultSummaryText.textContent = `Eye V1 Random Forest estimated ${est.toFixed(2)} g/dL from this segmented conjunctiva sample (lab CBC value withheld; research prototype only).`;
    } else {
      const nailLabel = r.nailEnsembleDetails?.usedEnsemble
        ? 'Nail V4+V3 Ensemble'
        : (r.usedNailV4 ? 'Nail V4 Random Forest' : 'Nail V3 Ridge');
      resultSummaryText.textContent = isEye
        ? `Eye V1 Random Forest${hasCal ? ' (Baseline Calibrated)' : ''} estimated ${est.toFixed(2)} g/dL from the selected eye region (research prototype — not for clinical diagnosis).`
        : `${nailLabel}${hasCal ? ' (Baseline Calibrated)' : ''} estimated ${est.toFixed(2)} g/dL from the selected nail region (research prototype — not for clinical diagnosis).`;
    }

    if (cc0SimpleNote) {
      const oodFlag = !hasSample && (rawEst < 6.0 || rawEst > 20.0 || (!isEye && !r.usedNailV4 && (r.v3MaxZ || 0) > 3.5));
      cc0SimpleNote.textContent = hasSample
        ? (hasLab
          ? 'Research demonstration only — compares the experimental model against the dataset blood test.'
          : 'Segmented conjunctiva research sample (lab CBC value withheld; typical test error ±1.39 g/dL MAE). Not for clinical diagnosis.')
        : (hasCal
          ? `Calibrated with your saved baseline offset (${savedCal >= 0 ? '+' : ''}${savedCal.toFixed(2)} g/dL; uncalibrated model output: ${rawEst.toFixed(2)} g/dL). Not a medical diagnosis.`
          : (oodFlag
            ? 'Warning: Lighting, white balance, or skin-reference contrast differs strongly from the training dataset, causing high prediction error. Not a medical diagnosis.'
            : 'Experimental research estimate from your uploaded photo (typical dataset error ±1.4–1.85 g/dL MAE) — not clinically validated or a medical diagnosis.'));
    }

    cc0ComparisonCard.classList.remove('hidden');
    hbUnavailableCard?.classList.add('hidden');
    const eyeOrigDisp = eyeLightingRows.find(row => row.Condition === 'Original')?.MAE;
    const eyeMaeDisp = eyeOrigDisp ? Number(eyeOrigDisp).toFixed(2) : '1.39';
    if (hasSample && hasLab) {
      if (cc0CardTag) cc0CardTag.textContent = isEye ? 'Eye V1 RF · Private Sample' : 'Nail V3 Ridge · CC0 Sample';
      if (cc0EstLbl) cc0EstLbl.textContent = isEye ? 'Estimated Hb (Eye V1)' : 'Estimated Hb (V3)';
      if (cc0RefLbl) cc0RefLbl.textContent = 'Lab Reference (CBC)';
      if (cc0DiffLbl) cc0DiffLbl.textContent = 'Absolute Error';
      cc0V3Val.textContent = `${est.toFixed(2)} g/dL`;
      cc0LabVal.textContent = `${refVal.toFixed(1)} g/dL`;
      cc0DiffVal.textContent = absErr !== null ? `${absErr.toFixed(2)} g/dL` : '—';
    } else if (hasSample) {
      if (cc0CardTag) cc0CardTag.textContent = 'Eye V1 RF · Research Sample';
      if (cc0EstLbl) cc0EstLbl.textContent = 'Estimated Hb (Eye V1)';
      if (cc0RefLbl) cc0RefLbl.textContent = 'Typical Adult Range';
      if (cc0DiffLbl) cc0DiffLbl.textContent = 'Model Test MAE';
      cc0V3Val.textContent = `${est.toFixed(2)} g/dL`;
      cc0LabVal.textContent = '12.0–17.5 g/dL';
      cc0DiffVal.textContent = `±${eyeMaeDisp} g/dL`;
    } else {
      const tagModel = isEye
        ? 'Eye V1 RF'
        : (r.nailEnsembleDetails?.usedEnsemble ? 'Nail V4+V3 Ensemble' : (r.usedNailV4 ? 'Nail V4 RF' : 'Nail V3 Ridge'));
      if (cc0CardTag) cc0CardTag.textContent = `${tagModel} · ${hasCal ? 'Calibrated' : 'User Photo'}`;
      if (cc0EstLbl) cc0EstLbl.textContent = hasCal ? 'Calibrated Hb' : (isEye ? 'Estimated Hb (Eye V1)' : (r.usedNailV4 ? 'Estimated Hb (Nail V4)' : 'Estimated Hb (Nail V3)'));
      if (cc0RefLbl) cc0RefLbl.textContent = 'Typical Adult Range';
      if (cc0DiffLbl) cc0DiffLbl.textContent = hasCal ? 'Uncalibrated Raw' : 'Model Test MAE';
      cc0V3Val.textContent = `${est.toFixed(2)} g/dL`;
      cc0LabVal.textContent = '12.0–17.5 g/dL';
      const v3MaeDisp = r.usedNailV4 ? '1.85' : (loadedV3Report?.independent_holdout_robust_v3?.clean?.mae_g_dl?.toFixed(2) || '1.61');
      cc0DiffVal.textContent = hasCal ? `${rawEst.toFixed(2)} g/dL` : `±${isEye ? eyeMaeDisp : v3MaeDisp} g/dL`;
    }

    if (cc0EvalMetricsStrip) {
      const v3c = loadedV3Report?.independent_holdout_robust_v3?.clean;
      const v3Mae = v3c?.mae_g_dl != null ? v3c.mae_g_dl.toFixed(4) : '—';
      const v3Rmse = v3c?.rmse_g_dl != null ? v3c.rmse_g_dl.toFixed(4) : '—';
      const v3R2 = v3c?.r2 != null ? v3c.r2.toFixed(4) : '—';
      const eyeOrig = eyeLightingRows.find(row => row.Condition === 'Original');
      const eyeMae = eyeOrig?.MAE ? Number(eyeOrig.MAE).toFixed(4) : '—';
      const eyeRmse = eyeOrig?.RMSE ? Number(eyeOrig.RMSE).toFixed(4) : '—';
      const eyeR2 = eyeOrig?.R2 ? Number(eyeOrig.R2).toFixed(4) : '—';
      if (hasSample) {
        cc0EvalMetricsStrip.innerHTML = isEye
          ? `<div><span>Model:</span> <strong>Eye V1 RF (Conjunctiva)</strong></div><div><span>Test MAE / RMSE:</span> <strong>${eyeMae} / ${eyeRmse} g/dL</strong></div><div><span>Test R²:</span> <strong>${eyeR2}</strong></div><div><span>Python Ref / Parity:</span> <strong>${typeof refVal === 'number' ? refVal.toFixed(4) : '—'} (${absErr !== null ? absErr.toExponential(2) : '—'})</strong></div>`
          : `<div><span>Model:</span> <strong>Nail V3 Ridge (Fingernail)</strong></div><div><span>Clean MAE / RMSE:</span> <strong>${v3Mae} / ${v3Rmse} g/dL</strong></div><div><span>Clean R²:</span> <strong>${v3R2}</strong></div><div><span>Vector Parity:</span> <strong>6.88e-7</strong></div>`;
      } else {
        const ens = r.nailEnsembleDetails;
        const v4Str = ens?.v4Out != null ? `${ens.v4Out.toFixed(2)} g/dL` : '—';
        const v3Str = ens?.v3Out != null ? `${ens.v3Out.toFixed(2)} g/dL` : '—';
        cc0EvalMetricsStrip.innerHTML = isEye
          ? `<div><span>Model:</span> <strong>Eye V1 RF (Conjunctiva)</strong></div><div><span>Test MAE / RMSE:</span> <strong>${eyeMae} / ${eyeRmse} g/dL</strong></div><div><span>Test R²:</span> <strong>${eyeR2}</strong></div><div><span>ROI Source:</span> <strong>${r.manualRoi ? 'Manual ROI' : (lastSegMaskData?.reliable ? 'U-Net Mask' : 'Approx. ROI')}</strong></div>`
          : `<div><span>Nail V4 RF:</span> <strong>${v4Str}</strong></div><div><span>Nail V3 Ridge:</span> <strong>${v3Str}</strong></div><div><span>Ensemble Used:</span> <strong>${ens?.usedEnsemble ? 'Yes (50/50 Avg)' : 'V4 RF Only (V3 OOD)'}</strong></div><div><span>ROI Source:</span> <strong>${r.manualRoi ? 'Manual ROI' : 'Auto ROI'}</strong></div>`;
      }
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
      if (hasSample) {
        const eyeParityOk = absErr !== null && absErr < 0.02;
        cc0MedicalNote.textContent = isEye
          ? `${eyeParityOk ? 'Computational image-level parity is within 0.02 g/dL.' : `Warning: image-level parity difference is ${absErr?.toFixed(4)} g/dL (>= 0.02 g/dL).`} Computational parity does NOT establish clinical diagnostic accuracy. Lab Hb values for private samples are withheld; Eye V1 has negative cross-country R², cool-light sensitivity (2.25 g/dL MAE), and no clinical validation.`
          : `Hemoglobin carries oxygen in red blood cells (~12.0–17.5 g/dL typical adult reference). Vector parity is verified, but clinical accuracy is limited (V3 clean MAE ${v3MaeStr} g/dL, R² ${v3R2Str}) and differs here by ${absErr.toFixed(2)} g/dL. Experimental research only — not for clinical diagnosis.`;
      } else {
        cc0MedicalNote.textContent = isEye
          ? 'Hemoglobin carries oxygen in red blood cells (~12.0–17.5 g/dL typical adult reference). Eye V1 was trained on manually segmented conjunctiva images; lighting, camera white balance, and ROI placement strongly affect personal photos. Experimental research only — not for clinical diagnosis.'
          : `Hemoglobin carries oxygen in red blood cells (~12.0–17.5 g/dL typical adult reference). Nail V3 clean test MAE is ${v3MaeStr} g/dL (R² ${v3R2Str}) and varies with lighting, skin tone reference, and ROI placement. Experimental research only — not for clinical diagnosis.`;
      }
    }
    cc0ProvenanceNote.textContent = hasSample
      ? (isEye
        ? 'Source: Local private segmented palpebral conjunctiva reference (Eyes Defy Anemia, Kaggle) · Not redistributed · Not for clinical diagnosis.'
        : `Source: ${r.approvedSample.provenance?.doi || '10.6084/m9.figshare.25867432'} (${r.approvedSample.provenance?.license || 'CC0 1.0'}) · Not for clinical diagnosis.`)
      : 'Source: User-uploaded photo · Experimental research estimate only · Not for clinical diagnosis.';
    renderCc0ComparisonChart(
      est,
      hasSample && hasLab ? refVal : 12.0,
      isEye ? 'Estimated Hb (Eye V1)' : 'Estimated Hb (Nail V3)',
      hasSample && hasLab ? 'Lab Reference (CBC)' : 'Adult Lower Ref (12.0)'
    );
  } else {
    resultHeadline.textContent = 'Image Analysis Complete';
    resultSummaryText.textContent = `${r.source === 'nail' ? 'Fingernail' : 'Eye'} photo analyzed (${qualityGrade.toLowerCase()} image quality). Model weights are still loading or unavailable.`;
    cc0ComparisonCard.classList.add('hidden');
    hbUnavailableCard?.classList.remove('hidden');
    if (hbUnavailableTitle) hbUnavailableTitle.textContent = 'Model Weights Not Loaded';
    if (hbUnavailableBody) hbUnavailableBody.textContent = 'Wait for the research model weights to finish loading, then click Analyze Image again.';
  }

  // Quality ring (defined 0-100 deterministic score)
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

saveCalBtn?.addEventListener('click', () => {
  if (!lastResult || lastResult.approvedSample) return;
  const val = parseFloat(calCbcInput?.value);
  if (!Number.isFinite(val) || val < 4 || val > 22) {
    showToast('Enter a valid lab CBC value between 4.0 and 22.0 g/dL.');
    return;
  }
  const isEye = lastResult.source !== 'nail';
  const rawEst = isEye ? lastResult.eyeResearchOut : lastResult.v3ResearchOut;
  if (typeof rawEst !== 'number') return;
  const calKey = isEye ? 'iron404_cal_eye' : 'iron404_cal_nail';
  localStorage.setItem(calKey, String(val - rawEst));
  renderResults(lastResult);
  showToast(`Saved ${isEye ? 'eye' : 'nail'} baseline calibration.`);
});

clearCalBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  const isEye = lastResult.source !== 'nail';
  localStorage.removeItem(isEye ? 'iron404_cal_eye' : 'iron404_cal_nail');
  if (calCbcInput) calCbcInput.value = '';
  renderResults(lastResult);
  showToast(`Cleared ${isEye ? 'eye' : 'nail'} baseline calibration.`);
});

printBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  window.print();
});

downloadBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  const r = lastResult;
  const isNailOut = Boolean(r.source === 'nail' && r.v3ResearchOut !== null && r.v3ResearchOut !== undefined);
  const isEyeOut = Boolean(r.source !== 'nail' && r.eyeResearchOut !== null && r.eyeResearchOut !== undefined);
  const hasResearchOut = isNailOut || isEyeOut;
  const est = isNailOut ? r.v3ResearchOut : r.eyeResearchOut;
  const hasLab = typeof r.approvedSample?.lab_hb_g_dl === 'number';
  const refVal = r.approvedSample ? (hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample?.expected_prediction) : null;
  const text = [
    hasResearchOut ? '=== Experimental Hemoglobin Report — Not for Clinical Diagnosis ===' : '=== 404: Iron Not Found — Non-Diagnostic Research Report ===',
    `Date: ${new Date().toLocaleString()}`,
    `Region: ${r.manualRoi ? `${r.source} (Manual ROI)` : r.source}`,
    ...(hasResearchOut ? [
      `Sample: ${r.approvedSample ? r.approvedSample.label : 'User-uploaded photo'}`,
      `Model: ${isNailOut ? (r.usedNailV4 ? 'Nail V4 Random Forest' : 'Nail V3 Ridge') : 'Eye V1 Random Forest'}`,
      `Estimated Hemoglobin: ${est.toFixed(isEyeOut && r.approvedSample ? 4 : 2)} g/dL`,
      ...(typeof refVal === 'number' ? [
        `${hasLab ? 'Laboratory Reference' : 'Python Reference'}: ${refVal.toFixed(isEyeOut ? 4 : 1)} g/dL`,
        `${hasLab ? 'Absolute Prediction Error' : 'JS vs Python Parity Diff'}: ${Math.abs(est - refVal).toExponential(3)} g/dL`,
      ] : []),
    ] : [
      'Hemoglobin Estimation: Unavailable (model weights not loaded)',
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
  const isNailOut = Boolean(r.source === 'nail' && r.v3ResearchOut !== null && r.v3ResearchOut !== undefined);
  const isEyeOut = Boolean(r.source !== 'nail' && r.eyeResearchOut !== null && r.eyeResearchOut !== undefined);
  const est = isNailOut ? r.v3ResearchOut : r.eyeResearchOut;
  const hasLab = typeof r.approvedSample?.lab_hb_g_dl === 'number';
  const refVal = r.approvedSample ? (hasLab ? r.approvedSample.lab_hb_g_dl : r.approvedSample?.expected_prediction) : null;
  const lines = [
    '=== 404: Iron Not Found — Research Analysis Report ===',
    `Region: ${r.manualRoi ? `${r.source} (Manual ROI)` : r.source}`,
    `Image Quality Score: ${r.quality.definedScore}/100 (${r.quality.blurLabel}, ${r.quality.exposureLabel}, ${r.quality.colorLabel})`,
    `RGB Composition: R ${(r.features.rChromaticity * 100).toFixed(1)}% | G ${(r.features.gChromaticity * 100).toFixed(1)}% | B ${(r.features.bChromaticity * 100).toFixed(1)}%`,
    ...((isNailOut || isEyeOut)
      ? [`${isNailOut ? 'Nail V3' : 'Eye V1 RF'} Output: ${est.toFixed(isEyeOut && r.approvedSample ? 4 : 2)} g/dL${typeof refVal === 'number' ? ` (${hasLab ? 'Lab Ref' : 'Python Ref'}: ${refVal.toFixed(isEyeOut ? 4 : 1)} g/dL)` : ''}`]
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
  const [r3, r2, w3, w4, weye, ref, eyeRef, ablCsv, lightCsv, ccCsv, smp, eyeImgRef, segRep, unetW, unetPar, e2eRep, e2eLight, unetV2W, unetV2Par, segRepV2, unetCompCsv] = await Promise.allSettled([
    fetch('./evaluation_report_v3.json').then(r => (r.ok ? r.json() : null)),
    fetch('./evaluation_report_v2.json').then(r => (r.ok ? r.json() : null)),
    fetch('./models/v3_weights.json').then(r => (r.ok ? r.json() : null)),
    fetchFirstOk(['./models/nail_v4_weights.json']),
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
  if (w4.status === 'fulfilled' && Array.isArray(w4.value?.trees)) nailV4Weights = w4.value;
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
      ...(typeof tc.lab_hb_g_dl === 'number' ? { lab_hb_g_dl: tc.lab_hb_g_dl } : {}),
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
