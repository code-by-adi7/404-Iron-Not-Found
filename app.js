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
const DEFAULT_ROI = { x: 0.175, y: 0.175, w: 0.65, h: 0.65 };
const MIN_ROI_SIZE = 0.12;
const CLINICAL_VALIDATED = false;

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
const skinRoiBox = document.getElementById('skin-roi-box');
const roiReadout = document.getElementById('roi-readout');
const resetRoiBtn = document.getElementById('reset-roi-btn');
const heatmapToggleBtn = document.getElementById('heatmap-toggle-btn');
const removeImgBtn = document.getElementById('remove-img-btn');
const samplePillsEl = document.getElementById('sample-pills');

const detectBanner = document.getElementById('detect-banner');
const detectIcon = document.getElementById('detect-icon');
const detectTitle = document.getElementById('detect-title');
const detectDesc = document.getElementById('detect-desc');
const autoSourceHint = document.getElementById('auto-source-hint');

const sourceRadios = document.querySelectorAll('input[name="source"]');
const lightingSelect = document.getElementById('lighting');
const skinToneSelect = document.getElementById('skin-tone');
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
const cc0V3Val = document.getElementById('cc0-v3-val');
const cc0LabVal = document.getElementById('cc0-lab-val');
const cc0DiffVal = document.getElementById('cc0-diff-val');
const cc0MedicalNote = document.getElementById('cc0-medical-note');
const cc0ProvenanceNote = document.getElementById('cc0-provenance-note');
const cc0HbBarCanvas = document.getElementById('cc0-hb-bar-chart');
const hbUnavailableCard = document.getElementById('hb-unavailable-card');
const hbUnavailableTitle = document.getElementById('hb-unavailable-title');
const hbUnavailableBody = document.getElementById('hb-unavailable-body');
const qualityDetailsSection = document.getElementById('quality-details-section');

const imagingNotes = document.getElementById('imaging-notes');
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

/* ── Application State ──────────────────────────────────────── */
let hasImage = false;
let imageValidated = false;
let lastResult = null;
let lastQuality = null;
let lastDetection = null;
let heatmapEnabled = false;
let activeApprovedSample = null;
let approvedSamples = [];

let roi = { ...DEFAULT_ROI };
let roiDebounceId = null;
let heatmapRafId = null;

let mobilenetModel = null;
let cocoSsdModel = null;
let blazefaceModel = null;
let handposeModel = null;
let clipClassifier = null;
let modelReady = false;
let v3Weights = null;

let loadedV3Report = null;
let loadedV2Report = null;
let rgbChartInstance = null;
let cc0BarChartInstance = null;
let datasetChartInstance = null;
let robustnessChartInstance = null;
let modelCompChartInstance = null;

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

async function initModels() {
  setModelStatus('loading', 'Warming AI…');

  // Never keep user waiting longer than 1.6s on the splash loader
  const maxSplashTimer = setTimeout(() => {
    if (loadingProgFill) loadingProgFill.style.width = '100%';
    dismissSplash();
  }, 1600);

  let done = 0;
  const bump = (txt) => {
    done++;
    if (loadingProgFill) loadingProgFill.style.width = `${Math.min(100, done * 25)}%`;
    if (loadingModelStep) loadingModelStep.textContent = txt;
  };

  const results = await Promise.allSettled([
    typeof mobilenet !== 'undefined' ? mobilenet.load({ version: 2, alpha: 1.0 }).then(m => { bump('Vision backbone ready'); return m; }) : Promise.reject('no mobilenet'),
    typeof cocoSsd !== 'undefined' ? cocoSsd.load({ base: 'lite_mobilenet_v2' }).then(m => { bump('Object filter ready'); return m; }) : Promise.reject('no cocoSsd'),
    typeof blazeface !== 'undefined' ? blazeface.load().then(m => { bump('Eye detector ready'); return m; }) : Promise.reject('no blazeface'),
    typeof handpose !== 'undefined' ? handpose.load().then(m => { bump('Nail/hand detector ready'); return m; }) : Promise.reject('no handpose'),
  ]);

  if (results[0].status === 'fulfilled') mobilenetModel = results[0].value;
  if (results[1].status === 'fulfilled') cocoSsdModel = results[1].value;
  if (results[2].status === 'fulfilled') blazefaceModel = results[2].value;
  if (results[3].status === 'fulfilled') handposeModel = results[3].value;

  clearTimeout(maxSplashTimer);
  if (loadingProgFill) loadingProgFill.style.width = '100%';
  dismissSplash();

  modelReady = true;
  updateAnalyzeBtn();
  const count = [mobilenetModel, cocoSsdModel, blazefaceModel, handposeModel].filter(Boolean).length;
  setModelStatus(count > 0 ? 'ready' : 'error', count > 0 ? 'AI Ready' : 'Offline Mode');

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
    console.warn('CLIP background load skipped:', err);
  }
}

function setModelStatus(state, text) {
  if (modelStatusTxt) modelStatusTxt.textContent = text;
  if (modelStatusBar) modelStatusBar.dataset.state = state;
}

initModels();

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

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) { showToast('Please upload an image file.'); return; }
  if (file.size > 10 * 1024 * 1024) { showToast('File too large (max 10 MB).'); return; }

  const reader = new FileReader();
  reader.onload = (e) => {
    activeApprovedSample = null;
    highlightSelectedSamplePill(null);
    applySkinRoiOverlay(null, 0, 0);
    previewImg.onload = async () => {
      roi = { ...DEFAULT_ROI };
      applyRoiBoxStyles();
      detectBanner.classList.remove('hidden', 'is-valid', 'is-invalid');
      detectIcon.textContent = '🔍';
      detectTitle.textContent = 'Detecting region…';
      detectDesc.textContent = 'Checking image type and ROI clarity.';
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
  activeApprovedSample = sample;
  highlightSelectedSamplePill(sample.id);
  previewImg.onload = async () => {
    const natW = previewImg.naturalWidth || previewImg.width;
    const natH = previewImg.naturalHeight || previewImg.height;
    if (sample.nail_tlbr && natW && natH) {
      const [t, l, b, r] = sample.nail_tlbr;
      roi = {
        x: clamp(l / natW, 0, 1 - MIN_ROI_SIZE),
        y: clamp(t / natH, 0, 1 - MIN_ROI_SIZE),
        w: clamp((r - l) / natW, MIN_ROI_SIZE, 1),
        h: clamp((b - t) / natH, MIN_ROI_SIZE, 1),
      };
    } else {
      roi = { ...DEFAULT_ROI };
    }
    applyRoiBoxStyles();
    applySkinRoiOverlay(sample.skin_tlbr, natW, natH);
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
  heatmapCanvas.classList.add('hidden');
  heatmapEnabled = false;
  heatmapToggleBtn.setAttribute('aria-pressed', 'false');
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

function endRoiDrag(e) {
  if (!roiDragState) return;
  try { roiBox.releasePointerCapture(e.pointerId); } catch { }
  roiDragState = null;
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
      else if (lastDetection.type === 'eye' && r.value === 'nail') setSelectedSource('sclera');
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
  analyzeBtn.disabled = !(hasImage && imageValidated && modelReady && src !== null && !mismatch);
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
      roi = detection.suggestedRoi;
      applyRoiBoxStyles();
    }
    if (detection.type === 'nail') {
      setSelectedSource('nail');
      autoSourceHint.textContent = `Auto-selected: Nail Bed (${detection.modelSource})`;
    } else if (detection.type === 'eye') {
      if (getSelectedSource() !== 'conjunctiva') setSelectedSource('sclera');
      autoSourceHint.textContent = `Auto-selected: Eye (${detection.modelSource})`;
    }
  } else if (!detection.valid) {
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

function roiFromLandmark(pt, natW, natH, boxFrac = 0.34) {
  if (!pt || !natW || !natH) return null;
  const cx = clamp(pt[0] / natW, 0.1, 0.9), cy = clamp(pt[1] / natH, 0.1, 0.9);
  const w = clamp(boxFrac, MIN_ROI_SIZE, 0.65), h = clamp(boxFrac, MIN_ROI_SIZE, 0.65);
  return { x: clamp(cx - w / 2, 0, 1 - w), y: clamp(cy - h / 2, 0, 1 - h), w, h };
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
    ? roiFromLandmark(handPreds[0].annotations.middleFinger[3], natW, natH, 0.36) : null;

  let faceConf = 0;
  if (facePreds.length > 0) {
    const p = facePreds[0].probability;
    faceConf = Array.isArray(p) ? p[0] : (p ?? 0);
  }
  const hasFace = faceConf >= 0.70;
  const eyeRoi = hasFace && facePreds[0].landmarks?.[0]
    ? roiFromLandmark(facePreds[0].landmarks[0], natW, natH, 0.28) : null;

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
      return { valid: true, type: 'eye', modelSource: 'CLIP ViT', suggestedRoi: eyeRoi, title: 'Eye Region Detected', desc: 'Ocular region verified (CV demo only).' };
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
    return { valid: true, type: 'eye', modelSource: src, suggestedRoi: eyeRoi, title: 'Eye Region Detected', desc: 'Ocular region verified (CV demo only).' };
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

/* ── Analyze Button Handler ─────────────────────────────────── */
analyzeBtn?.addEventListener('click', async () => {
  if (!hasImage || !imageValidated || !modelReady || !getSelectedSource()) return;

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
    if (activeApprovedSample && source === 'nail' && v3Weights) {
      const nailCanvas = activeApprovedSample.nail_tlbr ? getAnnotatedCanvas(activeApprovedSample.nail_tlbr, 0.12) : roiCanvas;
      const skinCanvas = activeApprovedSample.skin_tlbr ? getAnnotatedCanvas(activeApprovedSample.skin_tlbr, 0.10) : null;
      v3Pred = predictRidgeFromWeights(extractPythonMatchedFeatures(nailCanvas, skinCanvas, 'constancy'), v3Weights);
    }

    lastResult = {
      source,
      features: colorFeat,
      quality,
      roi: { ...roi },
      approvedSample: activeApprovedSample,
      v3ResearchOut: v3Pred,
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
  resultRegionBadge.textContent = `Region: ${sourceNames[r.source]}`;

  if (qualityDetailsSection) qualityDetailsSection.open = false;

  if (r.approvedSample && r.source === 'nail' && r.v3ResearchOut !== null) {
    const est = r.v3ResearchOut;
    const lab = r.approvedSample.lab_hb_g_dl;
    const absErr = Math.abs(est - lab);
    resultHeadline.textContent = 'Experimental Hemoglobin Report';
    resultSummaryText.textContent = `For this approved CC0 sample, the V3 model estimated ${est.toFixed(2)} g/dL compared to the dataset's laboratory CBC reference of ${lab.toFixed(1)} g/dL (absolute error ${absErr.toFixed(2)} g/dL).`;
    cc0ComparisonCard.classList.remove('hidden');
    hbUnavailableCard?.classList.add('hidden');
    cc0V3Val.textContent = `${est.toFixed(2)} g/dL`;
    cc0LabVal.textContent = `${lab.toFixed(1)} g/dL`;
    cc0DiffVal.textContent = `${absErr.toFixed(2)} g/dL`;
    if (cc0MedicalNote) {
      const rangeNote = lab < 12.0
        ? 'The laboratory reference is below typical adult hemoglobin ranges (~12.0–17.5 g/dL), which in clinical practice can indicate low hemoglobin.'
        : 'The laboratory reference falls within typical adult hemoglobin ranges (~12.0–17.5 g/dL).';
      cc0MedicalNote.textContent = `${rangeNote} Here, the V3 fingernail colour model differs from the lab measurement by ${absErr.toFixed(2)} g/dL. Experimental research output only — not for clinical diagnosis.`;
    }
    cc0ProvenanceNote.textContent = `Source: ${r.approvedSample.provenance?.doi || '10.6084/m9.figshare.25867432'} (${r.approvedSample.provenance?.license || 'CC0 1.0'}) · Not for clinical diagnosis.`;
    renderCc0ComparisonChart(est, lab);
  } else if (r.source !== 'nail') {
    resultHeadline.textContent = 'Hemoglobin Estimation Unavailable';
    resultSummaryText.textContent = 'Automatic detection identified an eye region. Hemoglobin estimation is unavailable for ocular images.';
    cc0ComparisonCard.classList.add('hidden');
    hbUnavailableCard?.classList.remove('hidden');
    if (hbUnavailableTitle) hbUnavailableTitle.textContent = 'Eye Region Detected — Fingernail Model Not Applicable';
    if (hbUnavailableBody) hbUnavailableBody.textContent = 'The V3 Ridge regression model was trained exclusively on fingernail-bed images and is never applied to eye (sclera or inner eyelid) photos. No hemoglobin value or anemia probability is fabricated. Select an approved CC0 fingernail sample to view experimental hemoglobin estimation.';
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

function renderCc0ComparisonChart(v3Val, labVal) {
  if (!cc0HbBarCanvas || !window.Chart) return;
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const textCol = isDark ? '#94a3b8' : '#475569';
  const gridCol = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(15,23,42,0.07)';
  if (cc0BarChartInstance) cc0BarChartInstance.destroy();
  cc0BarChartInstance = new window.Chart(cc0HbBarCanvas, {
    type: 'bar',
    data: {
      labels: ['Estimated Hb (V3)', 'Lab Reference (CBC)'],
      datasets: [{
        data: [+v3Val.toFixed(2), +labVal.toFixed(1)],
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
  const isCc0 = Boolean(r.approvedSample && r.source === 'nail' && r.v3ResearchOut !== null);
  const text = [
    isCc0 ? '=== Experimental Hemoglobin Report — Not for Clinical Diagnosis ===' : '=== 404: Iron Not Found — Hemoglobin Research Report ===',
    `Date: ${new Date().toLocaleString()}`,
    `Region: ${r.source}`,
    ...(isCc0 ? [
      `Sample: ${r.approvedSample.label}`,
      `Estimated Hemoglobin (V3): ${r.v3ResearchOut.toFixed(2)} g/dL`,
      `Laboratory Reference:      ${r.approvedSample.lab_hb_g_dl.toFixed(1)} g/dL`,
      `Absolute Prediction Error: ${Math.abs(r.v3ResearchOut - r.approvedSample.lab_hb_g_dl).toFixed(2)} g/dL`,
    ] : [
      'Hemoglobin Estimation: Unavailable (non-diagnostic / unvalidated or non-fingernail region)',
    ]),
    `Image Quality Score: ${r.quality.definedScore}/100 (${r.quality.blurLabel}, ${r.quality.exposureLabel}, ${r.quality.colorLabel})`,
    'Disclaimer: Experimental research prototype only. Not for clinical diagnosis.',
  ].join('\n');
  const blob = new Blob([text], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = isCc0 ? 'experimental-hemoglobin-report.txt' : 'anemia-research-report.txt';
  a.click();
  URL.revokeObjectURL(url);
  showToast('Downloaded report (.txt).');
});

shareBtn?.addEventListener('click', () => {
  if (!lastResult) return;
  const r = lastResult;
  const lines = [
    '=== 404: Iron Not Found — Non-Diagnostic Analysis Report ===',
    `Region: ${r.source}`,
    `Image Quality Score: ${r.quality.definedScore}/100 (${r.quality.blurLabel}, ${r.quality.exposureLabel}, ${r.quality.colorLabel})`,
    `RGB Composition: R ${(r.features.rChromaticity * 100).toFixed(1)}% | G ${(r.features.gChromaticity * 100).toFixed(1)}% | B ${(r.features.bChromaticity * 100).toFixed(1)}%`,
    ...(r.approvedSample && r.v3ResearchOut !== null ? [`CC0 Sample V3 Output: ${r.v3ResearchOut.toFixed(2)} g/dL (Lab Ref: ${r.approvedSample.lab_hb_g_dl.toFixed(1)} g/dL)`] : []),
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
}

async function autoLoadArtifacts() {
  const [r3, r2, w3, ref, smp] = await Promise.allSettled([
    fetch('./evaluation_report_v3.json').then(r => (r.ok ? r.json() : null)),
    fetch('./evaluation_report_v2.json').then(r => (r.ok ? r.json() : null)),
    fetch('./models/v3_weights.json').then(r => (r.ok ? r.json() : null)),
    fetch('./models/reference_parity_check.json').then(r => (r.ok ? r.json() : null)),
    fetch('./samples/approved_samples.json').then(r => (r.ok ? r.json() : null)),
  ]);

  if (r3.status === 'fulfilled' && r3.value) loadedV3Report = r3.value;
  if (r2.status === 'fulfilled' && r2.value) loadedV2Report = r2.value;
  if (w3.status === 'fulfilled' && w3.value?.coef) v3Weights = w3.value;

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
  populateResearchMetrics();
}

autoLoadArtifacts();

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
