// ─── CONFIG ───────────────────────────────────────────────
const API_BASE = 'http://localhost:8000';
const DETECTION_INTERVAL_MS = 2500;   // interval between detections (ms)
const RESULT_DISPLAY_DURATION = 6000; // ms before result fades
const THUMBNAIL_EXPIRE_MS = 8000;     // ms before thumbnail disappears from strip

// ─── STATE ────────────────────────────────────────────────
let stream = null;
let detectionInterval = null;
let isDetecting = false;
let soundEnabled = true;
let continuousMode = false;
let autoCaptureEnabled = true;
let showLowConfidence = false;
let history = [];
let resultClearTimer = null;
let frameCount = 0;
let lastFpsTime = Date.now();
let lastSpokeText = '';

const video = document.getElementById('videoFeed');
const captureCanvas = document.getElementById('captureCanvas');
const overlayCanvas = document.getElementById('canvasOverlay');
const overlayCtx = overlayCanvas.getContext('2d');

// ─── INIT ─────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadEvalMetrics();
});

// ─── CAMERA ───────────────────────────────────────────────
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
      audio: false
    });

    video.srcObject = stream;
    video.style.display = 'block';
    document.getElementById('cameraPlaceholder').style.display = 'none';
    document.getElementById('startBtn').style.display = 'none';
    document.getElementById('stopBtn').style.display = 'flex';

    video.onloadedmetadata = () => {
      const w = video.videoWidth, h = video.videoHeight;
      overlayCanvas.width = w;
      overlayCanvas.height = h;
      captureCanvas.width = w;
      captureCanvas.height = h;
      document.getElementById('resolutionPill').textContent = `${w} × ${h}`;
    };

    setStatus('active', '● Active');
    document.getElementById('cameraWrapper').classList.add('scanning');
    startDetectionLoop();
    showToast('✅', 'Caméra activée — Détection en cours');

    // FPS counter
    setInterval(updateFPS, 1000);

  } catch (err) {
    showToast('❌', `Erreur caméra : ${err.message}`);
    console.error(err);
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  stopDetectionLoop();
  video.style.display = 'none';
  video.srcObject = null;
  document.getElementById('cameraPlaceholder').style.display = 'flex';
  document.getElementById('startBtn').style.display = 'flex';
  document.getElementById('stopBtn').style.display = 'none';
  document.getElementById('cameraWrapper').classList.remove('scanning');
  setStatus('idle', 'Inactif');
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  showToast('⏹', 'Caméra arrêtée');
}

function updateFPS() {
  const now = Date.now();
  const elapsed = (now - lastFpsTime) / 1000;
  const fps = Math.round(frameCount / elapsed);
  document.getElementById('fpsLabel').textContent = `${fps} FPS`;
  frameCount = 0;
  lastFpsTime = now;
}

// ─── DETECTION LOOP ───────────────────────────────────────
function startDetectionLoop() {
  if (detectionInterval) clearInterval(detectionInterval);
  detectionInterval = setInterval(detectFrame, DETECTION_INTERVAL_MS);
  // Also track frames for FPS
  requestAnimationFrame(countFrames);
}

function stopDetectionLoop() {
  if (detectionInterval) clearInterval(detectionInterval);
  detectionInterval = null;
}

function countFrames() {
  frameCount++;
  if (stream) requestAnimationFrame(countFrames);
}

async function detectFrame() {
  if (!stream || !video.videoWidth || isDetecting) return;

  isDetecting = true;
  setStatus('detecting', '⟳ Analyse...');

  try {
    const ctx = captureCanvas.getContext('2d');
    ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    const imageDataUrl = captureCanvas.toDataURL('image/jpeg', 0.85);

    const blob = dataURLToBlob(imageDataUrl);
    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');

    const response = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const result = await response.json();

    if (!showLowConfidence && result.low_confidence) {
      setStatus('active', '● Active');
      isDetecting = false;
      return;
    }

    displayResult(result, imageDataUrl);

    if (autoCaptureEnabled) {
      addCaptureThumbnail(imageDataUrl, result);
    }

    addToHistory(result, imageDataUrl);

    if (soundEnabled) {
      speak(result.action);
    }

    if (!continuousMode) {
      stopDetectionLoop();
      setTimeout(() => {
        if (stream) startDetectionLoop();
      }, RESULT_DISPLAY_DURATION + 1000);
    }

    setStatus('active', '● Active');

  } catch (err) {
    console.error('Detection error:', err);
    setStatus('active', '● Active');
  }

  isDetecting = false;
}

// ─── DISPLAY RESULT ───────────────────────────────────────
function displayResult(result, imageDataUrl) {
  const card = document.getElementById('detectionCard');
  const banner = document.getElementById('detectionBanner');
  const noDetect = document.getElementById('noDetection');
  const detectResult = document.getElementById('detectionResult');

  // Set color
  const color = result.couleur || '#00d4ff';
  card.style.setProperty('--result-color', color);
  card.classList.add('has-result');
  banner.style.background = color;

  document.getElementById('resultIcon').textContent = '❓';
  document.getElementById('resultIconWrap').style.setProperty('--result-color', color);
  document.getElementById('resultName').textContent = result.nom;
  document.getElementById('resultTypeBadge').textContent = result.type?.toUpperCase() || 'INFO';
  document.getElementById('resultTypeBadge').style.setProperty('--result-color', color);
  document.getElementById('resultSignif').textContent = result.signification;
  document.getElementById('resultAction').textContent = result.action;

  const confPct = Math.round(result.confidence * 100);
  document.getElementById('confValue').textContent = `${confPct}%`;
  setTimeout(() => {
    document.getElementById('confBarFill').style.width = `${confPct}%`;
    document.getElementById('confBarFill').style.setProperty('--result-color', color);
  }, 50);

  // Captured image
  if (imageDataUrl) {
    document.getElementById('capturedImg').src = imageDataUrl;
    document.getElementById('capturedTimestamp').textContent = new Date().toLocaleTimeString('fr-FR');
    document.getElementById('capturedImgWrap').style.display = 'block';
  }

  // Top 3
  const top3List = document.getElementById('top3List');
  top3List.innerHTML = '';
  if (result.top3) {
    result.top3.forEach((item, i) => {
      const div = document.createElement('div');
      div.className = 'top3-item';
      div.innerHTML = `
        <span class="top3-rank">#${i + 1}</span>
        <span class="top3-name">${item.nom}</span>
        <span class="top3-conf">${Math.round(item.confidence * 100)}%</span>
      `;
      top3List.appendChild(div);
    });
  }

  noDetect.style.display = 'none';
  detectResult.style.display = 'block';

  // Draw overlay on canvas
  drawDetectionOverlay(color, result.nom);

  // Auto-clear after timeout
  if (resultClearTimer) clearTimeout(resultClearTimer);
  resultClearTimer = setTimeout(() => {
    clearResult();
  }, RESULT_DISPLAY_DURATION);
}

function clearResult() {
  document.getElementById('noDetection').style.display = 'flex';
  document.getElementById('detectionResult').style.display = 'none';
  document.getElementById('detectionCard').classList.remove('has-result');
  document.getElementById('confBarFill').style.width = '0%';
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function drawDetectionOverlay(color, label) {
  const w = overlayCanvas.width;
  const h = overlayCanvas.height;
  overlayCtx.clearRect(0, 0, w, h);

  // Draw frame flash
  overlayCtx.strokeStyle = color;
  overlayCtx.lineWidth = 3;
  overlayCtx.shadowBlur = 20;
  overlayCtx.shadowColor = color;
  overlayCtx.strokeRect(4, 4, w - 8, h - 8);

  // Label
  overlayCtx.shadowBlur = 0;
  overlayCtx.fillStyle = 'rgba(0,0,0,0.7)';
  overlayCtx.fillRect(10, 10, Math.min(label.length * 9 + 20, w - 20), 32);
  overlayCtx.fillStyle = color;
  overlayCtx.font = 'bold 14px Exo 2, sans-serif';
  overlayCtx.fillText(label, 20, 30);

  setTimeout(() => {
    overlayCtx.clearRect(0, 0, w, h);
  }, RESULT_DISPLAY_DURATION);
}

// ─── CAPTURE THUMBNAILS ───────────────────────────────────
function addCaptureThumbnail(imageDataUrl, result) {
  const strip = document.getElementById('capturesScroll');

  const thumb = document.createElement('div');
  thumb.className = 'capture-thumb';
  thumb.title = result.nom;
  thumb.innerHTML = `
    <img src="${imageDataUrl}" alt="capture" />
    <div class="thumb-label" style="background:${result.couleur}99">${result.nom.substring(0, 12)}</div>
  `;
  thumb.style.borderColor = result.couleur;
  thumb.onclick = () => showToast('ℹ️', result.nom);

  strip.appendChild(thumb);
  strip.scrollLeft = strip.scrollWidth;

  // Auto-remove after THUMBNAIL_EXPIRE_MS
  setTimeout(() => {
    thumb.style.opacity = '0';
    thumb.style.transform = 'scale(0)';
    thumb.style.transition = 'all 0.3s';
    setTimeout(() => thumb.remove(), 300);
  }, THUMBNAIL_EXPIRE_MS);
}

// ─── HISTORY ──────────────────────────────────────────────
function addToHistory(result, imageDataUrl) {
  const entry = {
    ...result,
    imageDataUrl,
    timestamp: new Date(),
    id: Date.now()
  };
  history.unshift(entry);

  updateHistoryUI();
  document.getElementById('historyBadgeCount').textContent = history.length;
}

function updateHistoryUI() {
  const list = document.getElementById('historyList');
  const empty = document.getElementById('historyEmpty');
  const count = document.getElementById('historyCount');

  count.textContent = `${history.length} détection${history.length !== 1 ? 's' : ''}`;

  if (history.length === 0) {
    empty.style.display = 'flex';
    list.innerHTML = '';
    return;
  }

  empty.style.display = 'none';
  list.innerHTML = '';

  // Show last 8 in sidebar
  history.slice(0, 8).forEach(entry => {
    const item = document.createElement('div');
    item.className = 'history-item';
    const pct = Math.round(entry.confidence * 100);
    const time = entry.timestamp.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

    item.innerHTML = `
      <img src="${entry.imageDataUrl}" alt="capture" />
      <div class="history-item-info">
        <div class="history-item-name">${entry.nom}</div>
        <div class="history-item-meta">
          <span>${time}</span>
        </div>
      </div>
      <div class="history-item-conf" style="background:${entry.couleur}22;color:${entry.couleur}">${pct}%</div>
    `;
    item.onclick = () => displayResult(entry, entry.imageDataUrl);
    list.appendChild(item);
  });
}

// ─── HISTORY MODAL ────────────────────────────────────────
function openHistoryModal() {
  const modal = document.getElementById('historyModal');
  const list = document.getElementById('modalHistoryList');

  list.innerHTML = '';

  if (history.length === 0) {
    list.innerHTML = '<div class="history-empty"><span style="font-size:24px">📭</span><span>Aucune détection enregistrée</span></div>';
  } else {
    history.forEach(entry => {
      const time = entry.timestamp.toLocaleString('fr-FR');
      const pct = Math.round(entry.confidence * 100);
      const item = document.createElement('div');
      item.className = 'modal-history-item';
      item.innerHTML = `
        <img src="${entry.imageDataUrl}" alt="capture" />
        <div class="modal-history-info">
          <div class="modal-history-name" style="color:${entry.couleur}">${entry.nom}</div>
          <div class="modal-history-action">${entry.action}</div>
          <div class="modal-history-meta">🕘 ${time} &nbsp;·&nbsp; Confiance : ${pct}%</div>
        </div>
      `;
      list.appendChild(item);
    });
  }

  modal.classList.add('open');
}

function closeHistoryModal(event) {
  if (event.target === document.getElementById('historyModal')) {
    document.getElementById('historyModal').classList.remove('open');
  }
}

function closeHistoryModalDirect() {
  document.getElementById('historyModal').classList.remove('open');
}

// ─── TOGGLES ──────────────────────────────────────────────
function toggleSound() {
  soundEnabled = !soundEnabled;
  document.getElementById('toggleSound').classList.toggle('on', soundEnabled);
  showToast(soundEnabled ? '🔊' : '🔇', soundEnabled ? 'Son activé' : 'Son désactivé');
}

function toggleContinuous() {
  continuousMode = !continuousMode;
  document.getElementById('toggleContinuous').classList.toggle('on', continuousMode);
  showToast('🔄', continuousMode ? 'Mode continu activé' : 'Mode pause activé');
  if (stream && continuousMode && !detectionInterval) startDetectionLoop();
}

function toggleAutoCapture() {
  autoCaptureEnabled = !autoCaptureEnabled;
  document.getElementById('toggleAutoCapture').classList.toggle('on', autoCaptureEnabled);
  showToast('📸', autoCaptureEnabled ? 'Capture automatique activée' : 'Capture automatique désactivée');
}

function toggleLowConf() {
  showLowConfidence = !showLowConfidence;
  document.getElementById('toggleLowConf').classList.toggle('on', showLowConfidence);
  showToast('⚠️', showLowConfidence ? 'Affichage faible confiance ON' : 'Affichage faible confiance OFF');
}

// ─── SPEECH ───────────────────────────────────────────────
function speak(text) {
  if (!soundEnabled || !text || text === lastSpokeText) return;
  lastSpokeText = text;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = 'fr-FR';
  utterance.rate = 0.95;
  utterance.pitch = 1.0;
  utterance.volume = 1.0;

  // Pick best French voice if available
  const voices = window.speechSynthesis.getVoices();
  const frVoice = voices.find(v => v.lang.startsWith('fr'));
  if (frVoice) utterance.voice = frVoice;

  window.speechSynthesis.speak(utterance);
  setTimeout(() => { lastSpokeText = ''; }, 5000);
}

// ─── EVAL METRICS ─────────────────────────────────────────
async function loadEvalMetrics() {
  try {
    const res = await fetch(`${API_BASE}/eval`);
    if (!res.ok) return;
    const data = await res.json();
    if (data.val_accuracy) {
      document.getElementById('metricAcc').textContent = `${(data.val_accuracy * 100).toFixed(1)}%`;
    }
    if (data.weighted_f1) {
      document.getElementById('metricF1').textContent = `${(data.weighted_f1 * 100).toFixed(1)}%`;
    }
    if (data.num_classes) {
      document.getElementById('metricClasses').textContent = data.num_classes;
    }
    if (data.total_params) {
      const m = (data.total_params / 1e6).toFixed(1);
      document.getElementById('metricParams').textContent = `${m}M`;
    }
  } catch (e) {
    // API not running yet
  }
}

// ─── STATUS ───────────────────────────────────────────────
function setStatus(type, text) {
  const badge = document.getElementById('statusBadge');
  badge.className = `status-badge ${type}`;
  document.getElementById('statusText').textContent = text;
}

// ─── TOAST ────────────────────────────────────────────────
let toastTimer = null;
function showToast(icon, msg) {
  document.getElementById('toastIcon').textContent = icon;
  document.getElementById('toastMsg').textContent = msg;
  const toast = document.getElementById('toast');
  toast.classList.add('show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 2800);
}

// ─── UTILS ────────────────────────────────────────────────
function dataURLToBlob(dataURL) {
  const [header, data] = dataURL.split(',');
  const mime = header.match(/:(.*?);/)[1];
  const binary = atob(data);
  const array = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) array[i] = binary.charCodeAt(i);
  return new Blob([array], { type: mime });
}