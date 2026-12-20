/**
 * app.js
 * Frontend JavaScript for Auto-Translate-Video v2 UI.
 * Handles: API calls, SSE progress streaming, job history, metadata modal, UI state.
 */

// ─── State ────────────────────────────────────────────────────────────────────
let currentJobId = null;
let currentJobStatus = null;
let sseSource = null;
let pollInterval = null;
let hasBusyQueue = false;
let historyTimer = null;
let queueToastTimer = null;

// 9-step pipeline: step key → progress range
const STEP_PROGRESS = {
  download:     [0,   10],
  extract_audio:[10,  16],
  bgm:          [16,  22],
  asr:          [22,  40],
  translate:    [40,  54],
  tts:          [54,  70],
  audio_merge:  [70,  80],
  video_merge:  [80,  88],
  metadata:     [88,  93],
  upload:       [93,  99],
  done:         [100, 100],
};

// Keywords in step labels → step key
const STEP_KEYWORDS = {
  download:     ["download", "tải video", "step 1"],
  extract_audio:["extract", "step 2:", "original_audio"],
  bgm:          ["bgm", "background", "nhạc nền", "duck", "demucs", "step 2.5"],
  asr:          ["whisper", "asr", "speech", "nhận diện", "step 3"],
  translate:    ["translat", "dịch", "step 4"],
  tts:          ["tts", "lồng tiếng", "vbee", "edge-tts", "step 5"],
  audio_merge:  ["audio_vi_full", "build audio", "step 6"],
  video_merge:  ["dubbed_video", "merg", "step 7"],
  metadata:     ["metadata", "youtube", "step 8"],
  upload:       ["upload", "step 9"],
  done:         ["complete", "hoàn", "pipeline complete"],
};

const STEP_ORDER = Object.keys(STEP_PROGRESS);

// ─── Sub-Only Pipeline Step Configuration ─────────────────────────────────────
const SUB_STEP_PROGRESS = {
  download:     [0,   5],
  extract_audio:[5,  10],
  asr:          [10,  52],
  translate:    [52,  78],
  format_sub:   [78,  85],
  burn_sub:     [85,  99],
  done:         [100, 100],
};

const SUB_STEP_KEYWORDS = {
  download:     ["download", "tải video", "step 1"],
  extract_audio:["extract", "step 2:", "original_audio", "audio extracted"],
  asr:          ["whisper", "asr", "speech", "nhận diện", "chunk", "step 3"],
  translate:    ["translat", "dịch", "step 4"],
  format_sub:   ["format", "subtitle", "srt", "ass", "step 5"],
  burn_sub:     ["burn", "ffmpeg", "step 6"],
  done:         ["complete", "hoàn", "pipeline complete", "vietsub complete"],
};

const SUB_STEP_ORDER = Object.keys(SUB_STEP_PROGRESS);

// ─── Pipeline Modes ──────────────────────────────────────────────────────────
let currentMode = "sub";

function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll(".mode-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });

  const subOptions = document.querySelectorAll(".sub-mode-option");
  const dubOptions = document.querySelectorAll(".dub-mode-option");

  if (mode === "sub") {
    subOptions.forEach(el => el.style.display = "");
    dubOptions.forEach(el => el.style.display = "none");
    const dubInd = document.getElementById("stepsIndicatorDub");
    const subInd = document.getElementById("stepsIndicatorSub");
    if (dubInd) dubInd.style.display = "none";
    if (subInd) subInd.style.display = "";
  } else {
    subOptions.forEach(el => el.style.display = "none");
    dubOptions.forEach(el => el.style.display = "");
    const dubInd = document.getElementById("stepsIndicatorDub");
    const subInd = document.getElementById("stepsIndicatorSub");
    if (dubInd) dubInd.style.display = "";
    if (subInd) subInd.style.display = "none";
  }

  updateTranslateBtnText();
}

function updateTranslateBtnText() {
  const transBtn = document.getElementById("btnTranslate");
  if (!transBtn) return;
  if (hasBusyQueue) {
    if (activeInputTab === "file") {
      transBtn.innerHTML = '<span class="btn-icon">📤</span> Upload & Thêm Vào Hàng Đợi';
    } else {
      transBtn.innerHTML = '<span class="btn-icon">➕</span> Thêm Vào Hàng Đợi';
    }
    return;
  }
  if (currentMode === "sub") {
    if (activeInputTab === "file") {
      transBtn.innerHTML = '<span class="btn-icon">📤</span> Upload & Vietsub';
    } else {
      transBtn.innerHTML = '<span class="btn-icon">⚡</span> Bắt Đầu Tạo Vietsub';
    }
  } else {
    if (activeInputTab === "file") {
      transBtn.innerHTML = '<span class="btn-icon">📤</span> Upload & Dịch';
    } else {
      transBtn.innerHTML = '<span class="btn-icon">🚀</span> Bắt Đầu Dịch Thuật';
    }
  }
}

function showQueueToast(msg, type = "warning", durationMs = 7000) {
  const el = document.getElementById("queueToast");
  if (!el) return;
  el.className = `queue-toast ${type === "warning" ? "" : type}`.trim();
  el.innerHTML = `<span>${escHtml(msg)}</span><button class="btn-icon-only" onclick="this.parentElement.classList.add('hidden')" title="Đóng">✕</button>`;
  el.classList.remove("hidden");
  clearTimeout(queueToastTimer);
  if (durationMs > 0) {
    queueToastTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, durationMs);
  }
}

function clearInputForm() {
  if (activeInputTab === "url") {
    const urlInput = document.getElementById("videoUrl");
    if (urlInput) urlInput.value = "";
    const preview = document.getElementById("videoPreview");
    if (preview) preview.classList.add("hidden");
  } else {
    selectedFile = null;
    const fileInput = document.getElementById("localVideoFile");
    if (fileInput) fileInput.value = "";
    const dropzone = document.getElementById("fileDropzone");
    const fileInfo = document.getElementById("fileInfo");
    if (dropzone) dropzone.classList.remove("hidden");
    if (fileInfo) fileInfo.classList.add("hidden");
  }
}

function scheduleHistoryRefresh(fast = false) {
  clearTimeout(historyTimer);
  historyTimer = setTimeout(loadJobHistory, fast ? 3000 : 15000);
}

// ─── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  setMode("sub");
  checkServerHealth();
  loadJobHistory();

  document.getElementById("videoUrl").addEventListener("keydown", (e) => {
    if (e.key === "Enter") startTranslation();
  });

  let previewTimer = null;
  document.getElementById("videoUrl").addEventListener("input", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(tryAutoPreview, 800);
  });

  document.getElementById("btnPreview").addEventListener("click", () => {
    const url = document.getElementById("videoUrl").value.trim();
    if (url) fetchPreview(url);
  });

  initTabs();
  initFileDropzone();
});

// ─── Input Tabs ───────────────────────────────────────────────────────────────
let activeInputTab = "url";

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
      
      const tab = e.target.dataset.tab;
      activeInputTab = tab;
      e.target.classList.add("active");
      document.getElementById(`tab-${tab}`).classList.add("active");
      
      updateTranslateBtnText();
    });
  });
}

// ─── File Dropzone ────────────────────────────────────────────────────────────
let selectedFile = null;

function initFileDropzone() {
  const dropzone = document.getElementById("fileDropzone");
  const fileInput = document.getElementById("localVideoFile");
  const btnRemove = document.getElementById("btnRemoveFile");

  // Prevent defaults
  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, preventDefaults, false);
  });

  function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  // Highlight
  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, () => dropzone.classList.add("dragging"), false);
  });
  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, () => dropzone.classList.remove("dragging"), false);
  });

  // Handle drop
  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    handleFiles(files);
  }, false);

  // Handle click
  fileInput.addEventListener('change', function() {
    handleFiles(this.files);
  });

  // Remove file
  btnRemove.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = "";
    document.getElementById("fileDropzone").classList.remove("hidden");
    document.getElementById("fileInfo").classList.add("hidden");
  });
}

function handleFiles(files) {
  if (files.length === 0) return;
  const file = files[0];
  
  // Basic validation
  const validExts = ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.ts', '.m4v'];
  const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
  if (!validExts.includes(ext)) {
    alert("Định dạng file không hỗ trợ!");
    return;
  }


  selectedFile = file;
  
  // Update UI
  document.getElementById("fileDropzone").classList.add("hidden");
  document.getElementById("fileInfo").classList.remove("hidden");
  document.getElementById("fileName").textContent = file.name;
  
  const mbSize = (file.size / (1024 * 1024)).toFixed(1);
  document.getElementById("fileSize").textContent = `${mbSize} MB`;
}

// ─── Health Check ─────────────────────────────────────────────────────────────
async function checkServerHealth() {
  const dot = document.querySelector(".status-dot");
  const txt = document.querySelector(".status-text");
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      dot.className = "status-dot ok";
      const cap = data.capabilities || {};
      const activeInfo = data.active_jobs > 0 ? ` · ${data.active_jobs} chạy` : "";
      const queueInfo = data.queued_jobs > 0 ? ` · ${data.queued_jobs} chờ` : "";
      txt.textContent = `OK · ASR:${cap.asr || "?"} · TTS:${cap.tts || "?"}${activeInfo}${queueInfo}`;
    } else {
      throw new Error("Non-OK response");
    }
  } catch {
    dot.className = "status-dot error";
    txt.textContent = "Server không phản hồi";
  }
}

// ─── Video Preview ─────────────────────────────────────────────────────────────
async function tryAutoPreview() {
  const url = document.getElementById("videoUrl").value.trim();
  if (!url || !url.startsWith("http")) return;
  await fetchPreview(url);
}

async function fetchPreview(url) {
  const previewEl = document.getElementById("videoPreview");
  const btnPreview = document.getElementById("btnPreview");
  btnPreview.textContent = "⏳";
  try {
    const res = await fetch("/api/info", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) throw new Error("Fetch failed");
    const info = await res.json();

    document.getElementById("previewThumb").src = info.thumbnail || "";
    document.getElementById("previewTitle").textContent = info.title || "Unknown";

    const dur = formatDuration(info.duration);
    const views = info.view_count ? `${(info.view_count / 1000).toFixed(0)}K views` : "";
    document.getElementById("previewMeta").textContent =
      [info.uploader, dur, views].filter(Boolean).join(" · ");

    previewEl.classList.remove("hidden");
  } catch {
    previewEl.classList.add("hidden");
  } finally {
    btnPreview.textContent = "👁️";
  }
}

function formatDuration(secs) {
  if (!secs) return "";
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = Math.floor(secs % 60);
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${m}:${String(s).padStart(2, "0")}`;
}

// ─── Start Translation ────────────────────────────────────────────────────────
function isWatchingActiveJob() {
  return Boolean(
    currentJobId &&
    (currentJobStatus === "queued" || currentJobStatus === "downloading" || currentJobStatus === "processing")
  );
}

async function startTranslation() {
  if (activeInputTab === "file") {
    await startUploadTranslation();
    return;
  }

  const url = document.getElementById("videoUrl").value.trim();
  if (!url) { alert("Vui lòng nhập URL video!"); return; }

  const btn = document.getElementById("btnTranslate");
  btn.disabled = true;
  btn.classList.add("loading");
  btn.innerHTML = '<span class="btn-icon">⏳</span> Đang gửi...';

  try {
    let res;
    if (currentMode === "sub") {
      const subStyle = document.getElementById("subStyle").value;
      res = await fetch("/api/subtitle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          sub_style: subStyle,
          burn_sub: true,
          max_chars_per_line: 42,
        }),
      });
    } else {
      const burnSubs = document.getElementById("burnSubs").checked;
      const ttsVoice = document.getElementById("ttsVoice").value;
      const bgmMode = document.getElementById("bgmMode").value;
      const uploadYT = document.getElementById("uploadYouTube").checked;
      const uploadFB = document.getElementById("uploadFacebook").checked;
      res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          burn_subtitles: burnSubs,
          tts_voice: ttsVoice,
          bgm_mode: bgmMode,
          upload_youtube: uploadYT,
          upload_facebook: uploadFB,
        }),
      });
    }

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    const watchingActive = isWatchingActiveJob();
    hasBusyQueue = true;
    clearInputForm();
    resetBtn();

    if (data.queue_position > 0 && watchingActive) {
      showQueueToast(
        `⏳ Đã thêm vào hàng đợi (vị trí #${data.queue_position}) — sẽ tự động dịch sau khi video hiện tại xong.`,
        "warning"
      );
    } else {
      currentJobId = data.job_id;
      currentJobStatus = data.status || "queued";
      showProgressUI(currentMode, currentJobId);
      if (data.queue_position > 0) {
        setProgress(0, `⏳ Đang chờ trong hàng đợi (vị trí #${data.queue_position})...`);
        document.getElementById("progressSubtitle").textContent =
          `Job #${data.job_id} · Đang chờ lượt (#${data.queue_position})`;
        showQueueToast(
          `⏳ Đã thêm vào hàng đợi (vị trí #${data.queue_position}) — tự động chạy khi tới lượt.`,
          "warning"
        );
      } else {
        showQueueToast("🚀 Đã bắt đầu xử lý video! Bạn có thể tiếp tục thêm video khác vào hàng đợi.", "info", 5000);
      }
      startSSEStream(currentJobId, currentMode);
    }

    await loadJobHistory();
  } catch (err) {
    resetBtn();
    if (isWatchingActiveJob()) {
      showQueueToast(err.message || "Không thể thêm video vào hàng đợi.", "error");
    } else {
      showError(err.message || "Không thể bắt đầu pipeline. Lỗi kết nối server.");
    }
    console.error(err);
  }
}

async function startUploadTranslation() {
  if (!selectedFile) {
    alert("Vui lòng chọn hoặc kéo thả video!");
    return;
  }

  const btn = document.getElementById("btnTranslate");
  btn.disabled = true;
  btn.classList.add("loading");
  btn.innerHTML = '<span class="btn-icon">⏳</span> Đang tải lên...';

  const watchingBeforeUpload = isWatchingActiveJob();
  if (!watchingBeforeUpload) {
    document.getElementById("emptyState").classList.add("hidden");
    document.getElementById("resultPanel").classList.add("hidden");
    document.getElementById("errorPanel").classList.add("hidden");
    document.getElementById("jobProgress").classList.remove("hidden");
    document.getElementById("progressBar").style.width = "0%";
    setProgress(0, "Đang tải file lên server...");
  }

  const uploadProgressWrap = document.getElementById("uploadProgressWrap");
  const uploadProgressBar = document.getElementById("uploadProgressBar");
  const uploadPctText = document.getElementById("uploadPctText");
  uploadProgressBar.style.width = "0%";
  uploadPctText.textContent = "0%";
  uploadProgressWrap.classList.remove("hidden");

  const formData = new FormData();
  formData.append("file", selectedFile);

  let endpoint = "/api/upload-translate";
  if (currentMode === "sub") {
    endpoint = "/api/upload-subtitle";
    const subStyle = document.getElementById("subStyle").value;
    formData.append("sub_style", subStyle);
    formData.append("burn_sub", "true");
    formData.append("max_chars_per_line", 42);
  } else {
    const burnSubs = document.getElementById("burnSubs").checked;
    const ttsVoice = document.getElementById("ttsVoice").value;
    const bgmMode = document.getElementById("bgmMode").value;
    const uploadYT = document.getElementById("uploadYouTube").checked;
    const uploadFB = document.getElementById("uploadFacebook").checked;
    if (ttsVoice) formData.append("tts_voice", ttsVoice);
    formData.append("bgm_mode", bgmMode);
    formData.append("burn_subtitles", burnSubs);
    formData.append("upload_youtube", uploadYT);
    formData.append("upload_facebook", uploadFB);
  }

  try {
    const data = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", endpoint);

      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const pct = Math.round((e.loaded / e.total) * 100);
          uploadProgressBar.style.width = pct + "%";
          uploadPctText.textContent = pct + "%";
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch (e) {
            reject(new Error("Invalid JSON response"));
          }
        } else {
          try {
            const errData = JSON.parse(xhr.responseText);
            reject(new Error(errData.detail || `HTTP ${xhr.status}`));
          } catch(e) {
            reject(new Error(`HTTP ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error("Network error"));
      xhr.send(formData);
    });

    uploadProgressWrap.classList.add("hidden");
    const watchingActive = isWatchingActiveJob();
    hasBusyQueue = true;
    clearInputForm();
    resetBtn();

    if (data.queue_position > 0 && watchingActive) {
      showQueueToast(
        `⏳ File đã tải lên và vào hàng đợi (vị trí #${data.queue_position}) — sẽ tự động dịch sau khi video hiện tại xong.`,
        "warning"
      );
    } else {
      currentJobId = data.job_id;
      currentJobStatus = data.status || "queued";
      showProgressUI(currentMode, currentJobId);
      if (data.queue_position > 0) {
        setProgress(0, `⏳ Đang chờ trong hàng đợi (vị trí #${data.queue_position})...`);
        document.getElementById("progressSubtitle").textContent =
          `Job #${data.job_id} · Đang chờ lượt (#${data.queue_position})`;
        showQueueToast(
          `⏳ File đã vào hàng đợi (vị trí #${data.queue_position}) — tự động chạy khi tới lượt.`,
          "warning"
        );
      } else {
        showQueueToast("🚀 File đã tải lên và bắt đầu xử lý! Bạn có thể upload thêm video khác vào hàng đợi.", "info", 5000);
      }
      startSSEStream(currentJobId, currentMode);
    }

    await loadJobHistory();
  } catch (err) {
    uploadProgressWrap.classList.add("hidden");
    resetBtn();
    if (isWatchingActiveJob()) {
      showQueueToast(err.message || "Không thể tải file lên hàng đợi.", "error");
    } else {
      showError(err.message || "Không thể tải file lên server.");
    }
    console.error(err);
  }
}

// ─── SSE Progress Stream ──────────────────────────────────────────────────────
function startSSEStream(jobId, mode = currentMode) {
  if (sseSource) { sseSource.close(); sseSource = null; }
  if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
  const isSub = (mode === "sub") || (jobId && jobId.startsWith("sub_"));
  const streamUrl = isSub ? `/api/sub-job/${jobId}/stream` : `/api/job/${jobId}/stream`;
  sseSource = new EventSource(streamUrl);

  sseSource.onmessage = (event) => {
    const job = JSON.parse(event.data);
    if (job.error && !job.id) {
      sseSource.close();
      sseSource = null;
      return;
    }
    currentJobStatus = job.status || currentJobStatus;
    updateProgressUI(job);

    if (job.status === "done") {
      sseSource.close();
      sseSource = null;
      showResult(job);
      loadJobHistory();
    } else if (job.status === "error") {
      sseSource.close();
      sseSource = null;
      showError(job.error || "Lỗi không xác định");
      loadJobHistory();
    }
  };

  sseSource.onerror = () => {
    if (sseSource) { sseSource.close(); sseSource = null; }
    startPolling(jobId, isSub ? "sub" : "dub");
  };
}

function startPolling(jobId, mode = currentMode) {
  if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
  const isSub = (mode === "sub") || (jobId && jobId.startsWith("sub_"));
  const pollUrl = isSub ? `/api/sub-job/${jobId}` : `/api/job/${jobId}`;
  pollInterval = setInterval(async () => {
    try {
      if (currentJobId !== jobId) {
        clearInterval(pollInterval);
        pollInterval = null;
        return;
      }
      const res = await fetch(pollUrl);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const job = await res.json();
      currentJobStatus = job.status || currentJobStatus;
      updateProgressUI(job);

      if (job.status === "done") {
        clearInterval(pollInterval);
        pollInterval = null;
        showResult(job);
        loadJobHistory();
      } else if (job.status === "error") {
        clearInterval(pollInterval);
        pollInterval = null;
        showError(job.error || "Lỗi không xác định");
        loadJobHistory();
      }
    } catch {
      clearInterval(pollInterval);
      pollInterval = null;
    }
  }, 1000);
}

// ─── UI Update ────────────────────────────────────────────────────────────────
function showProgressUI(mode = currentMode, jobId = currentJobId) {
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("resultPanel").classList.add("hidden");
  document.getElementById("errorPanel").classList.add("hidden");
  document.getElementById("jobProgress").classList.remove("hidden");
  document.getElementById("logOutput").innerHTML = '<span class="log-cursor">_</span>';
  document.getElementById("progressBar").style.width = "0%";
  setProgress(0, "Đang khởi động...");
  document.getElementById("progressSubtitle").textContent = "Đang xử lý...";

  const isSub = mode === "sub" || (jobId && jobId.startsWith("sub_"));
  const dubInd = document.getElementById("stepsIndicatorDub");
  const subInd = document.getElementById("stepsIndicatorSub");
  if (dubInd) dubInd.style.display = isSub ? "none" : "";
  if (subInd) subInd.style.display = isSub ? "" : "none";

  document.querySelectorAll(".step-item").forEach(el => el.classList.remove("active", "done"));
}

function updateProgressUI(job) {
  currentJobStatus = job.status || currentJobStatus;
  setProgress(job.progress || 0, job.step || "...");

  if (job.logs && job.logs.length > 0) {
    const logEl = document.getElementById("logOutput");
    logEl.innerHTML = job.logs.join("\n") + '\n<span class="log-cursor">_</span>';
    logEl.scrollTop = logEl.scrollHeight;
  }

  const isSub = job.mode === "sub" || (job.id && job.id.startsWith("sub_"));
  const stepKey = job.current_step || inferStep(job.progress || 0, job.step || "", isSub);
  updateStepIndicators(stepKey, job.progress || 0, isSub ? "sub" : "dub");

  document.getElementById("progressSubtitle").textContent =
    `Job #${job.id} · ${job.step || "Đang chạy"}`;
}

function setProgress(pct, label) {
  document.getElementById("progressPct").textContent = `${Math.round(pct)}%`;
  document.getElementById("progressStep").textContent = label;
}

function inferStep(progress, stepLabel, isSub = false) {
  const lower = stepLabel.toLowerCase();
  const keywords = isSub ? SUB_STEP_KEYWORDS : STEP_KEYWORDS;
  const progressMap = isSub ? SUB_STEP_PROGRESS : STEP_PROGRESS;

  for (const [step, kwList] of Object.entries(keywords)) {
    if (kwList.some(k => lower.includes(k))) return step;
  }
  for (const [step, [min, max]] of Object.entries(progressMap)) {
    if (progress >= min && progress <= max) return step;
  }
  return "download";
}

function updateStepIndicators(activeStep, progress, mode = currentMode) {
  const isSub = mode === "sub" || (currentJobId && currentJobId.startsWith("sub_"));
  const containerId = isSub ? "stepsIndicatorSub" : "stepsIndicatorDub";
  const container = document.getElementById(containerId);
  if (!container) return;

  const order = isSub ? SUB_STEP_ORDER : STEP_ORDER;
  const items = container.querySelectorAll(".step-item");
  const total = items.length;
  const activeIdx = order.indexOf(activeStep);
  const idx = activeIdx === -1 ? 0 : activeIdx;

  const stepPct = total > 1 ? (idx / (total - 1)) * 100 : 0;
  const fillPct = idx === 0 ? 4 : stepPct;
  document.getElementById("progressBar").style.width = fillPct + "%";

  items.forEach((el, i) => {
    const wasActive = el.classList.contains("active");
    el.classList.remove("active", "done");

    if (i < idx) {
      el.classList.add("done");
    } else if (i === idx) {
      el.classList.add("active");
      if (!wasActive) {
        const icon = el.querySelector("span:first-child");
        if (icon) {
          icon.style.animation = "none";
          void icon.offsetWidth;
          icon.style.animation = "";
        }
      }
    }
  });
}

function showResult(job) {
  currentJobStatus = "done";
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("errorPanel").classList.add("hidden");
  document.getElementById("jobProgress").classList.add("hidden");
  document.getElementById("resultPanel").classList.remove("hidden");
  document.getElementById("progressSubtitle").textContent = "✅ HOÀN THÀNH 🎉";
  setProgress(100, "Hoàn thành!");
  document.getElementById("progressBar").style.width = "100%";

  const isSub = job.mode === "sub" || (job.id && job.id.startsWith("sub_"));

  const containerId = isSub ? "stepsIndicatorSub" : "stepsIndicatorDub";
  const container = document.getElementById(containerId);
  if (container) {
    container.querySelectorAll(".step-item").forEach(el => {
      el.classList.remove("active");
      el.classList.add("done");
    });
  }

  const result = job.result || {};
  document.getElementById("successDesc").textContent = isSub
    ? `Video đã tạo Vietsub thành công · Job #${job.id}`
    : `Video đã được lồng tiếng · Job #${job.id}`;

  // Detected language tag
  const langTag = document.getElementById("detectedLangTag");
  const langText = document.getElementById("detectedLangText");
  if (result.detected_language && langTag && langText) {
    langText.textContent = result.detected_language;
    langTag.classList.remove("hidden");
  } else if (langTag) {
    langTag.classList.add("hidden");
  }

  // Upload links (only for dubbing with upload enabled)
  const linksEl = document.getElementById("uploadLinks");
  const ytLink = document.getElementById("youtubeLink");
  const fbLink = document.getElementById("facebookLink");
  let hasLinks = false;
  if (result.youtube_url) {
    ytLink.href = result.youtube_url;
    ytLink.classList.remove("hidden");
    hasLinks = true;
  }
  if (result.facebook_url) {
    fbLink.href = result.facebook_url;
    fbLink.classList.remove("hidden");
    hasLinks = true;
  }
  if (hasLinks) linksEl.classList.remove("hidden");
  else linksEl.classList.add("hidden");

  // Show ASS button if available
  const btnAss = document.getElementById("btnDownloadAss");
  if (btnAss) {
    if (result.ass_vi) {
      btnAss.classList.remove("hidden");
    } else {
      btnAss.classList.add("hidden");
    }
  }

  // Metadata button (hide for sub mode)
  const btnMeta = document.getElementById("btnViewMeta");
  if (btnMeta) {
    btnMeta.style.display = isSub ? "none" : "";
  }

  // Video download button and video player preview
  const btnVideo = document.getElementById("btnDownloadVideo");
  const videoEl = document.getElementById("videoPlayer");
  const hasVideo = isSub ? !!(result.video_subbed) : (!!result.video || !!result.video_with_subs);

  if (hasVideo) {
    btnVideo.disabled = false;
    btnVideo.style.display = "";
    const videoSrc = isSub ? `/api/sub-download/${job.id}?inline=true` : `/api/download/${job.id}?inline=true`;
    const sourceEl = videoEl.querySelector("source");
    if (sourceEl) {
      sourceEl.src = videoSrc;
      sourceEl.type = "video/mp4";
    }
    videoEl.src = videoSrc;
    videoEl.classList.remove("hidden");
    try { videoEl.load(); } catch (e) {}
  } else {
    btnVideo.disabled = true;
    btnVideo.style.display = "none";
    videoEl.classList.add("hidden");
  }

  resetBtn();
}

function showError(msg) {
  currentJobStatus = "error";
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("resultPanel").classList.add("hidden");
  document.getElementById("jobProgress").classList.add("hidden");
  document.getElementById("errorPanel").classList.remove("hidden");
  document.getElementById("errorMsg").textContent = msg;
  document.getElementById("progressSubtitle").textContent = "Đã xảy ra lỗi";
  resetBtn();
}

function resetBtn() {
  const btn = document.getElementById("btnTranslate");
  btn.disabled = false;
  btn.classList.remove("loading");
  updateTranslateBtnText();
}

function triggerDownload(url, filename) {
  const a = document.createElement("a");
  a.href = url;
  a.setAttribute("download", filename);
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    try { document.body.removeChild(a); } catch (e) {}
  }, 200);
}

function downloadResult(type = "video") {
  if (!currentJobId) return;
  const isSub = currentJobId.startsWith("sub_");
  const url = isSub ? `/api/sub-download/${currentJobId}` : `/api/download/${currentJobId}`;
  const filename = isSub ? `vietsub_${currentJobId}.mp4` : `dubbed_${currentJobId}.mp4`;
  triggerDownload(url, filename);
}

async function viewMetadata() {
  if (!currentJobId) return;
  try {
    const res = await fetch(`/api/job/${currentJobId}/metadata`);
    if (!res.ok) throw new Error("Metadata not available");
    const meta = await res.json();
    renderMetaModal(meta);
  } catch (err) {
    alert(`Không thể tải metadata: ${err.message}`);
  }
}

function renderMetaModal(meta) {
  const content = document.getElementById("metaContent");
  content.innerHTML = `
    <div class="meta-section">
      <label class="meta-label">Title</label>
      <p class="meta-value">${escHtml(meta.title || "")}</p>
    </div>
    <div class="meta-section">
      <label class="meta-label">Description</label>
      <p class="meta-value meta-desc">${escHtml(meta.description || "").replace(/\n/g, "<br>")}</p>
    </div>
    <div class="meta-section">
      <label class="meta-label">Hashtags</label>
      <div class="meta-tags">
        ${(meta.hashtags || []).map(h => `<span class="meta-tag">${escHtml(h)}</span>`).join("")}
      </div>
    </div>
    <div class="meta-section">
      <label class="meta-label">Thumbnail Prompts</label>
      ${(meta.thumbnail_prompts || []).map((p, i) => `
        <p class="meta-value"><strong>#${i+1}:</strong> ${escHtml(p)}</p>
      `).join("")}
    </div>
    <div class="meta-copy">
      <button class="btn btn-sm btn-primary" onclick="copyMeta()">📋 Copy JSON</button>
    </div>
  `;
  document.getElementById("metaModal").classList.remove("hidden");
  window._currentMeta = meta;
}

function copyMeta() {
  navigator.clipboard.writeText(JSON.stringify(window._currentMeta, null, 2));
}

function closeMetaModal() {
  document.getElementById("metaModal").classList.add("hidden");
}

// ─── Reset UI ─────────────────────────────────────────────────────────────────
function resetUI() {
  currentJobId = null;
  currentJobStatus = null;
  if (sseSource) { sseSource.close(); sseSource = null; }
  if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }

  document.getElementById("emptyState").classList.remove("hidden");
  document.getElementById("jobProgress").classList.add("hidden");
  document.getElementById("resultPanel").classList.add("hidden");
  document.getElementById("errorPanel").classList.add("hidden");
  const nextNotice = document.getElementById("nextQueueNotice");
  if (nextNotice) nextNotice.classList.add("hidden");
  document.getElementById("uploadLinks").classList.add("hidden");
  document.getElementById("youtubeLink").classList.add("hidden");
  document.getElementById("facebookLink").classList.add("hidden");
  const playerEl = document.getElementById("videoPlayer");
  playerEl.src = "";
  const srcEl = playerEl.querySelector("source");
  if (srcEl) srcEl.src = "";
  document.getElementById("videoPreview").classList.add("hidden");
  document.getElementById("videoUrl").value = "";
  document.getElementById("progressSubtitle").textContent = "Chưa có job nào đang chạy";
  setProgress(0, "");
  resetBtn();
}

// ─── Job History & Queue ──────────────────────────────────────────────────────
async function loadJobHistory() {
  try {
    const res = await fetch("/api/jobs");
    const jobs = await res.json();
    renderJobHistory(jobs);
    checkServerHealth();
  } catch {
    // Server might not be running yet
  }
}

function renderJobHistory(jobs) {
  const container = document.getElementById("jobList");
  const summaryEl = document.getElementById("queueSummary");
  const nextNotice = document.getElementById("nextQueueNotice");

  const activeJobs = (jobs || []).filter(j => j.status === "downloading" || j.status === "processing");
  const queuedJobs = (jobs || []).filter(j => j.status === "queued");
  hasBusyQueue = activeJobs.length + queuedJobs.length > 0;
  updateTranslateBtnText();

  if (summaryEl) {
    if (hasBusyQueue) {
      const parts = [];
      if (activeJobs.length > 0) parts.push(`⚙️ ${activeJobs.length} đang dịch`);
      if (queuedJobs.length > 0) parts.push(`⏳ ${queuedJobs.length} chờ`);
      summaryEl.textContent = parts.join(" · ");
      summaryEl.classList.remove("hidden");
    } else {
      summaryEl.classList.add("hidden");
    }
  }

  // If resultPanel is visible and there's a next job running/queued, let user jump to it
  if (nextNotice) {
    const resultVisible = !document.getElementById("resultPanel").classList.contains("hidden");
    const nextJob = activeJobs[0] || queuedJobs[0];
    if (resultVisible && nextJob && nextJob.id !== currentJobId) {
      nextNotice.className = "queue-toast info";
      nextNotice.innerHTML = `
        <span>🔄 Hàng đợi đang chạy tiếp <strong>#${escHtml(nextJob.id)}</strong> (${escHtml(nextJob.step || "Đang xử lý")})</span>
        <button class="btn btn-sm btn-secondary" onclick="watchJob('${nextJob.id}')">👁️ Theo dõi</button>
      `;
      nextNotice.classList.remove("hidden");
    } else {
      nextNotice.classList.add("hidden");
    }
  }

  // Auto-attach to active job if user opened page fresh (emptyState visible)
  const emptyVisible = !document.getElementById("emptyState").classList.contains("hidden");
  if (!currentJobId && emptyVisible && activeJobs.length > 0) {
    watchJob(activeJobs[0].id, false);
  }

  scheduleHistoryRefresh(hasBusyQueue);

  if (!jobs || jobs.length === 0) {
    container.innerHTML = '<p class="job-list-empty">Chưa có công việc nào</p>';
    return;
  }

  const rankStatus = (s) => {
    if (s === "downloading" || s === "processing") return 0;
    if (s === "queued") return 1;
    return 2;
  };

  jobs.sort((a, b) => {
    const ra = rankStatus(a.status);
    const rb = rankStatus(b.status);
    if (ra !== rb) return ra - rb;
    if (ra === 1) return (a.queue_position || 999) - (b.queue_position || 999);
    return (b.created_at || 0) - (a.created_at || 0);
  });

  container.innerHTML = jobs.map(job => {
    const result = job.result || {};
    const ytUrl = result.youtube_url || "";
    const fbUrl = result.facebook_url || "";
    const isSub = job.mode === "sub" || (job.id && job.id.startsWith("sub_"));
    const isRunning = job.status === "downloading" || job.status === "processing";
    const isQueued = job.status === "queued";
    const badgeText = isQueued && job.queue_position
      ? `⏳ Chờ #${job.queue_position}`
      : statusLabel(job.status);

    return `
      <div class="job-item ${isRunning ? 'is-active' : ''} ${isQueued ? 'is-queued' : ''}" id="job-${job.id}">
        <div class="job-item-header">
          <div style="display:flex; align-items:center; gap:8px;">
            <span class="job-item-id">#${job.id}</span>
            <span class="job-badge ${isSub ? 'badge-sub' : 'badge-dub'}">${isSub ? '⚡ Vietsub' : '🎙️ Lồng Tiếng'}</span>
          </div>
          <span class="job-badge badge-${job.status}">${badgeText}</span>
        </div>
        <p class="job-item-url" title="${escHtml(job.url || "")}">${escHtml(truncateUrl(job.url || ""))}</p>
        ${(isRunning || isQueued || job.status === "error") && job.step ? `
          <p class="job-item-step" title="${escHtml(job.step)}">${escHtml(job.step)}</p>
        ` : ""}
        <div class="progress-track" style="height:4px;">
          <div class="progress-fill" style="width:${job.progress || 0}%;"></div>
        </div>
        <div class="job-item-actions">
          ${(isRunning || isQueued) ? `
            <button class="btn btn-sm btn-secondary" onclick="watchJob('${job.id}')">👁️ Theo dõi</button>
          ` : ""}
          ${job.status === "done" ? `
            <button class="btn btn-sm btn-ghost" onclick="viewJob('${job.id}')">👁️ Xem</button>
            <button class="btn btn-sm btn-primary" onclick="quickDownload('${job.id}', 'video')">⬇️ Tải Video (.mp4)</button>
            ${ytUrl ? `<a href="${escHtml(ytUrl)}" target="_blank" class="btn btn-sm btn-ghost">📺 YT</a>` : ""}
            ${fbUrl ? `<a href="${escHtml(fbUrl)}" target="_blank" class="btn btn-sm btn-ghost">📘 FB</a>` : ""}
          ` : ""}
          ${!isRunning ? `
            <button class="btn btn-sm btn-ghost btn-delete-job" title="${isQueued ? 'Hủy khỏi hàng đợi' : 'Xóa video này khỏi lịch sử'}" onclick="deleteJob('${job.id}')">${isQueued ? '🗑️ Hủy' : '🗑️'}</button>
          ` : ""}
        </div>
      </div>
    `;
  }).join("");
}

function statusLabel(status) {
  const map = {
    done:        "✅ Xong",
    error:       "❌ Lỗi",
    processing:  "⚙️ Đang xử lý",
    downloading: "⬇️ Đang tải",
    queued:      "⏳ Xếp hàng",
  };
  return map[status] || status;
}

function truncateUrl(url) {
  try {
    const u = new URL(url);
    return u.hostname + (u.pathname.length > 20 ? u.pathname.substring(0, 20) + "..." : u.pathname);
  } catch {
    return url.substring(0, 50) + (url.length > 50 ? "..." : "");
  }
}

function escHtml(str) {
  return String(str).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
  }[c]));
}

async function deleteJob(jobId) {
  if (!confirm(`Bạn có chắc muốn xóa/hủy video này (job #${jobId})?\nThao tác này sẽ xóa vĩnh viễn video gốc và thành phẩm (nếu có) để giải phóng dung lượng đĩa.`)) return;
  try {
    const res = await fetch(`/api/job/${jobId}`, { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      alert("Không thể xóa: " + (err.detail || res.statusText));
      return;
    }
    if (currentJobId === jobId) {
      resetUI();
    }
    await loadJobHistory();
  } catch (err) {
    alert("Lỗi khi xóa: " + err.message);
  }
}

async function clearAllJobs() {
  if (!confirm("⚠️ Bạn có chắc chắn muốn XÓA TẤT CẢ hàng đợi & lịch sử video đã dịch để giải phóng dung lượng ổ đĩa?")) return;
  try {
    const res = await fetch("/api/jobs", { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      alert("Không thể xóa: " + (err.detail || res.statusText));
      return;
    }
    if (!hasBusyQueue) {
      resetUI();
    }
    await loadJobHistory();
  } catch (err) {
    alert("Lỗi khi xóa: " + err.message);
  }
}

function quickDownload(jobId, type = "video") {
  const isSub = jobId.startsWith("sub_");
  const url = isSub ? `/api/sub-download/${jobId}` : `/api/download/${jobId}`;
  const filename = isSub ? `vietsub_${jobId}.mp4` : `dubbed_${jobId}.mp4`;
  triggerDownload(url, filename);
}

async function watchJob(jobId, scrollToTop = true) {
  const isSub = jobId.startsWith("sub_");
  try {
    const res = await fetch(isSub ? `/api/sub-job/${jobId}` : `/api/job/${jobId}`);
    if (!res.ok) throw new Error("Job not found");
    const job = await res.json();
    currentJobId = job.id;
    currentJobStatus = job.status;
    const mode = job.mode || (isSub ? "sub" : "dub");
    setMode(mode);

    if (job.status === "done") {
      if (sseSource) { sseSource.close(); sseSource = null; }
      if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
      showResult(job);
    } else if (job.status === "error") {
      if (sseSource) { sseSource.close(); sseSource = null; }
      if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
      showError(job.error || "Lỗi không xác định");
    } else {
      showProgressUI(mode, job.id);
      updateProgressUI(job);
      startSSEStream(job.id, mode);
    }
    if (scrollToTop) window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    alert("Không thể theo dõi job: " + err.message);
  }
}

async function viewJob(jobId) {
  const isSub = jobId.startsWith("sub_");
  try {
    if (sseSource) { sseSource.close(); sseSource = null; }
    if (pollInterval) { clearInterval(pollInterval); pollInterval = null; }
    const res = await fetch(isSub ? `/api/sub-job/${jobId}` : `/api/job/${jobId}`);
    if (!res.ok) throw new Error("Job not found");
    const job = await res.json();
    currentJobId = job.id;
    if (job.mode) setMode(job.mode);
    else if (isSub) setMode("sub");
    else setMode("dub");

    showResult(job);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    alert("Không thể tải thông tin job: " + err.message);
  }
}

// ─── Demo URL ─────────────────────────────────────────────────────────────────
function setDemo(url) {
  if (url) {
    document.getElementById("videoUrl").value = url;
    fetchPreview(url);
  } else {
    document.getElementById("videoUrl").focus();
  }
}


// ─── Milestone Bar (mbar) ─────────────────────────────────────────────────────
// Các mốc % tương ứng với từng bước — thanh fill sẽ "chạy tới" % này
const MBAR_STEPS = [
  { key: "download",      pct: 0,   icon: "⬇️",  label: "Tải"    },
  { key: "extract_audio", pct: 10,  icon: "🎵",  label: "Audio"  },
  { key: "bgm",           pct: 16,  icon: "🎛️", label: "BGM"    },
  { key: "asr",           pct: 22,  icon: "🎙️", label: "ASR"    },
  { key: "translate",     pct: 40,  icon: "🌐",  label: "Dịch"   },
  { key: "tts",           pct: 54,  icon: "🔊",  label: "TTS"    },
  { key: "audio_merge",   pct: 70,  icon: "🎚️", label: "Merge"  },
  { key: "video_merge",   pct: 80,  icon: "🎬",  label: "Video"  },
  { key: "metadata",      pct: 88,  icon: "📋",  label: "Meta"   },
  { key: "upload",        pct: 93,  icon: "📤",  label: "Upload" },
  { key: "done",          pct: 100, icon: "✅",  label: "Xong"   },
];

let _mbarLastHit = -1; // track last milestone we popped

function initMilestoneDots() {
  const ticksEl  = document.getElementById("mbarTicks");
  const labelsEl = document.getElementById("mbarLabels");
  if (!ticksEl || !labelsEl) return;

  ticksEl.innerHTML  = "";
  labelsEl.innerHTML = "";

  MBAR_STEPS.forEach(({ key, pct, icon, label }) => {
    // ── node on the track ──
    const node = document.createElement("div");
    node.className       = "mbar-node";
    node.dataset.key     = key;
    node.dataset.pct     = pct;
    node.dataset.label   = label;
    node.style.left      = `${pct}%`;
    ticksEl.appendChild(node);

    // ── icon + text below the bar ──
    const lbl = document.createElement("div");
    lbl.className    = "mbar-label";
    lbl.dataset.key  = key;
    lbl.style.left   = `${pct}%`;

    const iconEl = document.createElement("span");
    iconEl.className   = "mbar-label-icon";
    iconEl.textContent = icon;

    const textEl = document.createElement("span");
    textEl.className   = "mbar-label-text";
    textEl.textContent = label;

    lbl.appendChild(iconEl);
    lbl.appendChild(textEl);
    labelsEl.appendChild(lbl);
  });
}

function resetMilestoneDots() {
  _mbarLastHit = -1;
  document.querySelectorAll(".mbar-node").forEach(n =>
    n.classList.remove("done", "active", "pop")
  );
  document.querySelectorAll(".mbar-label").forEach(l =>
    l.classList.remove("done", "active")
  );
}

function updateMilestoneDots(pct) {
  // Determine which milestone the progress is currently AT
  // (highest mPct that does not exceed pct)
  let activePct = 0;
  MBAR_STEPS.forEach(({ pct: mPct }) => {
    if (mPct <= pct) activePct = mPct;
  });

  MBAR_STEPS.forEach(({ key, pct: mPct }) => {
    const node = document.querySelector(`.mbar-node[data-key="${key}"]`);
    const lbl  = document.querySelector(`.mbar-label[data-key="${key}"]`);
    if (!node) return;

    // Reset classes first
    node.classList.remove("done", "active");
    if (lbl) lbl.classList.remove("done", "active");

    if (mPct < activePct) {
      // Bar has passed this node → solid / lit
      node.classList.add("done");
      if (lbl) lbl.classList.add("done");
    } else if (mPct === activePct) {
      // Bar is right at this node → pulse
      node.classList.add("active");
      if (lbl) lbl.classList.add("active");
    }
    // else: node is ahead — stays dark/quiet

    // First time we reach this milestone → pop animation
    if (pct >= mPct && mPct > _mbarLastHit) {
      _mbarLastHit = mPct;
      triggerMilestonePing(node);
    }
  });
}

function triggerMilestonePing(node) {
  node.classList.remove("pop");
  void node.offsetWidth; // force reflow
  node.classList.add("pop");
  // pop auto-removes after animation (handled by CSS chain to node-pulse)
}

