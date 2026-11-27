const CLASSES = [
  { name: "airplane", emoji: "✈️", color: "#38bdf8" },
  { name: "automobile", emoji: "🚗", color: "#fbbf24" },
  { name: "bird", emoji: "🐦", color: "#34d399" },
  { name: "cat", emoji: "🐱", color: "#f472b6" },
  { name: "deer", emoji: "🦌", color: "#a3e635" },
  { name: "dog", emoji: "🐶", color: "#f97316" },
  { name: "frog", emoji: "🐸", color: "#4ade80" },
  { name: "horse", emoji: "🐴", color: "#c084fc" },
  { name: "ship", emoji: "🚢", color: "#22d3ee" },
  { name: "truck", emoji: "🚚", color: "#e879f9" }
];

let currentFile = null;

// DOM Elements
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewContainer = document.getElementById("previewContainer");
const previewImg = document.getElementById("previewImg");
const cifarCanvas = document.getElementById("cifarCanvas");
const origDimBadge = document.getElementById("origDimBadge");
const fileNameDisplay = document.getElementById("fileNameDisplay");
const fileSizeDisplay = document.getElementById("fileSizeDisplay");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");
const presetsGrid = document.getElementById("presetsGrid");

const placeholderView = document.getElementById("placeholderView");
const loadingView = document.getElementById("loadingView");
const resultsView = document.getElementById("resultsView");
const barsContainer = document.getElementById("barsContainer");
const toast = document.getElementById("toast");
const toastMsg = document.getElementById("toastMsg");

// Initialize Presets Chips
function initPresets() {
  presetsGrid.innerHTML = "";
  CLASSES.forEach(item => {
    const chip = document.createElement("div");
    chip.className = "preset-chip";
    chip.innerHTML = `
      <span class="emoji">${item.emoji}</span>
      <span class="name">${item.name}</span>
    `;
    chip.addEventListener("click", () => generatePresetSample(item.name, item.emoji, item.color));
    presetsGrid.appendChild(chip);
  });
}

// Generate a cute stylized 128x128 sample image on the fly for 1-click testing
function generatePresetSample(name, emoji, color) {
  const sampleCanvas = document.createElement("canvas");
  sampleCanvas.width = 128;
  sampleCanvas.height = 128;
  const ctx = sampleCanvas.getContext("2d");

  // Draw modern gradient backdrop
  const grad = ctx.createLinearGradient(0, 0, 128, 128);
  grad.addColorStop(0, "#0f172a");
  grad.addColorStop(1, color);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);

  // Subtle geometric accents
  ctx.fillStyle = "rgba(255, 255, 255, 0.12)";
  ctx.beginPath();
  ctx.arc(64, 64, 48, 0, Math.PI * 2);
  ctx.fill();

  // Draw Emoji centered
  ctx.font = "64px serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emoji, 64, 66);

  sampleCanvas.toBlob(blob => {
    const file = new File([blob], `${name}_sample.png`, { type: "image/png" });
    loadSelectedFile(file);
    // Automatically trigger prediction for preset
    setTimeout(() => triggerPrediction(), 350);
  }, "image/png");
}

// Render 32x32 pixel tensor preview
function render32x32Tensor(imgElement) {
  const ctx = cifarCanvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, 32, 32);
  ctx.drawImage(imgElement, 0, 0, 32, 32);
}

// Handle File Loading
function loadSelectedFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast("Please select a valid image file (PNG, JPG, WEBP).");
    return;
  }

  currentFile = file;
  fileNameDisplay.innerHTML = `<i class="fa-regular fa-file-image"></i> ${file.name}`;
  fileSizeDisplay.textContent = (file.size / 1024).toFixed(1) + " KB";

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.onload = () => {
      origDimBadge.textContent = `${previewImg.naturalWidth}×${previewImg.naturalHeight}`;
      render32x32Tensor(previewImg);
    };
    dropzone.style.display = "none";
    previewContainer.style.display = "block";
  };
  reader.readAsDataURL(file);
}

// Drag and Drop Events
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-active");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag-active");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-active");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    loadSelectedFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    loadSelectedFile(e.target.files[0]);
  }
});

// Clipboard Paste Listener (Ctrl+V)
window.addEventListener("paste", (e) => {
  const items = (e.clipboardData || e.originalEvent.clipboardData).items;
  for (const item of items) {
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const blob = item.getAsFile();
      loadSelectedFile(blob);
      break;
    }
  }
});

// Reset button
resetBtn.addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  previewContainer.style.display = "none";
  dropzone.style.display = "block";
  showState("placeholder");
});

// Predict Action
predictBtn.addEventListener("click", triggerPrediction);

async function triggerPrediction() {
  if (!currentFile) {
    showToast("Please upload or select an image first.");
    return;
  }

  showState("loading");
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", currentFile);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail || "Prediction request failed.");
    }

    const data = await response.json();
    renderResults(data);
    showState("results");
  } catch (err) {
    console.error(err);
    showToast(err.message || "Failed to analyze image.");
    showState("placeholder");
  } finally {
    predictBtn.disabled = false;
  }
}

// State View Switcher
function showState(state) {
  placeholderView.style.display = "none";
  loadingView.style.display = "none";
  resultsView.style.display = "none";

  if (state === "loading") {
    loadingView.style.display = "flex";
  } else if (state === "results") {
    resultsView.style.display = "block";
  } else {
    placeholderView.style.display = "flex";
  }
}

// Render Results in Dashboard
function renderResults(data) {
  const pred = data.prediction;
  const meta = data.metadata;

  // Hero Elements
  document.getElementById("heroEmoji").textContent = pred.emoji;
  document.getElementById("heroClassName").textContent = pred.class_name;
  document.getElementById("heroDesc").textContent = pred.description;
  document.getElementById("heroScore").textContent = pred.confidence_percent + "%";
  document.getElementById("heroCertainty").textContent = pred.certainty_level;
  document.getElementById("heroLatency").innerHTML = `<i class="fa-solid fa-bolt"></i> ${meta.inference_time_ms} ms`;

  // Insight
  document.getElementById("insightText").textContent = pred.insight;

  // Probability Bars
  barsContainer.innerHTML = "";
  data.all_classes.forEach((item, index) => {
    const isTop = index === 0;
    const row = document.createElement("div");
    row.className = `prob-item ${isTop ? "is-top" : ""}`;
    row.innerHTML = `
      <div class="prob-header">
        <div class="prob-left">
          <span>${item.emoji}</span>
          <span class="prob-name">${item.class_name}</span>
        </div>
        <div class="prob-val">${item.confidence_percent.toFixed(1)}%</div>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width: 0%;"></div>
      </div>
    `;
    barsContainer.appendChild(row);

    // Animate progress bar fill after appending
    setTimeout(() => {
      const fill = row.querySelector(".prob-bar-fill");
      fill.style.width = `${Math.max(item.confidence_percent, 1.5)}%`;
    }, 50 + index * 40);
  });
}

// Toast Notification
function showToast(msg) {
  toastMsg.textContent = msg;
  toast.classList.add("show");
  setTimeout(() => {
    toast.classList.remove("show");
  }, 3500);
}

// Initialize on DOM ready
document.addEventListener("DOMContentLoaded", () => {
  initPresets();
});
