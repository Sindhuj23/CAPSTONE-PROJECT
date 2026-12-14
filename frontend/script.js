/* =========================================================
   DermaScan AI – script.js
   Vanilla JavaScript. No libraries, no mock data.

   Sections
     1. Configuration
     2. DOM references & state
     3. Small helpers
     4. Backend health check
     5. File selection, validation & preview
     6. API requests
     7. RESPONSE MAPPING  <-- adjust these after you share your JSON
     8. Rendering
     9. Actions (analyze / explain / agent)
    10. Event wiring & start-up
   ========================================================= */

"use strict";

/* ---------------------------------------------------------
   0. THEME TOGGLE
   --------------------------------------------------------- */
(function initTheme() {
  const html = document.documentElement;
  const saved = (() => { try { return localStorage.getItem("dermascan-theme"); } catch (_) { return null; } })();
  const preferred = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  html.dataset.theme = saved || preferred;
})();

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("dermascan-theme", theme); } catch (_) { /* ignore */ }
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
}

/* ---------------------------------------------------------
   1. CONFIGURATION
   --------------------------------------------------------- */
const API_BASE_URL = "http://127.0.0.1:8000"; // FastAPI backend (never port 5500)

// Name of the multipart field your FastAPI endpoints expect,
// e.g. `file: UploadFile = File(...)`  ->  "file".
// ADJUST if your endpoint uses another name (such as "image").
const UPLOAD_FIELD_NAME = "file";

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MAX_FILE_BYTES = 10 * 1024 * 1024; // 10 MB
const HEALTH_INTERVAL_MS = 15000;

// Display names for the seven HAM10000 classes (labels only, not predictions).
const CLASS_INFO = {
  akiec: "Actinic Keratoses",
  bcc: "Basal Cell Carcinoma",
  bkl: "Benign Keratosis",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic Nevi",
  vasc: "Vascular Lesions",
};

// Class order used ONLY when the API returns probabilities as a plain array
// of numbers. ADJUST to match the order your model was trained with.
const CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"];

/* ---------------------------------------------------------
   2. DOM REFERENCES & STATE
   --------------------------------------------------------- */
const $ = (id) => document.getElementById(id);

const el = {
  statusPill: $("status-pill"),
  statusText: $("status-text"),
  sysBackend: $("sys-backend"),
  sysDot: $("sys-dot"),

  dropZone: $("drop-zone"),
  fileInput: $("file-input"),
  browseBtn: $("browse-btn"),
  previewWrap: $("preview-wrap"),
  previewImg: $("preview-img"),
  fileMeta: $("file-meta"),
  replaceBtn: $("replace-btn"),
  removeBtn: $("remove-btn"),
  uploadError: $("upload-error"),
  analyzeBtn: $("analyze-btn"),
  analyzeSpinner: $("analyze-spinner"),
  analyzeLabel: $("analyze-label"),

  resultsEmpty: $("results-empty"),
  resultsLoading: $("results-loading"),
  resultsContent: $("results-content"),
  resultsError: $("results-error"),
  predName: $("pred-name"),
  predCode: $("pred-code"),
  predScore: $("pred-score"),
  probList: $("prob-list"),

  explainBtn: $("explain-btn"),
  explainSpinner: $("explain-spinner"),
  explainLabel: $("explain-label"),
  camNote: $("cam-note"),
  explainError: $("explain-error"),
  camCompare: $("cam-compare"),
  camOriginal: $("cam-original"),
  camBase: $("cam-base"),
  camOverlay: $("cam-overlay"),
  camSliderWrap: $("cam-slider-wrap"),
  opacitySlider: $("opacity-slider"),
  opacityValue: $("opacity-value"),

  agentBtn: $("agent-btn"),
  agentSpinner: $("agent-spinner"),
  agentLabel: $("agent-label"),
  agentNote: $("agent-note"),
  agentError: $("agent-error"),
  agentContent: $("agent-content"),
  agentExplanation: $("agent-explanation"),
  agentEducation: $("agent-education"),
  agentGuidance: $("agent-guidance"),
  agentUncertaintyBlock: $("agent-uncertainty-block"),
  agentUncertainty: $("agent-uncertainty"),
  agentSourcesBlock: $("agent-sources-block"),
  agentSources: $("agent-sources"),
};

const state = {
  file: null,        // the File chosen by the user
  previewUrl: null,  // object URL of that file (for preview + Grad-CAM original)
  predicted: false,  // true once /predict succeeded for the current file
  busy: { analyze: false, explain: false, agent: false },
};

/* ---------------------------------------------------------
   3. SMALL HELPERS
   --------------------------------------------------------- */
function show(node) { node.hidden = false; }
function hide(node) { node.hidden = true; }

function showError(node, message) {
  node.textContent = message;
  show(node);
}
function clearError(node) {
  node.textContent = "";
  hide(node);
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

/** Put a button into / out of its loading state. */
function setLoading(button, spinner, label, isLoading, idleText, busyText) {
  button.disabled = isLoading;
  isLoading ? show(spinner) : hide(spinner);
  label.textContent = isLoading ? busyText : idleText;
}

/** Return the first defined value found under any of the given keys. */
function pick(obj, keys) {
  if (!obj || typeof obj !== "object") return undefined;
  for (const key of keys) {
    if (obj[key] !== undefined && obj[key] !== null) return obj[key];
  }
  return undefined;
}

/** Turn a model score into a percentage string. Backend always sends 0–100 values. */
function toPercent(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  return n;
}
function formatPercent(value) {
  const p = toPercent(value);
  return p === null ? "–" : p.toFixed(1) + "%";
}

/** Find the short class code (akiec, bcc, ...) in any label such as "Melanoma (mel)" or "mel". */
function normalizeClassCode(label) {
  if (!label) return "";
  const text = String(label).toLowerCase();
  if (CLASS_INFO[text]) return text;
  for (const code of Object.keys(CLASS_INFO)) {
    if (new RegExp("\\b" + code + "\\b").test(text)) return code;
  }
  // Try matching by full name, e.g. "Melanoma"
  for (const [code, name] of Object.entries(CLASS_INFO)) {
    if (text.includes(name.toLowerCase())) return code;
  }
  return text;
}

/**
 * Convert an image value from the API into something an <img> can display.
 * Supports: data URLs, http(s) URLs, relative paths ("/static/x.png"),
 * raw base64 strings, and Blob URLs created from image responses.
 */
function toImageSrc(value) {
  if (!value || typeof value !== "string") return null;
  if (/^(data:|blob:|https?:\/\/)/i.test(value)) return value;
  if (value.startsWith("/")) return API_BASE_URL + value;
  if (/^[A-Za-z0-9+/=\s]+$/.test(value) && value.length > 100) {
    const mime = value.startsWith("/9j/") ? "image/jpeg" : "image/png"; // JPEG vs PNG signature
    return "data:" + mime + ";base64," + value.replace(/\s/g, "");
  }
  return API_BASE_URL + "/" + value.replace(/^\.?\//, ""); // bare relative path
}

/* ---------------------------------------------------------
   4. BACKEND HEALTH CHECK  (GET /health)
   --------------------------------------------------------- */
function setBackendStatus(stateName, text) {
  el.statusPill.dataset.state = stateName;
  el.statusText.textContent = text;
  el.sysBackend.textContent = stateName === "online" ? "Online" : stateName === "offline" ? "Offline" : "Checking…";
  if (el.sysDot) {
    el.sysDot.className = "sys-dot" +
      (stateName === "online" ? " sys-dot--ok" : stateName === "offline" ? " sys-dot--bad" : "");
  }
}

async function checkHealth() {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const response = await fetch(API_BASE_URL + "/health", { signal: controller.signal });
    clearTimeout(timer);
    if (!response.ok) throw new Error("HTTP " + response.status);
    setBackendStatus("online", "Backend online");
  } catch (err) {
    console.warn("Health check failed:", err);
    setBackendStatus("offline", "Backend offline");
  }
}

/* ---------------------------------------------------------
   5. FILE SELECTION, VALIDATION & PREVIEW
   --------------------------------------------------------- */
/** Returns an error message, or null when the file is acceptable. */
function validateFile(file) {
  const name = file.name.toLowerCase();
  const hasGoodExtension = ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));
  if (!ALLOWED_TYPES.includes(file.type) && !hasGoodExtension) {
    return "Unsupported file type. Choose a JPG, JPEG, PNG or WebP image.";
  }
  if (file.size > MAX_FILE_BYTES) {
    return "This file is " + formatBytes(file.size) + ". The maximum size is 10 MB.";
  }
  if (file.size === 0) return "This file is empty. Choose another image.";
  return null;
}

function handleFile(file) {
  clearError(el.uploadError);
  const problem = validateFile(file);
  if (problem) {
    showError(el.uploadError, problem);
    return;
  }
  resetOutputs();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);

  state.file = file;
  state.previewUrl = URL.createObjectURL(file);

  el.previewImg.src = state.previewUrl;
  el.fileMeta.textContent = file.name + " · " + formatBytes(file.size);
  show(el.previewWrap);
  hide(el.dropZone);
  el.analyzeBtn.disabled = false;
}

function removeFile() {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.file = null;
  state.previewUrl = null;
  el.fileInput.value = "";
  el.previewImg.removeAttribute("src");
  hide(el.previewWrap);
  show(el.dropZone);
  el.analyzeBtn.disabled = true;
  clearError(el.uploadError);
  resetOutputs();
}

/** Clear results, Grad-CAM and agent output (used when the image changes). */
function resetOutputs() {
  state.predicted = false;
  const lesion = document.getElementById("lesion-img");
  if (lesion) lesion.hidden = true;
  hide(el.resultsContent);
  hide(el.resultsLoading);
  show(el.resultsEmpty);
  clearError(el.resultsError);
  el.probList.innerHTML = "";

  hide(el.camCompare);
  hide(el.camSliderWrap);
  clearError(el.explainError);
  hide(el.agentContent);
  clearError(el.agentError);
  updateFollowUpButtons();
}

/** Grad-CAM and agent buttons need a finished prediction first. */
function updateFollowUpButtons() {
  const ready = state.predicted && !!state.file;
  el.explainBtn.disabled = !ready || state.busy.explain;
  el.agentBtn.disabled = !ready || state.busy.agent;
  el.camNote.textContent = ready ? "Visualize where the model looked." : "Analyze an image first.";
  el.agentNote.textContent = ready ? "Get an explanation grounded in the knowledge base." : "Analyze an image first.";
}

/* ---------------------------------------------------------
   6. API REQUESTS
   --------------------------------------------------------- */
/**
 * POST the selected image to an endpoint using FormData.
 * NOTE: we never set the Content-Type header ourselves – the browser adds
 * the correct multipart boundary automatically.
 * Returns parsed JSON, or { __imageBlobUrl } if the server replies with an image.
 */
async function postImage(path) {
  if (!state.file) throw new Error("No image selected.");

  const formData = new FormData();
  formData.append(UPLOAD_FIELD_NAME, state.file);

  let response;
  try {
    response = await fetch(API_BASE_URL + path, { method: "POST", body: formData });
  } catch (networkError) {
    console.error(networkError);
    throw new Error("Cannot reach the backend at " + API_BASE_URL + ". Check that FastAPI is running and CORS allows this page.");
  }

  const contentType = response.headers.get("content-type") || "";

  if (!response.ok) {
    let detail = "";
    try {
      const body = contentType.includes("json") ? await response.json() : await response.text();
      detail = typeof body === "string" ? body : JSON.stringify(pick(body, ["detail", "error", "message"]) ?? body);
    } catch (_) { /* ignore body parse errors */ }
    throw new Error("Request failed (" + response.status + ")" + (detail ? ": " + detail.slice(0, 300) : "."));
  }

  if (contentType.startsWith("image/")) {
    return { __imageBlobUrl: URL.createObjectURL(await response.blob()) };
  }
  return response.json();
}

const requestPrediction = () => postImage("/predict");
const requestExplanation = () => postImage("/explain");
const requestAgentAnalysis = () => postImage("/agent/analyze");

/* ---------------------------------------------------------
   7. RESPONSE MAPPING
   ---------------------------------------------------------
   I cannot see your backend, so each mapper below tries a list of
   COMMON key names. These lists are GUESSES. After you share a real
   JSON response, replace the key lists (marked "ADJUST") with your
   exact field names. Raw responses are printed in the browser
   console (F12) to help you.
   --------------------------------------------------------- */

/**
 * /predict  ->  { name, code, score, probabilities: [{code, name, value}] }
 * `value` is kept exactly as the API sent it; formatPercent() handles 0–1 or 0–100.
 */
function mapPredictionResponse(data) {
  // ADJUST: some backends nest everything, e.g. data.result or data.prediction
  const root = pick(data, ["result", "prediction_result"]) || data;

  // ADJUST: key names for the predicted class (label, code, or both)
  const rawClass = pick(root, ["predicted_class", "prediction", "predicted_label", "class", "label", "disease"]);
  // ADJUST: key names for the top model score
  const rawScore = pick(root, ["score_percent", "confidence", "score", "probability", "top_probability"]);
  // ADJUST: key names for the full set of class probabilities
  const rawProbs = pick(root, ["probabilities", "class_probabilities", "scores", "all_probabilities", "probs"]);

  const probabilities = mapProbabilities(rawProbs);
  if (!probabilities.length) {
    throw new Error("Could not find class probabilities in the /predict response. Update mapPredictionResponse() in script.js (see console for the raw response).");
  }

  // Predicted class: use the API's value if present, otherwise the highest probability.
  const top = probabilities.reduce((a, b) => (b.numeric > a.numeric ? b : a));
  const code = normalizeClassCode(typeof rawClass === "object" ? pick(rawClass, ["code", "label", "name"]) : rawClass) || top.code;
  const name = (typeof rawClass === "object" && pick(rawClass, ["name", "disease"])) || CLASS_INFO[code] || String(rawClass || top.name);
  const score = rawScore !== undefined ? rawScore : top.value;

  return { name, code, score, probabilities };
}

/** Accepts { mel: 0.8, ... }, [{label, probability}, ...] or [0.1, 0.2, ...] (uses CLASS_ORDER). */
function mapProbabilities(raw) {
  let rows = [];

  if (Array.isArray(raw)) {
    rows = raw.map((item, i) => {
      if (typeof item === "number") return { label: CLASS_ORDER[i], value: item };
      // ADJUST: key names inside each array item
      return {
        label: pick(item, ["class", "label", "name", "code", "class_name"]),
        value: pick(item, ["probability", "score", "confidence", "value", "prob"]),
      };
    });
  } else if (raw && typeof raw === "object") {
    rows = Object.entries(raw).map(([label, value]) => ({ label, value }));
  }

  return rows
    .map((r) => {
      const code = normalizeClassCode(r.label);
      return { code, name: CLASS_INFO[code] || String(r.label), value: r.value, numeric: toPercent(r.value) ?? 0 };
    })
    .filter((r) => r.code);
}

/**
 * /explain  ->  { overlaySrc, originalSrc }
 * originalSrc is optional; if missing we reuse the image the user uploaded.
 */
function mapExplainResponse(data) {
  if (data.__imageBlobUrl) return { overlaySrc: data.__imageBlobUrl, originalSrc: null };

  const root = pick(data, ["result"]) || data;
  // ADJUST: key names for the Grad-CAM image (base64, data URL or HTTP/relative URL)
  const overlay = pick(root, ["gradcam_overlay", "overlay", "gradcam", "gradcam_image", "heatmap", "cam_image", "overlay_image", "image"]);
  // ADJUST: key names for the original image (optional)
  const original = pick(root, ["original_image", "original", "input_image"]);

  const overlaySrc = toImageSrc(overlay);
  if (!overlaySrc) {
    throw new Error("Could not find the Grad-CAM image in the /explain response. Update mapExplainResponse() in script.js (see console for the raw response).");
  }
  return { overlaySrc, originalSrc: toImageSrc(original) };
}

/**
 * /agent/analyze  ->  { explanation, education, guidance, uncertainty, sources }
 * Each field may be a string, an array, or an object – renderRich() copes with all.
 * Fields that are not found are simply hidden (never invented).
 */
function mapAgentResponse(data) {
  const root = pick(data, ["result", "analysis", "agent"]) || data;
  return {
    // ADJUST each list with your real field names
    explanation: pick(root, ["explanation", "ai_explanation", "answer", "response", "summary", "analysis"]),
    education: pick(root, ["education", "educational_info", "disease_info", "disease_information", "information"]),
    guidance: pick(root, ["guidance", "professional_guidance", "recommendations", "next_steps", "advice"]),
    uncertainty: pick(root, ["uncertainty", "uncertainty_flags", "uncertainty_info", "uncertainty_note"]),
    sources: pick(root, ["sources", "retrieved_sources", "retrieved_documents", "documents", "references", "context"]),
  };
}

/* ---------------------------------------------------------
   8. RENDERING
   --------------------------------------------------------- */
function renderPrediction(result) {
  el.predName.textContent = result.name;
  el.predCode.textContent = result.code;
  el.predScore.textContent = formatPercent(result.score);

  // Sort high to low, then build one row per class.
  const sorted = [...result.probabilities].sort((a, b) => b.numeric - a.numeric);
  el.probList.innerHTML = "";

  sorted.forEach((item) => {
    const row = document.createElement("li");
    row.className = "prob" + (item.code === result.code ? " is-top" : "");

    const label = document.createElement("span");
    label.className = "prob__name";
    label.textContent = item.name + " ";
    const code = document.createElement("span");
    code.className = "prob__code";
    code.textContent = "(" + item.code + ")";
    label.appendChild(code);

    const track = document.createElement("div");
    track.className = "prob__track";
    const fill = document.createElement("div");
    fill.className = "prob__fill";
    fill.dataset.width = Math.min(100, item.numeric).toFixed(1);
    track.appendChild(fill);

    const value = document.createElement("span");
    value.className = "prob__value";
    value.textContent = formatPercent(item.value);

    row.append(label, track, value);
    el.probList.appendChild(row);
  });

  hide(el.resultsEmpty);
  hide(el.resultsLoading);
  show(el.resultsContent);

  // Animate the bars on the next frames so the CSS transition runs.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    el.probList.querySelectorAll(".prob__fill").forEach((bar) => {
      bar.style.width = bar.dataset.width + "%";
    });
  }));
}

function renderExplanation(mapped) {
  const originalSrc = mapped.originalSrc || state.previewUrl;
  el.camOriginal.src = originalSrc;
  el.camBase.src = originalSrc;
  el.camOverlay.src = mapped.overlaySrc;
  applyOverlayOpacity();
  show(el.camCompare);
  show(el.camSliderWrap);
}

function applyOverlayOpacity() {
  const value = Number(el.opacitySlider.value);
  el.camOverlay.style.opacity = String(value / 100);
  el.opacityValue.textContent = value + "%";
}

/** Render AI text (simple Markdown), a list, or an object using safe DOM methods. */
function renderRich(container, value) {
  container.innerHTML = "";
  if (value === undefined || value === null || value === "") return false;
  if (Array.isArray(value) && value.length === 0) return false;

  let text;
  if (Array.isArray(value)) {
    text = value
      .map((v) => "- " + (typeof v === "string" ? v.replace(/_/g, " ") : JSON.stringify(v)))
      .join("\n");
  } else if (typeof value === "object") {
    text = Object.entries(value)
      .map(([k, v]) => "- **" + k.replace(/_/g, " ") + ":** " + (typeof v === "string" ? v : JSON.stringify(v)))
      .join("\n");
  } else {
    text = String(value);
  }

  // Adds a line to a node, turning **words** into bold.
  const addInline = (node, line) => {
    line.split(/\*\*(.+?)\*\*/g).forEach((part, i) => {
      if (i % 2) {
        const bold = document.createElement("strong");
        bold.textContent = part;
        node.appendChild(bold);
      } else if (part) {
        node.appendChild(document.createTextNode(part));
      }
    });
  };

  let list = null;
  text.split("\n").forEach((raw) => {
    const line = raw.trim();
    if (!line) return;
    const heading = line.match(/^#{1,6}\s+(.*)/);
    const bullet = line.match(/^(?:[-*•]|\d+\.)\s+(.*)/);

    if (bullet) {
      if (!list) {
        list = document.createElement("ul");
        container.appendChild(list);
      }
      const li = document.createElement("li");
      addInline(li, bullet[1]);
      list.appendChild(li);
    } else {
      list = null;
      const node = document.createElement(heading ? "h4" : "p");
      addInline(node, heading ? heading[1] : line);
      container.appendChild(node);
    }
  });
  return container.childNodes.length > 0;
}

function renderSources(sources) {
  el.agentSources.innerHTML = "";
  const all = Array.isArray(sources) ? sources : sources ? [sources] : [];
  const list = [...new Map(all.map((s) => [JSON.stringify(s), s])).values()].filter(
    (s) => s && (typeof s !== "object" || Object.keys(s).length)
  );
  list.forEach((src) => {
    const li = document.createElement("li");
    if (typeof src === "string") {
      li.textContent = src;
    } else if (src && typeof src === "object") {
      // ADJUST: key names for a source's title and text
      const title = pick(src, ["title", "source", "name", "id", "filename"]);
      const text = pick(src, ["content", "text", "snippet", "page_content", "excerpt"]);
      if (title) {
        const strong = document.createElement("strong");
        strong.textContent = String(title);
        li.appendChild(strong);
      }
      if (text) li.appendChild(document.createTextNode(String(text).slice(0, 280)));
      if (!title && !text) li.textContent = JSON.stringify(src);
    }
    el.agentSources.appendChild(li);
  });
  return list.length > 0;
}

function renderAgent(mapped) {
  const hasAny = [
    renderRich(el.agentExplanation, mapped.explanation),
    renderRich(el.agentEducation, mapped.education),
    renderRich(el.agentGuidance, mapped.guidance),
  ].some(Boolean);

  // Optional blocks appear only when the API provided them.
  el.agentUncertaintyBlock.hidden = !renderRich(el.agentUncertainty, mapped.uncertainty);
  el.agentSourcesBlock.hidden = !renderSources(mapped.sources);

  if (!hasAny && el.agentUncertaintyBlock.hidden && el.agentSourcesBlock.hidden) {
    throw new Error("The agent replied, but no known fields were found. Update mapAgentResponse() in script.js (see console for the raw response).");
  }
  show(el.agentContent);
}

/* ---------------------------------------------------------
   9. ACTIONS
   --------------------------------------------------------- */
async function runAnalysis() {
  if (!state.file || state.busy.analyze) return;
  state.busy.analyze = true;
  clearError(el.resultsError);
  clearError(el.uploadError);
  hide(el.resultsEmpty);
  hide(el.resultsContent);
  show(el.resultsLoading);
  setLoading(el.analyzeBtn, el.analyzeSpinner, el.analyzeLabel, true, "Analyze image", "Analyzing…");

  try {
    const data = await requestPrediction();
    console.log("[DermaScan] /predict response:", data);
    renderPrediction(mapPredictionResponse(data));
    state.predicted = true;
    showLesionPreview();
    document.getElementById("results-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    console.error(err);
    hide(el.resultsLoading);
    show(el.resultsEmpty);
    showError(el.resultsError, err.message);
  } finally {
    state.busy.analyze = false;
    setLoading(el.analyzeBtn, el.analyzeSpinner, el.analyzeLabel, false, "Analyze image", "Analyzing…");
    el.analyzeBtn.disabled = !state.file;
    updateFollowUpButtons();
  }
}

/** Show the lesion with the background removed. The model still uses the original. */
async function showLesionPreview() {
  const file = state.file;
  try {
    const data = await postImage("/segment");
    if (file !== state.file) return;
    let img = document.getElementById("lesion-img");
    if (!img) {
      img = document.createElement("img");
      img.id = "lesion-img";
      img.alt = "Lesion with background removed (preview only)";
      img.title = img.alt;
      img.style.cssText = "display:block;max-width:100%;margin:12px auto 0";
      el.previewWrap.appendChild(img);
    }
    img.src = data.image;
    img.hidden = false;
  } catch (err) {
    console.warn("Lesion preview failed:", err);
  }
}

async function runExplanation() {
  if (!state.file || state.busy.explain) return;
  state.busy.explain = true;
  clearError(el.explainError);
  setLoading(el.explainBtn, el.explainSpinner, el.explainLabel, true, "Generate Grad-CAM", "Generating…");

  try {
    const data = await requestExplanation();
    console.log("[DermaScan] /explain response:", data);
    renderExplanation(mapExplainResponse(data));
  } catch (err) {
    console.error(err);
    showError(el.explainError, err.message);
  } finally {
    state.busy.explain = false;
    setLoading(el.explainBtn, el.explainSpinner, el.explainLabel, false, "Generate Grad-CAM", "Generating…");
    updateFollowUpButtons();
  }
}

async function runAgent() {
  if (!state.file || state.busy.agent) return;
  state.busy.agent = true;
  clearError(el.agentError);
  setLoading(el.agentBtn, el.agentSpinner, el.agentLabel, true, "Run agent analysis", "Agent is working…");

  try {
    const data = await requestAgentAnalysis();
    console.log("[DermaScan] /agent/analyze response:", data);
    renderAgent(mapAgentResponse(data));
  } catch (err) {
    console.error(err);
    showError(el.agentError, err.message);
  } finally {
    state.busy.agent = false;
    setLoading(el.agentBtn, el.agentSpinner, el.agentLabel, false, "Run agent analysis", "Agent is working…");
    updateFollowUpButtons();
  }
}

/* ---------------------------------------------------------
   10. EVENT WIRING & START-UP
   --------------------------------------------------------- */
function openFilePicker() { el.fileInput.click(); }

function wireEvents() {
  // Upload: browse, click, keyboard
  el.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); openFilePicker(); });
  el.dropZone.addEventListener("click", openFilePicker);
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openFilePicker(); }
  });
  el.fileInput.addEventListener("change", () => {
    if (el.fileInput.files[0]) handleFile(el.fileInput.files[0]);
  });
  el.replaceBtn.addEventListener("click", openFilePicker);
  el.removeBtn.addEventListener("click", removeFile);

  // Upload: drag and drop
  ["dragenter", "dragover"].forEach((type) =>
    el.dropZone.addEventListener(type, (e) => { e.preventDefault(); el.dropZone.classList.add("is-dragover"); })
  );
  ["dragleave", "drop"].forEach((type) =>
    el.dropZone.addEventListener(type, (e) => { e.preventDefault(); el.dropZone.classList.remove("is-dragover"); })
  );
  el.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
  // Stop the browser from opening a file dropped outside the drop zone.
  ["dragover", "drop"].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));

  // Actions
  el.analyzeBtn.addEventListener("click", runAnalysis);
  el.explainBtn.addEventListener("click", runExplanation);
  el.agentBtn.addEventListener("click", runAgent);

  // Grad-CAM slider
  el.opacitySlider.addEventListener("input", applyOverlayOpacity);
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  updateFollowUpButtons();
  checkHealth();
  setInterval(checkHealth, HEALTH_INTERVAL_MS);

  // Theme toggle
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const current = document.documentElement.dataset.theme || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }
  applyTheme(document.documentElement.dataset.theme || "light");
});