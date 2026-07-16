const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const maskTools = new Set(["brush", "eraser"]);

const state = {
  authenticated: false,
  activeView: "text",
  activeJobId: null,
  eventSource: null,
  imageFile: null,
  sourceImage: null,
  sourceCanvas: document.createElement("canvas"),
  maskCanvas: document.createElement("canvas"),
  overlayCanvas: document.createElement("canvas"),
  commands: [],
  redo: [],
  currentStroke: null,
  tool: "brush",
  statusTimer: null,
  outpaintFile: null,
  outpaintWidth: 0,
  outpaintHeight: 0,
  poseEditor: null,
  controlnetReady: false,
};

const jobKindNames = {
  text: "文生图",
  pose: "姿势控制",
  inpaint: "局部重绘",
  outpaint: "扩图",
};

const phaseNames = {
  queued: "排队中",
  loading: "加载模型",
  denoise: "生成中",
  vae: "解码图片",
  complete: "已完成",
  failed: "失败",
  cancelled: "已取消",
  interrupted: "已中断",
};

async function api(url, options = {}) {
  const response = await fetch(url, { credentials: "same-origin", ...options });
  if (response.status === 401 && url !== "/api/auth/login") {
    showLogin();
  }
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      message = typeof payload.detail === "string" ? payload.detail : message;
    } catch (_) {}
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { toast.hidden = true; }, 3600);
}

function showLogin() {
  state.authenticated = false;
  $("#loginScreen").hidden = false;
  $("#appShell").hidden = true;
  if (state.eventSource) state.eventSource.close();
}

async function showApp() {
  state.authenticated = true;
  $("#loginScreen").hidden = true;
  $("#appShell").hidden = false;
  await Promise.all([loadHistory(), refreshServiceStatus()]);
  clearInterval(state.statusTimer);
  state.statusTimer = setInterval(refreshServiceStatus, 3000);
}

function switchView(view) {
  state.activeView = view;
  $$(".view-tab").forEach((button) => button.classList.toggle("active", button.dataset.view === view));
  $$('[data-view-panel]').forEach((panel) => {
    const active = panel.dataset.viewPanel === view;
    panel.hidden = !active;
    panel.classList.toggle("active", active);
  });
  if (view === "history") loadHistory();
}

function nullableNumber(formData, name) {
  const value = formData.get(name);
  return value === "" || value === null ? null : Number(value);
}

function installParameterHelp() {
  $$('[data-help]').forEach((container, index) => {
    let host = container;
    if (container.tagName === "LABEL") {
      host = document.createElement("div");
      host.className = "form-field";
      container.replaceWith(host);
      host.append(container);
    }
    const tooltipId = `parameter-help-${index + 1}`;
    const button = document.createElement("button");
    button.className = "help-control";
    button.type = "button";
    button.textContent = "i";
    button.setAttribute("aria-label", "查看参数说明");
    button.setAttribute("aria-describedby", tooltipId);
    button.addEventListener("click", (event) => event.preventDefault());

    const tooltip = document.createElement("span");
    tooltip.id = tooltipId;
    tooltip.className = "parameter-tooltip";
    tooltip.setAttribute("role", "tooltip");
    tooltip.textContent = container.dataset.help;
    host.classList.add("has-help");
    host.append(button, tooltip);
  });
}

function validateOutputSize(width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height)) return "宽度和高度必须是整数";
  if (width < 256 || width > 2048 || height < 256 || height > 2048) {
    return "宽度和高度必须在 256–2048 像素之间";
  }
  if (width * height > 1048576) return "宽度 × 高度不能超过 1,048,576 像素";
  return "";
}

function validateGenerationSize(width, height) {
  const outputError = validateOutputSize(width, height);
  if (outputError) return outputError;
  if (width % 16 || height % 16) return "宽度和高度必须是 16 的倍数";
  return "";
}

function updateTextSizeState() {
  const width = Number($("#textWidth").value);
  const height = Number($("#textHeight").value);
  const message = validateGenerationSize(width, height);
  $("#textSizeValidation").textContent = message;
  $("#textSubmit").disabled = Boolean(message);
  return !message;
}

function syncTextSizePreset(source) {
  const preset = $("#textSizePreset");
  if (source === "preset" && preset.value !== "custom") {
    const [width, height] = preset.value.split("x").map(Number);
    $("#textWidth").value = width;
    $("#textHeight").value = height;
  } else if (source === "dimensions") {
    preset.value = "custom";
  }
  updateTextSizeState();
}

async function submitText(event) {
  event.preventDefault();
  if (!updateTextSizeState()) return;
  const formData = new FormData(event.currentTarget);
  const payload = {
    prompt: formData.get("prompt"),
    negative_prompt: formData.get("negative_prompt") || "",
    width: Number(formData.get("width")),
    height: Number(formData.get("height")),
    seed: nullableNumber(formData, "seed"),
    steps: nullableNumber(formData, "steps"),
    gpu_id: Number(formData.get("gpu_id")),
  };
  try {
    const job = await api("/api/jobs/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    watchJob(job);
  } catch (error) {
    showToast(error.message);
  }
}

function updatePoseSizeState() {
  const width = Number($("#poseWidth").value);
  const height = Number($("#poseHeight").value);
  const message = validateGenerationSize(width, height);
  $("#poseValidation").textContent = message;
  $("#poseSubmit").disabled = Boolean(message) || !state.controlnetReady;
  $("#poseRuntimeWarning").hidden = state.controlnetReady;
  if (!message && state.poseEditor) {
    state.poseEditor.setOutputSize(width, height);
    $("#poseCanvasWrap").style.setProperty("--pose-aspect", width + " / " + height);
    $("#poseCanvasWrap").style.setProperty("--pose-ratio", String(width / height));
    $("#poseMeta").textContent = width + " x " + height + " px";
  }
  return !message;
}

function syncPoseSizePreset(source) {
  const preset = $("#poseSizePreset");
  if (source === "preset" && preset.value !== "custom") {
    const [width, height] = preset.value.split("x").map(Number);
    $("#poseWidth").value = width;
    $("#poseHeight").value = height;
  } else if (source === "dimensions") {
    preset.value = "custom";
  }
  updatePoseSizeState();
}

function updatePoseToolbar(editorState) {
  $("#poseUndo").disabled = !editorState.canUndo;
  $("#poseRedo").disabled = !editorState.canRedo;
}

async function submitPose(event) {
  event.preventDefault();
  if (!updatePoseSizeState() || !state.controlnetReady) return;
  const values = new FormData(event.currentTarget);
  const payload = {
    pose: state.poseEditor.getDocument(),
    prompt: values.get("prompt"),
    negative_prompt: values.get("negative_prompt") || "",
    width: Number(values.get("width")),
    height: Number(values.get("height")),
    control_strength: Number(values.get("control_strength")),
    seed: nullableNumber(values, "seed"),
    steps: nullableNumber(values, "steps"),
    gpu_id: Number(values.get("gpu_id")),
  };
  try {
    const job = await api("/api/jobs/pose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    watchJob(job);
  } catch (error) {
    showToast(error.message);
  }
}

function updateOutpaintSize() {
  const submit = $("#outpaintSubmit");
  if (!state.outpaintFile) {
    $("#outpaintSize").textContent = "尚未选择图片";
    $("#outpaintValidation").textContent = "请先选择原图";
    submit.disabled = true;
    return false;
  }

  const values = {};
  for (const name of ["left", "top", "right", "bottom"]) {
    values[name] = Number($(`#outpaintForm [name="${name}"]`).value);
    if (!Number.isInteger(values[name]) || values[name] < 0 || values[name] > 1024) {
      $("#outpaintValidation").textContent = "四个方向的扩展值必须是 0–1024 的整数";
      submit.disabled = true;
      return false;
    }
  }

  const width = state.outpaintWidth + values.left + values.right;
  const height = state.outpaintHeight + values.top + values.bottom;
  $("#outpaintSize").textContent = `原图 ${state.outpaintWidth} x ${state.outpaintHeight} px · 输出 ${width} x ${height} px`;
  let message = "";
  if (!Object.values(values).some((value) => value > 0)) {
    message = "至少一个方向的扩展值必须大于 0";
  } else {
    message = validateOutputSize(width, height);
  }
  $("#outpaintValidation").textContent = message;
  submit.disabled = Boolean(message);
  return !message;
}

function loadOutpaintFile(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    showToast("图片不能超过 25MB");
    return;
  }
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    if (image.naturalWidth > 8192 || image.naturalHeight > 8192) {
      URL.revokeObjectURL(url);
      showToast("图片尺寸不能超过 8192 x 8192");
      return;
    }
    state.outpaintFile = file;
    state.outpaintWidth = image.naturalWidth;
    state.outpaintHeight = image.naturalHeight;
    const preview = $("#outpaintPreview");
    preview.onload = () => URL.revokeObjectURL(url);
    preview.src = url;
    $("#outpaintEmpty").hidden = true;
    $("#outpaintPreviewWrap").hidden = false;
    updateOutpaintSize();
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    showToast("无法读取图片");
  };
  image.src = url;
}

async function submitOutpaint(event) {
  event.preventDefault();
  if (!updateOutpaintSize()) return;
  const payload = new FormData(event.currentTarget);
  payload.append("image", state.outpaintFile, state.outpaintFile.name);
  try {
    const job = await api("/api/jobs/outpaint", { method: "POST", body: payload });
    watchJob(job);
  } catch (error) {
    showToast(error.message);
  }
}

function configureCanvas(image) {
  const canvases = [state.sourceCanvas, state.maskCanvas, state.overlayCanvas, $("#editorCanvas")];
  canvases.forEach((canvas) => {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
  });
  const sourceContext = state.sourceCanvas.getContext("2d");
  sourceContext.clearRect(0, 0, image.naturalWidth, image.naturalHeight);
  sourceContext.drawImage(image, 0, 0);
  state.commands = [];
  state.redo = [];
  replayMask();
  $("#imageMeta").textContent = `${image.naturalWidth} x ${image.naturalHeight} px`;
  $("#emptyEditor").hidden = true;
  $("#editorWorkspace").hidden = false;
}

async function loadImageFile(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    showToast("图片不能超过 25MB");
    return;
  }
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    URL.revokeObjectURL(url);
    if (image.naturalWidth > 8192 || image.naturalHeight > 8192) {
      showToast("图片尺寸不能超过 8192 x 8192");
      return;
    }
    state.imageFile = file;
    state.sourceImage = image;
    configureCanvas(image);
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    showToast("无法读取图片");
  };
  image.src = url;
}

function drawStroke(context, command) {
  const points = command.points;
  if (!points.length) return;
  context.save();
  context.globalCompositeOperation = command.tool === "eraser" ? "destination-out" : "source-over";
  context.strokeStyle = "white";
  context.fillStyle = context.strokeStyle;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.lineWidth = command.size;
  if (points.length === 1) {
    context.beginPath();
    context.arc(points[0].x * context.canvas.width, points[0].y * context.canvas.height, command.size / 2, 0, Math.PI * 2);
    context.fill();
  } else {
    context.beginPath();
    context.moveTo(points[0].x * context.canvas.width, points[0].y * context.canvas.height);
    points.slice(1).forEach((point) => context.lineTo(point.x * context.canvas.width, point.y * context.canvas.height));
    context.stroke();
  }
  context.restore();
}

function invertMask(context) {
  const data = context.getImageData(0, 0, context.canvas.width, context.canvas.height);
  for (let index = 0; index < data.data.length; index += 4) {
    const value = 255 - data.data[index];
    data.data[index] = value;
    data.data[index + 1] = value;
    data.data[index + 2] = value;
    data.data[index + 3] = value;
  }
  context.putImageData(data, 0, 0);
}

function replayMask(previewStroke = null) {
  const context = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  context.clearRect(0, 0, state.maskCanvas.width, state.maskCanvas.height);
  for (const command of state.commands) {
    if (command.type === "stroke") drawStroke(context, command);
    if (command.type === "clear") context.clearRect(0, 0, context.canvas.width, context.canvas.height);
    if (command.type === "invert") invertMask(context);
  }
  if (previewStroke) drawStroke(context, previewStroke);
  renderEditor();
  updateHistoryButtons();
}

function renderEditor() {
  const canvas = $("#editorCanvas");
  if (!canvas.width) return;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(state.sourceCanvas, 0, 0);

  const overlay = state.overlayCanvas.getContext("2d");
  overlay.clearRect(0, 0, overlay.canvas.width, overlay.canvas.height);
  overlay.drawImage(state.maskCanvas, 0, 0);
  overlay.globalCompositeOperation = "source-in";
  overlay.fillStyle = `rgba(212, 71, 62, ${Number($("#overlayOpacity").value) / 100})`;
  overlay.fillRect(0, 0, overlay.canvas.width, overlay.canvas.height);
  overlay.globalCompositeOperation = "source-over";
  context.drawImage(state.overlayCanvas, 0, 0);
}

function canvasPoint(event) {
  const canvas = $("#editorCanvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
    y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
  };
}

function startStroke(event) {
  if (!state.imageFile || event.button !== 0) return;
  event.preventDefault();
  $("#editorCanvas").setPointerCapture(event.pointerId);
  state.currentStroke = {
    type: "stroke",
    tool: state.tool,
    size: Number($("#brushSize").value),
    points: [canvasPoint(event)],
  };
  replayMask(state.currentStroke);
}

function moveStroke(event) {
  if (!state.currentStroke) return;
  event.preventDefault();
  state.currentStroke.points.push(canvasPoint(event));
  replayMask(state.currentStroke);
}

function endStroke(event) {
  if (!state.currentStroke) return;
  event.preventDefault();
  state.commands.push(state.currentStroke);
  state.currentStroke = null;
  state.redo = [];
  replayMask();
}

function addMaskCommand(type) {
  state.commands.push({ type });
  state.redo = [];
  replayMask();
}

function undo() {
  if (!state.commands.length) return;
  state.redo.push(state.commands.pop());
  replayMask();
}

function redo() {
  if (!state.redo.length) return;
  state.commands.push(state.redo.pop());
  replayMask();
}

function updateHistoryButtons() {
  $("#undoButton").disabled = !state.commands.length;
  $("#redoButton").disabled = !state.redo.length;
}

function maskIsEmpty() {
  const context = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const pixels = context.getImageData(0, 0, state.maskCanvas.width, state.maskCanvas.height).data;
  for (let index = 0; index < pixels.length; index += 4) {
    if (pixels[index] > 127) return false;
  }
  return true;
}

function maskBlob() {
  return new Promise((resolve, reject) => {
    state.maskCanvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("无法导出 Mask")), "image/png");
  });
}

async function submitInpaint(event) {
  event.preventDefault();
  if (!state.imageFile) {
    showToast("请先选择原图");
    return;
  }
  if (maskIsEmpty()) {
    showToast("请先绘制需要重绘的区域");
    return;
  }
  const values = new FormData(event.currentTarget);
  const payload = new FormData();
  payload.append("image", state.imageFile, state.imageFile.name);
  payload.append("mask", await maskBlob(), "mask.png");
  for (const name of ["prompt", "negative_prompt", "seed", "steps", "gpu_id", "expand_px", "feather_px", "padding_pct", "max_side"]) {
    const value = values.get(name);
    if (value !== "" && value !== null) payload.append(name, value);
  }
  try {
    const job = await api("/api/jobs/inpaint", { method: "POST", body: payload });
    watchJob(job);
  } catch (error) {
    showToast(error.message);
  }
}

function renderJob(job) {
  const panel = $("#jobPanel");
  panel.hidden = false;
  $("#jobTitle").textContent = jobKindNames[job.kind] || "生成任务";
  $("#jobPhase").textContent = phaseNames[job.phase] || job.phase;
  const total = job.progress_total || 0;
  const percent = total ? Math.round(job.progress_current * 100 / total) : (job.status === "succeeded" ? 100 : 4);
  $("#jobProgress").style.width = `${percent}%`;
  $("#jobMessage").textContent = job.error || (total ? `${job.progress_current} / ${total}` : `Seed ${job.params.seed}`);
  $("#cancelJobButton").hidden = ["succeeded", "failed", "cancelled", "interrupted"].includes(job.status);
  if (["succeeded", "failed", "cancelled", "interrupted"].includes(job.status)) {
    setTimeout(() => { panel.hidden = true; }, 5000);
  }
}

function watchJob(job) {
  state.activeJobId = job.id;
  renderJob(job);
  if (state.eventSource) state.eventSource.close();
  const eventSource = new EventSource(`/api/jobs/${job.id}/events`);
  state.eventSource = eventSource;
  eventSource.onmessage = async (event) => {
    const update = JSON.parse(event.data);
    renderJob(update);
    await refreshServiceStatus();
    if (["succeeded", "failed", "cancelled", "interrupted"].includes(update.status)) {
      eventSource.close();
      if (state.eventSource === eventSource) {
        state.eventSource = null;
        state.activeJobId = null;
      }
      await loadHistory();
      if (update.status === "succeeded") showToast("图片生成完成");
    }
  };
  eventSource.onerror = () => {
    eventSource.close();
    if (state.eventSource === eventSource) state.eventSource = null;
  };
}

async function refreshServiceStatus() {
  if (!state.authenticated) return;
  try {
    const status = await api("/api/status");
    state.controlnetReady = Boolean(status.controlnet_ready);
    updatePoseSizeState();
    const container = $("#serviceStatus");
    if (status.running) {
      container.classList.add("busy");
      $("#serviceStatusText").textContent = `生成中${status.queued ? ` +${status.queued}` : ""}`;
      if (!state.activeJobId) watchJob(status.running);
    } else if (status.queued) {
      container.classList.add("busy");
      $("#serviceStatusText").textContent = `排队 ${status.queued}`;
    } else {
      container.classList.remove("busy");
      $("#serviceStatusText").textContent = "空闲";
    }
  } catch (_) {}
}

function statusLabel(job) {
  return phaseNames[job.status] || phaseNames[job.phase] || job.status;
}

function historyItem(job) {
  const article = document.createElement("article");
  article.className = "history-item";
  const preview = document.createElement("div");
  preview.className = "history-preview";
  if (job.status === "succeeded") {
    const image = document.createElement("img");
    image.loading = "lazy";
    image.alt = job.params.prompt;
    image.src = `/api/jobs/${job.id}/files/final`;
    preview.append(image);
  } else {
    const placeholder = document.createElement("span");
    placeholder.className = "history-placeholder";
    placeholder.textContent = statusLabel(job);
    preview.append(placeholder);
  }

  const body = document.createElement("div");
  body.className = "history-body";
  const prompt = document.createElement("p");
  prompt.textContent = job.params.prompt;
  const meta = document.createElement("div");
  meta.className = "history-meta";
  const label = document.createElement("span");
  label.className = `status-label ${job.status}`;
  label.textContent = statusLabel(job);
  const seed = document.createElement("span");
  seed.textContent = `Seed ${job.params.seed}`;
  const kind = document.createElement("span");
  kind.textContent = jobKindNames[job.kind] || job.kind;
  const time = document.createElement("span");
  time.textContent = new Date(job.created_at).toLocaleString();
  meta.append(label, kind, seed, time);

  const actions = document.createElement("div");
  actions.className = "history-actions";
  if (job.status === "succeeded") {
    const finalLink = document.createElement("a");
    finalLink.href = `/api/jobs/${job.id}/files/final`;
    finalLink.download = "";
    finalLink.textContent = "最终结果";
    actions.append(finalLink);
    if (job.kind === "inpaint") {
      const rawLink = document.createElement("a");
      rawLink.href = `/api/jobs/${job.id}/files/raw`;
      rawLink.download = "";
      rawLink.textContent = "模型原图";
      actions.append(rawLink);
    }
    if (job.kind === "pose") {
      const controlLink = document.createElement("a");
      controlLink.href = "/api/jobs/" + job.id + "/files/control";
      controlLink.download = "";
      controlLink.textContent = "控制图";
      actions.append(controlLink);
    }
  }
  if (job.kind === "pose") {
    const loadPose = document.createElement("button");
    loadPose.type = "button";
    loadPose.textContent = "载入姿势";
    loadPose.addEventListener("click", () => loadPoseFromHistory(job));
    actions.append(loadPose);
  }
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "danger-outline";
  remove.textContent = "删除";
  remove.addEventListener("click", async () => {
    if (!confirm("删除这条记录及其图片？")) return;
    try {
      await api(`/api/jobs/${job.id}`, { method: "DELETE" });
      await loadHistory();
    } catch (error) {
      showToast(error.message);
    }
  });
  actions.append(remove);
  body.append(prompt, meta, actions);
  article.append(preview, body);
  return article;
}

async function loadPoseFromHistory(job) {
  let pose;
  try {
    pose = await api("/api/jobs/" + job.id + "/pose");
  } catch (error) {
    showToast(error.message);
    return;
  }
  if (!PoseControl.validDocument(pose)) {
    if (confirm("姿势数据无效，是否重置为默认姿势？")) {
      state.poseEditor.loadDocument(PoseControl.DEFAULT_POSE);
      switchView("pose");
    }
    return;
  }
  state.poseEditor.loadDocument(pose);
  const form = $("#poseForm");
  $("#posePrompt").value = job.params.prompt || "";
  form.elements.negative_prompt.value = job.params.negative_prompt || "";
  form.elements.seed.value = job.params.seed ?? "";
  form.elements.steps.value = job.params.steps ?? "";
  form.elements.gpu_id.value = String(job.params.gpu_id ?? 0);
  $("#poseWidth").value = job.params.width;
  $("#poseHeight").value = job.params.height;
  $("#poseSizePreset").value = "custom";
  $("#poseStrength").value = job.params.control_strength;
  $("#poseStrengthValue").textContent = String(job.params.control_strength);
  syncPoseSizePreset("dimensions");
  switchView("pose");
}

async function loadHistory() {
  if (!state.authenticated) return;
  try {
    const jobs = await api("/api/jobs");
    const grid = $("#historyGrid");
    grid.replaceChildren(...jobs.map(historyItem));
    $("#historyEmpty").hidden = jobs.length !== 0;
  } catch (error) {
    showToast(error.message);
  }
}

function bindEvents() {
  $("#loginForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    $("#loginError").textContent = "";
    try {
      await api("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: $("#passwordInput").value }),
      });
      $("#passwordInput").value = "";
      await showApp();
    } catch (error) {
      $("#loginError").textContent = error.message;
    }
  });
  $("#logoutButton").addEventListener("click", async () => {
    try { await api("/api/auth/logout", { method: "POST" }); } catch (_) {}
    showLogin();
  });
  $$(".view-tab").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));
  $("#textForm").addEventListener("submit", submitText);
  $("#poseForm").addEventListener("submit", submitPose);
  $("#inpaintForm").addEventListener("submit", submitInpaint);
  $("#outpaintForm").addEventListener("submit", submitOutpaint);
  $("#textSizePreset").addEventListener("change", () => syncTextSizePreset("preset"));
  for (const input of [$("#textWidth"), $("#textHeight")]) {
    input.addEventListener("input", () => syncTextSizePreset("dimensions"));
  }
  $("#poseSizePreset").addEventListener("change", () => syncPoseSizePreset("preset"));
  for (const input of [$("#poseWidth"), $("#poseHeight")]) {
    input.addEventListener("input", () => syncPoseSizePreset("dimensions"));
  }
  $$("[data-pose-mode]").forEach((button) => button.addEventListener("click", () => {
    state.poseEditor.setMode(button.dataset.poseMode);
    $$("[data-pose-mode]").forEach((item) => {
      const active = item === button;
      item.classList.toggle("active", active);
      item.setAttribute("aria-pressed", String(active));
    });
  }));
  $("#poseUndo").addEventListener("click", () => state.poseEditor.undo());
  $("#poseRedo").addEventListener("click", () => state.poseEditor.redo());
  $("#poseMirror").addEventListener("click", () => state.poseEditor.mirror());
  $("#poseReset").addEventListener("click", () => state.poseEditor.reset());
  $("#poseScale").addEventListener("input", (event) => {
    $("#poseScaleValue").textContent = event.target.value + "%";
    state.poseEditor.previewScale(Number(event.target.value));
  });
  $("#poseScale").addEventListener("change", () => {
    state.poseEditor.commitScale();
    $("#poseScale").value = 100;
    $("#poseScaleValue").textContent = "100%";
  });
  $("#poseStrength").addEventListener("input", (event) => {
    $("#poseStrengthValue").textContent = event.target.value;
  });
  $("#imageInput").addEventListener("change", (event) => loadImageFile(event.target.files[0]));
  $("#outpaintImageInput").addEventListener("change", (event) => loadOutpaintFile(event.target.files[0]));
  for (const input of $$('#outpaintForm input[name="left"], #outpaintForm input[name="top"], #outpaintForm input[name="right"], #outpaintForm input[name="bottom"]')) {
    input.addEventListener("input", updateOutpaintSize);
  }
  $$("[data-tool]").forEach((button) => button.addEventListener("click", () => {
    if (!maskTools.has(button.dataset.tool)) return;
    state.tool = button.dataset.tool;
    $$("[data-tool]").forEach((item) => {
      const active = item === button;
      item.classList.toggle("active", active);
      item.setAttribute("aria-pressed", String(active));
    });
  }));
  $("#undoButton").addEventListener("click", undo);
  $("#redoButton").addEventListener("click", redo);
  $("#invertButton").addEventListener("click", () => addMaskCommand("invert"));
  $("#clearMaskButton").addEventListener("click", () => addMaskCommand("clear"));
  $("#brushSize").addEventListener("input", (event) => { $("#brushSizeValue").textContent = event.target.value; });
  $("#overlayOpacity").addEventListener("input", (event) => {
    $("#overlayOpacityValue").textContent = `${event.target.value}%`;
    renderEditor();
  });
  const canvas = $("#editorCanvas");
  canvas.addEventListener("pointerdown", startStroke);
  canvas.addEventListener("pointermove", moveStroke);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);
  $("#cancelJobButton").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    try { await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" }); } catch (error) { showToast(error.message); }
  });
  $("#clearHistoryButton").addEventListener("click", async () => {
    if (!confirm("清空全部历史记录和图片？")) return;
    try {
      await api("/api/jobs", { method: "DELETE" });
      await loadHistory();
    } catch (error) {
      showToast(error.message);
    }
  });
}

async function initialize() {
  state.poseEditor = new PoseControl.PoseEditor($("#poseCanvas"), {
    onChange: updatePoseToolbar,
  });
  installParameterHelp();
  bindEvents();
  updateHistoryButtons();
  syncTextSizePreset("preset");
  syncPoseSizePreset("preset");
  updateOutpaintSize();
  try {
    await api("/api/auth/session");
    await showApp();
  } catch (_) {
    showLogin();
  }
}

initialize();
