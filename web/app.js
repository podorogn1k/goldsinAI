"use strict";

(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const FRUITS = {
    apple: { singular: "Яблоко", plural: "Яблоки", color: "#c6545b" },
    banana: { singular: "Банан", plural: "Бананы", color: "#ad810e" },
    pear: { singular: "Груша", plural: "Груши", color: "#618e42" },
    orange: { singular: "Апельсин", plural: "Апельсины", color: "#d77b29" },
  };
  const $ = (id) => document.getElementById(id);
  const state = {
    view: "analysis",
    file: null,
    objectUrl: null,
    imageVersion: 0,
    scene: null,
    busy: null,
    health: null,
    healthLoading: false,
    selectedDetection: null,
    historyItems: [],
    historyTotal: 0,
    historyOffset: 0,
    historyLimit: 12,
    historyLoading: false,
    historyRequest: 0,
    selectedScenes: new Set(),
    exporting: false,
    toastTimer: null,
    dragDepth: 0,
  };

  class APIError extends Error {
    constructor(message, status = 0, code = "request_failed") {
      super(message);
      this.name = "APIError";
      this.status = status;
      this.code = code;
    }
  }

  const numberFormat = new Intl.NumberFormat("ru-RU");
  const dateFormat = new Intl.DateTimeFormat("ru-RU", {
    day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
  });

  function formatDate(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "Дата не указана" : dateFormat.format(date);
  }

  function formatBytes(bytes) {
    const megabytes = Number(bytes) / (1024 * 1024);
    return megabytes < 1
      ? `${numberFormat.format(Math.max(1, Math.round(Number(bytes) / 1024)))} КБ`
      : `${new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 }).format(megabytes)} МБ`;
  }

  function fruitWord(count) {
    const lastTwo = count % 100;
    if (lastTwo >= 11 && lastTwo <= 14) return "фруктов";
    if (count % 10 === 1) return "фрукт";
    if (count % 10 >= 2 && count % 10 <= 4) return "фрукта";
    return "фруктов";
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function icon(name, fruit = false) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", fruit ? "fruit-icon" : "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", `#icon-${name}`);
    svg.append(use);
    return svg;
  }

  function svgElement(tag, attributes) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  }

  async function errorFromResponse(response) {
    let message = `Не удалось выполнить запрос (${response.status}). Повторите попытку.`;
    let code = "request_failed";
    try {
      const body = await response.json();
      if (typeof body.error?.message === "string") message = body.error.message;
      else if (typeof body.detail === "string") message = body.detail;
      if (typeof body.error?.code === "string") code = body.error.code;
    } catch { /* The server may return a non-JSON error. */ }
    return new APIError(message, response.status, code);
  }

  async function requestJSON(url, options = {}) {
    let response;
    try {
      response = await fetch(url, { ...options, headers: { Accept: "application/json", ...options.headers } });
    } catch {
      throw new APIError("Нет связи с сервером. Проверьте, что приложение запущено, и повторите попытку.");
    }
    if (!response.ok) throw await errorFromResponse(response);
    try { return await response.json(); }
    catch { throw new APIError("Сервер вернул непонятный ответ. Попробуйте обновить страницу."); }
  }

  function showAnalysisError(message) {
    $("analysis-error").textContent = message;
    $("analysis-error").hidden = !message;
  }

  function showToast(message, type = "success") {
    clearTimeout(state.toastTimer);
    $("toast-message").textContent = message;
    $("toast").dataset.type = type;
    $("toast-icon").setAttribute("href", type === "error" ? "#icon-info" : "#icon-check");
    $("toast").hidden = false;
    state.toastTimer = setTimeout(() => { $("toast").hidden = true; }, 5500);
  }

  function renderDemoNotice() {
    const sceneDemo = state.view === "analysis" && state.scene?.mode === "demo";
    $("demo-banner").hidden = state.health?.detector?.mode !== "demo" && !sceneDemo;
  }

  function setView(view) {
    state.view = view === "history" ? "history" : "analysis";
    const isAnalysis = state.view === "analysis";
    $("analysis-view").hidden = !isAnalysis;
    $("history-view").hidden = isAnalysis;
    for (const [name, selected] of [["analysis", isAnalysis], ["history", !isAnalysis]]) {
      const tab = $(`${name}-tab`);
      tab.classList.toggle("is-active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    window.history.replaceState(null, "", `#${state.view}`);
    renderDemoNotice();
    if (isAnalysis) requestAnimationFrame(renderBoxes);
  }

  function syncControls() {
    const busy = Boolean(state.busy);
    $("analyze-button").disabled = busy || !state.file || !state.health?.detector?.ready;
    $("save-button").disabled = busy || !state.scene || Boolean(state.scene.saved);
    $("choose-another").disabled = busy;
    $("file-input").disabled = busy;
    $("drop-zone").setAttribute("aria-disabled", String(busy));
    $("analyze-spinner").hidden = state.busy !== "analyze";
    $("analyze-icon").hidden = state.busy === "analyze";
    $("analyze-label").textContent = state.busy === "analyze" ? "Анализируем…" : "Анализировать фото";
    $("save-label").textContent = state.busy === "save"
      ? "Сохраняем…" : state.scene?.saved ? "Сохранено в истории" : "Сохранить результат";
    $("save-icon-use").setAttribute("href", state.scene?.saved ? "#icon-check" : "#icon-save");
    $("analysis-view").setAttribute("aria-busy", String(busy));
    $("scene-export").hidden = !state.scene?.saved;
    for (const button of document.querySelectorAll("[data-scene-export]")) button.disabled = state.exporting || busy;
    updateSelectionControls();
  }

  function setBusy(kind) {
    state.busy = kind;
    syncControls();
  }

  async function loadHealth() {
    if (state.healthLoading) return;
    state.healthLoading = true;
    $("refresh-health").disabled = true;
    try {
      const health = await requestJSON("/api/health");
      state.health = health;
      const detector = health.detector || {};
      const ready = Boolean(detector.ready);
      $("model-status").dataset.state = detector.mode === "demo" ? "demo" : ready ? "ready" : "unavailable";
      $("model-status-label").textContent = detector.mode === "demo"
        ? "Демонстрационный режим" : ready ? "Модель готова" : "Модель недоступна";
      $("model-notice").hidden = ready;
      $("model-notice-title").textContent = "Детектор пока не подключён";
      $("model-notice-text").textContent = detector.message || "Вы можете выбирать фотографии и просматривать историю. Анализ станет доступен после подключения модели.";
      if (health.limits?.max_upload_bytes) $("upload-limit").textContent = `JPEG или PNG · до ${formatBytes(health.limits.max_upload_bytes)}`;
    } catch (error) {
      state.health = null;
      $("model-status").dataset.state = "error";
      $("model-status-label").textContent = "Нет связи с сервером";
      $("model-notice").hidden = false;
      $("model-notice-title").textContent = "Не удалось подключиться";
      $("model-notice-text").textContent = error.message;
    } finally {
      state.healthLoading = false;
      $("refresh-health").disabled = false;
      renderDemoNotice();
      syncControls();
    }
  }

  function releaseObjectUrl() {
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }

  function clearResults() {
    state.scene = null;
    state.selectedDetection = null;
    $("total-count").textContent = "—";
    $("total-description").textContent = "фруктов на снимке";
    $("analysis-duration").textContent = "Готовы посчитать за вас";
    $("result-state").textContent = state.file ? "Фото добавлено" : "Нет данных";
    delete $("result-state").dataset.state;
    for (const key of Object.keys(FRUITS)) $(`count-${key}`).textContent = "—";
    $("result-hint").textContent = state.file ? "Нажмите «Анализировать фото», чтобы найти фрукты." : "Выберите фотографию, чтобы начать.";
    $("boxes-toggle-wrap").hidden = true;
    $("detection-overlay").replaceChildren();
    $("detection-list").replaceChildren();
    $("detection-list").hidden = true;
    $("objects-empty").hidden = false;
    $("objects-empty").querySelector("p").textContent = "Здесь появятся найденные фрукты и уверенность распознавания.";
    $("objects-count").textContent = "0";
    $("object-list-help").hidden = true;
    renderDemoNotice();
    syncControls();
  }

  function chooseFile() {
    if (state.busy) return;
    $("file-input").click();
  }

  function acceptFile(file) {
    if (!file || state.busy) return;
    const looksSupported = ["image/jpeg", "image/png"].includes(file.type) || /\.(jpe?g|png)$/i.test(file.name);
    if (!looksSupported) {
      showAnalysisError("Поддерживаются только фотографии JPEG и PNG. Выберите другой файл.");
      return;
    }
    const limit = state.health?.limits?.max_upload_bytes || 20 * 1024 * 1024;
    if (file.size > limit) {
      showAnalysisError(`Файл слишком большой. Максимальный размер — ${formatBytes(limit)}.`);
      return;
    }
    if (file.size === 0) {
      showAnalysisError("Этот файл пуст. Выберите другую фотографию.");
      return;
    }
    showAnalysisError("");
    releaseObjectUrl();
    state.file = file;
    clearResults();
    state.objectUrl = URL.createObjectURL(file);
    const version = ++state.imageVersion;
    const image = $("preview-image");
    image.onload = () => {
      if (version !== state.imageVersion) return;
      $("image-meta").textContent = `${image.naturalWidth} × ${image.naturalHeight} · ${formatBytes(file.size)}`;
    };
    image.onerror = () => {
      if (version !== state.imageVersion) return;
      state.file = null;
      releaseObjectUrl();
      $("preview").hidden = true;
      $("drop-zone").hidden = false;
      $("choose-another").hidden = true;
      showAnalysisError("Не удалось открыть изображение. Проверьте файл или выберите другую фотографию.");
      clearResults();
    };
    image.alt = `Фотография: ${file.name}`;
    image.src = state.objectUrl;
    $("image-filename").textContent = file.name;
    $("image-filename").title = file.name;
    $("image-meta").textContent = formatBytes(file.size);
    $("drop-zone").hidden = true;
    $("preview").hidden = false;
    $("choose-another").hidden = false;
    $("boxes-toggle").checked = true;
    setView("analysis");
    syncControls();
  }

  function sceneImageUrl(scene) {
    const url = new URL(scene.image_url, window.location.origin);
    if (url.origin !== window.location.origin || !url.pathname.startsWith("/api/images/")) {
      throw new APIError("Сервер вернул неверную ссылку на изображение.");
    }
    return url.href;
  }

  function renderScene(scene, { fromHistory = false } = {}) {
    const source = sceneImageUrl(scene);
    if (!scene.image?.width || !scene.image?.height || !Array.isArray(scene.detections)) {
      throw new APIError("Сервер вернул неполный результат анализа.");
    }
    state.scene = scene;
    state.selectedDetection = null;
    if (fromHistory) state.file = null;
    releaseObjectUrl();
    ++state.imageVersion;
    const image = $("preview-image");
    image.onload = () => requestAnimationFrame(renderBoxes);
    image.onerror = () => showAnalysisError("Не удалось загрузить сохранённое изображение. Проверьте файлы приложения.");
    image.alt = `Фотография: ${scene.filename}`;
    image.src = source;
    $("image-filename").textContent = scene.filename;
    $("image-filename").title = scene.filename;
    $("image-meta").textContent = `${scene.image.width} × ${scene.image.height} · ${formatDate(scene.created_at)}`;
    $("drop-zone").hidden = true;
    $("preview").hidden = false;
    $("choose-another").hidden = false;
    $("boxes-toggle-wrap").hidden = scene.detections.length === 0;
    $("boxes-toggle").checked = true;
    const count = scene.total_objects ?? scene.detections.length;
    $("total-count").textContent = numberFormat.format(count);
    $("total-description").textContent = `${fruitWord(count)} на снимке`;
    const duration = Number(scene.duration_ms);
    $("analysis-duration").textContent = Number.isFinite(duration)
      ? `Обработка: ${duration >= 1000 ? `${(duration / 1000).toLocaleString("ru-RU", { maximumFractionDigits: 2 })} с` : `${Math.round(duration)} мс`}`
      : "Анализ завершён";
    $("result-state").textContent = scene.mode === "demo" ? "Демонстрация" : scene.saved ? "Сохранено" : "Готово";
    $("result-state").dataset.state = scene.mode === "demo" ? "demo" : "complete";
    for (const key of Object.keys(FRUITS)) $(`count-${key}`).textContent = numberFormat.format(scene.counts?.[key] || 0);
    $("result-hint").textContent = scene.saved
      ? "Результат сохранён. Его можно открыть в истории или скачать."
      : count === 0
        ? "Целевых фруктов не найдено. Этот результат тоже можно сохранить."
        : "Проверьте найденные объекты и сохраните результат в историю.";
    renderDetections();
    renderBoxes();
    renderDemoNotice();
    syncControls();
  }

  function renderDetections() {
    const detections = state.scene?.detections || [];
    const list = $("detection-list");
    list.replaceChildren();
    $("objects-count").textContent = numberFormat.format(detections.length);
    $("objects-empty").hidden = detections.length > 0;
    $("objects-empty").querySelector("p").textContent = "На этом снимке не найдено яблок, бананов, груш или апельсинов.";
    list.hidden = detections.length === 0;
    $("object-list-help").hidden = detections.length === 0;
    detections.forEach((detection, index) => {
      const fruit = FRUITS[detection.class_name];
      if (!fruit) return;
      const item = element("li");
      const button = element("button", "object-button");
      button.type = "button";
      button.dataset.index = String(index);
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", `${fruit.singular}, объект ${index + 1}, уверенность ${Math.round(detection.confidence * 100)} процентов. Выделить рамку.`);
      const tile = element("span", `object-icon fruit-${detection.class_name}`);
      tile.append(icon(detection.class_name, true));
      const name = element("span", "object-label", fruit.singular);
      name.append(element("small", "", `Объект ${index + 1}`));
      const confidence = element("span", "confidence", `${Math.round(detection.confidence * 100)}%`);
      const track = element("span", "confidence-track");
      track.setAttribute("aria-hidden", "true");
      const fill = element("span");
      fill.style.width = `${Math.max(0, Math.min(100, detection.confidence * 100))}%`;
      track.append(fill);
      confidence.append(track);
      button.append(tile, name, confidence);
      button.addEventListener("click", () => {
        state.selectedDetection = state.selectedDetection === index ? null : index;
        $("boxes-toggle").checked = true;
        for (const row of list.querySelectorAll("button")) row.setAttribute("aria-pressed", String(Number(row.dataset.index) === state.selectedDetection));
        renderBoxes();
      });
      item.append(button);
      list.append(item);
    });
  }

  function renderBoxes() {
    const overlay = $("detection-overlay");
    overlay.replaceChildren();
    const scene = state.scene;
    if (!scene || !$("boxes-toggle").checked || $("preview").hidden) return;
    const { width, height } = scene.image;
    overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
    overlay.setAttribute("preserveAspectRatio", "none");
    const displayedWidth = $("image-frame").getBoundingClientRect().width;
    const scale = width / Math.max(displayedWidth, 100);
    const fontSize = 12 * scale;
    const labelHeight = 23 * scale;
    scene.detections.forEach((detection, index) => {
      const fruit = FRUITS[detection.class_name];
      if (!fruit) return;
      const [x1, y1, x2, y2] = detection.bbox_xyxy;
      const group = svgElement("g", { class: `detection-box${state.selectedDetection !== null && state.selectedDetection !== index ? " is-muted" : ""}` });
      const border = { x: x1, y: y1, width: x2 - x1, height: y2 - y1, rx: 3 * scale, fill: "none", "vector-effect": "non-scaling-stroke" };
      group.append(svgElement("rect", { ...border, stroke: "#fff", "stroke-width": "4", "stroke-opacity": ".8" }));
      group.append(svgElement("rect", { ...border, stroke: fruit.color, "stroke-width": state.selectedDetection === index ? "3" : "2" }));
      const label = `${index + 1}. ${fruit.singular} ${Math.round(detection.confidence * 100)}%`;
      const labelWidth = Math.min(width, (label.length * 7.1 + 16) * scale);
      const labelX = Math.max(0, Math.min(x1, width - labelWidth));
      const labelY = Math.max(0, Math.min(y1 >= labelHeight ? y1 - labelHeight : y1, height - labelHeight));
      group.append(svgElement("rect", { x: labelX, y: labelY, width: labelWidth, height: labelHeight, rx: 3 * scale, fill: fruit.color }));
      const text = svgElement("text", { x: labelX + 7 * scale, y: labelY + labelHeight / 2, fill: "#fff", "font-family": "Segoe UI, Arial, sans-serif", "font-size": fontSize, "font-weight": "600", "dominant-baseline": "central" });
      text.textContent = label;
      group.append(text);
      overlay.append(group);
    });
  }

  async function analyze() {
    if (!state.file || !state.health?.detector?.ready || state.busy) return;
    showAnalysisError("");
    setBusy("analyze");
    $("result-state").textContent = "Обработка…";
    $("result-state").dataset.state = "busy";
    try {
      const form = new FormData();
      form.append("file", state.file);
      const scene = await requestJSON("/api/analyze", { method: "POST", body: form });
      renderScene(scene);
    } catch (error) {
      showAnalysisError(error.message);
      $("result-state").textContent = "Не удалось";
      delete $("result-state").dataset.state;
      if (error.status === 503) void loadHealth();
    } finally { setBusy(null); }
  }

  async function saveScene() {
    if (!state.scene || state.scene.saved || state.busy) return;
    showAnalysisError("");
    setBusy("save");
    try {
      const scene = await requestJSON("/api/scenes", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ analysis_id: state.scene.id }),
      });
      renderScene(scene);
      showToast("Результат сохранён в истории");
      state.historyOffset = 0;
      void loadHistory({ quiet: true });
    } catch (error) { showAnalysisError(error.message); }
    finally { setBusy(null); }
  }

  async function openScene(id) {
    if (state.busy) { showToast("Дождитесь завершения текущей операции", "error"); return; }
    setBusy("open");
    $("history-error").hidden = true;
    try {
      const scene = await requestJSON(`/api/scenes/${encodeURIComponent(id)}`);
      showAnalysisError("");
      renderScene(scene, { fromHistory: true });
      setView("analysis");
      window.scrollTo({ top: 0, behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
    } catch (error) {
      $("history-error").textContent = error.message;
      $("history-error").hidden = false;
    } finally { setBusy(null); }
  }

  function historyCard(scene) {
    const card = element("article", "history-card");
    const label = element("label", "history-checkbox");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.selectedScenes.has(scene.id);
    checkbox.dataset.sceneId = scene.id;
    checkbox.setAttribute("aria-label", `Выбрать снимок ${scene.filename} для экспорта`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) state.selectedScenes.add(scene.id);
      else state.selectedScenes.delete(scene.id);
      updateSelectionControls();
    });
    label.append(checkbox);
    const photo = element("button", "history-photo");
    photo.type = "button";
    photo.setAttribute("aria-label", `Открыть снимок ${scene.filename}`);
    const image = element("img");
    image.src = sceneImageUrl(scene);
    image.alt = "";
    image.loading = "lazy";
    image.decoding = "async";
    photo.append(image, element("span", "history-photo-open", "Открыть результат"));
    photo.addEventListener("click", () => void openScene(scene.id));
    const body = element("div", "history-card-body");
    const name = element("h2", "history-filename", scene.filename);
    name.title = scene.filename;
    const meta = element("div", "history-card-meta");
    const time = element("time", "", formatDate(scene.saved_at || scene.created_at));
    time.dateTime = scene.saved_at || scene.created_at;
    const total = scene.total_objects ?? scene.detections?.length ?? 0;
    meta.append(time, element("span", "history-total", `${numberFormat.format(total)} ${fruitWord(total)}`));
    const counts = element("div", "history-fruits");
    for (const [key, fruit] of Object.entries(FRUITS)) {
      const count = scene.counts?.[key] || 0;
      if (!count) continue;
      const chip = element("span", `history-fruit fruit-${key}`);
      chip.title = `${fruit.plural}: ${count}`;
      chip.setAttribute("aria-label", chip.title);
      chip.append(icon(key, true), document.createTextNode(numberFormat.format(count)));
      counts.append(chip);
    }
    if (!counts.childElementCount) counts.append(element("span", "history-zero", "Без целевых объектов"));
    body.append(name, meta, counts);
    card.append(label, photo, body);
    if (scene.mode === "demo") card.append(element("span", "history-demo", "Демонстрация"));
    return card;
  }

  function renderHistory() {
    $("history-grid").replaceChildren(...state.historyItems.map(historyCard));
    $("history-nav-count").textContent = numberFormat.format(state.historyTotal);
    $("history-toolbar").hidden = state.historyTotal === 0;
    $("history-empty").hidden = state.historyTotal > 0;
    $("history-pagination").hidden = state.historyTotal <= state.historyLimit;
    const first = state.historyOffset + 1;
    const last = Math.min(state.historyOffset + state.historyItems.length, state.historyTotal);
    $("history-range").textContent = `Показано ${numberFormat.format(first)}–${numberFormat.format(last)} из ${numberFormat.format(state.historyTotal)}`;
    updateSelectionControls();
  }

  function updateSelectionControls() {
    const selected = state.selectedScenes.size;
    const allOnPage = state.historyItems.length > 0 && state.historyItems.every((scene) => state.selectedScenes.has(scene.id));
    const someOnPage = state.historyItems.some((scene) => state.selectedScenes.has(scene.id));
    $("select-all").checked = allOnPage;
    $("select-all").indeterminate = someOnPage && !allOnPage;
    $("select-all").disabled = state.historyLoading;
    $("selection-count").textContent = selected ? `Выбрано: ${numberFormat.format(selected)}` : "Вся история";
    $("clear-selection").hidden = selected === 0;
    for (const format of ["json", "csv"]) {
      const button = $(`export-${format}`);
      button.disabled = state.exporting || state.historyLoading || state.historyTotal === 0;
      button.setAttribute("aria-label", `Скачать ${selected ? `выбранные записи (${selected})` : "всю историю"} в ${format.toUpperCase()}`);
    }
    $("previous-page").disabled = state.historyLoading || state.historyOffset === 0;
    $("next-page").disabled = state.historyLoading || state.historyOffset + state.historyLimit >= state.historyTotal;
    $("refresh-history").disabled = state.historyLoading;
  }

  async function loadHistory({ quiet = false } = {}) {
    const requestId = ++state.historyRequest;
    state.historyLoading = true;
    $("history-error").hidden = true;
    if (!quiet) {
      $("history-loading").hidden = false;
      $("history-empty").hidden = true;
    }
    updateSelectionControls();
    try {
      const response = await requestJSON(`/api/scenes?limit=${state.historyLimit}&offset=${state.historyOffset}`);
      if (requestId !== state.historyRequest) return;
      if (!Array.isArray(response.items) || !Number.isFinite(response.total)) throw new APIError("Не удалось прочитать историю. Попробуйте обновить её.");
      state.historyItems = response.items;
      state.historyTotal = response.total;
      renderHistory();
    } catch (error) {
      if (requestId !== state.historyRequest) return;
      $("history-error").textContent = error.message;
      $("history-error").hidden = false;
      $("history-empty").hidden = true;
    } finally {
      if (requestId === state.historyRequest) {
        state.historyLoading = false;
        $("history-loading").hidden = true;
        updateSelectionControls();
      }
    }
  }

  async function downloadExport(format, ids = []) {
    if (state.exporting) return;
    state.exporting = true;
    syncControls();
    try {
      const parameters = new URLSearchParams({ format });
      if (ids.length) parameters.set("ids", ids.join(","));
      let response;
      try { response = await fetch(`/api/export?${parameters}`, { headers: { Accept: format === "json" ? "application/json" : "text/csv" } }); }
      catch { throw new APIError("Не удалось скачать файл. Проверьте соединение и повторите попытку."); }
      if (!response.ok) throw await errorFromResponse(response);
      const blob = await response.blob();
      const disposition = response.headers.get("Content-Disposition") || "";
      const encodedName = disposition.match(/filename\*=UTF-8''([^;]+)/i);
      const plainName = disposition.match(/filename="?([^";]+)"?/i);
      let filename = `goldsin-${ids.length ? "selected" : "history"}.${format}`;
      try {
        if (encodedName) filename = decodeURIComponent(encodedName[1]);
        else if (plainName) filename = plainName[1];
      } catch { /* Keep the fallback filename when the header is malformed. */ }
      filename = filename.split(/[\\/]/).pop() || `goldsin-history.${format}`;
      const url = URL.createObjectURL(blob);
      const anchor = element("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(`Файл ${format.toUpperCase()} подготовлен`);
    } catch (error) { showToast(error.message, "error"); }
    finally { state.exporting = false; syncControls(); }
  }

  $("analysis-tab").addEventListener("click", () => setView("analysis"));
  $("history-tab").addEventListener("click", () => { setView("history"); void loadHistory(); });
  $("history-start").addEventListener("click", () => { setView("analysis"); chooseFile(); });
  $("choose-another").addEventListener("click", chooseFile);
  $("drop-zone").addEventListener("click", chooseFile);
  $("drop-zone").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); chooseFile(); }
  });
  $("file-input").addEventListener("change", (event) => {
    acceptFile(event.target.files?.[0]);
    event.target.value = "";
  });
  $("drop-zone").addEventListener("dragenter", (event) => {
    event.preventDefault();
    state.dragDepth++;
    if (!state.busy) $("drop-zone").classList.add("is-dragging");
  });
  $("drop-zone").addEventListener("dragleave", () => {
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (!state.dragDepth) $("drop-zone").classList.remove("is-dragging");
  });
  $("drop-zone").addEventListener("dragover", (event) => event.preventDefault());
  $("drop-zone").addEventListener("drop", (event) => {
    event.preventDefault();
    state.dragDepth = 0;
    $("drop-zone").classList.remove("is-dragging");
    const files = event.dataTransfer?.files;
    if (files?.length > 1) { showAnalysisError("Добавьте одну фотографию за раз."); return; }
    acceptFile(files?.[0]);
  });
  for (const name of ["dragover", "drop"]) window.addEventListener(name, (event) => {
    if (Array.from(event.dataTransfer?.types || []).includes("Files")) event.preventDefault();
  });
  $("analyze-button").addEventListener("click", () => void analyze());
  $("save-button").addEventListener("click", () => void saveScene());
  $("boxes-toggle").addEventListener("change", renderBoxes);
  $("refresh-health").addEventListener("click", () => void loadHealth());
  $("refresh-history").addEventListener("click", () => void loadHistory());
  $("select-all").addEventListener("change", (event) => {
    for (const scene of state.historyItems) {
      if (event.target.checked) state.selectedScenes.add(scene.id);
      else state.selectedScenes.delete(scene.id);
    }
    for (const checkbox of $("history-grid").querySelectorAll("input[type=checkbox]")) checkbox.checked = state.selectedScenes.has(checkbox.dataset.sceneId);
    updateSelectionControls();
  });
  $("clear-selection").addEventListener("click", () => {
    state.selectedScenes.clear();
    for (const checkbox of $("history-grid").querySelectorAll("input[type=checkbox]")) checkbox.checked = false;
    updateSelectionControls();
  });
  $("export-json").addEventListener("click", () => void downloadExport("json", [...state.selectedScenes]));
  $("export-csv").addEventListener("click", () => void downloadExport("csv", [...state.selectedScenes]));
  for (const button of document.querySelectorAll("[data-scene-export]")) button.addEventListener("click", () => {
    if (state.scene?.saved) void downloadExport(button.dataset.sceneExport, [state.scene.id]);
  });
  $("previous-page").addEventListener("click", () => {
    if (state.historyLoading) return;
    state.historyOffset = Math.max(0, state.historyOffset - state.historyLimit);
    void loadHistory();
  });
  $("next-page").addEventListener("click", () => {
    if (state.historyLoading) return;
    state.historyOffset += state.historyLimit;
    void loadHistory();
  });
  $("close-toast").addEventListener("click", () => { $("toast").hidden = true; clearTimeout(state.toastTimer); });
  document.querySelector(".main-navigation").addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const view = event.key === "Home" ? "analysis" : event.key === "End" ? "history" : state.view === "analysis" ? "history" : "analysis";
    setView(view);
    $(`${view}-tab`).focus();
    if (view === "history") void loadHistory();
  });
  window.addEventListener("hashchange", () => setView(window.location.hash === "#history" ? "history" : "analysis"));
  window.addEventListener("beforeunload", releaseObjectUrl);
  new ResizeObserver(() => requestAnimationFrame(renderBoxes)).observe($("image-frame"));
  setView(window.location.hash === "#history" ? "history" : "analysis");
  void loadHealth();
  void loadHistory();
})();
