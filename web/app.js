const API_BASE = "http://127.0.0.1:8000";

const themeToggle = document.getElementById("themeToggle");
const waveCanvas = document.getElementById("waveCanvas");
const recordPulse = document.getElementById("recordPulse");
const recordButton = document.getElementById("recordButton");
const recordStatus = document.getElementById("recordStatus");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const fileResults = document.getElementById("fileResults");
const resultContent = document.getElementById("resultContent");
const backendStatus = document.getElementById("backendStatus");
const profilesList = document.getElementById("profilesList");
const refreshProfilesBtn = document.getElementById("refreshProfiles");
const renameProfileBtn = document.getElementById("renameProfile");
const deleteProfileBtn = document.getElementById("deleteProfile");
const mergeProfilesBtn = document.getElementById("mergeProfiles");
const waveformStatic = document.getElementById("waveformStatic");
const spectrogramStatic = document.getElementById("spectrogramStatic");

let mediaRecorder = null;
let audioChunks = [];
let audioContext = null;
let analyser = null;
let animationId = null;
let selectedProfileIds = [];
const tabButtons = document.querySelectorAll(".tab-button");
const tabPanes = document.querySelectorAll(".tab-pane");

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("vp-theme", theme);
}

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  setTheme(current === "dark" ? "light" : "dark");
});

const savedTheme = localStorage.getItem("vp-theme");
if (savedTheme === "light" || savedTheme === "dark") {
  setTheme(savedTheme);
}

async function checkBackend() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error();
    backendStatus.textContent = "Backend: online";
    backendStatus.classList.remove("status-offline");
    backendStatus.classList.add("status-online");
  } catch {
    backendStatus.textContent = "Backend: offline";
    backendStatus.classList.remove("status-online");
    backendStatus.classList.add("status-offline");
  }
}

checkBackend();
setInterval(checkBackend, 8000);

async function fetchProfiles() {
  try {
    const res = await fetch(`${API_BASE}/api/profiles`);
    if (!res.ok) throw new Error("Ошибка загрузки профилей");
    const data = await res.json();
    renderProfiles(data.profiles || []);
  } catch (e) {
    profilesList.innerHTML = `<div class="muted">Не удалось загрузить профили: ${e}</div>`;
  }
}

function renderProfiles(profiles) {
  if (!profiles.length) {
    profilesList.innerHTML = `<div class="muted">Пока нет сохранённых профилей.</div>`;
    return;
  }
  profilesList.innerHTML = "";
  selectedProfileIds = [];
  profiles.forEach((p) => {
    const row = document.createElement("div");
    row.className = "profile-row";
    row.dataset.id = p.id;
    row.innerHTML = `
      <div class="profile-name">${p.name}</div>
      <div class="profile-meta">
        <span>${p.sample_count} сэмпл(ов)</span>
        <span>id: ${String(p.id).slice(0, 8)}…</span>
      </div>
    `;
    row.addEventListener("click", () => toggleProfileSelection(p.id, row));
    profilesList.appendChild(row);
  });
}

refreshProfilesBtn.addEventListener("click", fetchProfiles);
fetchProfiles();

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    tabButtons.forEach((b) => b.classList.toggle("active", b === btn));
    tabPanes.forEach((pane) =>
      pane.classList.toggle("active", pane.id === `tab-${tab}`)
    );
  });
});

function toggleProfileSelection(id, rowEl) {
  if (selectedProfileIds.includes(id)) {
    selectedProfileIds = selectedProfileIds.filter((x) => x !== id);
    rowEl.classList.remove("selected");
  } else {
    selectedProfileIds.push(id);
    rowEl.classList.add("selected");
  }

  if (selectedProfileIds.length === 1) {
    loadProfileDetails(selectedProfileIds[0]);
  }
}

renameProfileBtn.addEventListener("click", async () => {
  if (selectedProfileIds.length !== 1) {
    alert("Выберите один профиль для переименования.");
    return;
  }
  const id = selectedProfileIds[0];
  const currentRow = [...profilesList.children].find(
    (el) => el.dataset.id === id
  );
  const currentName =
    currentRow?.querySelector(".profile-name")?.textContent || "";
  const newName = prompt("Новое имя профиля:", currentName);
  if (!newName || !newName.trim()) return;

  try {
    const res = await fetch(
      `${API_BASE}/api/profiles/${encodeURIComponent(
        id
      )}?new_name=${encodeURIComponent(newName.trim())}`,
      { method: "PUT" }
    );
    if (!res.ok) throw new Error(await res.text());
    await fetchProfiles();
  } catch (e) {
    alert(`Ошибка переименования: ${e}`);
  }
});

deleteProfileBtn.addEventListener("click", async () => {
  if (selectedProfileIds.length !== 1) {
    alert("Выберите один профиль для удаления.");
    return;
  }
  const id = selectedProfileIds[0];
  const confirmDelete = confirm("Удалить выбранный профиль? Это необратимо.");
  if (!confirmDelete) return;

  try {
    const res = await fetch(
      `${API_BASE}/api/profiles/${encodeURIComponent(id)}`,
      { method: "DELETE" }
    );
    if (!res.ok) throw new Error(await res.text());
    await fetchProfiles();
  } catch (e) {
    alert(`Ошибка удаления: ${e}`);
  }
});

mergeProfilesBtn.addEventListener("click", async () => {
  if (selectedProfileIds.length !== 2) {
    alert("Выберите ровно два профиля для объединения.");
    return;
  }
  const [sourceId, targetId] = selectedProfileIds;
   const newName = prompt(
    "Введите итоговое имя профиля (оставьте пустым, чтобы сохранить имя второго):",
    ""
  ) || "";
  const confirmMerge = confirm(
    "Объединить первый выбранный профиль во второй? Первый будет удалён."
  );
  if (!confirmMerge) return;

  try {
    const params = new URLSearchParams({
      source_id: sourceId,
      target_id: targetId,
    });
    if (newName.trim()) {
      params.append("new_name", newName.trim());
    }
    const url = `${API_BASE}/api/profiles/merge?${params.toString()}`;
    const res = await fetch(url, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    await fetchProfiles();
  } catch (e) {
    alert(`Ошибка объединения: ${e}`);
  }
});

async function loadProfileDetails(id) {
  const metaEl = document.getElementById("profileMeta");
  const samplesEl = document.getElementById("profileSamples");
  metaEl.textContent = "Загрузка профиля…";
  samplesEl.textContent = "Загрузка аудиозаписей…";

  try {
    const [detailsRes, samplesRes] = await Promise.all([
      fetch(`${API_BASE}/api/profiles/${encodeURIComponent(id)}/details`),
      fetch(`${API_BASE}/api/profiles/${encodeURIComponent(id)}/samples`),
    ]);
    if (!detailsRes.ok) throw new Error(await detailsRes.text());
    if (!samplesRes.ok) throw new Error(await samplesRes.text());
    const details = await detailsRes.json();
    const samplesData = await samplesRes.json();

    metaEl.innerHTML = `
      <div><strong>${details.name}</strong></div>
      <div class="muted" style="margin-top:4px;">ID: ${details.id}</div>
      <div class="muted" style="margin-top:4px;">
        Создан: ${details.created_at || "—"}<br/>
        Последний раз: ${details.last_seen || "—"}<br/>
        Сэмплов: ${details.sample_count}
      </div>
    `;

    const samples = samplesData.samples || [];
    if (!samples.length) {
      samplesEl.textContent = "Для этого профиля ещё нет сохранённых записей.";
    } else {
      samplesEl.innerHTML = "";
      samples.forEach((s) => {
        const row = document.createElement("div");
        row.className = "sample-row";
        row.innerHTML = `
          <div class="sample-main">
            <span>${s.created_at}</span>
            <span class="sample-meta">
              Длительность: ${s.duration?.toFixed
                ? s.duration.toFixed(2)
                : s.duration} c · источник: ${s.source}
            </span>
            <audio class="sample-audio" controls src="${s.url}"></audio>
          </div>
          <a class="sample-link" href="${s.url}" download>
            Скачать
          </a>
        `;
        samplesEl.appendChild(row);
      });
    }
  } catch (e) {
    metaEl.textContent = `Ошибка загрузки профиля: ${e}`;
    samplesEl.textContent = "";
  }
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const files = e.dataTransfer.files;
  if (files && files.length) {
    handleFiles(files);
  }
});

fileInput.addEventListener("change", (e) => {
  const files = e.target.files;
  if (files && files.length) {
    handleFiles(files);
  }
});

async function handleFiles(files) {
  if (!files.length) return;
  fileResults.innerHTML = "";
  if (files.length === 1) {
    await identifySingle(files[0]);
  } else {
    await identifyBatch(files);
  }
}

async function identifySingle(file) {
  const row = document.createElement("div");
  row.className = "file-result-row";
  row.innerHTML = `
    <span class="file-result-name">${file.name}</span>
    <span class="file-result-badge">…</span>
  `;
  fileResults.appendChild(row);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/api/identify/file`, {
      method: "POST",
      body: formData,
    });
    const contentType = res.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      const text = await res.text();
      throw new Error(`Сервер вернул не-JSON ответ: ${text.slice(0, 200)}`);
    }
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || JSON.stringify(data));
    }
    updateResultView(data);
    updateFileBadge(row, data);
  } catch (e) {
    row.querySelector(".file-result-badge").textContent = "Ошибка";
    row
      .querySelector(".file-result-badge")
      .classList.add("error", "file-result-badge");
    resultContent.textContent = `Ошибка идентификации: ${e}`;
  }
}

async function identifyBatch(files) {
  Array.from(files).forEach((f) => {
    const row = document.createElement("div");
    row.className = "file-result-row";
    row.dataset.filename = f.name;
    row.innerHTML = `
      <span class="file-result-name">${f.name}</span>
      <span class="file-result-badge">…</span>
    `;
    fileResults.appendChild(row);
  });

  const formData = new FormData();
  Array.from(files).forEach((file) => formData.append("files", file));

  try {
    const res = await fetch(`${API_BASE}/api/identify/batch`, {
      method: "POST",
      body: formData,
    });
    const contentType = res.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      const text = await res.text();
      throw new Error(`Сервер вернул не-JSON ответ: ${text.slice(0, 200)}`);
    }
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || JSON.stringify(data));
    }
    (data.results || []).forEach((r) => {
      const row = Array.from(fileResults.children).find(
        (el) => el.dataset.filename === r.file
      );
      if (row) updateFileBadge(row, r);
    });
    if (data.results && data.results[0]) {
      updateResultView(data.results[0]);
    }
  } catch (e) {
    resultContent.textContent = `Ошибка batch-запроса: ${e}`;
  }
}

function updateFileBadge(row, result) {
  const badge = row.querySelector(".file-result-badge");
  badge.className = "file-result-badge";
  const status = result.status;
  switch (status) {
    case "known":
      badge.textContent = "Известный";
      badge.classList.add("known");
      break;
    case "new":
      badge.textContent = "Новый";
      badge.classList.add("new");
      break;
    case "uncertain":
      badge.textContent = "Неуверенно";
      badge.classList.add("uncertain");
      break;
    default:
      badge.textContent = "Ошибка";
      badge.classList.add("error");
  }
}

function updateResultView(data) {
  if (!data || !data.status) {
    resultContent.textContent = "Нет данных.";
    return;
  }
  const status = data.status;
  const score = data.score != null ? Number(data.score).toFixed(2) : "—";
  let tagClass = "";
  let label = "";
  if (status === "known") {
    tagClass = "known";
    label = "Известный спикер";
  } else if (status === "new") {
    tagClass = "new";
    label = "Новый спикер";
  } else if (status === "uncertain") {
    tagClass = "uncertain";
    label = "Неуверенный результат";
  } else {
    tagClass = "error";
    label = "Ошибка";
  }

  resultContent.innerHTML = `
    <div class="result-tag ${tagClass}">
      <span>${label}</span>
      <span class="result-score">score: ${score}</span>
    </div>
    <div class="result-main">
      <div class="result-name">
        ${data.name || data.best_guess || "—"}
      </div>
      ${
        data.msg
          ? `<div class="muted" style="margin-top:4px;">${data.msg}</div>`
          : ""
      }
    </div>
  `;

  updateVisualizations(data);
}

recordButton.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
  } else {
    await startRecording();
  }
});

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) {
        audioChunks.push(e.data);
      }
    };

    mediaRecorder.onstop = async () => {
      const blob = new Blob(audioChunks, { type: "audio/webm" });
      await sendRecordedAudio(blob);
      stopVisualizer();
      stream.getTracks().forEach((t) => t.stop());
    };

    mediaRecorder.start();
    recordPulse.classList.add("active");
    recordButton.querySelector(".btn-label").textContent = "Остановить запись";
    recordStatus.textContent = "Идёт запись…";
    startVisualizer(stream);
  } catch (e) {
    recordStatus.textContent = `Ошибка доступа к микрофону: ${e}`;
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    recordPulse.classList.remove("active");
    recordButton.querySelector(".btn-label").textContent = "Начать запись";
    recordStatus.textContent = "Обработка…";
  }
}

async function sendRecordedAudio(blob) {
  const file = new File([blob], "mic-record.webm", { type: blob.type });
  await identifySingle(file);
  recordStatus.textContent = "Микрофон выключен";
}

function startVisualizer(stream) {
  const ctx = waveCanvas.getContext("2d");
  const { width, height } = waveCanvas.getBoundingClientRect();
  waveCanvas.width = width * window.devicePixelRatio;
  waveCanvas.height = height * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);

  audioContext = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioContext.createMediaStreamSource(stream);
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);

  const dataArray = new Uint8Array(analyser.frequencyBinCount);

  function draw() {
    animationId = requestAnimationFrame(draw);
    analyser.getByteTimeDomainData(dataArray);

    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 2;
    const gradient = ctx.createLinearGradient(0, 0, width, height);
    gradient.addColorStop(0, "#4c8dff");
    gradient.addColorStop(1, "#3ecf8e");
    ctx.strokeStyle = gradient;
    ctx.beginPath();

    const sliceWidth = width / dataArray.length;
    let x = 0;
    for (let i = 0; i < dataArray.length; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * height) / 2;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }
    ctx.stroke();
  }

  draw();
}

function stopVisualizer() {
  if (animationId) cancelAnimationFrame(animationId);
  animationId = null;
  if (audioContext) audioContext.close();
  audioContext = null;
}

function initStaticCanvases() {
  [waveformStatic, spectrogramStatic].forEach((canvas) => {
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas.getBoundingClientRect();
    canvas.width = width * window.devicePixelRatio;
    canvas.height = height * window.devicePixelRatio;
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    ctx.clearRect(0, 0, width, height);
  });
}

function updateVisualizations(data) {
  if (data.waveform && waveformStatic) {
    const samples = data.waveform.samples || [];
    const ctx = waveformStatic.getContext("2d");
    const { width, height } = waveformStatic.getBoundingClientRect();
    const w = width;
    const h = height;
    ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (samples.length > 1) {
      ctx.lineWidth = 2;
      const gradient = ctx.createLinearGradient(0, 0, w, h);
      gradient.addColorStop(0, "#4c8dff");
      gradient.addColorStop(1, "#3ecf8e");
      ctx.strokeStyle = gradient;
      ctx.beginPath();
      const step = w / (samples.length - 1);
      let x = 0;
      for (let i = 0; i < samples.length; i++) {
        const v = samples[i];
        const y = h / 2 - (v * h) / 2;
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        x += step;
      }
      ctx.stroke();
    }
  }

  if (data.spectrogram && data.spectrogram.image && spectrogramStatic) {
    const img = new Image();
    img.onload = () => {
      const ctx = spectrogramStatic.getContext("2d");
      const { width, height } = spectrogramStatic.getBoundingClientRect();
      const w = width;
      const h = height;
      ctx.setTransform(
        window.devicePixelRatio,
        0,
        0,
        window.devicePixelRatio,
        0,
        0
      );
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
    };
    img.src = data.spectrogram.image;
  }
}

window.addEventListener("load", initStaticCanvases);

