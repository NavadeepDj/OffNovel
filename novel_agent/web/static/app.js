import {
  deleteOfflineNovel,
  getChaptersForNovel,
  listOfflineNovels,
  loadReaderSettings,
  saveNovelAndChapters,
  saveReaderSettings,
} from "/static/db.js";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

const el = (id) => document.getElementById(id);

let mediaRecorder = null;
let audioChunks = [];
let readerSettings = null;
let currentNovelSlug = null;
let currentNovelTitle = "";
let currentChapters = [];
let currentIndex = 0;

function showTab(tab) {
  const isHome = tab === "home";
  el("home-view").classList.toggle("hidden", !isHome);
  el("reader-view").classList.toggle("hidden", isHome);
  el("tab-home").classList.toggle("primary", isHome);
  el("tab-reader").classList.toggle("primary", !isHome);
}

function setStatus(text) {
  el("status-box").textContent = text;
}

function renderChoices(choices) {
  const box = el("choices-box");
  box.innerHTML = "";
  for (const choice of choices || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "primary";
    btn.textContent = choice.label;
    btn.addEventListener("click", () => sendTextCommand(choice.value));
    box.appendChild(btn);
  }
}

async function readNdjsonStream(response) {
  if (response.status === 401) {
    el("auth-view").classList.remove("hidden");
    setStatus("Please unlock with your passcode first.");
    return;
  }
  if (!response.ok || !response.body) {
    setStatus(`Request failed (${response.status}).`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) continue;
      const evt = JSON.parse(line);
      if (evt.type === "status") {
        setStatus(evt.text);
      } else if (evt.type === "error") {
        setStatus(`Error: ${evt.message}${formatUsage(evt.usage)}`);
      } else if (evt.type === "result") {
        const providerTag = evt.provider ? ` (${evt.provider})` : "";
        setStatus(`${evt.reply}${providerTag}${formatUsage(evt.usage)}`);
        renderChoices(evt.choices);
        if (evt.novel && evt.chapters && evt.chapters.length > 0) {
          await saveNovelAndChapters(evt.novel, evt.chapters);
          await refreshOfflineShelf();
          await openNovelInReader(evt.novel.slug, evt.novel.title, evt.chapters[0].number);
        }
      }
    }
  }
}

function formatUsage(usage) {
  if (!usage) return "";
  const count = usage.known_tokens.toLocaleString();
  if (usage.unknown_calls === 0) return ` · AI usage: ${count} tokens`;
  const unreported = `${usage.unknown_calls} unreported call(s)`;
  const known = usage.calls.some((call) => call.total_tokens !== null);
  return known ? ` · AI usage: ${count} reported tokens, ${unreported}` : ` · AI usage: ${unreported}`;
}

async function sendTextCommand(text) {
  if (!navigator.onLine) {
    setStatus("You are offline — voice/text downloads need internet, but your Offline Library is ready below!");
    return;
  }
  renderChoices([]);
  setStatus("Sending...");
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    await readNdjsonStream(resp);
  } catch (err) {
    setStatus(`Network error: ${err?.message || "Unable to reach server. Your Offline Library is still available below."}`);
  }
}

async function sendVoiceBlob(blob, mimeType, recordingSeconds) {
  if (!navigator.onLine) {
    setStatus("You are offline — open a saved novel from your Offline Library below.");
    return;
  }
  renderChoices([]);
  setStatus("Uploading voice command...");
  try {
    const form = new FormData();
    const ext = mimeType.includes("mp4") ? "mp4" : "webm";
    form.append("audio", blob, `voice.${ext}`);
    form.append("recording_seconds", String(recordingSeconds));
    const resp = await fetch("/api/voice", { method: "POST", body: form });
    await readNdjsonStream(resp);
  } catch (err) {
    setStatus(`Network error: ${err?.message || "Unable to upload voice command. Your Offline Library is still available below."}`);
  }
}

async function toggleRecording() {
  const micBtn = el("mic-btn");
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    micBtn.classList.remove("recording");
    el("mic-hint").textContent = "Uploading voice command...";
    return;
  }

  if (!navigator.onLine) {
    setStatus("You are offline — voice downloads require internet.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4";
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream, { mimeType });
    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };
    const recordingStarted = performance.now();
    mediaRecorder.onstop = async () => {
      const recordingSeconds = (performance.now() - recordingStarted) / 1000;
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(audioChunks, { type: mimeType });
      el("mic-hint").textContent = 'Tap to speak (e.g. "Download next 10 chapters")';
      await sendVoiceBlob(blob, mimeType, recordingSeconds);
    };
    mediaRecorder.start();
    micBtn.classList.add("recording");
    el("mic-hint").textContent = "Recording... tap again to send";
  } catch (err) {
    setStatus(`Microphone unavailable: ${err.message}`);
  }
}

async function refreshOfflineShelf() {
  const shelf = el("offline-shelf");
  const novels = await listOfflineNovels();
  if (!novels.length) {
    shelf.innerHTML = '<p class="novel-meta">No offline chapters saved yet. Tap the mic before lunch to download some!</p>';
    return;
  }
  shelf.innerHTML = "";
  for (const novel of novels) {
    const row = document.createElement("div");
    row.className = "novel-item";

    const info = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = novel.title;
    const meta = document.createElement("div");
    meta.className = "novel-meta";
    meta.textContent = `${novel.chapterCount} chapters offline (Ch. ${novel.minChapter}–${novel.maxChapter})`;
    info.append(title, meta);

    const actions = document.createElement("div");
    actions.style.display = "flex";
    actions.style.gap = "0.5rem";

    const readBtn = document.createElement("button");
    readBtn.className = "primary";
    readBtn.type = "button";
    readBtn.textContent = "Read";
    readBtn.addEventListener("click", () => openNovelInReader(novel.slug, novel.title));

    const delBtn = document.createElement("button");
    delBtn.className = "danger";
    delBtn.type = "button";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      await deleteOfflineNovel(novel.slug);
      if (readerSettings?.positions && novel.slug in readerSettings.positions) {
        delete readerSettings.positions[novel.slug];
        await saveReaderSettings(readerSettings).catch(() => {});
      }
      if (currentNovelSlug === novel.slug) {
        currentNovelSlug = null;
        currentNovelTitle = "";
        currentChapters = [];
        currentIndex = 0;
        el("reader-novel-title").textContent = "";
        el("reader-chapter-title").textContent = "";
        el("reader-body").innerHTML = "";
        el("chapter-select").innerHTML = "";
      }
      await refreshOfflineShelf();
    });

    actions.append(readBtn, delBtn);
    row.append(info, actions);
    shelf.appendChild(row);
  }
}

function applyReaderSettings() {
  document.body.className = `theme-${readerSettings.theme}`;
  const body = el("reader-body");
  body.style.fontSize = `${readerSettings.fontSize}px`;
  body.style.lineHeight = String(readerSettings.lineHeight);
  body.classList.toggle("font-serif", readerSettings.fontFamily === "serif");
  document.querySelectorAll("[data-theme]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.theme === readerSettings.theme);
  });
}

async function openNovelInReader(slug, title, preferredChapter = null) {
  currentNovelSlug = slug;
  currentNovelTitle = title;
  currentChapters = await getChaptersForNovel(slug);
  if (!currentChapters.length) return;

  const savedPos = readerSettings.positions?.[slug];
  const targetChapter = preferredChapter ?? savedPos?.chapter ?? currentChapters[0].number;
  const idx = currentChapters.findIndex((c) => c.number === targetChapter);
  currentIndex = idx >= 0 ? idx : 0;

  const select = el("chapter-select");
  select.innerHTML = "";
  currentChapters.forEach((ch, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `Ch. ${ch.number}: ${ch.title}`;
    select.appendChild(opt);
  });

  showTab("reader");
  renderCurrentChapter(savedPos?.chapter === targetChapter ? savedPos?.scrollY || 0 : 0);
}

function renderCurrentChapter(scrollY = 0) {
  const ch = currentChapters[currentIndex];
  if (!ch) return;

  el("reader-novel-title").textContent = currentNovelTitle;
  el("reader-chapter-title").textContent = ch.title;
  el("chapter-select").value = String(currentIndex);

  const body = el("reader-body");
  body.innerHTML = "";
  for (const para of ch.paragraphs) {
    const p = document.createElement("p");
    p.textContent = para;
    body.appendChild(p);
  }

  const atStart = currentIndex <= 0;
  const atEnd = currentIndex >= currentChapters.length - 1;
  el("prev-top").disabled = atStart;
  el("prev-bottom").disabled = atStart;
  el("next-top").disabled = atEnd;
  el("next-bottom").disabled = atEnd;

  window.scrollTo(0, scrollY);
  persistPosition(ch.number, scrollY);
}

async function saveCurrentScrollPosition() {
  if (!readerSettings || !currentNovelSlug) return;
  const readerView = el("reader-view");
  if (!readerView || readerView.classList.contains("hidden")) return;
  const ch = currentChapters[currentIndex];
  if (!ch) return;

  readerSettings.positions = readerSettings.positions || {};
  readerSettings.positions[currentNovelSlug] = {
    chapter: ch.number,
    scrollY: Math.round(window.scrollY),
  };
  await saveReaderSettings(readerSettings).catch(() => {});
}

async function persistPosition(chapterNumber, scrollY) {
  if (!currentNovelSlug) return;
  readerSettings.positions = readerSettings.positions || {};
  readerSettings.positions[currentNovelSlug] = { chapter: chapterNumber, scrollY };
  await saveReaderSettings(readerSettings);

  if (navigator.onLine) {
    fetch("/api/progress", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slug: currentNovelSlug, last_chapter: chapterNumber }),
    }).catch(() => {});
  }
}

async function checkAuth() {
  if (!navigator.onLine) return;
  try {
    const resp = await fetch("/api/auth/status");
    const data = await resp.json();
    el("auth-view").classList.toggle("hidden", data.authenticated);
  } catch {
    // Offline or unreachable — offline shelf still works.
  }
}

async function init() {
  readerSettings = await loadReaderSettings();
  applyReaderSettings();
  await refreshOfflineShelf();
  await checkAuth();

  el("tab-home").addEventListener("click", () => showTab("home"));
  el("tab-reader").addEventListener("click", () => showTab("reader"));
  el("mic-btn").addEventListener("click", toggleRecording);

  el("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = el("chat-input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    await sendTextCommand(text);
  });

  el("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const passcode = el("passcode-input").value;
    el("auth-error").textContent = "";
    try {
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passcode }),
      });
      if (resp.ok) {
        el("auth-view").classList.add("hidden");
        el("auth-error").textContent = "";
      } else {
        el("auth-error").textContent = "Wrong passcode.";
      }
    } catch (err) {
      el("auth-error").textContent = `Network error: ${err?.message || "Unable to reach server."}`;
    }
  });

  let scrollSaveTimer = null;
  const updateScrollTopBtn = () => {
    const readerView = el("reader-view");
    const btn = el("scroll-top-btn");
    if (!btn || !readerView) return;
    const show = !readerView.classList.contains("hidden") && window.scrollY > 300;
    btn.classList.toggle("hidden", !show);
  };

  window.addEventListener(
    "scroll",
    () => {
      updateScrollTopBtn();
      if (scrollSaveTimer) clearTimeout(scrollSaveTimer);
      scrollSaveTimer = setTimeout(() => {
        saveCurrentScrollPosition();
      }, 300);
    },
    { passive: true }
  );

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") {
      if (scrollSaveTimer) {
        clearTimeout(scrollSaveTimer);
        scrollSaveTimer = null;
      }
      saveCurrentScrollPosition();
    }
  });

  const stepChapter = (delta) => {
    const next = currentIndex + delta;
    if (next >= 0 && next < currentChapters.length) {
      currentIndex = next;
      renderCurrentChapter(0);
    }
  };

  el("prev-top").addEventListener("click", () => stepChapter(-1));
  el("prev-bottom").addEventListener("click", () => stepChapter(-1));
  el("next-top").addEventListener("click", () => stepChapter(1));
  el("next-bottom").addEventListener("click", () => stepChapter(1));

  const toggleChapters = () => {
    el("chapter-picker-panel").classList.toggle("hidden");
  };

  el("toggle-chapters-top").addEventListener("click", toggleChapters);
  el("toggle-chapters-bottom").addEventListener("click", toggleChapters);

  el("chapter-select").addEventListener("change", (e) => {
    currentIndex = Number(e.target.value);
    el("chapter-picker-panel").classList.add("hidden");
    renderCurrentChapter(0);
  });

  el("scroll-top-btn").addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  el("toggle-settings").addEventListener("click", () => {
    el("reader-settings").classList.toggle("hidden");
  });

  document.querySelectorAll("[data-theme]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      readerSettings.theme = btn.dataset.theme;
      applyReaderSettings();
      await saveReaderSettings(readerSettings);
    });
  });

  el("font-dec").addEventListener("click", async () => {
    readerSettings.fontSize = Math.max(14, readerSettings.fontSize - 2);
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });

  el("font-inc").addEventListener("click", async () => {
    readerSettings.fontSize = Math.min(28, readerSettings.fontSize + 2);
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });

  el("font-toggle").addEventListener("click", async () => {
    readerSettings.fontFamily = readerSettings.fontFamily === "serif" ? "sans" : "serif";
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });

  const lineHeights = [1.55, 1.7, 1.95];
  el("line-height-toggle").addEventListener("click", async () => {
    const idx = lineHeights.indexOf(readerSettings.lineHeight);
    readerSettings.lineHeight = lineHeights[(idx + 1) % lineHeights.length];
    applyReaderSettings();
    await saveReaderSettings(readerSettings);
  });
}

init();
