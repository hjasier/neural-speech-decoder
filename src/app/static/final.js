"use strict";
// Demo final: emisor por bloques de 80 ms, cuatro sistemas, diff de palabras, voz TTS y top-5 de Qwen.
const $ = id => document.getElementById(id);
const fmt = (value, digits = 2) => Number(value).toLocaleString("es-ES", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const sleep = ms => new Promise(resolve => setTimeout(resolve, Math.max(0, ms)));
const TERMINAL = ["finished", "cancelled", "error"];
let sample = null, streamId = null, running = false, starting = false, loading = false;
let generation = 0, origin = 0, blockBins = 0, receivedBins = 0, latest = null, ready = false, columnsKey = "";
let ttsEnabled = true, spokenStreamId = null;
const lastState = {};
const canvas = $("signal"), context = canvas.getContext("2d");
const SPLITS = {val: "validación", test: "test"};
const HAS_TTS = typeof window !== "undefined" && "speechSynthesis" in window;

if (!HAS_TTS && $("tts-toggle")) $("tts-toggle").hidden = true;

function pickEnglishVoice() {
  if (!HAS_TTS) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  return voices.find(v => /^en[-_]US/i.test(v.lang))
      || voices.find(v => /^en/i.test(v.lang))
      || null;
}

function speakText(text) {
  if (!HAS_TTS || !text || !text.trim()) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.trim());
    utter.lang = "en-US";
    utter.rate = 0.96;
    const voice = pickEnglishVoice();
    if (voice) utter.voice = voice;
    window.speechSynthesis.speak(utter);
  } catch (_) {}
}

function normalizeWord(word) {
  return String(word || "").toLowerCase().replace(/[^a-z0-9']/g, "");
}

function wordTokens(text) {
  return String(text || "").trim().split(/\s+/).map(normalizeWord).filter(Boolean);
}

// Alineamiento Levenshtein palabra a palabra: marca cada palabra de hyp como acierto (true) o error (false) y devuelve el WER.
function alignWords(referenceText, hypothesisText) {
  const ref = wordTokens(referenceText);
  const rawHyp = String(hypothesisText || "").trim().split(/\s+/).filter(Boolean);
  const hyp = rawHyp.map(normalizeWord);
  const n = ref.length, m = hyp.length;
  const dp = Array.from({length: n + 1}, () => new Array(m + 1).fill(0));
  for (let i = 0; i <= n; i++) dp[i][0] = i;
  for (let j = 0; j <= m; j++) dp[0][j] = j;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  const matched = new Array(m).fill(false);
  let i = n, j = m;
  while (i > 0 && j > 0) {
    if (ref[i - 1] === hyp[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      matched[j - 1] = true;
      i--; j--;
    } else if (dp[i][j] === dp[i - 1][j - 1] + 1) {
      i--; j--;
    } else if (dp[i][j] === dp[i - 1][j] + 1) {
      i--;
    } else {
      j--;
    }
  }
  const wer = n ? dp[n][m] / n : 0;
  return {rawHyp, matched, wer};
}

async function api(operation, payload) {
  const options = payload === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)};
  const response = await fetch(`/api/${operation}`, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || "No se pudo completar la petición.");
    error.status = response.status;
    throw error;
  }
  return result;
}
function showError(message = "") { $("error").textContent = message; $("error").hidden = !message; }
function metric(id, value, unit, digits = 2) {
  $(id).innerHTML = `${value === null ? "—" : fmt(value, digits)} <small>${unit}</small>`;
}
function serverBusy() { return latest?.stream && !TERMINAL.includes(latest.stream.status); }
function controls() {
  const busy = loading || starting || running || serverBusy();
  $("load").disabled = !ready || busy;
  $("split").disabled = !ready || busy;
  $("play").disabled = !ready || !sample || sample.features.length !== sample.bins || busy;
  $("stop").disabled = !(starting || running || serverBusy()) || latest?.stream?.status === "cancelling";
}
function buildColumns(columns) {
  const key = columns.map(column => column.name).join("|");
  if (key === columnsKey) return;
  columnsKey = key;
  $("systems").replaceChildren(...columns.map(column => {
    const isLlm = column.name.endsWith("_llm");
    const card = document.createElement("article");
    card.className = `system${isLlm ? " llm" : ""}`;
    card.dataset.name = column.name;
    card.innerHTML = `<header><div><h3></h3><p class="detail"></p></div><div class="badges"><span class="phase">En espera</span><span class="wer-badge" hidden></span></div></header>
      <p class="text empty">Esperando la señal…</p>
      <div class="note-row"><p class="note"></p>${isLlm && HAS_TTS ? '<button class="speak-btn" type="button" hidden>🔊 Escuchar</button>' : ""}</div>
      <div class="phones"></div>
      ${isLlm ? '<details class="llm-candidates" hidden><summary></summary><ol class="cand-list"></ol></details>' : ""}`;
    card.querySelector("h3").textContent = column.title;
    card.querySelector(".detail").textContent = column.detail;
    const speakBtn = card.querySelector(".speak-btn");
    if (speakBtn) {
      speakBtn.addEventListener("click", () => {
        const current = lastState[column.name];
        if (current?.text) speakText(current.text);
      });
    }
    return card;
  }));
}
function card(name) { return $("systems").querySelector(`[data-name="${name}"]`); }
function resetColumns() {
  for (const key of Object.keys(lastState)) delete lastState[key];
  spokenStreamId = null;
  if (HAS_TTS) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  for (const element of $("systems").children) {
    const text = element.querySelector(".text");
    text.textContent = "Esperando la señal…";
    text.classList.add("empty");
    element.querySelector(".note").textContent = "";
    element.querySelector(".phones").replaceChildren();
    element.querySelector(".phones").dataset.key = "";
    element.querySelector(".phase").textContent = "Preparada"; element.querySelector(".phase").className = "phase";
    const werBadge = element.querySelector(".wer-badge");
    if (werBadge) { werBadge.hidden = true; werBadge.textContent = ""; }
    const speakBtn = element.querySelector(".speak-btn");
    if (speakBtn) speakBtn.hidden = true;
    const cands = element.querySelector(".llm-candidates");
    if (cands) { cands.hidden = true; cands.open = false; cands.dataset.key = ""; cands.querySelector(".cand-list").replaceChildren(); }
  }
}
function resetView() {
  context.fillStyle = "#f5f9fc";
  context.fillRect(0, 0, canvas.width, canvas.height);
  $("signal-empty").hidden = false;
  $("cursor").hidden = true;
  $("received-progress").style.width = $("processed-progress").style.width = "0%";
  $("delivery-percent").textContent = "0 %";
  $("clock").textContent = "0,00 s";
  resetColumns();
  metric("received", 0, "s"); metric("processed", 0, "s"); metric("pending", 0, "ms", 0); metric("packet", null, "ms", 0);
}
function drawBlock(rows, start) {
  $("signal-empty").hidden = true;
  const width = canvas.width / sample.bins;
  rows.forEach((row, index) => {
    for (let channel = 0; channel < 128; channel++) {
      const z = (row[channel] - sample.view_mean[channel]) / sample.view_scale[channel];
      const amount = Math.min(Math.abs(z) / 3, 1);
      const color = z >= 0 ? [36, 89, 144] : [89, 181, 173];
      const baseline = [245, 249, 252];
      context.fillStyle = `rgb(${baseline.map((value, i) => Math.round(value + (color[i] - value) * amount)).join(",")})`;
      context.fillRect((start + index) * width, 127 - channel, Math.ceil(width), 1);
    }
  });
}
function animateClock(token) {
  if (!running || token !== generation) return;
  $("clock").textContent = `${fmt(Math.min(sample.bins * sample.bin_ms, performance.now() - origin) / 1000)} s`;
  requestAnimationFrame(() => animateClock(token));
}
async function loadSample() {
  loading = true; controls(); showError();
  $("load").textContent = "Cargando…";
  try {
    sample = await api("sample", {split: $("split").value});
    streamId = null; receivedBins = 0; origin = 0;
    describeSample();
    resetView(); $("delivery-label").textContent = "Muestra preparada para transmitir";
  } catch (error) { showError(error.message); }
  finally { loading = false; $("load").textContent = sample ? "Otra muestra" : "Elegir muestra"; controls(); }
}
function describeSample() {
  $("sample-title").textContent = `Ensayo ${sample.trial_index} · ${fmt(sample.bins * sample.bin_ms / 1000)} s`;
  $("sample-info").textContent = `${sample.session} · ${SPLITS[sample.split] || sample.split}`;
  $("duration").textContent = `${fmt(sample.bins * sample.bin_ms / 1000)} s`;
  $("reference").textContent = sample.reference;
  $("reference-box").hidden = false; $("reference-box").open = false;
}
async function synchronize(state) {
  if (loading || starting || running || !state.sample_id) return;
  const changed = sample?.id !== state.sample_id;
  const newStream = state.stream && state.stream.id !== streamId;
  if (!changed && !newStream && (!state.stream || state.stream.received_bins <= receivedBins)) return;
  const offset = changed || newStream ? 0 : receivedBins;
  const view = await api(`view?sample_id=${encodeURIComponent(state.sample_id)}&from=${offset}`);
  if (loading || starting || running) return;
  if (changed) { sample = {...view.sample, features: []}; describeSample(); }
  if (changed || newStream) { resetView(); receivedBins = 0; }
  streamId = state.stream?.id || null;
  if (view.features.length) {
    drawBlock(view.features, view.start);
    view.features.forEach((row, index) => { sample.features[view.start + index] = row; });
  }
  receivedBins = view.received_bins;
  const percent = 100 * receivedBins / sample.bins;
  $("received-progress").style.width = `${percent}%`;
  $("delivery-percent").textContent = `${fmt(percent, 0)} %`;
  $("delivery-label").textContent = "Siguiendo transmisión";
}
async function sendWithRetry(operation, payload, token) {
  let networkFailures = 0;
  while (running && token === generation) {
    try { return await api(operation, payload); }
    catch (error) {
      if (error.status !== 429 && (error.status || ++networkFailures > 3)) throw error;
      await sleep(120);
    }
  }
  return null;
}
async function transmit() {
  if (!sample || starting || running || serverBusy()) return;
  const token = ++generation;
  starting = true; streamId = null; controls(); showError(); resetView(); receivedBins = 0;
  try {
    const flow = await api("start", {sample_id: sample.id});
    if (token !== generation) { await api("cancel", {stream_id: flow.id}); return; }
    streamId = flow.id; starting = false; running = true; origin = performance.now(); controls();
    $("delivery-label").textContent = "Transmitiendo bloques de 80 ms";
    animateClock(token);
    for (let start = 0, sequence = 0; start < sample.bins; start += blockBins, sequence++) {
      const stop = Math.min(start + blockBins, sample.bins);
      await sleep(origin + stop * sample.bin_ms - performance.now());
      if (!running || token !== generation) return;
      const rows = sample.features.slice(start, stop);
      const ack = await sendWithRetry("block", {stream_id: streamId, sequence, features: rows}, token);
      if (!ack || !running || token !== generation) return;
      drawBlock(rows, start); receivedBins = ack.received_bins;
      const percent = 100 * receivedBins / sample.bins;
      $("received-progress").style.width = `${percent}%`;
      $("delivery-percent").textContent = `${fmt(percent, 0)} %`;
    }
    $("delivery-label").textContent = "Señal enviada · terminando la decodificación";
    await sendWithRetry("finish", {stream_id: streamId}, token);
  } catch (error) {
    if (token === generation) {
      showError(error.message); running = false;
      if (streamId) { try { await api("cancel", {stream_id: streamId}); } catch (_) {} }
    }
  } finally { starting = false; controls(); }
}
async function stop() {
  ++generation; running = false; starting = false; controls();
  if (HAS_TTS) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  const target = serverBusy() ? latest.stream.id : streamId;
  if (!target) return;
  try { await api("cancel", {stream_id: target}); }
  catch (error) { showError(error.message); }
}

const LABELS = {waiting: "En espera", decoding: "Decodificando", rescoring: "LLM puntuando", finished: "Final",
                cancelled: "Interrumpida", error: "Detenida"};

function renderTextAndDiff(element, system) {
  const textEl = element.querySelector(".text");
  const werBadge = element.querySelector(".wer-badge");
  const showDiff = $("reference-box").open && sample?.reference && system.status === "finished" && Boolean(system.text);

  if (showDiff) {
    const {rawHyp, matched, wer} = alignWords(sample.reference, system.text);
    const key = `diff|${system.text}|${sample.reference}`;
    if (textEl.dataset.key !== key) {
      textEl.dataset.key = key;
      const frag = document.createDocumentFragment();
      rawHyp.forEach((word, idx) => {
        if (idx > 0) frag.appendChild(document.createTextNode(" "));
        const span = document.createElement("span");
        span.className = matched[idx] ? "w-ok" : "w-err";
        span.textContent = word;
        frag.appendChild(span);
      });
      textEl.replaceChildren(frag);
      textEl.classList.remove("empty");
    }
    if (werBadge) {
      const pct = Math.round(wer * 100);
      werBadge.textContent = `WER frase: ${pct} %`;
      werBadge.className = `wer-badge ${pct === 0 ? "good" : pct <= 25 ? "mid" : "bad"}`;
      werBadge.hidden = false;
    }
    return;
  }

  if (werBadge) werBadge.hidden = true;
  if (system.text) {
    const key = `plain|${system.text}`;
    if (textEl.dataset.key !== key) {
      textEl.dataset.key = key;
      textEl.textContent = system.text;
    }
    textEl.classList.remove("empty");
  } else if (system.status === "finished") {
    textEl.dataset.key = "empty-fin";
    textEl.textContent = "Sin palabras decodificadas.";
    textEl.classList.add("empty");
  } else if (!["cancelled", "error"].includes(system.status)) {
    const msg = system.status === "waiting" ? "Reordenará las candidatas al cerrar la frase." : "Esperando las primeras palabras…";
    textEl.dataset.key = `wait|${msg}`;
    textEl.textContent = msg;
    textEl.classList.add("empty");
  }
}

function renderPhones(element, phones, isLive) {
  const phonesEl = element.querySelector(".phones");
  const key = `${isLive ? "live" : "done"}|${phones.length}|${phones[phones.length - 1] || ""}`;
  if (phonesEl.dataset.key === key) return;
  phonesEl.dataset.key = key;
  if (!phones.length) { phonesEl.replaceChildren(); return; }
  const frag = document.createDocumentFragment();
  phones.forEach((phone, idx) => {
    const span = document.createElement("span");
    const isLast = idx === phones.length - 1;
    span.className = `phone-chip${isLast && isLive ? " current" : ""}`;
    span.textContent = phone;
    frag.appendChild(span);
  });
  phonesEl.replaceChildren(frag);
  phonesEl.scrollTop = phonesEl.scrollHeight;
}

function renderCandidates(element, system) {
  const details = element.querySelector(".llm-candidates");
  if (!details) return;
  const list = system.top_candidates;
  if (!Array.isArray(list) || !list.length || system.status !== "finished") {
    details.hidden = true;
    return;
  }
  const key = list.map(c => `${c.rank}:${c.chosen}:${c.sentence}`).join("|");
  if (details.dataset.key !== key) {
    details.dataset.key = key;
    details.querySelector("summary").textContent = `Candidatas de Qwen (top ${list.length} de ${system.candidates})`;
    const ol = details.querySelector(".cand-list");
    ol.replaceChildren(...list.map(item => {
      const li = document.createElement("li");
      li.className = `cand-item${item.chosen ? " chosen" : ""}`;
      const rank = document.createElement("span");
      rank.className = "cand-rank";
      rank.textContent = `#${item.rank}`;
      const sent = document.createElement("span");
      sent.className = "cand-sent";
      sent.textContent = item.sentence;
      if (item.chosen) {
        const tag = document.createElement("span");
        tag.className = "cand-tag";
        tag.textContent = "Elegida";
        sent.appendChild(tag);
      }
      const score = document.createElement("span");
      score.className = "cand-score";
      score.textContent = fmt(item.score, 1);
      li.append(rank, sent, score);
      return li;
    }));
  }
  details.hidden = false;
}

function renderColumn(name, system) {
  const element = card(name);
  if (!element) return;
  lastState[name] = system;
  renderTextAndDiff(element, system);
  const phase = element.querySelector(".phase");
  phase.textContent = LABELS[system.status] || system.status;
  phase.className = `phase ${system.status === "finished" ? "done" : system.status === "decoding" ? "live" : system.status === "rescoring" ? "rescoring" : ""}`;
  const notes = [];
  if (system.status === "rescoring") notes.push(`Puntuando ${system.candidates} candidatas…`);
  if (system.llm_ms !== null && system.status === "finished") {
    notes.push(`${system.candidates} candidatas · elegida n.º ${system.chosen + 1} · ${fmt(system.llm_ms / 1000, 1)} s`);
  } else if (system.status === "decoding" && system.processed_bins) {
    notes.push(`${fmt(system.packet_ms, 0)} ms / bloque`);
  }
  element.querySelector(".note").textContent = notes.join(" ");
  const speakBtn = element.querySelector(".speak-btn");
  if (speakBtn) speakBtn.hidden = !(system.status === "finished" && system.text);
  const isLive = system.status === "decoding" || system.status === "rescoring";
  renderPhones(element, system.phones || [], isLive);
  renderCandidates(element, system);
}

function render(flow) {
  if (!flow || flow.id !== streamId || !sample) return;
  metric("received", flow.received_bins * sample.bin_ms / 1000, "s");
  metric("processed", flow.processed_bins * sample.bin_ms / 1000, "s");
  metric("pending", flow.pending_ms, "ms", 0);
  metric("packet", flow.processed_bins ? flow.packet_ms : null, "ms", 0);
  $("processed-progress").style.width = `${100 * flow.processed_bins / sample.bins}%`;
  $("cursor").hidden = !flow.processed_bins;
  $("cursor").style.left = `${Math.min(100 * flow.processed_bins / sample.bins, 99.7)}%`;
  Object.entries(flow.systems || {}).forEach(([name, system]) => renderColumn(name, system));
  if (TERMINAL.includes(flow.status)) {
    running = false;
    $("delivery-label").textContent = flow.status === "finished" ? "Transmisión completada" : "Transmisión detenida";
    if (flow.status === "finished") {
      $("clock").textContent = `${fmt(sample.bins * sample.bin_ms / 1000)} s`;
      if (ttsEnabled && spokenStreamId !== flow.id) {
        const llmCol = Object.entries(flow.systems || {}).find(([name]) => name.endsWith("_llm"))?.[1];
        if (llmCol?.text) {
          spokenStreamId = flow.id;
          speakText(llmCol.text);
        }
      }
    }
    if (flow.error) showError(flow.error);
  }
}

function fillSplits(state) {
  if ($("split").options.length) return;
  for (const split of state.splits) {
    const option = document.createElement("option");
    option.value = split; option.textContent = SPLITS[split] || split;
    $("split").append(option);
  }
  $("split").value = state.split;
}
async function poll() {
  try {
    latest = await api("state"); ready = latest.ready; blockBins = latest.block_bins;
    fillSplits(latest); buildColumns(latest.columns);
    $("connection").textContent = "Conectado";
    const dot = document.createElement("i"); $("connection").prepend(dot);
    $("connection").className = "connection connected";
    try { await synchronize(latest); } catch (error) { if (error.status !== 409) throw error; }
    render(latest.stream); if (latest.error) showError(latest.error);
  } catch (_) {
    ready = false; $("connection").textContent = "Desconectado";
    $("connection").className = "connection";
    if (running) { running = false; ++generation; showError("Se perdió la conexión con el servidor."); }
  }
  controls(); setTimeout(poll, 250);
}

$("load").addEventListener("click", loadSample);
$("play").addEventListener("click", transmit);
$("stop").addEventListener("click", stop);
if ($("tts-toggle")) {
  $("tts-toggle").addEventListener("click", () => {
    ttsEnabled = !ttsEnabled;
    $("tts-toggle").setAttribute("aria-pressed", String(ttsEnabled));
    if (!ttsEnabled && HAS_TTS) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  });
}
$("reference-box").addEventListener("toggle", () => {
  Object.entries(lastState).forEach(([name, system]) => {
    const element = card(name);
    if (element) renderTextAndDiff(element, system);
  });
});
window.addEventListener("pagehide", () => {
  if (HAS_TTS) { try { window.speechSynthesis.cancel(); } catch (_) {} }
  if (streamId && running) navigator.sendBeacon("/api/cancel", new Blob([JSON.stringify({stream_id: streamId})], {type: "application/json"}));
});
resetView(); poll();
