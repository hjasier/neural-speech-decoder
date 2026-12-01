"use strict";
// Demo final: mismo emisor por bloques que app.js y una columna por sistema.
const $ = id => document.getElementById(id);
const fmt = (value, digits = 2) => Number(value).toLocaleString("es-ES", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const sleep = ms => new Promise(resolve => setTimeout(resolve, Math.max(0, ms)));
const TERMINAL = ["finished", "cancelled", "error"];
let sample = null, streamId = null, running = false, starting = false, loading = false;
let generation = 0, origin = 0, blockBins = 0, receivedBins = 0, latest = null, ready = false, columnsKey = "";
const canvas = $("signal"), context = canvas.getContext("2d");
const SPLITS = {val: "validación", test: "test"};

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
    const card = document.createElement("article");
    card.className = `system${column.name.endsWith("_llm") ? " llm" : ""}`;
    card.dataset.name = column.name;
    card.innerHTML = `<header><div><h3></h3><p class="detail"></p></div><span class="phase">En espera</span></header>
      <p class="text empty">Esperando la señal…</p><p class="note"></p><p class="phones"></p>`;
    card.querySelector("h3").textContent = column.title;
    card.querySelector(".detail").textContent = column.detail;
    return card;
  }));
}
function card(name) { return $("systems").querySelector(`[data-name="${name}"]`); }
function resetColumns() {
  for (const element of $("systems").children) {
    element.querySelector(".text").textContent = "Esperando la señal…";
    element.querySelector(".text").classList.add("empty");
    element.querySelector(".note").textContent = "";
    element.querySelector(".phones").textContent = "";
    element.querySelector(".phase").textContent = "Preparada"; element.querySelector(".phase").className = "phase";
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
  $("sample-info").textContent = `${sample.session} · ${SPLITS[sample.split] || sample.split} · muestra aleatoria`;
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
  $("delivery-label").textContent = "Siguiendo la transmisión del servidor";
}
async function sendWithRetry(operation, payload, token) {
  let networkFailures = 0;
  while (running && token === generation) {
    try { return await api(operation, payload); }
    catch (error) {
      if (error.status !== 429 && (error.status || ++networkFailures > 3)) throw error;
      // Un reintento conserva secuencia y contenido: el receptor no lo procesa dos veces.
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
    $("delivery-label").textContent = "Transmitiendo bloques por HTTP";
    animateClock(token);
    for (let start = 0, sequence = 0; start < sample.bins; start += blockBins, sequence++) {
      const stop = Math.min(start + blockBins, sample.bins);
      // Reloj absoluto de la señal: el cálculo del receptor no determina las llegadas.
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
  const target = serverBusy() ? latest.stream.id : streamId;
  if (!target) return;
  try { await api("cancel", {stream_id: target}); }
  catch (error) { showError(error.message); }
}
const LABELS = {waiting: "Espera al trigrama", decoding: "Parcial", rescoring: "LLM puntuando", finished: "Final",
                cancelled: "Interrumpida", error: "Detenida"};
function renderColumn(name, system) {
  const element = card(name);
  if (!element) return;
  const text = element.querySelector(".text");
  if (system.text) {
    if (text.textContent !== system.text) text.textContent = system.text;
    text.classList.remove("empty");
  } else if (system.status === "finished") {
    text.textContent = "Sin palabras decodificadas."; text.classList.add("empty");
  } else if (!["cancelled", "error"].includes(system.status)) {
    text.textContent = system.status === "waiting" ? "Reordenará las candidatas al cerrar la frase." : "Esperando las primeras palabras…";
    text.classList.add("empty");
  }
  const phase = element.querySelector(".phase");
  phase.textContent = LABELS[system.status] || system.status;
  phase.className = `phase ${system.status === "finished" ? "done" : system.status === "decoding" ? "live" : system.status === "rescoring" ? "rescoring" : ""}`;
  const notes = [];
  if (system.status === "rescoring") notes.push(`Puntuando ${system.candidates} candidatas…`);
  if (system.llm_ms !== null && system.status === "finished") {
    notes.push(`${system.candidates} candidatas · elegida la n.º ${system.chosen + 1} · ${fmt(system.llm_ms / 1000, 1)} s de LLM`);
  } else if (system.status === "decoding" && system.processed_bins) {
    notes.push(`${fmt(system.packet_ms, 0)} ms el último bloque`);
  }
  element.querySelector(".note").textContent = notes.join(" ");
  element.querySelector(".phones").textContent = system.phones.join(" ");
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
    if (flow.status === "finished") $("clock").textContent = `${fmt(sample.bins * sample.bin_ms / 1000)} s`;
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
    $("connection").textContent = `GRU y trigrama en CPU (${latest.cpu_threads} hilos)${latest.llm_device ? ` · LLM en ${latest.llm_device}` : ""}`;
    const dot = document.createElement("i"); $("connection").prepend(dot);
    $("connection").className = "connection connected";
    try { await synchronize(latest); } catch (error) { if (error.status !== 409) throw error; }
    render(latest.stream); if (latest.error) showError(latest.error);
  } catch (_) {
    ready = false; $("connection").textContent = "Servidor desconectado";
    $("connection").className = "connection";
    if (running) { running = false; ++generation; showError("Se perdió la conexión con el servidor."); }
  }
  controls(); setTimeout(poll, 250);
}
$("load").addEventListener("click", loadSample);
$("play").addEventListener("click", transmit);
$("stop").addEventListener("click", stop);
window.addEventListener("pagehide", () => {
  if (streamId && running) navigator.sendBeacon("/api/cancel", new Blob([JSON.stringify({stream_id: streamId})], {type: "application/json"}));
});
resetView(); poll();
