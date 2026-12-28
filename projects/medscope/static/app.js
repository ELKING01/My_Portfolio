"use strict";
const $ = (id) => document.getElementById(id);
let meta = null;
const pct = (value, digits = 1) => (100 * value).toFixed(digits) + "%";
async function api(path, method = "GET", body) {
  const res = await fetch(path, {method, headers: body ? {"Content-Type": "application/json"} : {},
    body: body ? JSON.stringify(body) : undefined});
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  return data;
}
function message(id, txt, error = false) {
  $(id).textContent = txt; $(id).classList.toggle("error", error);
}
function node(tag, text, className) {
  const el = document.createElement(tag); if (text !== undefined) el.textContent = text;
  if (className) el.className = className; return el;
}
function loadPreset() {
  const record = meta.examples[Number($("preset").value)].features;
  meta.features.forEach((key, i) => { $("feature-" + i).value = String(record[key]); });
  message("inferStatus", "Public example loaded.");
}
function addBar(container, label, value, max, formatted, warn) {
  const row = node("div", undefined, "sensitivity-row");
  row.append(node("span", label));
  const track = node("div", undefined, "track"), bar = node("i");
  if (warn) bar.className = "warn";
  bar.style.width = Math.min(100, Math.abs(value) / Math.max(max, 1e-9) * 100) + "%";
  track.append(bar); row.append(track, node("span", formatted, "bar-value")); container.append(row);
}
function renderInference(result) {
  $("score").textContent = pct(result.score);
  $("label").textContent = "Predicted dataset label: " + result.predicted_research_label;
  $("scoreBar").style.width = pct(result.score);
  $("reviewFlag").textContent = result.review_flag ? "Review flag" : "No automated flag";
  $("reviewFlag").className = result.review_flag ? "tag warn" : "tag";
  const warnings = [];
  if (result.uncertain_score) warnings.push("Score is in the demonstration uncertainty interval.");
  if (result.outside_reference_range.length) warnings.push(
    result.outside_reference_range.length + " features outside the development-set min–max: " +
    result.outside_reference_range.join(", ") + ".");
  $("reviewDetail").textContent = warnings.join(" ") || "No simple reference-range or uncertainty flag. This does not establish clinical reliability.";
  const box = $("sensitivity"); box.replaceChildren(); box.className = "";
  const scale = Math.max(...result.sensitivity.map(r => Math.abs(r.score_change)), .01);
  for (const row of result.sensitivity) addBar(box, row.feature, row.score_change, scale,
    (row.score_change >= 0 ? "+" : "") + (100 * row.score_change).toFixed(1) + " pp", row.score_change < 0);
}
async function refreshMonitoring() {
  const [data, history] = await Promise.all([api("/api/monitor"), api("/api/history")]);
  $("recordCount").textContent = data.sample_count; $("flagCount").textContent = data.review_count;
  $("shiftCount").textContent = data.sample_count >= data.min_samples ? data.shifted_features : "—";
  const box = $("drift"); box.replaceChildren(); box.className = "";
  if (!data.features.length) box.append(node("div", "At least 25 observations are required for PSI.", "empty"));
  else for (const row of data.features.slice(0,8))
    addBar(box, row.feature, row.psi, Math.max(.3, data.features[0].psi), row.psi.toFixed(3), row.psi >= data.psi_flag_threshold);
  $("history").replaceChildren();
  if (!history.length) {
    const tr = node("tr"), td = node("td", "No recorded events"); td.colSpan = 3; tr.append(td); $("history").append(tr);
  }
  for (const row of history) {
    const tr = node("tr"); tr.append(node("td", row.source), node("td", pct(row.score)),
      node("td", row.review ? "Flagged" : "—")); $("history").append(tr);
  }
}
async function runWithButton(button, status, operation) {
  button.disabled = true; message(status, "Working…");
  try { await operation(); }
  catch (err) { message(status, err.message, true); }
  finally { button.disabled = false; }
}
async function init() {
  try {
    meta = await api("/api/meta");
    $("connection").textContent = "API online"; $("modelName").textContent = meta.metrics.selected_model;
    const m = meta.metrics.held_out_test; $("auc").textContent = m.roc_auc.toFixed(3);
    $("accuracy").textContent = pct(m.accuracy); $("recall").textContent = pct(m.recall);
    $("brier").textContent = m.brier.toFixed(3); $("testCount").textContent = meta.metrics.split.test + " TEST RECORDS";
    meta.examples.forEach((example, i) => {
      const op = node("option", example.name); op.value = String(i); $("preset").append(op);
    });
    meta.features.forEach((feature, i) => {
      const wrapper = node("div"), label = node("label", feature), input = node("input");
      input.id = "feature-" + i; label.htmlFor = input.id; input.type = "number"; input.step = "any";
      input.min = "0"; input.required = true;
      wrapper.append(label, input);
      $(feature.startsWith("mean ") ? "meanFeatures" : feature.endsWith(" error") ? "errorFeatures" : "worstFeatures").append(wrapper);
    });
    loadPreset(); await refreshMonitoring();
  } catch (err) { $("connection").textContent = "API unavailable"; message("inferStatus", err.message, true); }
}
$("loadPreset").addEventListener("click", () => { if (meta) loadPreset(); });
$("predict").addEventListener("click", () => runWithButton($("predict"),"inferStatus",async () => {
  if (!meta) throw new Error("Model metadata has not loaded.");
  const features = {};
  meta.features.forEach((key, i) => {
    const field = $("feature-" + i);
    if (!field.value || !field.checkValidity()) throw new Error("Enter a valid non-negative value for " + key);
    features[key] = Number(field.value);
  });
  renderInference(await api("/api/predict","POST",{features}));
  await refreshMonitoring(); message("inferStatus","Research inference complete. Event stored locally.");
}));
for (const [id,scenario] of [["referenceBatch","reference"],["shiftBatch","shifted"]]) {
  $(id).addEventListener("click", () => runWithButton($(id),"monitorStatus",async () => {
    const response = await api("/api/demo-batch","POST",{scenario});
    await refreshMonitoring(); message("monitorStatus",response.added + " " + scenario + " demonstration records added.");
  }));
}
$("reset").addEventListener("click", () => {
  if (!window.confirm("Clear the local demonstration telemetry history?")) return;
  runWithButton($("reset"),"monitorStatus",async () => {
    await api("/api/history","DELETE"); await refreshMonitoring();
    message("monitorStatus","Local demo history cleared.");
  });
});
document.querySelectorAll("nav a[href^='#']").forEach(link => link.addEventListener("click", () => {
  document.querySelectorAll("nav a").forEach(a=>a.classList.remove("selected")); link.classList.add("selected");
}));
init();
