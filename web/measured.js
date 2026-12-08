/* GAMMA-VCSEL — measured reflectance overlay (Reflectance tab) and longitudinal mode list (Results tab).
 * Engine: vcsel_sim/measured.py (api.compare_measured, api.longitudinal_modes). Neither changes any physics:
 * they only call the existing reflectance and threshold solvers.
 * Measured data stay in this browser session only; they are not saved in the design file. */
"use strict";

const MS = { data: null, cmp: null, fit: null, modes: null, modeField: null };

/* ------------------------------------------------------------------ reading the measured file */
function msParse(text, name) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    const t = line.trim(); if (!t || /^[#%;!/]/.test(t)) continue;
    const nums = t.split(/[\s,;]+/).map((v) => Number(v.replace(/^"|"$/g, ""))).filter((v) => Number.isFinite(v));
    if (nums.length >= 2) rows.push([nums[0], nums[1]]);
  }
  if (rows.length < 5) throw new Error(`${name}: found ${rows.length} numeric rows; need at least 5 rows of “wavelength, R”.`);
  let lam = rows.map((r) => r[0]), R = rows.map((r) => r[1]);
  const notes = [];
  const lmax = Math.max(...lam), rmax = Math.max(...R);
  if (lmax < 20) { lam = lam.map((v) => v * 1000); notes.push("wavelength read as µm"); }
  else if (lmax > 20000) { lam = lam.map((v) => v / 10); notes.push("wavelength read as Å"); }
  else notes.push("wavelength in nm");
  if (rmax > 1.5) { R = R.map((v) => v / 100); notes.push("R read as %"); } else notes.push("R as a fraction (0–1)");
  return { name, lam, R, notes };
}

function msLoadFile(file) {
  const rd = new FileReader();
  rd.onload = () => withBusy(() => {
    try { MS.data = msParse(String(rd.result), file.name); } catch (e) { toast(e.message, true, 8000); return; }
    MS.fit = null;
    // compare with the whole wafer from the chosen side: make sure that spectrum is on
    const part = $("#ms-part").value;
    const cb = $$(".r-part").find((c) => c.value === part); if (cb) cb.checked = true;
    // widen the computed range to cover the measured one
    const lo = Math.min(...MS.data.lam), hi = Math.max(...MS.data.lam);
    const cmin = parseFloat($("#r-min").value), cmax = parseFloat($("#r-max").value);
    if (!(cmin <= lo)) $("#r-min").value = Math.floor(lo);
    if (!(cmax >= hi)) $("#r-max").value = Math.ceil(hi);
    msUi(); runRefl();
    toast(`Loaded ${file.name}: ${MS.data.lam.length} points, ${fmt(lo, 5)}–${fmt(hi, 5)} nm (${MS.data.notes.join(", ")}). Kept for this session only.`, false, 6000);
  }, "Comparing with the measurement…");
  rd.readAsText(file);
}

/* ------------------------------------------------------------------ comparison and fit */
function msCompare(fit) {
  MS.cmp = null; if (!MS.data || !S.design) return;
  const o = { wavelength: MS.data.lam, R: MS.data.R, part: $("#ms-part").value, fit: !!fit,
    s_min: parseFloat($("#ms-smin").value) || 0.9, s_max: parseFloat($("#ms-smax").value) || 1.1 };
  try {
    const r = call("compare_measured", designJSON(), JSON.stringify(o)).compare;
    MS.cmp = r; if (fit) MS.fit = r;
  } catch (e) { toast(e.message, true, 8000); }
}
// called by runRefl after the spectra (a design edit has already dropped any old fit)
function msAfterRefl() { if (!MS.data) return; msCompare(false); msUi(); }

function msApply() {
  const f = MS.fit; if (!f || !f.design_fitted) return;
  const nd = f.design_fitted;
  const walk = (a, b) => a.forEach((it, i) => {
    if (it.kind === "group") { if (b[i].grading) it.grading = b[i].grading; walk(it.children, b[i].children); }
    else it.thickness = +(+b[i].thickness).toPrecision(9);
  });
  walk(S.design.stack, nd.stack);
  const s = f.scale;
  changed(false); runAll();
  toast(`Every layer thickness scaled by ×${fmt(s, 6)} from the measured reflectance (Undo reverts it).`, false, 6000);
}

function msUi() {
  const has = !!MS.data;
  $("#ms-name").innerHTML = has ? `<b>${esc(MS.data.name)}</b> · ${MS.data.lam.length} pts` : "none loaded";
  ["#ms-fit", "#ms-clear"].forEach((s) => ($(s).disabled = !has));
  $("#ms-apply").disabled = !(MS.fit && MS.fit.scale);
}

/* ------------------------------------------------------------------ plot and table */
function msTraces(mode) {
  if (!MS.data || !["R", "both", "logR", "loss"].includes(mode)) return [];
  const tr = (y) => (mode === "logR" ? y.map((r) => (r == null ? null : Math.max(r, 1e-12))) : mode === "loss" ? y.map((r) => (r == null ? null : Math.max(1 - r, 1e-12))) : y);
  const out = [{ x: MS.data.lam, y: tr(MS.data.R), type: "scatter", mode: "lines", name: `Measured (${MS.data.name})`,
    line: { color: "#111", width: 1.3 }, hovertemplate: "R<sub>meas</sub> = %{y:.4f}<extra>measured</extra>" }];
  if (MS.fit && MS.fit.R_fitted) out.push({ x: MS.fit.wavelength, y: tr(MS.fit.R_fitted), type: "scatter", mode: "lines",
    name: `Fit: thickness × ${fmt(MS.fit.scale, 5)}`, line: { color: PART_COLOR[MS.fit.part] || "#e8590c", width: 1.6, dash: "dash" },
    hovertemplate: "R<sub>fit</sub> = %{y:.4f}<extra>fit</extra>" });
  return out;
}

function msTable() {
  const el = $("#ms-table"); if (!el) return;
  const c = MS.cmp; if (!MS.data || !c) { el.innerHTML = ""; return; }
  const row = (label, f, rms) => `<tr><td>${label}</td>
    <td class="n">${f.edge_short != null ? `${fmt(f.edge_short, 5)} – ${fmt(f.edge_long, 5)}` : "—"}</td><td class="n">${fmt(f.width_nm, 4)}</td><td class="n">${fmt(f.center, 6)}</td>
    <td class="n">${f.dip != null ? fmt(f.dip, 6) : "—"}</td><td class="n">${f.R_dip != null ? fmt(f.R_dip, 3) : "—"}</td><td class="n">${rms != null ? fmt(rms, 3) : ""}</td></tr>`;
  const F = MS.fit;
  let h = `<table class="t"><thead><tr><th>Measured vs computed (${PART_LABEL[c.part]})</th><th class="r">band, R ≥ 0.9 R<sub>max</sub> (nm)</th><th class="r">width (nm)</th><th class="r">center (nm)</th><th class="r">cavity dip (nm)</th><th class="r">R at dip</th><th class="r">RMS ΔR</th></tr></thead><tbody>`;
  h += row(`<span class="sw" style="display:inline-block;background:#111"></span> Measured`, c.measured, null);
  h += row(`<span class="sw" style="display:inline-block;background:${PART_COLOR[c.part]}"></span> Computed (design as entered)`, c.computed, c.rms);
  if (F) h += row(`<span class="sw" style="display:inline-block;background:${PART_COLOR[F.part]};opacity:.6"></span> Fit: all thicknesses × <b>${fmt(F.scale, 6)}</b>`, F.fitted, F.rms_fit);
  h += `</tbody></table>`;
  const notes = [`The band is where R stays above 90 % of its peak (the cavity dip inside it is bridged); for the measured curve it is found after light smoothing, and its dip only when deeper than 8× the point-to-point noise (here ${fmt(c.measured.noise_rms, 2)}). The computed dip comes from a finer grid than the measurement, so a very narrow computed dip can be deeper than any measurement could resolve.`];
  if (F) {
    notes.push(`Thickness-scale fit: one factor s multiplies every layer of the stack (exit medium and substrate are not changed), chosen to minimize the RMS difference in R over the measured range (search ${fmt(+$("#ms-smin").value, 3)}–${fmt(+$("#ms-smax").value, 3)}). It is a growth-rate calibration, not a full fit: indices, absorption and composition are as in the design.` +
      (F.at_edge ? " <b>The best s is at the edge of the search range: widen it, or check that the right side (top / substrate) is compared.</b>" : ""));
    notes.push("Not included yet: separate scale factors for different materials or mirrors, and the incoherent reflection from the back of a transparent, polished substrate (it raises the measured R outside the stopband).");
  }
  el.innerHTML = h + notes.map((n) => `<p class="note">${n}</p>`).join("");
}

function msCsv() {
  if (!MS.data) return;
  const c = MS.cmp, F = MS.fit;
  let t = `# ${S.design.name}: measured reflectance (${MS.data.name}) vs computed, ${c ? PART_LABEL[c.part] : ""}\n`;
  if (F) t += `# thickness scale fit s = ${F.scale}, RMS ${F.rms_fit} (as entered ${c.rms})\n`;
  t += `wavelength_nm,R_measured,R_computed${F ? ",R_fit" : ""}\n`;
  const L = c ? c.wavelength : MS.data.lam;
  for (let i = 0; i < L.length; i++) t += `${L[i]},${c ? c.R_measured[i] : MS.data.R[i]},${c ? c.R_computed[i] : ""}${F ? "," + F.R_fitted[i] : ""}\n`;
  download(`${slug()}_measured_vs_computed.csv`, t);
}

/* ------------------------------------------------------------------ longitudinal modes */
function mlRun() {
  MS.modes = null; MS.modeField = null;
  if (!S.design || !hasActive()) { mlRender(); return; }
  const lam = S.analysis?.results?.wavelength;
  try { MS.modes = call("longitudinal_modes", designJSON(), JSON.stringify({ wavelength: lam })).modes; }
  catch (e) { toast(e.message, true, 8000); }
  mlRender();
}
function mlClear() { MS.modes = null; MS.modeField = null; mlRender(); }

function mlRender() {
  const el = $("#ml-box"); if (!el) return;
  const M = MS.modes;
  const head = `<div class="plot-opts"><b>Longitudinal modes</b><span class="note" style="margin:0">every Fabry–Pérot resonance inside the mirror stopband, plus the nearest one outside it on each side</span><span class="spacer"></span>
    <button class="btn sm" id="ml-run">${M ? "Recompute" : "List modes"}</button>${M ? '<button class="btn sm" id="ml-csv">CSV</button>' : ""}</div>`;
  if (!M) { el.innerHTML = head + `<p class="note">${S.design && hasActive() ? "Press List modes (takes a few seconds: each mode gets its own threshold solve)." : "Needs an active layer."}</p>`; return; }
  const G = M.gain_spectrum;
  let h = `<table class="t ml-table"><thead><tr><th>Mode</th><th class="r">λ (nm)</th><th class="r">Δλ to shorter (nm)</th><th class="r">Δλ to longer (nm)</th><th>where</th>
    <th class="r">g<sub>th</sub> (cm⁻¹)</th><th class="r">Γ</th><th class="r">Γ<sub>enh</sub></th><th class="r">α<sub>m</sub> (cm⁻¹)</th>${G ? '<th class="r">S(λ)</th><th class="r">g<sub>peak</sub> needed (cm⁻¹)</th>' : ""}<th class="r">relative to main</th><th></th></tr></thead><tbody>`;
  M.modes.forEach((m, k) => {
    const gth = m.g_th != null ? fmt(m.g_th, 5) : m.g_th_estimate != null ? `≈ ${fmt(m.g_th_estimate, 2)}` : "—";
    const where = m.in_stopband ? "in stopband" : "outside stopband";
    h += `<tr class="${m.main ? "ml-main" : ""}" data-k="${k}"><td>${m.main ? "<b>main</b>" : ""}${k === M.lowest_threshold && !m.main ? " <b style='color:var(--warn)'>lowest</b>" : ""}</td>
      <td class="n">${fmt(m.wavelength, 7)}</td><td class="n">${m.d_short != null ? fmt(m.d_short, 4) : ""}</td><td class="n">${m.d_long != null ? fmt(m.d_long, 4) : ""}</td><td>${where}</td>
      <td class="n">${gth}</td><td class="n">${m.gamma != null ? fmt(m.gamma, 4) : ""}</td><td class="n">${m.enhancement != null ? fmt(m.enhancement, 4) : ""}</td><td class="n">${m.alpha_m != null ? fmt(m.alpha_m, 4) : ""}</td>
      ${G ? `<td class="n">${m.S != null ? fmt(m.S, 3) : ""}</td><td class="n">${m.g_peak_needed != null ? fmt(m.g_peak_needed, 5) : "no gain"}</td>` : ""}
      <td class="n">${m.main ? "1" : m.ratio != null ? (m.ratio_is_estimate ? "≈ " : "") + "×" + fmt(m.ratio, 3) : ""}</td>
      <td>${m.g_th != null ? `<button class="btn sm ml-field" data-k="${k}">|E|²</button>` : ""}</td></tr>`;
  });
  h += `</tbody></table>`;
  const sum = [];
  if (M.stopband) sum.push(`Mirror stopband (both mirrors R ≥ 0.99, seen from the cavity): ${fmt(M.stopband[0], 6)} – ${fmt(M.stopband[1], 6)} nm. ${M.n_in_stopband} mode${M.n_in_stopband === 1 ? "" : "s"} inside it.`);
  else sum.push("No common 99 % stopband was found for the two mirrors (a metal or single-sided mirror, or mirrors that do not reach 99 %); the list shows the main mode and its neighbors.");
  if (M.spacing_nm) sum.push(`Longitudinal mode spacing next to the main mode: <b>${fmt(M.spacing_nm, 4)} nm</b> (from the passive cavity resonances).`);
  if (M.next_ratio != null) sum.push(`Next mode needs ${M.next_ratio_is_estimate ? "about " : ""}${fmt(M.next_ratio, 3)}× the ${G ? "peak gain" : "threshold gain"} of the main mode${M.next_ratio > 3 ? " — a single longitudinal mode is very likely" : M.next_ratio < 1.3 ? " — two modes are close: check the gain spectrum" : ""}.`);
  const lim = `<b>Limitations.</b> Each mode's g<sub>th</sub> is its exact optical threshold with the gain spread uniformly over the wells and the same at every wavelength${G ? ", then divided by the gain spectrum S(λ) from the Gain &amp; Current tab (a fixed shape)" : " (no gain spectrum is set in the Gain &amp; Current tab, so the gain peak position is ignored)"}. Not included: the change of the gain spectrum with carrier density, the index change with carriers (Kramers–Kronig), spatial hole burning, temperature rise under bias, and transverse modes. Use it for the mode spacing and for how strongly the mirrors and the cavity alone favor the main mode. A mode marked ≈ lies far outside the stopband: the exact solver is not used there (the threshold would exceed ${fmt(M.estimate_above, 2)} cm⁻¹), and the value is the cold-cavity estimate α<sub>total</sub> / Γ.`;
  el.innerHTML = head + h + sum.map((s) => `<p class="note">${s}</p>`).join("") + `<p class="note">${lim}</p>`;
}

function mlField(k) {
  const m = MS.modes?.modes?.[k]; if (!m) return;
  if (m.main) { MS.modeField = null; plotField(); switchTab("field"); return; }
  withBusy(() => {
    const opts = { normalize: $("#f-norm").value, internal_efficiency: parseFloat($("#eta-i").value) || 0.8, rt_model: $("#rt-model").value,
      confinement_model: $("#gamma-model").value, lambda_guess: m.wavelength,
      spacing_passive: Math.max(parseFloat($("#f-sp-p").value) || 1, 0.01), spacing_active: Math.max(parseFloat($("#f-sp-a").value) || 0.02, 0.001) };
    try {
      const r = call("run_analysis", designJSON(), JSON.stringify(opts));
      MS.modeField = { lam: r.results.wavelength, field: r.field };
      switchTab("field"); plotField();
    } catch (e) { toast(e.message, true, 7000); }
  }, "Solving that mode…");
}
// extra |E|² trace for the Field plot: the chosen side mode, scaled to the main mode's peak for comparison
function mlFieldTrace(P) {
  const F = MS.modeField, A = S.analysis; if (!F || !A) return null;
  const pk = (a) => a.reduce((m, v) => (v > m ? v : m), 0);
  const sc = pk(A.field.E2) / (pk(F.field.E2) || 1);
  return { x: F.field.z.map((z) => xmap(z, P)), y: F.field.E2.map((v) => v * sc), name: `|E|², mode at ${fmt(F.lam, 6)} nm (same peak)`, type: "scatter", mode: "lines",
    line: { color: "#7048e8", width: 1.3, dash: "dot" }, yaxis: "y", hovertemplate: "|E|² = %{y:.5g}<extra>side mode</extra>" };
}

function mlCsv() {
  const M = MS.modes; if (!M) return;
  let t = `# ${S.design.name}: longitudinal modes (flat gain${M.gain_spectrum ? ", divided by the Gain & Current gain spectrum S" : ""}); g_th_estimate = cold-cavity alpha_total/Gamma outside the stopband\n`;
  t += "wavelength_nm,lambda_cold_nm,d_shorter_nm,d_longer_nm,in_stopband,g_th_cm,g_th_estimate_cm,Gamma,Gamma_enh,alpha_m_cm,S,g_peak_needed_cm,ratio_to_main,main\n";
  for (const m of M.modes) t += [m.wavelength, m.lambda_cold, m.d_short, m.d_long, m.in_stopband, m.g_th, m.g_th_estimate, m.gamma, m.enhancement, m.alpha_m, m.S, m.g_peak_needed, m.ratio, m.main].map((v) => (v == null ? "" : v)).join(",") + "\n";
  download(`${slug()}_longitudinal_modes.csv`, t);
}

/* ------------------------------------------------------------------ wiring */
function switchTab(tab) { const b = $(`.tabs button[data-tab="${tab}"]`); if (b && !b.classList.contains("active")) b.click(); }
// a design edit makes the fit, the mode list and a side-mode field stale (the measured data stay loaded)
function msDesignChanged() { MS.fit = null; MS.cmp = null; MS.modes = null; MS.modeField = null; if ($("#ml-box")) { mlRender(); msUi(); } }
function initMeasured() {
  $("#ms-load").addEventListener("click", () => $("#ms-file").click());
  $("#ms-file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) msLoadFile(f); });
  $("#ms-part").addEventListener("change", busy(() => {
    const cb = $$(".r-part").find((c) => c.value === $("#ms-part").value); if (cb && !cb.checked) cb.checked = true;
    MS.fit = null; runRefl();
  }, "Comparing with the measurement…"));
  $("#ms-fit").addEventListener("click", busy(() => {
    if (!S.refl) runRefl();
    msCompare(true); msUi(); plotRefl();
    if (MS.fit) toast(`Best thickness scale s = ${fmt(MS.fit.scale, 6)}: RMS ΔR ${fmt(MS.cmp.rms, 3)} → ${fmt(MS.fit.rms_fit, 3)}. “Apply s” writes it into the design.`, false, 7000);
  }, "Fitting the thickness scale…"));
  $("#ms-apply").addEventListener("click", busy(msApply, "Applying the scale…"));
  $("#ms-clear").addEventListener("click", () => { MS.data = null; MS.cmp = null; MS.fit = null; msUi(); plotRefl(); });
  $("#ms-csv").addEventListener("click", () => (MS.data ? msCsv() : toast("Load a measured spectrum first.")));
  $("#ml-box").addEventListener("click", (e) => {
    if (e.target.closest("#ml-run")) withBusy(mlRun, "Finding the longitudinal modes…");
    else if (e.target.closest("#ml-csv")) mlCsv();
    else { const b = e.target.closest(".ml-field"); if (b) mlField(+b.dataset.k); }
  });
  msUi(); mlRender();
}
