/* Gain & Current tab (optional active-region model).
 * Self-contained: it only reads and writes S.design.active_region and shows S.analysis.results.active_model,
 * which the engine (vcsel_sim/gain.py) adds after the optical analysis when the model is switched on.
 * With the model off, nothing here changes any other result. Loaded after app.js and uses its globals. */

const AR = { cat: null };
const arEl = (id) => document.getElementById(id);
const AR_NUM = ["ar-ntr", "ar-ns", "ar-g0n", "ar-jtr", "ar-js", "ar-g0j", "ar-wellnm", "ar-a", "ar-b", "ar-c", "ar-d", "ar-bias", "ar-eps", "ar-g0"];

function initActiveTab() {
  try { AR.cat = call("gain_catalog").curves; } catch (e) { AR.cat = []; toast(e.message, true); }
  const groups = {};
  for (const c of AR.cat) (groups[c.system] = groups[c.system] || []).push(c);
  arEl("ar-curve").innerHTML = Object.entries(groups).map(([g, cs]) => `<optgroup label="${esc(g)}-based">${cs.map((c) => `<option value="${c.key}">${esc(c.label)}</option>`).join("")}</optgroup>`).join("")
    + `<optgroup label="Other"><option value="custom">Custom (enter fit parameters)</option></optgroup>`;
  const all = ["ar-on", "ar-curve", "ar-jalt", "ar-route", ...AR_NUM].map(arEl);
  all.forEach((el) => el.addEventListener("change", () => { arToDesign(); arSyncControls(); changed(); }));
  arEl("ar-csv").addEventListener("click", arCSV);
  arEl("ar-fit-open").addEventListener("click", () => { const f = arEl("ar-fit"); f.style.display = f.style.display === "none" ? "" : "none"; });
  arEl("ar-fit-go").addEventListener("click", arFitPoints);
  // one η_i for the whole program: this box is the Results tab's box
  arEl("ar-eta").value = $("#eta-i").value;
  arEl("ar-eta").addEventListener("change", () => { $("#eta-i").value = arEl("ar-eta").value; $("#eta-i").dispatchEvent(new Event("change")); });
  $("#eta-i").addEventListener("change", () => { arEl("ar-eta").value = $("#eta-i").value; });
  arFromDesign();
}

// controls -> S.design.active_region
function arToDesign() {
  if (!S.design) return;
  const num = (id) => { const v = arEl(id).value.trim(); return v === "" ? null : Number(v); };
  const key = arEl("ar-curve").value;
  const curve = key === "custom"
    ? { custom: { label: "Custom gain curve", well_nm: num("ar-wellnm"),
        N: num("ar-ntr") != null && num("ar-g0n") != null ? [num("ar-ntr"), num("ar-ns") || 0, num("ar-g0n")] : null,
        J: num("ar-jtr") != null && num("ar-g0j") != null ? [num("ar-jtr"), num("ar-js") || 0, num("ar-g0j")] : null } }
    : { key, current: arEl("ar-jalt").value };
  S.design.active_region = { enabled: arEl("ar-on").checked, curve, route: arEl("ar-route").value,
    abc: [num("ar-a") || 0, num("ar-b") || 0, num("ar-c") || 0],
    diameter_um: num("ar-d"), bias_mA: num("ar-bias"), eps: num("ar-eps") ?? 1.5e-17, gamma0: (num("ar-g0") || 0) * 1e9 };
}

// S.design.active_region -> controls (on load)
function arFromDesign() {
  const a = (S.design && S.design.active_region) || {};
  const set = (id, v) => { arEl(id).value = v == null ? "" : v; };
  arEl("ar-on").checked = !!a.enabled;
  const c = a.curve || {};
  if (c.custom) {
    arEl("ar-curve").value = "custom";
    const N = c.custom.N || [], J = c.custom.J || [];
    set("ar-ntr", N[0]); set("ar-ns", N[1]); set("ar-g0n", N[2]); set("ar-jtr", J[0]); set("ar-js", J[1]); set("ar-g0j", J[2]); set("ar-wellnm", c.custom.well_nm);
  } else {
    arEl("ar-curve").value = c.key || arDefaultCurve();
    arEl("ar-jalt").value = c.current === "J_alt" ? "J_alt" : "J";
  }
  arEl("ar-route").value = a.route === "N" ? "N" : "J";
  const abc = a.abc || [];
  set("ar-a", abc[0] || ""); set("ar-b", abc[1] || ""); set("ar-c", abc[2] || "");
  set("ar-d", a.diameter_um); set("ar-bias", a.bias_mA);
  set("ar-eps", a.eps ?? 1.5e-17); set("ar-g0", a.gamma0 ? a.gamma0 / 1e9 : 0);
  arSyncControls();
}

// a sensible first choice for the design's wavelength (the user picks the actual curve)
function arDefaultCurve() {
  const lam = S.design?.design_wavelength || 980;
  if (lam < 600) return "ingan_25A_ryu";
  if (lam > 1200) return "ingaas_inp_60A_0";
  if (lam < 900) return "gaas_algaas_80A";
  return "ingaas_gaas_80A";
}

function arSyncControls() {
  const key = arEl("ar-curve").value, c = AR.cat.find((x) => x.key === key);
  arEl("ar-custom").style.display = key === "custom" ? "" : "none";
  if (key !== "custom") arEl("ar-fit").style.display = "none";
  arEl("ar-jalt-l").style.display = c && c.J_alt ? "" : "none";
  arEl("ar-abc").style.display = arEl("ar-route").value === "N" ? "" : "none";
  const off = !arEl("ar-on").checked;
  $$("#tab-active .plot-opts").forEach((r, i) => { if (i > 0) r.style.opacity = off ? 0.55 : 1; });
}

function renderActive() {
  const out = arEl("ar-out"); if (!out) return;
  const on = !!(S.design && S.design.active_region && S.design.active_region.enabled);
  const am = S.analysis && S.analysis.results && S.analysis.results.active_model;
  if (!on) { out.innerHTML = `<p class="note">Off. Tick <b>Use the active-region model</b> to turn the threshold gain into carrier density, current density and current with a gain curve for one quantum well (Coldren, Tables 4.4 and 4.5). Nothing on this tab changes any other result.</p>`; arPlots(null); return; }
  if (!am) { out.innerHTML = `<p class="note">Run the analysis (▶ Analyze) first.</p>`; arPlots(null); return; }
  if (am.error) { out.innerHTML = `<p class="note" style="color:#c92a2a">${esc(am.error)}</p>`; arPlots(null); return; }
  const t = am.threshold, m = am.modulation || {};
  const rows = [
    ["Threshold", null],
    ["Threshold material gain g<sub>th</sub> (each well)", t.g_th, "cm⁻¹", "from the optical solution (Results tab)"],
    ["Wells N<sub>w</sub> × thickness", `${t.n_wells} × ${fmt(t.well_nm, 4)}`, "nm", "active layers in the stack"],
    ["Threshold carrier density N<sub>th</sub>", t.N_th, "cm⁻³", "N = (N<sub>tr</sub> + N<sub>s</sub>) e<sup>g/g<sub>0N</sub></sup> − N<sub>s</sub>"],
    ["Differential gain a = dg/dN", t.a, "cm²", "g<sub>0N</sub> / (N<sub>th</sub> + N<sub>s</sub>)"],
    ["Current density per well J<sub>w</sub>", t.J_w, "A/cm²", t.route === "N" ? "q d (AN + BN² + CN³)" : "J = (J<sub>tr</sub> + J<sub>s</sub>) e<sup>g/g<sub>0J</sub></sup> − J<sub>s</sub>"],
    ["Transparency current density J<sub>tr</sub>", t.J_tr, "A/cm²", "N<sub>w</sub> J<sub>tr</sub> per well (current reaching the wells)"],
    ["Threshold current density J<sub>th</sub>", t.J_th, "A/cm²", "N<sub>w</sub> J<sub>w</sub>; Coldren's J = η<sub>i</sub>I/A, the current that reaches the wells"],
    ["Terminal current density I<sub>th</sub>/A", t.J_th_terminal, "A/cm²", "J<sub>th</sub> / η<sub>i</sub>"],
    ["Transparency current I<sub>tr</sub>", t.I_tr_mA, "mA", "J<sub>tr</sub> A / η<sub>i</sub>"],
    ["Threshold current I<sub>th</sub>", t.I_th_mA, "mA", "J<sub>th</sub> A / η<sub>i</sub>, A = πD²/4 (uniform current)"],
    ["Slope efficiency (total)", t.slope_W_per_A, "W/A", "η<sub>i</sub> × (output / total round-trip loss) × hν/q"],
    ["Modulation (first order, intrinsic)", null],
    ["D-factor", m.D_GHz_per_sqrt_mA, "GHz/√mA", "f<sub>R</sub> = D √(I − I<sub>th</sub>) without gain compression"],
    ["K-factor", m.K_ns, "ns", "4π² (τ<sub>p</sub> + ε / v<sub>g</sub>a)"],
    ["Relaxation resonance f<sub>R</sub> at bias", m.f_R_GHz, "GHz", "ω<sub>R</sub>² = v<sub>g</sub> a N<sub>p</sub> / τ<sub>p</sub>, a = a<sub>0</sub>/(1 + εN<sub>p</sub>)"],
    ["Damping γ at bias", m.gamma_per_ns, "ns⁻¹", "K f<sub>R</sub>² + γ<sub>0</sub>"],
    ["f<sub>3dB</sub> at bias", m.f3dB_GHz, "GHz", "Coldren Fig. 5.4: ω<sub>3dB</sub>² = ω<sub>P</sub>² + √(ω<sub>P</sub>⁴ + ω<sub>R</sub>⁴)"],
    ["Damping-limited f<sub>3dB,max</sub>", m.f3dB_max_GHz, "GHz", "2√2 π / K"],
  ];
  let h = `<table class="t res-table"><thead><tr><th>Quantity</th><th class="r">Value</th><th>Unit</th><th>Definition</th></tr></thead><tbody>`;
  for (const [lab, v, u, def] of rows) {
    if (v === null) { h += `<tr class="sec"><td colspan="4">${lab}</td></tr>`; continue; }
    h += `<tr><td>${lab}</td><td class="n">${typeof v === "number" ? fmt(v, 5) : v == null ? "—" : v}</td><td>${u || ""}</td><td class="def">${def || ""}</td></tr>`;
  }
  h += `</tbody></table>`;
  const notes = [...(t.warnings || [])];
  if (!t.I_th_mA) notes.push("Enter an aperture diameter to get I<sub>th</sub> and the modulation estimate.");
  if (t.I_th_mA && !m.f_R_GHz) notes.push("Enter a bias above I<sub>th</sub> for f<sub>R</sub> and f<sub>3dB</sub> at that current.");
  if (!t.a) notes.push("This curve has no carrier-density fit, so there is no differential gain or modulation estimate.");
  h += `<p class="note">Curve: <b>${esc(t.label)}</b>${t.J_kind ? `; current fit: ${esc(t.J_kind)}` : ""}. ${esc(t.ref)}. η<sub>i</sub> = ${fmt(t.eta_i, 3)}. Assumes ${t.n_wells} identical, equally pumped wells, gain at the gain peak, uniform current and no heating; the modulation numbers are intrinsic upper bounds (no self-heating, transport or parasitics).</p>`;
  if (notes.length) h += `<p class="note" style="color:#c92a2a">${notes.join(" ")}</p>`;
  out.innerHTML = h;
  arPlots(am);
}

function arPlots(am) {
  const g = arEl("plot-ar-gain"), l = arEl("plot-ar-li");
  const show = (el, on) => { el.parentElement.style.display = on ? "" : "none"; if (!on) Plotly.purge(el); };
  if (!am || !am.threshold) { show(g, false); show(l, false); return; }
  show(g, true);
  const t = am.threshold, key = arEl("ar-curve").value;
  // gain per well versus current density per well, with the operating point
  const c = AR.cat.find((x) => x.key === key);
  let J = null;
  if (key === "custom") { const a = S.design.active_region.curve.custom; J = a.J; }
  else if (c) J = (arEl("ar-jalt").value === "J_alt" && c.J_alt) ? c.J_alt : c.J;
  const tr = [];
  if (J) {
    const [Jtr, Js0, g0] = J.length === 3 ? J : [J[0], 0, J[1]];
    const Js = Js0 || 0, top = Math.max(3 * t.J_w, 4 * Jtr);
    const xs = [], ys = [];
    const gmax = g0 * Math.log((top + Js) / (Jtr + Js)), gmin = -0.5 * Math.max(gmax, t.g_th);   // show the curve from just below transparency
    for (let k = 0; k <= 300; k++) { const x = Math.max(1e-6, top * k / 300); const v = g0 * Math.log((x + Js) / (Jtr + Js)); if (Number.isFinite(v) && v >= gmin) { xs.push(x); ys.push(v); } }
    tr.push({ x: xs, y: ys, name: "g(J) per well", line: { color: "#1f5fae", width: 2 } });
  }
  tr.push({ x: [t.J_w], y: [t.g_th], mode: "markers", name: `threshold: g<sub>th</sub> = ${fmt(t.g_th, 4)} cm⁻¹`, marker: { color: "#d9480f", size: 10 } });
  const ax = (title) => ({ title: { text: title }, showline: true, mirror: true, linecolor: "#444", ticks: "outside", gridcolor: "#eef1f5", zeroline: false });
  Plotly.react(g, tr, { font: PLOT_FONT, margin: { l: 64, r: 20, t: 30, b: 50 }, title: { text: "Gain of one well vs current density in that well", font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: ax("Current density per well J<sub>w</sub> (A/cm²)"), yaxis: ax("Material gain (cm⁻¹)"),
    legend: { x: 0.99, xanchor: "right", y: 0.03, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" } }, PLOT_CONFIG);
  const cv = am.curves;
  if (!cv) { show(l, false); return; }
  show(l, true);
  const bias = am.modulation && am.modulation.I_mA;
  Plotly.react(l, [
    { x: cv.I_mA, y: cv.P_mW, name: "Output power (ideal L-I)", line: { color: "#2b8a3e", width: 2 } },
    { x: cv.I_mA, y: cv.f_R_GHz, name: "f<sub>R</sub>", yaxis: "y2", line: { color: "#1f5fae", width: 2 } },
    { x: cv.I_mA, y: cv.f3dB_GHz, name: "f<sub>3dB</sub> (intrinsic)", yaxis: "y2", line: { color: "#d9480f", width: 2, dash: "dash" } },
  ], { font: PLOT_FONT, margin: { l: 64, r: 64, t: 30, b: 50 }, title: { text: "Above threshold (first order, no heating)", font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: ax("Current (mA)"), yaxis: ax("Power (mW)"), yaxis2: { ...ax("Frequency (GHz)"), overlaying: "y", side: "right", mirror: false },
    shapes: bias ? [{ type: "line", x0: bias, x1: bias, yref: "paper", y0: 0, y1: 1, line: { color: "#868e96", dash: "dot", width: 1 } }] : [],
    legend: { x: 0.01, xanchor: "left", y: 0.98, yanchor: "top", bgcolor: "rgba(255,255,255,0.85)" } }, PLOT_CONFIG);
}

function arCSV() {
  const am = S.analysis && S.analysis.results && S.analysis.results.active_model;
  if (!am || !am.threshold) { toast("Nothing to export: turn the model on and run the analysis.", true); return; }
  let s = "# Gain & Current (first order)\nquantity,value\n";
  for (const [k, v] of Object.entries(am.threshold)) if (typeof v === "number" || typeof v === "string") s += `${k},${typeof v === "string" ? '"' + v.replace(/"/g, "'") + '"' : v}\n`;
  for (const [k, v] of Object.entries(am.modulation || {})) if (typeof v === "number") s += `${k},${v}\n`;
  if (am.curves) {
    s += "\nI_mA,P_mW,f_R_GHz,f3dB_GHz\n";
    am.curves.I_mA.forEach((I, i) => { s += `${I},${am.curves.P_mW[i]},${am.curves.f_R_GHz[i]},${am.curves.f3dB_GHz[i]}\n`; });
  }
  download(`${(S.design.name || "vcsel").replace(/[^\w.-]+/g, "_")}_gain_current.csv`, s);
}

// Fit the custom curve's N or J parameters to pasted (density, gain) points: three-parameter least squares,
// with the two-parameter fit shown alongside so the user can choose
function arFitPoints() {
  const x = [], g = [];
  for (const line of arEl("ar-fit-text").value.split(/\r?\n/)) {
    const v = line.trim().split(/[\s,;]+/).map(Number);
    if (v.length >= 2 && Number.isFinite(v[0]) && Number.isFinite(v[1])) { x.push(v[0]); g.push(v[1]); }
  }
  let r; try { r = call("fit_gain_points", JSON.stringify({ x, g })); } catch (e) { arEl("ar-fit-out").textContent = e.message; return; }
  const kind = arEl("ar-fit-kind").value, [Xtr, Xs, g0] = r.fit;
  const ids = kind === "N" ? ["ar-ntr", "ar-ns", "ar-g0n"] : ["ar-jtr", "ar-js", "ar-g0j"];
  [Xtr, Xs, g0].forEach((v, i) => { arEl(ids[i]).value = +v.toPrecision(5); });
  const u = kind === "N" ? "×10¹⁸ cm⁻³" : "A/cm²";
  arEl("ar-fit-out").innerHTML = `${x.length} points. Three-parameter: ${kind}<sub>tr</sub> = ${fmt(Xtr, 4)}, ${kind}<sub>s</sub> = ${fmt(Xs, 4)} ${u}, g<sub>0</sub> = ${fmt(g0, 4)} cm⁻¹, rms error ${fmt(r.rms, 3)} cm⁻¹ (entered above).`
    + ` Two-parameter: ${kind}<sub>tr</sub> = ${fmt(r.two[0], 4)}, g<sub>0</sub> = ${fmt(r.two[1], 4)}, rms ${fmt(r.rms_two, 3)} cm⁻¹.`;
  arToDesign(); arSyncControls(); changed();
}
