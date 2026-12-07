/* Gain & Current tab (optional active-region model).
 * Self-contained: it only reads and writes S.design.active_region and shows S.analysis.results.active_model,
 * which the engine (vcsel_sim/gain.py) adds after the optical analysis when the model is switched on.
 * With the model off, nothing here changes any other result. Loaded after app.js and uses its globals. */

const AR = { cat: null };
const arEl = (id) => document.getElementById(id);
const AR_NUM = ["ar-ntr", "ar-ns", "ar-g0n", "ar-jtr", "ar-js", "ar-g0j", "ar-wellnm", "ar-a", "ar-b", "ar-c", "ar-d", "ar-bias", "ar-eps", "ar-g0", "ar-peak", "ar-fwhm", "ar-dldt", "ar-tref"];

function initActiveTab() {
  try { AR.cat = call("gain_catalog").curves; } catch (e) { AR.cat = []; toast(e.message, true); }
  const groups = {};
  for (const c of AR.cat) (groups[c.system] = groups[c.system] || []).push(c);
  arEl("ar-curve").innerHTML = Object.entries(groups).map(([g, cs]) => `<optgroup label="${esc(g)}-based">${cs.map((c) => `<option value="${c.key}">${esc(uniLabel(c.label))}</option>`).join("")}</optgroup>`).join("")
    + `<optgroup label="Other"><option value="custom">Custom (enter fit parameters)</option></optgroup>`;
  const all = ["ar-on", "ar-curve", "ar-jalt", "ar-route", "ar-spec-mode", "ar-shape", ...AR_NUM].map(arEl);
  all.forEach((el) => el.addEventListener("change", () => { arToDesign(); arSyncControls(); changed(); }));
  arEl("ar-csv").addEventListener("click", arCSV);
  arEl("ar-gmodel").addEventListener("change", () => { const am = S.analysis && S.analysis.results && S.analysis.results.active_model; if (am && !am.error) renderActive(); });
  arEl("ar-gview").addEventListener("change", () => { const am = S.analysis && S.analysis.results && S.analysis.results.active_model; if (am && !am.error) arPlots(am); });
  arEl("ar-fit-open").addEventListener("click", () => { const f = arEl("ar-fit"); f.style.display = f.style.display === "none" ? "" : "none"; });
  arEl("ar-fit-go").addEventListener("click", arFitPoints);
  arEl("ar-spec-load").addEventListener("click", () => arEl("ar-spec-file").click());
  arEl("ar-spec-file").addEventListener("change", arLoadSpectrum);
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
    abc: [num("ar-a") || 0, num("ar-b") || 0, num("ar-c") || 0], spectrum: arSpecSpec(num),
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
  const sp = a.spectrum || {};
  arEl("ar-spec-mode").value = sp.mode || "off"; AR.meas = sp.mode === "measured" || sp.lam ? { lam: sp.lam, g: sp.g, name: sp.name } : null;
  set("ar-peak", sp.peak_nm); set("ar-fwhm", sp.fwhm_nm); arEl("ar-shape").value = sp.shape === "lorentzian" ? "lorentzian" : "parabolic";
  set("ar-dldt", sp.dlam_dT); set("ar-tref", sp.T_ref ?? 23);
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
  const sm = arEl("ar-spec-mode").value;
  arEl("ar-spec-meas").style.display = sm === "measured" ? "" : "none";
  arEl("ar-spec-shape").style.display = sm === "shape" ? "" : "none";
  arEl("ar-spec-t").style.display = sm === "off" ? "none" : "";
  arEl("ar-spec-name").textContent = AR.meas && AR.meas.lam ? `${AR.meas.name || "spectrum"}: ${AR.meas.lam.length} points, ${fmt(Math.min(...AR.meas.lam), 4)}–${fmt(Math.max(...AR.meas.lam), 4)} nm` : "no spectrum loaded";
  const off = !arEl("ar-on").checked;
  $$("#tab-active .plot-opts").forEach((r, i) => { if (i > 0) r.style.opacity = off ? 0.55 : 1; });
}

function renderActive() {
  const out = arEl("ar-out"); if (!out) return;
  const on = !!(S.design && S.design.active_region && S.design.active_region.enabled);
  const am = S.analysis && S.analysis.results && S.analysis.results.active_model;
  if (!on || !am || am.error) arSpecPlot(null);
  if (!on) { out.innerHTML = `<p class="note">Off. Tick <b>Use the active-region model</b> to turn the threshold gain into carrier density, current density and current with a gain curve for one quantum well (Coldren, Tables 4.4 and 4.5). Nothing on this tab changes any other result.</p>`; arPlots(null); return; }
  if (!am) { out.innerHTML = `<p class="note">Run the analysis (▶ Analyze) first.</p>`; arPlots(null); return; }
  if (am.error) { out.innerHTML = `<p class="note" style="color:#c92a2a">${richText(am.error)}</p>`; arPlots(null); return; }
  const t = am.threshold, m = am.modulation || {};
  const rows = [
    ["Threshold", null],
    ["Threshold material gain g<sub>th</sub> (each well)", t.g_th, "cm⁻¹", "gain the mode needs, from the optical solution (Results tab)"],
    ...(t.spectrum && t.spectrum.mode !== "off" ? [
      ["Mode detuning from the gain peak", t.spectrum.detuning_nm, "nm", `λ<sub>las</sub> − λ<sub>peak</sub> (peak ${fmt(t.spectrum.peak_nm, 5)} nm)`],
      ["Spectral factor S", t.spectrum.S, "", "gain at λ<sub>las</sub> / peak gain"],
      ["Peak gain needed g<sub>th</sub>/S", t.g_peak, "cm⁻¹", "the gain curve is evaluated here"]] : []),
    ["Wells N<sub>w</sub> × thickness", `${t.n_wells} × ${fmt(t.well_nm, 4)}`, "nm", "active layers in the stack"],
    ["Threshold carrier density N<sub>th</sub>", t.N_th, "cm⁻³", "N = (N<sub>tr</sub> + N<sub>s</sub>) e<sup>g/g<sub>0N</sub></sup> − N<sub>s</sub>"],
    ["Differential gain a = dg/dN", t.a, "cm²", t.spectrum && t.spectrum.mode !== "off" ? "S g<sub>0N</sub> / (N<sub>th</sub> + N<sub>s</sub>), at λ<sub>las</sub>" : "g<sub>0N</sub> / (N<sub>th</sub> + N<sub>s</sub>)"],
    ["Current density per well J<sub>w</sub>", t.J_w, "A/cm²", t.route === "N" ? "q d (AN + BN² + CN³)" : "J = (J<sub>tr</sub> + J<sub>s</sub>) e<sup>g/g<sub>0J</sub></sup> − J<sub>s</sub>"],
    ["Transparency current density J<sub>tr</sub>", t.J_tr, "A/cm²", "N<sub>w</sub> J<sub>tr</sub> per well (current reaching the wells)"],
    ["Threshold current density J<sub>th</sub>", t.J_th, "A/cm²", "N<sub>w</sub> J<sub>w</sub>; Coldren's J = η<sub>i</sub>I/A, the current that reaches the wells"],
    ["Terminal current density I<sub>th</sub>/A", t.J_th_terminal, "A/cm²", "J<sub>th</sub> / η<sub>i</sub>"],
    ["Transparency current I<sub>tr</sub>", t.I_tr_mA, "mA", "J<sub>tr</sub> A / η<sub>i</sub>"],
    ["Threshold current I<sub>th</sub>", t.I_th_mA, "mA", "J<sub>th</sub> A / η<sub>i</sub>, A = πD²/4 (uniform current)"],
    ...((W) => W ? [
      ...(W.best_whole ? [["Lowest-J<sub>th</sub> whole number of wells", W.best_whole.n_wells, "", `searched 1–12 wells with the ${W.rolloff ? "roll-off" : "linear"} Γ; J<sub>th</sub> = ${fmt(W.best_whole.J_th, 4)} A/cm²`]] : []),
      ...(W.optimum_linear ? [["Optimum N<sub>w,opt</sub> with linear Γ (continuous)", W.optimum_linear.n_wells, "", `each well at its highest gain per unit current (tangent from the origin); reference value, ignores the roll-off`]] : [])] : [])(arWells(am)),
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
  const notes = (t.warnings || []).map(richText);
  if (!t.needs_abc && !t.area_um2) notes.push("Enter an aperture diameter to get I<sub>th</sub> and the modulation estimate.");
  if (t.I_th_mA && !m.f_R_GHz) notes.push("Enter a bias above I<sub>th</sub> for f<sub>R</sub> and f<sub>3dB</sub> at that current.");
  if (!t.a) notes.push("This curve has no carrier-density fit, so there is no differential gain or modulation estimate.");
  h += `<p class="note">Curve: <b>${richText(t.label)}</b>${t.J_kind ? `; current fit: ${richText(t.J_kind)}` : ""}. ${richText(t.ref)}. η<sub>i</sub> = ${fmt(t.eta_i, 3)}. Assumes ${t.n_wells} identical, equally pumped wells, ${t.spectrum && t.spectrum.mode !== "off" ? "a gain spectrum of fixed shape" : "the mode at the gain peak"}, uniform current and no heating; the modulation numbers are intrinsic upper bounds (no self-heating, transport or parasitics).</p>`;
  if (notes.length) h += `<p class="note" style="color:#c92a2a">${notes.join(" ")}</p>`;
  out.innerHTML = h;
  arPlots(am); arSpecPlot(am);
}

function arPlots(am) {
  const g = arEl("plot-ar-gain"), l = arEl("plot-ar-li");
  const show = (el, on) => { el.parentElement.style.display = on ? "" : "none"; if (!on) Plotly.purge(el); };
  if (!am || !am.threshold) { show(g, false); show(l, false); arWellsTable(null); return; }
  show(g, true);
  const t = am.threshold, key = arEl("ar-curve").value;
  const view = arEl("ar-gview").value;
  arEl("ar-gview").querySelectorAll("option").forEach((o) => { if (o.value !== "single") o.disabled = !am.wells; });
  arEl("ar-gmodel-l").style.display = view !== "single" && am.wells ? "" : "none";
  arWellsTable(view !== "single" && am.wells ? am : null);
  if (view !== "single" && am.wells) { arWellsPlot(g, am, view); arLIPlot(l, am, show); return; }
  g._autoLegend = false;
  // gain per well versus current density per well, with the operating point
  const c = AR.cat.find((x) => x.key === key);
  const routeN = t.route === "N";
  let J = null;
  if (key === "custom") { const a = S.design.active_region.curve.custom; J = routeN ? a.N : a.J; }
  else if (c) J = routeN ? c.N : ((arEl("ar-jalt").value === "J_alt" && c.J_alt) ? c.J_alt : c.J);
  // N route: plot gain versus carrier density (10^18 cm^-3), with the operating point at N_th
  const xOp = routeN ? (t.N_th != null ? t.N_th / 1e18 : null) : t.J_w;
  const tr = [];
  if (J && xOp != null) {
    const [Jtr, Js0, g0] = J.length === 3 ? J : [J[0], 0, J[1]];
    const Js = Js0 || 0, top = Math.max(3 * xOp, 4 * Jtr);
    const xs = [], ys = [];
    const gmax = g0 * Math.log((top + Js) / (Jtr + Js)), gmin = -0.5 * Math.max(gmax, t.g_peak ?? t.g_th);   // show the curve from just below transparency
    for (let k = 0; k <= 300; k++) { const x = Math.max(1e-6, top * k / 300); const v = g0 * Math.log((x + Js) / (Jtr + Js)); if (Number.isFinite(v) && v >= gmin) { xs.push(x); ys.push(v); } }
    tr.push({ x: xs, y: ys, name: routeN ? "g(N) per well" : "g(J) per well", line: { color: "#1f5fae", width: 2 } });
  }
  if (xOp != null) tr.push({ x: [xOp], y: [t.g_peak ?? t.g_th], mode: "markers", name: t.spectrum && t.spectrum.mode !== "off" ? `threshold: g<sub>th</sub>/S = ${fmt(t.g_peak, 4)} cm<sup>−1</sup>` : `threshold: g<sub>th</sub> = ${fmt(t.g_th, 4)} cm<sup>−1</sup>`, marker: { color: "#d9480f", size: 10 } });
  const ax = (title) => ({ title: { text: title }, showline: true, mirror: true, linecolor: "#444", ticks: "outside", gridcolor: "#eef1f5", zeroline: false });
  Plotly.react(g, tr, { font: PLOT_FONT, margin: { l: 64, r: 20, t: 30, b: 50 }, title: { text: routeN ? "Gain of one well vs carrier density" : "Gain of one well vs current density in that well", font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: ax(routeN ? "Carrier density N (10<sup>18</sup> cm<sup>−3</sup>)" : "Current density per well J<sub>w</sub> (A/cm<sup>2</sup>)"), yaxis: ax("Material gain (cm<sup>−1</sup>)"),
    legend: { x: 0.99, xanchor: "right", y: 0.03, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" } }, PLOT_CONFIG);
  arLIPlot(l, am, show);
}

// gain versus total current density J (reaching the wells) for several numbers of wells; the design's curve is
// highlighted. Modal view: Gamma_1 N_w S g with the mode's loss as a line (crossings = J_th). Material view: S g of
// each well with a marker at the gain each N_w needs.
const AR_NW_COLORS = ["#adb5bd", "#99e9f2", "#74c0fc", "#4dabf7", "#228be6", "#1864ab", "#0b3d75", "#5c940d"];
// the wells comparison for the chosen confinement model (roll-off when available, else linear)
function arWells(am) {
  const m = arEl("ar-gmodel") ? arEl("ar-gmodel").value : "rolloff";
  return m === "linear" ? (am.wells_linear || am.wells) : am.wells;
}
function arWellsPlot(el, am, view) {
  const W = arWells(am), t = am.threshold, modal = view === "modal";
  const det = W.S !== 1 ? " at λ<sub>las</sub>" : "";
  const tr = [];
  W.curves.forEach((c, i) => {
    tr.push({ x: c.J, y: modal ? c.modal : c.g_mode, mode: "lines", name: `N<sub>w</sub> = ${c.n_wells}${c.design ? " (design)" : ""}`, showlegend: false,
      line: c.design ? { color: "#d9480f", width: 3.2 } : { color: AR_NW_COLORS[i % AR_NW_COLORS.length], width: 1.6 }, legendrank: c.design ? 1 : 10 + c.n_wells,
      hovertemplate: `N<sub>w</sub> = ${c.n_wells}<br>J = %{x:.4g} A/cm²<br>${modal ? "Γg" : "g"} = %{y:.4g} cm⁻¹<extra></extra>` });
  });
  const th = W.thresholds.filter((x) => Number.isFinite(x.J_th) && x.J_th <= W.J_max);
  tr.push({ x: th.map((x) => x.J_th), y: th.map((x) => (modal ? W.loss_modal : x.g_mode)), mode: "markers", name: "threshold of each N<sub>w</sub>", showlegend: false,
    marker: { color: th.map((x) => (x.design ? "#d9480f" : "#1f5fae")), size: th.map((x) => (x.design ? 11 : 7)), line: { color: "#fff", width: 1 } },
    hovertemplate: "J<sub>th</sub> = %{x:.4g} A/cm²<extra></extra>" });
  const shapes = [];
  if (modal) shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: W.loss_modal, y1: W.loss_modal, line: { color: "#495057", dash: "dash", width: 1.2 } });
  const ax = (title) => ({ title: { text: title }, showline: true, mirror: true, linecolor: "#444", ticks: "outside", gridcolor: "#eef1f5", zeroline: true, zerolinecolor: "#ced4da" });
  el._autoLegend = false;
  // small N_w label at the right end of each curve (no legend; Gamma and J_th are in the table below)
  const ys0 = tr.flatMap((x) => x.y).filter(Number.isFinite), ymax0 = Math.max(...ys0, modal ? W.loss_modal : 0);
  const ends = W.curves.filter((c) => c.J.length).map((c) => {
    const k = c.J.length - 1;
    return { c, x: Math.min(c.J[k], W.J_max), y: (modal ? c.modal : c.g_mode)[k] };
  }).sort((a, b) => a.y - b.y);
  const gap = 0.055 * 1.23 * ymax0;                       // keep end labels about one text line apart
  for (let i = 1; i < ends.length; i++) ends[i].ly = Math.max(ends[i].y, (ends[i - 1].ly ?? ends[i - 1].y) + gap);
  if (ends.length) ends[0].ly = ends[0].y;
  const top = 1.08 * ymax0, over = Math.max(0, ends.length ? ends[ends.length - 1].ly - top : 0);
  const annotations = ends.map((e) => ({ x: e.x, y: e.ly - over, text: `${e.c.n_wells}`, showarrow: false, xanchor: "left", xshift: 4,
    font: { size: 11, color: e.c.design ? "#d9480f" : "#1f3a5f" } }));
  annotations.push({ xref: "paper", yref: "paper", x: 1, y: 1, xanchor: "left", yanchor: "bottom", xshift: 1, yshift: 9, text: "N<sub>w</sub>", showarrow: false, font: { size: 11, color: "#495057" } });
  const ys = tr.flatMap((x) => x.y).filter(Number.isFinite), ymax = Math.max(...ys, modal ? W.loss_modal : 0);
  Plotly.react(el, tr, { font: PLOT_FONT, margin: { l: 76, r: 30, t: 30, b: 50 }, annotations, showlegend: false,
    title: { text: modal ? `Modal gain vs current density (dashed: cavity loss Γg<sub>th</sub> = ${fmt(W.loss_modal, 4)} cm⁻¹)` : `Material gain per well${det} vs current density`, font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: { ...ax("Current density reaching the wells J (A/cm²)"), range: [0, W.J_max] },
    yaxis: { ...ax(modal ? `Modal gain Γg (cm⁻¹)` : `Material gain g (cm⁻¹)`), title: { text: modal ? `Modal gain Γg (cm⁻¹)` : `Material gain g (cm⁻¹)`, standoff: 8 }, automargin: true, range: [Math.min(0, -0.15 * ymax), 1.08 * ymax] },
    shapes, legend: { x: 0.99, xanchor: "right", y: 0.03, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" } }, PLOT_CONFIG);
}

// compact table under the wells plot: N_w, Gamma, peak gain per well, J_th
function arWellsTable(am) {
  const box = arEl("ar-nw-table"); if (!box) return;
  const W = am && arWells(am);
  if (!W) { box.innerHTML = ""; box.style.display = "none"; return; }
  const t = am.threshold, cm = W.confinement_model;
  const how = W.rolloff ? `Γ from the standing-wave roll-off (pitch ${fmt(cm.pitch_nm, 4)} nm, ${Math.abs(cm.offset_nm) < 0.05 ? "wells centered on the |E|<sup>2</sup> peak" : `wells centered ${Math.abs(cm.offset_nm).toPrecision(3)} nm from the |E|<sup>2</sup> peak`}); exact only for the design's ${t.n_wells}.`
    : `Γ linear: N<sub>w</sub>Γ<sub>1</sub>, Γ<sub>1</sub> = ${W.gamma_1.toPrecision(3)}.`;
  box.style.display = "";
  box.innerHTML = `<table class="nw-table"><thead><tr><th>N<sub>w</sub></th><th>Γ</th><th>g<sub>peak</sub> per well (cm⁻¹)</th><th>J<sub>th</sub> (A/cm²)</th></tr></thead><tbody>`
    + W.thresholds.map((x) => `<tr${x.design ? ' class="design"' : ""}${W.best_whole && x.n_wells === W.best_whole.n_wells ? ' title="lowest J_th"' : ""}><td>${x.n_wells}${x.design ? " (design)" : ""}${W.best_whole && x.n_wells === W.best_whole.n_wells ? " ★" : ""}</td><td>${x.gamma.toPrecision(3)}</td><td>${Math.round(x.g_peak)}</td><td>${Number.isFinite(x.J_th) ? Number(x.J_th.toPrecision(4)).toLocaleString("en-US") : "—"}</td></tr>`).join("")
    + `</tbody></table><p class="hint">${how} ★ lowest J<sub>th</sub>.</p>`;
}

function arLIPlot(l, am, show) {
  const ax = (title) => ({ title: { text: title }, showline: true, mirror: true, linecolor: "#444", ticks: "outside", gridcolor: "#eef1f5", zeroline: false });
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

// gain-spectrum settings for the design (the measured spectrum itself is stored with the design)
function arSpecSpec(num) {
  const mode = arEl("ar-spec-mode").value;
  const sp = { mode, dlam_dT: num("ar-dldt"), T_ref: num("ar-tref") ?? 23 };
  if (mode === "shape") Object.assign(sp, { peak_nm: num("ar-peak"), fwhm_nm: num("ar-fwhm"), shape: arEl("ar-shape").value });
  if (AR.meas && AR.meas.lam) Object.assign(sp, { lam: AR.meas.lam, g: AR.meas.g, name: AR.meas.name });
  if (mode === "shape" && (sp.peak_nm == null || !(sp.fwhm_nm > 0))) sp.mode = "off";       // incomplete: treat as off
  if (mode === "measured" && !(AR.meas && AR.meas.lam)) sp.mode = "off";
  return sp;
}
function arLoadSpectrum(e) {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    let L = [], G = [];
    for (const line of String(rd.result).split(/\r?\n/)) {
      const v = line.trim().split(/[\s,;]+/).map(Number);
      if (v.length >= 2 && Number.isFinite(v[0]) && Number.isFinite(v[1])) { L.push(v[0]); G.push(v[1]); }
    }
    if (L.length < 3) { toast("The file needs at least three rows of wavelength (nm), gain.", true); return; }
    if (L.length > 1000) { const k = Math.ceil(L.length / 1000); L = L.filter((_, i) => i % k === 0); G = G.filter((_, i) => i % k === 0); }
    AR.meas = { lam: L, g: G, name: f.name };
    arEl("ar-spec-mode").value = "measured";
    arToDesign(); arSyncControls(); changed();
    toast(`Loaded ${L.length} points from ${f.name}.`);
  };
  rd.readAsText(f); e.target.value = "";
}
function arSpecPlot(am) {
  const el = arEl("plot-ar-spec"), t = am && am.threshold, sp = t && t.spectrum;
  const show = (on) => { el.parentElement.style.display = on ? "" : "none"; if (!on) Plotly.purge(el); };
  if (!sp || sp.mode === "off") { show(false); return; }
  show(true);
  const cfg = S.design.active_region.spectrum, sh = sp.shift_nm || 0; let xs = [], ys = [];
  if (sp.mode === "measured") { const gp = Math.max(...cfg.g); xs = cfg.lam.map((l) => l + sh); ys = cfg.g.map((g) => g / gp); }
  else {
    const w = sp.fwhm_nm, lp = sp.peak_nm;
    for (let k = 0; k <= 200; k++) { const l = lp - 1.5 * w + 3 * w * k / 200, u = 2 * (l - lp) / w; xs.push(l); ys.push(sp.shape === "lorentzian" ? 1 / (1 + u * u) : 1 - 0.5 * u * u); }
  }
  const lam = S.analysis.results.wavelength;
  const ax = (title) => ({ title: { text: title }, showline: true, mirror: true, linecolor: "#444", ticks: "outside", gridcolor: "#eef1f5", zeroline: true, zerolinecolor: "#ced4da" });
  Plotly.react(el, [{ x: xs, y: ys, name: sp.mode === "measured" ? "measured, normalized" : `${sp.shape} model`, line: { color: "#1f5fae", width: 2 } },
    { x: [lam], y: [sp.S], mode: "markers", name: `mode: S = ${fmt(sp.S, 4)}`, marker: { color: "#d9480f", size: 10 } }],
    { font: PLOT_FONT, margin: { l: 64, r: 20, t: 30, b: 50 }, title: { text: `Gain spectrum (peak ${fmt(sp.peak_nm, 5)} nm${sh ? `, shifted ${fmt(sh, 3)} nm for T` : ""})`, font: { size: 13 }, x: 0.01, xanchor: "left" },
      xaxis: ax("Wavelength (nm)"), yaxis: { ...ax("Gain / peak gain"), range: [Math.max(-1, Math.min(...ys, 0) - 0.05), 1.08] },
      shapes: [{ type: "line", x0: lam, x1: lam, yref: "paper", y0: 0, y1: 1, line: { color: "#d9480f", dash: "dot", width: 1 } }],
      legend: { x: 0.99, xanchor: "right", y: 0.03, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" } }, PLOT_CONFIG);
}
