(() => {
  "use strict";

  const state = {
    results: null,
    history: null,
    alerts: null,
    charts: {},
    compMode: "core",
    recallSource: "real",
    featSource: "real",
    schemaMode: "synthetic",
    whyModel: "synthetic",
    lastCompare: null,
    lastSpectrum: null,
    livePoints: [],
    replayAbort: null,
    samples: [],
    sampleSort: { col: "idx", dir: "asc" },
    overviewRows: [],
  };

  const FEATURE_GROUPS = {
    vibration: new Set([
      "vib_rms", "vib_peak", "vib_crest", "vib_kurtosis", "vib_skew",
      "vib_band_low", "vib_band_high", "vib_centroid", "vib_entropy", "vib_dom_freq",
    ]),
    current: new Set([
      "cur_rms", "cur_unbalance", "cur_thd", "cur_sideband_ratio",
    ]),
    voltage: new Set(["volt_unbalance"]),
    extended: new Set([
      "shaft_hz", "vib_h1", "vib_h2", "vib_h3", "vib_bpfo_band", "vib_bpfi_band",
    ]),
  };

  const METRIC_TIPS = {
    roc_auc: "ROC AUC: threshold-free area under the ROC curve measuring ranking separation between anomalous and healthy windows.",
    balanced_accuracy: "Balanced accuracy = (fault recall + 1 - healthy false-alarm rate) / 2. Headline metric because F1 stays high when faults dominate.",
    recall: "Fault recall (sensitivity): share of true anomalous windows flagged as anomalous.",
    precision: "Precision: share of windows flagged anomalous that are true fault windows.",
    f1: "F1 score: harmonic mean of precision and recall for the anomalous class.",
    healthy_false_alarm: "Healthy false-alarm rate: share of true healthy windows wrongly flagged as anomalous.",
    unseen_cv: "Unseen-conditions CV: GroupKFold(5) by condition (fault|severity|speed) so every scored window comes from an unseen condition.",
    seen_cv: "Seen-conditions CV: StratifiedKFold(5) over windows; conditions repeat across folds (optimistic reference).",
    heldout_test: "Held-out test: GroupShuffleSplit on 30% of simulated conditions, separate from CV.",
  };

  // ---------------------------------------------------------------------------
  // Helpers (Zero console errors on missing files / network errors)
  // ---------------------------------------------------------------------------
  async function fetchJsonSafe(url, opts = undefined) {
    try {
      const res = await fetch(url, { cache: "no-store", ...opts });
      let data = null;
      try {
        data = await res.json();
      } catch {
        data = null;
      }
      if (!res.ok) {
        return { ok: false, status: res.status, detail: data?.detail || data?.error || `HTTP ${res.status}`, data };
      }
      return { ok: true, status: res.status, data };
    } catch {
      return { ok: false, status: 0, detail: "Request failed" };
    }
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtPct(v) {
    if (typeof v !== "number" || Number.isNaN(v)) return "not reported";
    return `${(v * 100).toFixed(1)}%`;
  }

  function fmtMetric(v, digits = 3) {
    if (typeof v !== "number" || Number.isNaN(v)) return "not reported";
    return v.toFixed(digits);
  }

  function fmtInt(v) {
    if (typeof v !== "number" || Number.isNaN(v)) return "not reported";
    return v.toLocaleString("en-US");
  }

  function getCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function themeColors() {
    return {
      text: getCssVar("--text") || "#1b2129",
      muted: getCssVar("--text-muted") || "#4e5968",
      border: getCssVar("--border") || "#d0d7de",
      surface: getCssVar("--surface") || "#ffffff",
      normal: getCssVar("--accent-normal") || "#0f766e",
      real: getCssVar("--accent-real") || "#1d4ed8",
      anomaly: getCssVar("--accent-anomaly") || "#b91c1c",
      sim: getCssVar("--accent-sim") || "#9a5204",
      ftVib: getCssVar("--ft-vib") || "#0f766e",
      ftCur: getCssVar("--ft-cur") || "#1d4ed8",
      ftVolt: getCssVar("--ft-volt") || "#7c3aed",
      ftExt: getCssVar("--ft-ext") || "#b45309",
      ftCh: getCssVar("--ft-ch") || "#475569",
    };
  }

  function setPlaceholder(el, msg) {
    if (!el) return;
    el.innerHTML = `<div class="panel-placeholder">${esc(msg)}</div>`;
  }

  function ensureCanvas(wrapId, canvasId, ariaLabel = "") {
    const wrap = document.getElementById(wrapId);
    if (!wrap) return null;
    let canvas = document.getElementById(canvasId);
    if (!canvas) {
      wrap.innerHTML = `<canvas id="${esc(canvasId)}" aria-label="${esc(ariaLabel)}"></canvas>`;
      canvas = document.getElementById(canvasId);
    }
    return { wrap, canvas };
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function makeChart(key, canvasId, wrapId, config) {
    destroyChart(key);
    const els = ensureCanvas(wrapId, canvasId);
    if (!els) return null;
    if (typeof window.Chart !== "function") {
      setPlaceholder(els.wrap, "Chart.js library unavailable.");
      return null;
    }
    const ctx = els.canvas.getContext("2d");
    const chart = new window.Chart(ctx, config);
    state.charts[key] = chart;
    return chart;
  }

  function tipButton(key, label = "?") {
    const text = METRIC_TIPS[key];
    if (!text) return "";
    return `<button type="button" class="metric-tip" data-tip="${esc(text)}" aria-label="${esc(text)}">${esc(label)}</button>`;
  }

  function getFeatureType(name) {
    if (/^ch[1-5]_/.test(name)) return "per-channel";
    if (FEATURE_GROUPS.vibration.has(name)) return "vibration";
    if (FEATURE_GROUPS.current.has(name)) return "current";
    if (FEATURE_GROUPS.voltage.has(name)) return "voltage";
    if (FEATURE_GROUPS.extended.has(name)) return "extended";
    return "vibration";
  }

  // ---------------------------------------------------------------------------
  // Theme & Tooltips
  // ---------------------------------------------------------------------------
  function initThemeControls() {
    const buttons = document.querySelectorAll("[data-theme-choice]");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const choice = btn.dataset.themeChoice;
        if (choice === "system") {
          document.documentElement.removeAttribute("data-theme");
        } else {
          document.documentElement.setAttribute("data-theme", choice);
        }
        buttons.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderAllCharts();
      });
    });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      if (typeof mq.addEventListener === "function") {
        mq.addEventListener("change", () => renderAllCharts());
      }
    }
  }

  function initTooltips() {
    const tipEl = document.getElementById("floating-tooltip");
    if (!tipEl) return;

    function showTip(target) {
      const msg = target.getAttribute("data-tip");
      if (!msg) return;
      tipEl.textContent = msg;
      tipEl.hidden = false;
      const rect = target.getBoundingClientRect();
      const top = Math.max(8, rect.top - tipEl.offsetHeight - 8);
      const left = Math.min(window.innerWidth - tipEl.offsetWidth - 12, Math.max(12, rect.left));
      tipEl.style.top = `${top}px`;
      tipEl.style.left = `${left}px`;
    }

    function hideTip() {
      tipEl.hidden = true;
    }

    document.addEventListener("mouseover", (e) => {
      const target = e.target.closest("[data-tip]");
      if (target) showTip(target);
    });
    document.addEventListener("mouseout", (e) => {
      const target = e.target.closest("[data-tip]");
      if (target) hideTip();
    });
    document.addEventListener("focusin", (e) => {
      const target = e.target.closest("[data-tip]");
      if (target) showTip(target);
    });
    document.addEventListener("focusout", (e) => {
      const target = e.target.closest("[data-tip]");
      if (target) hideTip();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") hideTip();
    });
  }

  // ---------------------------------------------------------------------------
  // Health Banner
  // ---------------------------------------------------------------------------
  function renderHealthBanner(health) {
    const banner = document.getElementById("health-banner");
    const badge = document.getElementById("health-badge");
    const text = document.getElementById("health-text");
    if (!banner || !badge || !text) return;

    if (!health) {
      banner.className = "banner banner-health health-green";
      badge.className = "badge badge-neutral";
      badge.textContent = "UNKNOWN";
      text.textContent = "Health heuristic unavailable.";
      return;
    }

    const st = health.state || "green";
    banner.className = `banner banner-health health-${st}`;
    badge.textContent = st.toUpperCase();
    badge.className = st === "red" ? "badge badge-warn" : st === "amber" ? "badge badge-sim" : "badge badge-ok";
    text.textContent = `Health status: ${health.reason} (threshold: vib_peak >= ${health.emergency_vib_threshold} g or >=3/10 >= 0.5)`;
  }

  // ---------------------------------------------------------------------------
  // Priority 1: Synthetic vs Real Comparison & Cross-Source Charts
  // ---------------------------------------------------------------------------
  function populatePresets() {
    const presets = state.results?.status?.presets || [];
    const compSel = document.getElementById("compare-preset");
    const repSel = document.getElementById("replay-preset");
    const opts = presets.length
      ? presets.map((p) => `<option value="${esc(p.id)}">${esc(p.name)} (${p.n_windows}w)</option>`).join("")
      : `<option value="">No presets available</option>`;
    if (compSel) compSel.innerHTML = opts;
    if (repSel) repSel.innerHTML = opts;
  }

  function renderCompareCards(data) {
    const box = document.getElementById("compare-results");
    if (!box) return;
    if (!data) {
      setPlaceholder(box, "Click Run Compare to evaluate a preset or uploaded CSV window on both models.");
      return;
    }

    const syn = data.synthetic;
    const real = data.real;
    const agreeText =
      data.agree === true ? "AGREE" : data.agree === false ? "DISAGREE" : "N/A (real model unavailable)";
    const agreeCls =
      data.agree === true ? "badge-ok" : data.agree === false ? "badge-warn" : "badge-neutral";

    const synHtml = syn
      ? `<div class="compare-card compare-card-sim">
          <div class="group-header">
            <strong>Synthetic Model</strong>
            <span class="badge badge-sim">${esc(syn.data_tag || "SIMULATED")}</span>
          </div>
          <div class="compare-big">${syn.anomaly ? "ANOMALY (1)" : "NORMAL (0)"}</div>
          <div>Confidence: <strong>${fmtPct(syn.confidence)}</strong> (<code>${fmtMetric(syn.confidence, 4)}</code>)</div>
          <div class="kpi-sub">shaft_hz: ${fmtMetric(syn.shaft_hz, 2)} Hz &middot; baseline_used: ${String(syn.baseline_used)} &middot; ${fmtMetric(syn.inference_time_ms, 2)} ms</div>
        </div>`
      : `<div class="compare-card compare-card-sim"><div class="panel-placeholder">Synthetic model not available</div></div>`;

    let realHtml = "";
    if (!real || real.available === false) {
      realHtml = `<div class="compare-card compare-card-real">
        <div class="group-header">
          <strong>Real NLN-EMP Model</strong>
          <span class="badge badge-real">REAL</span>
        </div>
        <div class="panel-placeholder">${esc(real?.error || "model not available")}</div>
      </div>`;
    } else {
      const op = real.operating_point ? `${real.operating_point.setup} / ${real.operating_point.speed}%` : "n/a";
      realHtml = `<div class="compare-card compare-card-real">
        <div class="group-header">
          <strong>Real NLN-EMP Model</strong>
          <span class="badge badge-real">${esc(real.data_tag || "REAL (in-sample for model_real)")}</span>
        </div>
        <div class="compare-big">${real.anomaly ? "ANOMALY (1)" : "NORMAL (0)"}</div>
        <div>Confidence: <strong>${fmtPct(real.confidence)}</strong> (<code>${fmtMetric(real.confidence, 4)}</code>) &middot; <em>in-sample, optimistic</em></div>
        <div class="kpi-sub">shaft_hz: ${fmtMetric(real.shaft_hz, 2)} Hz &middot; op: ${esc(op)} &middot; baseline_used: ${String(real.baseline_used)} &middot; ${fmtMetric(real.inference_time_ms, 2)} ms</div>
      </div>`;
    }

    const agreeHtml = `<div class="compare-card compare-card-agree">
      <div class="group-header"><strong>Model Agreement</strong></div>
      <span class="badge ${agreeCls}" style="font-size:0.9rem;padding:4px 10px;">${agreeText}</span>
      <div class="kpi-sub">Comparing SIMULATED 21-feature model vs REAL 96-feature model on identical 1 s signals.</div>
    </div>`;

    box.innerHTML = synHtml + realHtml + agreeHtml;
  }

  async function runCompareAction() {
    const errEl = document.getElementById("compare-error");
    errEl.hidden = true;

    const fileInput = document.getElementById("compare-csv-file");
    const preset = document.getElementById("compare-preset")?.value;
    const winIdx = Number(document.getElementById("compare-win-idx")?.value || 0);
    const setup = document.getElementById("compare-setup")?.value || "";

    let res;
    if (fileInput && fileInput.files && fileInput.files.length > 0) {
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      if (setup) fd.append("setup", setup);
      fd.append("window_index", String(winIdx));
      res = await fetchJsonSafe("/api/upload/compare", { method: "POST", body: fd });
    } else {
      res = await fetchJsonSafe("/api/preset/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset, window_index: winIdx, setup: setup || null }),
      });
    }

    if (!res.ok) {
      errEl.textContent = res.detail || "Compare failed";
      errEl.hidden = false;
      return;
    }

    state.lastCompare = res.data;
    renderCompareCards(res.data);
    renderWhyFlagged();
    if (res.data.health_state) renderHealthBanner(res.data.health_state);
    await refreshHistoryAndAlerts();
    await runSpectrumAction();
  }

  function renderCompBarAndMatrix() {
    const rep = state.results?.report_comparison;
    const repReal = state.results?.report_real;
    const wrap = document.getElementById("comp-bar-wrap");
    const cap = document.getElementById("comp-bar-caption");
    const box96 = document.getElementById("comp-96-vs-21");
    const heatEl = document.getElementById("heatmap-container");

    // 96-feature vs 21-feature distinction card
    if (box96) {
      const nlnFull = rep?.full?.nln;
      const r21Bal = nlnFull?.R?.balanced_accuracy;
      const s21Bal = nlnFull?.S?.balanced_accuracy;
      const s21Fa = nlnFull?.S?.healthy_false_alarm;
      const r96Bal = repReal?.["threshold_0.5"]?.balanced_accuracy;
      const r96Auc = repReal?.roc_auc;
      box96.innerHTML = `
        <table class="data-table">
          <thead><tr><th>Model</th><th>Features</th><th>Bal. Acc</th><th>ROC AUC</th><th>Healthy FA</th></tr></thead>
          <tbody>
            <tr><td><strong>Real NLN-EMP (<code>report_real.json</code>)</strong></td><td>96 (baseline norm)</td><td class="mono">${fmtMetric(r96Bal, 4)}</td><td class="mono">${typeof r96Auc === "number" ? r96Auc.toFixed(4) : "not reported"}</td><td class="mono">${fmtPct(repReal?.["threshold_0.5"]?.healthy_false_alarm)}</td></tr>
            <tr><td>Real <code>R</code> (<code>report_comparison.json</code>)</td><td>21 (raw shared)</td><td class="mono">${fmtMetric(r21Bal, 4)}</td><td class="mono">not reported</td><td class="mono">${fmtPct(nlnFull?.R?.healthy_false_alarm)}</td></tr>
            <tr><td><span class="badge badge-sim">SIMULATED</span> <code>S</code> on NLN-EMP</td><td>21 (raw shared)</td><td class="mono">${typeof s21Bal === "number" ? s21Bal.toFixed(2) : "not reported"}</td><td class="mono">not reported</td><td class="mono">${fmtPct(s21Fa)} (${typeof s21Fa === "number" ? s21Fa.toFixed(2) : "not reported"})</td></tr>
          </tbody>
        </table>
        <div class="kpi-sub">Note: The 96-feature <code>report_real.json</code> model (0.7214 bal.acc, 0.8712 AUC) is a distinct model from the 21-feature <code>R</code> row (0.6401) in <code>report_comparison.json</code>.</div>
      `;
    }

    if (!rep) {
      setPlaceholder(wrap, "Data unavailable: report_comparison.json missing.");
      setPlaceholder(heatEl, "Data unavailable: report_comparison.json missing.");
      return;
    }

    const c = themeColors();
    const isCore = state.compMode === "core";
    const block = isCore ? rep.core : rep.all;
    const sources = Object.keys(block || {}).sort();
    const cols = isCore
      ? [
          { key: "S", label: "S (SIMULATED)", color: c.sim },
          { key: "R", label: "R (Real)", color: c.real },
          { key: "S+R", label: "S+R (Mixed)", color: c.normal },
          { key: "R_unseen_source", label: "R_unseen_source", color: c.ftVolt },
        ]
      : [
          { key: "R", label: "R (Real)", color: c.real },
          { key: "R_unseen_source", label: "R_unseen_source", color: c.ftVolt },
        ];

    cap.textContent = isCore
      ? "Core 2 kHz vibration features: SIMULATED S scores 0.500 balanced accuracy across nln, kaist, and mendeley."
      : "All real sources (core + process): S is n/a (no simulated process data). Real-trained R reaches 0.984 on uci and 0.947 on mathworks.";

    makeChart("compBar", "chart-comp-bar", "comp-bar-wrap", {
      type: "bar",
      data: {
        labels: sources,
        datasets: cols.map((col) => ({
          label: col.label,
          data: sources.map((s) => block[s]?.[col.key]?.balanced_accuracy ?? null),
          backgroundColor: col.color,
          borderRadius: 3,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmtMetric(ctx.parsed.y, 3)}`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text }, grid: { display: false } },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Balanced accuracy (0-1)", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
        },
      },
    });

    // Heatmap matrix
    const matrixCols = [
      { key: "S", label: "S (SIMULATED)" },
      { key: "R", label: "R (Real)" },
      { key: "S+R", label: "S+R" },
      { key: "R_unseen_source", label: "R_unseen_source" },
    ];
    const rowsHtml = sources
      .map((src) => {
        const entry = block[src] || {};
        const meta = rep.sources?.[src] || {};
        const metaTxt = meta.windows ? `${fmtInt(meta.windows)}w · ${fmtPct(meta.anomalous_share)} fault` : "";
        const tds = matrixCols
          .map((col) => {
            const m = entry[col.key];
            if (!m || typeof m.balanced_accuracy !== "number") {
              return `<td class="heatmap-cell heatmap-na">n/a</td>`;
            }
            const tip = `${src} (${col.label}): bal.acc ${fmtMetric(m.balanced_accuracy, 3)}, F1 ${fmtMetric(m.f1, 3)}, recall ${fmtPct(m.recall)}, FA ${fmtPct(m.healthy_false_alarm)}`;
            return `<td class="heatmap-cell" tabindex="0" data-tip="${esc(tip)}">${fmtMetric(m.balanced_accuracy, 3)}</td>`;
          })
          .join("");
        return `<tr><th class="row-head">${esc(src)}<span class="source-meta-line">${esc(metaTxt)}</span></th>${tds}</tr>`;
      })
      .join("");

    heatEl.innerHTML = `
      <div class="table-wrap">
        <table class="heatmap-table">
          <thead><tr><th class="row-head">Real Source (${isCore ? "core" : "all"})</th>${matrixCols.map((x) => `<th>${esc(x.label)}</th>`).join("")}</tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
  }

  // ---------------------------------------------------------------------------
  // Priority 2: Live Monitor (SSE Replay)
  // ---------------------------------------------------------------------------
  const redBandPlugin = {
    id: "redConfidenceBand",
    beforeDatasetsDraw(chart) {
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.y) return;
      const yTop = chartArea.top;
      const y05 = scales.y.getPixelForValue(0.5);
      if (y05 <= yTop) return;
      ctx.save();
      ctx.fillStyle = "rgba(185, 28, 28, 0.12)";
      ctx.fillRect(chartArea.left, yTop, chartArea.right - chartArea.left, y05 - yTop);
      ctx.strokeStyle = "rgba(185, 28, 28, 0.65)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(chartArea.left, y05);
      ctx.lineTo(chartArea.right, y05);
      ctx.stroke();
      ctx.restore();
    },
  };

  function renderLiveChart() {
    const c = themeColors();
    const pts = state.livePoints.slice(-30);
    const labels = pts.map((p) => `#${p.window_index}`);
    const synData = pts.map((p) => (p.model === "synthetic" ? p.confidence : null));
    const realData = pts.map((p) => (p.model === "real" ? p.confidence : null));

    makeChart("live", "chart-live", "live-chart-wrap", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "SIMULATED model confidence",
            data: synData,
            borderColor: c.sim,
            backgroundColor: c.sim,
            spanGaps: true,
            tension: 0.15,
          },
          {
            label: "Real model (in-sample, optimistic)",
            data: realData,
            borderColor: c.real,
            backgroundColor: c.real,
            spanGaps: true,
            tension: 0.15,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { labels: { color: c.text } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const p = pts[ctx.dataIndex];
                return `${ctx.dataset.label}: ${fmtMetric(ctx.parsed.y, 4)} (${p?.in_sample ? "in-sample, optimistic" : "SIMULATED"})`;
              },
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text }, grid: { color: c.border } },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Confidence P(anomaly) (0-1)", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
        },
      },
      plugins: [redBandPlugin],
    });
  }

  async function startReplay() {
    const errEl = document.getElementById("replay-error");
    const badge = document.getElementById("live-status-badge");
    const metaEl = document.getElementById("live-last-event");
    const startBtn = document.getElementById("btn-replay-start");
    const stopBtn = document.getElementById("btn-replay-stop");
    errEl.hidden = true;

    const fileInput = document.getElementById("replay-csv-file");
    const preset = document.getElementById("replay-preset")?.value;
    const model = document.getElementById("replay-model")?.value || "synthetic";
    const setup = document.getElementById("replay-setup")?.value || "motor 2";

    const ctrl = new AbortController();
    state.replayAbort = ctrl;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    badge.textContent = "STREAMING";
    badge.className = "badge badge-ok";
    state.livePoints = [];
    renderLiveChart();

    try {
      let resp;
      if (fileInput && fileInput.files && fileInput.files.length > 0) {
        const fd = new FormData();
        fd.append("file", fileInput.files[0]);
        fd.append("model", model);
        fd.append("setup", setup);
        fd.append("interval_sec", "1.0");
        resp = await fetch("/api/replay", { method: "POST", body: fd, signal: ctrl.signal });
      } else {
        resp = await fetch("/api/replay", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset, model, setup, interval_sec: 1.0 }),
          signal: ctrl.signal,
        });
      }

      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          msg = j.detail || msg;
        } catch {
          // ignore
        }
        errEl.textContent = msg;
        errEl.hidden = false;
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          const line = chunk.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const ev = JSON.parse(line.slice(6));
          state.livePoints.push(ev);
          renderLiveChart();
          if (ev.health_state) renderHealthBanner(ev.health_state);
          metaEl.textContent = `Window ${ev.window_index + 1}/${ev.total_windows} · model=${ev.model} (${ev.in_sample ? "in-sample, optimistic" : "SIMULATED"}) · conf=${ev.confidence.toFixed(4)} · vib_peak=${ev.vib_peak} g`;
        }
      }
      await refreshHistoryAndAlerts();
    } catch (err) {
      if (err && err.name !== "AbortError") {
        errEl.textContent = "Replay stream interrupted.";
        errEl.hidden = false;
      }
    } finally {
      state.replayAbort = null;
      startBtn.disabled = false;
      stopBtn.disabled = true;
      badge.textContent = "IDLE";
      badge.className = "badge badge-neutral";
    }
  }

  function stopReplay() {
    if (state.replayAbort) {
      state.replayAbort.abort();
      state.replayAbort = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Priority 3: Why Flagged? Robust Z-Scores
  // ---------------------------------------------------------------------------
  function renderWhyFlagged() {
    const wrap = document.getElementById("why-chart-wrap");
    const badgeEl = document.getElementById("why-baseline-badge");
    const c = themeColors();

    if (!state.lastCompare) {
      setPlaceholder(wrap, "Run Compare in Panel 1 to inspect robust z-scores for the selected window.");
      return;
    }

    const res = state.whyModel === "real" ? state.lastCompare.real : state.lastCompare.synthetic;
    if (!res || res.available === false) {
      badgeEl.innerHTML = `<span class="badge badge-warn">model not available</span>`;
      setPlaceholder(wrap, res?.error || "model not available");
      return;
    }

    const zMap = res.z_scores || {};
    const entries = Object.entries(zMap)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 21);

    if (entries.length === 0) {
      badgeEl.innerHTML = `<span class="badge badge-neutral">Baseline z-scores unavailable</span>`;
      setPlaceholder(wrap, "Baseline not loaded on server.");
      return;
    }

    const cls = state.whyModel === "real" ? "badge-real" : "badge-sim";
    badgeEl.innerHTML = `<span class="badge ${cls}">${esc(res.z_baseline_label || "")}</span>`;

    const bg = entries.map(([, v], idx) => (idx < 3 ? c.anomaly : v >= 0 ? c.sim : c.normal));

    makeChart("why", "chart-why", "why-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k], i) => (i < 3 ? `★ ${k}` : k)),
        datasets: [
          {
            label: "Robust z-score (value - median) / IQR",
            data: entries.map(([, v]) => v),
            backgroundColor: bg,
            borderRadius: 3,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const rank = ctx.dataIndex < 3 ? `Top #${ctx.dataIndex + 1} |z| · ` : "";
                return `${rank}z = ${ctx.parsed.x.toFixed(3)} (raw=${res.features?.[entries[ctx.dataIndex][0]] ?? "n/a"})`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "Robust z-score ((x - median) / IQR)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
          y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Priority 4: Waveform & Spectrum
  // ---------------------------------------------------------------------------
  const spectrumMarkersPlugin = {
    id: "spectrumMarkers",
    afterDatasetsDraw(chart, args, opts) {
      const markers = opts?.markers || [];
      if (!markers.length) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.x) return;
      ctx.save();
      markers.forEach((m, idx) => {
        const x = scales.x.getPixelForValue(m.freq_hz);
        if (x < chartArea.left || x > chartArea.right) return;
        ctx.strokeStyle = m.kind === "shaft" ? opts.shaftColor : opts.bearingColor;
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.font = "600 10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label.split(" ")[0], x + 3, chartArea.top + 12 + (idx % 2) * 12);
      });
      ctx.restore();
    },
  };

  async function runSpectrumAction() {
    const fileInput = document.getElementById("compare-csv-file");
    const preset = document.getElementById("compare-preset")?.value;
    const winIdx = Number(document.getElementById("compare-win-idx")?.value || 0);
    const setup = document.getElementById("compare-setup")?.value || "";
    const chRaw = document.getElementById("spec-channel")?.value;
    const channel = chRaw === "" ? null : Number(chRaw);

    let res;
    if (fileInput && fileInput.files && fileInput.files.length > 0) {
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      if (setup) fd.append("setup", setup);
      fd.append("window_index", String(winIdx));
      if (channel !== null) fd.append("channel", String(channel));
      res = await fetchJsonSafe("/api/upload/spectrum", { method: "POST", body: fd });
    } else if (preset) {
      res = await fetchJsonSafe("/api/preset/spectrum", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset, window_index: winIdx, setup: setup || null, channel }),
      });
    } else {
      return;
    }

    if (!res.ok) return;
    state.lastSpectrum = res.data;
    renderSpectrumCharts();
  }

  function renderSpectrumCharts() {
    const d = state.lastSpectrum;
    const metaEl = document.getElementById("spectrum-meta");
    if (!d) {
      setPlaceholder(document.getElementById("waveform-chart-wrap"), "No waveform loaded yet.");
      setPlaceholder(document.getElementById("spectrum-chart-wrap"), "No spectrum loaded yet.");
      return;
    }
    const c = themeColors();
    metaEl.textContent = `Channel: ${d.channel} · f0=${d.f0_hz} Hz · shaft_hz=${d.shaft_hz} Hz (${d.shaft_source}) · ${d.markers_note}`;

    makeChart("waveform", "chart-waveform", "waveform-chart-wrap", {
      type: "line",
      data: {
        labels: d.waveform.time_s,
        datasets: [
          {
            label: `Acceleration (${d.channel})`,
            data: d.waveform.amplitude_g,
            borderColor: c.real,
            borderWidth: 1.2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false } },
        scales: {
          x: {
            title: { display: true, text: "Time (s)", color: c.muted },
            ticks: { color: c.muted, maxTicksLimit: 6 },
            grid: { color: c.border },
          },
          y: {
            title: { display: true, text: "Acceleration (g)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
        },
      },
    });

    const pts = d.spectrum.freq_hz.map((f, i) => ({ x: f, y: d.spectrum.power[i] }));
    makeChart("spectrum", "chart-spectrum", "spectrum-chart-wrap", {
      type: "line",
      data: {
        datasets: [
          {
            label: "FFT PSD power",
            data: pts,
            borderColor: c.normal,
            borderWidth: 1.2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { display: false },
          spectrumMarkers: {
            markers: d.markers,
            shaftColor: c.real,
            bearingColor: c.anomaly,
          },
        },
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 2000,
            title: { display: true, text: "Frequency (Hz)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
          y: {
            title: { display: true, text: "PSD power", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
        },
      },
      plugins: [spectrumMarkersPlugin],
    });
  }

  // ---------------------------------------------------------------------------
  // Priority 5: Alerts & History
  // ---------------------------------------------------------------------------
  async function refreshHistoryAndAlerts() {
    const [histRes, alertRes] = await Promise.all([
      fetchJsonSafe("/api/history?limit=50"),
      fetchJsonSafe("/api/alerts"),
    ]);

    if (histRes.ok) {
      state.history = histRes.data;
      if (histRes.data.health_state) renderHealthBanner(histRes.data.health_state);
      renderHistoryCharts();
    } else {
      setPlaceholder(document.getElementById("history-summary-stats"), "History unavailable (database not ready).");
    }

    if (alertRes.ok) {
      state.alerts = alertRes.data;
      renderAlertsTable();
    } else {
      setPlaceholder(document.getElementById("alerts-table-wrap"), "Alerts unavailable (database not ready).");
    }
  }

  function renderAlertsTable() {
    const wrap = document.getElementById("alerts-table-wrap");
    if (!wrap) return;
    const alerts = state.alerts?.alerts || [];
    if (alerts.length === 0) {
      setPlaceholder(wrap, "No alerts recorded yet. Alerts appear when confidence >= 0.5 during amber or red health states.");
      return;
    }

    const rows = alerts
      .slice(0, 20)
      .map((a) => {
        const sevCls = a.severity === "critical" ? "badge-warn" : "badge-sim";
        const ackBtn = a.acknowledged
          ? `<span class="badge badge-ok">Acked</span>`
          : `<button type="button" class="btn-secondary btn-ack" data-ack-id="${a.id}">Acknowledge</button>`;
        return `<tr>
          <td class="mono">${esc(a.timestamp.slice(11, 19))}</td>
          <td><span class="badge ${sevCls}">${esc(a.severity)}</span></td>
          <td class="mono">${fmtPct(a.probability)} (${fmtMetric(a.probability, 3)})</td>
          <td><code>${esc(a.model || "n/a")}</code> / ${esc(a.source || "n/a")}</td>
          <td>${ackBtn}</td>
        </tr>`;
      })
      .join("");

    wrap.innerHTML = `<table class="data-table">
      <thead><tr><th>UTC</th><th>Severity</th><th>Prob</th><th>Model / Source</th><th>Action</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  }

  function renderHistoryCharts() {
    const hist = state.history;
    const statsEl = document.getElementById("history-summary-stats");
    if (!hist) return;

    const sum = hist.summary || {};
    statsEl.textContent = `Events: ${sum.count || 0} · Mean inference: ${sum.mean_inference_ms != null ? `${sum.mean_inference_ms} ms` : "not reported"} · Mean RTT: ${sum.mean_rtt_ms != null ? `${sum.mean_rtt_ms} ms` : "not reported"} · Imported engine logs: ${hist.imported_engine_events || 0}`;

    const c = themeColors();
    const rc = sum.routing_counts || {};
    const rKeys = Object.keys(rc);
    if (rKeys.length === 0) {
      setPlaceholder(document.getElementById("history-routing-wrap"), "No events recorded yet.");
      setPlaceholder(document.getElementById("history-latency-wrap"), "No latency history yet.");
      return;
    }

    makeChart("histRoute", "chart-history-routing", "history-routing-wrap", {
      type: "bar",
      data: {
        labels: rKeys,
        datasets: [
          {
            label: "Events",
            data: rKeys.map((k) => rc[k]),
            backgroundColor: rKeys.map((k) => (k.includes("CLOUD") ? c.real : k.includes("EDGE") ? c.normal : c.sim)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            title: { display: true, text: "Count", color: c.muted },
            ticks: { color: c.muted, precision: 0 },
            grid: { color: c.border },
          },
        },
      },
    });

    const evs = [...(hist.events || [])].reverse();
    makeChart("histLat", "chart-history-latency", "history-latency-wrap", {
      type: "line",
      data: {
        labels: evs.map((e) => `#${e.id}`),
        datasets: [
          {
            label: "Inference (ms)",
            data: evs.map((e) => e.inference_time_ms),
            borderColor: c.sim,
            tension: 0.15,
          },
          {
            label: "Total RTT (ms)",
            data: evs.map((e) => e.total_round_trip_time_ms),
            borderColor: c.real,
            spanGaps: true,
            tension: 0.15,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.muted }, grid: { color: c.border } },
          y: {
            beginAtZero: true,
            title: { display: true, text: "Milliseconds", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Retained Sections: KPIs, NLN Facts, Fault Recall, Healthy FA, Threshold,
  // Robustness, Hum, Model Details, Routing, Latency, Schema, Samples, Footer
  // ---------------------------------------------------------------------------
  function renderHeadlineKpis() {
    const repReal = state.results?.report_real;
    const realGrid = document.getElementById("kpi-real-grid");
    const realMeta = document.getElementById("kpi-real-meta");

    if (!repReal) {
      setPlaceholder(realGrid, "Data unavailable: report_real.json missing.");
    } else {
      const t05 = repReal["threshold_0.5"] || {};
      const t90 = repReal.at_90pct_recall || {};
      realMeta.textContent = `${repReal.data || "NLN-EMP (real)"} · ${fmtInt(repReal.n_windows)} windows · ${fmtInt(repReal.n_conditions)} conditions · ${fmtInt(repReal.n_features)} features`;
      const cards = [
        { label: `ROC AUC ${tipButton("roc_auc")}`, val: typeof repReal.roc_auc === "number" ? repReal.roc_auc.toFixed(4) : "not reported", sub: "Threshold-free (report_real.json)" },
        { label: `Balanced Accuracy ${tipButton("balanced_accuracy")}`, val: fmtMetric(t05.balanced_accuracy, 4), sub: "At threshold 0.5" },
        { label: `Fault Recall ${tipButton("recall")}`, val: fmtPct(t05.recall), sub: `Exact ${fmtMetric(t05.recall, 4)} at thr 0.5` },
        { label: `Healthy False Alarm ${tipButton("healthy_false_alarm")}`, val: fmtPct(t05.healthy_false_alarm), sub: `At thr 0.5 · ${fmtPct(t90.healthy_false_alarm)} at thr ${fmtMetric(t90.threshold, 4)}` },
        { label: `F1 Score ${tipButton("f1")}`, val: fmtMetric(t05.f1, 3), sub: `Precision ${fmtMetric(t05.precision, 3)}` },
      ];
      realGrid.innerHTML = cards
        .map((c) => `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value">${esc(c.val)}</div><div class="kpi-sub">${esc(c.sub)}</div></div>`)
        .join("");
    }

    const repSim = state.results?.report;
    const simGrid = document.getElementById("kpi-sim-grid");
    const simMeta = document.getElementById("kpi-sim-meta");
    if (!repSim) {
      setPlaceholder(simGrid, "Data unavailable: report.json missing.");
    } else {
      const unseen = repSim.unseen_conditions_cv?.pooled || {};
      const seen = repSim.seen_conditions_cv?.pooled || {};
      const held = repSim.heldout_test || {};
      simMeta.innerHTML = `<span class="badge badge-sim">SIMULATED</span> ${fmtInt(repSim.n_windows)} windows · ${fmtInt(repSim.n_conditions)} conditions · ${fmtInt(repSim.n_features)} features`;
      const cards = [
        { label: `Unseen-Conditions F1 (SIMULATED) ${tipButton("unseen_cv")}`, val: fmtMetric(unseen.f1, 3), sub: `Fold mean ${fmtMetric(repSim.unseen_conditions_cv?.fold_f1_mean, 3)}` },
        { label: `Unseen-Conditions Recall (SIMULATED) ${tipButton("recall")}`, val: fmtPct(unseen.recall), sub: `Metric ${fmtMetric(unseen.recall, 3)}` },
        { label: `Seen-Conditions F1 (SIMULATED) ${tipButton("seen_cv")}`, val: fmtMetric(seen.f1, 3), sub: `Recall ${fmtPct(seen.recall)}` },
        { label: `Held-out Test F1 (SIMULATED) ${tipButton("heldout_test")}`, val: fmtMetric(held.f1, 3), sub: `Recall ${fmtPct(held.recall)} · ${fmtInt(held.n_windows)}w` },
      ];
      simGrid.innerHTML = cards
        .map((c) => `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value">${esc(c.val)}</div><div class="kpi-sub">${esc(c.sub)}</div></div>`)
        .join("");
    }
  }

  function renderNlnFactsAndOverview() {
    const idxBody = document.getElementById("nln-index-body");
    const facts = state.results?.nln_index_facts;
    if (!facts) {
      setPlaceholder(idxBody, "Data unavailable: nln_emp_index.json missing.");
    } else {
      const gb = typeof facts.outer_pack_size_bytes === "number" ? `${(facts.outer_pack_size_bytes / 1e9).toFixed(2)} GB` : "not reported";
      idxBody.innerHTML = `<div class="facts-grid">
        <div class="fact-item"><span>Archive size</span><strong>${esc(gb)}</strong></div>
        <div class="fact-item"><span>LZMA2 blocks</span><strong>${fmtInt(facts.n_blocks)}</strong></div>
        <div class="fact-item"><span>Channel CSVs</span><strong>${fmtInt(facts.n_files)}</strong></div>
        <div class="fact-item"><span>Setups</span><strong>${esc((facts.setups || []).join(", "))}</strong></div>
        <div class="fact-item"><span>Speeds (%)</span><strong>${esc((facts.speeds || []).join(", "))}</strong></div>
      </div>`;
    }

    const sumEl = document.getElementById("nln-overview-summary");
    const setupSel = document.getElementById("overview-setup-filter");
    const condSel = document.getElementById("overview-condition-filter");
    const rows = state.results?.nln_overview;
    if (!rows) {
      setPlaceholder(sumEl, "Data unavailable: nln_emp_measurement_overview.csv missing.");
      return;
    }
    state.overviewRows = rows;
    const setups = [...new Set(rows.map((r) => r.setup).filter(Boolean))];
    const conds = [...new Set(rows.map((r) => r.failure).filter(Boolean))].sort();
    setupSel.innerHTML = `<option value="all">All setups (${setups.length})</option>` + setups.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
    condSel.innerHTML = `<option value="all">All conditions (${conds.length})</option>` + conds.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");

    function update() {
      const sv = setupSel.value;
      const cv = condSel.value;
      const filtered = state.overviewRows.filter((r) => (sv === "all" || r.setup === sv) && (cv === "all" || r.failure === cv));
      if (!filtered.length) {
        sumEl.textContent = "No operating points match filters.";
        return;
      }
      sumEl.innerHTML = `<table class="data-table"><thead><tr><th>Setup</th><th>Condition</th><th>Speed</th><th>RPM</th><th>bar</th><th>m&sup3;/h</th></tr></thead><tbody>${filtered
        .slice(0, 25)
        .map((r) => `<tr><td>${esc(r.setup)}</td><td>${esc(r.failure)}${r.severity ? ` sev ${esc(r.severity)}` : ""}</td><td class="mono">${esc(r.speed_pct)}</td><td class="mono">${esc(r.rpm)}</td><td class="mono">${esc(r.pressure_bar)}</td><td class="mono">${esc(r.flow_m3h)}</td></tr>`)
        .join("")}</tbody></table>`;
    }
    setupSel.onchange = update;
    condSel.onchange = update;
    update();
  }

  const targetLinePlugin = {
    id: "targetRefLine",
    afterDatasetsDraw(chart, args, opts) {
      if (!opts || typeof opts.value !== "number") return;
      const { ctx, chartArea, scales } = chart;
      if (!scales.x || !chartArea) return;
      const xPos = scales.x.getPixelForValue(opts.value);
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = opts.color || "#b91c1c";
      ctx.lineWidth = 1.5;
      ctx.moveTo(xPos, chartArea.top);
      ctx.lineTo(xPos, chartArea.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color || "#b91c1c";
      ctx.font = "600 11px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(opts.label || "0.900 ref", xPos - 4, chartArea.top + 12);
      ctx.restore();
    },
  };

  function renderRecallByFault() {
    const c = themeColors();
    const isReal = state.recallSource === "real";
    const rep = isReal ? state.results?.report_real : state.results?.report;
    const wrap = document.getElementById("recall-fault-chart-wrap");
    const badgeBar = document.getElementById("recall-fault-badge-bar");
    const descEl = document.getElementById("recall-fault-desc");
    const capEl = document.getElementById("recall-fault-caption");
    const mapNote = document.getElementById("fault-mapping-note");

    if (mapNote) mapNote.hidden = isReal;
    if (!rep) {
      setPlaceholder(wrap, `Data unavailable: ${isReal ? "report_real.json" : "report.json"} missing.`);
      return;
    }
    const map = isReal ? rep.recall_by_fault : rep.unseen_conditions_cv?.recall_by_fault;
    if (!map) {
      setPlaceholder(wrap, "Fault recall breakdown not reported.");
      return;
    }

    if (isReal) {
      badgeBar.innerHTML = `<span class="badge badge-real">REAL DATA · report_real.json</span>`;
      descEl.innerHTML = `Real NLN-EMP model (<code>report_real.json</code>) recall per fault family with 0.900 reference line.`;
      capEl.textContent = "On real NLN-EMP data, stator short (0.359) and align angular (0.753) fall below 0.900.";
    } else {
      badgeBar.innerHTML = `<span class="badge badge-sim">SIMULATED · report.json (unseen-conditions CV)</span>`;
      descEl.innerHTML = `SIMULATED model (<code>report.json</code>) unseen-conditions CV recall per fault family.`;
      capEl.textContent = "SIMULATED: Bearing grease contamination (0.160) and Broken rotor bar (0.757) are masked under simulated hum.";
    }

    const entries = Object.entries(map).sort((a, b) => a[1] - b[1]);
    const weakSet = isReal
      ? new Set(["stator short", "align angular"])
      : new Set(["Bearing grease contamination", "Broken rotor bar"]);

    makeChart("recallFault", "chart-recall-fault", "recall-fault-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k]) => k),
        datasets: [
          {
            label: isReal ? "Real recall (NLN-EMP)" : "SIMULATED recall",
            data: entries.map(([, v]) => v),
            backgroundColor: entries.map(([k, v]) => (weakSet.has(k) || v < 0.9 ? c.anomaly : isReal ? c.real : c.sim)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          targetRefLine: { value: 0.9, color: c.anomaly, label: "0.900 ref" },
          tooltip: { callbacks: { label: (ctx) => `Recall: ${fmtMetric(ctx.parsed.x, 4)} (${fmtPct(ctx.parsed.x)})` } },
        },
        scales: {
          x: { min: 0, max: 1.05, title: { display: true, text: "Recall share (0-1)", color: c.muted }, ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") }, grid: { color: c.border } },
          y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
        },
      },
      plugins: [targetLinePlugin],
    });
  }

  function renderHealthyFalseAlarm() {
    const rep = state.results?.report_real;
    const wrap = document.getElementById("healthy-fa-chart-wrap");
    if (!rep || !rep.false_alarm_by_healthy_variant) {
      setPlaceholder(wrap, "Data unavailable: report_real.json missing.");
      return;
    }
    const c = themeColors();
    const entries = Object.entries(rep.false_alarm_by_healthy_variant);
    makeChart("healthyFa", "chart-healthy-fa", "healthy-fa-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k]) => k),
        datasets: [
          {
            label: "Healthy false-alarm rate (real NLN-EMP)",
            data: entries.map(([, v]) => v),
            backgroundColor: entries.map(([, v]) => (v >= 0.5 ? c.anomaly : c.real)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `False alarm: ${fmtMetric(ctx.parsed.y, 4)} (${fmtPct(ctx.parsed.y)})`,
              afterLabel: () => "Healthy recordings from different sessions differ from each other.",
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text }, grid: { display: false } },
          y: { min: 0, max: 1.05, title: { display: true, text: "False-alarm share (0-1)", color: c.muted }, ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") }, grid: { color: c.border } },
        },
      },
    });
  }

  function renderThresholdTradeoff() {
    const rep = state.results?.report_real;
    const sumEl = document.getElementById("threshold-summary");
    const wrap = document.getElementById("threshold-chart-wrap");
    if (!rep) {
      setPlaceholder(sumEl, "Data unavailable: report_real.json missing.");
      setPlaceholder(wrap, "Data unavailable: report_real.json missing.");
      return;
    }
    const t05 = rep["threshold_0.5"] || {};
    const t90 = rep.at_90pct_recall || {};
    sumEl.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">ROC AUC (number only) ${tipButton("roc_auc")}</div><div class="kpi-value">${typeof rep.roc_auc === "number" ? rep.roc_auc.toFixed(4) : "not reported"}</div><div class="kpi-sub">No ROC curve in files</div></div>
      <div class="kpi-card"><div class="kpi-label">Threshold 0.5</div><div class="kpi-value">${fmtPct(t05.healthy_false_alarm)} FA</div><div class="kpi-sub">Recall ${fmtPct(t05.recall)} (${fmtMetric(t05.recall, 4)})</div></div>
      <div class="kpi-card"><div class="kpi-label">Threshold ${fmtMetric(t90.threshold, 4)}</div><div class="kpi-value">${fmtPct(t90.healthy_false_alarm)} FA</div><div class="kpi-sub">90.0% fault recall target</div></div>
    `;
    const c = themeColors();
    makeChart("threshold", "chart-threshold", "threshold-chart-wrap", {
      type: "bar",
      data: {
        labels: ["Threshold 0.5000", `Threshold ${fmtMetric(t90.threshold, 4)} (90% recall)`],
        datasets: [
          { label: "Fault recall (0-1)", data: [t05.recall ?? null, 0.9], backgroundColor: c.real, borderRadius: 3 },
          { label: "Healthy false alarm (0-1)", data: [t05.healthy_false_alarm ?? null, t90.healthy_false_alarm ?? null], backgroundColor: c.anomaly, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.text }, grid: { display: false } },
          y: { min: 0, max: 1.05, title: { display: true, text: "Share (0-1)", color: c.muted }, ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") }, grid: { color: c.border } },
        },
      },
    });
  }

  function renderRobustness() {
    const rep = state.results?.report_robustness;
    const inWrap = document.getElementById("robustness-inrange-wrap");
    const oodWrap = document.getElementById("robustness-ood-wrap");
    if (!rep || !rep.scenarios) {
      setPlaceholder(inWrap, "Data unavailable: report_robustness.json missing.");
      setPlaceholder(oodWrap, "Data unavailable: report_robustness.json missing.");
      return;
    }
    const scenarios = rep.scenarios;
    const c = themeColors();
    const inKeys = ["clean_healthy", "inrange_hum_healthy", "noisy_variant_healthy", "clean_faults", "inrange_hum_faults"].filter((k) => scenarios[k]);
    const oodKeys = ["ood_hum_healthy", "ood_hum_faults"].filter((k) => scenarios[k]);

    const draw = (key, cid, wid, keys) => {
      makeChart(key, cid, wid, {
        type: "bar",
        data: {
          labels: keys.map((k) => `${k} (${scenarios[k].kind === "fault" ? "recall" : "false alarm"})`),
          datasets: [{
            label: "SIMULATED rate (0-1)",
            data: keys.map((k) => (scenarios[k].kind === "fault" ? scenarios[k].recall : scenarios[k].false_alarm_rate)),
            backgroundColor: keys.map((k) => (scenarios[k].kind === "fault" ? c.sim : scenarios[k].false_alarm_rate > 0.5 ? c.anomaly : c.normal)),
            borderRadius: 3,
          }],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { min: 0, max: 1.05, title: { display: true, text: "Share (0-1) · SIMULATED", color: c.muted }, ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") }, grid: { color: c.border } },
            y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          },
        },
      });
    };
    draw("robustIn", "chart-robustness-inrange", "robustness-inrange-wrap", inKeys);
    draw("robustOod", "chart-robustness-ood", "robustness-ood-wrap", oodKeys);
  }

  function renderHumTradeoff() {
    const s = state.results?.report;
    const nh = state.results?.report_no_hum_aug;
    const wrap = document.getElementById("hum-chart-wrap");
    if (!s || !nh) {
      setPlaceholder(wrap, "Data unavailable: report.json or report_no_hum_aug.json missing.");
      return;
    }
    const c = themeColors();
    const u1 = s.unseen_conditions_cv || {};
    const u2 = nh.unseen_conditions_cv || {};
    const rows = [
      { l: "Healthy noisy env (FA)", a: u1.false_alarm_rate_by_healthy_variant?.["Healthy noisy environment"], b: u2.false_alarm_rate_by_healthy_variant?.["Healthy noisy environment"] },
      { l: "Grease contam. (recall)", a: u1.recall_by_fault?.["Bearing grease contamination"], b: u2.recall_by_fault?.["Bearing grease contamination"] },
      { l: "Broken rotor bar (recall)", a: u1.recall_by_fault?.["Broken rotor bar"], b: u2.recall_by_fault?.["Broken rotor bar"] },
      { l: "Hum-only healthy (FA)", a: u1.by_hum?.hum?.healthy_false_alarm_rate, b: u2.by_hum?.hum?.healthy_false_alarm_rate },
    ];
    makeChart("hum", "chart-hum", "hum-chart-wrap", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.l),
        datasets: [
          { label: "With hum aug (report.json · SIMULATED)", data: rows.map((r) => r.a ?? null), backgroundColor: c.normal, borderRadius: 3 },
          { label: "No hum aug (report_no_hum_aug.json · SIMULATED)", data: rows.map((r) => r.b ?? null), backgroundColor: c.anomaly, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          y: { min: 0, max: 1.05, title: { display: true, text: "Share (0-1) · SIMULATED", color: c.muted }, ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") }, grid: { color: c.border } },
        },
      },
    });
  }

  function renderModelDetails() {
    const details = state.results?.model_details;
    const confBox = document.getElementById("model-confusion-box");
    const featWrap = document.getElementById("features-view-container");
    const capEl = document.getElementById("features-caption");
    const c = themeColors();
    const colorMap = { vibration: c.ftVib, current: c.ftCur, voltage: c.ftVolt, extended: c.ftExt, "per-channel": c.ftCh };

    if (!details) {
      setPlaceholder(confBox, "Model details unavailable.");
      setPlaceholder(featWrap, "Model details unavailable.");
      return;
    }

    if (state.featSource === "real") {
      const r = details.real || {};
      confBox.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Real Model Confusion Matrix</div><div class="kpi-value">not reported</div><div class="kpi-sub">report_real.json reports AUC 0.8712 &amp; bal.acc 0.7214</div></div>
        <div class="kpi-card"><div class="kpi-label">Feature Importance Source</div><div class="kpi-value">${r.feature_importance ? "96 features" : "model not available"}</div><div class="kpi-sub">${esc(r.feature_importance_note || "not reported")}</div></div>
      `;
      if (!r.feature_importance) {
        destroyChart("features");
        setPlaceholder(featWrap, "model not available (model_real.joblib could not be loaded).");
        capEl.textContent = "Real model is not available; no substitute model is shown.";
        return;
      }
      const entries = Object.entries(r.feature_importance).slice(0, 30);
      featWrap.innerHTML = `
        <div class="real-features-notice">
          <span class="badge badge-real">REAL-DATA MODEL (96 features)</span>
          Showing top 30 of 96 importances &mdash; <strong>${esc(r.feature_importance_note)}</strong>.
        </div>
        <div class="chart-wrap chart-wrap-tall" id="features-chart-wrap"><canvas id="chart-features"></canvas></div>
      `;
      capEl.textContent = "Computed from model_real.joblib (fitted on all windows); colour-coded by signal type.";
      makeChart("features", "chart-features", "features-chart-wrap", {
        type: "bar",
        data: {
          labels: entries.map(([k]) => k),
          datasets: [{ label: "Importance (computed from model_real.joblib, fitted on all windows)", data: entries.map(([, v]) => v), backgroundColor: entries.map(([k]) => colorMap[getFeatureType(k)]), borderRadius: 3 }],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { min: 0, title: { display: true, text: "Importance share (0-1)", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
            y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          },
        },
      });
      return;
    }

    // Synthetic model details from report.json
    const s = details.synthetic || {};
    const cm = s.confusion_matrix;
    confBox.innerHTML = cm
      ? `
        <div class="kpi-card"><div class="kpi-label">Held-out Confusion (SIMULATED)</div><div class="kpi-value">TP ${fmtInt(cm.TP)} / TN ${fmtInt(cm.TN)}</div><div class="kpi-sub">FP ${fmtInt(cm.FP)} &middot; FN ${fmtInt(cm.FN)} (report.json)</div></div>
        <div class="kpi-card"><div class="kpi-label">Features</div><div class="kpi-value">21 (SIMULATED)</div><div class="kpi-sub">From report.json feature_importance</div></div>
      `
      : `<div class="panel-placeholder">report.json missing</div>`;

    if (!s.feature_importance) {
      destroyChart("features");
      setPlaceholder(featWrap, "Data unavailable: report.json missing.");
      return;
    }
    const entries = Object.entries(s.feature_importance).sort((a, b) => b[1] - a[1]);
    featWrap.innerHTML = `
      <div class="status-inline" style="margin-bottom:8px;"><span class="badge badge-sim">SIMULATED MODEL (report.json &middot; 21 features)</span></div>
      <div class="chart-wrap chart-wrap-tall" id="features-chart-wrap"><canvas id="chart-features"></canvas></div>
    `;
    capEl.textContent = "SIMULATED model (report.json): cur_thd and vib_band_high dominate Gini importance.";
    makeChart("features", "chart-features", "features-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k]) => k),
        datasets: [{ label: "SIMULATED importance", data: entries.map(([, v]) => v), backgroundColor: entries.map(([k]) => colorMap[getFeatureType(k)]), borderRadius: 3 }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { min: 0, title: { display: true, text: "Importance share (0-1) · SIMULATED", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
          y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
        },
      },
    });
  }

  function initRoutingSimulator() {
    const vibIn = document.getElementById("sim-vib");
    const latIn = document.getElementById("sim-lat");
    const probeFailIn = document.getElementById("sim-probe-fail");
    const cloudFailIn = document.getElementById("sim-cloud-fail");
    const vibVal = document.getElementById("sim-vib-val");
    const latVal = document.getElementById("sim-lat-val");
    const resultEl = document.getElementById("routing-sim-result");
    if (!vibIn || !latIn || !resultEl) return;

    function evaluate() {
      const rc = state.results?.status?.routing_constants || {};
      const vibLim = rc.emergency_vib_threshold ?? 9.0;
      const latLim = rc.max_latency_threshold_ms ?? 100.0;
      const vib = parseFloat(vibIn.value);
      const probeFail = probeFailIn.checked;
      const cloudFail = cloudFailIn.checked;
      const lat = probeFail ? 9999.0 : parseFloat(latIn.value);

      vibVal.textContent = vib.toFixed(1);
      latVal.textContent = probeFail ? "9999 (null)" : String(lat);
      latIn.disabled = probeFail;

      let ruleId = "default";
      let target = "AZURE_CLOUD";
      let reason = "PRIMARY DEFAULT STATE -> AZURE_CLOUD (CLOUD_URL)";
      if (vib >= vibLim) {
        ruleId = "emergency";
        target = "LOCAL_EDGE";
        reason = `CRITICAL EMERGENCY (Vib ${vib.toFixed(1)} >= ${vibLim}) -> LOCAL_EDGE (0ms WAN lag)`;
      } else if (lat >= 9999.0 || lat > latLim) {
        ruleId = "degraded";
        target = "LOCAL_EDGE";
        reason = `NETWORK DEGRADED (Cloud Lag ${lat.toFixed(1)}ms > ${latLim}ms) -> LOCAL_EDGE`;
      } else if (cloudFail) {
        ruleId = "fallback";
        target = "LOCAL_EDGE_FALLBACK";
        reason = "AZURE REQUEST FAILED -> LOCAL_EDGE_FALLBACK";
      }

      document.querySelectorAll(".routing-table tbody tr").forEach((tr) => {
        tr.classList.toggle("row-active-rule", tr.dataset.ruleId === ruleId);
      });
      resultEl.textContent = `routing_decision: "${target}" | ${reason}`;
    }

    [vibIn, latIn, probeFailIn, cloudFailIn].forEach((el) => {
      el.addEventListener("input", evaluate);
      el.addEventListener("change", evaluate);
    });
    evaluate();
  }

  function renderLatencyBudget() {
    const cardsEl = document.getElementById("latency-cards");
    const repSim = state.results?.report;
    const rep15 = state.results?.report_base15;
    const repReal = state.results?.report_real;
    const lim = state.results?.status?.edge_container_limits;
    const rc = state.results?.status?.routing_constants;

    if (lim) {
      const limEl = document.getElementById("docker-limits-text");
      if (limEl) limEl.textContent = `${lim.cpus} CPU, ${lim.memory} memory`;
    }
    if (rc) {
      const cv = document.getElementById("const-vib");
      const cl = document.getElementById("const-lat");
      if (cv) cv.textContent = `${rc.emergency_vib_threshold} g`;
      if (cl) cl.textContent = `${rc.max_latency_threshold_ms} ms`;
    }

    const ms21 = repSim?.model_only_inference_ms_per_window;
    const ms15 = rep15?.model_only_inference_ms_per_window;
    const msReal = repReal?.model_only_inference_ms_per_window;

    cardsEl.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Model-only (21 feat, report.json)</div><div class="kpi-value">${ms21 != null ? `${ms21.toFixed(2)} ms` : "not reported"}</div><div class="kpi-sub">Author's laptop · SIMULATED</div></div>
      <div class="kpi-card"><div class="kpi-label">Model-only (15 feat, report_base15.json)</div><div class="kpi-value">${ms15 != null ? `${ms15.toFixed(2)} ms` : "not reported"}</div><div class="kpi-sub">Author's laptop · SIMULATED</div></div>
      <div class="kpi-card"><div class="kpi-label">Feature extraction (README.md)</div><div class="kpi-value">~6.7 / ~7.4 ms</div><div class="kpi-sub">Full predict ~21 ms (laptop)</div></div>
      <div class="kpi-card"><div class="kpi-label">Real model (96 feat, report_real.json)</div><div class="kpi-value">${msReal != null ? `${msReal.toFixed(2)} ms` : "not reported"}</div><div class="kpi-sub">Not reported in report_real.json</div></div>
    `;

    const c = themeColors();
    makeChart("latency", "chart-latency", "latency-chart-wrap", {
      type: "bar",
      data: {
        labels: ["15 features (author's laptop)", "21 features (author's laptop)"],
        datasets: [
          { label: "Feature extraction (README.md approx.)", data: [6.7, 7.4], backgroundColor: c.real, borderRadius: 3 },
          { label: "Model-only inference (JSON)", data: [ms15 ?? 14.41, ms21 ?? 13.96], backgroundColor: c.sim, borderRadius: 3 },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { stacked: true, min: 0, max: 105, title: { display: true, text: "ms per 1 s window (100 ms cloud limit)", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
          y: { stacked: true, ticks: { color: c.text }, grid: { display: false } },
        },
      },
    });
  }

  function renderSchemaExample() {
    const pre = document.getElementById("schema-json-pre");
    const lbl = document.getElementById("schema-mode-label");
    if (!pre || !lbl) return;

    const syntheticEvent = {
      timestamp: "2026-12-09T06:00:00.125+00:00",
      features: { vib_rms: 0.241, vib_peak: 1.482, cur_thd: 0.042, "...": "(21 named floats)" },
      anomaly_detected: true,
      anomaly_probability: 0.965,
      processing_location: "AZURE_CLOUD",
      cloud_latency_ms: 42.18,
      inference_time_ms: 13.96,
      total_round_trip_time_ms: 58.4,
      routing_decision: "AZURE_CLOUD",
      routing_reason: "PRIMARY DEFAULT STATE -> Data routed directly to Azure Cloud",
      data_source: "synthetic",
      ground_truth: { label: "1", fault: "Impeller damage", severity: "3", speed: "100%", condition: "Impeller damage|sev3|100%", hum: "0" },
    };

    const realEvent = {
      timestamp: "2026-12-09T06:00:01.040+00:00",
      features: { vib_rms: 0.198, vib_peak: 0.912, cur_thd: 0.031, "...": "(21 named floats)" },
      anomaly_detected: false,
      anomaly_probability: 0.12,
      processing_location: "LOCAL_EDGE",
      cloud_latency_ms: null,
      inference_time_ms: 13.96,
      total_round_trip_time_ms: 16.2,
      routing_decision: "LOCAL_EDGE",
      routing_reason: "NETWORK DEGRADED (Cloud Lag 9999.0ms > 100.0ms) -> Local Edge Fallback",
      data_source: "real",
      ground_truth: null,
    };

    if (state.schemaMode === "synthetic") {
      lbl.textContent = "synthetic replay — ground_truth present only for synthetic rows";
      pre.textContent = JSON.stringify(syntheticEvent, null, 2);
    } else {
      lbl.textContent = "real sensor event — ground_truth is null, failed probe latency is null";
      pre.textContent = JSON.stringify(realEvent, null, 2);
    }
  }

  function initSamplePredictions() {
    const rows = state.results?.sample_predictions;
    const statsEl = document.getElementById("samples-stats");
    const tbody = document.getElementById("samples-tbody");
    if (!rows) {
      if (statsEl) statsEl.textContent = "Data unavailable: sample_predictions.csv missing.";
      if (tbody) tbody.innerHTML = `<tr><td colspan="6" class="panel-placeholder">Data unavailable: sample_predictions.csv missing.</td></tr>`;
      return;
    }

    state.samples = rows.map((r, i) => {
      const label = Number(r.label);
      const pred = Number(r.pred);
      const p = Number(r.p_anomaly);
      let status = "TN";
      if (label === 1 && pred === 1) status = "TP";
      else if (label === 0 && pred === 1) status = "FP";
      else if (label === 1 && pred === 0) status = "FN";
      return { idx: i + 1, condition: r.condition, label, pred, p_anomaly: p, status, isError: label !== pred };
    });

    const errorsOnlyEl = document.getElementById("filter-errors-only");
    const searchEl = document.getElementById("filter-sample-search");

    function renderTable() {
      const errorsOnly = errorsOnlyEl?.checked;
      const q = (searchEl?.value || "").trim().toLowerCase();
      const errCount = state.samples.filter((s) => s.isError).length;
      const fpCount = state.samples.filter((s) => s.status === "FP").length;
      const fnCount = state.samples.filter((s) => s.status === "FN").length;

      let filtered = state.samples.filter((s) => {
        if (errorsOnly && !s.isError) return false;
        if (q && !s.condition.toLowerCase().includes(q)) return false;
        return true;
      });
      const { col, dir } = state.sampleSort;
      const mult = dir === "asc" ? 1 : -1;
      filtered = [...filtered].sort((a, b) =>
        typeof a[col] === "number" ? (a[col] - b[col]) * mult : String(a[col]).localeCompare(String(b[col])) * mult
      );

      statsEl.innerHTML = `Showing <strong>${filtered.length}</strong> of <strong>${state.samples.length}</strong> SIMULATED windows &middot; Errors: <strong>${errCount}</strong> (FP: ${fpCount}, FN: ${fnCount})`;
      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="6" class="panel-placeholder">No matching simulated windows.</td></tr>`;
        return;
      }

      tbody.innerHTML = filtered
        .map((r) => {
          const pct = Math.max(0, Math.min(100, r.p_anomaly * 100));
          return `<tr class="${r.isError ? "row-error" : ""}">
            <td class="mono">${r.idx}</td>
            <td><code>${esc(r.condition)}</code></td>
            <td class="mono">${r.label === 1 ? "1 (fault)" : "0 (healthy)"}</td>
            <td class="mono">${r.pred === 1 ? "1 (anomaly)" : "0 (normal)"}</td>
            <td>${r.isError ? `<span class="badge badge-warn">${r.status} (ERROR)</span>` : `<span class="badge badge-ok">${r.status}</span>`}</td>
            <td><div class="prob-cell"><span class="prob-num">${r.p_anomaly.toFixed(3)}</span><div class="prob-track"><div class="prob-fill ${r.pred === 1 ? "is-anomaly" : "is-normal"}" style="width:${pct.toFixed(1)}%"></div><div class="prob-thresh"></div></div></div></td>
          </tr>`;
        })
        .join("");
    }

    document.querySelectorAll(".sort-btn").forEach((btn) => {
      btn.onclick = () => {
        const col = btn.dataset.sortCol;
        if (state.sampleSort.col === col) state.sampleSort.dir = state.sampleSort.dir === "asc" ? "desc" : "asc";
        else { state.sampleSort.col = col; state.sampleSort.dir = col === "p_anomaly" ? "desc" : "asc"; }
        renderTable();
      };
    });
    if (errorsOnlyEl) errorsOnlyEl.onchange = renderTable;
    if (searchEl) searchEl.oninput = renderTable;
    renderTable();
  }

  function renderFooter() {
    const footerEl = document.getElementById("footer-versions");
    if (!footerEl) return;
    const repSim = state.results?.report;
    const repReal = state.results?.report_real;
    const versions = repSim?.versions;
    const seed = repSim?.seed !== undefined ? repSim.seed : "not reported";
    const jsonDate = repReal?.date || repSim?.date || "not reported in JSON (README_REAL_DATA.md Results: 2026-11-29)";
    const verStr = versions ? Object.entries(versions).map(([k, v]) => `${k} ${v}`).join(" · ") : "not reported";
    const warns = state.results?.status?.sklearn_warnings || [];
    footerEl.innerHTML = `
      <span>Versions (report.json): ${esc(verStr)}</span>
      <span>Seed: ${esc(seed)}</span>
      <span>Report date: ${esc(jsonDate)}</span>
      <span>Endpoints: configured via CLOUD_URL / LOCAL_EDGE_URL</span>
      ${warns.length ? `<span>Runtime note: ${esc(warns[0])}</span>` : ""}
    `;
  }

  // ---------------------------------------------------------------------------
  // Event Wiring & Boot
  // ---------------------------------------------------------------------------
  function initControls() {
    document.getElementById("btn-run-compare")?.addEventListener("click", runCompareAction);
    document.getElementById("btn-run-spectrum")?.addEventListener("click", runSpectrumAction);
    document.getElementById("spec-channel")?.addEventListener("change", () => {
      if (state.lastSpectrum) runSpectrumAction();
    });
    document.getElementById("btn-replay-start")?.addEventListener("click", startReplay);
    document.getElementById("btn-replay-stop")?.addEventListener("click", stopReplay);
    document.getElementById("btn-refresh-history")?.addEventListener("click", refreshHistoryAndAlerts);

    document.getElementById("alerts-table-wrap")?.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-ack-id]");
      if (!btn) return;
      const id = btn.dataset.ackId;
      await fetchJsonSafe(`/api/alerts/${id}/ack`, { method: "POST" });
      await refreshHistoryAndAlerts();
    });

    document.querySelectorAll("[data-comp-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.compMode = btn.dataset.compMode;
        document.querySelectorAll("[data-comp-mode]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderCompBarAndMatrix();
      });
    });

    document.querySelectorAll("[data-why-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.whyModel = btn.dataset.whyModel;
        document.querySelectorAll("[data-why-model]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderWhyFlagged();
      });
    });

    document.querySelectorAll("[data-recall-source]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.recallSource = btn.dataset.recallSource;
        document.querySelectorAll("[data-recall-source]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderRecallByFault();
      });
    });

    document.querySelectorAll("[data-feat-source]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.featSource = btn.dataset.featSource;
        document.querySelectorAll("[data-feat-source]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderModelDetails();
      });
    });

    document.querySelectorAll("[data-schema-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.schemaMode = btn.dataset.schemaMode;
        document.querySelectorAll("[data-schema-mode]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderSchemaExample();
      });
    });
  }

  function renderAllCharts() {
    renderCompBarAndMatrix();
    renderLiveChart();
    renderWhyFlagged();
    renderSpectrumCharts();
    renderHistoryCharts();
    renderRecallByFault();
    renderHealthyFalseAlarm();
    renderThresholdTradeoff();
    renderRobustness();
    renderHumTradeoff();
    renderModelDetails();
    renderLatencyBudget();
  }

  async function boot() {
    initThemeControls();
    initTooltips();
    initControls();
    renderSchemaExample();

    const res = await fetchJsonSafe("/api/results");
    if (res.ok) {
      state.results = res.data;
      renderHealthBanner(res.data?.status?.health_state);
    }

    populatePresets();
    initRoutingSimulator();
    renderCompareCards(state.lastCompare);
    renderHeadlineKpis();
    renderNlnFactsAndOverview();
    initSamplePredictions();
    renderFooter();
    renderAllCharts();
    await refreshHistoryAndAlerts();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();

/* ==========================================================================
   Edge-Cloud Monitoring Tab (polls /api/edgecloud/*)
   ========================================================================== */
(function initEdgeCloudMonitoring() {
  var feedBody = document.getElementById("ec-feed-tbody");
  if (!feedBody) return;

  var startBtn = document.getElementById("ec-start-btn");
  var stopBtn = document.getElementById("ec-stop-btn");
  var sourceBadge = document.getElementById("ec-data-source");

  var seenTimestamps = new Set();
  var pollTimer = null;

  function setText(id, val) {
    var el = document.getElementById(id);
    if (el) el.textContent = val;
  }

  function fmtMs(v) {
    return v === null || v === undefined ? "—" : Number(v).toFixed(1) + " ms";
  }

  function drawBarChart(canvasId, labels, values, colors) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.clientWidth || 320;
    var h = canvas.clientHeight || Number(canvas.getAttribute("height")) || 180;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);

    var maxVal = Math.max.apply(null, values.concat([1]));
    var pad = 28;
    var barW = Math.max(24, (w - pad * 2) / (labels.length * 2));
    var step = (w - pad * 2) / Math.max(1, labels.length);

    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";

    labels.forEach(function (lbl, i) {
      var val = values[i] || 0;
      var barH = ((h - pad * 2) * val) / maxVal;
      var x = pad + i * step + (step - barW) / 2;
      var y = h - pad - barH;
      ctx.fillStyle = colors[i % colors.length];
      ctx.fillRect(x, y, barW, barH);
      ctx.fillStyle = getComputedStyle(document.body).color || "#888";
      ctx.fillText(String(val), x + barW / 2, y - 5);
      ctx.fillText(lbl, x + barW / 2, h - 8);
    });
  }

  function drawLineChart(canvasId, seriesList) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.clientWidth || 320;
    var h = canvas.clientHeight || Number(canvas.getAttribute("height")) || 180;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);

    var allVals = [];
    seriesList.forEach(function (s) {
      s.data.forEach(function (v) {
        if (v !== null && v !== undefined) allVals.push(v);
      });
    });

    var fg = getComputedStyle(document.body).color || "#888";
    if (!allVals.length) {
      ctx.fillStyle = fg;
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No data yet", w / 2, h / 2);
      return;
    }

    var minV = Math.min.apply(null, allVals);
    var maxV = Math.max.apply(null, allVals);
    if (maxV === minV) maxV = minV + 1;
    var pad = 24;

    seriesList.forEach(function (s) {
      var pts = s.data;
      if (!pts.length) return;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      var started = false;
      pts.forEach(function (v, i) {
        if (v === null || v === undefined) {
          started = false;
          return;
        }
        var x = pad + (i / Math.max(1, pts.length - 1)) * (w - pad * 2);
        var y = h - pad - ((v - minV) / (maxV - minV)) * (h - pad * 2);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    });

    ctx.fillStyle = fg;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("max " + maxV.toFixed(1), 6, 14);
    ctx.fillText("min " + minV.toFixed(1), 6, h - 6);
  }

  function updateHealth(h) {
    function setHealthValue(id, value) {
      setText(id, value);
      document.querySelectorAll('[data-ec-health="' + id + '"]').forEach(function (el) {
        el.textContent = value;
      });
    }

    setHealthValue("ec-h-edge", h.local_edge_available ? "Online (" + fmtMs(h.local_edge_latency_ms) + ")" : "Offline");
    setHealthValue("ec-h-cloud", h.azure_cloud_available ? "Online (" + fmtMs(h.azure_cloud_latency_ms) + ")" : "Offline");
    setHealthValue("ec-h-conn", h.cloud_connectivity === "connected" ? "Connected" : "Unreachable");
    setHealthValue("ec-h-proc", h.current_processing_location || "—");
    setHealthValue("ec-h-fail", String(h.recent_cloud_failures || 0));
    setHealthValue("ec-h-fb", h.fallback_occurring ? "Yes (Fallback)" : "No");

    var issues = [];
    if (!h.local_edge_available) issues.push("Local edge: " + (h.local_edge_error || h.local_edge_endpoint || "probe failed"));
    if (!h.azure_cloud_available) issues.push("Azure cloud: " + (h.azure_cloud_error || h.azure_cloud_endpoint || "probe failed"));
    var note = issues.length ? "Health probe issue — " + issues.join("; ") : "Both service health probes passed.";
    document.querySelectorAll("[data-ec-health-note]").forEach(function (el) {
      el.textContent = note;
    });

    document.querySelectorAll("[data-ec-engine-status]").forEach(function (el) {
      el.textContent = h.engine_running ? "Engine: Running (PID " + (h.engine_pid || "?") + ")" : "Engine: Stopped";
      el.className = "badge " + (h.engine_running ? "badge-ok" : "badge-neutral");
    });

    var overallEl = document.getElementById("ec-overall-health");
    if (overallEl && h.overall_status) {
      var cls = h.overall_status === "green" ? "badge-ok" : (h.overall_status === "amber" ? "badge-warn" : "badge-bad");
      overallEl.className = "badge " + cls;
      overallEl.textContent = "System: " + h.overall_status.toUpperCase();
      overallEl.title = h.overall_reason || "";
    }
  }

  function updateSummary(s) {
    setText("ec-r-total", String(s.total_predictions || 0));
    setText("ec-r-edge", (s.edge_count || 0) + " (" + (s.edge_pct || 0) + "%)");
    setText("ec-r-cloud", (s.cloud_count || 0) + " (" + (s.cloud_pct || 0) + "%)");
    setText("ec-r-fail", String(s.cloud_failures || 0));
    setText("ec-r-fb", String(s.fallback_count || 0));

    setText("ec-p-cloud-lat", fmtMs(s.avg_cloud_latency_ms));
    setText("ec-p-edge-inf", fmtMs(s.avg_edge_inference_ms));
    setText("ec-p-cloud-inf", fmtMs(s.avg_cloud_inference_ms));
    setText("ec-p-avg-rt", fmtMs(s.avg_total_roundtrip_ms));
    var minMax = (s.min_total_roundtrip_ms !== null && s.max_total_roundtrip_ms !== null)
      ? fmtMs(s.min_total_roundtrip_ms) + " / " + fmtMs(s.max_total_roundtrip_ms)
      : "—";
    setText("ec-p-minmax-rt", minMax);

    if (sourceBadge && s.latest_event && s.latest_event.data_source) {
      sourceBadge.textContent = "Source: " + s.latest_event.data_source;
    }

    drawBarChart("ec-chart-dist", ["Local Edge", "Azure Cloud"], [s.edge_count || 0, s.cloud_count || 0], ["#3b82f6", "#10b981"]);
    drawBarChart("ec-chart-anom", ["Normal", "Anomaly"], [s.normal_count || 0, s.anomaly_count || 0], ["#10b981", "#ef4444"]);
    drawBarChart(
      "ec-chart-inf",
      ["Edge Inf (ms)", "Cloud Inf (ms)"],
      [s.avg_edge_inference_ms || 0, s.avg_cloud_inference_ms || 0],
      ["#3b82f6", "#8b5cf6"]
    );
    drawWhyChart("ec-chart-why", s.latest_feature_deviations || []);
  }

  function drawWhyChart(canvasId, devs) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.clientWidth || 320;
    var h = canvas.clientHeight || Number(canvas.getAttribute("height")) || 240;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    var fg = getComputedStyle(document.body).color || "#888";
    if (!devs.length) {
      ctx.fillStyle = fg;
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for feature window…", w / 2, h / 2);
      return;
    }
    var maxAbs = Math.max.apply(null, devs.map(function (d) { return Math.abs(d.z_score); }).concat([1]));
    var rowH = Math.max(8, (h - 16) / devs.length);
    var midX = w * 0.55;
    var halfW = w * 0.35;
    ctx.font = "10px sans-serif";
    devs.forEach(function (d, i) {
      var y = 8 + i * rowH;
      var barW = (Math.abs(d.z_score) / maxAbs) * halfW;
      var x = d.z_score >= 0 ? midX : midX - barW;
      ctx.fillStyle = i < 3 ? "#ef4444" : (d.z_score >= 0 ? "#f59e0b" : "#3b82f6");
      ctx.fillRect(x, y + 1, Math.max(2, barW), Math.max(4, rowH - 3));
      ctx.fillStyle = fg;
      ctx.textAlign = "right";
      ctx.fillText(d.feature, midX - halfW - 4, y + rowH - 2);
    });
  }

  function drawConfidenceChart(canvasId, events) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.clientWidth || 320;
    var h = canvas.clientHeight || Number(canvas.getAttribute("height")) || 180;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    var pad = 24;
    var threshY = h - pad - 0.5 * (h - pad * 2);
    ctx.fillStyle = "rgba(239, 68, 68, 0.12)";
    ctx.fillRect(pad, pad, w - pad * 2, threshY - pad);
    ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, threshY);
    ctx.lineTo(w - pad, threshY);
    ctx.stroke();
    ctx.setLineDash([]);

    var pts = events.map(function (e) { return e.confidence; }).filter(function (v) { return v !== null && v !== undefined; });
    if (!pts.length) return;
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach(function (v, i) {
      var x = pad + (i / Math.max(1, pts.length - 1)) * (w - pad * 2);
      var y = h - pad - Math.min(1, Math.max(0, v)) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function drawLiveMetricChart(canvas, series, label, unit) {
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.clientWidth || 280;
    var h = 160;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);

    var fg = getComputedStyle(document.body).color || "#888";
    var border = getComputedStyle(document.documentElement).getPropertyValue("--border").trim() || "#d0d7de";
    var points = (series.values || []).filter(function (point) {
      return point.value !== null && point.value !== undefined && Number.isFinite(point.value);
    });

    var padLeft = 44;
    var padRight = 10;
    var padTop = 18;
    var padBottom = 34;
    ctx.font = "10px sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = fg;

    if (!points.length) {
      ctx.textAlign = "center";
      ctx.fillText("Waiting for measurements", w / 2, h / 2);
      return;
    }

    var values = points.map(function (point) { return point.value; });
    var minV = Math.min.apply(null, values);
    var maxV = Math.max.apply(null, values);
    if (minV === maxV) {
      var pad = Math.max(Math.abs(minV) * 0.05, 0.001);
      minV -= pad;
      maxV += pad;
    }

    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padLeft, padTop);
    ctx.lineTo(padLeft, h - padBottom);
    ctx.lineTo(w - padRight, h - padBottom);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.fillStyle = fg;
    ctx.fillText(maxV.toPrecision(4), padLeft - 4, padTop + 8);
    ctx.fillText(minV.toPrecision(4), padLeft - 4, h - padBottom);

    var categoryColor = series.category === "electrical" ? "#1d4ed8" : (series.category === "mechanical" ? "#7c3aed" : "#0f766e");
    ctx.strokeStyle = categoryColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    var started = false;
    points.forEach(function (point, i) {
      var x = padLeft + (i / Math.max(1, points.length - 1)) * (w - padLeft - padRight);
      var y = h - padBottom - ((point.value - minV) / (maxV - minV)) * (h - padTop - padBottom);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();

    ctx.fillStyle = fg;
    ctx.font = "9px sans-serif";
    ctx.textAlign = "left";
    var firstTimestamp = points[0].timestamp || "";
    var lastTimestamp = points[points.length - 1].timestamp || "";
    ctx.fillText(firstTimestamp.slice(11, 23), padLeft, h - 12);
    ctx.textAlign = "right";
    ctx.fillText(lastTimestamp.slice(11, 23), w - padRight, h - 12);

    ctx.textAlign = "left";
    ctx.fillStyle = fg;
    ctx.fillText(unit, padLeft, 10);
  }

  function renderLiveHealthMetrics(payload) {
    var metrics = payload && payload.metrics ? payload.metrics : {};
    var names = Object.keys(metrics);
    var status = document.getElementById("ec-metrics-status");

    if (!names.length) {
      if (status) status.textContent = "Waiting for events…";
      return;
    }

    names.forEach(function (featureName) {
      var metric = metrics[featureName];
      var containerId = "ec-metrics-" + metric.category;
      var container = document.getElementById(containerId);
      if (!container) return;

      var canvasId = "ec-metric-" + featureName;
      var canvas = document.getElementById(canvasId);
      if (!canvas) {
        var box = document.createElement("div");
        box.className = "ec-health-metric-box";
        box.innerHTML = '<h4 id="' + canvasId + '-title"></h4><canvas id="' + canvasId + '" aria-label="Live pump health metric"></canvas>';
        container.appendChild(box);
        canvas = document.getElementById(canvasId);
      }

      var validValues = (metric.values || []).filter(function (point) {
        return point.value !== null && point.value !== undefined && Number.isFinite(point.value);
      });
      var latest = validValues.length ? validValues[validValues.length - 1].value : null;
      var title = document.getElementById(canvasId + '-title');
      if (title) {
        title.textContent = metric.label + (latest === null ? " —" : " — " + latest.toPrecision(5) + " " + metric.unit);
      }
      drawLiveMetricChart(canvas, metric, metric.label, metric.unit);
    });

    if (status) {
      var latestCount = names.reduce(function (count, name) {
        return count + ((metrics[name].values || []).length ? 1 : 0);
      }, 0);
      status.textContent = latestCount ? latestCount + " / 21 metrics have values" : "Waiting for events…";
    }
  }

  function updateEvents(events) {
    if (!events || !events.length) return;

    var cloudLatSeries = events.map(function (e) { return e.cloud_latency_ms; });
    var rtSeries = events.map(function (e) { return e.total_roundtrip_ms; });
    var anomSeries = events.map(function (e) { return e.is_anomaly ? 1 : 0; });
    var routeSeries = events.map(function (e) {
      return (e.processed_by || "").toUpperCase().indexOf("AZURE") >= 0 ? 1 : 0;
    });

    drawLineChart("ec-chart-cloud-lat", [{ color: "#f59e0b", data: cloudLatSeries }]);
    drawLineChart("ec-chart-rt", [{ color: "#3b82f6", data: rtSeries }]);
    drawLineChart("ec-chart-activity", [{ color: "#ef4444", data: anomSeries }]);
    drawLineChart("ec-chart-routing", [{ color: "#10b981", data: routeSeries }]);
    drawConfidenceChart("ec-chart-confidence", events);

    var emptyRow = feedBody.querySelector(".empty-cell");
    if (emptyRow) feedBody.innerHTML = "";

    events.forEach(function (ev) {
      if (!ev.timestamp || seenTimestamps.has(ev.timestamp)) return;
      seenTimestamps.add(ev.timestamp);
      var tr = document.createElement("tr");
      var predLabel = ev.is_anomaly === true ? "Anomaly" : (ev.is_anomaly === false ? "Normal" : "—");
      var confLabel = ev.confidence !== null && ev.confidence !== undefined ? (ev.confidence * 100).toFixed(1) + "%" : "—";
      tr.innerHTML =
        "<td>" + ev.timestamp + "</td>" +
        "<td>" + predLabel + "</td>" +
        "<td>" + confLabel + "</td>" +
        "<td>" + (ev.processed_by || "—") + "</td>" +
        "<td>" + (ev.routing_reason || "—") + "</td>" +
        "<td>" + fmtMs(ev.total_roundtrip_ms) + "</td>";
      feedBody.insertBefore(tr, feedBody.firstChild);
    });

    while (feedBody.children.length > 50) {
      feedBody.removeChild(feedBody.lastChild);
    }
  }

  function updateAlerts(data) {
    var tbody = document.getElementById("ec-alerts-tbody");
    if (!tbody) return;
    var alerts = (data && data.alerts) || [];
    if (!alerts.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="empty-cell">No alerts recorded.</td></tr>';
      return;
    }
    tbody.innerHTML = "";
    alerts.slice(0, 20).forEach(function (a) {
      var tr = document.createElement("tr");
      var ackHtml = a.acknowledged
        ? '<span class="badge badge-ok">Acknowledged</span>'
        : '<button type="button" class="btn btn-secondary ec-ack-btn" data-id="' + a.id + '">Acknowledge</button>';
      tr.innerHTML =
        "<td>" + (a.timestamp || "—") + "</td>" +
        "<td>" + (a.severity || "—") + "</td>" +
        "<td>" + (a.probability !== undefined ? (a.probability * 100).toFixed(1) + "%" : "—") + "</td>" +
        "<td>" + (a.acknowledged ? "Acked" : "Open") + "</td>" +
        "<td>" + ackHtml + "</td>";
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll(".ec-ack-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var id = btn.getAttribute("data-id");
        fetch("/api/alerts/" + id + "/ack", { method: "POST" }).then(pollAll).catch(function () {});
      });
    });
  }

  var cachedHealthMetrics = null;
  var cachedSummary = null;
  var cachedEvents = null;

  function pollAll() {
    fetch("/api/edgecloud/health").then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(updateHealth).catch(function (error) {
      document.querySelectorAll("[data-ec-health-note]").forEach(function (el) {
        el.textContent = "Health monitor API failed: " + error.message;
      });
    });
    fetch("/api/edgecloud/summary").then(function (r) { return r.json(); }).then(function (s) {
      cachedSummary = s;
      updateSummary(s);
    }).catch(function () {});
    fetch("/api/alerts").then(function (r) { return r.json(); }).then(updateAlerts).catch(function () {});
    fetch("/api/edgecloud/health-metrics?limit=60").then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (payload) {
      cachedHealthMetrics = payload;
      renderLiveHealthMetrics(payload);
    }).catch(function (error) {
      var status = document.getElementById("ec-metrics-status");
      if (status) status.textContent = "Health metrics unavailable: " + error.message;
    });
    fetch("/api/edgecloud/events?limit=60").then(function (r) { return r.json(); }).then(function (d) {
      cachedEvents = d.events || [];
      updateEvents(cachedEvents);
    }).catch(function () {});
    fetch("/api/edgecloud/mode").then(function (r) { return r.json(); }).then(function (m) {
      var mode = (m && m.mode) || "real";
      var sel = document.getElementById("ec-mode-select");
      var pill = document.getElementById("ec-mode-pill");
      if (sel && sel.value !== mode) sel.value = mode;
      if (pill) {
        pill.textContent = mode === "real" ? "Mode: Real (96f)" : "Mode: Synthetic (21f)";
      }
    }).catch(function () {});
  }

  window.addEventListener("resize", function () {
    var tab = document.getElementById("tab-edgecloud");
    if (!tab || tab.hidden) return;
    if (cachedHealthMetrics) renderLiveHealthMetrics(cachedHealthMetrics);
    if (cachedSummary) updateSummary(cachedSummary);
    if (cachedEvents) updateEvents(cachedEvents);
  });

  if (startBtn) {
    startBtn.addEventListener("click", function () {
      fetch("/api/edgecloud/stream/start", { method: "POST" }).then(pollAll).catch(function () {});
    });
  }
  if (stopBtn) {
    stopBtn.addEventListener("click", function () {
      fetch("/api/edgecloud/stream/stop", { method: "POST" }).then(pollAll).catch(function () {});
    });
  }
  var modeSelect = document.getElementById("ec-mode-select");
  if (modeSelect) {
    modeSelect.addEventListener("change", function () {
      fetch("/api/edgecloud/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: modeSelect.value }),
      }).then(pollAll).catch(function () {});
    });
  }

  pollAll();
  pollTimer = window.setInterval(pollAll, 2000);
})();
