(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // State & Chart Registry
  // ---------------------------------------------------------------------------
  const state = {
    data: {},
    charts: {},
    heatmapMode: "both",
    recallSource: "real",
    featSource: "real",
    schemaMode: "synthetic",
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
    unseen_cv: "Unseen-conditions CV: GroupKFold(5) by condition (fault|severity|speed) so every scored window comes from a condition excluded from training.",
    seen_cv: "Seen-conditions CV: StratifiedKFold(5) over windows; conditions repeat across folds (optimistic reference).",
    heldout_test: "Held-out test: GroupShuffleSplit on 30% of simulated conditions, separate from CV.",
  };

  // ---------------------------------------------------------------------------
  // Utilities (Safe Fetch, CSV Parser, Formatting, Escaping)
  // ---------------------------------------------------------------------------
  async function fetchJsonSafe(path) {
    try {
      const res = await fetch(path, { cache: "no-store" });
      if (!res.ok) return { ok: false, path, status: res.status };
      const json = await res.json();
      return { ok: true, path, data: json };
    } catch {
      return { ok: false, path };
    }
  }

  async function fetchTextSafe(path) {
    try {
      const res = await fetch(path, { cache: "no-store" });
      if (!res.ok) return { ok: false, path, status: res.status };
      const text = await res.text();
      return { ok: true, path, data: text };
    } catch {
      return { ok: false, path };
    }
  }

  function parseCsv(text) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;

    for (let i = 0; i < text.length; i += 1) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (text[i + 1] === '"') {
            field += '"';
            i += 1;
          } else {
            inQuotes = false;
          }
        } else {
          field += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        row.push(field);
        field = "";
      } else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i += 1;
        row.push(field);
        if (row.some((cell) => cell !== "")) rows.push(row);
        row = [];
        field = "";
      } else {
        field += ch;
      }
    }
    if (field !== "" || row.length > 0) {
      row.push(field);
      if (row.some((cell) => cell !== "")) rows.push(row);
    }
    if (rows.length === 0) return [];
    const headers = rows[0];
    return rows.slice(1).map((cols) => {
      const obj = {};
      headers.forEach((h, idx) => {
        obj[h] = cols[idx] !== undefined ? cols[idx] : "";
      });
      return obj;
    });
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

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function makeChart(key, canvasId, wrapId, config) {
    destroyChart(key);
    const wrap = document.getElementById(wrapId);
    const canvas = document.getElementById(canvasId);
    if (!wrap || !canvas) return null;
    if (typeof window.Chart !== "function") {
      setPlaceholder(wrap, "Chart.js library unavailable (check network access to CDN).");
      return null;
    }
    const ctx = canvas.getContext("2d");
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
  // Theme Switcher & Tooltips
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
      const onChange = () => renderAllCharts();
      if (typeof mq.addEventListener === "function") {
        mq.addEventListener("change", onChange);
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
      const left = Math.min(
        window.innerWidth - tipEl.offsetWidth - 12,
        Math.max(12, rect.left)
      );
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
  // Section 2: Headline KPIs + NLN-EMP Facts & Overview Filter
  // ---------------------------------------------------------------------------
  function renderHeadlineKpis() {
    const realRes = state.data.reportReal;
    const realGrid = document.getElementById("kpi-real-grid");
    const realMeta = document.getElementById("kpi-real-meta");

    if (!realRes || !realRes.ok) {
      setPlaceholder(realGrid, "Data unavailable: report_real.json could not be loaded.");
    } else {
      const d = realRes.data;
      const t05 = d["threshold_0.5"] || {};
      const t90 = d.at_90pct_recall || {};
      realMeta.textContent = `${d.data || "NLN-EMP (real)"} · ${fmtInt(d.n_windows)} windows · ${fmtInt(d.n_conditions)} conditions · ${fmtInt(d.n_features)} features`;
      const cards = [
        {
          label: `ROC AUC ${tipButton("roc_auc")}`,
          value: typeof d.roc_auc === "number" ? d.roc_auc.toFixed(4) : "not reported",
          sub: "Threshold-free (report_real.json)",
        },
        {
          label: `Balanced Accuracy ${tipButton("balanced_accuracy")}`,
          value: fmtMetric(t05.balanced_accuracy, 4),
          sub: "At threshold 0.5",
        },
        {
          label: `Fault Recall ${tipButton("recall")}`,
          value: fmtPct(t05.recall),
          sub: `Exact ${fmtMetric(t05.recall, 4)} at thr 0.5`,
        },
        {
          label: `Healthy False Alarm ${tipButton("healthy_false_alarm")}`,
          value: fmtPct(t05.healthy_false_alarm),
          sub: `At thr 0.5 · ${fmtPct(t90.healthy_false_alarm)} at thr ${fmtMetric(t90.threshold, 4)}`,
        },
        {
          label: `F1 Score ${tipButton("f1")}`,
          value: fmtMetric(t05.f1, 3),
          sub: `Precision ${fmtMetric(t05.precision, 3)} at thr 0.5`,
        },
      ];
      realGrid.innerHTML = cards
        .map(
          (c) => `
          <div class="kpi-card">
            <div class="kpi-label">${c.label}</div>
            <div class="kpi-value">${esc(c.value)}</div>
            <div class="kpi-sub">${esc(c.sub)}</div>
          </div>`
        )
        .join("");
    }

    const simRes = state.data.reportSim;
    const simGrid = document.getElementById("kpi-sim-grid");
    const simMeta = document.getElementById("kpi-sim-meta");

    if (!simRes || !simRes.ok) {
      setPlaceholder(simGrid, "Data unavailable: report.json could not be loaded.");
    } else {
      const d = simRes.data;
      const unseen = (d.unseen_conditions_cv && d.unseen_conditions_cv.pooled) || {};
      const seen = (d.seen_conditions_cv && d.seen_conditions_cv.pooled) || {};
      const held = d.heldout_test || {};
      simMeta.innerHTML = `<span class="badge badge-sim">SIMULATED</span> ${fmtInt(d.n_windows)} windows · ${fmtInt(d.n_conditions)} conditions · ${fmtInt(d.n_features)} features · ${fmtPct(d.anomalous_share)} anomalous share`;

      const cards = [
        {
          label: `Unseen-Conditions F1 (SIMULATED) ${tipButton("unseen_cv")}`,
          value: fmtMetric(unseen.f1, 3),
          sub: `Fold mean ${fmtMetric(d.unseen_conditions_cv?.fold_f1_mean, 3)} ± ${fmtMetric(d.unseen_conditions_cv?.fold_f1_std, 3)}`,
        },
        {
          label: `Unseen-Conditions Recall (SIMULATED) ${tipButton("recall")}`,
          value: fmtPct(unseen.recall),
          sub: `Metric ${fmtMetric(unseen.recall, 3)} · Precision ${fmtMetric(unseen.precision, 3)}`,
        },
        {
          label: `Seen-Conditions F1 (SIMULATED) ${tipButton("seen_cv")}`,
          value: fmtMetric(seen.f1, 3),
          sub: `Recall ${fmtPct(seen.recall)} (optimistic ref.)`,
        },
        {
          label: `Held-out Test F1 (SIMULATED) ${tipButton("heldout_test")}`,
          value: fmtMetric(held.f1, 3),
          sub: `Recall ${fmtPct(held.recall)} · ${fmtInt(held.n_windows)} windows`,
        },
      ];
      simGrid.innerHTML = cards
        .map(
          (c) => `
          <div class="kpi-card">
            <div class="kpi-label">${c.label}</div>
            <div class="kpi-value">${esc(c.value)}</div>
            <div class="kpi-sub">${esc(c.sub)}</div>
          </div>`
        )
        .join("");
    }
  }

  function renderNlnIndexFacts() {
    const body = document.getElementById("nln-index-body");
    const res = state.data.nlnIndex;
    if (!res || !res.ok) {
      setPlaceholder(body, "Data unavailable: nln_emp_index.json could not be loaded.");
      return;
    }
    const idx = res.data;
    const blocks = Array.isArray(idx.blocks) ? idx.blocks : [];
    const files = blocks.flatMap((b) => (Array.isArray(b.files) ? b.files : []));
    const setups = new Set();
    const modalities = new Set();
    const speeds = new Set();
    files.forEach(([path]) => {
      const parts = String(path).split("/");
      if (parts.length >= 3) {
        modalities.add(parts[0]);
        setups.add(parts[1]);
        speeds.add(parts[2]);
      }
    });
    const sizeGb = typeof idx.outer_pack_size === "number"
      ? `${(idx.outer_pack_size / 1e9).toFixed(2)} GB`
      : "not reported";

    body.innerHTML = `
      <div class="facts-grid">
        <div class="fact-item"><span>Outer archive size</span><strong>${esc(sizeGb)}</strong></div>
        <div class="fact-item"><span>LZMA2 blocks</span><strong>${fmtInt(blocks.length)}</strong></div>
        <div class="fact-item"><span>Channel CSV files</span><strong>${fmtInt(files.length)}</strong></div>
        <div class="fact-item"><span>Motor setups</span><strong>${esc([...setups].sort().join(", ") || "not reported")}</strong></div>
        <div class="fact-item"><span>Modalities</span><strong>${esc([...modalities].sort().join(", ") || "not reported")}</strong></div>
        <div class="fact-item"><span>Speed settings (%)</span><strong>${esc([...speeds].sort((a, b) => Number(a) - Number(b)).join(", ") || "not reported")}</strong></div>
      </div>
    `;
  }

  function renderNlnOverview() {
    const summaryEl = document.getElementById("nln-overview-summary");
    const setupSel = document.getElementById("overview-setup-filter");
    const condSel = document.getElementById("overview-condition-filter");
    const res = state.data.nlnOverview;

    if (!res || !res.ok) {
      setPlaceholder(summaryEl, "Data unavailable: nln_emp_measurement_overview.csv could not be loaded.");
      return;
    }
    state.overviewRows = parseCsv(res.data);

    const setups = [...new Set(state.overviewRows.map((r) => r.setup).filter(Boolean))];
    const conditions = [...new Set(state.overviewRows.map((r) => r.failure).filter(Boolean))].sort();

    setupSel.innerHTML = `<option value="all">All setups (${setups.length})</option>` +
      setups.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
    condSel.innerHTML = `<option value="all">All conditions (${conditions.length})</option>` +
      conditions.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");

    function updateOverviewList() {
      const sVal = setupSel.value;
      const cVal = condSel.value;
      const filtered = state.overviewRows.filter(
        (r) => (sVal === "all" || r.setup === sVal) && (cVal === "all" || r.failure === cVal)
      );
      if (filtered.length === 0) {
        summaryEl.textContent = "No operating points match the selected filters.";
        return;
      }
      const rowsHtml = filtered
        .slice(0, 30)
        .map(
          (r) => `<tr>
            <td>${esc(r.setup)}</td>
            <td>${esc(r.failure)}${r.severity ? ` sev ${esc(r.severity)}` : ""}</td>
            <td class="mono">${esc(r.speed_pct)}</td>
            <td class="mono">${esc(r.rpm)}</td>
            <td class="mono">${esc(r.pressure_bar)}</td>
            <td class="mono">${esc(r.flow_m3h)}</td>
          </tr>`
        )
        .join("");
      const truncated = filtered.length > 30 ? `<div class="kpi-sub">Showing first 30 of ${filtered.length} matching conditions.</div>` : "";
      summaryEl.innerHTML = `
        <table class="data-table">
          <thead><tr><th>Setup</th><th>Condition</th><th>Speed</th><th>RPM</th><th>bar</th><th>m&sup3;/h</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>${truncated}
      `;
    }

    setupSel.addEventListener("change", updateOverviewList);
    condSel.addEventListener("change", updateOverviewList);
    updateOverviewList();
  }

  // ---------------------------------------------------------------------------
  // Section 3: Real vs Simulated Transfer
  // ---------------------------------------------------------------------------
  function renderTransferChart() {
    const res = state.data.reportComparison;
    const wrap = document.getElementById("transfer-chart-wrap");
    if (!res || !res.ok || !res.data.full || !res.data.full.nln) {
      setPlaceholder(wrap, "Data unavailable: report_comparison.json (full.nln) could not be loaded.");
      return;
    }
    const nln = res.data.full.nln;
    const c = themeColors();
    const models = ["S", "R", "S+R"];
    const metrics = [
      { key: "balanced_accuracy", label: "Balanced accuracy" },
      { key: "recall", label: "Fault recall" },
      { key: "healthy_false_alarm", label: "Healthy false alarm" },
    ];

    const colors = {
      S: c.sim,
      R: c.real,
      "S+R": c.normal,
    };
    const labelsMap = {
      S: "S (SIMULATED-trained)",
      R: "R (Real-trained)",
      "S+R": "S+R (Simulated + Real)",
    };

    makeChart("transfer", "chart-transfer", "transfer-chart-wrap", {
      type: "bar",
      data: {
        labels: metrics.map((m) => m.label),
        datasets: models.map((m) => ({
          label: labelsMap[m],
          data: metrics.map((met) => (nln[m] ? nln[m][met.key] : null)),
          backgroundColor: colors[m],
          borderWidth: 0,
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
              label: (ctx) => {
                const v = ctx.parsed.y;
                return `${ctx.dataset.label}: ${fmtMetric(v, 3)} (${fmtPct(v)})`;
              },
            },
          },
        },
        scales: {
          x: {
            ticks: { color: c.text },
            grid: { color: c.border },
          },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Share (0-1)", color: c.muted },
            ticks: {
              color: c.muted,
              callback: (v) => (v <= 1 ? v.toFixed(1) : ""),
            },
            grid: { color: c.border },
          },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 4: Cross-Source Heatmap
  // ---------------------------------------------------------------------------
  function heatmapCellStyle(val) {
    if (typeof val !== "number" || Number.isNaN(val)) return "";
    // Flat perceptual step colours readable in light and dark themes
    const isDark =
      document.documentElement.getAttribute("data-theme") === "dark" ||
      (!document.documentElement.hasAttribute("data-theme") &&
        window.matchMedia &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);

    const clamped = Math.max(0.45, Math.min(1, val));
    const norm = (clamped - 0.45) / 0.55; // 0..1
    if (isDark) {
      const alpha = (0.14 + norm * 0.42).toFixed(2);
      const bg = val >= 0.7 ? `rgba(45, 212, 191, ${alpha})` : `rgba(248, 113, 113, ${0.34 - norm * 0.16})`;
      return `background:${bg};color:#e6edf3;`;
    }
    const alpha = (0.10 + norm * 0.36).toFixed(2);
    const bg = val >= 0.7 ? `rgba(15, 118, 110, ${alpha})` : `rgba(185, 28, 28, ${0.26 - norm * 0.14})`;
    return `background:${bg};color:#1b2129;`;
  }

  function renderHeatmapBlock(title, blockData, sourcesMeta) {
    const cols = [
      { key: "S", label: "S (SIMULATED)" },
      { key: "R", label: "R (Real)" },
      { key: "S+R", label: "S+R (Mixed)" },
      { key: "R_unseen_source", label: "R_unseen_source" },
    ];
    const sourceNames = Object.keys(blockData || {}).sort();

    const rowsHtml = sourceNames
      .map((src) => {
        const entry = blockData[src] || {};
        const meta = sourcesMeta[src] || {};
        const metaText = meta.windows
          ? `${fmtInt(meta.windows)} win · ${fmtInt(meta.conditions)} cond · ${fmtPct(meta.anomalous_share)} fault`
          : "";
        const cells = cols
          .map((col) => {
            const m = entry[col.key];
            if (!m || typeof m.balanced_accuracy !== "number") {
              return `<td class="heatmap-cell heatmap-na" data-tip="${esc(`${src} / ${col.label}: not applicable or not evaluated`)}">n/a</td>`;
            }
            const tip = `${src} (${col.label}): bal.acc ${fmtMetric(m.balanced_accuracy, 3)}, F1 ${fmtMetric(m.f1, 3)}, recall ${fmtPct(m.recall)}, false alarm ${fmtPct(m.healthy_false_alarm)}`;
            return `<td class="heatmap-cell" tabindex="0" style="${heatmapCellStyle(m.balanced_accuracy)}" data-tip="${esc(tip)}">${fmtMetric(m.balanced_accuracy, 3)}</td>`;
          })
          .join("");

        return `<tr>
          <th class="row-head" scope="row">${esc(src)}<span class="source-meta-line">${esc(metaText)}</span></th>
          ${cells}
        </tr>`;
      })
      .join("");

    return `
      <div class="heatmap-block">
        <h3>${esc(title)}</h3>
        <div class="table-wrap">
          <table class="heatmap-table">
            <thead>
              <tr>
                <th class="row-head">Real Source</th>
                ${cols.map((c) => `<th>${esc(c.label)}</th>`).join("")}
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  function renderHeatmap() {
    const container = document.getElementById("heatmap-container");
    const res = state.data.reportComparison;
    if (!res || !res.ok) {
      setPlaceholder(container, "Data unavailable: report_comparison.json could not be loaded.");
      return;
    }
    const rep = res.data;
    const sourcesMeta = rep.sources || {};
    const blocks = [];
    if (state.heatmapMode === "core" || state.heatmapMode === "both") {
      blocks.push(renderHeatmapBlock("Core vibration features (14 features, 0-1 kHz)", rep.core, sourcesMeta));
    }
    if (state.heatmapMode === "all" || state.heatmapMode === "both") {
      blocks.push(renderHeatmapBlock("All real sources (core + process features; S is n/a)", rep.all, sourcesMeta));
    }
    container.innerHTML = blocks.join("");
  }

  // ---------------------------------------------------------------------------
  // Section 5: Real-Model Recall by Fault (with Simulated Toggle)
  // ---------------------------------------------------------------------------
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
      ctx.strokeStyle = opts.color || "#92400e";
      ctx.lineWidth = 1.5;
      ctx.moveTo(xPos, chartArea.top);
      ctx.lineTo(xPos, chartArea.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color || "#92400e";
      ctx.font = "600 11px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(opts.label || "0.900 target", xPos - 4, chartArea.top + 12);
      ctx.restore();
    },
  };

  function renderRecallByFault() {
    const c = themeColors();
    const badgeBar = document.getElementById("recall-fault-badge-bar");
    const descEl = document.getElementById("recall-fault-desc");
    const capEl = document.getElementById("recall-fault-caption");
    const wrap = document.getElementById("recall-fault-chart-wrap");

    const isReal = state.recallSource === "real";
    const res = isReal ? state.data.reportReal : state.data.reportSim;
    if (!res || !res.ok) {
      setPlaceholder(wrap, `Data unavailable: ${isReal ? "report_real.json" : "report.json"} could not be loaded.`);
      return;
    }

    const map = isReal
      ? res.data.recall_by_fault
      : res.data.unseen_conditions_cv && res.data.unseen_conditions_cv.recall_by_fault;

    if (!map) {
      setPlaceholder(wrap, "Fault recall breakdown not reported in file.");
      return;
    }

    if (isReal) {
      badgeBar.innerHTML = `<span class="badge badge-real">REAL DATA · report_real.json</span>`;
      descEl.innerHTML = `Real NLN-EMP model (<code>report_real.json</code>) recall per fault family with 0.900 reference line.`;
      capEl.textContent = "On real NLN-EMP data, 18 of 20 fault families exceed 0.900; stator short (0.359) and align angular (0.753) are highlighted as the weakest faults.";
    } else {
      badgeBar.innerHTML = `<span class="badge badge-sim">SIMULATED · report.json (unseen-conditions CV)</span>`;
      descEl.innerHTML = `Simulated model (<code>report.json</code>, <code>SIMULATED</code>) unseen-conditions CV recall per fault family with 0.900 reference line.`;
      capEl.textContent = "SIMULATED: Bearing grease contamination (0.160) and Broken rotor bar (0.757) are masked under simulated hum augmentation.";
    }

    const entries = Object.entries(map).sort((a, b) => a[1] - b[1]);
    const weakSet = isReal
      ? new Set(["stator short", "align angular"])
      : new Set(["Bearing grease contamination", "Broken rotor bar"]);

    const bgColors = entries.map(([name, val]) => {
      if (weakSet.has(name) || val < 0.9) return c.anomaly;
      return isReal ? c.real : c.sim;
    });

    makeChart("recallFault", "chart-recall-fault", "recall-fault-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k]) => k),
        datasets: [
          {
            label: isReal ? "Real recall (NLN-EMP)" : "SIMULATED recall (unseen CV)",
            data: entries.map(([, v]) => v),
            backgroundColor: bgColors,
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
          tooltip: {
            callbacks: {
              label: (ctx) => `Recall: ${fmtMetric(ctx.parsed.x, 4)} (${fmtPct(ctx.parsed.x)})`,
            },
          },
        },
        scales: {
          x: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Recall share (0-1)", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
          y: {
            ticks: { color: c.text, font: { size: 11 } },
            grid: { display: false },
          },
        },
      },
      plugins: [targetLinePlugin],
    });
  }

  // ---------------------------------------------------------------------------
  // Section 6: False Alarms by Healthy Variant (Real NLN-EMP)
  // ---------------------------------------------------------------------------
  function renderHealthyFalseAlarm() {
    const res = state.data.reportReal;
    const wrap = document.getElementById("healthy-fa-chart-wrap");
    if (!res || !res.ok || !res.data.false_alarm_by_healthy_variant) {
      setPlaceholder(wrap, "Data unavailable: report_real.json false_alarm_by_healthy_variant could not be loaded.");
      return;
    }
    const c = themeColors();
    const entries = Object.entries(res.data.false_alarm_by_healthy_variant);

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
              afterLabel: () => "Session-to-session rig re-assembly changes look like faults.",
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text }, grid: { display: false } },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "False-alarm share (0-1)", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 7: Threshold Trade-off (2 discrete points + AUC number only)
  // ---------------------------------------------------------------------------
  function renderThresholdTradeoff() {
    const res = state.data.reportReal;
    const sumEl = document.getElementById("threshold-summary");
    const wrap = document.getElementById("threshold-chart-wrap");
    if (!res || !res.ok) {
      setPlaceholder(sumEl, "Data unavailable: report_real.json could not be loaded.");
      setPlaceholder(wrap, "Data unavailable: report_real.json could not be loaded.");
      return;
    }
    const d = res.data;
    const t05 = d["threshold_0.5"] || {};
    const t90 = d.at_90pct_recall || {};

    sumEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">ROC AUC (number only) ${tipButton("roc_auc")}</div>
        <div class="kpi-value">${typeof d.roc_auc === "number" ? d.roc_auc.toFixed(4) : "not reported"}</div>
        <div class="kpi-sub">No ROC curve points in file</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Operating point: Threshold 0.5</div>
        <div class="kpi-value">${fmtPct(t05.healthy_false_alarm)} FA</div>
        <div class="kpi-sub">Recall ${fmtPct(t05.recall)} (${fmtMetric(t05.recall, 4)})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Operating point: Threshold ${fmtMetric(t90.threshold, 4)}</div>
        <div class="kpi-value">${fmtPct(t90.healthy_false_alarm)} FA</div>
        <div class="kpi-sub">90.0% fault recall target</div>
      </div>
    `;

    const c = themeColors();
    makeChart("threshold", "chart-threshold", "threshold-chart-wrap", {
      type: "bar",
      data: {
        labels: ["Threshold 0.5000", `Threshold ${fmtMetric(t90.threshold, 4)} (90% recall)`],
        datasets: [
          {
            label: "Fault recall (share 0-1)",
            data: [t05.recall ?? null, 0.9],
            backgroundColor: c.real,
            borderRadius: 3,
          },
          {
            label: "Healthy false alarm (share 0-1)",
            data: [t05.healthy_false_alarm ?? null, t90.healthy_false_alarm ?? null],
            backgroundColor: c.anomaly,
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmtMetric(ctx.parsed.y, 4)} (${fmtPct(ctx.parsed.y)})`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text }, grid: { display: false } },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Share (0-1)", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 8: Robustness Stress Test (SIMULATED, OOD separated)
  // ---------------------------------------------------------------------------
  function renderRobustness() {
    const res = state.data.reportRobustness;
    const inWrap = document.getElementById("robustness-inrange-wrap");
    const oodWrap = document.getElementById("robustness-ood-wrap");
    if (!res || !res.ok || !res.data.scenarios) {
      setPlaceholder(inWrap, "Data unavailable: report_robustness.json could not be loaded.");
      setPlaceholder(oodWrap, "Data unavailable: report_robustness.json could not be loaded.");
      return;
    }

    const scenarios = res.data.scenarios;
    const c = themeColors();

    const inKeys = [
      "clean_healthy",
      "inrange_hum_healthy",
      "noisy_variant_healthy",
      "clean_faults",
      "inrange_hum_faults",
    ].filter((k) => scenarios[k]);

    const oodKeys = ["ood_hum_healthy", "ood_hum_faults"].filter((k) => scenarios[k]);

    function buildScenarioChart(key, canvasId, wrapId, keys) {
      const labels = keys.map((k) => {
        const s = scenarios[k];
        const kindTag = s.kind === "fault" ? "recall" : "false alarm";
        return `${k} (${kindTag})`;
      });
      const values = keys.map((k) => {
        const s = scenarios[k];
        return s.kind === "fault" ? s.recall : s.false_alarm_rate;
      });
      const bg = keys.map((k) => {
        const s = scenarios[k];
        if (s.kind === "fault") return c.sim;
        return s.false_alarm_rate > 0.5 ? c.anomaly : c.normal;
      });

      makeChart(key, canvasId, wrapId, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: "SIMULATED rate (0-1)",
              data: values,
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
                  const k = keys[ctx.dataIndex];
                  const s = scenarios[k];
                  const metricName = s.kind === "fault" ? "Recall" : "False alarm";
                  return `SIMULATED ${metricName}: ${fmtPct(ctx.parsed.x)} (n=${s.n})`;
                },
                afterLabel: (ctx) => {
                  const k = keys[ctx.dataIndex];
                  const s = scenarios[k];
                  if (!s.lowest_family_recall) return "";
                  const parts = Object.entries(s.lowest_family_recall).map(
                    ([f, v]) => `${f}: ${fmtPct(v)}`
                  );
                  return `Lowest families: ${parts.join(", ")}`;
                },
              },
            },
          },
          scales: {
            x: {
              min: 0,
              max: 1.05,
              title: { display: true, text: "Rate share (0-1) · SIMULATED", color: c.muted },
              ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
              grid: { color: c.border },
            },
            y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          },
        },
      });
    }

    buildScenarioChart("robustIn", "chart-robustness-inrange", "robustness-inrange-wrap", inKeys);
    buildScenarioChart("robustOod", "chart-robustness-ood", "robustness-ood-wrap", oodKeys);
  }

  // ---------------------------------------------------------------------------
  // Section 9: Hum Augmentation Trade-off (SIMULATED)
  // ---------------------------------------------------------------------------
  function renderHumTradeoff() {
    const simRes = state.data.reportSim;
    const noHumRes = state.data.reportNoHum;
    const wrap = document.getElementById("hum-chart-wrap");

    if (!simRes || !simRes.ok || !noHumRes || !noHumRes.ok) {
      setPlaceholder(wrap, "Data unavailable: report.json and/or report_no_hum_aug.json could not be loaded.");
      return;
    }

    const withHum = simRes.data.unseen_conditions_cv || {};
    const noHum = noHumRes.data.unseen_conditions_cv || {};
    const c = themeColors();

    const rows = [
      {
        label: "Healthy noisy env (false alarm)",
        withVal: withHum.false_alarm_rate_by_healthy_variant?.["Healthy noisy environment"],
        noVal: noHum.false_alarm_rate_by_healthy_variant?.["Healthy noisy environment"],
      },
      {
        label: "Bearing grease contam. (recall)",
        withVal: withHum.recall_by_fault?.["Bearing grease contamination"],
        noVal: noHum.recall_by_fault?.["Bearing grease contamination"],
      },
      {
        label: "Broken rotor bar (recall)",
        withVal: withHum.recall_by_fault?.["Broken rotor bar"],
        noVal: noHum.recall_by_fault?.["Broken rotor bar"],
      },
      {
        label: "Hum-only healthy (false alarm)",
        withVal: withHum.by_hum?.hum?.healthy_false_alarm_rate,
        noVal: noHum.by_hum?.hum?.healthy_false_alarm_rate,
      },
    ];

    makeChart("hum", "chart-hum", "hum-chart-wrap", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [
          {
            label: "With hum aug (report.json · SIMULATED)",
            data: rows.map((r) => r.withVal ?? null),
            backgroundColor: c.normal,
            borderRadius: 3,
          },
          {
            label: "No hum aug (report_no_hum_aug.json · SIMULATED)",
            data: rows.map((r) => r.noVal ?? null),
            backgroundColor: c.anomaly,
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmtPct(ctx.parsed.y)} (${fmtMetric(ctx.parsed.y, 3)})`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          y: {
            min: 0,
            max: 1.05,
            title: { display: true, text: "Share (0-1) · SIMULATED", color: c.muted },
            ticks: { color: c.muted, callback: (v) => (v <= 1 ? v.toFixed(1) : "") },
            grid: { color: c.border },
          },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 10: Feature Importance
  // ---------------------------------------------------------------------------
  function renderFeaturesSection() {
    const container = document.getElementById("features-view-container");
    const capEl = document.getElementById("features-caption");
    const c = themeColors();

    const colorForType = {
      vibration: c.ftVib,
      current: c.ftCur,
      voltage: c.ftVolt,
      extended: c.ftExt,
      "per-channel": c.ftCh,
    };

    if (state.featSource === "real") {
      const res = state.data.reportReal;
      if (!res || !res.ok) {
        setPlaceholder(container, "Data unavailable: report_real.json could not be loaded.");
        return;
      }
      const d = res.data;
      const imp = d.feature_importance;
      if (imp && typeof imp === "object") {
        // If a future report_real.json adds feature_importance, plot top bars
        const entries = Object.entries(imp).sort((a, b) => b[1] - a[1]);
        container.innerHTML = `<div class="chart-wrap chart-wrap-tall" id="features-chart-wrap"><canvas id="chart-features"></canvas></div>`;
        makeChart("features", "chart-features", "features-chart-wrap", {
          type: "bar",
          data: {
            labels: entries.map(([k]) => k),
            datasets: [
              {
                label: "Real-data feature importance (NLN-EMP)",
                data: entries.map(([, v]) => v),
                backgroundColor: entries.map(([k]) => colorForType[getFeatureType(k)]),
              },
            ],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { title: { display: true, text: "Importance share (0-1)", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
              y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
            },
          },
        });
      } else {
        destroyChart("features");
        const features = Array.isArray(d.features) ? d.features : [];
        const chipsHtml = features
          .map((name) => {
            const ftype = getFeatureType(name);
            return `<div class="feature-chip type-${esc(ftype)}">
              <code>${esc(name)}</code>
              <span class="feature-chip-val">${esc(ftype)} &middot; not reported</span>
            </div>`;
          })
          .join("");
        container.innerHTML = `
          <div class="real-features-notice">
            <span class="badge badge-real">REAL-DATA MODEL (NLN-EMP, ${fmtInt(d.n_features)} features)</span>
            <strong>Feature importance values: not reported</strong> in <code>report_real.json</code>. Below are all ${fmtInt(features.length)} features listed in <code>report_real.json</code>, coloured by signal type.
          </div>
          <div class="feature-chips-grid">${chipsHtml}</div>
        `;
        capEl.textContent = "Real-data NLN-EMP model uses 96 features (21 window features + 75 per-accelerometer ch1-ch5 features); importance values are not reported in report_real.json.";
      }
      return;
    }

    // Simulated 21 features
    const simRes = state.data.reportSim;
    if (!simRes || !simRes.ok || !simRes.data.feature_importance) {
      setPlaceholder(container, "Data unavailable: report.json feature_importance could not be loaded.");
      return;
    }
    const entries = Object.entries(simRes.data.feature_importance).sort((a, b) => b[1] - a[1]);
    container.innerHTML = `
      <div class="status-inline" style="margin-bottom:8px;">
        <span class="badge badge-sim">SIMULATED MODEL (report.json &middot; 21 features)</span>
      </div>
      <div class="chart-wrap chart-wrap-tall" id="features-chart-wrap">
        <canvas id="chart-features" aria-label="Simulated model 21 feature importance chart"></canvas>
      </div>
    `;
    capEl.textContent = "SIMULATED model (report.json): cur_thd (0.269) and vib_band_high (0.119) carry the largest Gini importance weights across the 21 features.";

    makeChart("features", "chart-features", "features-chart-wrap", {
      type: "bar",
      data: {
        labels: entries.map(([k]) => k),
        datasets: [
          {
            label: "SIMULATED importance",
            data: entries.map(([, v]) => v),
            backgroundColor: entries.map(([k]) => colorForType[getFeatureType(k)]),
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
                const name = entries[ctx.dataIndex][0];
                return `${getFeatureType(name)}: ${fmtMetric(ctx.parsed.x, 4)} (${fmtPct(ctx.parsed.x)})`;
              },
            },
          },
        },
        scales: {
          x: {
            min: 0,
            title: { display: true, text: "Importance share (0-1) · SIMULATED", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
          y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 11: Interactive Routing Rule Evaluator
  // ---------------------------------------------------------------------------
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
      const vib = parseFloat(vibIn.value);
      const probeFail = probeFailIn.checked;
      const cloudFail = cloudFailIn.checked;
      const lat = probeFail ? 9999.0 : parseFloat(latIn.value);

      vibVal.textContent = vib.toFixed(1);
      latVal.textContent = probeFail ? "9999 (sentinel -> null)" : String(lat);
      latIn.disabled = probeFail;

      let ruleId = "default";
      let target = "AZURE_CLOUD";
      let reason = "PRIMARY DEFAULT STATE -> Data routed directly to Azure Cloud (CLOUD_URL)";

      if (vib >= 9.0) {
        ruleId = "emergency";
        target = "LOCAL_EDGE";
        reason = `CRITICAL EMERGENCY (Vib ${vib.toFixed(1)} >= 9.0) -> Immediate local safety action (0ms WAN lag, LOCAL_EDGE_URL)`;
      } else if (lat >= 9999.0 || lat > 100.0) {
        ruleId = "degraded";
        target = "LOCAL_EDGE";
        reason = `NETWORK DEGRADED (Cloud Lag ${lat.toFixed(1)}ms > 100.0ms) -> Local Edge Fallback (LOCAL_EDGE_URL)`;
      } else if (cloudFail) {
        ruleId = "fallback";
        target = "LOCAL_EDGE_FALLBACK";
        reason = "PRIMARY DEFAULT STATE -> Data routed directly to Azure Cloud | [AZURE REQUEST FAILED -> AUTOMATIC EDGE FALLBACK]";
      }

      document.querySelectorAll(".routing-table tbody tr").forEach((tr) => {
        tr.classList.toggle("row-active-rule", tr.dataset.ruleId === ruleId);
      });

      resultEl.textContent = `routing_decision: "${target}" | cloud_latency_ms: ${probeFail ? "null" : lat.toFixed(1)} | reason: ${reason}`;
    }

    [vibIn, latIn, probeFailIn, cloudFailIn].forEach((el) => {
      el.addEventListener("input", evaluate);
      el.addEventListener("change", evaluate);
    });
    evaluate();
  }

  // ---------------------------------------------------------------------------
  // Section 12: Latency Budget
  // ---------------------------------------------------------------------------
  function renderLatencyBudget() {
    const cardsEl = document.getElementById("latency-cards");
    const wrap = document.getElementById("latency-chart-wrap");
    const simRes = state.data.reportSim;
    const base15Res = state.data.reportBase15;
    const realRes = state.data.reportReal;

    const ms21 = simRes && simRes.ok ? simRes.data.model_only_inference_ms_per_window : null;
    const ms15 = base15Res && base15Res.ok ? base15Res.data.model_only_inference_ms_per_window : null;
    const msReal = realRes && realRes.ok ? realRes.data.model_only_inference_ms_per_window : null;

    cardsEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Model-only (21 feat, report.json)</div>
        <div class="kpi-value">${ms21 != null ? `${ms21.toFixed(2)} ms` : "not reported"}</div>
        <div class="kpi-sub">Author's laptop · SIMULATED model</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Model-only (15 feat, report_base15.json)</div>
        <div class="kpi-value">${ms15 != null ? `${ms15.toFixed(2)} ms` : "not reported"}</div>
        <div class="kpi-sub">Author's laptop · SIMULATED model</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Feature extraction (README.md)</div>
        <div class="kpi-value">~6.7 / ~7.4 ms</div>
        <div class="kpi-sub">15 vs 21 feat · full predict ~21 ms (laptop)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Real model (96 feat, report_real.json)</div>
        <div class="kpi-value">${msReal != null ? `${msReal.toFixed(2)} ms` : "not reported"}</div>
        <div class="kpi-sub">Not reported in report_real.json</div>
      </div>
    `;

    const c = themeColors();
    makeChart("latency", "chart-latency", "latency-chart-wrap", {
      type: "bar",
      data: {
        labels: [
          "15 features (author's laptop)",
          "21 features (author's laptop)",
        ],
        datasets: [
          {
            label: "Feature extraction (README.md approx.)",
            data: [6.7, 7.4],
            backgroundColor: c.real,
            borderRadius: 3,
          },
          {
            label: "Model-only inference (JSON report)",
            data: [ms15 ?? 14.41, ms21 ?? 13.96],
            backgroundColor: c.sim,
            borderRadius: 3,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.x.toFixed(2)} ms (author's laptop, not edge device)`,
            },
          },
        },
        scales: {
          x: {
            stacked: true,
            min: 0,
            max: 105,
            title: { display: true, text: "Milliseconds per 1 s window (100.0 ms cloud limit)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.border },
          },
          y: { stacked: true, ticks: { color: c.text }, grid: { display: false } },
        },
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Section 13: Decision-Event Schema
  // ---------------------------------------------------------------------------
  function renderSchemaExample() {
    const pre = document.getElementById("schema-json-pre");
    const lbl = document.getElementById("schema-mode-label");
    if (!pre || !lbl) return;

    const syntheticEvent = {
      timestamp: "2026-12-09T05:30:00.125+00:00",
      features: {
        vib_rms: 0.241,
        vib_peak: 1.482,
        cur_thd: 0.042,
        "...": "(21 named float features total)",
      },
      anomaly_detected: true,
      anomaly_probability: 0.965,
      processing_location: "AZURE_CLOUD",
      cloud_latency_ms: 42.18,
      inference_time_ms: 13.96,
      total_round_trip_time_ms: 58.4,
      routing_decision: "AZURE_CLOUD",
      routing_reason: "PRIMARY DEFAULT STATE -> Data routed directly to Azure Cloud",
      data_source: "synthetic",
      ground_truth: {
        label: "1",
        fault: "Impeller damage",
        severity: "3",
        speed: "100%",
        condition: "Impeller damage|sev3|100%",
        hum: "0",
      },
    };

    const realEvent = {
      timestamp: "2026-12-09T05:30:01.040+00:00",
      features: {
        vib_rms: 0.198,
        vib_peak: 0.912,
        cur_thd: 0.031,
        "...": "(21 named float features total)",
      },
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

  // ---------------------------------------------------------------------------
  // Section 14: Sample Predictions Table (SIMULATED)
  // ---------------------------------------------------------------------------
  function initSamplePredictions() {
    const res = state.data.samplePredictions;
    const statsEl = document.getElementById("samples-stats");
    const tbody = document.getElementById("samples-tbody");

    if (!res || !res.ok) {
      if (statsEl) statsEl.textContent = "Data unavailable: sample_predictions.csv could not be loaded.";
      if (tbody) tbody.innerHTML = `<tr><td colspan="6" class="panel-placeholder">Data unavailable: sample_predictions.csv could not be loaded.</td></tr>`;
      return;
    }

    const parsed = parseCsv(res.data);
    state.samples = parsed.map((r, i) => {
      const label = Number(r.label);
      const pred = Number(r.pred);
      const p = Number(r.p_anomaly);
      let status = "TN";
      if (label === 1 && pred === 1) status = "TP";
      else if (label === 0 && pred === 1) status = "FP";
      else if (label === 1 && pred === 0) status = "FN";
      return {
        idx: i + 1,
        condition: r.condition,
        label,
        pred,
        p_anomaly: p,
        status,
        isError: label !== pred,
      };
    });

    const errorsOnlyEl = document.getElementById("filter-errors-only");
    const searchEl = document.getElementById("filter-sample-search");

    function renderTable() {
      const errorsOnly = errorsOnlyEl && errorsOnlyEl.checked;
      const query = (searchEl ? searchEl.value : "").trim().toLowerCase();

      const total = state.samples.length;
      const errCount = state.samples.filter((s) => s.isError).length;
      const fpCount = state.samples.filter((s) => s.status === "FP").length;
      const fnCount = state.samples.filter((s) => s.status === "FN").length;

      let rows = state.samples.filter((s) => {
        if (errorsOnly && !s.isError) return false;
        if (query && !s.condition.toLowerCase().includes(query)) return false;
        return true;
      });

      const { col, dir } = state.sampleSort;
      const mult = dir === "asc" ? 1 : -1;
      rows = [...rows].sort((a, b) => {
        const va = a[col];
        const vb = b[col];
        if (typeof va === "number" && typeof vb === "number") return (va - vb) * mult;
        return String(va).localeCompare(String(vb)) * mult;
      });

      statsEl.innerHTML = `Showing <strong>${rows.length}</strong> of <strong>${total}</strong> SIMULATED windows &middot; Errors: <strong>${errCount}</strong> (FP: ${fpCount}, FN: ${fnCount})`;

      if (rows.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="panel-placeholder">No matching simulated windows.</td></tr>`;
        return;
      }

      tbody.innerHTML = rows
        .map((r) => {
          const pct = Math.max(0, Math.min(100, r.p_anomaly * 100));
          const barCls = r.pred === 1 ? "is-anomaly" : "is-normal";
          const statusBadge = r.isError
            ? `<span class="badge badge-warn">${r.status} (ERROR)</span>`
            : `<span class="badge badge-ok">${r.status}</span>`;
          return `<tr class="${r.isError ? "row-error" : ""}">
            <td class="mono">${r.idx}</td>
            <td><code>${esc(r.condition)}</code></td>
            <td class="mono">${r.label === 1 ? "1 (fault)" : "0 (healthy)"}</td>
            <td class="mono">${r.pred === 1 ? "1 (anomaly)" : "0 (normal)"}</td>
            <td>${statusBadge}</td>
            <td>
              <div class="prob-cell">
                <span class="prob-num">${r.p_anomaly.toFixed(3)}</span>
                <div class="prob-track" aria-label="Probability ${r.p_anomaly.toFixed(3)}">
                  <div class="prob-fill ${barCls}" style="width:${pct.toFixed(1)}%"></div>
                  <div class="prob-thresh" title="0.5 threshold"></div>
                </div>
              </div>
            </td>
          </tr>`;
        })
        .join("");
    }

    document.querySelectorAll(".sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.dataset.sortCol;
        if (state.sampleSort.col === col) {
          state.sampleSort.dir = state.sampleSort.dir === "asc" ? "desc" : "asc";
        } else {
          state.sampleSort.col = col;
          state.sampleSort.dir = col === "p_anomaly" ? "desc" : "asc";
        }
        renderTable();
      });
    });

    if (errorsOnlyEl) errorsOnlyEl.addEventListener("change", renderTable);
    if (searchEl) searchEl.addEventListener("input", renderTable);
    renderTable();
  }

  // ---------------------------------------------------------------------------
  // Section 16: Footer
  // ---------------------------------------------------------------------------
  function renderFooter() {
    const footerEl = document.getElementById("footer-versions");
    if (!footerEl) return;

    const simRes = state.data.reportSim;
    const realRes = state.data.reportReal;
    const versions = simRes && simRes.ok && simRes.data.versions ? simRes.data.versions : null;
    const seed = simRes && simRes.ok && simRes.data.seed !== undefined ? simRes.data.seed : "not reported";
    const jsonDate =
      (realRes && realRes.ok && realRes.data.date) ||
      (simRes && simRes.ok && simRes.data.date) ||
      "not reported in JSON (README_REAL_DATA.md Results: 2026-11-29)";

    const verStr = versions
      ? Object.entries(versions)
          .map(([k, v]) => `${k} ${v}`)
          .join(" · ")
      : "versions: not reported";

    footerEl.innerHTML = `
      <span>Versions (report.json): ${esc(verStr)}</span>
      <span>Seed: ${esc(seed)}</span>
      <span>Report date: ${esc(jsonDate)}</span>
      <span>Endpoints: configured via CLOUD_URL / LOCAL_EDGE_URL</span>
    `;
  }

  // ---------------------------------------------------------------------------
  // Interactive Toggles & Boot
  // ---------------------------------------------------------------------------
  function initControls() {
    document.querySelectorAll("[data-heatmap-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.heatmapMode = btn.dataset.heatmapMode;
        document.querySelectorAll("[data-heatmap-mode]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderHeatmap();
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
        renderFeaturesSection();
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
    renderTransferChart();
    renderHeatmap();
    renderRecallByFault();
    renderHealthyFalseAlarm();
    renderThresholdTradeoff();
    renderRobustness();
    renderHumTradeoff();
    renderFeaturesSection();
    renderLatencyBudget();
  }

  async function boot() {
    initThemeControls();
    initTooltips();
    initControls();
    initRoutingSimulator();
    renderSchemaExample();

    const [
      reportReal,
      reportSim,
      reportBase15,
      reportNoHum,
      reportRobustness,
      reportComparison,
      samplePredictions,
      nlnOverview,
      nlnIndex,
    ] = await Promise.all([
      fetchJsonSafe("../edgesense_ml/report_real.json"),
      fetchJsonSafe("../edgesense_ml/report.json"),
      fetchJsonSafe("../edgesense_ml/report_base15.json"),
      fetchJsonSafe("../edgesense_ml/report_no_hum_aug.json"),
      fetchJsonSafe("../edgesense_ml/report_robustness.json"),
      fetchJsonSafe("../edgesense_ml/report_comparison.json"),
      fetchTextSafe("../edgesense_ml/sample_predictions.csv"),
      fetchTextSafe("../edgesense_ml/nln_emp_measurement_overview.csv"),
      fetchJsonSafe("../edgesense_ml/nln_emp_index.json"),
    ]);

    state.data = {
      reportReal,
      reportSim,
      reportBase15,
      reportNoHum,
      reportRobustness,
      reportComparison,
      samplePredictions,
      nlnOverview,
      nlnIndex,
    };

    renderHeadlineKpis();
    renderNlnIndexFacts();
    renderNlnOverview();
    renderAllCharts();
    initSamplePredictions();
    renderFooter();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
