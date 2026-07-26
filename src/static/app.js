/**
 * app.js - Enterprise Application Controller for TPDDL NTL Detection Portal
 * Clean Professional Theme with Modern Animations & Motion Flow
 */

let currentCaptchaId = null;

document.addEventListener("DOMContentLoaded", () => {
  initAuthModule();
  initNavigation();
  initLiveClock();
  initSidebarToggle();
  
  window.addEventListener("resize", () => {
    resizeActiveCharts();
  });
});

// ── Authentication & CAPTCHA Module ──────────────────────────────────────────
function initAuthModule() {
  const loginForm = document.getElementById("login-form");
  const refreshBtn = document.getElementById("btn-refresh-captcha");
  const logoutBtn = document.getElementById("btn-logout");

  if (refreshBtn) refreshBtn.addEventListener("click", () => fetchCaptcha());
  
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      await handleLogin();
    });
  }

  if (logoutBtn) logoutBtn.addEventListener("click", () => handleLogout());

  // Input listeners to clear inline errors as user types
  ["login-email", "login-password", "login-captcha-input"].forEach((id) => {
    const input = document.getElementById(id);
    if (input) {
      input.addEventListener("input", () => clearFieldErrors());
    }
  });

  // Initial check
  checkSessionState();
}

function clearFieldErrors() {
  ["email", "password", "captcha"].forEach((field) => {
    const errorDiv = document.getElementById(`error-${field}`);
    if (errorDiv) {
      errorDiv.textContent = "";
      errorDiv.style.display = "none";
    }
  });

  ["login-email", "login-password", "login-captcha-input"].forEach((id) => {
    const input = document.getElementById(id);
    if (input) input.classList.remove("input-error");
  });
}

function showFieldError(field, message) {
  clearFieldErrors();
  const errorDiv = document.getElementById(`error-${field}`);
  const inputId = field === "captcha" ? "login-captcha-input" : `login-${field}`;
  const input = document.getElementById(inputId);

  if (errorDiv) {
    errorDiv.textContent = message;
    errorDiv.style.display = "block";
  }

  if (input) {
    input.classList.add("input-error");
    input.focus();
  }
}

function checkSessionState() {
  const token = localStorage.getItem("tpddl_token");
  const userJson = localStorage.getItem("tpddl_user");

  const loginOverlay = document.getElementById("login-overlay");
  const portalApp = document.getElementById("portal-app");

  if (token && userJson) {
    loginOverlay.style.display = "none";
    portalApp.style.display = "flex";

    try {
      const user = JSON.parse(userJson);
      document.getElementById("user-display-name").textContent = user.username || "Officer";
      document.getElementById("user-display-email").textContent = user.email || "officer@tatapower-ddl.com";
    } catch (e) {
      console.error(e);
    }

    // Load initial portal views
    loadOverview();
    loadDataExplorer();
    loadModelIntelligence();
    loadExperimentTracker();
    initInferenceModule();

    setTimeout(() => resizeActiveCharts(), 100);
    initStaggeredAnimations();
  } else {
    loginOverlay.style.display = "flex";
    portalApp.style.display = "none";
    fetchCaptcha();
  }
}

async function fetchCaptcha() {
  try {
    const res = await fetch("/api/auth/captcha");
    const data = await res.json();
    currentCaptchaId = data.captcha_id;
    document.getElementById("captcha-svg-container").innerHTML = data.captcha_svg;
    document.getElementById("login-captcha-input").value = "";
  } catch (err) {
    console.error("Failed to load CAPTCHA:", err);
  }
}

async function handleLogin() {
  const emailInput = document.getElementById("login-email");
  const email = emailInput ? emailInput.value.trim() : "";
  const password = document.getElementById("login-password").value.trim();
  const captchaAnswer = document.getElementById("login-captcha-input").value.trim();

  clearFieldErrors();

  // Client-side domain check helper
  if (!email.toLowerCase().endsWith("@tatapower-ddl.com")) {
    showFieldError("email", "Access Denied: Only official employee email addresses ending with @tatapower-ddl.com are authorized to log in.");
    fetchCaptcha();
    return;
  }

  if (!password) {
    showFieldError("password", "Password is required.");
    fetchCaptcha();
    return;
  }

  if (!captchaAnswer) {
    showFieldError("captcha", "Please enter the CAPTCHA code shown above.");
    return;
  }

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email,
        password,
        captcha_id: currentCaptchaId,
        captcha_answer: captchaAnswer,
      }),
    });

    const data = await res.json();

    if (!res.ok || !data.success) {
      const errorDetail = data.detail || {};
      const msg = typeof errorDetail === "object" ? errorDetail.message : (data.message || "Authentication failed.");
      const field = typeof errorDetail === "object" ? (errorDetail.error_field || "email") : "email";

      showFieldError(field, msg);
      fetchCaptcha(); // Refresh CAPTCHA on failure
      return;
    }

    // Save Session
    localStorage.setItem("tpddl_token", data.token);
    localStorage.setItem("tpddl_user", JSON.stringify(data.user));

    checkSessionState();

  } catch (err) {
    showFieldError("email", "Login request failed. Server error.");
    fetchCaptcha();
  }
}

function handleLogout() {
  localStorage.removeItem("tpddl_token");
  localStorage.removeItem("tpddl_user");
  checkSessionState();
}

// ── Global Plotly Config & Clean Enterprise Palette ───────────────────────────
const PLOTLY_LAYOUT_BASE = {
  font: { family: 'Inter, sans-serif', color: '#0f172a', size: 12 },
  paper_bgcolor: 'rgba(255,255,255,0)',
  plot_bgcolor: 'rgba(248,250,252,0.5)',
  margin: { l: 80, r: 30, t: 40, b: 60 },
  autosize: true,
  xaxis: { color: '#0f172a', gridcolor: '#e2e8f0', tickfont: { color: '#475569', size: 11 }, automargin: true, gridwidth: 1 },
  yaxis: { color: '#0f172a', gridcolor: '#e2e8f0', tickfont: { color: '#475569', size: 11 }, automargin: true, gridwidth: 1 },
  legend: { font: { color: '#0f172a', size: 12 }, bgcolor: 'rgba(255,255,255,0.8)' },
};

const PLOTLY_CONFIG = {
  responsive: true,
  displayModeBar: false,
};

const COLOR_BLUE = '#2563eb';
const COLOR_RED = '#dc2626';
const COLOR_AMBER = '#d97706';
const COLOR_GREEN = '#16a34a';

// ── Helper to Resize Charts in Visible Containers ────────────────────────────
function resizeActiveCharts() {
  const activePanel = document.querySelector(".view-panel.active");
  if (!activePanel) return;

  const containers = activePanel.querySelectorAll(".chart-container");
  containers.forEach((container) => {
    if (container.children.length > 0 && container.offsetWidth > 0) {
      Plotly.Plots.resize(container);
    }
  });
}

// ── Navigation Handler ────────────────────────────────────────────────────────
function initNavigation() {
  const navLinks = document.querySelectorAll(".nav-link");
  const views = document.querySelectorAll(".view-panel");
  const titleEl = document.getElementById("header-title");
  const subEl = document.getElementById("header-sub");

  const pageHeaders = {
    overview: {
      title: "TPDDL Non-Technical Loss Detection Portal",
      sub: "Tata Power Delhi Distribution Ltd. — Enterprise Overview & Performance Summary",
    },
    explorer: {
      title: "Data Explorer & Feature Profiling",
      sub: "Interactive EDA, Feature Distributions & Theft Profile Analysis",
    },
    intelligence: {
      title: "Model Intelligence & Diagnostics",
      sub: "Logistic Regression Coefficients, Evaluation Curves & Threshold Tuning",
    },
    experiments: {
      title: "MLflow Experiment Benchmarking",
      sub: "Cross-Model Leaderboard, Train vs Test Overfitting Diagnostics",
    },
    inference: {
      title: "Live Consumer Inference & Hit-List",
      sub: "Real-time Risk Scoring & Ranked Field Enforcement Hit-List",
    },
  };

  navLinks.forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      const targetView = link.getAttribute("data-view");

      navLinks.forEach((l) => l.classList.remove("active"));
      views.forEach((v) => v.classList.remove("active"));

      link.classList.add("active");
      const activePanel = document.getElementById(`panel-${targetView}`);
      if (activePanel) {
        activePanel.style.opacity = '0';
        activePanel.classList.add("active");
        requestAnimationFrame(() => {
          activePanel.style.opacity = '1';
        });
      }

      if (pageHeaders[targetView]) {
        titleEl.textContent = pageHeaders[targetView].title;
        subEl.textContent = pageHeaders[targetView].sub;
      }

      // Allow DOM to update display:block before resizing charts
      setTimeout(() => {
        resizeActiveCharts();
      }, 50);
    });
  });

  // Inner tab switches
  document.querySelectorAll(".tab-bar").forEach((bar) => {
    bar.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetTab = btn.getAttribute("data-tab");
        bar.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        const parent = bar.parentElement;
        parent.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));

        btn.classList.add("active");
        const targetEl = document.getElementById(targetTab);
        if (targetEl) {
          targetEl.classList.add("active");
          setTimeout(() => {
            const chart = targetEl.querySelector(".chart-container");
            if (chart && chart.children.length > 0) {
              Plotly.Plots.resize(chart);
            }
          }, 50);
        }
      });
    });
  });
}

// ── Overview View ─────────────────────────────────────────────────────────────
async function loadOverview() {
  try {
    const res = await fetch("/api/overview");
    const data = await res.json();

    animateValue(document.getElementById("kpi-precision"), `${(data.kpis.test_precision * 100).toFixed(1)}%`);
    animateValue(document.getElementById("kpi-recall"), `${(data.kpis.test_recall * 100).toFixed(1)}%`);
    animateValue(document.getElementById("kpi-prauc"), data.kpis.test_pr_auc.toFixed(4));
    animateValue(document.getElementById("kpi-threshold"), data.kpis.optimal_threshold.toFixed(4));
    document.getElementById("mc-threshold").textContent = data.kpis.optimal_threshold.toFixed(4);
    document.getElementById("sidebar-thresh-val").textContent = data.kpis.optimal_threshold.toFixed(4);
  } catch (err) {
    console.error("Failed to load overview:", err);
  }
}

// ── Data Explorer View ────────────────────────────────────────────────────────
let explorerData = null;

async function loadDataExplorer() {
  try {
    const res = await fetch("/api/data/explorer");
    explorerData = await res.json();

    animateValue(document.getElementById("exp-total"), explorerData.kpi.total_consumers.toLocaleString());
    animateValue(document.getElementById("exp-rec"), explorerData.kpi.theft_recorded.toLocaleString());
    document.getElementById("exp-rec-pct").textContent = `${explorerData.kpi.theft_recorded_pct}% of dataset`;
    animateValue(document.getElementById("exp-audit"), explorerData.kpi.theft_audit.toLocaleString());
    document.getElementById("exp-audit-pct").textContent = `${explorerData.kpi.theft_audit_pct}% of dataset`;
    animateValue(document.getElementById("exp-noise"), explorerData.kpi.label_noise.toLocaleString());

    // Render Summary Stats Table
    const tbody = document.querySelector("#summary-stats-table tbody");
    tbody.innerHTML = "";
    explorerData.summary_stats.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${formatFeature(row.feature)}</strong></td>
        <td>${row.count}</td>
        <td>${row.mean}</td>
        <td>${row.std}</td>
        <td>${row.min}</td>
        <td>${row['25%']}</td>
        <td>${row['50%']}</td>
        <td>${row['75%']}</td>
        <td>${row.max}</td>
      `;
      tbody.appendChild(tr);
    });

    // Populate Feature Selector Dropdown
    const select = document.getElementById("feature-select-dist");
    select.innerHTML = "";
    explorerData.summary_stats.forEach((row) => {
      const opt = document.createElement("option");
      opt.value = row.feature;
      opt.textContent = formatFeature(row.feature);
      select.appendChild(opt);
    });

    select.addEventListener("change", (e) => renderDistributionChart(e.target.value));
    renderDistributionChart(explorerData.summary_stats[0].feature);

    // Render Theft Profile Bar Chart
    const profileFeatures = explorerData.theft_profile.map((item) => formatFeature(item.feature)).reverse();
    const normalVals = explorerData.theft_profile.map((item) => item.normal).reverse();
    const theftVals = explorerData.theft_profile.map((item) => item.theft).reverse();

    Plotly.newPlot("chart-theft-profile", [
      { name: "Normal", y: profileFeatures, x: normalVals, type: "bar", orientation: "h", marker: { color: COLOR_BLUE } },
      { name: "Theft", y: profileFeatures, x: theftVals, type: "bar", orientation: "h", marker: { color: COLOR_RED } },
    ], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Mean Feature Values (Normal vs Theft)",
      barmode: "group",
      xaxis: { title: "Mean Value", color: '#0f172a', gridcolor: '#e2e8f0', automargin: true },
      yaxis: { type: "category", color: '#0f172a', gridcolor: '#e2e8f0', automargin: true },
      margin: { l: 180, r: 30, t: 40, b: 50 },
    }, PLOTLY_CONFIG);

    // Render Correlation Matrix Heatmap
    const formattedFeatures = explorerData.correlation.features.map(formatFeature);
    const textMatrix = explorerData.correlation.matrix.map(row => row.map(val => val.toFixed(2)));

    Plotly.newPlot("chart-correlation", [{
      z: explorerData.correlation.matrix,
      x: formattedFeatures,
      y: formattedFeatures,
      text: textMatrix,
      texttemplate: "%{text}",
      textfont: { size: 10, color: '#0f172a' },
      type: "heatmap",
      colorscale: "RdBu_r",
      zmin: -1, zmax: 1,
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Feature Correlation Matrix",
      xaxis: { type: "category", tickangle: -45, automargin: true, color: '#0f172a' },
      yaxis: { type: "category", automargin: true, color: '#0f172a' },
      margin: { l: 160, r: 30, t: 40, b: 120 },
    }, PLOTLY_CONFIG);

  } catch (err) {
    console.error("Failed to load explorer data:", err);
  }
}

function renderDistributionChart(featureKey) {
  if (!explorerData || !explorerData.distributions[featureKey]) return;
  const dist = explorerData.distributions[featureKey];

  Plotly.newPlot("chart-distribution", [
    { x: dist.normal, name: "Normal", type: "histogram", opacity: 0.75, marker: { color: COLOR_BLUE } },
    { x: dist.theft, name: "Theft (Recorded)", type: "histogram", opacity: 0.75, marker: { color: COLOR_RED } },
  ], {
    ...PLOTLY_LAYOUT_BASE,
    title: `Distribution - ${formatFeature(featureKey)}`,
    barmode: "overlay",
    xaxis: { title: formatFeature(featureKey), color: '#0f172a', gridcolor: '#e2e8f0', automargin: true },
    yaxis: { title: "Consumer Count", color: '#0f172a', gridcolor: '#e2e8f0', automargin: true },
    margin: { l: 60, r: 30, t: 40, b: 50 },
  }, PLOTLY_CONFIG);
}

// ── Model Intelligence View ───────────────────────────────────────────────────
let modelIntelData = null;
let thresholdAbortController = null;
let thresholdDebounceTimer = null;

async function loadModelIntelligence() {
  try {
    const res = await fetch("/api/model/intelligence");
    modelIntelData = await res.json();

    const slider = document.getElementById("thresh-slider");
    const sliderVal = document.getElementById("thresh-slider-val");
    slider.value = modelIntelData.default_threshold;
    sliderVal.textContent = modelIntelData.default_threshold.toFixed(4);

    // Coefficients Chart
    const coefNames = modelIntelData.coefficients.map((c) => formatFeature(c.feature)).reverse();
    const coefVals = modelIntelData.coefficients.map((c) => c.coefficient).reverse();
    const coefColors = coefVals.map((v) => (v > 0 ? COLOR_RED : COLOR_BLUE));

    Plotly.newPlot("chart-coefficients", [{
      x: coefVals,
      y: coefNames,
      type: "bar",
      orientation: "h",
      marker: { color: coefColors },
      text: coefVals.map(v => v.toFixed(3)),
      textposition: "outside",
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Signed Feature Coefficients",
      xaxis: { title: "Coefficient Value", automargin: true, color: '#0f172a' },
      yaxis: { type: "category", automargin: true, color: '#0f172a' },
      margin: { l: 180, r: 40, t: 40, b: 50 },
    }, PLOTLY_CONFIG);

    // PR Curve
    Plotly.newPlot("chart-pr-curve", [{
      x: modelIntelData.pr_curve.recall,
      y: modelIntelData.pr_curve.precision,
      mode: "lines",
      name: `PR Curve (AUC = ${modelIntelData.pr_curve.pr_auc.toFixed(4)})`,
      line: { color: COLOR_BLUE, width: 2 },
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Precision-Recall Curve",
      xaxis: { title: "Recall", range: [0, 1], automargin: true },
      yaxis: { title: "Precision", range: [0, 1.05], automargin: true },
      margin: { l: 60, r: 30, t: 40, b: 50 },
    }, PLOTLY_CONFIG);

    // ROC Curve
    Plotly.newPlot("chart-roc-curve", [{
      x: modelIntelData.roc_curve.fpr,
      y: modelIntelData.roc_curve.tpr,
      mode: "lines",
      name: `ROC Curve (AUC = ${modelIntelData.roc_curve.roc_auc.toFixed(4)})`,
      line: { color: COLOR_GREEN, width: 2 },
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "ROC Curve",
      xaxis: { title: "False Positive Rate", range: [0, 1], automargin: true },
      yaxis: { title: "True Positive Rate", range: [0, 1.05], automargin: true },
      margin: { l: 60, r: 30, t: 40, b: 50 },
    }, PLOTLY_CONFIG);

    // Initial threshold evaluation with debouncing to prevent server flood
    slider.addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      sliderVal.textContent = val.toFixed(4);
      
      clearTimeout(thresholdDebounceTimer);
      thresholdDebounceTimer = setTimeout(() => {
        evaluateThreshold(val);
      }, 150);
    });

    evaluateThreshold(modelIntelData.default_threshold);

  } catch (err) {
    console.error("Failed to load model intelligence:", err);
  }
}

async function evaluateThreshold(threshold) {
  if (thresholdAbortController) {
    thresholdAbortController.abort();
  }
  thresholdAbortController = new AbortController();

  try {
    const res = await fetch("/api/model/threshold-eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ threshold }),
      signal: thresholdAbortController.signal,
    });

    if (!res.ok) {
      console.warn(`Threshold eval returned status ${res.status}`);
      return;
    }

    const data = await res.json();

    document.getElementById("mi-prec").textContent = `${(data.metrics.precision * 100).toFixed(1)}%`;
    document.getElementById("mi-rec").textContent = `${(data.metrics.recall * 100).toFixed(1)}%`;
    document.getElementById("mi-f1").textContent = data.metrics.f1_score.toFixed(4);
    document.getElementById("mi-prauc").textContent = data.metrics.pr_auc.toFixed(4);

    document.getElementById("cm-tp").textContent = data.confusion_matrix.tp.toLocaleString();
    document.getElementById("cm-fp").textContent = data.confusion_matrix.fp.toLocaleString();
    document.getElementById("cm-fn").textContent = data.confusion_matrix.fn.toLocaleString();
    document.getElementById("cm-tn").textContent = data.confusion_matrix.tn.toLocaleString();
    document.getElementById("cm-cost").textContent = `Rs. ${data.operational_impact.estimated_wasted_cost_inr.toLocaleString()}`;

    // Confusion Matrix Heatmap
    const cmZ = [
      [data.confusion_matrix.tn, data.confusion_matrix.fp],
      [data.confusion_matrix.fn, data.confusion_matrix.tp],
    ];
    const cmText = [
      [`TN: ${data.confusion_matrix.tn}`, `FP: ${data.confusion_matrix.fp}`],
      [`FN: ${data.confusion_matrix.fn}`, `TP: ${data.confusion_matrix.tp}`],
    ];

    Plotly.newPlot("chart-confusion-matrix", [{
      z: cmZ,
      x: ["Predicted Normal", "Predicted Theft"],
      y: ["Actual Normal", "Actual Theft"],
      text: cmText,
      texttemplate: "%{text}",
      textfont: { size: 14, weight: "bold", color: "#0f172a" },
      type: "heatmap",
      colorscale: [
        [0, "#eff6ff"],
        [1, "#2563eb"]
      ],
      showscale: false,
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Confusion Matrix",
      xaxis: { type: "category", automargin: true, color: "#0f172a" },
      yaxis: { type: "category", automargin: true, color: "#0f172a" },
      margin: { l: 110, r: 30, t: 40, b: 60 },
    }, PLOTLY_CONFIG);

  } catch (err) {
    if (err.name === 'AbortError') return;
    console.error("Threshold eval failed:", err);
  }
}

// ── Experiment Tracker View ───────────────────────────────────────────────────
async function loadExperimentTracker() {
  try {
    const res = await fetch("/api/experiments/runs");
    const data = await res.json();

    if (!data.runs || data.runs.length === 0) return;

    // Leaderboard Chart
    const sortedRuns = [...data.runs].reverse();
    const names = sortedRuns.map((r) => r.run_name);
    const prAucs = sortedRuns.map((r) => r.metrics.test_pr_auc || 0);

    Plotly.newPlot("chart-leaderboard", [{
      x: prAucs,
      y: names,
      type: "bar",
      orientation: "h",
      marker: { color: COLOR_BLUE },
      text: prAucs.map(v => v.toFixed(4)),
      textposition: "outside",
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "MLflow Run Leaderboard (Test PR-AUC)",
      xaxis: { title: "Test PR-AUC", range: [0, 1.15], automargin: true },
      yaxis: { type: "category", automargin: true },
      margin: { l: 160, r: 40, t: 40, b: 50 }
    }, PLOTLY_CONFIG);

    // Train vs Test Comparison Charts
    renderTvtChart("chart-tvt-prauc", data.runs, "train_pr_auc", "test_pr_auc", "PR-AUC");
    renderTvtChart("chart-tvt-prec", data.runs, "train_precision", "test_precision", "Precision");
    renderTvtChart("chart-tvt-rec", data.runs, "train_recall", "test_recall", "Recall");
    renderTvtChart("chart-tvt-f1", data.runs, "train_f1", "test_f1", "F1-Score");

    // Overfitting Scatter
    const trainVals = data.runs.map((r) => r.metrics.train_pr_auc || 0);
    const testVals = data.runs.map((r) => r.metrics.test_pr_auc || 0);
    const runNames = data.runs.map((r) => r.run_name);

    Plotly.newPlot("chart-overfit-scatter", [
      { x: [0, 1], y: [0, 1], mode: "lines", line: { dash: "dash", color: "#94a3b8" }, name: "Diagonal" },
      { x: trainVals, y: testVals, mode: "markers+text", text: runNames, textposition: "top center", marker: { color: COLOR_BLUE, size: 10 }, name: "Models" },
    ], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Overfitting Scatter (Train vs Test PR-AUC)",
      xaxis: { title: "Train PR-AUC", range: [0, 1.05], automargin: true },
      yaxis: { title: "Test PR-AUC", range: [0, 1.05], automargin: true },
      margin: { l: 60, r: 30, t: 40, b: 50 },
    }, PLOTLY_CONFIG);

    // Gap Bar Chart
    const gaps = data.runs.map((r) => r.gaps.pr_auc_gap).reverse();
    Plotly.newPlot("chart-gap-bar", [{
      x: gaps,
      y: names,
      type: "bar",
      orientation: "h",
      marker: { color: gaps.map((g) => (g > 0.05 ? COLOR_RED : COLOR_GREEN)) },
      text: gaps.map(v => (v > 0 ? `+${v.toFixed(3)}` : v.toFixed(3))),
      textposition: "outside",
    }], {
      ...PLOTLY_LAYOUT_BASE,
      title: "Generalisation Gap (Train - Test PR-AUC)",
      xaxis: { title: "Gap (Train - Test)", automargin: true },
      yaxis: { type: "category", automargin: true },
      margin: { l: 160, r: 50, t: 40, b: 50 }
    }, PLOTLY_CONFIG);

    // Render Data Table
    const tbody = document.querySelector("#runs-table tbody");
    tbody.innerHTML = "";
    data.runs.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.run_name}</strong></td>
        <td>${(r.metrics.test_pr_auc || 0).toFixed(4)}</td>
        <td>${(r.metrics.train_pr_auc || 0).toFixed(4)}</td>
        <td>${(r.metrics.test_precision || 0).toFixed(4)}</td>
        <td>${(r.metrics.train_precision || 0).toFixed(4)}</td>
        <td>${(r.metrics.test_recall || 0).toFixed(4)}</td>
        <td><span class="badge ${r.gaps.pr_auc_gap > 0.05 ? 'badge-high' : 'badge-low'}">${r.gaps.pr_auc_gap.toFixed(4)}</span></td>
        <td><span class="badge badge-blue">${r.status}</span></td>
      `;
      tbody.appendChild(tr);
    });

  } catch (err) {
    console.error("Failed to load experiment tracker:", err);
  }
}

function renderTvtChart(containerId, runs, trainKey, testKey, title) {
  const names = runs.map((r) => r.run_name);
  const trainVals = runs.map((r) => r.metrics[trainKey] || 0);
  const testVals = runs.map((r) => r.metrics[testKey] || 0);

  Plotly.newPlot(containerId, [
    { name: "Train", x: names, y: trainVals, type: "bar", marker: { color: COLOR_BLUE } },
    { name: "Test", x: names, y: testVals, type: "bar", marker: { color: COLOR_AMBER } },
  ], {
    ...PLOTLY_LAYOUT_BASE,
    title: `Train vs Test - ${title}`,
    barmode: "group",
    xaxis: { type: "category", automargin: true, tickangle: -30 },
    yaxis: { title: title, automargin: true },
    margin: { l: 60, r: 30, t: 40, b: 80 }
  }, PLOTLY_CONFIG);
}

// ── Live Inference Module ─────────────────────────────────────────────────────
let batchResultsData = null;

function initInferenceModule() {
  // Single Consumer Form
  const formSingle = document.getElementById("form-single-inference");
  if (formSingle) {
    formSingle.addEventListener("submit", async (e) => {
      e.preventDefault();
      const formData = new FormData(formSingle);
      const payload = {};
      formData.forEach((val, key) => (payload[key] = parseFloat(val)));

      try {
        const res = await fetch("/api/inference/single", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();

        document.getElementById("single-result-box").style.display = "block";
        document.getElementById("res-single-prob").textContent = data.risk_probability.toFixed(4);

        const tierBadge = `<span class="badge badge-${data.risk_tier.toLowerCase()}">${data.risk_tier}</span>`;
        document.getElementById("res-single-tier").innerHTML = tierBadge;

        const flagStatus = data.ntl_flag === 1 ? `<span class="badge badge-high">FLAGGED</span>` : `<span class="badge badge-low">CLEAR</span>`;
        document.getElementById("res-single-flag").innerHTML = flagStatus;

      } catch (err) {
        alert("Inference failed: " + err);
      }
    });
  }

  // Batch CSV Upload
  const fileInput = document.getElementById("batch-file-input");
  if (fileInput) {
    fileInput.addEventListener("change", async (e) => {
      if (!e.target.files[0]) return;
      const formData = new FormData();
      formData.append("file", e.target.files[0]);

      try {
        const res = await fetch("/api/inference/batch", { method: "POST", body: formData });
        batchResultsData = await res.json();
        renderBatchResults();
      } catch (err) {
        alert("Batch CSV processing failed: " + err);
      }
    });
  }

  // Load Demo Data
  const btnDemo = document.getElementById("btn-load-demo");
  if (btnDemo) {
    btnDemo.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/inference/demo");
        batchResultsData = await res.json();
        renderBatchResults();
      } catch (err) {
        alert("Failed to load demo records: " + err);
      }
    });
  }

  // Hit-list filter
  const filterSelect = document.getElementById("hitlist-filter");
  if (filterSelect) filterSelect.addEventListener("change", renderBatchHitlist);

  // Download CSV export
  const btnDownload = document.getElementById("btn-download-csv");
  if (btnDownload) btnDownload.addEventListener("click", downloadBatchCSV);
}

function renderBatchResults() {
  if (!batchResultsData) return;
  const s = batchResultsData.summary;

  document.getElementById("batch-results-wrapper").style.display = "block";
  document.getElementById("b-total").textContent = s.total_consumers.toLocaleString();
  document.getElementById("b-flagged").textContent = s.flagged_count.toLocaleString();
  document.getElementById("b-flagged-pct").textContent = `${s.flagged_pct}% of batch`;
  document.getElementById("b-high").textContent = s.high_risk_count.toLocaleString();
  document.getElementById("b-medium").textContent = s.medium_risk_count.toLocaleString();

  renderBatchHitlist();
}

function renderBatchHitlist() {
  if (!batchResultsData) return;

  const filter = document.getElementById("hitlist-filter").value;
  let records = batchResultsData.records;

  if (filter === "flagged") {
    records = records.filter((r) => r.ntl_flag === 1);
  } else if (filter === "high") {
    records = records.filter((r) => r.risk_tier === "High");
  }

  const tbody = document.querySelector("#batch-results-table tbody");
  tbody.innerHTML = "";

  records.forEach((r, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${idx + 1}</strong></td>
      <td>${r.risk_probability.toFixed(4)}</td>
      <td><span class="badge badge-${r.risk_tier.toLowerCase()}">${r.risk_tier}</span></td>
      <td>${r.ntl_flag === 1 ? '<span class="badge badge-high">FLAGGED</span>' : '<span class="badge badge-low">CLEAR</span>'}</td>
      <td>${r.units_consumed}</td>
      <td>${r.connected_load_kw}</td>
      <td>${r.zero_consumption_days}</td>
      <td>${r.sudden_consumption_drop_percent}%</td>
    `;
    tbody.appendChild(tr);
  });
}

function downloadBatchCSV() {
  if (!batchResultsData || !batchResultsData.records) return;

  const records = batchResultsData.records;
  const headers = Object.keys(records[0]);
  const rows = [headers.join(",")];

  records.forEach((r) => {
    rows.push(headers.map((h) => r[h]).join(","));
  });

  const blob = new Blob([rows.join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "tpddl_ntl_hitlist.csv";
  a.click();
}

// ── Utility Helper ────────────────────────────────────────────────────────────
function formatFeature(str) {
  if (!str) return "";
  return str.replace(/_/g, " ").replace(/\b\w/g, (l) => l.toUpperCase());
}

// ── New Features & Micro-Interactions ─────────────────────────────────────────

function initLiveClock() {
  const clockEl = document.getElementById('header-live-clock');
  if (!clockEl) return;
  function updateClock() {
    const now = new Date();
    clockEl.textContent = now.toLocaleTimeString('en-IN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }
  updateClock();
  setInterval(updateClock, 1000);
}

function initSidebarToggle() {
  const toggleBtn = document.getElementById('btn-sidebar-toggle');
  const sidebar = document.querySelector('.app-sidebar');
  if (!toggleBtn || !sidebar) return;
  
  toggleBtn.addEventListener('click', () => {
    sidebar.classList.toggle('sidebar-collapsed');
    // Trigger chart resize after transition
    setTimeout(() => resizeActiveCharts(), 350);
  });
}

function animateValue(element, endValue, duration = 600) {
  if (!element) return;
  const text = endValue;
  // Only animate if the value looks like a number or percentage
  const numMatch = text.match(/^([\d,.]+)(%?)$/);
  if (!numMatch) {
    element.textContent = text;
    element.classList.add('animate-in');
    return;
  }
  
  const targetNum = parseFloat(numMatch[1].replace(/,/g, ''));
  const suffix = numMatch[2] || '';
  const hasCommas = numMatch[1].includes(',');
  const decimals = numMatch[1].includes('.') ? numMatch[1].split('.')[1].length : 0;
  const startTime = performance.now();
  
  element.classList.add('animate-in');
  
  function update(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    // Ease out cubic
    const easedProgress = 1 - Math.pow(1 - progress, 3);
    const currentVal = targetNum * easedProgress;
    
    let displayVal = currentVal.toFixed(decimals);
    if (hasCommas) {
      const parts = displayVal.split('.');
      parts[0] = parseInt(parts[0]).toLocaleString();
      displayVal = parts.join('.');
    }
    element.textContent = displayVal + suffix;
    
    if (progress < 1) {
      requestAnimationFrame(update);
    } else {
      element.textContent = text; // Ensure exact final value
    }
  }
  requestAnimationFrame(update);
}

function initStaggeredAnimations() {
  // Add animate-in class to metric boxes with stagger delay
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const boxes = entry.target.querySelectorAll('.metric-box');
        boxes.forEach((box, index) => {
          setTimeout(() => {
            box.classList.add('animate-in');
          }, index * 80);
        });
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1 });
  
  document.querySelectorAll('.metric-strip').forEach(strip => {
    observer.observe(strip);
  });
}

function showLoading(elementId) {
  const el = document.getElementById(elementId);
  if (el) {
    el.classList.add('loading-shimmer');
    el.dataset.originalText = el.textContent;
    el.textContent = '';
  }
}

function hideLoading(elementId) {
  const el = document.getElementById(elementId);
  if (el) {
    el.classList.remove('loading-shimmer');
  }
}
