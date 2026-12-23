/* FraudShield AI — Full-Stack Dark-Mode Dashboard, Dual XAI (SHAP + LIME), History, Batch, Reports, Auth & Audit */

const THRESHOLDS_KEY = "fraudshield_thresholds_v1";

const PRESETS = {
  fraud_transfer: {
    step: 1,
    type: "TRANSFER",
    amount: 181000.0,
    oldbalanceOrg: 181000.0,
    newbalanceOrig: 0.0,
    oldbalanceDest: 0.0,
    newbalanceDest: 0.0,
  },
  fraud_cashout: {
    step: 380,
    type: "CASH_OUT",
    amount: 950000.0,
    oldbalanceOrg: 950000.0,
    newbalanceOrig: 0.0,
    oldbalanceDest: 21182.0,
    newbalanceDest: 971182.0,
  },
  normal_payment: {
    step: 45,
    type: "PAYMENT",
    amount: 420.5,
    oldbalanceOrg: 12450.0,
    newbalanceOrig: 12029.5,
    oldbalanceDest: 0.0,
    newbalanceDest: 0.0,
  },
};

const state = {
  alerts: [],
  history: [],
  summary: { total: 0, high: 0, medium: 0, low: 0, open: 0, open_flagged: 0 },
  thresholds: { low: 0.30, high: 0.70 },
  currentResult: null,
  activeXaiTab: "shap",
  modelMeta: null,
  modelCard: null,
  lastBatchCsv: null,
  lastBatchData: null,
  authUser: null,
  pendingActionAfterLogin: null,
};

const $ = (id) => document.getElementById(id);

function showToast(message) {
  const el = $("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
}

function generateTxId() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const datePart = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}`;
  const rand = Math.floor(1000 + Math.random() * 9000);
  return `TXN-${datePart}-${rand}`;
}

function currentLocalDateTimeInput() {
  const now = new Date();
  now.setMinutes(now.getMinutes() - now.getTimezoneOffset());
  return now.toISOString().slice(0, 16);
}

function formatCurrency(val) {
  const num = Number(val || 0);
  return `$${num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function formatCompactCurrency(val) {
  const num = Number(val || 0);
  if (num >= 1_000_000) return `$${(num / 1_000_000).toFixed(2)}M`;
  if (num >= 1_000) return `$${(num / 1_000).toFixed(1)}K`;
  return `$${num.toFixed(0)}`;
}

function formatTimeDisplay(iso) {
  if (!iso) return "—";
  return String(iso).replace("T", " ").slice(0, 16);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderWarningsInto(containerId, warnings) {
  const el = $(containerId);
  if (!el) return;
  if (!warnings || !warnings.length) {
    el.innerHTML = "";
    el.classList.add("hidden");
    return;
  }
  const iconFor = (sev) => (sev === "danger" ? "⛔" : sev === "info" ? "ℹ️" : "⚠️");
  el.innerHTML = warnings
    .map(
      (w) => `
      <div class="warning-item ${escapeHtml(w.severity || "warning")}">
        <span class="warning-icon" aria-hidden="true">${iconFor(w.severity)}</span>
        <span>${escapeHtml(w.message)}</span>
      </div>
    `
    )
    .join("");
  el.classList.remove("hidden");
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* Threshold Persistence */
function loadThresholds() {
  try {
    const rawTh = localStorage.getItem(THRESHOLDS_KEY);
    if (rawTh) {
      const parsed = JSON.parse(rawTh);
      if (typeof parsed.low === "number" && typeof parsed.high === "number" && parsed.low < parsed.high) {
        state.thresholds = { low: parsed.low, high: parsed.high };
      }
    }
  } catch {
    // Keep defaults.
  }
}

function saveThresholds() {
  try {
    localStorage.setItem(THRESHOLDS_KEY, JSON.stringify(state.thresholds));
  } catch {
    // Ignore storage quota errors.
  }
}

function syncThresholdUI() {
  const { low, high } = state.thresholds;
  $("lowThresholdSlider").value = low.toFixed(2);
  $("highThresholdSlider").value = high.toFixed(2);
  const lowPct = `${Math.round(low * 100)}%`;
  const highPct = `${Math.round(high * 100)}%`;
  $("lowThresholdValue").textContent = lowPct;
  $("highThresholdValue").textContent = highPct;
  $("hintLow").textContent = lowPct;
  $("hintMid").textContent = `${lowPct}–${highPct}`;
  $("hintHigh").textContent = highPct;
  $("lowMarker").style.left = `${low * 100}%`;
  $("highMarker").style.left = `${high * 100}%`;
  $("scaleLow").textContent = lowPct;
  $("scaleHigh").textContent = highPct;
}

/* Navigation */
function switchView(viewName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  if (viewName === "dashboard") loadDashboardAnalytics();
  if (viewName === "history") loadHistoryFromServer();
  if (viewName === "alerts") loadAlertsFromServer();
  if (viewName === "metrics") loadMetrics();
  if (viewName === "admin") syncAdminView();
}

/* Auth UI & Login Modal */
function syncAuthUI() {
  const btn = $("authHeaderBtn");
  const label = $("authHeaderLabel");
  if (state.authUser) {
    btn.classList.add("signed-in");
    label.textContent = `${state.authUser.username} (${state.authUser.role})`;
  } else {
    btn.classList.remove("signed-in");
    label.textContent = "Admin Sign In";
  }
  syncAdminView();
}

function openLoginModal(afterLogin = null) {
  state.pendingActionAfterLogin = afterLogin;
  $("loginError").classList.add("hidden");
  $("loginPassword").value = "";
  $("loginModal").classList.remove("hidden");
  setTimeout(() => $("loginPassword").focus(), 40);
}

function closeLoginModal() {
  $("loginModal").classList.add("hidden");
  state.pendingActionAfterLogin = null;
}

function syncAdminView() {
  const locked = $("adminLockedPanel");
  const consolePanel = $("adminConsolePanel");
  if (!locked || !consolePanel) return;

  if (!state.authUser) {
    locked.classList.remove("hidden");
    consolePanel.classList.add("hidden");
    return;
  }
  locked.classList.add("hidden");
  consolePanel.classList.remove("hidden");

  $("sessionUserName").textContent = `${state.authUser.display_name || state.authUser.username} (${state.authUser.username})`;
  $("sessionUserRole").textContent = String(state.authUser.role || "analyst").toUpperCase();
  $("sessionExpiry").textContent = state.authUser.expires_at ? formatTimeDisplay(state.authUser.expires_at) : "24h session";

  const isAdmin = state.authUser.role === "admin";
  $("userMgmtCard").classList.toggle("hidden", !isAdmin);
  $("auditLogsCard").classList.toggle("hidden", !isAdmin);
  if (isAdmin) {
    loadUsers();
    loadAuditLogs();
  }
}

async function handleLoginSubmit(e) {
  e.preventDefault();
  const errBox = $("loginError");
  errBox.classList.add("hidden");
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: $("loginUsername").value.trim(),
        password: $("loginPassword").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Sign in failed.");
    state.authUser = data.user;
    const cb = state.pendingActionAfterLogin;
    closeLoginModal();
    syncAuthUI();
    showToast(`Signed in as ${data.user.username} (${data.user.role}).`);
    if (typeof cb === "function") await cb();
  } catch (err) {
    errBox.textContent = err.message || "Sign in failed.";
    errBox.classList.remove("hidden");
  }
}

async function handleLogout() {
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } catch {
    // ignore
  }
  state.authUser = null;
  syncAuthUI();
  showToast("Signed out.");
}

async function handleChangePassword(e) {
  e.preventDefault();
  try {
    const res = await fetch("/api/auth/change-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current_password: $("curPw").value,
        new_password: $("newPw").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Password update failed.");
    $("curPw").value = "";
    $("newPw").value = "";
    showToast("Password updated successfully.");
    if (state.authUser?.role === "admin") loadAuditLogs();
  } catch (err) {
    showToast(err.message || "Password update failed.");
  }
}

async function loadUsers() {
  try {
    const res = await fetch("/api/admin/users");
    if (!res.ok) return;
    const data = await res.json();
    const tbody = $("usersTableBody");
    tbody.innerHTML = (data.users || [])
      .map((u) => {
        const isSelf = state.authUser && u.id === state.authUser.id;
        return `
          <tr>
            <td class="tx-mono">${escapeHtml(u.username)}</td>
            <td><span class="tier-chip ${u.role === "admin" ? "MEDIUM" : "LOW"}">${escapeHtml(u.role.toUpperCase())}</span></td>
            <td>${escapeHtml(formatTimeDisplay(u.last_login_at))}</td>
            <td class="col-actions">
              ${isSelf ? '<span class="kpi-sub">Active</span>' : `<button class="act-btn act-del" data-del-user="${u.id}">Delete</button>`}
            </td>
          </tr>
        `;
      })
      .join("");
  } catch {
    // ignore
  }
}

async function handleCreateUser(e) {
  e.preventDefault();
  try {
    const res = await fetch("/api/admin/users", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: $("newUsername").value.trim(),
        display_name: $("newDisplayName").value.trim(),
        password: $("newUserPassword").value,
        role: $("newUserRole").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not create user.");
    $("newUsername").value = "";
    $("newDisplayName").value = "";
    $("newUserPassword").value = "";
    await loadUsers();
    await loadAuditLogs();
    showToast(`Created user '${data.user.username}'.`);
  } catch (err) {
    showToast(err.message || "Could not create user.");
  }
}

async function loadAuditLogs() {
  if (state.authUser?.role !== "admin") return;
  const params = new URLSearchParams({
    search: $("auditSearch").value.trim(),
    action: $("auditActionFilter").value,
    limit: "250",
  });
  try {
    const res = await fetch(`/api/audit-logs?${params.toString()}`);
    if (!res.ok) return;
    const data = await res.json();

    const sel = $("auditActionFilter");
    const curVal = sel.value;
    const actions = data.actions || [];
    sel.innerHTML = `<option value="ALL">All Actions</option>` + actions.map((a) => `<option value="${escapeHtml(a)}">${escapeHtml(a)}</option>`).join("");
    if (actions.includes(curVal) || curVal === "ALL") sel.value = curVal;

    const tbody = $("auditTableBody");
    const logs = data.logs || [];
    if (!logs.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:#64748b">No audit entries match your filter.</td></tr>`;
      return;
    }
    tbody.innerHTML = logs
      .map((l) => {
        const cls = /FAIL|DELETE|CLEAR/.test(l.action) ? "warn" : /SUCCESS|CREATE/.test(l.action) ? "ok" : "";
        return `
          <tr>
            <td class="tx-mono">${escapeHtml(formatTimeDisplay(l.timestamp))}</td>
            <td class="tx-mono">${escapeHtml(l.actor_username)}</td>
            <td>${escapeHtml(l.actor_role)}</td>
            <td><span class="audit-action-chip ${cls}">${escapeHtml(l.action)}</span></td>
            <td class="tx-mono">${escapeHtml(l.target_id || "—")}</td>
            <td class="cell-wrap">${escapeHtml(l.details || "")}</td>
            <td class="tx-mono">${escapeHtml(l.ip_address || "—")}</td>
          </tr>
        `;
      })
      .join("");
  } catch {
    // ignore
  }
}

/* Dashboard Analytics & SVG Charts */
function applySummaryBadge(summary) {
  state.summary = summary || state.summary;
  const openBadge = summary?.open_flagged ?? summary?.open ?? 0;
  $("openAlertsBadge").textContent = String(openBadge);
}

function renderDonutChart(containerId, items) {
  const el = $(containerId);
  const total = items.reduce((s, x) => s + x.count, 0);
  if (!total) {
    el.innerHTML = `<div class="chart-empty">No transactions scored yet.</div>`;
    return;
  }
  const r = 60;
  const cx = 80;
  const cy = 80;
  const circ = 2 * Math.PI * r;
  let offset = 0;

  const slices = items
    .filter((i) => i.count > 0)
    .map((item) => {
      const len = (item.count / total) * circ;
      const svg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${item.color}" stroke-width="22"
        stroke-dasharray="${len.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})" />`;
      offset += len;
      return svg;
    })
    .join("");

  const legend = items
    .map((item) => {
      const pct = ((item.count / total) * 100).toFixed(1);
      return `
        <div class="donut-legend-row">
          <span class="legend-label"><i class="legend-dot" style="background:${item.color}"></i>${escapeHtml(item.label)}</span>
          <strong>${item.count} <span class="kpi-sub">(${pct}%)</span></strong>
        </div>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg width="160" height="160" viewBox="0 0 160 160" aria-label="Risk tier donut chart">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(30,41,59,0.8)" stroke-width="22" />
      ${slices}
      <text x="${cx}" y="${cy - 4}" text-anchor="middle" fill="#f1f5f9" font-size="22" font-weight="800">${total}</text>
      <text x="${cx}" y="${cy + 14}" text-anchor="middle" fill="#94a3b8" font-size="10">TOTAL</text>
    </svg>
    <div class="donut-legend">${legend}</div>
  `;
}

function renderHistogramSvg(containerId, bins) {
  const el = $(containerId);
  const maxVal = Math.max(1, ...bins.map((b) => b.count));
  if (bins.every((b) => b.count === 0)) {
    el.innerHTML = `<div class="chart-empty">No probability distribution yet.</div>`;
    return;
  }
  const W = 500;
  const H = 190;
  const padL = 32;
  const padB = 34;
  const padT = 16;
  const chartW = W - padL - 12;
  const chartH = H - padB - padT;
  const barW = chartW / bins.length;

  const bars = bins
    .map((b, i) => {
      const h = (b.count / maxVal) * chartH;
      const x = padL + i * barW + 4;
      const y = padT + (chartH - h);
      const color = i >= 7 ? "#ef4444" : i >= 3 ? "#f59e0b" : "#10b981";
      return `
        <g>
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 8).toFixed(1)}" height="${Math.max(b.count ? 3 : 0, h).toFixed(1)}" rx="4" fill="${color}" opacity="0.9">
            <title>${escapeHtml(b.label)}: ${b.count}</title>
          </rect>
          ${b.count > 0 ? `<text x="${(x + (barW - 8) / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="10">${b.count}</text>` : ""}
          <text x="${(x + (barW - 8) / 2).toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="#94a3b8" font-size="9">${i * 10}%</text>
        </g>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" class="svg-chart">
      <line x1="${padL}" y1="${padT + chartH}" x2="${W - 12}" y2="${padT + chartH}" stroke="rgba(148,163,184,0.25)" />
      ${bars}
    </svg>
  `;
}

function renderStackedTypeChart(containerId, rows) {
  const el = $(containerId);
  if (!rows || !rows.length) {
    el.innerHTML = `<div class="chart-empty">No transaction types scored yet.</div>`;
    return;
  }
  const maxVal = Math.max(1, ...rows.map((r) => r.total));
  const bars = rows
    .map((r) => {
      const hPct = (r.high / maxVal) * 100;
      const mPct = (r.medium / maxVal) * 100;
      const lPct = (r.low / maxVal) * 100;
      return `
        <div class="status-bar-row" style="grid-template-columns:92px 1fr 64px">
          <span class="tx-mono">${escapeHtml(r.type)}</span>
          <div class="status-bar-track" style="display:flex">
            <div style="width:${hPct.toFixed(1)}%;background:#ef4444" title="HIGH: ${r.high}"></div>
            <div style="width:${mPct.toFixed(1)}%;background:#f59e0b" title="MEDIUM: ${r.medium}"></div>
            <div style="width:${lPct.toFixed(1)}%;background:#10b981" title="LOW: ${r.low}"></div>
          </div>
          <span class="tx-mono" style="text-align:right">${r.total}</span>
        </div>
      `;
    })
    .join("");

  el.innerHTML = `
    <div class="status-bars">${bars}</div>
    <div class="chart-legend-inline">
      <span><i class="swatch" style="background:#ef4444"></i>High</span>
      <span><i class="swatch" style="background:#f59e0b"></i>Medium</span>
      <span><i class="swatch" style="background:#10b981"></i>Low</span>
    </div>
  `;
}

function renderStatusBreakdown(containerId, byStatus) {
  const el = $(containerId);
  const total = Math.max(1, byStatus.reduce((s, x) => s + x.count, 0));
  const colors = { Open: "#f59e0b", Approved: "#10b981", Verified: "#6366f1", Blocked: "#ef4444" };
  el.innerHTML = `
    <div class="status-bars">
      ${byStatus
        .map((s) => {
          const pct = (s.count / total) * 100;
          return `
            <div class="status-bar-row">
              <span>${escapeHtml(s.status)}</span>
              <div class="status-bar-track">
                <div class="status-bar-fill" style="width:${pct.toFixed(1)}%;background:${colors[s.status] || "#6366f1"}"></div>
              </div>
              <span class="tx-mono" style="text-align:right">${s.count}</span>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function renderTimelineSvg(containerId, timeline) {
  const el = $(containerId);
  if (!timeline || !timeline.length) {
    el.innerHTML = `<div class="chart-empty">No timeline data yet.</div>`;
    return;
  }
  const W = 900;
  const H = 190;
  const padL = 36;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;
  const maxVal = Math.max(1, ...timeline.map((t) => t.total));
  const stepX = chartW / Math.max(1, timeline.length);

  const bars = timeline
    .map((t, i) => {
      const flagged = t.high + t.medium;
      const bw = Math.min(40, Math.max(12, stepX * 0.56));
      const x = padL + i * stepX + (stepX - bw) / 2;
      const th = (t.total / maxVal) * chartH;
      const fh = (flagged / maxVal) * chartH;
      return `
        <g>
          <rect x="${x.toFixed(1)}" y="${(padT + chartH - th).toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(2, th).toFixed(1)}" rx="4" fill="#6366f1" opacity="0.55">
            <title>${escapeHtml(t.date)} — Total: ${t.total}, Flagged: ${flagged}</title>
          </rect>
          ${flagged > 0 ? `<rect x="${x.toFixed(1)}" y="${(padT + chartH - fh).toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(2, fh).toFixed(1)}" rx="4" fill="#ef4444" opacity="0.92" />` : ""}
          <text x="${(x + bw / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="10">${escapeHtml(t.date.slice(5))}</text>
          <text x="${(x + bw / 2).toFixed(1)}" y="${(padT + chartH - th - 5).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="10">${t.total}</text>
        </g>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" class="svg-chart">
      <line x1="${padL}" y1="${padT + chartH}" x2="${W - padR}" y2="${padT + chartH}" stroke="rgba(148,163,184,0.25)" />
      ${bars}
    </svg>
    <div class="chart-legend-inline">
      <span><i class="swatch" style="background:#6366f1"></i>Total Scored</span>
      <span><i class="swatch" style="background:#ef4444"></i>Flagged (HIGH + MEDIUM)</span>
    </div>
  `;
}

async function loadDashboardAnalytics() {
  try {
    const res = await fetch("/api/analytics");
    const data = await res.json();
    if (!res.ok) return;
    const s = data.summary || {};
    applySummaryBadge(s);

    $("dashTotal").textContent = String(s.total || 0);
    $("dashAvgScore").textContent = `Avg risk: ${Number(s.avg_risk_score || 0).toFixed(1)}`;
    $("dashHigh").textContent = String(s.high || 0);
    $("dashHighRate").textContent = `${Number(s.high_risk_rate || 0).toFixed(1)}% of total`;
    $("dashMedium").textContent = String(s.medium || 0);
    $("dashFlaggedRate").textContent = `${Number(s.flagged_rate || 0).toFixed(1)}% flagged`;
    $("dashLow").textContent = String(s.low || 0);
    $("dashOpen").textContent = String(s.open_flagged || 0);
    $("dashBlockedCount").textContent = `${s.blocked || 0} blocked`;
    $("dashFlaggedAmount").textContent = formatCompactCurrency(s.flagged_amount || 0);
    $("dashTotalAmount").textContent = `of ${formatCompactCurrency(s.total_amount || 0)} total`;

    renderDonutChart("chartTierDonut", [
      { label: "High Risk", count: s.high || 0, color: "#ef4444" },
      { label: "Medium Risk", count: s.medium || 0, color: "#f59e0b" },
      { label: "Low Risk", count: s.low || 0, color: "#10b981" },
    ]);
    renderHistogramSvg("chartProbHist", data.prob_histogram || []);
    renderStackedTypeChart("chartByType", data.by_type || []);
    renderStatusBreakdown("chartByStatus", data.by_status || []);
    renderTimelineSvg("chartTimeline", data.timeline || []);

    const recents = data.recent_alerts || [];
    const tbody = $("dashRecentTableBody");
    const emptyEl = $("dashRecentEmpty");
    if (!recents.length) {
      tbody.innerHTML = "";
      emptyEl.classList.remove("hidden");
    } else {
      emptyEl.classList.add("hidden");
      tbody.innerHTML = recents
        .map((rec) => {
          const tx = rec.transaction || {};
          const tier = rec.risk?.tier || "LOW";
          const probPct = `${((rec.risk?.probability || 0) * 100).toFixed(2)}%`;
          return `
            <tr>
              <td class="tx-mono">${escapeHtml(rec.id)}</td>
              <td>${escapeHtml(formatTimeDisplay(tx.timestamp || rec.analyzed_at))}</td>
              <td>${escapeHtml(tx.type || "—")}</td>
              <td>${formatCurrency(tx.amount)}</td>
              <td class="tx-mono">${probPct}</td>
              <td><span class="tier-chip ${tier}">${tier}</span></td>
              <td><span class="status-chip ${escapeHtml(rec.status)}">${escapeHtml(rec.status)}</span></td>
              <td class="col-actions">
                <button class="act-btn act-view" data-action="view" data-id="${escapeHtml(rec.id)}">Inspect XAI</button>
              </td>
            </tr>
          `;
        })
        .join("");
    }
  } catch {
    showToast("Could not load dashboard analytics.");
  }
}

/* Client Input Sanity Checks */
function computeClientWarnings() {
  const warnings = [];
  const parseRaw = (id) => {
    const v = $(id).value;
    if (v === "" || v === null || v === undefined) return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  };
  const fields = [
    ["txAmount", "Transaction Amount"],
    ["oldBalanceOrg", "Origin Old Balance"],
    ["newBalanceOrig", "Origin New Balance"],
    ["oldBalanceDest", "Destination Old Balance"],
    ["newBalanceDest", "Destination New Balance"],
  ];
  const vals = {};
  const missingDest = [];
  fields.forEach(([id, label]) => {
    const v = parseRaw(id);
    if (v === null) {
      vals[id] = 0;
      if (id === "oldBalanceDest" || id === "newBalanceDest") missingDest.push(label);
    } else if (Number.isNaN(v)) {
      vals[id] = 0;
      warnings.push({ severity: "warning", message: `${label} is invalid; will default to $0.00.` });
    } else if (v < 0) {
      vals[id] = 0;
      warnings.push({ severity: "danger", message: `${label} cannot be negative; will score using $0.00.` });
    } else {
      vals[id] = v;
    }
  });
  if (missingDest.length) {
    warnings.push({ severity: "info", message: `${missingDest.join(" and ")} blank — will default to $0.00.` });
  }
  const txType = $("txType").value;
  const amount = vals.txAmount;
  const oldOrg = vals.oldBalanceOrg;
  const newOrg = vals.newBalanceOrig;
  const expectedNewOrg = txType === "CASH_IN" ? oldOrg + amount : Math.max(0, oldOrg - amount);
  const diff = Math.abs(expectedNewOrg - newOrg);
  if ((amount > 0 || oldOrg > 0) && diff > Math.max(1.0, 0.01 * amount)) {
    const op = txType === "CASH_IN" ? "+" : "−";
    warnings.push({
      severity: "warning",
      message: `Origin balance mismatch: ${formatCurrency(oldOrg)} ${op} ${formatCurrency(amount)} = ${formatCurrency(expectedNewOrg)}, vs entered ${formatCurrency(newOrg)}.`,
    });
  }
  if (amount > 0 && vals.oldBalanceDest === 0 && vals.newBalanceDest === 0 && !missingDest.length) {
    warnings.push({ severity: "info", message: "Both destination balances are $0.00 (unknown/merchant account or drain pattern)." });
  }
  return warnings;
}

function refreshLiveInputWarnings() {
  renderWarningsInto("inputWarnings", computeClientWarnings());
}

/* Presets & Form */
function applyPreset(key) {
  const preset = PRESETS[key];
  if (!preset) return;
  $("txId").value = generateTxId();
  $("txTime").value = currentLocalDateTimeInput();
  $("txStep").value = preset.step;
  $("txType").value = preset.type;
  $("txAmount").value = preset.amount.toFixed(2);
  $("oldBalanceOrg").value = preset.oldbalanceOrg.toFixed(2);
  $("newBalanceOrig").value = preset.newbalanceOrig.toFixed(2);
  $("oldBalanceDest").value = preset.oldbalanceDest.toFixed(2);
  $("newBalanceDest").value = preset.newbalanceDest.toFixed(2);
  $("formError").classList.add("hidden");
  refreshLiveInputWarnings();
}

function populateFormFromTransaction(tx) {
  $("txId").value = tx.transaction_id || generateTxId();
  $("txTime").value = (tx.timestamp || currentLocalDateTimeInput()).replace(" ", "T").slice(0, 16);
  $("txStep").value = tx.step ?? 1;
  $("txType").value = tx.type || "TRANSFER";
  $("txAmount").value = Number(tx.amount ?? 0).toFixed(2);
  $("oldBalanceOrg").value = Number(tx.oldbalanceOrg ?? 0).toFixed(2);
  $("newBalanceOrig").value = Number(tx.newbalanceOrig ?? 0).toFixed(2);
  $("oldBalanceDest").value = Number(tx.oldbalanceDest ?? 0).toFixed(2);
  $("newBalanceDest").value = Number(tx.newbalanceDest ?? 0).toFixed(2);
  refreshLiveInputWarnings();
}

function collectPayload() {
  const rawOrNull = (id) => {
    const raw = $(id).value;
    if (raw === "" || raw === null || raw === undefined) return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : raw;
  };
  return {
    transaction_id: $("txId").value.trim() || generateTxId(),
    timestamp: $("txTime").value || currentLocalDateTimeInput(),
    step: rawOrNull("txStep") ?? 1,
    type: $("txType").value,
    amount: rawOrNull("txAmount") ?? 0,
    oldbalanceOrg: rawOrNull("oldBalanceOrg") ?? 0,
    newbalanceOrig: rawOrNull("newBalanceOrig") ?? 0,
    oldbalanceDest: rawOrNull("oldBalanceDest"),
    newbalanceDest: rawOrNull("newBalanceDest"),
    low_threshold: state.thresholds.low,
    high_threshold: state.thresholds.high,
    top_k: 8,
    include_lime: $("includeLimeCheckbox").checked,
    persist: true,
  };
}

/* Diverging Bar Helper for SHAP & LIME */
function renderDivergingBars(containerId, contribs) {
  const el = $(containerId);
  if (!el) return;
  if (!contribs || !contribs.length) {
    el.innerHTML = `<div class="chart-empty" style="padding:0.9rem">No feature contributions available.</div>`;
    return;
  }
  const maxAbs = Math.max(0.0001, ...contribs.map((c) => Math.abs(Number(c.contribution || 0))));
  el.innerHTML = contribs
    .map((c) => {
      const val = Number(c.contribution || 0);
      const isPos = val >= 0;
      const widthPct = Math.min(48, (Math.abs(val) / maxAbs) * 48);
      const title = `${c.feature}${c.rule ? " | Rule: " + c.rule : ""} | Impact: ${val.toFixed(4)}`;
      return `
        <div class="shap-row" title="${escapeHtml(title)}">
          <div class="shap-feat">${escapeHtml(c.label || c.feature)}</div>
          <div class="shap-bar-track">
            <div class="shap-zero-line"></div>
            <div class="shap-bar ${isPos ? "pos" : "neg"}" style="width:${widthPct.toFixed(2)}%"></div>
          </div>
          <div class="shap-val ${isPos ? "pos" : "neg"}">${val >= 0 ? "+" : ""}${val.toFixed(3)}</div>
        </div>
      `;
    })
    .join("");
}

function renderActiveXaiTab() {
  const result = state.currentResult;
  if (!result) return;
  const shapExp = result.explanations?.shap || result.explanation || {};
  const limeExp = result.explanations?.lime || null;
  const mode = state.activeXaiTab;

  document.querySelectorAll(".xai-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.xai === mode);
  });

  if (mode === "compare") {
    $("xaiSinglePane").classList.add("hidden");
    $("xaiComparePane").classList.remove("hidden");
    $("explainerTag").textContent = "SHAP vs LIME Side-by-Side";
    renderDivergingBars("compareShapChart", (shapExp.contributions || []).slice(0, 7));
    renderDivergingBars("compareLimeChart", (limeExp?.contributions || []).slice(0, 7));
    return;
  }

  $("xaiSinglePane").classList.remove("hidden");
  $("xaiComparePane").classList.add("hidden");

  const active = mode === "lime" ? limeExp : shapExp;
  const warnEl = $("xaiWarningNote");
  const rulesEl = $("limeRulesBox");

  if (mode === "lime" && (!limeExp || !(limeExp.contributions || []).length)) {
    $("explainerTag").textContent = "LIME (not computed)";
    $("reasonsList").innerHTML = "";
    $("baseValueNote").textContent = "";
    warnEl.textContent = "Enable 'Compute LIME local surrogate explanation' and re-analyze to inspect LIME weights & rules.";
    warnEl.classList.remove("hidden");
    $("shapChart").innerHTML = "";
    rulesEl.classList.add("hidden");
    return;
  }

  $("explainerTag").textContent = active.explainer_type || (mode === "lime" ? "LimeTabularExplainer" : "LightGBM Native TreeSHAP");
  if (active.warning) {
    warnEl.textContent = active.warning;
    warnEl.classList.remove("hidden");
  } else {
    warnEl.classList.add("hidden");
  }

  $("baseValueNote").textContent =
    active.base_value !== null && active.base_value !== undefined
      ? `${mode === "lime" ? "Surrogate intercept" : "Baseline log-odds"}: ${Number(active.base_value).toFixed(3)}`
      : "";

  $("reasonsList").innerHTML = (active.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  renderDivergingBars("shapChart", active.contributions || []);

  const ruleItems = (active.contributions || []).filter((c) => c.rule);
  if (mode === "lime" && ruleItems.length) {
    rulesEl.innerHTML =
      `<strong style="color:#a5b4fc;margin-bottom:0.2rem">Local Surrogate Conditions (LIME Rules):</strong>` +
      ruleItems
        .slice(0, 6)
        .map((c) => `<div>${escapeHtml(c.rule)} &nbsp;&rarr;&nbsp; <span style="color:${Number(c.contribution) >= 0 ? "#fca5a5" : "#6ee7b7"}">${Number(c.contribution) >= 0 ? "+" : ""}${Number(c.contribution).toFixed(4)}</span></div>`)
        .join("");
    rulesEl.classList.remove("hidden");
  } else {
    rulesEl.classList.add("hidden");
  }
}

/* Render Mini & Full Model Card */
function renderModelCard(card) {
  if (!card) return;
  state.modelCard = card;
  const m = card.metrics || {};
  const fmt = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(4));

  $("miniModelCardBody").innerHTML = `
    <div><strong>Active Model:</strong> ${escapeHtml(card.model_version)} &middot; <strong>Features:</strong> ${escapeHtml(card.feature_count)} &middot; <strong>PR-AUC:</strong> ${fmt(m.PR_AUC)} &middot; <strong>ROC-AUC:</strong> ${fmt(m.ROC_AUC)}</div>
    <div><strong>Explainability:</strong> ${escapeHtml(card.explainability)}</div>
    <div><strong>Storage:</strong> Alerts persisted in <code>${escapeHtml(card.alerts_db)}</code>. ${escapeHtml(card.read_only_note)}</div>
    <div><strong>Human-in-the-Loop:</strong> ${escapeHtml(card.human_in_the_loop)}</div>
  `;

  const grid = $("modelCardGrid");
  if (grid) {
    const artifacts = (card.artifacts_loaded || []).map((a) => `<code>${escapeHtml(a)}</code>`).join(", ") || "None";
    const limits = (card.data_limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
    grid.innerHTML = `
      <div class="mc-box">
        <h4>Model Artifact Summary</h4>
        <p>
          <strong>Model:</strong> ${escapeHtml(card.model_version)}<br/>
          <strong>Encoded Features (${escapeHtml(card.feature_count)}):</strong> ${escapeHtml((card.feature_names || []).join(", "))}<br/>
          <strong>Loaded Artifacts:</strong> ${artifacts}<br/>
          <strong>Safety:</strong> ${escapeHtml(card.read_only_note)}
        </p>
      </div>
      <div class="mc-box">
        <h4>Dual Explainability &amp; Runtime</h4>
        <p>${escapeHtml(card.explainability)}</p>
        <p style="margin-top:0.55rem"><strong>Persistence:</strong> Local SQLite (<code>${escapeHtml(card.alerts_db)}</code>)</p>
      </div>
      <div class="mc-box">
        <h4>PaySim-Style Data Limitations</h4>
        <ul>${limits}</ul>
      </div>
      <div class="mc-box">
        <h4>Human-in-the-Loop Guidance</h4>
        <p>${escapeHtml(card.human_in_the_loop)}</p>
      </div>
    `;
  }
}

/* Render AI Analysis Results */
function renderAnalysis(result) {
  state.currentResult = result;
  $("resultsEmpty").classList.add("hidden");
  $("resultsContent").classList.remove("hidden");
  $("resultActionBtns").classList.remove("hidden");

  const { transaction: tx, risk, insights, guidance, warnings, what_if } = result;
  const tier = risk.tier || "LOW";

  renderWarningsInto("analysisWarnings", warnings || []);

  const banner = $("riskBanner");
  banner.className = `risk-banner tier-${tier}`;
  $("riskTierBadge").textContent = `${tier} RISK`;
  $("decisionBadge").textContent = risk.decision || "REVIEW";
  $("analyzedTxRef").textContent = tx.transaction_id;
  $("riskReason").textContent = risk.reason || "";

  const pct = Math.max(0, Math.min(100, (risk.probability || 0) * 100));
  $("probValue").textContent = `${pct.toFixed(pct < 1 ? 3 : 2)}%`;
  const fill = $("probFill");
  fill.className = `prob-fill tier-${tier}`;
  fill.style.width = `${Math.max(pct, 1.2)}%`;
  syncThresholdUI();

  $("insightConfidence").textContent = `${Number(insights?.confidence ?? risk.confidence ?? 0).toFixed(1)}%`;
  $("insightTime").textContent = `${Number(insights?.processing_time_ms ?? 0).toFixed(1)} ms`;
  $("insightModel").textContent = insights?.model_version || state.modelMeta?.model_version || "N/A";
  const statusChip = $("insightStatus");
  const statusText = insights?.status_badge || risk.status_badge || tier;
  statusChip.textContent = statusText;
  statusChip.className = `status-chip ${statusText}`;

  renderActiveXaiTab();

  const whatIfList = what_if || [];
  if (whatIfList.length) {
    $("whatIfPanel").classList.remove("hidden");
    $("whatIfList").innerHTML = whatIfList
      .map((item) => {
        const d = Number(item.delta_percentage_points || 0);
        const cls = d < -0.05 ? "down" : d > 0.05 ? "up" : "flat";
        const newPct = (Number(item.new_probability || 0) * 100).toFixed(1);
        return `
          <div class="whatif-item">
            <div class="whatif-text">
              <div class="whatif-title">${escapeHtml(item.scenario)}</div>
              <div class="whatif-desc">${escapeHtml(item.summary)}</div>
            </div>
            <span class="whatif-delta ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(1)} pts (${newPct}%)</span>
          </div>
        `;
      })
      .join("");
  } else {
    $("whatIfPanel").classList.add("hidden");
  }

  const gPanel = $("guidancePanel");
  gPanel.className = `subpanel guidance-panel tier-${tier}`;
  $("guidanceHeadline").textContent = guidance?.headline || "";
  $("guidanceSteps").innerHTML = (guidance?.steps || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  $("copyGuidanceText").textContent = "Copy Guidance";

  if (state.modelCard) renderModelCard(state.modelCard);
}

/* Analyze API Call */
async function analyzeTransaction(payload, { silent = false } = {}) {
  const btn = $("analyzeBtn");
  const spinner = $("analyzeSpinner");
  const btnText = $("analyzeBtnText");
  const errBox = $("formError");
  errBox.classList.add("hidden");

  btn.disabled = true;
  spinner.classList.remove("hidden");
  btnText.textContent = "Analyzing (SHAP + LIME)…";

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    renderAnalysis(data);
    await refreshAlertsSummaryOnly();
    if (!silent && data.risk?.tier === "HIGH") {
      showToast(`🚨 HIGH RISK alert created for ${data.transaction.transaction_id}`);
    }
    return data;
  } catch (err) {
    errBox.textContent = err.message || "Failed to analyze transaction.";
    errBox.classList.remove("hidden");
    showToast("Analysis failed — check details.");
    return null;
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
    btnText.textContent = "Analyze Transaction";
  }
}

/* Single Transaction Report Downloads */
async function downloadCurrentTxReport(kind) {
  if (!state.currentResult) return;
  const endpoint = kind === "pdf" ? "/api/report/transaction.pdf" : "/api/report/transaction.csv";
  const txId = state.currentResult.transaction?.transaction_id || "analysis";
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.currentResult),
    });
    if (!res.ok) throw new Error("Failed to generate report.");
    const blob = await res.blob();
    downloadBlob(blob, `fraudshield_${txId}.${kind}`);
    showToast(`Downloaded ${kind.toUpperCase()} report for ${txId}.`);
  } catch (err) {
    showToast(err.message || "Report download failed.");
  }
}

/* Batch CSV Scoring & Batch PDF */
async function submitBatchCsv(event) {
  event.preventDefault();
  const fileInput = $("batchFileInput");
  const errBox = $("batchError");
  errBox.classList.add("hidden");

  if (!fileInput.files || !fileInput.files.length) {
    errBox.textContent = "Please choose a CSV file to upload.";
    errBox.classList.remove("hidden");
    return;
  }

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("low_threshold", String(state.thresholds.low));
  fd.append("high_threshold", String(state.thresholds.high));
  fd.append("persist_alerts", $("batchPersistCheckbox").checked ? "true" : "false");

  const btn = $("batchScoreBtn");
  const spinner = $("batchSpinner");
  const btnText = $("batchBtnText");
  btn.disabled = true;
  spinner.classList.remove("hidden");
  btnText.textContent = "Scoring Batch…";

  try {
    const res = await fetch("/api/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Batch scoring failed (${res.status})`);

    state.lastBatchCsv = data.csv_content || "";
    state.lastBatchData = data;
    const s = data.summary;
    $("batchTotal").textContent = String(s.total);
    $("batchHigh").textContent = String(s.high);
    $("batchMedium").textContent = String(s.medium);
    $("batchLow").textContent = String(s.low);
    $("batchTime").textContent = `${Number(s.processing_time_ms).toFixed(1)} ms`;

    const parts = [`${s.rows_with_warnings} row(s) with input warnings`];
    if (s.persisted_count > 0) parts.push(`${s.persisted_count} flagged alert(s) saved to Fraud Alerts`);
    if (s.truncated) parts.push(`truncated to first ${s.max_batch_rows} rows`);
    $("batchMetaSubtitle").textContent = parts.join(" · ");

    $("batchTableBody").innerHTML = (data.rows || [])
      .slice(0, 300)
      .map((r) => `
        <tr>
          <td class="tx-mono">${escapeHtml(r.transaction_id)}</td>
          <td>${escapeHtml(r.type)}</td>
          <td>${formatCurrency(r.amount)}</td>
          <td class="tx-mono">${(Number(r.fraud_probability || 0) * 100).toFixed(2)}%</td>
          <td><span class="tier-chip ${escapeHtml(r.risk_tier)}">${escapeHtml(r.risk_tier)}</span></td>
          <td><span class="decision-pill">${escapeHtml(r.decision)}</span></td>
          <td class="cell-wrap">${escapeHtml(r.top_shap_features)}</td>
          <td class="note-cell" title="${escapeHtml(r.warnings_summary || "")}">${r.warnings_count > 0 ? `⚠️ ${r.warnings_count}` : "—"}</td>
        </tr>
      `)
      .join("");

    $("batchResultsWrap").classList.remove("hidden");
    if (s.persisted_count > 0) await refreshAlertsSummaryOnly();
    showToast(`Scored ${s.total} transactions in ${s.processing_time_ms} ms.`);
  } catch (err) {
    errBox.textContent = err.message || "Batch scoring failed.";
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
    btnText.textContent = "Score Batch CSV";
  }
}

async function downloadBatchPdf() {
  if (!state.lastBatchData) {
    showToast("Score a CSV batch first.");
    return;
  }
  try {
    const res = await fetch("/api/batch/report.pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        summary: state.lastBatchData.summary,
        rows: state.lastBatchData.rows,
      }),
    });
    if (!res.ok) throw new Error("Failed to generate batch PDF.");
    const blob = await res.blob();
    downloadBlob(blob, "fraudshield_batch_report.pdf");
    showToast("Downloaded batch PDF report.");
  } catch (err) {
    showToast(err.message || "Batch PDF export failed.");
  }
}

/* History View */
function historyQueryParams() {
  return new URLSearchParams({
    search: $("historySearch").value.trim(),
    type: $("historyTypeFilter").value,
    tier: $("historyRiskFilter").value,
    date_from: $("historyDateFrom").value,
    date_to: $("historyDateTo").value,
  });
}

async function loadHistoryFromServer() {
  const params = historyQueryParams();
  params.set("limit", "500");
  try {
    const res = await fetch(`/api/alerts?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to load history.");
    state.history = data.alerts || [];
    applySummaryBadge(data.summary);

    const tbody = $("historyTableBody");
    const emptyEl = $("historyEmptyState");
    if (!state.history.length) {
      tbody.innerHTML = "";
      emptyEl.classList.remove("hidden");
      return;
    }
    emptyEl.classList.add("hidden");
    tbody.innerHTML = state.history
      .map((rec) => {
        const tx = rec.transaction || {};
        const tier = rec.risk?.tier || "LOW";
        const safeId = escapeHtml(rec.id);
        return `
          <tr>
            <td class="tx-mono">${safeId}</td>
            <td>${escapeHtml(formatTimeDisplay(tx.timestamp || rec.analyzed_at))}</td>
            <td>${escapeHtml(tx.type || "—")}</td>
            <td>${formatCurrency(tx.amount)}</td>
            <td class="tx-mono">${((rec.risk?.probability || 0) * 100).toFixed(2)}%</td>
            <td><span class="tier-chip ${tier}">${tier}</span></td>
            <td><span class="decision-pill">${escapeHtml(rec.risk?.decision || "—")}</span></td>
            <td><span class="status-chip ${escapeHtml(rec.status)}">${escapeHtml(rec.status)}</span></td>
            <td class="col-actions">
              <div class="row-actions">
                <button class="act-btn act-view" data-action="view" data-id="${safeId}">View XAI</button>
                <a class="act-btn act-pdf" href="/api/alerts/${encodeURIComponent(rec.id)}/report.pdf" target="_blank">PDF</a>
                <a class="act-btn act-note" href="/api/alerts/${encodeURIComponent(rec.id)}/report.csv">CSV</a>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    showToast(err.message || "Could not load history.");
  }
}

/* Fraud Alerts View (Flagged HIGH + MEDIUM) */
function alertsQueryParams() {
  return new URLSearchParams({
    search: $("adminSearch").value.trim(),
    tier: $("adminRiskFilter").value,
    status: $("adminStatusFilter").value,
    flag_only: "true",
  });
}

async function refreshAlertsSummaryOnly() {
  try {
    const res = await fetch("/api/alerts?limit=1");
    const data = await res.json();
    if (res.ok && data.summary) applySummaryBadge(data.summary);
  } catch {
    // ignore
  }
}

async function loadAlertsFromServer() {
  const params = alertsQueryParams();
  try {
    const res = await fetch(`/api/alerts?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to load alerts.");
    state.alerts = data.alerts || [];
    const s = data.summary || {};
    applySummaryBadge(s);

    $("kpiFlagged").textContent = String((s.high || 0) + (s.medium || 0));
    $("kpiHigh").textContent = String(s.high || 0);
    $("kpiMedium").textContent = String(s.medium || 0);
    $("kpiOpen").textContent = String(s.open_flagged ?? s.open ?? 0);
    $("kpiResolved").textContent = String((s.blocked || 0) + (s.approved || 0) + (s.verified || 0));

    const tbody = $("alertsTableBody");
    const emptyEl = $("adminEmptyState");
    if (!state.alerts.length) {
      tbody.innerHTML = "";
      emptyEl.classList.remove("hidden");
      return;
    }
    emptyEl.classList.add("hidden");
    tbody.innerHTML = state.alerts
      .map((rec) => {
        const tx = rec.transaction || {};
        const tier = rec.risk?.tier || "LOW";
        const safeId = escapeHtml(rec.id);
        return `
          <tr>
            <td class="tx-mono">${safeId}</td>
            <td>${escapeHtml(formatTimeDisplay(tx.timestamp || rec.analyzed_at))}</td>
            <td>${escapeHtml(tx.type || "—")}</td>
            <td>${formatCurrency(tx.amount)}</td>
            <td class="tx-mono">${((rec.risk?.probability || 0) * 100).toFixed(2)}%</td>
            <td><span class="tier-chip ${tier}">${tier}</span></td>
            <td><span class="status-chip ${escapeHtml(rec.status)}">${escapeHtml(rec.status)}</span></td>
            <td class="note-cell">${rec.notes ? escapeHtml(rec.notes) : "—"}</td>
            <td class="col-actions">
              <div class="row-actions">
                <button class="act-btn act-view" data-action="view" data-id="${safeId}">XAI</button>
                <button class="act-btn act-approve" data-action="approve" data-id="${safeId}">Approve</button>
                <button class="act-btn act-verify" data-action="verify" data-id="${safeId}">Verify</button>
                <button class="act-btn act-block" data-action="block" data-id="${safeId}">Block</button>
                <button class="act-btn act-note" data-action="note" data-id="${safeId}">Note</button>
                <a class="act-btn act-pdf" href="/api/alerts/${encodeURIComponent(rec.id)}/report.pdf" target="_blank">PDF</a>
                <button class="act-btn act-del" data-action="delete" data-id="${safeId}">Del</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    showToast(err.message || "Could not load alerts.");
  }
}

async function handleTableAction(event) {
  const btn = event.target.closest("button[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;
  const id = btn.dataset.id;

  if (action === "view") {
    try {
      const res = await fetch(`/api/alerts/${encodeURIComponent(id)}`);
      const rec = await res.json();
      if (!res.ok) throw new Error(rec.error || "Alert not found.");
      populateFormFromTransaction(rec.transaction);
      if (rec.full_result) {
        renderAnalysis(rec.full_result);
        switchView("scorer");
      } else {
        switchView("scorer");
        await analyzeTransaction(collectPayload());
      }
    } catch (err) {
      showToast(err.message || "Could not open alert.");
    }
    return;
  }

  const runProtected = async () => {
    if (action === "note") {
      const existing = state.alerts.find((r) => r.id === id);
      const updatedNote = prompt(`Analyst note for ${id}:`, existing?.notes || "");
      if (updatedNote === null) return;
      const res = await fetch(`/api/alerts/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: updatedNote }),
      });
      const data = await res.json();
      if (res.status === 401) { openLoginModal(runProtected); return; }
      if (!res.ok) { showToast(data.error || "Failed to save note."); return; }
      await loadAlertsFromServer();
      showToast(`Saved note for ${id}.`);
      return;
    }

    if (action === "delete") {
      if (!confirm(`Delete transaction ${id}?`)) return;
      const res = await fetch(`/api/alerts/${encodeURIComponent(id)}`, { method: "DELETE" });
      const data = await res.json();
      if (res.status === 401) { openLoginModal(runProtected); return; }
      if (!res.ok) { showToast(data.error || "Delete failed."); return; }
      await loadAlertsFromServer();
      showToast(`Deleted ${id}.`);
      return;
    }

    const statusMap = { approve: "Approved", verify: "Verified", block: "Blocked" };
    if (statusMap[action]) {
      const res = await fetch(`/api/alerts/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: statusMap[action] }),
      });
      const data = await res.json();
      if (res.status === 401) { openLoginModal(runProtected); return; }
      if (!res.ok) { showToast(data.error || "Update failed."); return; }
      await loadAlertsFromServer();
      showToast(`${id} marked as ${statusMap[action]}.`);
    }
  };

  if (!state.authUser) {
    openLoginModal(runProtected);
    return;
  }
  await runProtected();
}

async function seedDemoBatch() {
  const demoItems = [
    { ...PRESETS.fraud_transfer, transaction_id: "TXN-DEMO-9001", timestamp: currentLocalDateTimeInput() },
    { ...PRESETS.fraud_cashout, transaction_id: "TXN-DEMO-9002", timestamp: currentLocalDateTimeInput() },
    { ...PRESETS.normal_payment, transaction_id: "TXN-DEMO-1001", timestamp: currentLocalDateTimeInput() },
  ];
  for (const item of demoItems) {
    await analyzeTransaction(
      { ...item, low_threshold: state.thresholds.low, high_threshold: state.thresholds.high, top_k: 8, include_lime: true, persist: true },
      { silent: true }
    );
  }
  await loadDashboardAnalytics();
  await loadAlertsFromServer();
  showToast("Scored & persisted 3 demo transactions.");
}

/* Health & Model Metrics Chart */
function renderModelComparisonChart(rows) {
  const el = $("modelCompareChart");
  if (!el || !rows.length) return;
  const W = 820;
  const H = 200;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;
  const groupW = chartW / rows.length;
  const metricsKeys = [
    { key: "PR_AUC", label: "PR-AUC", color: "#6366f1" },
    { key: "ROC_AUC", label: "ROC-AUC", color: "#10b981" },
    { key: "Recall", label: "Recall", color: "#f59e0b" },
    { key: "F1", label: "F1", color: "#a855f7" },
  ];
  const bw = Math.min(26, (groupW - 26) / metricsKeys.length);

  const groups = rows
    .map((r, gi) => {
      const gx = padL + gi * groupW + (groupW - bw * metricsKeys.length) / 2;
      const bars = metricsKeys
        .map((m, mi) => {
          const val = Math.max(0, Math.min(1, Number(r[m.key] || 0)));
          const h = val * chartH;
          const x = gx + mi * bw;
          return `<rect x="${x.toFixed(1)}" y="${(padT + chartH - h).toFixed(1)}" width="${(bw - 3).toFixed(1)}" height="${Math.max(2, h).toFixed(1)}" rx="3" fill="${m.color}">
            <title>${escapeHtml(r.Model)} — ${m.label}: ${val.toFixed(4)}</title>
          </rect>`;
        })
        .join("");
      return `
        <g>
          ${bars}
          <text x="${(padL + gi * groupW + groupW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="10.5">${escapeHtml(String(r.Model || "").replace("Classifier", ""))}</text>
        </g>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" class="svg-chart">
      <line x1="${padL}" y1="${padT + chartH}" x2="${W - padR}" y2="${padT + chartH}" stroke="rgba(148,163,184,0.28)" />
      <text x="6" y="${padT + 8}" fill="#64748b" font-size="10">1.0</text>
      <text x="6" y="${padT + chartH / 2 + 4}" fill="#64748b" font-size="10">0.5</text>
      <text x="6" y="${padT + chartH}" fill="#64748b" font-size="10">0.0</text>
      ${groups}
    </svg>
    <div class="chart-legend-inline">
      ${metricsKeys.map((m) => `<span><i class="swatch" style="background:${m.color}"></i>${m.label}</span>`).join("")}
    </div>
  `;
}

async function loadHealth() {
  const pill = $("modelStatusPill");
  const text = $("modelStatusText");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    state.modelMeta = data.model;
    state.authUser = data.auth_user || null;
    syncAuthUI();
    if (data.model_card) renderModelCard(data.model_card);
    if (data.alerts_summary) applySummaryBadge(data.alerts_summary);
    if (data.is_ready) {
      pill.classList.remove("offline");
      text.textContent = `Ready · ${data.model.model_name}`;
    } else {
      pill.classList.add("offline");
      text.textContent = "Artifacts Missing";
    }
  } catch {
    pill.classList.add("offline");
    text.textContent = "API Offline";
  }
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    if (data.model_card) renderModelCard(data.model_card);
    const rows = data.metrics || [];
    const tbody = $("metricsTableBody");
    const headRow = $("metricsTableHeadRow");
    if (rows.length) {
      let bestIdx = 0;
      rows.forEach((r, idx) => {
        if (Number(r.PR_AUC || 0) > Number(rows[bestIdx].PR_AUC || 0)) bestIdx = idx;
      });
      const best = rows[bestIdx];
      $("bestModelBadge").textContent = `Best: ${best.Model}`;
      if ($("metPrAuc")) $("metPrAuc").textContent = Number(best.PR_AUC || 0).toFixed(4);
      if ($("metRocAuc")) $("metRocAuc").textContent = Number(best.ROC_AUC || 0).toFixed(4);
      if ($("metRecall")) $("metRecall").textContent = `${(Number(best.Recall || 0) * 100).toFixed(2)}%`;
      if ($("metPrecision")) $("metPrecision").textContent = `${(Number(best.Precision || 0) * 100).toFixed(2)}%`;
      if ($("metF1")) $("metF1").textContent = `${(Number(best.F1 || 0) * 100).toFixed(2)}%`;
      if ($("metAccuracy")) $("metAccuracy").textContent = `${(Number(best.Accuracy || 0) * 100).toFixed(2)}%`;

      const hasExt = rows[0].Opt_Threshold !== undefined && rows[0].FPR !== undefined;
      if (headRow) {
        headRow.innerHTML = hasExt
          ? `<th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Recall</th><th>Precision</th><th>F1</th><th>FPR</th><th>FNR</th><th>Opt. Thr</th><th>Opt. F1</th><th>Opt. P/R</th><th>Time</th>`
          : `<th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Recall</th><th>Precision</th><th>F1</th><th>Accuracy</th><th>Train Time</th>`;
      }
      renderModelComparisonChart(rows);
      tbody.innerHTML = rows
        .map((r, idx) =>
          hasExt
            ? `
          <tr class="${idx === bestIdx ? "best-row" : ""}">
            <td class="tx-mono">${escapeHtml(r.Model)}${idx === bestIdx ? " ★" : ""}</td>
            <td><strong>${Number(r.PR_AUC || 0).toFixed(4)}</strong></td>
            <td>${Number(r.ROC_AUC || 0).toFixed(4)}</td>
            <td>${(Number(r.Recall || 0) * 100).toFixed(1)}%</td>
            <td>${(Number(r.Precision || 0) * 100).toFixed(1)}%</td>
            <td>${(Number(r.F1 || 0) * 100).toFixed(1)}%</td>
            <td>${(Number(r.FPR || 0) * 100).toFixed(2)}%</td>
            <td>${(Number(r.FNR || 0) * 100).toFixed(1)}%</td>
            <td class="tx-mono">${Number(r.Opt_Threshold || 0.5).toFixed(2)}</td>
            <td><strong>${(Number(r.Opt_F1 || 0) * 100).toFixed(1)}%</strong></td>
            <td class="tx-mono">${(Number(r.Opt_Precision || 0) * 100).toFixed(0)}% / ${(Number(r.Opt_Recall || 0) * 100).toFixed(0)}%</td>
            <td>${Number(r.Train_Time_Sec || 0).toFixed(2)}s</td>
          </tr>`
            : `
          <tr class="${idx === bestIdx ? "best-row" : ""}">
            <td class="tx-mono">${escapeHtml(r.Model)}${idx === bestIdx ? " ★" : ""}</td>
            <td><strong>${Number(r.PR_AUC || 0).toFixed(4)}</strong></td>
            <td>${Number(r.ROC_AUC || 0).toFixed(4)}</td>
            <td>${Number(r.Recall || 0).toFixed(4)}</td>
            <td>${Number(r.Precision || 0).toFixed(4)}</td>
            <td>${Number(r.F1 || 0).toFixed(4)}</td>
            <td>${Number(r.Accuracy || 0).toFixed(4)}</td>
            <td>${Number(r.Train_Time_Sec || 0).toFixed(2)}s</td>
          </tr>`
        )
        .join("");
    } else {
      tbody.innerHTML = `<tr><td colspan="8">metrics.csv not found.</td></tr>`;
    }

    const cmUrl = data.plots?.["confusion_matrix.png"];
    if (cmUrl) {
      $("cmPlotImg").src = cmUrl;
      $("cmPlotImg").classList.remove("hidden");
      $("cmPlotMissing").classList.add("hidden");
    }
    const prUrl = data.plots?.["pr_curve.png"];
    if (prUrl) {
      $("prPlotImg").src = prUrl;
      $("prPlotImg").classList.remove("hidden");
      $("prPlotMissing").classList.add("hidden");
    }
    const rocUrl = data.plots?.["roc_curve.png"];
    if (rocUrl && $("rocPlotCard")) {
      $("rocPlotImg").src = rocUrl;
      $("rocPlotCard").classList.remove("hidden");
    }
    const thrUrl = data.plots?.["threshold_curve.png"];
    if (thrUrl && $("thrPlotCard")) {
      $("thrPlotImg").src = thrUrl;
      $("thrPlotCard").classList.remove("hidden");
    }
  } catch {
    showToast("Could not load model metrics.");
  }
}

/* Independent Test Dataset Evaluator & Threshold Optimizer */
let _lastEvalData = null;

function _renderEvalStatsBox(elId, m, extraLine = "") {
  const el = $(elId);
  if (!el || !m) return;
  el.innerHTML = `
    <span>Threshold: <strong>${Number(m.threshold).toFixed(2)}</strong></span>
    <span>F1-Score: <strong>${(m.f1 * 100).toFixed(2)}%</strong></span>
    <span>Precision: <strong>${(m.precision * 100).toFixed(2)}%</strong></span>
    <span>Recall: <strong>${(m.recall * 100).toFixed(2)}%</strong></span>
    <span>FPR: <strong>${(m.fpr * 100).toFixed(2)}%</strong></span>
    <span>FNR: <strong>${(m.fnr * 100).toFixed(2)}%</strong></span>
    <span>False Pos.: <strong>${m.fp}</strong></span>
    <span>False Neg.: <strong>${m.fn}</strong></span>
    ${extraLine ? `<span style="grid-column:1/-1;color:#6ee7b7;margin-top:0.2rem">${escapeHtml(extraLine)}</span>` : ""}
  `;
}

function _renderEvalSweepSvg(sweep, optThr, curThr) {
  const el = $("evalSweepChart");
  if (!el || !sweep || !sweep.length) return;
  const W = 520, H = 210, padL = 38, padR = 16, padT = 16, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;
  const tx = (t) => padL + ((t - 0.05) / 0.90) * cw;
  const ty = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * ch;
  const poly = (key, color, w = 2.2) =>
    `<polyline fill="none" stroke="${color}" stroke-width="${w}" points="${sweep.map((p) => `${tx(p.threshold).toFixed(1)},${ty(p[key]).toFixed(1)}`).join(" ")}" />`;
  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" class="svg-chart">
      <line x1="${padL}" y1="${padT + ch}" x2="${W - padR}" y2="${padT + ch}" stroke="rgba(148,163,184,0.28)" />
      <text x="4" y="${padT + 8}" fill="#64748b" font-size="10">100%</text>
      <text x="10" y="${padT + ch / 2 + 4}" fill="#64748b" font-size="10">50%</text>
      <text x="14" y="${padT + ch}" fill="#64748b" font-size="10">0%</text>
      ${poly("precision", "#10b981", 2.2)}
      ${poly("recall", "#f59e0b", 2.2)}
      ${poly("f1", "#6366f1", 2.8)}
      <line x1="${tx(optThr).toFixed(1)}" y1="${padT}" x2="${tx(optThr).toFixed(1)}" y2="${padT + ch}" stroke="#10b981" stroke-dasharray="4 3" stroke-width="1.5" />
      <line x1="${tx(curThr).toFixed(1)}" y1="${padT}" x2="${tx(curThr).toFixed(1)}" y2="${padT + ch}" stroke="#ef4444" stroke-dasharray="2 3" stroke-width="1.3" />
      <text x="${tx(0.05)}" y="${H - 12}" fill="#94a3b8" font-size="10">0.05</text>
      <text x="${tx(0.50)}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="10">0.50</text>
      <text x="${tx(0.95)}" y="${H - 12}" text-anchor="end" fill="#94a3b8" font-size="10">0.95</text>
    </svg>
    <div class="chart-legend-inline">
      <span><i class="swatch" style="background:#10b981"></i>Precision (Opt ${optThr.toFixed(2)})</span>
      <span><i class="swatch" style="background:#f59e0b"></i>Recall</span>
      <span><i class="swatch" style="background:#6366f1"></i>F1-Score</span>
      <span><i class="swatch" style="background:#ef4444"></i>Selected (${curThr.toFixed(2)})</span>
    </div>
  `;
}

function _renderEvalCm(m) {
  $("evalCmTitle").textContent = `Confusion Matrix (Threshold = ${Number(m.threshold).toFixed(2)})`;
  $("evalCmGrid").innerHTML = `
    <div class="cm-cell cm-tn"><span class="cm-label">True Negative (Legit OK)</span><span class="cm-val">${m.tn.toLocaleString()}</span></div>
    <div class="cm-cell cm-fp"><span class="cm-label">False Positive (False Alarm)</span><span class="cm-val">${m.fp.toLocaleString()}</span></div>
    <div class="cm-cell cm-fn"><span class="cm-label">False Negative (Missed Fraud)</span><span class="cm-val">${m.fn.toLocaleString()}</span></div>
    <div class="cm-cell cm-tp"><span class="cm-label">True Positive (Fraud Caught)</span><span class="cm-val">${m.tp.toLocaleString()}</span></div>
  `;
}

async function submitEvalDataset(event) {
  event.preventDefault();
  const fileInput = $("evalFileInput");
  const errBox = $("evalError");
  errBox.classList.add("hidden");
  if (!fileInput.files || !fileInput.files.length) {
    errBox.textContent = "Choose a labeled CSV containing isFraud (0/1).";
    errBox.classList.remove("hidden");
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("threshold", $("evalThresholdSlider").value);

  const btn = $("evalSubmitBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating…";
  try {
    const res = await fetch("/api/evaluate", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Evaluation failed.");
    _lastEvalData = data;
    const d = data.dataset;
    const pr = data.pr_auc !== null ? data.pr_auc.toFixed(4) : "N/A";
    const roc = data.roc_auc !== null ? data.roc_auc.toFixed(4) : "N/A";
    $("evalDatasetSummary").textContent =
      `${d.filename}: ${d.rows.toLocaleString()} rows (${d.fraud_count.toLocaleString()} fraud, ${d.fraud_rate_pct}%) · PR-AUC: ${pr} · ROC-AUC: ${roc}`;

    const fp = data.fp_reduction || {};
    const savedTxt = fp.fp_saved > 0
      ? `Cuts False Positives by ${fp.fp_saved} (${fp.fp_saved_pct}% fewer!)`
      : fp.fp_saved === 0 ? "Same False Positives as default" : "";
    _renderEvalStatsBox("evalDefaultStats", data.at_default);
    _renderEvalStatsBox("evalOptF1Stats", data.optimal_f1, savedTxt);
    _renderEvalStatsBox("evalOptF2Stats", data.optimal_f2, "Prioritizes catching more fraud");
    _renderEvalSweepSvg(data.sweep, data.optimal_f1.threshold, data.at_current.threshold);
    _renderEvalCm(data.at_current);
    $("evalResultsWrap").classList.remove("hidden");
    showToast(`Evaluated ${d.rows.toLocaleString()} rows — PR-AUC ${pr}, Optimal Thr ${data.optimal_f1.threshold.toFixed(2)}`);
  } catch (err) {
    errBox.textContent = err.message || "Evaluation failed.";
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Evaluate Test Dataset";
  }
}

function applyEvaluatedThreshold(highThr) {
  const h = Math.max(0.15, Math.min(0.95, Number(highThr)));
  const l = Math.max(0.05, Math.min(Number((h - 0.10).toFixed(2)), state.thresholds.low));
  state.thresholds = { low: l, high: h };
  saveThresholds();
  syncThresholdUI();
  showToast(`Applied live thresholds: LOW < ${Math.round(l * 100)}% | HIGH ≥ ${Math.round(h * 100)}%`);
}

/* Initialization */
function init() {
  loadThresholds();
  syncThresholdUI();

  $("txId").value = generateTxId();
  $("txTime").value = currentLocalDateTimeInput();
  refreshLiveInputWarnings();

  // Top nav
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Header auth button & login modal
  $("authHeaderBtn").addEventListener("click", () => {
    if (state.authUser) switchView("admin");
    else openLoginModal();
  });
  $("openLoginFromGateBtn").addEventListener("click", () => openLoginModal());
  $("closeLoginModalBtn").addEventListener("click", closeLoginModal);
  $("loginModal").addEventListener("click", (e) => {
    if (e.target === $("loginModal")) closeLoginModal();
  });
  $("loginForm").addEventListener("submit", handleLoginSubmit);
  $("adminLogoutBtn").addEventListener("click", handleLogout);
  $("changePwForm").addEventListener("submit", handleChangePassword);
  $("createUserForm").addEventListener("submit", handleCreateUser);
  $("usersTableBody").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-del-user]");
    if (!btn) return;
    if (!confirm("Delete this user account?")) return;
    const res = await fetch(`/api/admin/users/${btn.dataset.delUser}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "Delete failed."); return; }
    await loadUsers();
    await loadAuditLogs();
    showToast(`Deleted user '${data.deleted}'.`);
  });

  // Audit logs
  let auditTimer = null;
  $("auditSearch").addEventListener("input", () => {
    clearTimeout(auditTimer);
    auditTimer = setTimeout(loadAuditLogs, 200);
  });
  $("auditActionFilter").addEventListener("change", loadAuditLogs);
  $("refreshAuditBtn").addEventListener("click", loadAuditLogs);
  $("exportAuditCsvBtn").addEventListener("click", () => {
    const params = new URLSearchParams({
      search: $("auditSearch").value.trim(),
      action: $("auditActionFilter").value,
    });
    window.location.href = `/api/audit-logs/export?${params.toString()}`;
  });

  // Dashboard buttons
  $("dashGoAnalyzeBtn").addEventListener("click", () => switchView("scorer"));
  $("dashViewAllAlertsBtn").addEventListener("click", () => switchView("alerts"));
  $("dashRefreshBtn").addEventListener("click", loadDashboardAnalytics);
  $("dashSeedDemoBtn").addEventListener("click", seedDemoBatch);
  $("dashPdfReportBtn").addEventListener("click", () => { window.location.href = "/api/alerts/report.pdf"; });
  $("dashCsvReportBtn").addEventListener("click", () => { window.location.href = "/api/alerts/export"; });
  $("dashRecentTableBody").addEventListener("click", handleTableAction);

  // Live input sanity checks
  ["txType", "txAmount", "oldBalanceOrg", "newBalanceOrig", "oldBalanceDest", "newBalanceDest"].forEach((id) => {
    $(id).addEventListener("input", refreshLiveInputWarnings);
    $(id).addEventListener("change", refreshLiveInputWarnings);
  });

  // Threshold drawer
  $("thresholdToggleBtn").addEventListener("click", () => $("thresholdDrawer").classList.toggle("hidden"));
  $("lowThresholdSlider").addEventListener("input", () => {
    let low = Number($("lowThresholdSlider").value);
    let high = Number($("highThresholdSlider").value);
    if (low >= high) { low = Math.max(0.05, Number((high - 0.05).toFixed(2))); $("lowThresholdSlider").value = low.toFixed(2); }
    state.thresholds = { low, high }; saveThresholds(); syncThresholdUI();
  });
  $("highThresholdSlider").addEventListener("input", () => {
    let low = Number($("lowThresholdSlider").value);
    let high = Number($("highThresholdSlider").value);
    if (high <= low) { high = Math.min(0.95, Number((low + 0.05).toFixed(2))); $("highThresholdSlider").value = high.toFixed(2); }
    state.thresholds = { low, high }; saveThresholds(); syncThresholdUI();
  });
  $("resetThresholdsBtn").addEventListener("click", () => {
    state.thresholds = { low: 0.30, high: 0.70 }; saveThresholds(); syncThresholdUI();
    showToast("Thresholds reset to 30% / 70%.");
  });

  // Scorer controls
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });
  $("genTxIdBtn").addEventListener("click", () => { $("txId").value = generateTxId(); });
  $("txForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await analyzeTransaction(collectPayload());
  });
  $("jumpToAlertsBtn").addEventListener("click", () => switchView("alerts"));
  $("downloadTxPdfBtn").addEventListener("click", () => downloadCurrentTxReport("pdf"));
  $("downloadTxCsvBtn").addEventListener("click", () => downloadCurrentTxReport("csv"));

  // XAI switcher (SHAP | LIME | Compare)
  document.querySelectorAll(".xai-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeXaiTab = btn.dataset.xai;
      renderActiveXaiTab();
    });
  });

  // Copy Customer Guidance
  $("copyGuidanceBtn").addEventListener("click", async () => {
    const text = state.currentResult?.guidance?.copy_text;
    if (!text) return;
    try { await navigator.clipboard.writeText(text); } catch {
      const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    $("copyGuidanceText").textContent = "Copied!";
    showToast("Customer guidance copied to clipboard.");
    setTimeout(() => { $("copyGuidanceText").textContent = "Copy Guidance"; }, 1800);
  });

  // History controls
  let histTimer = null;
  $("historySearch").addEventListener("input", () => { clearTimeout(histTimer); histTimer = setTimeout(loadHistoryFromServer, 180); });
  ["historyTypeFilter", "historyRiskFilter", "historyDateFrom", "historyDateTo"].forEach((id) => {
    $(id).addEventListener("change", loadHistoryFromServer);
  });
  $("historyTableBody").addEventListener("click", handleTableAction);
  $("historyPdfBtn").addEventListener("click", () => { window.location.href = `/api/alerts/report.pdf?${historyQueryParams().toString()}`; });
  $("historyCsvBtn").addEventListener("click", () => { window.location.href = `/api/alerts/export?${historyQueryParams().toString()}`; });

  // Batch CSV & PDF
  $("batchForm").addEventListener("submit", submitBatchCsv);
  $("downloadBatchPdfBtn").addEventListener("click", downloadBatchPdf);
  $("downloadBatchCsvBtn").addEventListener("click", () => {
    if (!state.lastBatchCsv) { showToast("Score a CSV batch first."); return; }
    downloadBlob(new Blob([state.lastBatchCsv], { type: "text/csv;charset=utf-8;" }), "fraudshield_batch_scored.csv");
    showToast("Downloaded scored batch CSV.");
  });

  // Fraud Alerts controls
  let searchTimer = null;
  $("adminSearch").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(loadAlertsFromServer, 180); });
  $("adminRiskFilter").addEventListener("change", loadAlertsFromServer);
  $("adminStatusFilter").addEventListener("change", loadAlertsFromServer);
  $("alertsTableBody").addEventListener("click", handleTableAction);
  $("exportAlertsPdfBtn").addEventListener("click", () => { window.location.href = `/api/alerts/report.pdf?${alertsQueryParams().toString()}`; });
  $("exportCsvBtn").addEventListener("click", () => { window.location.href = `/api/alerts/export?${alertsQueryParams().toString()}`; });
  $("clearHistoryBtn").addEventListener("click", async () => {
    const doClear = async () => {
      if (!confirm("Delete all persisted records from data/alerts.db?")) return;
      const res = await fetch("/api/alerts", { method: "DELETE" });
      const data = await res.json();
      if (res.status === 401) { openLoginModal(doClear); return; }
      if (!res.ok) { showToast(data.error || "Clear failed."); return; }
      await loadAlertsFromServer();
      showToast("Cleared SQLite transaction & alert history.");
    };
    if (!state.authUser) { openLoginModal(doClear); return; }
    await doClear();
  });
  $("seedDemoBtn").addEventListener("click", seedDemoBatch);

  // Reload models (admin protected)
  $("reloadModelsBtn").addEventListener("click", async () => {
    const doReload = async () => {
      const res = await fetch("/api/reload", { method: "POST" });
      const data = await res.json();
      if (res.status === 401) { openLoginModal(doReload); return; }
      if (!res.ok) { showToast(data.error || "Reload failed."); return; }
      await loadHealth();
      await loadMetrics();
      showToast("Reloaded model artifacts read-only.");
    };
    if (!state.authUser) { openLoginModal(doReload); return; }
    await doReload();
  });

  // Independent Test Dataset Evaluator & Threshold Optimizer
  $("evalThresholdSlider").addEventListener("input", () => {
    $("evalThresholdVal").textContent = Number($("evalThresholdSlider").value).toFixed(2);
  });
  $("evalForm").addEventListener("submit", submitEvalDataset);
  $("applyOptF1Btn").addEventListener("click", () => {
    if (_lastEvalData?.optimal_f1) applyEvaluatedThreshold(_lastEvalData.optimal_f1.threshold);
  });
  $("applyOptF2Btn").addEventListener("click", () => {
    if (_lastEvalData?.optimal_f2) applyEvaluatedThreshold(_lastEvalData.optimal_f2.threshold);
  });

  loadHealth();
  loadDashboardAnalytics();
}

document.addEventListener("DOMContentLoaded", init);
