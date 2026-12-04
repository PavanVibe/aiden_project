import { authFetch } from "/static/js/auth_client.js";

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function buildRecordRowHtml(row) {
  const pills = (row.matched_symptoms || [])
    .map((s) => '<span class="pill pill-teal">' + escapeHtml(s) + "</span>")
    .join("");
  const badge = row.is_saved
    ? '<span class="status-badge status-saved">Saved</span>'
    : '<span class="status-badge status-logged">Logged</span>';
  return (
    '<tr data-record-id="' +
    row.id +
    '">' +
    "<td><code>#" +
    row.id +
    "</code></td>" +
    '<td class="nowrap">' +
    escapeHtml(String(row.created_at).slice(0, 19).replace("T", " ")) +
    "</td>" +
    '<td><div class="cell-primary">' +
    escapeHtml(row.patient_name) +
    "</div>" +
    (row.patient_age !== null && row.patient_age !== undefined
      ? '<div class="cell-sub">Age ' + row.patient_age + "</div>"
      : "") +
    (row.patient_email ? '<div class="cell-sub">' + escapeHtml(row.patient_email) + "</div>" : "") +
    "</td>" +
    '<td><div class="cell-primary">' +
    escapeHtml(row.raw_symptoms) +
    '</div><div class="pill-list cell-pills">' +
    pills +
    "</div>" +
    (row.patient_note ? '<div class="cell-note">Note: ' + escapeHtml(row.patient_note) + "</div>" : "") +
    "</td>" +
    "<td>" +
    (row.duration ? '<div class="cell-sub">' + escapeHtml(row.duration) + "</div>" : "") +
    (row.severity ? '<div class="cell-sub">Severity: ' + escapeHtml(row.severity) + "</div>" : "") +
    (!row.duration && !row.severity ? '<span class="muted">&mdash;</span>' : "") +
    "</td>" +
    '<td><div class="cell-primary">' +
    escapeHtml(row.top_condition) +
    '</div><div class="cell-sub"><strong>' +
    Number(row.top_confidence).toFixed(1) +
    "%</strong> confidence</div></td>" +
    "<td>" +
    badge +
    "</td>" +
    '<td class="nowrap"><div class="table-actions"><a href="/results?id=' +
    encodeURIComponent(row.prediction_id) +
    '" class="btn btn-secondary btn-sm">View</a><button type="button" class="btn btn-danger btn-sm delete-record-btn" data-record-id="' +
    row.id +
    '">Delete</button></div></td>' +
    "</tr>"
  );
}

function buildSavedCardHtml(item) {
  const chips = (item.predictions || [])
    .slice(0, 3)
    .map(
      (p) =>
        '<div class="saved-cond-chip"><span>' +
        escapeHtml(p.condition) +
        "</span><strong>" +
        Number(p.confidence_percent).toFixed(1) +
        "%</strong></div>"
    )
    .join("");
  const who =
    item.patient_name && item.patient_name !== "Anonymous"
      ? escapeHtml(item.patient_name) + " &middot; "
      : "";
  return (
    '<article class="saved-item" data-saved-id="' +
    escapeHtml(item.saved_id) +
    '">' +
    '<div class="saved-item-header"><div><h3>' +
    escapeHtml(item.raw_input) +
    '</h3><small class="muted">' +
    who +
    "Saved " +
    escapeHtml(String(item.saved_at || "").slice(0, 19).replace("T", " ")) +
    " UTC</small></div>" +
    '<div class="saved-item-actions"><a href="/results?id=' +
    encodeURIComponent(item.prediction_id) +
    '" class="btn btn-secondary btn-sm">View Details</a><a href="/api/export/' +
    encodeURIComponent(item.prediction_id) +
    '" class="btn btn-secondary btn-sm">Download (.txt)</a><button type="button" class="btn btn-danger btn-sm delete-saved-btn" data-saved-id="' +
    escapeHtml(item.saved_id) +
    '">Remove</button></div></div>' +
    (item.patient_note ? '<p class="saved-note"><strong>Note:</strong> ' + escapeHtml(item.patient_note) + "</p>" : "") +
    '<div class="saved-top-conditions">' +
    chips +
    "</div></article>"
  );
}

export function initLazyLists() {
  const savedList = document.getElementById("saved-list");
  const navSaved = document.getElementById("nav-saved-count");
  if (savedList) {
    savedList.addEventListener("click", async (event) => {
      const btn = event.target.closest(".delete-saved-btn");
      if (!btn) return;
      const savedId = btn.dataset.savedId;
      if (!savedId) return;
      btn.disabled = true;
      try {
        const resp = await authFetch("/api/saved/" + encodeURIComponent(savedId), {
          method: "DELETE",
        });
        if (!resp.ok) throw new Error("Delete failed");
        const card = btn.closest(".saved-item");
        if (card) card.remove();
        const remaining = savedList.querySelectorAll(".saved-item").length;
        if (navSaved) navSaved.textContent = String(remaining);
        if (remaining === 0) window.location.reload();
      } catch (_err) {
        btn.disabled = false;
      }
    });

    const loadMoreSavedBtn = document.getElementById("load-more-saved-btn");
    const savedSentinel = document.getElementById("saved-sentinel");
    if (loadMoreSavedBtn) {
      let loading = false;
      async function loadMoreSaved() {
        if (loading || loadMoreSavedBtn.dataset.hasMore !== "true") return;
        loading = true;
        loadMoreSavedBtn.disabled = true;
        loadMoreSavedBtn.textContent = "Loading...";
        try {
          const offset = Number(loadMoreSavedBtn.dataset.nextOffset || 0);
          const resp = await authFetch("/api/saved?limit=10&offset=" + offset);
          if (!resp.ok) throw new Error("Failed");
          const data = await resp.json();
          if (Array.isArray(data.items)) {
            savedList.insertAdjacentHTML("beforeend", data.items.map(buildSavedCardHtml).join(""));
          }
          loadMoreSavedBtn.dataset.nextOffset = String(data.next_offset || offset);
          loadMoreSavedBtn.dataset.hasMore = data.has_more ? "true" : "false";
          if (!data.has_more) loadMoreSavedBtn.classList.add("hidden");
        } finally {
          loading = false;
          loadMoreSavedBtn.disabled = false;
          loadMoreSavedBtn.textContent = "Load More Assessments";
        }
      }
      loadMoreSavedBtn.addEventListener("click", loadMoreSaved);
      if (savedSentinel && "IntersectionObserver" in window) {
        const obs = new IntersectionObserver((entries) => {
          if (entries.some((e) => e.isIntersecting)) loadMoreSaved();
        });
        obs.observe(savedSentinel);
      }
    }
  }

  const table = document.getElementById("user-records-table");
  const navTotal = document.getElementById("nav-total-count");
  const dbTotal = document.getElementById("db-total-count");
  if (table) {
    table.addEventListener("click", async (event) => {
      const btn = event.target.closest(".delete-record-btn");
      if (!btn) return;
      const recordId = btn.dataset.recordId;
      if (!recordId) return;
      btn.disabled = true;
      try {
        const resp = await authFetch("/api/records/" + encodeURIComponent(recordId), {
          method: "DELETE",
        });
        if (!resp.ok) throw new Error("Delete failed");
        const row = btn.closest("tr");
        if (row) row.remove();
        const remaining = table.querySelectorAll("tbody tr").length;
        if (navTotal) navTotal.textContent = String(remaining);
        if (dbTotal) dbTotal.textContent = String(remaining);
        if (remaining === 0) window.location.reload();
      } catch (_err) {
        btn.disabled = false;
      }
    });

    const loadMoreBtn = document.getElementById("load-more-records-btn");
    const sentinel = document.getElementById("records-sentinel");
    if (loadMoreBtn) {
      let loading = false;
      async function loadMoreRecords() {
        if (loading || loadMoreBtn.dataset.hasMore !== "true") return;
        loading = true;
        loadMoreBtn.disabled = true;
        loadMoreBtn.textContent = "Loading...";
        try {
          const offset = Number(loadMoreBtn.dataset.nextOffset || 0);
          const q = loadMoreBtn.dataset.query || "";
          const savedOnly = loadMoreBtn.dataset.savedOnly === "true" ? "true" : "false";
          const url =
            "/api/records?limit=10&offset=" +
            offset +
            "&q=" +
            encodeURIComponent(q) +
            "&saved_only=" +
            savedOnly;
          const resp = await authFetch(url);
          if (!resp.ok) throw new Error("Failed");
          const data = await resp.json();
          const tbody = table.querySelector("tbody");
          if (tbody && Array.isArray(data.items)) {
            tbody.insertAdjacentHTML("beforeend", data.items.map(buildRecordRowHtml).join(""));
          }
          loadMoreBtn.dataset.nextOffset = String(data.next_offset || offset);
          loadMoreBtn.dataset.hasMore = data.has_more ? "true" : "false";
          if (!data.has_more) loadMoreBtn.classList.add("hidden");
        } finally {
          loading = false;
          loadMoreBtn.disabled = false;
          loadMoreBtn.textContent = "Load More Records";
        }
      }
      loadMoreBtn.addEventListener("click", loadMoreRecords);
      if (sentinel && "IntersectionObserver" in window) {
        const obs = new IntersectionObserver((entries) => {
          if (entries.some((e) => e.isIntersecting)) loadMoreRecords();
        });
        obs.observe(sentinel);
      }
    }
  }
}
