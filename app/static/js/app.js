/**
 * HealthTrack AI client-side interactivity:
 * - Symptom chip picker synchronized with free-text input
 * - Client-side empty-symptom validation + API prediction submission
 * - Save results and delete saved assessments
 */

(function () {
  "use strict";

  const EMPTY_ERROR = "Please enter at least one symptom";
  const UNAVAILABLE_ERROR = "Unable to predict conditions at this time";

  function parseSymptomList(text) {
    return text
      .split(/[,\n;]+/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function showError(message) {
    const banner = document.getElementById("error-banner");
    const msgEl = document.getElementById("error-message-text");
    if (!banner || !msgEl) return;
    msgEl.textContent = message;
    banner.classList.remove("hidden");
  }

  function clearError() {
    const banner = document.getElementById("error-banner");
    const msgEl = document.getElementById("error-message-text");
    if (!banner || !msgEl) return;
    msgEl.textContent = "";
    banner.classList.add("hidden");
  }

  function initSymptomForm() {
    const form = document.getElementById("symptom-form");
    const input = document.getElementById("symptoms-input");
    const chipsContainer = document.getElementById("symptom-chips");
    const clearBtn = document.getElementById("clear-btn");
    const submitBtn = document.getElementById("submit-btn");
    const durationSelect = document.getElementById("duration-select");
    const severitySelect = document.getElementById("severity-select");

    if (!form || !input) return;

    function syncChipsFromInput() {
      if (!chipsContainer) return;
      const currentTokens = new Set(
        parseSymptomList(input.value).map((s) => s.toLowerCase())
      );
      chipsContainer.querySelectorAll(".symptom-chip").forEach((chip) => {
        const sym = (chip.dataset.symptom || "").toLowerCase();
        const active = currentTokens.has(sym);
        chip.classList.toggle("selected", active);
        chip.setAttribute("aria-pressed", active ? "true" : "false");
        chip.textContent = (active ? "✓ " : "+ ") + chip.dataset.symptom;
      });
    }

    if (chipsContainer) {
      chipsContainer.addEventListener("click", (event) => {
        const btn = event.target.closest(".symptom-chip");
        if (!btn) return;
        const sym = btn.dataset.symptom;
        if (!sym) return;

        const items = parseSymptomList(input.value);
        const lowerSet = items.map((s) => s.toLowerCase());
        const existingIdx = lowerSet.indexOf(sym.toLowerCase());

        if (existingIdx >= 0) {
          items.splice(existingIdx, 1);
        } else {
          items.push(sym);
        }
        input.value = items.join(", ");
        clearError();
        syncChipsFromInput();
      });
    }

    input.addEventListener("input", () => {
      if (input.value.trim()) {
        clearError();
      }
      syncChipsFromInput();
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        input.value = "";
        if (durationSelect) durationSelect.value = "";
        if (severitySelect) severitySelect.value = "";
        clearError();
        syncChipsFromInput();
        input.focus();
      });
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearError();

      const rawSymptoms = input.value.trim();
      if (!rawSymptoms) {
        showError(EMPTY_ERROR);
        input.focus();
        return;
      }

      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Analyzing...";
      }

      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            symptoms: rawSymptoms,
            duration: durationSelect ? durationSelect.value || null : null,
            severity: severitySelect ? severitySelect.value || null : null,
          }),
        });

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          const message = data.error || data.detail || UNAVAILABLE_ERROR;
          showError(message);
          return;
        }

        if (!data.prediction_id || !Array.isArray(data.predictions) || data.predictions.length < 3) {
          showError(UNAVAILABLE_ERROR);
          return;
        }

        window.location.href = "/results?id=" + encodeURIComponent(data.prediction_id);
      } catch (_err) {
        showError(UNAVAILABLE_ERROR);
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Analyze Symptoms";
        }
      }
    });

    syncChipsFromInput();
  }

  function initResultsActions() {
    const saveBtn = document.getElementById("save-results-btn");
    const noteInput = document.getElementById("patient-note-input");
    const feedback = document.getElementById("save-feedback");
    const feedbackText = document.getElementById("save-feedback-text");
    const printBtn = document.getElementById("print-report-btn");
    const navCount = document.getElementById("nav-saved-count");

    if (printBtn) {
      printBtn.addEventListener("click", () => window.print());
    }

    if (!saveBtn) return;

    saveBtn.addEventListener("click", async () => {
      const predictionId = saveBtn.dataset.predictionId;
      if (!predictionId) return;

      saveBtn.disabled = true;
      const originalText = saveBtn.textContent;
      saveBtn.textContent = "Saving...";

      try {
        const response = await fetch("/api/saved", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prediction_id: predictionId,
            patient_note: noteInput ? noteInput.value : "",
          }),
        });

        if (!response.ok) {
          throw new Error("Save failed");
        }

        if (feedback && feedbackText) {
          feedbackText.innerHTML =
            'Results saved to your assessment history. <a href="/saved">View Saved Results &rarr;</a>';
          feedback.classList.remove("hidden");
        }

        const listResp = await fetch("/api/saved").catch(() => null);
        if (listResp && listResp.ok && navCount) {
          const listData = await listResp.json();
          navCount.textContent = String(listData.count || 0);
        }

        saveBtn.textContent = "Update Saved Results";
      } catch (_err) {
        saveBtn.textContent = originalText;
        alert("Could not save results right now. Please try again.");
      } finally {
        saveBtn.disabled = false;
      }
    });
  }

  function initSavedList() {
    const savedList = document.getElementById("saved-list");
    const navCount = document.getElementById("nav-saved-count");
    if (!savedList) return;

    savedList.addEventListener("click", async (event) => {
      const btn = event.target.closest(".delete-saved-btn");
      if (!btn) return;
      const savedId = btn.dataset.savedId;
      if (!savedId) return;

      btn.disabled = true;
      try {
        const response = await fetch("/api/saved/" + encodeURIComponent(savedId), {
          method: "DELETE",
        });
        if (!response.ok) throw new Error("Delete failed");

        const card = btn.closest(".saved-item");
        if (card) card.remove();

        const remaining = savedList.querySelectorAll(".saved-item").length;
        if (navCount) navCount.textContent = String(remaining);

        if (remaining === 0) {
          window.location.reload();
        }
      } catch (_err) {
        btn.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSymptomForm();
    initResultsActions();
    initSavedList();
  });
})();
