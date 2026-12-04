/**
 * HealthTrack AI client-side interactivity and input validation gates:
 * - Symptom chip picker synchronized with free-text input
 * - Client-side validation gates for symptoms, patient name, age, email, and notes
 * - API prediction submission, save results, and database table row management
 */

(function () {
  "use strict";

  const EMPTY_ERROR = "Please enter at least one symptom";
  const UNAVAILABLE_ERROR = "Unable to predict conditions at this time";
  const HTML_TAG_RE = /<[^>]+>/;
  const HAS_ALPHA_RE = /[A-Za-z]/;
  const NAME_RE = /^[A-Za-z][A-Za-z\s'.-]{1,119}$/;
  const EMAIL_RE = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/;
  const INTEGER_RE = /^-?\d+$/;

  function parseSymptomList(text) {
    return text
      .split(/[,\n;]+/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function clearInvalidHighlights(elements) {
    elements.forEach((el) => {
      if (el) el.classList.remove("input-invalid");
    });
  }

  function markInvalid(el) {
    if (el) {
      el.classList.add("input-invalid");
      el.focus();
    }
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

  function validateFormInputs({ input, nameInput, ageInput, emailInput }) {
    const rawSymptoms = input.value.replace(/\s+/g, " ").trim();
    if (!rawSymptoms) {
      return { field: input, message: EMPTY_ERROR };
    }
    if (HTML_TAG_RE.test(rawSymptoms)) {
      return { field: input, message: "Symptoms input cannot contain HTML tags." };
    }
    if (rawSymptoms.length > 1000) {
      return { field: input, message: "Symptoms description must be 1000 characters or fewer." };
    }
    if (!HAS_ALPHA_RE.test(rawSymptoms)) {
      return {
        field: input,
        message: "Please enter valid symptom descriptions using letters (e.g., fever, cough).",
      };
    }

    const rawName = nameInput ? nameInput.value.replace(/\s+/g, " ").trim() : "";
    if (rawName && (HTML_TAG_RE.test(rawName) || !NAME_RE.test(rawName))) {
      return {
        field: nameInput,
        message:
          "Please enter a valid name (2-120 characters using letters, spaces, hyphens, or apostrophes).",
      };
    }

    const rawAge = ageInput ? ageInput.value.trim() : "";
    let parsedAge = null;
    if (rawAge !== "") {
      if (!INTEGER_RE.test(rawAge)) {
        return { field: ageInput, message: "Please enter a valid age between 0 and 120." };
      }
      parsedAge = Number(rawAge);
      if (parsedAge < 0 || parsedAge > 120) {
        return { field: ageInput, message: "Please enter a valid age between 0 and 120." };
      }
    }

    const rawEmail = emailInput ? emailInput.value.trim() : "";
    if (rawEmail && (rawEmail.length > 160 || !EMAIL_RE.test(rawEmail))) {
      return { field: emailInput, message: "Please enter a valid email address." };
    }

    return {
      valid: true,
      payload: {
        symptoms: rawSymptoms,
        patient_name: rawName || null,
        patient_age: parsedAge,
        patient_email: rawEmail || null,
      },
    };
  }

  function initSymptomForm() {
    const form = document.getElementById("symptom-form");
    const input = document.getElementById("symptoms-input");
    const chipsContainer = document.getElementById("symptom-chips");
    const clearBtn = document.getElementById("clear-btn");
    const submitBtn = document.getElementById("submit-btn");
    const durationSelect = document.getElementById("duration-select");
    const severitySelect = document.getElementById("severity-select");
    const nameInput = document.getElementById("patient-name-input");
    const ageInput = document.getElementById("patient-age-input");
    const emailInput = document.getElementById("patient-email-input");

    if (!form || !input) return;

    const trackedFields = [input, nameInput, ageInput, emailInput, durationSelect, severitySelect];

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
        clearInvalidHighlights([input]);
        syncChipsFromInput();
      });
    }

    trackedFields.forEach((field) => {
      if (!field) return;
      field.addEventListener("input", () => {
        field.classList.remove("input-invalid");
        clearError();
        if (field === input) {
          syncChipsFromInput();
        }
      });
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        input.value = "";
        if (nameInput) nameInput.value = "";
        if (ageInput) ageInput.value = "";
        if (emailInput) emailInput.value = "";
        if (durationSelect) durationSelect.value = "";
        if (severitySelect) severitySelect.value = "";
        clearError();
        clearInvalidHighlights(trackedFields);
        syncChipsFromInput();
        input.focus();
      });
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearError();
      clearInvalidHighlights(trackedFields);

      const check = validateFormInputs({ input, nameInput, ageInput, emailInput });
      if (!check.valid) {
        showError(check.message);
        markInvalid(check.field);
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
            ...check.payload,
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
    const saveError = document.getElementById("save-error-feedback");
    const saveErrorText = document.getElementById("save-error-text");
    const printBtn = document.getElementById("print-report-btn");
    const navCount = document.getElementById("nav-saved-count");

    if (printBtn) {
      printBtn.addEventListener("click", () => window.print());
    }

    if (!saveBtn) return;

    function showSaveError(message) {
      if (saveError && saveErrorText) {
        saveErrorText.textContent = message;
        saveError.classList.remove("hidden");
      }
    }

    function clearSaveError() {
      if (saveError && saveErrorText) {
        saveErrorText.textContent = "";
        saveError.classList.add("hidden");
      }
      if (noteInput) noteInput.classList.remove("input-invalid");
    }

    if (noteInput) {
      noteInput.addEventListener("input", clearSaveError);
    }

    saveBtn.addEventListener("click", async () => {
      clearSaveError();
      const predictionId = saveBtn.dataset.predictionId;
      if (!predictionId) return;

      const noteValue = noteInput ? noteInput.value.trim() : "";
      if (HTML_TAG_RE.test(noteValue)) {
        showSaveError("Patient notes cannot contain HTML tags.");
        markInvalid(noteInput);
        return;
      }
      if (noteValue.length > 1000) {
        showSaveError("Patient notes must be 1000 characters or fewer.");
        markInvalid(noteInput);
        return;
      }

      saveBtn.disabled = true;
      const originalText = saveBtn.textContent;
      saveBtn.textContent = "Saving...";

      try {
        const response = await fetch("/api/saved", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prediction_id: predictionId,
            patient_note: noteValue,
          }),
        });

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(data.error || data.detail || "Could not save results right now.");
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
      } catch (err) {
        saveBtn.textContent = originalText;
        showSaveError(err.message || "Could not save results right now. Please try again.");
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

  function initDatabaseTable() {
    const table = document.getElementById("user-records-table");
    const navTotal = document.getElementById("nav-total-count");
    const dbTotal = document.getElementById("db-total-count");
    if (!table) return;

    table.addEventListener("click", async (event) => {
      const btn = event.target.closest(".delete-record-btn");
      if (!btn) return;
      const recordId = btn.dataset.recordId;
      if (!recordId) return;

      btn.disabled = true;
      try {
        const response = await fetch("/api/records/" + encodeURIComponent(recordId), {
          method: "DELETE",
        });
        if (!response.ok) throw new Error("Delete failed");

        const row = btn.closest("tr");
        if (row) row.remove();

        const remaining = table.querySelectorAll("tbody tr").length;
        if (navTotal) navTotal.textContent = String(remaining);
        if (dbTotal) dbTotal.textContent = String(remaining);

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
    initDatabaseTable();
  });
})();
