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

  function escapeXml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderTrackerCharts(series) {
    const wellnessEl = document.getElementById("wellness-chart-container");
    const activityEl = document.getElementById("activity-chart-container");
    if (!wellnessEl || !activityEl || !Array.isArray(series) || series.length === 0) {
      return;
    }

    const w = 360;
    const h = 145;
    const padX = 28;
    const padY = 18;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const n = series.length;

    const points = series.map((item, i) => {
      const x = n === 1 ? padX + plotW / 2 : padX + (i / (n - 1)) * plotW;
      const y = padY + plotH - (Math.max(0, Math.min(100, item.wellness_score)) / 100) * plotH;
      return { x, y, item };
    });

    const polyline = points.map((p) => p.x.toFixed(1) + "," + p.y.toFixed(1)).join(" ");
    const dots = points
      .map(
        (p) =>
          '<circle cx="' +
          p.x.toFixed(1) +
          '" cy="' +
          p.y.toFixed(1) +
          '" r="4.5" fill="#0d9488"><title>' +
          escapeXml(p.item.entry_date) +
          ": Wellness " +
          p.item.wellness_score +
          "/100 (" +
          escapeXml(p.item.top_condition) +
          ")</title></circle>"
      )
      .join("");
    const labels = points
      .filter((_, i) => n <= 6 || i === 0 || i === n - 1 || i % Math.ceil(n / 4) === 0)
      .map(
        (p) =>
          '<text x="' +
          p.x.toFixed(1) +
          '" y="' +
          (h - 2) +
          '" font-size="9" fill="#475569" text-anchor="middle">' +
          p.item.entry_date.slice(5) +
          "</text>"
      )
      .join("");

    wellnessEl.innerHTML =
      '<svg class="chart-svg" viewBox="0 0 ' +
      w +
      " " +
      h +
      '" role="img" aria-label="Wellness score progress chart">' +
      '<line x1="' +
      padX +
      '" y1="' +
      (padY + plotH) +
      '" x2="' +
      (w - padX) +
      '" y2="' +
      (padY + plotH) +
      '" stroke="#cbd5e1" />' +
      (n > 1
        ? '<polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="' + polyline + '" />'
        : "") +
      dots +
      labels +
      "</svg>";

    const maxAct = Math.max(60, ...series.map((s) => s.activity_minutes));
    const barSlot = plotW / n;
    const barW = Math.min(28, Math.max(8, barSlot * 0.55));
    const bars = series
      .map((item, i) => {
        const cx = padX + barSlot * i + barSlot / 2;
        const barH = (item.activity_minutes / maxAct) * plotH;
        const bx = cx - barW / 2;
        const by = padY + plotH - barH;
        const symDotY = padY + plotH - Math.min(1, item.symptom_count / 6) * plotH;
        return (
          '<rect x="' +
          bx.toFixed(1) +
          '" y="' +
          by.toFixed(1) +
          '" width="' +
          barW.toFixed(1) +
          '" height="' +
          barH.toFixed(1) +
          '" rx="3" fill="#99f6e4" stroke="#0d9488" stroke-width="1"><title>' +
          item.entry_date +
          ": " +
          item.activity_minutes +
          " min activity, " +
          item.symptom_count +
          " symptom(s)</title></rect>" +
          '<circle cx="' +
          cx.toFixed(1) +
          '" cy="' +
          symDotY.toFixed(1) +
          '" r="4" fill="#b91c1c"><title>' +
          item.symptom_count +
          " symptom(s)</title></circle>"
        );
      })
      .join("");

    const barLabels = series
      .map((item, i) => {
        if (!(n <= 6 || i === 0 || i === n - 1 || i % Math.ceil(n / 4) === 0)) return "";
        const cx = padX + barSlot * i + barSlot / 2;
        return (
          '<text x="' +
          cx.toFixed(1) +
          '" y="' +
          (h - 2) +
          '" font-size="9" fill="#475569" text-anchor="middle">' +
          escapeXml(item.entry_date.slice(5)) +
          "</text>"
        );
      })
      .join("");

    activityEl.innerHTML =
      '<svg class="chart-svg" viewBox="0 0 ' +
      w +
      " " +
      h +
      '" role="img" aria-label="Activity minutes and symptom count chart">' +
      '<line x1="' +
      padX +
      '" y1="' +
      (padY + plotH) +
      '" x2="' +
      (w - padX) +
      '" y2="' +
      (padY + plotH) +
      '" stroke="#cbd5e1" />' +
      bars +
      barLabels +
      "</svg>";
  }

  function initTrackerPage() {
    const form = document.getElementById("tracker-form");
    const seriesScript = document.getElementById("tracker-series-data");
    if (seriesScript) {
      try {
        renderTrackerCharts(JSON.parse(seriesScript.textContent || "[]"));
      } catch (_err) {
        renderTrackerCharts([]);
      }
    }

    const feedAllBtn = document.getElementById("feed-all-btn");
    const feedBanner = document.getElementById("feed-status-banner");
    const feedText = document.getElementById("feed-status-text");
    if (feedAllBtn) {
      feedAllBtn.addEventListener("click", async () => {
        feedAllBtn.disabled = true;
        feedAllBtn.textContent = "Feeding Model...";
        try {
          const response = await fetch("/api/tracker/feed-all", { method: "POST" });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) {
            throw new Error(data.error || data.detail || UNAVAILABLE_ERROR);
          }
          if (feedBanner && feedText) {
            feedBanner.classList.remove("alert-error");
            feedBanner.classList.add("alert-success");
            feedText.textContent =
              "Evaluated " + data.evaluated_logs + " daily log(s) with the ML model.";
            feedBanner.classList.remove("hidden");
          }
          setTimeout(() => window.location.reload(), 600);
        } catch (err) {
          if (feedBanner && feedText) {
            feedBanner.classList.remove("alert-success");
            feedBanner.classList.add("alert-error");
            feedText.textContent = err.message || UNAVAILABLE_ERROR;
            feedBanner.classList.remove("hidden");
          }
        } finally {
          feedAllBtn.disabled = false;
          feedAllBtn.textContent = "Feed All Logs to Model";
        }
      });
    }

    const dailyTable = document.getElementById("daily-logs-table");
    if (dailyTable) {
      dailyTable.addEventListener("click", async (event) => {
        const btn = event.target.closest(".delete-daily-btn");
        if (!btn) return;
        const logId = btn.dataset.logId;
        if (!logId) return;
        btn.disabled = true;
        try {
          const response = await fetch("/api/tracker/" + encodeURIComponent(logId), {
            method: "DELETE",
          });
          if (!response.ok) throw new Error("Delete failed");
          window.location.reload();
        } catch (_err) {
          btn.disabled = false;
        }
      });
    }

    if (!form) return;

    const dateInput = document.getElementById("tracker-date-input");
    const nameInput = document.getElementById("tracker-name-input");
    const dietSelect = document.getElementById("tracker-diet-select");
    const waterInput = document.getElementById("tracker-water-input");
    const mealsInput = document.getElementById("tracker-meals-input");
    const actLevelSelect = document.getElementById("tracker-activity-level");
    const actMinInput = document.getElementById("tracker-activity-minutes");
    const sleepInput = document.getElementById("tracker-sleep-hours");
    const actTypeInput = document.getElementById("tracker-activity-type");
    const noSymCheck = document.getElementById("tracker-no-symptoms");
    const symGroup = document.getElementById("tracker-symptoms-group");
    const symInput = document.getElementById("tracker-symptoms-input");
    const symChips = document.getElementById("tracker-symptom-chips");
    const submitBtn = document.getElementById("tracker-submit-btn");
    const clearBtn = document.getElementById("tracker-clear-btn");
    const errBanner = document.getElementById("tracker-error-banner");
    const errText = document.getElementById("tracker-error-text");
    const okBanner = document.getElementById("tracker-success-banner");
    const okText = document.getElementById("tracker-success-text");

    const trackedFields = [
      dateInput,
      nameInput,
      dietSelect,
      waterInput,
      mealsInput,
      actLevelSelect,
      actMinInput,
      sleepInput,
      actTypeInput,
      symInput,
    ];

    function showTrackerErr(msg, el) {
      if (errBanner && errText) {
        errText.textContent = msg;
        errBanner.classList.remove("hidden");
      }
      if (okBanner) okBanner.classList.add("hidden");
      markInvalid(el);
    }

    function clearTrackerErr() {
      if (errBanner && errText) {
        errText.textContent = "";
        errBanner.classList.add("hidden");
      }
      clearInvalidHighlights(trackedFields);
    }

    function syncTrackerChips() {
      if (!symChips || !symInput) return;
      const current = new Set(parseSymptomList(symInput.value).map((s) => s.toLowerCase()));
      symChips.querySelectorAll(".symptom-chip").forEach((chip) => {
        const sym = (chip.dataset.symptom || "").toLowerCase();
        const active = current.has(sym);
        chip.classList.toggle("selected", active);
        chip.setAttribute("aria-pressed", active ? "true" : "false");
        chip.textContent = (active ? "✓ " : "+ ") + chip.dataset.symptom;
      });
    }

    if (noSymCheck && symGroup && symInput) {
      noSymCheck.addEventListener("change", () => {
        const checked = noSymCheck.checked;
        symGroup.style.opacity = checked ? "0.5" : "1";
        symInput.disabled = checked;
        if (checked) {
          clearTrackerErr();
        }
      });
    }

    if (symChips && symInput) {
      symChips.addEventListener("click", (event) => {
        if (noSymCheck && noSymCheck.checked) return;
        const btn = event.target.closest(".symptom-chip");
        if (!btn) return;
        const sym = btn.dataset.symptom;
        const items = parseSymptomList(symInput.value);
        const idx = items.map((s) => s.toLowerCase()).indexOf(sym.toLowerCase());
        if (idx >= 0) items.splice(idx, 1);
        else items.push(sym);
        symInput.value = items.join(", ");
        clearTrackerErr();
        syncTrackerChips();
      });
    }

    trackedFields.forEach((field) => {
      if (!field) return;
      field.addEventListener("input", () => {
        clearTrackerErr();
        if (field === symInput) syncTrackerChips();
      });
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (dietSelect) dietSelect.value = "";
        if (waterInput) waterInput.value = "8";
        if (mealsInput) mealsInput.value = "";
        if (actLevelSelect) actLevelSelect.value = "";
        if (actMinInput) actMinInput.value = "30";
        if (sleepInput) sleepInput.value = "";
        if (actTypeInput) actTypeInput.value = "";
        if (noSymCheck) noSymCheck.checked = false;
        if (symGroup) symGroup.style.opacity = "1";
        if (symInput) {
          symInput.disabled = false;
          symInput.value = "";
        }
        clearTrackerErr();
        syncTrackerChips();
      });
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearTrackerErr();

      const entryDate = dateInput ? dateInput.value.trim() : "";
      if (!entryDate) {
        showTrackerErr("Please enter a valid date (YYYY-MM-DD).", dateInput);
        return;
      }

      const rawName = nameInput ? nameInput.value.replace(/\s+/g, " ").trim() : "";
      if (rawName && (HTML_TAG_RE.test(rawName) || !NAME_RE.test(rawName))) {
        showTrackerErr(
          "Please enter a valid name (2-120 characters using letters, spaces, hyphens, or apostrophes).",
          nameInput
        );
        return;
      }

      const dietQuality = dietSelect ? dietSelect.value : "";
      if (!dietQuality) {
        showTrackerErr("Please select a valid daily diet quality.", dietSelect);
        return;
      }

      const rawWater = waterInput ? waterInput.value.trim() : "";
      if (!INTEGER_RE.test(rawWater) || Number(rawWater) < 0 || Number(rawWater) > 30) {
        showTrackerErr("Please enter a valid water glasses (0-30).", waterInput);
        return;
      }

      const mealsSummary = mealsInput ? mealsInput.value.replace(/\s+/g, " ").trim() : "";
      if (!mealsSummary) {
        showTrackerErr("Please enter your daily food habits summary.", mealsInput);
        return;
      }
      if (HTML_TAG_RE.test(mealsSummary) || !HAS_ALPHA_RE.test(mealsSummary)) {
        showTrackerErr("Please describe your daily food habits using letters.", mealsInput);
        return;
      }

      const activityLevel = actLevelSelect ? actLevelSelect.value : "";
      if (!activityLevel) {
        showTrackerErr("Please select a valid physical activity level.", actLevelSelect);
        return;
      }

      const rawActMin = actMinInput ? actMinInput.value.trim() : "";
      if (!INTEGER_RE.test(rawActMin) || Number(rawActMin) < 0 || Number(rawActMin) > 600) {
        showTrackerErr("Please enter a valid activity minutes (0-600).", actMinInput);
        return;
      }

      const rawSleep = sleepInput ? sleepInput.value.trim() : "";
      let parsedSleep = null;
      if (rawSleep !== "") {
        parsedSleep = Number(rawSleep);
        if (Number.isNaN(parsedSleep) || parsedSleep < 0 || parsedSleep > 24) {
          showTrackerErr("Please enter valid sleep hours between 0 and 24.", sleepInput);
          return;
        }
      }

      const noSym = Boolean(noSymCheck && noSymCheck.checked);
      const rawSym = symInput ? symInput.value.replace(/\s+/g, " ").trim() : "";
      if (!noSym) {
        if (!rawSym) {
          showTrackerErr(EMPTY_ERROR, symInput);
          return;
        }
        if (HTML_TAG_RE.test(rawSym) || !HAS_ALPHA_RE.test(rawSym)) {
          showTrackerErr(
            "Please enter valid symptom descriptions using letters (e.g., fever, cough).",
            symInput
          );
          return;
        }
      }

      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Feeding Model...";
      }

      try {
        const response = await fetch("/api/tracker", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            entry_date: entryDate,
            patient_name: rawName || null,
            diet_quality: dietQuality,
            meals_summary: mealsSummary,
            water_glasses: Number(rawWater),
            activity_level: activityLevel,
            activity_minutes: Number(rawActMin),
            activity_type: actTypeInput ? actTypeInput.value.trim() : "",
            sleep_hours: parsedSleep,
            no_symptoms: noSym,
            symptoms: noSym ? "" : rawSym,
          }),
        });

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          showTrackerErr(data.error || data.detail || UNAVAILABLE_ERROR, null);
          return;
        }

        if (okBanner && okText) {
          okText.textContent =
            "Logged " +
            data.entry_date +
            ": Wellness Score " +
            data.wellness_score +
            "/100 | Model Prediction: " +
            data.top_condition +
            " (" +
            data.top_confidence +
            "%).";
          okBanner.classList.remove("hidden");
        }
        setTimeout(() => window.location.reload(), 650);
      } catch (_err) {
        showTrackerErr(UNAVAILABLE_ERROR, null);
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Log Day & Feed to Model";
        }
      }
    });
  }

  function initLogoutButton() {
    const logoutBtn = document.getElementById("logout-btn");
    if (!logoutBtn) return;

    logoutBtn.addEventListener("click", async () => {
      logoutBtn.disabled = true;
      try {
        await fetch("/api/auth/logout", { method: "POST" });
      } finally {
        try {
          sessionStorage.removeItem("healthtrack_access_token");
        } catch (_err) {
          // Ignore storage errors in restricted contexts.
        }
        window.location.href = "/login";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSymptomForm();
    initResultsActions();
    initSavedList();
    initDatabaseTable();
    initTrackerPage();
    initLogoutButton();
  });
})();
