import { z } from "/static/vendor/zod/index.js";

const NAME_RE = /^[A-Za-z][A-Za-z\s'.-]{1,119}$/;

export const loginSchema = z.object({
  email: z
    .string()
    .trim()
    .min(1, "Email is required.")
    .max(160, "Email must be 160 characters or fewer.")
    .email("Please enter a valid email address."),
  password: z
    .string()
    .min(8, "Password must be at least 8 characters.")
    .max(72, "Password must be 72 characters or fewer."),
});

export const registerSchema = z
  .object({
    full_name: z
      .string()
      .trim()
      .min(2, "Full name must be at least 2 characters.")
      .max(120, "Full name must be 120 characters or fewer.")
      .regex(NAME_RE, "Name may only contain letters, spaces, hyphens, or apostrophes."),
    email: z
      .string()
      .trim()
      .min(1, "Email is required.")
      .max(160, "Email must be 160 characters or fewer.")
      .email("Please enter a valid email address."),
    password: z
      .string()
      .min(8, "Password must be at least 8 characters.")
      .max(72, "Password must be 72 characters or fewer.")
      .regex(/[A-Z]/, "Password must include at least one uppercase letter.")
      .regex(/[a-z]/, "Password must include at least one lowercase letter.")
      .regex(/[0-9]/, "Password must include at least one number."),
    confirm_password: z.string().min(1, "Please confirm your password."),
  })
  .refine((data) => data.password === data.confirm_password, {
    path: ["confirm_password"],
    message: "Passwords do not match.",
  });

function setBanner(type, message) {
  const errBanner = document.getElementById("auth-error-banner");
  const errText = document.getElementById("auth-error-text");
  const okBanner = document.getElementById("auth-success-banner");
  const okText = document.getElementById("auth-success-text");

  if (errBanner) errBanner.classList.add("hidden");
  if (okBanner) okBanner.classList.add("hidden");

  if (type === "error" && errBanner && errText) {
    errText.textContent = message;
    errBanner.classList.remove("hidden");
  } else if (type === "success" && okBanner && okText) {
    okText.textContent = message;
    okBanner.classList.remove("hidden");
  }
}

function clearFieldErrors(fieldPairs) {
  fieldPairs.forEach(([inputEl, errorEl]) => {
    if (inputEl) inputEl.classList.remove("input-invalid");
    if (errorEl) {
      errorEl.textContent = "";
      errorEl.classList.add("hidden");
    }
  });
}

function applyZodIssues(issues, fieldMap) {
  let firstInvalid = null;
  issues.forEach((issue) => {
    const key = String(issue.path[0] || "");
    const pair = fieldMap[key];
    if (!pair) return;
    const [inputEl, errorEl] = pair;
    if (inputEl) {
      inputEl.classList.add("input-invalid");
      if (!firstInvalid) firstInvalid = inputEl;
    }
    if (errorEl && errorEl.classList.contains("hidden")) {
      errorEl.textContent = issue.message;
      errorEl.classList.remove("hidden");
    }
  });
  if (firstInvalid) firstInvalid.focus();
}

function initAuthPage() {
  const tabLogin = document.getElementById("tab-login");
  const tabRegister = document.getElementById("tab-register");
  const loginForm = document.getElementById("panel-login");
  const registerForm = document.getElementById("panel-register");
  if (!loginForm || !registerForm) return;

  const loginFields = {
    email: [document.getElementById("login-email"), document.getElementById("login-email-error")],
    password: [
      document.getElementById("login-password"),
      document.getElementById("login-password-error"),
    ],
  };

  const registerFields = {
    full_name: [
      document.getElementById("register-name"),
      document.getElementById("register-name-error"),
    ],
    email: [
      document.getElementById("register-email"),
      document.getElementById("register-email-error"),
    ],
    password: [
      document.getElementById("register-password"),
      document.getElementById("register-password-error"),
    ],
    confirm_password: [
      document.getElementById("register-confirm"),
      document.getElementById("register-confirm-error"),
    ],
  };

  function switchTab(mode) {
    const isLogin = mode === "login";
    if (tabLogin) {
      tabLogin.classList.toggle("active", isLogin);
      tabLogin.setAttribute("aria-selected", isLogin ? "true" : "false");
    }
    if (tabRegister) {
      tabRegister.classList.toggle("active", !isLogin);
      tabRegister.setAttribute("aria-selected", !isLogin ? "true" : "false");
    }
    loginForm.classList.toggle("hidden", !isLogin);
    registerForm.classList.toggle("hidden", isLogin);
    setBanner("none", "");
    clearFieldErrors(Object.values(loginFields));
    clearFieldErrors(Object.values(registerFields));
  }

  if (tabLogin) tabLogin.addEventListener("click", () => switchTab("login"));
  if (tabRegister) tabRegister.addEventListener("click", () => switchTab("register"));

  Object.values(loginFields)
    .concat(Object.values(registerFields))
    .forEach(([inputEl, errorEl]) => {
      if (!inputEl) return;
      inputEl.addEventListener("input", () => {
        inputEl.classList.remove("input-invalid");
        if (errorEl) {
          errorEl.textContent = "";
          errorEl.classList.add("hidden");
        }
        setBanner("none", "");
      });
    });

  loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    setBanner("none", "");
    clearFieldErrors(Object.values(loginFields));

    const payload = {
      email: loginFields.email[0] ? loginFields.email[0].value : "",
      password: loginFields.password[0] ? loginFields.password[0].value : "",
    };

    const parsed = loginSchema.safeParse(payload);
    if (!parsed.success) {
      applyZodIssues(parsed.error.issues, loginFields);
      setBanner("error", parsed.error.issues[0]?.message || "Please check your login details.");
      return;
    }

    const submitBtn = document.getElementById("login-submit-btn");
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Signing in...";
    }

    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed.data),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setBanner("error", data.error || data.detail || "Sign in failed.");
        return;
      }

      try {
        sessionStorage.setItem("healthtrack_access_token", data.access_token || "");
      } catch (_err) {
        // Ignore storage errors in restricted contexts.
      }
      setBanner("success", "Signed in successfully. Redirecting...");
      setTimeout(() => {
        window.location.href = "/";
      }, 400);
    } catch (_err) {
      setBanner("error", "Unable to reach authentication service right now.");
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Sign In";
      }
    }
  });

  registerForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    setBanner("none", "");
    clearFieldErrors(Object.values(registerFields));

    const payload = {
      full_name: registerFields.full_name[0] ? registerFields.full_name[0].value : "",
      email: registerFields.email[0] ? registerFields.email[0].value : "",
      password: registerFields.password[0] ? registerFields.password[0].value : "",
      confirm_password: registerFields.confirm_password[0]
        ? registerFields.confirm_password[0].value
        : "",
    };

    const parsed = registerSchema.safeParse(payload);
    if (!parsed.success) {
      applyZodIssues(parsed.error.issues, registerFields);
      setBanner("error", parsed.error.issues[0]?.message || "Please check your registration details.");
      return;
    }

    const submitBtn = document.getElementById("register-submit-btn");
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Creating account...";
    }

    try {
      const response = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: parsed.data.full_name,
          email: parsed.data.email,
          password: parsed.data.password,
        }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setBanner("error", data.error || data.detail || "Registration failed.");
        return;
      }

      try {
        sessionStorage.setItem("healthtrack_access_token", data.access_token || "");
      } catch (_err) {
        // Ignore storage errors in restricted contexts.
      }
      setBanner("success", "Account created and signed in. Redirecting...");
      setTimeout(() => {
        window.location.href = "/";
      }, 400);
    } catch (_err) {
      setBanner("error", "Unable to reach authentication service right now.");
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Create Account";
      }
    }
  });
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", initAuthPage);
}
