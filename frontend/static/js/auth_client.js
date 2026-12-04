const ACCESS_TOKEN_KEY = "healthtrack_access_token";
const REFRESH_TOKEN_KEY = "healthtrack_refresh_token";

export function getAccessToken() {
  try {
    return localStorage.getItem(ACCESS_TOKEN_KEY) || "";
  } catch (_err) {
    return "";
  }
}

export function getRefreshToken() {
  try {
    return localStorage.getItem(REFRESH_TOKEN_KEY) || "";
  } catch (_err) {
    return "";
  }
}

export function setAuthTokens(accessToken, refreshToken) {
  try {
    if (accessToken) localStorage.setItem(ACCESS_TOKEN_KEY, accessToken);
    if (refreshToken) localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken);
  } catch (_err) {
    // Ignore storage errors in restricted contexts.
  }
}

export function clearAuthTokens() {
  try {
    localStorage.removeItem(ACCESS_TOKEN_KEY);
    localStorage.removeItem(REFRESH_TOKEN_KEY);
  } catch (_err) {
    // Ignore storage errors in restricted contexts.
  }
}

async function tryRefreshAccessToken() {
  const refreshToken = getRefreshToken();
  if (!refreshToken) return "";

  const resp = await fetch("/api/auth/refresh", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: refreshToken }),
  });
  if (!resp.ok) {
    clearAuthTokens();
    return "";
  }
  const data = await resp.json().catch(() => ({}));
  if (data.access_token) {
    setAuthTokens(data.access_token, data.refresh_token || refreshToken);
    return data.access_token;
  }
  return "";
}

export async function authFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getAccessToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", "Bearer " + token);
  }

  let response = await fetch(url, {
    ...options,
    credentials: "same-origin",
    headers,
  });

  if (response.status === 401) {
    const newToken = await tryRefreshAccessToken();
    if (newToken) {
      headers.set("Authorization", "Bearer " + newToken);
      response = await fetch(url, {
        ...options,
        credentials: "same-origin",
        headers,
      });
    } else if (typeof window !== "undefined" && !window.location.pathname.startsWith("/login")) {
      window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname + window.location.search);
    }
  }

  return response;
}
