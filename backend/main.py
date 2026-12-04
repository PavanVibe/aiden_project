from __future__ import annotations

from datetime import date
import logging
import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.auth import ACCESS_TOKEN_TTL_SECONDS, AuthenticationError
from backend.rate_limiter import RateLimitResult, SlidingWindowRateLimiter
from backend.schemas import (
    AuthTokenResponse,
    DailyLogRequest,
    DailyLogResponse,
    LoginRequest,
    PredictRequest,
    PredictResponse,
    RefreshTokenRequest,
    RegisterRequest,
    SaveResultRequest,
    SavedResultRecord,
    UserPublic,
)
from backend.services import (
    MEDICAL_DISCLAIMER,
    PREDICTION_ERROR,
    SymptomService,
    UserConflictError,
)
from backend.validators import (
    VALID_ACTIVITY_LEVELS,
    VALID_DIET_QUALITIES,
    InputValidationError,
)
from ml.model import PredictionUnavailableError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"


AUTH_COOKIE_NAME = "healthtrack_token"


DEFAULT_PAGE_SIZE = 10


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _safe_next_path(raw_next: str) -> str:
    candidate = (raw_next or "").strip()
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return "/"


def _paginate_meta(items: list, total: int, limit: int, offset: int) -> dict:
    next_offset = offset + len(items)
    return {
        "items": items,
        "count": len(items),
        "total": total,
        "has_more": next_offset < total,
        "next_offset": next_offset,
    }


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _extract_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.cookies.get(AUTH_COOKIE_NAME, "").strip()


def _rate_limit_headers(res: RateLimitResult) -> dict[str, str]:
    headers = {
        "X-RateLimit-Limit": str(res.limit),
        "X-RateLimit-Remaining": str(res.remaining),
        "X-RateLimit-Reset": str(res.reset_after),
    }
    if not res.allowed:
        headers["Retry-After"] = str(res.retry_after)
    return headers


def create_app(
    service: Optional[SymptomService] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    require_auth: Optional[bool] = None,
) -> FastAPI:
    app = FastAPI(
        title="HealthTrack AI",
        description="Patient-friendly symptom checker powered by a prototype Naive Bayes ML model and SQLite storage.",
        version="1.2.0",
    )

    auth_required = _env_flag("HEALTHTRACK_REQUIRE_AUTH", False) if require_auth is None else bool(require_auth)
    symptom_service = service or SymptomService()
    auth_limiter = rate_limiter or SlidingWindowRateLimiter(max_requests=5, window_seconds=60)
    app.state.require_auth = auth_required
    app.state.symptom_service = symptom_service
    app.state.auth_rate_limiter = auth_limiter

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        msg = first_err.get("msg", "Invalid request input.")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": msg, "detail": msg},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger(__name__).exception("Unhandled application error: %s", exc)
        msg = "An unexpected error occurred. Please try again."
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": msg, "detail": msg},
        )

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def _svc() -> SymptomService:
        return app.state.symptom_service

    def _limiter() -> SlidingWindowRateLimiter:
        return app.state.auth_rate_limiter

    def _current_user(request: Request) -> Optional[dict]:
        token = _extract_token(request)
        if not token:
            return None
        try:
            return _svc().authenticate_token(token)
        except AuthenticationError:
            return None

    def _resolve_api_user(request: Request) -> Optional[dict]:
        user = getattr(request.state, "current_user", None)
        if user is None:
            user = _current_user(request)
        if user is None and auth_required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return user

    _PUBLIC_API_PATHS = frozenset(
        {"/api/auth/login", "/api/auth/register", "/api/auth/refresh", "/api/health"}
    )

    @app.middleware("http")
    async def api_jwt_auth_middleware(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path not in _PUBLIC_API_PATHS:
            user = _current_user(request)
            if user is None and auth_required:
                msg = "Authentication required."
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"error": msg, "detail": msg},
                )
            request.state.current_user = user
        return await call_next(request)

    def _login_redirect(request: Request, code: int = status.HTTP_302_FOUND) -> RedirectResponse:
        target = request.url.path
        if request.url.query:
            target = f"{target}?{request.url.query}"
        return RedirectResponse(url=f"/login?next={quote(target, safe='/')}", status_code=code)

    def _nav_context(svc: SymptomService, request: Request, user: Optional[dict] = None) -> dict:
        active_user = user if user is not None else _current_user(request)
        uid = active_user["user_id"] if active_user else None
        stats = (
            svc.get_database_stats(user_id=uid)
            if (uid or not auth_required)
            else {
                "saved_records": 0,
                "total_records": 0,
                "daily_logs": 0,
            }
        )
        return {
            "saved_count": stats["saved_records"],
            "total_records": stats["total_records"],
            "daily_logs_count": stats["daily_logs"],
            "disclaimer": MEDICAL_DISCLAIMER,
            "current_user": active_user,
            "require_auth": auth_required,
        }

    @app.get("/login", response_class=HTMLResponse)
    async def login_page(request: Request, next: str = "/") -> HTMLResponse:
        svc = _svc()
        nav = _nav_context(svc, request)
        safe_next = _safe_next_path(next)
        if nav["current_user"] is not None:
            return RedirectResponse(url=safe_next, status_code=status.HTTP_302_FOUND)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={**nav, "next_url": safe_next},
        )

    @app.post("/api/auth/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
    async def api_auth_register(request: Request, payload: RegisterRequest) -> JSONResponse:
        rl = _limiter().check(f"{_client_ip(request)}:/api/auth/register")
        headers = _rate_limit_headers(rl)
        if not rl.allowed:
            msg = f"Too many registration attempts. Please try again in {rl.retry_after} seconds."
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"error": msg, "detail": msg, "retry_after": rl.retry_after},
                headers=headers,
            )

        try:
            result = _svc().register_user(
                full_name=payload.full_name,
                email=payload.email,
                password=payload.password,
            )
        except InputValidationError as exc:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": str(exc), "detail": str(exc)},
                headers=headers,
            )
        except UserConflictError as exc:
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"error": str(exc), "detail": str(exc)},
                headers=headers,
            )

        resp = JSONResponse(status_code=status.HTTP_201_CREATED, content=result, headers=headers)
        resp.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=result["access_token"],
            httponly=True,
            samesite="lax",
            max_age=ACCESS_TOKEN_TTL_SECONDS,
        )
        return resp

    @app.post("/api/auth/login", response_model=AuthTokenResponse)
    async def api_auth_login(request: Request, payload: LoginRequest) -> JSONResponse:
        rl = _limiter().check(f"{_client_ip(request)}:/api/auth/login")
        headers = _rate_limit_headers(rl)
        if not rl.allowed:
            msg = f"Too many login attempts. Please try again in {rl.retry_after} seconds."
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"error": msg, "detail": msg, "retry_after": rl.retry_after},
                headers=headers,
            )

        try:
            result = _svc().login_user(email=payload.email, password=payload.password)
        except InputValidationError as exc:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": str(exc), "detail": str(exc)},
                headers=headers,
            )
        except AuthenticationError as exc:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": str(exc), "detail": str(exc)},
                headers=headers,
            )

        resp = JSONResponse(status_code=status.HTTP_200_OK, content=result, headers=headers)
        resp.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=result["access_token"],
            httponly=True,
            samesite="lax",
            max_age=ACCESS_TOKEN_TTL_SECONDS,
        )
        return resp

    @app.post("/api/auth/refresh", response_model=AuthTokenResponse)
    async def api_auth_refresh(request: Request, payload: RefreshTokenRequest) -> JSONResponse:
        rl = _limiter().check(f"{_client_ip(request)}:/api/auth/refresh")
        headers = _rate_limit_headers(rl)
        if not rl.allowed:
            msg = f"Too many refresh requests. Please try again in {rl.retry_after} seconds."
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"error": msg, "detail": msg, "retry_after": rl.retry_after},
                headers=headers,
            )

        try:
            result = _svc().refresh_access_token(payload.refresh_token)
        except AuthenticationError as exc:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": str(exc), "detail": str(exc)},
                headers=headers,
            )

        resp = JSONResponse(status_code=status.HTTP_200_OK, content=result, headers=headers)
        resp.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=result["access_token"],
            httponly=True,
            samesite="lax",
            max_age=ACCESS_TOKEN_TTL_SECONDS,
        )
        return resp

    @app.get("/api/auth/me", response_model=UserPublic)
    async def api_auth_me(request: Request) -> JSONResponse:
        token = _extract_token(request)
        if not token:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "Authentication required.", "detail": "Authentication required."},
            )
        try:
            user = _svc().authenticate_token(token)
        except AuthenticationError as exc:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": str(exc), "detail": str(exc)},
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "user_id": user["user_id"],
                "full_name": user["full_name"],
                "email": user["email"],
                "created_at": user["created_at"],
            },
        )

    @app.post("/api/auth/logout")
    async def api_auth_logout(request: Request) -> JSONResponse:
        token = _extract_token(request)
        if token:
            _svc().logout_token(token)
        resp = JSONResponse(status_code=status.HTTP_200_OK, content={"logged_out": True})
        resp.delete_cookie(key=AUTH_COOKIE_NAME)
        return resp

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return _login_redirect(request)
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        nav = _nav_context(svc, request, user=user)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                **nav,
                "featured_symptoms": symptoms_info["featured"],
                "vocabulary": symptoms_info["vocabulary"],
                "error_message": None,
                "submitted_symptoms": "",
                "submitted_name": user["full_name"] if user else "",
                "submitted_age": "",
                "submitted_email": user["email"] if user else "",
                "selected_duration": "",
                "selected_severity": "",
            },
        )

    @app.get("/results", response_class=HTMLResponse)
    async def results_page(request: Request, id: Optional[str] = None) -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return _login_redirect(request)
        svc = _svc()
        if not id:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        uid = user["user_id"] if user else None
        record = svc.get_prediction(id, user_id=uid)
        if record is None:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                **_nav_context(svc, request, user=user),
                "result": record,
                "is_saved": bool(record.get("is_saved")),
            },
        )

    @app.post("/results", response_class=HTMLResponse)
    async def submit_results_form(
        request: Request,
        symptoms: str = Form(default=""),
        patient_name: str = Form(default=""),
        patient_age: str = Form(default=""),
        patient_email: str = Form(default=""),
        duration: str = Form(default=""),
        severity: str = Form(default=""),
    ) -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        form_state = {
            "featured_symptoms": symptoms_info["featured"],
            "vocabulary": symptoms_info["vocabulary"],
            "submitted_symptoms": symptoms,
            "submitted_name": patient_name,
            "submitted_age": patient_age,
            "submitted_email": patient_email,
            "selected_duration": duration,
            "selected_severity": severity,
        }
        try:
            record = svc.predict_conditions(
                symptoms=symptoms,
                patient_name=patient_name or (user["full_name"] if user else None),
                patient_age=patient_age if patient_age.strip() else None,
                patient_email=patient_email or (user["email"] if user else None),
                duration=duration or None,
                severity=severity or None,
                user_id=user["user_id"] if user else None,
            )
        except InputValidationError as exc:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                status_code=status.HTTP_400_BAD_REQUEST,
                context={**_nav_context(svc, request, user=user), **form_state, "error_message": str(exc)},
            )
        except PredictionUnavailableError:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                context={**_nav_context(svc, request, user=user), **form_state, "error_message": PREDICTION_ERROR},
            )

        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                **_nav_context(svc, request, user=user),
                "result": record,
                "is_saved": bool(record.get("is_saved")),
            },
        )

    @app.get("/saved", response_class=HTMLResponse)
    async def saved_page(request: Request) -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return _login_redirect(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        records = svc.list_saved_results(user_id=uid, limit=DEFAULT_PAGE_SIZE, offset=0)
        total_saved = svc.count_saved_results(user_id=uid)
        return templates.TemplateResponse(
            request=request,
            name="saved.html",
            context={
                **_nav_context(svc, request, user=user),
                "saved_records": records,
                "has_more": len(records) < total_saved,
                "next_offset": len(records),
                "total_saved": total_saved,
            },
        )

    @app.get("/database", response_class=HTMLResponse)
    async def database_page(
        request: Request,
        q: str = "",
        saved_only: bool = False,
    ) -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return _login_redirect(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        safe_q = q.strip()[:120]
        records = svc.list_all_records(
            search=safe_q,
            saved_only=saved_only,
            user_id=uid,
            limit=DEFAULT_PAGE_SIZE,
            offset=0,
        )
        matched_total = svc.count_all_records(search=safe_q, saved_only=saved_only, user_id=uid)
        return templates.TemplateResponse(
            request=request,
            name="database.html",
            context={
                **_nav_context(svc, request, user=user),
                "records": records,
                "search_query": safe_q,
                "saved_only": saved_only,
                "matched_total": matched_total,
                "has_more": len(records) < matched_total,
                "next_offset": len(records),
            },
        )

    @app.get("/tracker", response_class=HTMLResponse)
    async def tracker_page(request: Request, patient_name: str = "") -> HTMLResponse:
        user = _current_user(request)
        if user is None and auth_required:
            return _login_redirect(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        safe_name = patient_name.strip()[:120]
        symptoms_info = svc.get_available_symptoms()
        logs = svc.list_daily_logs(
            patient_name=safe_name,
            user_id=uid,
            limit=DEFAULT_PAGE_SIZE,
            offset=0,
        )
        total_logs = svc.count_daily_logs(patient_name=safe_name, user_id=uid)
        progress = svc.get_tracker_progress(patient_name=safe_name, user_id=uid)
        return templates.TemplateResponse(
            request=request,
            name="tracker.html",
            context={
                **_nav_context(svc, request, user=user),
                "featured_symptoms": symptoms_info["featured"],
                "diet_qualities": VALID_DIET_QUALITIES,
                "activity_levels": VALID_ACTIVITY_LEVELS,
                "today_iso": date.today().isoformat(),
                "logs": logs,
                "total_logs": total_logs,
                "has_more": len(logs) < total_logs,
                "next_offset": len(logs),
                "progress": progress,
                "filter_name": safe_name or (user["full_name"] if user else ""),
            },
        )

    @app.get("/api/tracker")
    async def api_list_tracker(
        request: Request,
        patient_name: str = "",
        limit: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
    ) -> dict:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        safe_name = patient_name.strip()[:120]
        safe_limit = max(1, min(100, limit))
        safe_offset = max(0, offset)
        items = svc.list_daily_logs(
            patient_name=safe_name,
            user_id=uid,
            limit=safe_limit,
            offset=safe_offset,
        )
        total = svc.count_daily_logs(patient_name=safe_name, user_id=uid)
        return {
            **_paginate_meta(items, total, safe_limit, safe_offset),
            "progress": svc.get_tracker_progress(patient_name=safe_name, user_id=uid),
        }

    @app.post("/api/tracker", response_model=DailyLogResponse, status_code=status.HTTP_201_CREATED)
    async def api_create_tracker_entry(request: Request, payload: DailyLogRequest) -> JSONResponse:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        try:
            entry = svc.log_daily_entry(
                entry_date=payload.entry_date,
                patient_name=payload.patient_name or (user["full_name"] if user else None),
                diet_quality=payload.diet_quality,
                meals_summary=payload.meals_summary,
                water_glasses=payload.water_glasses,
                activity_level=payload.activity_level,
                activity_minutes=payload.activity_minutes,
                activity_type=payload.activity_type,
                sleep_hours=payload.sleep_hours,
                no_symptoms=payload.no_symptoms,
                symptoms=payload.symptoms,
                user_id=uid,
            )
            return JSONResponse(status_code=status.HTTP_201_CREATED, content=entry)
        except InputValidationError as exc:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": str(exc), "detail": str(exc)},
            )
        except PredictionUnavailableError:
            status_code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if not svc._model_loaded or svc.model is None
                else status.HTTP_422_UNPROCESSABLE_CONTENT
            )
            return JSONResponse(
                status_code=status_code,
                content={"error": PREDICTION_ERROR, "detail": PREDICTION_ERROR},
            )

    @app.post("/api/tracker/feed-all")
    async def api_feed_daily_logs(request: Request, patient_name: str = "") -> JSONResponse:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        try:
            result = svc.feed_daily_logs_to_model(
                patient_name=patient_name.strip()[:120],
                user_id=uid,
            )
            return JSONResponse(status_code=status.HTTP_200_OK, content=result)
        except PredictionUnavailableError:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"error": PREDICTION_ERROR, "detail": PREDICTION_ERROR},
            )

    @app.get("/api/tracker/export.csv")
    async def api_export_tracker_csv(request: Request) -> PlainTextResponse:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        csv_content = _svc().export_daily_logs_csv(user_id=uid)
        headers = {
            "Content-Disposition": 'attachment; filename="healthtrack-daily-logs.csv"'
        }
        return PlainTextResponse(content=csv_content, media_type="text/csv", headers=headers)

    @app.delete("/api/tracker/{log_id}")
    async def api_delete_tracker_entry(request: Request, log_id: int) -> dict:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        if log_id < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Log ID must be a positive integer.",
            )
        deleted = _svc().delete_daily_log(log_id, user_id=uid)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Daily log not found.",
            )
        return {"deleted": True, "id": log_id}

    @app.post("/api/predict", response_model=PredictResponse)
    async def api_predict(request: Request, payload: PredictRequest) -> JSONResponse:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        try:
            record = svc.predict_conditions(
                symptoms=payload.symptoms,
                patient_name=payload.patient_name or (user["full_name"] if user else None),
                patient_age=payload.patient_age,
                patient_email=payload.patient_email or (user["email"] if user else None),
                duration=payload.duration,
                severity=payload.severity,
                user_id=uid,
            )
            return JSONResponse(status_code=status.HTTP_200_OK, content=record)
        except InputValidationError as exc:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": str(exc), "detail": str(exc)},
            )
        except PredictionUnavailableError:
            status_code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if svc.model is None
                else status.HTTP_422_UNPROCESSABLE_CONTENT
            )
            return JSONResponse(
                status_code=status_code,
                content={"error": PREDICTION_ERROR, "detail": PREDICTION_ERROR},
            )

    @app.get("/api/symptoms")
    async def api_symptoms(request: Request) -> dict:
        _resolve_api_user(request)
        return _svc().get_available_symptoms()

    @app.get("/api/model-info")
    async def api_model_info(request: Request) -> dict:
        _resolve_api_user(request)
        svc = _svc()
        return {
            "model_loaded": svc.is_model_ready(),
            "evaluation": svc.get_evaluation_report(),
        }

    @app.get("/api/records")
    async def api_list_records(
        request: Request,
        q: str = "",
        saved_only: bool = False,
        limit: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
    ) -> dict:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        safe_q = q.strip()[:120]
        safe_limit = max(1, min(100, limit))
        safe_offset = max(0, offset)
        records = svc.list_all_records(
            search=safe_q,
            saved_only=saved_only,
            user_id=uid,
            limit=safe_limit,
            offset=safe_offset,
        )
        total = svc.count_all_records(search=safe_q, saved_only=saved_only, user_id=uid)
        return {
            **_paginate_meta(records, total, safe_limit, safe_offset),
            "stats": svc.get_database_stats(user_id=uid),
        }

    @app.delete("/api/records/{record_id}")
    async def api_delete_record(request: Request, record_id: int) -> dict:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        if record_id < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Record ID must be a positive integer.",
            )
        deleted = _svc().delete_database_record(record_id, user_id=uid)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Database record not found.",
            )
        return {"deleted": True, "id": record_id}

    @app.get("/api/records/export.csv")
    async def api_export_records_csv(request: Request) -> PlainTextResponse:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        csv_content = _svc().export_records_csv(user_id=uid)
        headers = {
            "Content-Disposition": 'attachment; filename="healthtrack-user-symptoms-db.csv"'
        }
        return PlainTextResponse(content=csv_content, media_type="text/csv", headers=headers)

    @app.get("/api/saved")
    async def api_list_saved(
        request: Request,
        limit: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
    ) -> dict:
        user = _resolve_api_user(request)
        svc = _svc()
        uid = user["user_id"] if user else None
        safe_limit = max(1, min(100, limit))
        safe_offset = max(0, offset)
        records = svc.list_saved_results(user_id=uid, limit=safe_limit, offset=safe_offset)
        total = svc.count_saved_results(user_id=uid)
        return _paginate_meta(records, total, safe_limit, safe_offset)

    @app.post("/api/saved", response_model=SavedResultRecord, status_code=status.HTTP_201_CREATED)
    async def api_save_result(request: Request, payload: SaveResultRequest) -> JSONResponse:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        try:
            saved = _svc().save_result(
                prediction_id=payload.prediction_id,
                patient_note=payload.patient_note or "",
                user_id=uid,
            )
            return JSONResponse(status_code=status.HTTP_201_CREATED, content=saved)
        except InputValidationError as exc:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": str(exc), "detail": str(exc)},
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Prediction session not found.",
            ) from exc

    @app.delete("/api/saved/{saved_id}")
    async def api_delete_saved(request: Request, saved_id: str) -> dict:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        deleted = _svc().delete_saved_result(saved_id, user_id=uid)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Saved assessment not found.",
            )
        return {"deleted": True, "saved_id": saved_id}

    @app.get("/api/export/{prediction_id}")
    async def api_export_report(request: Request, prediction_id: str) -> PlainTextResponse:
        user = _resolve_api_user(request)
        uid = user["user_id"] if user else None
        report = _svc().format_text_report(prediction_id, user_id=uid)
        if report is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Prediction session not found.",
            )
        headers = {
            "Content-Disposition": f'attachment; filename="healthtrack-summary-{prediction_id}.txt"'
        }
        return PlainTextResponse(content=report, headers=headers)

    @app.get("/api/health")
    async def api_health() -> dict:
        svc = _svc()
        return {
            "status": "ok",
            "model_loaded": svc._model_loaded,
            "model_ready": svc.model is not None and svc.model.is_fitted if svc._model_loaded else False,
            "database": svc.get_database_stats(),
        }

    return app


app = create_app()
