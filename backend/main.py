from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.schemas import (
    DailyLogRequest,
    DailyLogResponse,
    PredictRequest,
    PredictResponse,
    SaveResultRequest,
    SavedResultRecord,
)
from backend.services import (
    MEDICAL_DISCLAIMER,
    PREDICTION_ERROR,
    SymptomService,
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


def create_app(service: Optional[SymptomService] = None) -> FastAPI:
    app = FastAPI(
        title="HealthTrack AI",
        description="Patient-friendly symptom checker powered by a prototype Naive Bayes ML model and SQLite storage.",
        version="1.1.0",
    )

    symptom_service = service or SymptomService()
    app.state.symptom_service = symptom_service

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

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def _svc() -> SymptomService:
        return app.state.symptom_service

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        stats = svc.get_database_stats()
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "featured_symptoms": symptoms_info["featured"],
                "vocabulary": symptoms_info["vocabulary"],
                "disclaimer": MEDICAL_DISCLAIMER,
                "error_message": None,
                "submitted_symptoms": "",
                "submitted_name": "",
                "submitted_age": "",
                "submitted_email": "",
                "selected_duration": "",
                "selected_severity": "",
                "saved_count": stats["saved_records"],
                "total_records": stats["total_records"],
            },
        )

    @app.get("/results", response_class=HTMLResponse)
    async def results_page(request: Request, id: Optional[str] = None) -> HTMLResponse:
        svc = _svc()
        if not id:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        record = svc.get_prediction(id)
        if record is None:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        stats = svc.get_database_stats()
        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                "result": record,
                "is_saved": bool(record.get("is_saved")),
                "saved_count": stats["saved_records"],
                "total_records": stats["total_records"],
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
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        stats = svc.get_database_stats()
        try:
            record = svc.predict_conditions(
                symptoms=symptoms,
                patient_name=patient_name or None,
                patient_age=patient_age if patient_age.strip() else None,
                patient_email=patient_email or None,
                duration=duration or None,
                severity=severity or None,
            )
        except InputValidationError as exc:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                status_code=status.HTTP_400_BAD_REQUEST,
                context={
                    "featured_symptoms": symptoms_info["featured"],
                    "vocabulary": symptoms_info["vocabulary"],
                    "disclaimer": MEDICAL_DISCLAIMER,
                    "error_message": str(exc),
                    "submitted_symptoms": symptoms,
                    "submitted_name": patient_name,
                    "submitted_age": patient_age,
                    "submitted_email": patient_email,
                    "selected_duration": duration,
                    "selected_severity": severity,
                    "saved_count": stats["saved_records"],
                    "total_records": stats["total_records"],
                },
            )
        except PredictionUnavailableError:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                context={
                    "featured_symptoms": symptoms_info["featured"],
                    "vocabulary": symptoms_info["vocabulary"],
                    "disclaimer": MEDICAL_DISCLAIMER,
                    "error_message": PREDICTION_ERROR,
                    "submitted_symptoms": symptoms,
                    "submitted_name": patient_name,
                    "submitted_age": patient_age,
                    "submitted_email": patient_email,
                    "selected_duration": duration,
                    "selected_severity": severity,
                    "saved_count": stats["saved_records"],
                    "total_records": stats["total_records"],
                },
            )

        updated_stats = svc.get_database_stats()
        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                "result": record,
                "is_saved": bool(record.get("is_saved")),
                "saved_count": updated_stats["saved_records"],
                "total_records": updated_stats["total_records"],
            },
        )

    @app.get("/saved", response_class=HTMLResponse)
    async def saved_page(request: Request) -> HTMLResponse:
        svc = _svc()
        records = svc.list_saved_results()
        stats = svc.get_database_stats()
        return templates.TemplateResponse(
            request=request,
            name="saved.html",
            context={
                "saved_records": records,
                "saved_count": stats["saved_records"],
                "total_records": stats["total_records"],
                "disclaimer": MEDICAL_DISCLAIMER,
            },
        )

    @app.get("/database", response_class=HTMLResponse)
    async def database_page(
        request: Request,
        q: str = "",
        saved_only: bool = False,
    ) -> HTMLResponse:
        svc = _svc()
        safe_q = q.strip()[:120]
        records = svc.list_all_records(search=safe_q, saved_only=saved_only)
        stats = svc.get_database_stats()
        return templates.TemplateResponse(
            request=request,
            name="database.html",
            context={
                "records": records,
                "search_query": safe_q,
                "saved_only": saved_only,
                "saved_count": stats["saved_records"],
                "total_records": stats["total_records"],
                "disclaimer": MEDICAL_DISCLAIMER,
            },
        )

    @app.get("/tracker", response_class=HTMLResponse)
    async def tracker_page(request: Request, patient_name: str = "") -> HTMLResponse:
        svc = _svc()
        safe_name = patient_name.strip()[:120]
        symptoms_info = svc.get_available_symptoms()
        stats = svc.get_database_stats()
        logs = svc.list_daily_logs(patient_name=safe_name)
        progress = svc.get_tracker_progress(patient_name=safe_name)
        return templates.TemplateResponse(
            request=request,
            name="tracker.html",
            context={
                "featured_symptoms": symptoms_info["featured"],
                "diet_qualities": VALID_DIET_QUALITIES,
                "activity_levels": VALID_ACTIVITY_LEVELS,
                "today_iso": date.today().isoformat(),
                "logs": logs,
                "progress": progress,
                "filter_name": safe_name,
                "saved_count": stats["saved_records"],
                "total_records": stats["total_records"],
                "daily_logs_count": stats["daily_logs"],
                "disclaimer": MEDICAL_DISCLAIMER,
            },
        )

    @app.get("/api/tracker")
    async def api_list_tracker(patient_name: str = "") -> dict:
        svc = _svc()
        safe_name = patient_name.strip()[:120]
        return {
            "items": svc.list_daily_logs(patient_name=safe_name),
            "progress": svc.get_tracker_progress(patient_name=safe_name),
        }

    @app.post("/api/tracker", response_model=DailyLogResponse, status_code=status.HTTP_201_CREATED)
    async def api_create_tracker_entry(payload: DailyLogRequest) -> JSONResponse:
        svc = _svc()
        try:
            entry = svc.log_daily_entry(
                entry_date=payload.entry_date,
                patient_name=payload.patient_name,
                diet_quality=payload.diet_quality,
                meals_summary=payload.meals_summary,
                water_glasses=payload.water_glasses,
                activity_level=payload.activity_level,
                activity_minutes=payload.activity_minutes,
                activity_type=payload.activity_type,
                sleep_hours=payload.sleep_hours,
                no_symptoms=payload.no_symptoms,
                symptoms=payload.symptoms,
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
                if svc.model is None
                else status.HTTP_422_UNPROCESSABLE_CONTENT
            )
            return JSONResponse(
                status_code=status_code,
                content={"error": PREDICTION_ERROR, "detail": PREDICTION_ERROR},
            )

    @app.post("/api/tracker/feed-all")
    async def api_feed_daily_logs(patient_name: str = "") -> JSONResponse:
        svc = _svc()
        try:
            result = svc.feed_daily_logs_to_model(patient_name=patient_name.strip()[:120])
            return JSONResponse(status_code=status.HTTP_200_OK, content=result)
        except PredictionUnavailableError:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"error": PREDICTION_ERROR, "detail": PREDICTION_ERROR},
            )

    @app.get("/api/tracker/export.csv")
    async def api_export_tracker_csv() -> PlainTextResponse:
        csv_content = _svc().export_daily_logs_csv()
        headers = {
            "Content-Disposition": 'attachment; filename="healthtrack-daily-logs.csv"'
        }
        return PlainTextResponse(content=csv_content, media_type="text/csv", headers=headers)

    @app.delete("/api/tracker/{log_id}")
    async def api_delete_tracker_entry(log_id: int) -> dict:
        if log_id < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Log ID must be a positive integer.",
            )
        deleted = _svc().delete_daily_log(log_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Daily log not found.",
            )
        return {"deleted": True, "id": log_id}

    @app.post("/api/predict", response_model=PredictResponse)
    async def api_predict(payload: PredictRequest) -> JSONResponse:
        svc = _svc()
        try:
            record = svc.predict_conditions(
                symptoms=payload.symptoms,
                patient_name=payload.patient_name,
                patient_age=payload.patient_age,
                patient_email=payload.patient_email,
                duration=payload.duration,
                severity=payload.severity,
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
    async def api_symptoms() -> dict:
        return _svc().get_available_symptoms()

    @app.get("/api/model-info")
    async def api_model_info() -> dict:
        svc = _svc()
        return {
            "model_loaded": svc.model is not None and svc.model.is_fitted,
            "evaluation": svc.evaluation_report,
        }

    @app.get("/api/records")
    async def api_list_records(q: str = "", saved_only: bool = False) -> dict:
        svc = _svc()
        safe_q = q.strip()[:120]
        records = svc.list_all_records(search=safe_q, saved_only=saved_only)
        return {
            "items": records,
            "count": len(records),
            "stats": svc.get_database_stats(),
        }

    @app.delete("/api/records/{record_id}")
    async def api_delete_record(record_id: int) -> dict:
        if record_id < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Record ID must be a positive integer.",
            )
        deleted = _svc().delete_database_record(record_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Database record not found.",
            )
        return {"deleted": True, "id": record_id}

    @app.get("/api/records/export.csv")
    async def api_export_records_csv() -> PlainTextResponse:
        csv_content = _svc().export_records_csv()
        headers = {
            "Content-Disposition": 'attachment; filename="healthtrack-user-symptoms-db.csv"'
        }
        return PlainTextResponse(content=csv_content, media_type="text/csv", headers=headers)

    @app.get("/api/saved")
    async def api_list_saved() -> dict:
        records = _svc().list_saved_results()
        return {"items": records, "count": len(records)}

    @app.post("/api/saved", response_model=SavedResultRecord, status_code=status.HTTP_201_CREATED)
    async def api_save_result(payload: SaveResultRequest) -> JSONResponse:
        try:
            saved = _svc().save_result(
                prediction_id=payload.prediction_id,
                patient_note=payload.patient_note or "",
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
    async def api_delete_saved(saved_id: str) -> dict:
        deleted = _svc().delete_saved_result(saved_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Saved assessment not found.",
            )
        return {"deleted": True, "saved_id": saved_id}

    @app.get("/api/export/{prediction_id}")
    async def api_export_report(prediction_id: str) -> PlainTextResponse:
        report = _svc().format_text_report(prediction_id)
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
            "model_ready": svc.model is not None and svc.model.is_fitted,
            "database": svc.get_database_stats(),
        }

    return app


app = create_app()
