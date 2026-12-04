"""FastAPI application factory and HTTP routes for HealthTrack AI."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.schemas import PredictRequest, PredictResponse, SaveResultRequest, SavedResultRecord
from app.services import (
    EMPTY_SYMPTOM_ERROR,
    MEDICAL_DISCLAIMER,
    PREDICTION_ERROR,
    EmptySymptomError,
    SymptomService,
)
from ml.model import PredictionUnavailableError

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"


def create_app(service: Optional[SymptomService] = None) -> FastAPI:
    """Create and configure the HealthTrack AI FastAPI application."""
    app = FastAPI(
        title="HealthTrack AI",
        description="Patient-friendly symptom checker powered by a prototype Naive Bayes ML model.",
        version="1.0.0",
    )

    symptom_service = service or SymptomService()
    app.state.symptom_service = symptom_service

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def _svc() -> SymptomService:
        return app.state.symptom_service

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        """Render the primary symptom input form page."""
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "featured_symptoms": symptoms_info["featured"],
                "vocabulary": symptoms_info["vocabulary"],
                "disclaimer": MEDICAL_DISCLAIMER,
                "error_message": None,
                "submitted_symptoms": "",
                "selected_duration": "",
                "selected_severity": "",
                "saved_count": len(svc.list_saved_results()),
            },
        )

    @app.get("/results", response_class=HTMLResponse)
    async def results_page(request: Request, id: Optional[str] = None) -> HTMLResponse:
        """Render the results display page for a given prediction ID."""
        svc = _svc()
        if not id:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        record = svc.get_prediction(id)
        if record is None:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)

        saved_ids = {item.get("prediction_id") for item in svc.list_saved_results()}
        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                "result": record,
                "is_saved": record["prediction_id"] in saved_ids,
                "saved_count": len(svc.list_saved_results()),
            },
        )

    @app.post("/results", response_class=HTMLResponse)
    async def submit_results_form(
        request: Request,
        symptoms: str = Form(default=""),
        duration: str = Form(default=""),
        severity: str = Form(default=""),
    ) -> HTMLResponse:
        """Progressive-enhancement HTML form handler for symptom submission."""
        svc = _svc()
        symptoms_info = svc.get_available_symptoms()
        try:
            record = svc.predict_conditions(
                symptoms=symptoms,
                duration=duration or None,
                severity=severity or None,
            )
        except EmptySymptomError:
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                status_code=status.HTTP_400_BAD_REQUEST,
                context={
                    "featured_symptoms": symptoms_info["featured"],
                    "vocabulary": symptoms_info["vocabulary"],
                    "disclaimer": MEDICAL_DISCLAIMER,
                    "error_message": EMPTY_SYMPTOM_ERROR,
                    "submitted_symptoms": symptoms,
                    "selected_duration": duration,
                    "selected_severity": severity,
                    "saved_count": len(svc.list_saved_results()),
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
                    "selected_duration": duration,
                    "selected_severity": severity,
                    "saved_count": len(svc.list_saved_results()),
                },
            )

        saved_ids = {item.get("prediction_id") for item in svc.list_saved_results()}
        return templates.TemplateResponse(
            request=request,
            name="results.html",
            context={
                "result": record,
                "is_saved": record["prediction_id"] in saved_ids,
                "saved_count": len(svc.list_saved_results()),
            },
        )

    @app.get("/saved", response_class=HTMLResponse)
    async def saved_page(request: Request) -> HTMLResponse:
        """Render the saved assessments history page."""
        svc = _svc()
        records = svc.list_saved_results()
        return templates.TemplateResponse(
            request=request,
            name="saved.html",
            context={
                "saved_records": records,
                "saved_count": len(records),
                "disclaimer": MEDICAL_DISCLAIMER,
            },
        )

    @app.post("/api/predict", response_model=PredictResponse)
    async def api_predict(payload: PredictRequest) -> JSONResponse:
        """Predict potential health conditions and confidence scores from symptom input."""
        svc = _svc()
        try:
            record = svc.predict_conditions(
                symptoms=payload.symptoms,
                duration=payload.duration,
                severity=payload.severity,
            )
            return JSONResponse(status_code=status.HTTP_200_OK, content=record)
        except EmptySymptomError:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": EMPTY_SYMPTOM_ERROR, "detail": EMPTY_SYMPTOM_ERROR},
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
        """Return featured quick-pick symptoms and full vocabulary."""
        return _svc().get_available_symptoms()

    @app.get("/api/model-info")
    async def api_model_info() -> dict:
        """Return ML model architecture and held-out evaluation metrics."""
        svc = _svc()
        return {
            "model_loaded": svc.model is not None and svc.model.is_fitted,
            "evaluation": svc.evaluation_report,
        }

    @app.get("/api/saved")
    async def api_list_saved() -> dict:
        """Return all saved assessment results."""
        records = _svc().list_saved_results()
        return {"items": records, "count": len(records)}

    @app.post("/api/saved", response_model=SavedResultRecord, status_code=status.HTTP_201_CREATED)
    async def api_save_result(payload: SaveResultRequest) -> dict:
        """Save a prediction result for future reference or provider visits."""
        try:
            return _svc().save_result(
                prediction_id=payload.prediction_id,
                patient_note=payload.patient_note or "",
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Prediction session not found.",
            ) from exc

    @app.delete("/api/saved/{saved_id}")
    async def api_delete_saved(saved_id: str) -> dict:
        """Remove a saved assessment record."""
        deleted = _svc().delete_saved_result(saved_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Saved assessment not found.",
            )
        return {"deleted": True, "saved_id": saved_id}

    @app.get("/api/export/{prediction_id}")
    async def api_export_report(prediction_id: str) -> PlainTextResponse:
        """Download a plain-text pre-visit summary report."""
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
        """Health check endpoint."""
        svc = _svc()
        return {
            "status": "ok",
            "model_ready": svc.model is not None and svc.model.is_fitted,
        }

    return app


app = create_app()
