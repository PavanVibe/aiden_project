"""Integration tests for HealthTrack AI FastAPI routes and validation rules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from app.main import create_app
from app.services import SymptomService


class TestHealthTrackApp(unittest.IsolatedAsyncioTestCase):
    """End-to-end ASGI tests covering UI pages, validation, predictions, and saving."""

    async def asyncSetUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.saved_file = Path(self.tmp_dir.name) / "saved_results.json"
        self.service = SymptomService(saved_path=self.saved_file)
        self.app = create_app(service=self.service)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.tmp_dir.cleanup()

    async def test_home_page_renders_symptom_form(self) -> None:
        resp = await self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Enter Your Symptoms", resp.text)
        self.assertIn('id="symptom-form"', resp.text)

    async def test_empty_submission_returns_required_validation_error(self) -> None:
        for payload in [{"symptoms": ""}, {"symptoms": "   "}, {"symptoms": []}]:
            resp = await self.client.post("/api/predict", json=payload)
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"], "Please enter at least one symptom")

        form_resp = await self.client.post("/results", data={"symptoms": "   "})
        self.assertEqual(form_resp.status_code, 400)
        self.assertIn("Please enter at least one symptom", form_resp.text)

    async def test_valid_symptoms_return_at_least_three_conditions_and_render_results_page(self) -> None:
        api_resp = await self.client.post(
            "/api/predict",
            json={
                "symptoms": "fever, dry cough, fatigue",
                "duration": "1-3 days",
                "severity": "Moderate",
            },
        )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.json()
        self.assertGreaterEqual(len(data["predictions"]), 3)
        self.assertIn("COVID-19", [p["condition"] for p in data["predictions"]])

        page_resp = await self.client.get(f"/results?id={data['prediction_id']}")
        self.assertEqual(page_resp.status_code, 200)
        self.assertIn("Potential Health Conditions", page_resp.text)
        self.assertIn("Save Results", page_resp.text)
        for pred in data["predictions"][:3]:
            self.assertIn(pred["condition"], page_resp.text)

    async def test_progressive_form_post_renders_results_page(self) -> None:
        resp = await self.client.post(
            "/results",
            data={"symptoms": "throbbing headache, nausea, sensitivity to light"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Migraine", resp.text)
        self.assertIn("Save Results", resp.text)

    async def test_unrecognized_symptoms_trigger_graceful_prediction_error(self) -> None:
        api_resp = await self.client.post(
            "/api/predict",
            json={"symptoms": "qwertyuiop zxcvbnm"},
        )
        self.assertEqual(api_resp.status_code, 422)
        self.assertEqual(
            api_resp.json()["error"],
            "Unable to predict conditions at this time",
        )

        form_resp = await self.client.post(
            "/results",
            data={"symptoms": "qwertyuiop zxcvbnm"},
        )
        self.assertEqual(form_resp.status_code, 422)
        self.assertIn("Unable to predict conditions at this time", form_resp.text)

    async def test_unavailable_model_triggers_graceful_prediction_error(self) -> None:
        broken_service = SymptomService(
            model_path=Path(self.tmp_dir.name) / "missing_model.json",
            saved_path=self.saved_file,
        )
        broken_app = create_app(service=broken_service)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=broken_app),
            base_url="http://testserver",
        ) as broken_client:
            resp = await broken_client.post("/api/predict", json={"symptoms": "fever, cough"})
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["error"], "Unable to predict conditions at this time")

    async def test_save_list_export_and_delete_results_flow(self) -> None:
        pred_resp = await self.client.post(
            "/api/predict",
            json={"symptoms": "burning urination, frequent urination"},
        )
        pred_id = pred_resp.json()["prediction_id"]

        save_resp = await self.client.post(
            "/api/saved",
            json={"prediction_id": pred_id, "patient_note": "Started yesterday morning."},
        )
        self.assertEqual(save_resp.status_code, 201)
        saved_id = save_resp.json()["saved_id"]

        list_resp = await self.client.get("/api/saved")
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(list_resp.json()["count"], 1)

        saved_page = await self.client.get("/saved")
        self.assertEqual(saved_page.status_code, 200)
        self.assertIn("Started yesterday morning.", saved_page.text)

        export_resp = await self.client.get(f"/api/export/{pred_id}")
        self.assertEqual(export_resp.status_code, 200)
        self.assertIn("HEALTHTRACK AI - PRE-VISIT SYMPTOM ASSESSMENT SUMMARY", export_resp.text)

        del_resp = await self.client.delete(f"/api/saved/{saved_id}")
        self.assertEqual(del_resp.status_code, 200)
        after_del = await self.client.get("/api/saved")
        self.assertEqual(after_del.json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
