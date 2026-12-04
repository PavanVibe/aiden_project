from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from backend.main import create_app
from backend.services import SymptomService


class TestHealthTrackApp(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_file = Path(self.tmp_dir.name) / "test_healthtrack.db"
        self.service = SymptomService(
            db_path=self.db_file,
            jwt_secret="app-integration-test-jwt-secret-32-bytes!",
        )
        self.app = create_app(service=self.service)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        )
        reg = await self.client.post(
            "/api/auth/register",
            json={
                "full_name": "Test Patient",
                "email": "patient@example.com",
                "password": "Password123",
            },
        )
        self.token = reg.json()["access_token"]
        self.client.headers["Authorization"] = f"Bearer {self.token}"

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.tmp_dir.cleanup()

    async def test_home_page_renders_symptom_form(self) -> None:
        resp = await self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("1. Describe Your Symptoms", resp.text)
        self.assertIn('id="symptom-form"', resp.text)
        self.assertIn('id="patient-name-input"', resp.text)

    async def test_empty_submission_returns_required_validation_error(self) -> None:
        for payload in [{"symptoms": ""}, {"symptoms": "   "}, {"symptoms": []}]:
            resp = await self.client.post("/api/predict", json=payload)
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"], "Please enter at least one symptom")

        form_resp = await self.client.post(
            "/results",
            data={"symptoms": "   ", "patient_name": "Alex Morgan"},
        )
        self.assertEqual(form_resp.status_code, 400)
        self.assertIn("Please enter at least one symptom", form_resp.text)

    async def test_valid_symptoms_return_at_least_three_conditions_and_store_in_db(self) -> None:
        api_resp = await self.client.post(
            "/api/predict",
            json={
                "symptoms": "fever, dry cough, fatigue",
                "patient_name": "Alex Morgan",
                "patient_age": 34,
                "patient_email": "alex@example.com",
                "duration": "1-3 days",
                "severity": "Moderate",
            },
        )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.json()
        self.assertGreaterEqual(len(data["predictions"]), 3)
        self.assertEqual(data["patient_name"], "Alex Morgan")
        self.assertEqual(data["patient_age"], 34)
        self.assertIn("Bronchial Asthma", [p["condition"] for p in data["predictions"]])

        page_resp = await self.client.get(f"/results?id={data['prediction_id']}")
        self.assertEqual(page_resp.status_code, 200)
        self.assertIn("Potential Health Conditions", page_resp.text)
        self.assertIn("Alex Morgan", page_resp.text)
        self.assertIn("Save Results", page_resp.text)
        for pred in data["predictions"][:3]:
            self.assertIn(pred["condition"], page_resp.text)

    async def test_progressive_form_post_renders_results_page(self) -> None:
        resp = await self.client.post(
            "/results",
            data={
                "symptoms": "throbbing headache, nausea, sensitivity to light",
                "patient_name": "Jordan Lee",
                "patient_age": "29",
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Migraine", resp.text)
        self.assertIn("Jordan Lee", resp.text)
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
            db_path=self.db_file,
            jwt_secret="app-integration-test-jwt-secret-32-bytes!",
        )
        broken_app = create_app(service=broken_service)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=broken_app),
            base_url="http://testserver",
        ) as broken_client:
            resp = await broken_client.post(
                "/api/predict",
                json={"symptoms": "fever, cough"},
                headers={"Authorization": f"Bearer {self.token}"},
            )
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["error"], "Unable to predict conditions at this time")

    async def test_save_list_export_and_delete_results_flow(self) -> None:
        pred_resp = await self.client.post(
            "/api/predict",
            json={"symptoms": "burning urination, frequent urination", "patient_name": "Sam Patel"},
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
        self.assertIn("Sam Patel", export_resp.text)

        del_resp = await self.client.delete(f"/api/saved/{saved_id}")
        self.assertEqual(del_resp.status_code, 200)
        after_del = await self.client.get("/api/saved")
        self.assertEqual(after_del.json()["count"], 0)

    async def test_database_table_records_search_csv_and_delete(self) -> None:
        r1 = await self.client.post(
            "/api/predict",
            json={
                "symptoms": "heartburn, acid regurgitation",
                "patient_name": "Priya Nair",
                "patient_age": 41,
                "patient_email": "priya@example.com",
            },
        )
        r2 = await self.client.post(
            "/api/predict",
            json={
                "symptoms": "sneezing, itchy eyes, watery eyes",
                "patient_name": "Chris Evans",
            },
        )
        rec1_id = r1.json()["id"]
        rec2_id = r2.json()["id"]
        self.assertNotEqual(rec1_id, rec2_id)

        all_resp = await self.client.get("/api/records")
        self.assertEqual(all_resp.status_code, 200)
        self.assertEqual(all_resp.json()["count"], 2)

        filtered = await self.client.get("/api/records?q=Priya")
        self.assertEqual(filtered.status_code, 200)
        self.assertEqual(filtered.json()["count"], 1)
        self.assertEqual(filtered.json()["items"][0]["patient_email"], "priya@example.com")

        db_page = await self.client.get("/database")
        self.assertEqual(db_page.status_code, 200)
        self.assertIn('id="user-records-table"', db_page.text)
        self.assertIn("Priya Nair", db_page.text)
        self.assertIn("heartburn, acid regurgitation", db_page.text)

        csv_resp = await self.client.get("/api/records/export.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("patient_name,patient_age,patient_email,raw_symptoms", csv_resp.text)
        self.assertIn("Priya Nair", csv_resp.text)

        del_rec = await self.client.delete(f"/api/records/{rec1_id}")
        self.assertEqual(del_rec.status_code, 200)
        after = await self.client.get("/api/records")
        self.assertEqual(after.json()["count"], 1)

    async def test_input_validation_gates_reject_invalid_user_data(self) -> None:
        bad_payloads = [
            {"symptoms": "123456"},
            {"symptoms": "<script>alert(1)</script>"},
            {"symptoms": "fever, cough", "patient_name": "Invalid123"},
            {"symptoms": "fever, cough", "patient_age": 150},
            {"symptoms": "fever, cough", "patient_age": "not-a-number"},
            {"symptoms": "fever, cough", "patient_email": "invalid-email"},
            {"symptoms": "fever, cough", "duration": "10 years"},
            {"symptoms": "fever, cough", "severity": "Extreme"},
        ]
        for payload in bad_payloads:
            resp = await self.client.post("/api/predict", json=payload)
            self.assertEqual(resp.status_code, 400, f"Expected 400 for {payload}")
            self.assertIn("error", resp.json())

        form_bad = await self.client.post(
            "/results",
            data={
                "symptoms": "fever, cough",
                "patient_age": "200",
                "patient_email": "bad-email",
            },
        )
        self.assertEqual(form_bad.status_code, 400)
        self.assertIn("Please enter a valid age between 0 and 120.", form_bad.text)

        valid = await self.client.post("/api/predict", json={"symptoms": "fever, cough"})
        pred_id = valid.json()["prediction_id"]
        bad_save = await self.client.post(
            "/api/saved",
            json={"prediction_id": pred_id, "patient_note": "<script>bad()</script>"},
        )
        self.assertEqual(bad_save.status_code, 400)
        self.assertIn("HTML tags", bad_save.json()["error"])

        bad_del = await self.client.delete("/api/records/0")
        self.assertEqual(bad_del.status_code, 400)

    async def test_daily_tracker_logs_feed_model_and_progress(self) -> None:
        page = await self.client.get("/tracker")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Daily Food, Physical Activity &amp; Symptom Tracker", page.text)

        bad = await self.client.post(
            "/api/tracker",
            json={
                "entry_date": "2026-12-01",
                "diet_quality": "Invalid",
                "meals_summary": "Oatmeal",
                "water_glasses": 8,
                "activity_level": "Moderate",
                "activity_minutes": 30,
                "symptoms": "fever",
            },
        )
        self.assertEqual(bad.status_code, 400)

        day1 = await self.client.post(
            "/api/tracker",
            json={
                "entry_date": "2026-12-01",
                "patient_name": "Alex Morgan",
                "diet_quality": "High Sugar / Processed",
                "meals_summary": "Pastries, soda, takeout burger",
                "water_glasses": 3,
                "activity_level": "Sedentary",
                "activity_minutes": 10,
                "sleep_hours": 5.5,
                "no_symptoms": False,
                "symptoms": "high fever, cough, fatigue",
            },
        )
        self.assertEqual(day1.status_code, 201)
        d1 = day1.json()
        self.assertEqual(d1["top_condition"], "Bronchial Asthma")
        self.assertLess(d1["wellness_score"], 60)

        day2 = await self.client.post(
            "/api/tracker",
            json={
                "entry_date": "2026-12-02",
                "patient_name": "Alex Morgan",
                "diet_quality": "High Fiber / Whole Foods",
                "meals_summary": "Oatmeal, berries, salmon, steamed broccoli",
                "water_glasses": 9,
                "activity_level": "Moderate",
                "activity_minutes": 45,
                "activity_type": "Brisk walking",
                "sleep_hours": 8.0,
                "no_symptoms": True,
                "symptoms": "",
            },
        )
        self.assertEqual(day2.status_code, 201)
        d2 = day2.json()
        self.assertEqual(d2["top_condition"], "No Symptoms Reported")
        self.assertGreater(d2["wellness_score"], 85)

        tracker_data = await self.client.get("/api/tracker")
        self.assertEqual(tracker_data.status_code, 200)
        progress = tracker_data.json()["progress"]
        self.assertEqual(progress["total_days"], 2)
        self.assertEqual(progress["symptom_free_days"], 1)
        self.assertEqual(progress["wellness_trend"], "Improving")

        feed_resp = await self.client.post("/api/tracker/feed-all")
        self.assertEqual(feed_resp.status_code, 200)
        self.assertEqual(feed_resp.json()["evaluated_logs"], 2)

        csv_resp = await self.client.get("/api/tracker/export.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("meals_summary,water_glasses,activity_level", csv_resp.text)

        del_resp = await self.client.delete(f"/api/tracker/{d1['id']}")
        self.assertEqual(del_resp.status_code, 200)
        after = await self.client.get("/api/tracker")
        self.assertEqual(len(after.json()["items"]), 1)

    async def test_default_open_access_and_optional_strict_auth_mode(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        ) as anon_client:
            for path in ["/", "/tracker", "/saved", "/database"]:
                resp = await anon_client.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 200, f"Expected direct access for {path}")

            pred = await anon_client.post("/api/predict", json={"symptoms": "high fever, cough"})
            self.assertEqual(pred.status_code, 200)
            res_page = await anon_client.get(f"/results?id={pred.json()['prediction_id']}")
            self.assertEqual(res_page.status_code, 200)

        strict_app = create_app(service=self.service, require_auth=True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=strict_app),
            base_url="http://testserver",
        ) as strict_anon:
            for path in ["/", "/results?id=a1b2c3d4e5f6", "/tracker", "/saved", "/database"]:
                resp = await strict_anon.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 302, f"Expected redirect for {path}")
                self.assertIn("/login?next=", resp.headers.get("location", ""))

            for method, endpoint in [
                ("GET", "/api/symptoms"),
                ("GET", "/api/model-info"),
                ("GET", "/api/records"),
                ("GET", "/api/saved"),
                ("GET", "/api/tracker"),
                ("POST", "/api/predict"),
                ("POST", "/api/tracker"),
                ("POST", "/api/saved"),
            ]:
                if method == "GET":
                    api_resp = await strict_anon.get(endpoint)
                else:
                    api_resp = await strict_anon.post(endpoint, json={})
                self.assertEqual(api_resp.status_code, 401, f"Expected 401 for {method} {endpoint}")

    async def test_lazy_ml_model_loading_and_paginated_endpoints(self) -> None:
        lazy_service = SymptomService(
            db_path=self.db_file,
            jwt_secret="app-integration-test-jwt-secret-32-bytes!",
        )
        self.assertFalse(lazy_service._model_loaded)
        lazy_app = create_app(service=lazy_service)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=lazy_app),
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {self.token}"},
        ) as lazy_client:
            h1 = await lazy_client.get("/api/health")
            self.assertEqual(h1.status_code, 200)
            self.assertFalse(h1.json()["model_loaded"])

            p1 = await lazy_client.post("/api/predict", json={"symptoms": "high fever, cough"})
            self.assertEqual(p1.status_code, 200)
            self.assertTrue(lazy_service._model_loaded)

            p2 = await lazy_client.post("/api/predict", json={"symptoms": "headache, nausea"})
            self.assertEqual(p2.status_code, 200)

            page1 = await lazy_client.get("/api/records?limit=1&offset=0")
            self.assertEqual(page1.status_code, 200)
            d1 = page1.json()
            self.assertEqual(d1["count"], 1)
            self.assertEqual(d1["total"], 2)
            self.assertTrue(d1["has_more"])
            self.assertEqual(d1["next_offset"], 1)

            page2 = await lazy_client.get("/api/records?limit=1&offset=1")
            d2 = page2.json()
            self.assertEqual(d2["count"], 1)
            self.assertFalse(d2["has_more"])


if __name__ == "__main__":
    unittest.main()
