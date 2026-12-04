"""Unit tests for all user input validation gates."""

from __future__ import annotations

import unittest

from app.validators import (
    EMPTY_SYMPTOM_ERROR,
    EmptySymptomError,
    InputValidationError,
    is_valid_prediction_id,
    validate_duration,
    validate_patient_age,
    validate_patient_email,
    validate_patient_name,
    validate_patient_note,
    validate_severity,
    validate_symptoms,
)


class TestInputValidators(unittest.TestCase):
    """Tests for symptom, patient profile, and note validation gates."""

    def test_symptoms_validation_gates(self) -> None:
        with self.assertRaises(EmptySymptomError) as ctx:
            validate_symptoms("   ")
        self.assertEqual(str(ctx.exception), EMPTY_SYMPTOM_ERROR)

        with self.assertRaises(InputValidationError):
            validate_symptoms("123456 !!!")

        with self.assertRaises(InputValidationError):
            validate_symptoms("<script>alert(1)</script>")

        with self.assertRaises(InputValidationError):
            validate_symptoms("fever " * 300)

        with self.assertRaises(InputValidationError):
            validate_symptoms(["fever"] * 31)

        tokens, display = validate_symptoms("  fever,  cough  ")
        self.assertEqual(tokens, "fever, cough")
        self.assertEqual(display, "fever, cough")

    def test_patient_name_gates(self) -> None:
        self.assertEqual(validate_patient_name(None), "Anonymous")
        self.assertEqual(validate_patient_name("   "), "Anonymous")
        self.assertEqual(validate_patient_name("  Mary-Jane O'Connor  "), "Mary-Jane O'Connor")

        for invalid in ["A", "User 123", "<b>Alex</b>", "9999"]:
            with self.assertRaises(InputValidationError):
                validate_patient_name(invalid)

    def test_patient_age_gates(self) -> None:
        self.assertIsNone(validate_patient_age(None))
        self.assertIsNone(validate_patient_age("  "))
        self.assertEqual(validate_patient_age(0), 0)
        self.assertEqual(validate_patient_age("45"), 45)
        self.assertEqual(validate_patient_age(120), 120)

        for invalid in [-1, 121, "abc", "25.5", True, False]:
            with self.assertRaises(InputValidationError):
                validate_patient_age(invalid)

    def test_patient_email_gates(self) -> None:
        self.assertEqual(validate_patient_email(None), "")
        self.assertEqual(validate_patient_email("  "), "")
        self.assertEqual(validate_patient_email("alex.morgan@example.com"), "alex.morgan@example.com")

        for invalid in ["not-an-email", "alex@", "@example.com", "a@b", "bad email@test.com"]:
            with self.assertRaises(InputValidationError):
                validate_patient_email(invalid)

    def test_duration_and_severity_gates(self) -> None:
        self.assertEqual(validate_duration("1-3 days"), "1-3 days")
        self.assertIsNone(validate_duration(""))
        with self.assertRaises(InputValidationError):
            validate_duration("forever")

        self.assertEqual(validate_severity("Moderate"), "Moderate")
        self.assertIsNone(validate_severity(""))
        with self.assertRaises(InputValidationError):
            validate_severity("Critical")

    def test_patient_note_and_prediction_id_gates(self) -> None:
        self.assertEqual(validate_patient_note("Took ibuprofen at 9 AM."), "Took ibuprofen at 9 AM.")
        with self.assertRaises(InputValidationError):
            validate_patient_note("<img src=x onerror=alert(1)>")
        with self.assertRaises(InputValidationError):
            validate_patient_note("a" * 1001)

        self.assertTrue(is_valid_prediction_id("a1b2c3d4e5f6"))
        self.assertFalse(is_valid_prediction_id("bad-id!"))


if __name__ == "__main__":
    unittest.main()
