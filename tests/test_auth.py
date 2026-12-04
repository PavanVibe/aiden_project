from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from backend.auth import AuthenticationError, TokenManager, hash_password, verify_password
from backend.main import create_app
from backend.rate_limiter import SlidingWindowRateLimiter
from backend.services import SymptomService


class TestAuthPrimitives(unittest.TestCase):
    def test_bcrypt_password_hashing_and_verification(self) -> None:
        h1 = hash_password("SecurePass123")
        h2 = hash_password("SecurePass123")
        self.assertTrue(h1.startswith("$2"))
        self.assertNotEqual(h1, h2)
        self.assertTrue(verify_password("SecurePass123", h1))
        self.assertFalse(verify_password("WrongPass123", h1))

    def test_jwt_access_and_refresh_tokens(self) -> None:
        mgr = TokenManager(secret="unit-test-secret-key-at-least-32-bytes-long")
        access, ttl = mgr.create_access_token("u123", "alex@example.com", "Alex Morgan")
        self.assertGreater(ttl, 0)
        decoded = mgr.decode_token(access, expected_type="access")
        self.assertEqual(decoded["sub"], "u123")
        self.assertEqual(decoded["email"], "alex@example.com")

        with self.assertRaises(AuthenticationError):
            mgr.decode_token(access, expected_type="refresh")

        refresh = mgr.create_refresh_token("u123")
        decoded_ref = mgr.decode_token(refresh, expected_type="refresh")
        self.assertEqual(decoded_ref["sub"], "u123")

        with self.assertRaises(AuthenticationError):
            mgr.decode_token(access + "tamper", expected_type="access")

    def test_sliding_window_rate_limiter(self) -> None:
        clock = [100.0]
        limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60, time_fn=lambda: clock[0])

        self.assertTrue(limiter.check("1.2.3.4:/login").allowed)
        self.assertTrue(limiter.check("1.2.3.4:/login").allowed)
        r3 = limiter.check("1.2.3.4:/login")
        self.assertTrue(r3.allowed)
        self.assertEqual(r3.remaining, 0)

        r4 = limiter.check("1.2.3.4:/login")
        self.assertFalse(r4.allowed)
        self.assertEqual(r4.retry_after, 60)

        clock[0] = 161.0
        self.assertTrue(limiter.check("1.2.3.4:/login").allowed)


class TestAuthRoutesAndRateLimiting(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_file = Path(self.tmp_dir.name) / "test_auth.db"
        self.service = SymptomService(
            db_path=self.db_file,
            jwt_secret="integration-test-jwt-secret-key-32-bytes!",
        )
        self.limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=60)
        self.app = create_app(service=self.service, rate_limiter=self.limiter)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.tmp_dir.cleanup()

    async def test_login_page_and_full_jwt_auth_flow(self) -> None:
        page = await self.client.get("/login")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Sign in to HealthTrack AI", page.text)
        self.assertIn("auth.js", page.text)

        bad_reg = await self.client.post(
            "/api/auth/register",
            json={"full_name": "Alex Morgan", "email": "bad-email", "password": "short"},
        )
        self.assertEqual(bad_reg.status_code, 400)

        reg = await self.client.post(
            "/api/auth/register",
            json={
                "full_name": "Alex Morgan",
                "email": "alex@example.com",
                "password": "Password123",
            },
        )
        self.assertEqual(reg.status_code, 201)
        reg_data = reg.json()
        self.assertIn("access_token", reg_data)
        self.assertIn("refresh_token", reg_data)
        self.assertEqual(reg_data["user"]["email"], "alex@example.com")

        dup = await self.client.post(
            "/api/auth/register",
            json={
                "full_name": "Alex Morgan",
                "email": "alex@example.com",
                "password": "Password123",
            },
        )
        self.assertEqual(dup.status_code, 409)

        wrong_pw = await self.client.post(
            "/api/auth/login",
            json={"email": "alex@example.com", "password": "WrongPassword1"},
        )
        self.assertEqual(wrong_pw.status_code, 401)

        login = await self.client.post(
            "/api/auth/login",
            json={"email": "alex@example.com", "password": "Password123"},
        )
        self.assertEqual(login.status_code, 200)
        token = login.json()["access_token"]
        refresh_token = login.json()["refresh_token"]

        me = await self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["full_name"], "Alex Morgan")

        ref = await self.client.post(
            "/api/auth/refresh",
            json={"refresh_token": refresh_token},
        )
        self.assertEqual(ref.status_code, 200)
        self.assertIn("access_token", ref.json())

        logout = await self.client.post(
            "/api/auth/logout",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(logout.status_code, 200)

        me_revoked = await self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me_revoked.status_code, 401)

    async def test_login_rate_limiter_returns_429_after_limit(self) -> None:
        await self.client.post(
            "/api/auth/register",
            json={
                "full_name": "Rate User",
                "email": "rate@example.com",
                "password": "Password123",
            },
        )

        for i in range(5):
            resp = await self.client.post(
                "/api/auth/login",
                json={"email": "rate@example.com", "password": "WrongPassword1"},
            )
            self.assertEqual(resp.status_code, 401, f"Attempt {i + 1} should be 401")
            self.assertEqual(resp.headers.get("X-RateLimit-Remaining"), str(4 - i))

        blocked = await self.client.post(
            "/api/auth/login",
            json={"email": "rate@example.com", "password": "Password123"},
        )
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Retry-After", blocked.headers)
        self.assertIn("Too many login attempts", blocked.json()["error"])


if __name__ == "__main__":
    unittest.main()
