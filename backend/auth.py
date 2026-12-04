from __future__ import annotations

import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

import bcrypt
import jwt

DEFAULT_SECRET_PATH = Path(__file__).resolve().parent.parent / "data" / ".jwt_secret"
ACCESS_TOKEN_TTL_SECONDS = 3600
REFRESH_TOKEN_TTL_SECONDS = 7 * 24 * 3600
JWT_ALGORITHM = "HS256"


class AuthenticationError(ValueError):
    pass


def load_or_create_jwt_secret(secret_path: Path = DEFAULT_SECRET_PATH) -> str:
    env_secret = os.environ.get("HEALTHTRACK_JWT_SECRET", "").strip()
    if env_secret:
        return env_secret
    secret_path = Path(secret_path)
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(48)
    secret_path.write_text(generated, encoding="utf-8")
    return generated


def hash_password(plain_password: str) -> str:
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


class TokenManager:
    def __init__(
        self,
        secret: str | None = None,
        access_ttl: int = ACCESS_TOKEN_TTL_SECONDS,
        refresh_ttl: int = REFRESH_TOKEN_TTL_SECONDS,
    ):
        self.secret = secret or load_or_create_jwt_secret()
        self.access_ttl = access_ttl
        self.refresh_ttl = refresh_ttl

    def create_access_token(self, user_id: str, email: str, full_name: str) -> tuple[str, int]:
        now = int(time.time())
        exp = now + self.access_ttl
        payload = {
            "sub": user_id,
            "email": email,
            "name": full_name,
            "type": "access",
            "jti": uuid.uuid4().hex,
            "iat": now,
            "exp": exp,
        }
        token = jwt.encode(payload, self.secret, algorithm=JWT_ALGORITHM)
        return token, self.access_ttl

    def create_refresh_token(self, user_id: str) -> str:
        now = int(time.time())
        payload = {
            "sub": user_id,
            "type": "refresh",
            "jti": uuid.uuid4().hex,
            "iat": now,
            "exp": now + self.refresh_ttl,
        }
        return jwt.encode(payload, self.secret, algorithm=JWT_ALGORITHM)

    def decode_token(self, token: str, expected_type: str = "access") -> dict[str, Any]:
        if not token or not token.strip():
            raise AuthenticationError("Authentication token is required.")
        try:
            payload = jwt.decode(token.strip(), self.secret, algorithms=[JWT_ALGORITHM])
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Session token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Invalid authentication token.") from exc

        if payload.get("type") != expected_type:
            raise AuthenticationError("Invalid token type.")
        if not payload.get("sub") or not payload.get("jti"):
            raise AuthenticationError("Malformed authentication token.")
        return payload
