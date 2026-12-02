"""C19 API authentication: role-based X-API-Key checks for the DriftGuard detector API.

Roles:
  replay   sensor / replay service: may only push flows (POST /score, /score/columns) and drift reports
           (POST /drift/report). Blocked (403) from reading audit logs or touching models.
  analyst  human operator / dashboard: full read access plus /adapt, /models/promote, /reject, /rollback.

GET /health remains unauthenticated for liveness probes. Keys are compared via SHA-256 digests with
hmac.compare_digest so raw secrets are never matched directly.
"""

import hashlib
import hmac
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

VALID_ROLES = frozenset({"replay", "analyst"})
ENV_REPLAY_KEY = "DG_REPLAY_KEY"
ENV_ANALYST_KEY = "DG_ANALYST_KEY"

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class AuthIdentity:
    """Verified caller identity extracted from a valid API key."""

    actor: str
    role: str


def hash_key(raw_key: str) -> str:
    """Return the hex SHA-256 digest of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_key() -> str:
    """Generate a URL-safe random API key for ephemeral demo/test sessions."""
    return secrets.token_urlsafe(24)


class AuthPolicy:
    """Maps hashed API keys to (actor, role) identities and enforces endpoint role requirements."""

    def __init__(self, enabled: bool = False, entries: list[tuple[str, AuthIdentity]] | None = None) -> None:
        self.enabled = enabled
        self._entries: list[tuple[str, AuthIdentity]] = list(entries or [])

    @classmethod
    def from_config(cls, cfg: dict | None, env: dict[str, str] | None = None) -> "AuthPolicy":
        """Build an AuthPolicy from configs/live.yaml `auth` block plus DG_REPLAY_KEY / DG_ANALYST_KEY."""
        auth_cfg = (cfg or {}).get("auth") or {}
        enabled = bool(auth_cfg.get("enabled", False))
        env_map = os.environ if env is None else env
        entries: list[tuple[str, AuthIdentity]] = []

        for item in auth_cfg.get("keys") or []:
            role = item["role"]
            if role not in VALID_ROLES:
                raise ValueError(f"unknown auth role {role!r}; expected one of {sorted(VALID_ROLES)}")
            actor = item.get("actor") or role
            if item.get("sha256"):
                digest = str(item["sha256"]).lower()
            elif item.get("key"):
                digest = hash_key(str(item["key"]))
            else:
                raise ValueError(f"auth key entry for {actor!r} must set 'sha256' or 'key'")
            entries.append((digest, AuthIdentity(actor=actor, role=role)))

        # Environment variables override / supplement config keys (preferred for real deployments).
        for env_name, default_actor, role in (
            (ENV_REPLAY_KEY, "replay-service", "replay"),
            (ENV_ANALYST_KEY, "analyst", "analyst"),
        ):
            raw = env_map.get(env_name, "").strip()
            if raw:
                entries.append((hash_key(raw), AuthIdentity(actor=default_actor, role=role)))

        if enabled and not entries:
            raise RuntimeError(
                "API auth is enabled but no keys are configured; set DG_REPLAY_KEY / DG_ANALYST_KEY or auth.keys"
            )
        return cls(enabled=enabled, entries=entries)

    def authenticate(self, raw_key: str | None) -> AuthIdentity:
        """Verify X-API-Key and return its AuthIdentity, or raise HTTP 401."""
        if not self.enabled:
            return AuthIdentity(actor="anonymous", role="analyst")
        if not raw_key:
            raise HTTPException(
                status_code=401,
                detail="missing X-API-Key header",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        candidate = hash_key(raw_key)
        matched: AuthIdentity | None = None
        # Scan all entries in constant time before branching so timing cannot reveal valid prefixes.
        for digest, identity in self._entries:
            if hmac.compare_digest(candidate, digest):
                matched = identity
        if matched is None:
            raise HTTPException(
                status_code=401,
                detail="invalid API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        return matched

    def require(self, *allowed_roles: str) -> Callable[..., AuthIdentity]:
        """Return a FastAPI dependency that enforces authentication and role membership."""
        unknown = set(allowed_roles) - VALID_ROLES
        if unknown:
            raise ValueError(f"unknown roles {sorted(unknown)}")
        allowed = frozenset(allowed_roles)

        def _dep(x_api_key: str | None = Security(API_KEY_HEADER)) -> AuthIdentity:
            identity = self.authenticate(x_api_key)
            if identity.role not in allowed:
                raise HTTPException(
                    status_code=403,
                    detail=f"role {identity.role!r} is not authorized; requires one of {sorted(allowed)}",
                )
            return identity

        return _dep
