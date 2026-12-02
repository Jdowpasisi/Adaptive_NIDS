"""C14 detector API (FastAPI). Thin HTTP layer over xnids.live.service.DetectorService.

    make api            # uvicorn xnids.live.api:app on :8000 (config: $DG_LIVE_CONFIG, default configs/live.yaml)

Endpoints (Build Guide C14): POST /score, POST /score/columns (same, columnar: faster for C15 micro-batches),
GET /health, GET /models, POST /drift/report, GET /drift/latest, POST /adapt, POST /models/promote,
POST /models/reject, POST /models/rollback, GET /metrics, GET /audit.
A candidate is never promoted automatically: /models/promote needs approved_by + reason and passing gate checks.
All endpoints except GET /health require an X-API-Key with the appropriate role (replay vs. analyst).
"""

import os
import time
from typing import Annotated

import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from pydantic import BaseModel, Field

from xnids.live.auth import API_KEY_HEADER, AuthIdentity, AuthPolicy
from xnids.live.service import DetectorService, ServiceError
from xnids.utils import config, paths


class Flow(BaseModel):
    flow_key: str
    features: dict[str, float]


class ColumnBatch(BaseModel):
    flow_keys: list[str]
    columns: dict[str, list[float | None]]


class AdaptRequest(BaseModel):
    action: str | None = None                  # default: the latest recommendation
    requested_by: str = "analyst"
    seed: int = 0


class Decision(BaseModel):
    approved_by: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ActionRequest(BaseModel):
    requested_by: str = Field(min_length=1)
    reason: str = Field(min_length=1)


def create_app(
    service: DetectorService | None = None,
    cfg_path: str | None = None,
    auth: AuthPolicy | None = None,
) -> FastAPI:
    app = FastAPI(title="DriftGuard detector", version="1.0")
    state: dict = {"svc": service, "auth": auth}

    def svc() -> DetectorService:
        if state["svc"] is None:
            state["svc"] = DetectorService(config.load(cfg_path or os.environ.get(
                "DG_LIVE_CONFIG", str(paths.CONFIGS / "live.yaml"))))
        return state["svc"]

    def policy() -> AuthPolicy:
        if state["auth"] is None:
            state["auth"] = AuthPolicy.from_config(svc().cfg)
        return state["auth"]

    def require(*allowed_roles: str):
        allowed = frozenset(allowed_roles)

        def _dep(request: Request, x_api_key: str | None = Security(API_KEY_HEADER)) -> AuthIdentity:
            try:
                identity = policy().authenticate(x_api_key)
            except HTTPException as e:
                svc().store.log(
                    "auth_denied",
                    "anonymous",
                    reason=f"{request.method} {request.url.path}: {e.detail}",
                    status=e.status_code,
                )
                raise
            if identity.role not in allowed:
                msg = f"role {identity.role!r} is not authorized; requires one of {sorted(allowed)}"
                svc().store.log(
                    "auth_denied",
                    identity.actor,
                    reason=f"{request.method} {request.url.path}: {msg}",
                    status=403,
                    role=identity.role,
                )
                raise HTTPException(status_code=403, detail=msg)
            return identity

        return Depends(_dep)

    ReplayAuth = Annotated[AuthIdentity, require("replay", "analyst")]
    AnalystAuth = Annotated[AuthIdentity, require("analyst")]

    def conflict(e: Exception):
        raise HTTPException(status_code=409, detail=str(e)) from e

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        if request.url.path.startswith("/score") and resp.status_code == 200:
            n = int(resp.headers.get("x-flows", "0"))
            svc().record_latency(n, time.perf_counter() - t0)
        return resp

    def _score(keys: list[str], X: pl.DataFrame):
        from fastapi.responses import JSONResponse

        try:
            svc().check_schema(X.columns)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        out = svc().score(keys, X)
        return JSONResponse(out, headers={"x-flows": str(len(keys))})

    @app.post("/score")
    def score(batch: list[Flow], _auth: ReplayAuth):
        if not batch:
            raise HTTPException(status_code=422, detail="empty batch")
        cols = set(batch[0].features)
        if any(set(f.features) != cols for f in batch):
            raise HTTPException(status_code=422, detail="flows in one batch must carry the same feature names")
        return _score([f.flow_key for f in batch], pl.DataFrame([f.features for f in batch]))

    @app.post("/score/columns")
    def score_columns(batch: ColumnBatch, _auth: ReplayAuth):
        n = len(batch.flow_keys)
        if not n or any(len(v) != n for v in batch.columns.values()):
            raise HTTPException(status_code=422, detail="every column must have one value per flow_key")
        return _score(batch.flow_keys, pl.DataFrame(batch.columns))

    @app.get("/health")
    def health():
        info = svc().health()
        info["auth_enabled"] = policy().enabled
        return info

    @app.get("/models")
    def models(_auth: AnalystAuth):
        return svc().registry.summary()

    @app.post("/drift/report")
    def drift_report(report: dict, _auth: ReplayAuth):
        try:
            return svc().drift_report(report)
        except TypeError as e:
            raise HTTPException(status_code=422, detail=f"not a DriftReport: {e}") from e

    @app.get("/drift/latest")
    def drift_latest(_auth: AnalystAuth):
        return svc().latest_drift() or {}

    @app.post("/adapt")
    def adapt_(req: AdaptRequest, auth: AnalystAuth):
        try:
            return svc().adapt(req.action, req.requested_by, req.seed, auth_actor=auth.actor, auth_role=auth.role)
        except ServiceError as e:
            conflict(e)

    @app.post("/models/promote")
    def promote(d: Decision, auth: AnalystAuth):
        try:
            return svc().promote(d.approved_by, d.reason, auth_actor=auth.actor, auth_role=auth.role)
        except ServiceError as e:
            conflict(e)

    @app.post("/models/reject")
    def reject(d: ActionRequest, auth: AnalystAuth):
        try:
            return svc().reject(d.requested_by, d.reason, auth_actor=auth.actor, auth_role=auth.role)
        except ServiceError as e:
            conflict(e)

    @app.post("/models/rollback")
    def rollback(d: ActionRequest, auth: AnalystAuth):
        try:
            return svc().rollback(d.requested_by, d.reason, auth_actor=auth.actor, auth_role=auth.role)
        except ServiceError as e:
            conflict(e)

    @app.get("/metrics")
    def metrics(_auth: AnalystAuth):
        return svc().metrics()

    @app.get("/audit")
    def audit(_auth: AnalystAuth, limit: int = 100):
        return svc().store.actions(limit)

    return app


app = create_app()
