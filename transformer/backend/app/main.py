"""FastAPI application entrypoint (Section 11)."""

from __future__ import annotations

from app.api.routes import router
from app.config import Settings, get_settings
from app.models.db import create_db_engine, init_db
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(title="TriageGrid API", version="0.1.0")

    engine = create_db_engine(cfg.db_path)
    session_local = init_db(engine)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_local = session_local

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": jsonable_encoder(exc.errors()),
                }
            },
        )

    app.include_router(router)
    return app


app = create_app()
