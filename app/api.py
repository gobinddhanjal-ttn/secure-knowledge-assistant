"""FastAPI service: POST /ask (X-API-Key), GET /health.

The team comes only from the API key. No CORS middleware is installed (browsers get no cross-origin access).

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000
"""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from app import config
from app.agent.graph import KnowledgeAgent
from app.agent.llm import llm_from_env
from app.audit import AuditLog
from app.auth import AuthError, Authenticator

log = logging.getLogger("app.api")


class AskRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        if len(value) > config.MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {config.MAX_QUESTION_CHARS} characters")
        return value


class Citation(BaseModel):
    doc_title: str
    doc_id: str
    section: str
    version: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


def build_agent() -> KnowledgeAgent:
    from app.mcp_server import build_access_layer
    return KnowledgeAgent(build_access_layer(), llm_from_env())


def create_app(agent: KnowledgeAgent | None = None, auth: Authenticator | None = None,
               audit: AuditLog | None = None) -> FastAPI:
    """Pass an agent/auth/audit for tests; otherwise they are built on startup (models load once)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.auth = auth or Authenticator()
        app.state.agent = agent or build_agent()
        app.state.audit = audit or getattr(app.state.agent.access, "audit", None) or AuditLog()
        log.info("agent mode: %s", app.state.agent.mode)
        yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError) -> JSONResponse:
        app.state.audit.record(None, "ask", "", "invalid_input")  # never echo or log the rejected input
        return JSONResponse({"detail": "Invalid request: send {\"question\": \"...\"} (1-%d characters)"
                             % config.MAX_QUESTION_CHARS}, status_code=422)

    def team_from_key(x_api_key: str | None = Header(default=None)) -> str:
        try:
            return app.state.auth.authenticate(x_api_key)
        except AuthError:
            app.state.audit.record(None, "auth", "", "unauthorized")
            raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "ApiKey"})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": app.state.agent.mode}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, team: str = Depends(team_from_key)) -> AskResponse:
        result = app.state.agent.ask(team, body.question)
        app.state.audit.record(team, "ask", body.question, result["outcome"])
        return AskResponse(answer=result["answer"], citations=result["citations"])

    return app


app = create_app()
