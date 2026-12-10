"""MCP server exposing search_knowledge, get_document_section and list_sources.

The team is derived only from the API key: the X-API-Key header on streamable-HTTP, or the
MCP_API_KEY environment variable on stdio. No tool takes a team argument.

Run:  python -m app.mcp_server --transport http   (default port 8000, path /mcp)
      python -m app.mcp_server --transport stdio  (needs MCP_API_KEY)
"""
import argparse
import os
import sys

from mcp.server.fastmcp import Context, FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from app import config
from app.audit import AuditLog
from app.auth import AuthError, Authenticator
from app.core.access import AccessLayer
from app.retrieval import Retriever, store

API_KEY_HEADER = "x-api-key"
UNAUTHORIZED = {"status": 401, "error": "Unauthorized"}


def build_access_layer() -> AccessLayer:
    from app.retrieval.models import CrossEncoderReranker, SentenceTransformerEmbedder
    retriever = Retriever(store.open_collection(), SentenceTransformerEmbedder(), CrossEncoderReranker())
    return AccessLayer(retriever, AuditLog())


def create_server(access: AccessLayer, auth: Authenticator, stdio_key: str | None = None) -> FastMCP:
    mcp = FastMCP("secure-knowledge-assistant", stateless_http=True)

    def team_for(ctx: Context) -> str:
        """Resolve the caller's team from the key only; raise on any auth failure."""
        request = ctx.request_context.request
        key = request.headers.get(API_KEY_HEADER) if request is not None else stdio_key
        try:
            return auth.authenticate(key)
        except AuthError:
            access.audit.record(None, "auth", "", "unauthorized")
            raise PermissionError("401 Unauthorized") from None

    @mcp.tool()
    def search_knowledge(query: str, ctx: Context) -> dict:
        """Search the knowledge base visible to your API key. Returns passages with citations."""
        return access.search(team_for(ctx), query)

    @mcp.tool()
    def get_document_section(doc_id: str, section: str, ctx: Context) -> dict:
        """Fetch one section of a document by doc_id and section id (e.g. "5.3") or heading slug."""
        return access.get_section(team_for(ctx), doc_id, section)

    @mcp.tool()
    def list_sources(ctx: Context) -> dict:
        """List the documents (latest versions only) visible to your API key."""
        return access.list_sources(team_for(ctx))

    return mcp


class ApiKeyMiddleware:
    """Reject HTTP requests with a missing, invalid or revoked X-API-Key with a 401."""

    def __init__(self, app, auth: Authenticator, audit: AuditLog):
        self.app, self.auth, self.audit = app, auth, audit

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request = Request(scope)
            try:
                self.auth.authenticate(request.headers.get(API_KEY_HEADER))
            except AuthError:
                self.audit.record(None, "auth", "", "unauthorized")
                response = JSONResponse(UNAUTHORIZED, status_code=401, headers={"WWW-Authenticate": "ApiKey"})
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def create_http_app(access: AccessLayer, auth: Authenticator):
    server = create_server(access, auth)
    return ApiKeyMiddleware(server.streamable_http_app(), auth, access.audit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Secure Knowledge Assistant MCP server")
    parser.add_argument("--transport", choices=["http", "stdio"], default="stdio")
    parser.add_argument("--host", default=config.MCP_HOST)
    parser.add_argument("--port", type=int, default=config.MCP_PORT)
    args = parser.parse_args()

    auth, access = Authenticator(), build_access_layer()
    if args.transport == "stdio":
        key = os.getenv("MCP_API_KEY")
        try:
            auth.authenticate(key)
        except AuthError:
            sys.exit("401 Unauthorized: set a valid MCP_API_KEY")
        create_server(access, auth, stdio_key=key).run("stdio")
    else:
        import uvicorn
        uvicorn.run(create_http_app(access, auth), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
