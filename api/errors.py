"""Error answers in the shape of OpenAI's API: {"error": {"message", "type", "param", "code"}}, for everything the server refuses or fails at."""
import logging
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class ApiError(ValueError):
    """A request the API refuses. `param` names the field at fault, `code` is a stable reason a program can test."""

    def __init__(self, status: int, message: str, param: Optional[str] = None, code: Optional[str] = None):
        super().__init__(message)
        self.status, self.message, self.param, self.code = status, message, param, code


def error_body(status: int, message: str, param: Optional[str] = None, code: Optional[str] = None) -> dict:
    return {"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error", "param": param, "code": code}}


def error_response(status: int, message: str, param: Optional[str] = None, code: Optional[str] = None, headers=None) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_body(status, message, param, code), headers=headers)


def _field(location) -> Optional[str]:
    """("body", "voice", "str") -> "voice"; ("body", 1) (the body is not JSON) -> None."""
    names = [part for part in location[1:] if isinstance(part, str)]
    return names[0] if names else None


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def refused(request: Request, e: ApiError):
        return error_response(e.status, e.message, e.param, e.code)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, e: StarletteHTTPException):  # unknown route, wrong method, ...
        return error_response(e.status_code, str(e.detail), headers=getattr(e, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, e: RequestValidationError):
        first = e.errors()[0]
        field = _field(first.get("loc", ()))
        reason = first.get("msg", "invalid value")
        return error_response(400, f"{field}: {reason}" if field else f"invalid request body: {reason}", field)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, e: Exception):
        logger.error("Unhandled exception: %s", e, exc_info=True)
        return error_response(500, str(e))
