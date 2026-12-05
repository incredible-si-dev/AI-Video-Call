"""How the client talks to ``/api/*``: bearer token and TLS verification in one place."""
from __future__ import annotations

import ssl
from dataclasses import dataclass, field
from typing import Optional

from .settings import Settings

REJECTED_MESSAGE = "server rejected the token (HTTP 401): check STANDIN_API_TOKEN in .env"


class AuthRejected(RuntimeError):
    """The server answered 401. Retrying with the same token cannot help."""

    def __init__(self) -> None:
        super().__init__(REJECTED_MESSAGE)


@dataclass(frozen=True)
class ServerAccess:
    base_url: str
    token: str = field(default="", repr=False)
    ssl_context: Optional[ssl.SSLContext] = None  # always verifying; there is deliberately no way to turn it off

    @classmethod
    def from_settings(cls, settings: Settings) -> "ServerAccess":
        return cls(settings.server_url, settings.api_token, settings.ssl_context())

    def url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def request_kwargs(self) -> dict:
        """``headers`` (and ``ssl`` for https) to pass to every aiohttp request."""
        kwargs: dict = {"headers": self.headers(), "allow_redirects": False}
        if self.ssl_context is not None:
            kwargs["ssl"] = self.ssl_context
        return kwargs

    def raise_for_auth(self, status: int) -> None:
        if status == 401:
            raise AuthRejected()
