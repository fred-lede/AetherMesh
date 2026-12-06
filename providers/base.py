from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Iterable

logger = logging.getLogger("providers.base")


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: int | None = None,
        code: str = "provider_error",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.code = code


class ProviderAdapter(ABC):
    provider_name: str = "base"
    _stream_aborted: bool = False

    @abstractmethod
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def responses(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def stream(self, payload: dict[str, Any]) -> Iterable[dict[str, Any] | str]:
        raise NotImplementedError

    @abstractmethod
    def embeddings(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def rerank(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        raise NotImplementedError

    def abort_stream(self) -> None:
        """Abort any in-progress stream by closing the underlying HTTP connection.

        Called when the client disconnects mid-stream to release the worker.
        Adapters that read the response on a blocked thread should call
        ``super().abort_stream()`` before closing it, so the reader can tell a
        client cancel apart from a real provider failure. Default is no-op.
        """
        self._stream_aborted = True

    def _iter_response_lines(self, response: Any) -> Iterable[str]:
        """Yield provider stream lines; a socket closed by abort_stream() ends the stream.

        urllib3 reads through a file pointer that ``Response.close()`` clears, so
        closing the response from the router thread while a reader thread is
        blocked raises ``AttributeError``/``OSError`` inside ``iter_lines()``.
        """
        try:
            yield from response.iter_lines(decode_unicode=True)
        except (AttributeError, OSError) as exc:
            if self._stream_aborted:
                logger.info(
                    "%s stream ended after client disconnect: %s", self.provider_name, exc
                )
                return
            raise
