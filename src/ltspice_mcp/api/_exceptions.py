"""Exceptions raised by the in-process Python API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from ltspice_mcp.errors import argument_hint, reply_error_code


class ApiError(Exception):
    """Base class for Python API failures."""


class ApiCallError(ApiError):
    """A call the operation refused: the Python API's one exception for a
    refusal, raised where a tool call answers with ``isError``.

    ``code`` is the refusal's code, always set; ``hint`` its recovery step, or
    None where the message names its way on (it is also a note on the
    exception, so a traceback shows it); ``payload`` the reply the tool call
    sends for the same refusal, as a result is (``SentResult``);
    ``suggestions`` the close names the refusal offers. ``str(exc)`` is the
    message. A refusal raised by the server carries that error as its
    ``__cause__``.
    """

    #: The code an instance of the class carries when no reply names one.
    default_code: ClassVar[str | None] = None

    def __init__(
        self,
        message: str,
        *,
        payload: Mapping[str, Any] | None = None,
        code: str | None = None,
        hint: str | None = None,
        suggestions: Sequence[Mapping[str, Any]] | None = None,
        commit_state: str | None = None,
    ) -> None:
        super().__init__(message)
        self.payload = dict(payload or {})
        error = self.payload.get("error")
        details = error if isinstance(error, Mapping) else self.payload
        found = code or reply_error_code(self.payload) or self.default_code
        if found is None:
            raise TypeError(f"{type(self).__name__} needs a code: every refusal has one")
        self.code: str = found
        said = self.payload.get("hint")
        if hint is None and isinstance(said, str) and said:
            # An empty hint, which a receipt always carries, says there is none.
            hint = said
        self.hint: str | None = hint or None
        offered = self.payload.get("suggestions") if suggestions is None else suggestions
        self.suggestions: list[dict[str, Any]] = (
            [dict(item) for item in offered] if isinstance(offered, Sequence) else []
        )
        self.commit_state = commit_state or details.get("commit_state")
        self.job_id = details.get("job_id", self.payload.get("job_id"))
        self.control_token = details.get(
            "control_token",
            self.payload.get("control_token"),
        )
        if self.hint is not None:
            self.add_note(self.hint)

    @classmethod
    def from_reply(cls, reply: Mapping[str, Any]) -> ApiCallError:
        """The exception of a refusal a reply states: a raised refusal's
        ``{error, code, hint?, suggestions?}`` (``errors.refusal``), or an
        enveloped reply whose ``error`` object carries the code and message.
        The class is the code's: ``invalid_arguments`` is an
        :class:`ApiValidationError`, ``internal_error`` an
        :class:`ApiInternalError`."""
        code = reply_error_code(reply)
        error = reply.get("error")
        message = error.get("message") if isinstance(error, Mapping) else error
        kind = {
            ApiValidationError.default_code: ApiValidationError,
            ApiInternalError.default_code: ApiInternalError,
        }.get(code, ApiCallError)
        if not issubclass(kind, cls):
            kind = cls
        return kind(str(message or "The operation refused the call"), payload=reply)


class ApiSessionError(ApiError):
    """The process cannot safely use or create the requested session."""


class ApiClosedError(ApiSessionError):
    """The API session is closing or has already closed."""


class ApiInterrupted(KeyboardInterrupt):
    """A caller interrupt occurred after an operation produced a durable handle."""

    def __init__(
        self,
        message: str = "API call interrupted",
        *,
        receipt: Mapping[str, Any] | None = None,
        job_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.receipt = dict(receipt) if receipt is not None else None
        receipt_job_id = (self.receipt or {}).get("job_id")
        self.job_id = job_id or (receipt_job_id if isinstance(receipt_job_id, str) else None)


class ApiInternalError(ApiCallError):
    """A fault of the server, not of the call: ``internal_error``, as a tool
    call answers it. The fault is the ``__cause__`` where one was raised."""

    default_code = "internal_error"


class ApiValidationError(ApiCallError, ValueError):
    """An argument an ``Api`` call takes but cannot use.

    A field the operation's model refuses, a value or a pair of values a
    result read, ``wait`` or a ``wait``/``detach`` control refuses, and a value
    a detached call cannot hand to its owner are all refused with this. The
    catalogue lookups ``reference()`` and ``guide()`` run no call and raise
    Python's own errors instead (``_reference.reference``).

    Its code is ``invalid_arguments``. ``tool`` names the tool whose reference
    lookup is the recovery step (``errors.argument_hint``); a read the Python
    API alone answers names none, and its message says what to pass.
    """

    default_code = "invalid_arguments"

    def __init__(
        self,
        message: str,
        *,
        tool: str | None = None,
        payload: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        if payload is None:
            payload = {"error": message, "code": self.default_code}
            if (hint := argument_hint(tool)) is not None:
                payload["hint"] = hint
        super().__init__(message, payload=payload, **fields)
