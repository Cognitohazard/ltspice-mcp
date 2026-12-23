"""Tier-1 synchronous methods over the consolidated tool operations."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import json
import math
import numbers
import os
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar, cast, get_args, get_origin

from pydantic import BaseModel, ValidationError

from ltspice_mcp.api import _detach, _reference
from ltspice_mcp.api._exceptions import (
    ApiCallError,
    ApiError,
    ApiInternalError,
    ApiInterrupted,
    ApiValidationError,
)
from ltspice_mcp.api._primitives import (
    DeviceOpPoints,
    LogResult,
    RawResult,
    load_device_op_points,
    load_log_section,
    load_raw_result,
    measurements_of,
)
from ltspice_mcp.errors import (
    ENVELOPED_OPERATIONS,
    LTSpiceMCPError,
    decided_reply,
    invalid_arguments,
    refusal,
    reply_error_code,
    state_reading_on,
)
from ltspice_mcp.lib import experiment_store, parser_service, services
from ltspice_mcp.lib.continuation import Unfilled, cancel_call, is_paging_argument, python_call
from ltspice_mcp.lib.device_names import path_text
from ltspice_mcp.lib.format import cut_to_time_left, parse_spice_value
from ltspice_mcp.lib.job_types import TERMINAL_STATUSES
from ltspice_mcp.lib.log_types import LogSectionName
from ltspice_mcp.lib.model_fields import (
    field_name,
    models_in,
    strip_annotated,
)
from ltspice_mcp.lib.raw_parser import OTHER_RAW_KINDS, OtherRawKind
from ltspice_mcp.state import SessionState

#: The simulators a caller can name as the writer of a file, as the tools'
#: ``dialect`` does.
Dialect = Literal["ltspice", "ngspice", "qspice", "xyce"]

if TYPE_CHECKING:
    from mcp import types

    from ltspice_mcp.tools import (
        analyze,
        experiments,
        inspect_tools,
        jobs,
        schematic_edit,
        verify,
    )
else:
    # Deferred imports (PEP 562-style proxies): the tool modules pull the MCP
    # SDK and the analysis chain — over a second of import an Api() that only
    # reads raws never needs. Each proxy resolves its module on first
    # attribute access; the TYPE_CHECKING branch above keeps pyright's view
    # identical to eager imports. Pinned by the cold-subprocess test in
    # tests/test_api_reference.py.
    class _DeferredModule:
        def __init__(self, dotted: str) -> None:
            self._dotted = dotted

        def __getattr__(self, name: str) -> Any:
            # Resolved on EVERY access, never cached: a cached attribute
            # would pin the value seen first and silently bypass a later
            # monkeypatch on the real module. After the first import this
            # is a sys.modules dict hit plus a getattr.
            module = import_module(self._dotted)
            ensure_method_docs()
            return getattr(module, name)

    analyze = _DeferredModule("ltspice_mcp.tools.analyze")
    experiments = _DeferredModule("ltspice_mcp.tools.experiments")
    inspect_tools = _DeferredModule("ltspice_mcp.tools.inspect_tools")
    jobs = _DeferredModule("ltspice_mcp.tools.jobs")
    schematic_edit = _DeferredModule("ltspice_mcp.tools.schematic_edit")
    verify = _DeferredModule("ltspice_mcp.tools.verify")

_T = TypeVar("_T")
_ModelT = TypeVar("_ModelT", bound=BaseModel)

#: One operation's automatic mode: the complete result, assembled from as many
#: handler pages as it takes.
_Collector = Callable[[Any, SessionState], Coroutine[Any, Any, dict[str, Any]]]

#: Whether a call may be cancelled, either fixed or decided from its request.
_CancelPolicy = bool | Callable[[Any], bool]


def _validation_error(
    operation: str,
    exc: ValidationError,
    state: SessionState,
) -> ApiValidationError:
    from ltspice_mcp.tools.reference_index import validation_error_detail

    detail = validation_error_detail(operation, exc, field_owners=state.field_owners)
    refused = ApiCallError.from_reply(invalid_arguments(operation, detail))
    assert isinstance(refused, ApiValidationError)
    return refused


def _validate(
    operation: str,
    model: type[_ModelT],
    arguments: Mapping[str, Any],
    state: SessionState,
) -> _ModelT:
    try:
        return model.model_validate(dict(arguments))
    except ValidationError as exc:
        raise _validation_error(operation, exc, state) from None


def _note_caller_request(model: type[BaseModel], arguments: Mapping[str, Any]) -> None:
    """Give the operation's event the request as the caller wrote it.

    Validated here, before the operation rewrites its arguments: the
    automatic mode drops presentation controls the caller sent and submits
    with ``execution.wait_s=0`` the caller did not, and the event names what
    the caller set. Validated only when the event would be written; arguments
    that do not validate leave the event's names null, as a refused tool call's
    are, and the operation reports them itself.
    """
    from ltspice_mcp.lib.observability import events_enabled, note_request

    if not events_enabled():
        return
    try:
        request = model.model_validate(copy.deepcopy(dict(arguments)))
    except Exception:
        return
    note_request(request)


#: Set while an operation call runs, and while a method that is no operation
#: of its own (``wait``) runs operations for its caller: an operation called
#: inside it writes no event, so one call of the caller's is counted once.
_INSIDE_OPERATION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "api_inside_operation", default=False
)


@contextlib.contextmanager
def _inside_operation() -> Iterator[None]:
    token = _INSIDE_OPERATION.set(True)
    try:
        yield
    finally:
        _INSIDE_OPERATION.reset(token)


def _counted_by_caller(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``method`` with the operations it calls writing no event."""

    @functools.wraps(method)
    def counted(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with _inside_operation():
            return method(*args, **kwargs)

    return counted


#: What the automatic mode says about each class of wire-only control. The two
#: presentation controls are dropped and the drop is reported in the result's
#: ``warnings``: neither participates in a request's identity (the
#: fingerprint excludes them), so an MCP call replayed through this door with
#: them still attached is the same request. A paging control is refused,
#: because ``raw_page=True`` is its remedy and a silent drop would change what
#: the caller gets.
_DOOR_REMEDIES: dict[str, str] = {
    "budget": (
        "budget ignored: it is MCP's presentation cap, and the Python API returns complete results"
    ),
    "dwell": (
        "execution.wait_s ignored: it is MCP's response dwell, and the Python API "
        "blocks until the job is done (wait=False for a receipt, or api.wait(job_id))"
    ),
    "paging": (
        "pagination controls belong to a single handler page; the Python API collects "
        "every page — remove them, or pass raw_page=True to drive paging yourself"
    ),
}
_DROPPED_CLASSES = frozenset({"budget", "dwell"})


def _control_class(path: tuple[str, ...]) -> str | None:
    """Which refusal class a field of an operation's model falls in, if any."""
    key = path[-1]
    if key == "budget":
        return "budget"
    if path == ("execution", "wait_s"):
        return "dwell"
    if is_paging_argument(key):
        return "paging"
    return None


@functools.cache
def _controls(model: type[BaseModel]) -> dict[tuple[str, ...], tuple[str, frozenset[type]]]:
    """Every argument path of ``model`` that is a wire-only control: its class,
    and the models that declare it as a field of their own.

    Read off the model's own fields, so a control is something the operation
    declares: a key the caller supplies as data, such as a parameter named
    ``budget`` or ``bias_cursor`` in an ``assign`` variation, is never one.
    A list item adds no segment, as in :func:`_held_fields`. A model that
    routes to variants (the jobs actions) contributes each variant's fields.
    """
    found: dict[tuple[str, ...], tuple[str, frozenset[type]]] = {}

    def walk(current: type[BaseModel], prefix: tuple[str, ...], seen: frozenset[type]) -> None:
        for name, field in current.model_fields.items():
            for spelled in dict.fromkeys((name, field_name(current, name, field))):
                path = (*prefix, spelled)
                kind = _control_class(path)
                if kind is not None:
                    holders = found[path][1] if path in found else frozenset()
                    found[path] = (kind, holders | {current})
                for nested in models_in(field.annotation):
                    if nested not in seen:
                        walk(nested, path, seen | {nested})

    # Its own variants only: an action model inherits the attribute naming all of them.
    for variant in (model, *model.__dict__.get("VARIANTS", ())):
        walk(variant, (), frozenset({variant}))
    return found


def _control_paths(model: type[BaseModel]) -> dict[tuple[str, ...], str]:
    """Every argument path of ``model`` that is a wire-only control, and its class."""
    return {path: kind for path, (kind, _holders) in _controls(model).items()}


def _could_be(holder: Any, model: type[BaseModel]) -> bool:
    """Whether ``holder`` could be an instance of ``model`` by its tag: a
    field of ``model`` typed as a ``Literal`` (an item's ``kind``) that
    ``holder`` sets to another value rules it out."""
    if not isinstance(holder, Mapping):
        return True
    for name, field in model.model_fields.items():
        if get_origin(strip_annotated(field.annotation)) is not Literal:
            continue
        spelled = field_name(model, name, field)
        tag = holder.get(spelled, holder.get(name, _UNSET))
        if tag is not _UNSET and tag not in get_args(strip_annotated(field.annotation)):
            return False
    return True


_UNSET = object()


def _held_fields(
    value: Any, path: tuple[str, ...] = (), holders: frozenset[int] = frozenset()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Every field path in ``value``, with the object that holds the field.
    A list item adds no segment. A value that holds itself is walked once:
    the operation's model refuses it, as the detached hand-off does, and the
    walk must end so that either can. ``holders`` are the containers that
    hold ``value``."""
    if id(value) in holders:
        return
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            child_path = (*path, str(raw_key))
            yield child_path, value
            yield from _held_fields(child, child_path, holders | {id(value)})
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            yield from _held_fields(child, path, holders | {id(value)})


def _enforce_auto_door(arguments: Any, model: type[BaseModel], tool: str) -> list[str]:
    """Apply the automatic mode's rules to one call's arguments, in place.

    Presentation controls (``budget``, ``execution.wait_s``) are removed and
    the removal comes back as warnings for the result; a paging control raises.
    Only ``model``'s own control fields count, and only where the object that
    holds one could be a model that declares it: a ``cursor`` in an
    ``inspect`` query of another kind is no control but a removed argument,
    which the operation's own validation refuses, naming what replaced it.
    """
    controls = _controls(model)
    rejected: dict[str, list[str]] = {}
    dropped: list[str] = []
    # Collected before any removal: the walk yields from the dict it reads.
    for path, holder in list(_held_fields(arguments)):
        control = controls.get(path)
        if control is None:
            continue
        kind, declared_by = control
        if not any(_could_be(holder, declaring) for declaring in declared_by):
            continue
        if kind in _DROPPED_CLASSES:
            _remove_field(arguments, path)
            dropped.append(f"{path_text(path)}: {_DOOR_REMEDIES[kind]}")
        else:
            rejected.setdefault(kind, []).append(path_text(path))
    if rejected:
        parts = [
            f"{', '.join(dict.fromkeys(fields))}: {_DOOR_REMEDIES[kind]}"
            for kind, fields in rejected.items()
        ]
        raise ApiValidationError(
            "Wire-only control(s) are not accepted in automatic mode. " + "; ".join(parts),
            tool=tool,
        )
    return dropped


def _remove_field(arguments: Any, path: tuple[str, ...]) -> None:
    node = arguments
    for key in path[:-1]:
        node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            return
    if isinstance(node, dict):
        node.pop(path[-1], None)


def _with_warnings(payload: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    """The payload with the automatic mode's drops appended to its warnings."""
    if warnings:
        existing = payload.get("warnings")
        payload["warnings"] = [*existing, *warnings] if isinstance(existing, list) else warnings
    return payload


async def _through_auto_door(
    coroutine: Coroutine[Any, Any, _T],
    tool: str,
    request: BaseModel,
    state: SessionState,
) -> _T:
    """Run one automatic-mode coroutine with the interface marked for the handlers,
    with ``tool``'s reply fields named, as its MCP replies name them, and with
    any circuit file it reads as 8-bit text, and any job whose status it reads
    as last read, stated as a tool call states them.

    The circuit the validated ``request`` names is noticed first, as a tool
    call notices it (``notice_circuit``).

    Marked inside the coroutine, not around the ``_call`` that marshals it: the
    handlers read both from the session loop's task context, and a set on the
    calling thread would never reach it.
    """
    # Deferred with the tool modules.
    from ltspice_mcp.lib import pointers
    from ltspice_mcp.lib.encoding import recording_eight_bit_reads
    from ltspice_mcp.lib.job_registry import recording_unread_records
    from ltspice_mcp.tools._base import (
        automatic_door,
        call_statement,
        notice_circuit,
        replying_as,
        state_reading,
    )

    with (
        automatic_door(),
        pointers.collecting(),
        replying_as(tool),
        recording_eight_bit_reads() as opened,
        recording_unread_records() as unread_opened,
    ):
        try:
            await notice_circuit(request, state)
            result = await coroutine
        except ApiCallError as exc:
            if (opened or unread_opened) and isinstance(exc.payload, dict):
                exc.payload = state_reading(exc.payload, tool)
            raise
        except LTSpiceMCPError as exc:
            if opened or unread_opened:
                state_reading_on(exc, call_statement())
            raise
        if (opened or unread_opened) and isinstance(result, dict):
            return state_reading(result, tool)
        return result


def _refused(payload: Any) -> None:
    """Raise the refusal ``payload`` states, a reply of one of the six
    operations: a reply that carries a call-level error code is a refusal and
    only it (``errors.reply_error_code``), as a tool call sets ``isError``."""
    if isinstance(payload, Mapping) and reply_error_code(payload) is not None:
        raise ApiCallError.from_reply(payload)


def _unwrap(result: types.CallToolResult, operation: str) -> dict[str, Any]:
    """The payload of one handler result of ``operation``, or the refusal it
    states, decided as the tool call decides it (``errors.decided_reply``)."""
    structured = result.structured_content
    if not isinstance(structured, Mapping):
        raise ApiInternalError("The operation's response did not contain structuredContent")
    payload, refused = decided_reply(
        operation, copy.deepcopy(dict(structured)), marked_error=bool(result.is_error)
    )
    if refused:
        raise ApiCallError.from_reply(payload)
    return payload


async def _polling_wait(request: Any, state: SessionState) -> Any:
    """A ``jobs`` wait as the API's own polling calls it: no caller reads the
    page, so it sends every standing note in full and remembers none."""
    from ltspice_mcp.tools._base import notes_in_full

    with notes_in_full():
        return await jobs.handle_jobs(request, state)


async def _handler_page(
    handler: Any,
    model: BaseModel,
    state: SessionState,
    operation: str,
) -> dict[str, Any]:
    return _unwrap(await handler(model, state), operation)


def _collector_error(
    receipt: Mapping[str, Any], exc: BaseException, state: SessionState
) -> ApiCallError:
    """The refusal of a collection that failed after the job was submitted:
    coded as the failure is (``errors.refusal``), carrying the receipt, whose
    job exists (``commit_state`` committed), and the failure as its
    ``__cause__``: the error the collection raised, not the refusal
    ``_marshal`` made of it."""
    cause = exc
    if isinstance(exc, ApiCallError):
        code, message, hint = exc.code, str(exc), exc.hint
        if isinstance(exc.__cause__, Exception):
            cause = exc.__cause__
    else:
        refused = refusal(
            exc, operation="run_experiments", sandbox_guidance=state.sandbox_guidance, served=None
        )
        code, message, hint = refused["code"], refused["error"], refused.get("hint")
    error = ApiCallError(
        f"Result collection failed after durable submission: {message}",
        payload=receipt,
        code=code,
        # The failure's own step, or none: not the receipt's hint.
        hint=hint or "",
        commit_state="committed",
    )
    error.__cause__ = cause
    return error


async def _complete_run_receipt(
    receipt: Mapping[str, Any],
    request: experiments.RunExperimentsInput,
    state: SessionState,
) -> dict[str, Any]:
    job_id = receipt.get("job_id")
    if not isinstance(job_id, str):
        return copy.deepcopy(dict(receipt))
    job = await services.resolve_job_async(job_id, state)
    control_token = receipt.get("control_token")
    snapshot = await experiments.snapshot_receipt_live(
        job,
        state,
        control_token=control_token if isinstance(control_token, str) else None,
    )
    analysis_fields = (
        request.analyze.include.fields
        if request.analyze is not None and request.analyze.include is not None
        else None
    )
    data = experiments.render_receipt_snapshot(
        snapshot,
        control_token=control_token if isinstance(control_token, str) else None,
        provenance=request.provenance,
        run_fields=request.run_fields,
        analysis_fields=analysis_fields,
    )
    # The job's complete answer, every run row, read from the record, which
    # knows only what happened to it, how its decks were read included
    # (``encoding.job_reading_observations``). Whether THIS call replayed is
    # on the handler's receipt and nowhere else, so it is carried across.
    data["replayed"] = bool(receipt.get("replayed"))
    return experiments.finalize_receipt(data)


def _note_process_owned_job(receipt: dict[str, Any]) -> dict[str, Any]:
    """Say, on the receipt itself, that this job dies with the interpreter.

    ``Api.close()`` shuts the session down, which stops every job this process
    runs, and each then reads ``interrupted``. A ``wait=False`` receipt
    otherwise looks exactly like a durable submission, and the loss is silent —
    the caller learns of it only when a later status read reports the job
    interrupted. The contract states the rule; this is the same rule at the
    point of use.
    """
    if receipt.get("status") in TERMINAL_STATUSES:
        return receipt
    observations = receipt.setdefault("observations", [])
    if isinstance(observations, list):
        observations.append(
            {
                "code": "process_owned_job",
                "kind": "lifecycle",
                "detail": (
                    "This job is run by this Api's session and is interrupted "
                    "when the Api closes (including at the end of a 'with' block or "
                    "when the interpreter exits). Wait for it in this process, or "
                    "submit work that must outlive the interpreter through a "
                    "long-lived server."
                ),
            }
        )
    return receipt


def _note_detached_owner(
    receipt: dict[str, Any],
    *,
    owner_pid: int,
    log_file: Path,
) -> dict[str, Any]:
    """Say who owns this job now, and where that process writes.

    The receipt was rendered by the detached owner, so it carries that
    process's ``process_owned_job`` note — true there and misleading here,
    where "this Api's session" is the caller's and does not run the job. One
    fact replaces the other rather than sitting beside it.

    A detached call carrying a ``request_id`` that already ran to completion
    replays that job, and the pid on its record is a process that exited when
    the job did. Telling the caller that pid is supervising the job and can be
    cancelled is an instruction it may act on — worse still if the pid has
    since been recycled — so the terminal case says what is actually true.
    """
    observations = receipt.get("observations")
    if not isinstance(observations, list):
        observations = []
        receipt["observations"] = observations
    job_id = receipt.get("job_id")
    job: str | Unfilled = job_id if isinstance(job_id, str) else Unfilled("job_id")

    def call(action: str, **extra: Any) -> str:
        return python_call("jobs", {"action": action, "job_id": job, **extra})

    cancel = call("cancel", control_token=Unfilled("its control_token"))
    if receipt.get("status") in TERMINAL_STATUSES:
        detail = (
            f"This job is already terminal. Pid {owner_pid} is the process its "
            "record names as having run it; nothing is supervising it now and "
            "there is nothing to cancel. Read its results with "
            f"{call('status')}, {call('runs')} or api.analyze_results by job_id. The "
            "process this call spawned to look the job up wrote its console "
            f"output to {log_file}."
        )
    else:
        token = receipt.get("control_token")
        hint = receipt.get("hint")
        # A receipt whose hint already names the call that cancels the job
        # (a job running on with findings) names it once.
        stop = (
            ""
            if isinstance(token, str)
            and isinstance(hint, str)
            and cancel_call(job, token) in hint
            else f", and stop it with {cancel}"
        )
        detail = (
            f"This job is owned by a detached process (pid {owner_pid}) that "
            "supervises it until it is terminal. This Api's session does not "
            "run it, so closing the Api or exiting the interpreter does not "
            f"stop it. Read it back with {call('status')} or {call('wait')}{stop}. "
            f"The owner's console output is at {log_file}."
        )
    experiment_store.replace_code(
        observations,
        "process_owned_job",
        {
            "code": "detached_owner",
            "kind": "lifecycle",
            "detail": detail,
            "evidence": {"owner_pid": owner_pid, "log_file": str(log_file)},
        },
    )
    return receipt


def _submitted_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """The same arguments with the wire dwell removed.

    The API always submits with ``execution.wait_s=0`` — the dwell is a
    presentation constant this interface rejects as caller input — and the
    detached owner submits the same way, so the two produce the same
    idempotency fingerprint for the same call.
    """
    execution = arguments.get("execution")
    if execution is None:
        arguments["execution"] = {"wait_s": 0}
    elif isinstance(execution, Mapping):
        arguments["execution"] = {**execution, "wait_s": 0}
    return arguments


async def _record_owner_pid(receipt: Mapping[str, Any], state: SessionState) -> int | None:
    """The pid recorded on the job's own record, or None if it names no job.

    Read from the record rather than taken from the process just spawned: an
    idempotent replay hands back a job somebody else already owns, and naming
    the wrong process as its owner is worse than naming none.
    """
    job_id = receipt.get("job_id")
    if not isinstance(job_id, str):
        return None
    job = await services.resolve_job_async(job_id, state)
    owner_pid = getattr(job, "owner_pid", None)
    return owner_pid if isinstance(owner_pid, int) and owner_pid > 0 else None


async def _collect_analysis(
    request: analyze.AnalyzeResultsInput,
    state: SessionState,
) -> dict[str, Any]:
    # One evaluation gives every recipe, every row and every failure.
    return await analyze.complete_analysis(request, state)


async def _collect_inspect(
    request: inspect_tools.InspectInput,
    state: SessionState,
) -> dict[str, Any]:
    """Every query of the batch computed once, each answer whole: the
    automatic mode presents with no target, so no list is cut."""
    return await inspect_tools.evaluate_inspect(request, state)


async def _collect_jobs(
    request: jobs.JobsInput,
    state: SessionState,
) -> dict[str, Any]:
    """Collect one jobs action: the whole circuit list, or a complete receipt.

    One evaluation, rendered complete. The MCP renders the same
    evaluation as a page — MCP and the Python API differ by that presentation argument and
    by nothing else, so neither can report a job the other did not read.
    """
    return jobs.complete_jobs_data(await jobs.evaluate_jobs(request, state))


async def _collect_edit_schematic(
    request: schematic_edit.EditSchematicInput,
    state: SessionState,
) -> dict[str, Any]:
    result = await schematic_edit.evaluate_edit_schematic(request, state)
    return schematic_edit.complete_edit_schematic_data(result, request)


async def _collect_verify_circuit(
    request: verify.VerifyCircuitInput,
    state: SessionState,
) -> dict[str, Any]:
    result = await verify.evaluate_verify_circuit(request, state)
    return copy.deepcopy(result.data)


def _resolve_cancel(policy: _CancelPolicy, request: BaseModel) -> bool:
    return policy(request) if callable(policy) else policy


_P = ParamSpec("_P")
_R = TypeVar("_R")


#: The options of the API's own that an operation takes beside the tool's
#: arguments, with their defaults: an operation's event names those a call set.
_API_CONTROLS: dict[str, bool] = {"raw_page": False, "wait": True, "detach": False}


class _CataloguedMethod:
    # A method whose docstring and signature come from the catalogue on first
    # read. Rendering them needs the tool models (0.7 s and the mcp import the
    # cold boot must not pay), so ``help()`` and ``inspect.signature`` pay it on
    # demand — they are the first things a caller tries on an unfamiliar API —
    # and an operation call pays it anyway. No class docstring: ``__doc__`` is
    # the property below.

    def __init__(self, function: Callable[..., Any]) -> None:
        self.__func__ = function
        self.__name__ = function.__name__
        self.__qualname__ = function.__qualname__
        self.__module__ = function.__module__

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        return self if instance is None else MethodType(self, instance)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the operation and return its result, or raise its error, as the
        tool's reply sends it: without the fields that say nothing
        (``lib/reply_fields.py``), so a script and a tool call read one shape.
        This is the one place the API applies the rule; a raw page already is a
        sent reply."""
        from ltspice_mcp.lib.observability import capturing_request, emit_api_event
        from ltspice_mcp.tools._base import as_sent  # an operation call pays the import anyway

        if _INSIDE_OPERATION.get():
            # Its own holder, which nothing reads: the request this call
            # validates must not fill the record of the call it runs inside.
            with capturing_request():
                return self._run(as_sent, args, kwargs)
        with _inside_operation():
            return self._counted(as_sent, emit_api_event, capturing_request, args, kwargs)

    def _run(self, as_sent: Callable[..., Any], args: Any, kwargs: dict[str, Any]) -> Any:
        # Every result and error payload leaves here as a SentResult, which
        # answers a declared field the reply left out with its empty value
        # (api/_result.py). A raw page already is a sent reply.
        from ltspice_mcp.api._result import sent_result  # noqa: TID251 - the one place a result is wrapped

        sent = (lambda value, _tool: value) if kwargs.get("raw_page") else as_sent
        try:
            result = sent(self.__func__(*args, **kwargs), self.__name__)
            _refused(result)
            return sent_result(result, self.__name__)
        except ApiCallError as exc:
            exc.payload = sent_result(sent(exc.payload, self.__name__), self.__name__)
            raise

    def _counted(
        self,
        as_sent: Callable[..., Any],
        emit_api_event: Callable[..., None],
        capturing_request: Callable[[], contextlib.AbstractContextManager[list[BaseModel]]],
        args: Any,
        kwargs: dict[str, Any],
    ) -> Any:
        """Run the operation and write its one event (``lib/observability``)."""
        started = time.monotonic()
        outcome: Literal["ok", "error", "cancelled", "raised"] = "raised"
        code: str | None = None
        with capturing_request() as request:
            try:
                result = self._run(as_sent, args, kwargs)
            except ApiCallError as exc:
                outcome, code = "error", exc.code
                raise
            except KeyboardInterrupt:
                outcome = "cancelled"
                raise
            else:
                outcome = "ok"
                return result
            finally:
                emit_api_event(
                    self.__name__,
                    time.monotonic() - started,
                    outcome,
                    code,
                    request[0] if request else None,
                    (
                        name
                        for name, default in _API_CONTROLS.items()
                        if isinstance(kwargs.get(name), bool) and kwargs[name] is not default
                    ),
                )

    @property
    def __signature__(self) -> inspect.Signature:  # type: ignore[override]
        ensure_method_docs()
        return inspect.signature(self.__func__)

    @property
    def __doc__(self) -> str | None:  # type: ignore[override]
        ensure_method_docs()
        return self.__func__.__doc__


def catalogued(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Mark an operation method: its help and signature come from the catalogue."""
    return cast(Callable[_P, _R], _CataloguedMethod(function))


class ApiMethodsMixin(ABC):
    """Public consolidated methods mixed into :class:`ltspice_mcp.api.Api`."""

    _state: SessionState
    #: The constructor arguments a detached owner is given so it opens the same
    #: session this one opened.
    _boot: _detach.DetachedBoot
    #: Owners spawned by this session. Held only so the finished ones can be
    #: reaped; a running one is never waited on.
    _detached_children: list[subprocess.Popen[bytes]]
    #: The ``time.monotonic()`` by which every blocking wait ends, or None;
    #: set by ``_waits_ending_at``.
    _waits_end_at: float | None = None

    @contextlib.contextmanager
    def _waits_ending_at(self, deadline: float | None) -> Iterator[None]:
        """End every blocking wait made inside the block by ``deadline``.

        ``run_code``'s worker sets it just before a snippet's ``timeout_s``. A
        wait still going then raises ``ApiInterrupted`` naming its job, which
        keeps running, and the snippet ends on its own. Otherwise the timeout
        interrupts the snippet, and on Windows it kills the worker, taking the
        jobs it owns with it.
        """
        previous, self._waits_end_at = self._waits_end_at, deadline
        try:
            yield
        finally:
            self._waits_end_at = previous

    def _dwell(self, requested_s: float) -> tuple[float, bool]:
        """How long a wait asked to block ``requested_s`` may block, and
        whether the time a snippet has left (``_waits_ending_at``) set it.

        The one reader of ``_waits_end_at``: a ``jobs`` wait, which ``wait``
        polls with, and a resume's dwell ask it through ``_dispatch``. Outside
        a snippet the request stands. A caller passes the request already
        bounded by its action's cap, so a wait the cap holds is held, and said
        so, by the tool, as on a tool call.
        """
        if self._waits_end_at is None:
            return requested_s, False
        left = max(0.0, self._waits_end_at - time.monotonic())
        return (left, True) if left < requested_s else (requested_s, False)

    def _bounded_dwell(self, request: _ModelT) -> tuple[_ModelT, float | None]:
        """``request`` with a ``jobs`` wait's or a resume's ``wait_s`` cut to
        the time the snippet has left (``_dwell``), and the ``wait_s`` asked
        when it was cut, else None."""
        if isinstance(request, jobs.JobsWaitInput):
            cap = experiments.JOBS_WAIT_CAP_S
        elif isinstance(request, jobs.JobsResumeInput):
            cap = experiments.SUBMISSION_DWELL_CAP_S
        else:
            return request, None
        dwell, cut = self._dwell(min(request.wait_s, cap))
        if not cut:
            return request, None
        return request.model_copy(update={"wait_s": dwell}), request.wait_s

    @staticmethod
    def reference(op: str | None = None) -> str:
        """Print the argument catalogue: the six-op index, or one op's tree.

        ``reference()`` lists the operations; ``reference('edit_schematic')``
        gives that operation's whole argument tree — every field with its type,
        default, enum members and union branches written out, nested models
        flattened onto dotted paths, and a worked example. Generated from the
        models the call validates against, so it says what will be accepted.

        A static method deliberately: reading the catalogue must not require a
        session, so ``Api.reference('inspect')`` works before anything is
        opened and without taking this process's single session lease.
        """
        return _reference.reference(op)

    @staticmethod
    def guide(section: str | None = None, heading: str | None = None) -> str:
        """Return the guide: its core and index, one section, or one heading of it.

        ``guide()`` is the core a session reads first — how to work here,
        Python or tools, the rules that cause silent errors — ending in an index
        of the topic sections and task playbooks. ``guide('ltspice')`` or
        ``guide('bench-craft')`` returns one of them, and
        ``guide('schematics', heading='MOSFET orientation conventions')`` one
        heading of a section, down to the next heading of its level, matched
        whatever its case. The same text ``inspect(queries=[{'kind': 'guide'}])`` serves over
        MCP.

        A static method for the same reason as :meth:`reference`: reading the
        guide must not require a session.
        """
        from ltspice_mcp.lib import guide as _guide

        return _guide.read(section, heading)

    @abstractmethod
    def _check_process_and_thread(self) -> None:
        """Reject calls from an inherited process or the private loop thread."""

    @abstractmethod
    def _call(
        self,
        coroutine: Coroutine[Any, Any, _T],
        *,
        cancelable: bool = False,
        cancel_on_interrupt: bool = False,
        preserve_interrupt: bool = False,
    ) -> _T:
        """Marshal one coroutine onto the private loop."""

    def _marshal(
        self,
        coroutine: Coroutine[Any, Any, _T],
        *,
        operation: str,
        cancelable: bool = False,
        cancel_on_interrupt: bool = False,
        preserve_interrupt: bool = False,
    ) -> _T:
        """Marshal one call into the session.

        A relative path argument is taken where a tool call takes it
        (``SessionState.relative_base``): ``ServerConfig`` anchored the working
        directory and the sandbox when the session opened, so
        ``Api(working_dir=D)`` plus a bare ``"opamp2.asc"`` names
        ``D/opamp2.asc`` without a rule of the API's own.

        Whatever the call of ``operation`` raises is the refusal a tool call
        answers for it (``errors.refusal``, or ``errors.invalid_arguments`` for
        a model the operation validates inside), raised as an
        :class:`ApiCallError` whose ``__cause__`` is the error: its code, its
        message and its recovery step, which is also a note on the exception.
        An ``ApiError`` passes as it is, and an interrupt is never a refusal.
        """
        try:
            return self._call(
                coroutine,
                cancelable=cancelable,
                cancel_on_interrupt=cancel_on_interrupt,
                preserve_interrupt=preserve_interrupt,
            )
        except ApiError:
            raise
        except Exception as exc:
            # A model that a tool validates inside is that tool's argument
            # fault; any other operation's is a fault of the server.
            if isinstance(exc, ValidationError) and operation in ENVELOPED_OPERATIONS:
                raise _validation_error(operation, exc, self._state) from exc
            raise ApiCallError.from_reply(
                refusal(
                    exc,
                    operation=operation,
                    sandbox_guidance=self._state.sandbox_guidance,
                    served=None,
                )
            ) from exc

    def _dispatch(
        self,
        name: str,
        model: type[_ModelT],
        handler: Any,
        collector: _Collector,
        *,
        raw_page: bool,
        arguments: Mapping[str, Any],
        cancelable: _CancelPolicy = False,
        cancel_on_interrupt: _CancelPolicy = False,
    ) -> dict[str, Any]:
        """Validate one operation's arguments and marshal its chosen mode.

        ``raw_page`` selects a single handler page over the collected result and
        is also what admits the wire-only controls the automatic mode rejects.
        """
        self._check_process_and_thread()
        _note_caller_request(model, arguments)
        dropped = [] if raw_page else _enforce_auto_door(arguments, model, name)
        request, cut_from = self._bounded_dwell(
            _validate(name, model, arguments, self._state)
        )
        coroutine = (
            _handler_page(handler, request, self._state, name)
            if raw_page
            else _through_auto_door(collector(request, self._state), name, request, self._state)
        )
        payload = self._marshal(
            coroutine,
            cancelable=_resolve_cancel(cancelable, request),
            cancel_on_interrupt=_resolve_cancel(cancel_on_interrupt, request),
            operation=name,
        )
        if cut_from is not None:
            if isinstance(request, jobs.JobsResumeInput):
                # The resume is committed and its receipt carries the child's
                # control token, which no later read discloses: it is returned.
                dropped = [*dropped, cut_to_time_left("wait_s", cut_from, request.wait_s, "s")]
            elif payload.get("timed_out"):
                assert isinstance(request, jobs.JobsWaitInput)
                raise ApiInterrupted(
                    f"The wait for job {request.job_id!r} stopped just before the "
                    "snippet's timeout_s.",
                    job_id=request.job_id,
                )
        return _with_warnings(payload, dropped)

    @catalogued
    def run_experiments(
        self,
        *,
        wait: bool = True,
        raw_page: bool = False,
        detach: bool = False,
        **arguments: Any,
    ) -> dict[str, Any]:
        """Submit an experiment and optionally wait for its complete receipt."""
        self._check_process_and_thread()
        if not isinstance(wait, bool):
            raise ApiValidationError("wait must be a bool", tool="run_experiments")
        if not isinstance(detach, bool):
            raise ApiValidationError("detach must be a bool", tool="run_experiments")
        _note_caller_request(experiments.RunExperimentsInput, arguments)
        if detach:
            if wait:
                raise ApiValidationError(
                    "detach=True requires wait=False: a detached job is owned by the "
                    "process spawned for it, so this process cannot wait on it as its "
                    "owner. Drop detach to run the job here, or pass wait=False and "
                    "follow the receipt with api.wait(job_id).",
                    tool="run_experiments",
                )
            if raw_page:
                raise ApiValidationError(
                    "detach=True cannot be combined with raw_page=True: raw_page returns "
                    "one handler page from a submission this process performs, and a "
                    "detached submission is performed by another process.",
                    tool="run_experiments",
                )
            if not self._state.config.persist_jobs:
                raise ApiValidationError(
                    "detach=True needs persisted job records: a detached job is read "
                    "back from its record, and this session has [state] persist_jobs "
                    "off, so nothing the owner submits would be visible here.",
                    tool="run_experiments",
                )
            return self._run_detached(arguments)
        if raw_page:
            request = _validate(
                "run_experiments", experiments.RunExperimentsInput, arguments, self._state
            )
            return self._marshal(
                _handler_page(experiments.handle_run_experiments, request, self._state, "run_experiments"),
                operation="run_experiments",
            )

        dropped = _enforce_auto_door(arguments, experiments.RunExperimentsInput, "run_experiments")
        submitted_arguments = _submitted_arguments(copy.deepcopy(arguments))
        request = _validate(
            "run_experiments",
            experiments.RunExperimentsInput,
            submitted_arguments,
            self._state,
        )
        receipt = self._marshal(
            _through_auto_door(
                _handler_page(experiments.handle_run_experiments, request, self._state, "run_experiments"),
                "run_experiments",
                request,
                self._state,
            ),
            preserve_interrupt=True,
            operation="run_experiments",
        )
        # The handler's own receipt already says whether anything is still
        # running, so the complete receipt is assembled once — for the value
        # actually returned — rather than before and after the wait.
        job_id = receipt.get("job_id")
        waited_job = (
            job_id
            if wait and isinstance(job_id, str) and receipt.get("outcome") == "in_progress"
            else None
        )
        try:
            if waited_job is not None:
                self.wait(waited_job)
            complete = self._marshal(
                _through_auto_door(
                    _complete_run_receipt(receipt, request, self._state),
                    "run_experiments",
                    request,
                    self._state,
                ),
                operation="run_experiments",
            )
            return _with_warnings(complete if wait else _note_process_owned_job(complete), dropped)
        except KeyboardInterrupt as exc:
            # The wait's own message, when it gave one, says why it stopped.
            raise ApiInterrupted(*exc.args[:1], receipt=receipt, job_id=waited_job) from exc
        except Exception as exc:
            failed = _collector_error(receipt, exc, self._state)
            raise failed from failed.__cause__

    def _run_detached(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Submit through a process spawned for this one job, and return its receipt.

        The arguments are validated here so a malformed call still raises in
        the caller's own traceback, before any process exists — but nothing
        else about the experiment happens in this process. Staging and
        submission both belong to the owner, which is what makes the job record
        name a live owner from its first byte.
        """
        dropped = _enforce_auto_door(arguments, experiments.RunExperimentsInput, "run_experiments")
        # The owner is given the call as the caller wrote it, presentation
        # controls already dropped, and applies the same automatic-mode rules
        # to it — it is an ordinary Api caller.
        payload = _detach.request_arguments(arguments, "run_experiments")
        request = _validate(
            "run_experiments",
            experiments.RunExperimentsInput,
            _submitted_arguments(copy.deepcopy(payload)),
            self._state,
        )
        handoff = _detach.submit(
            self._state,
            self._boot,
            payload,
            request.request_id,
            self._detached_children,
        )
        try:
            owner_pid = self._marshal(
                _record_owner_pid(handoff.receipt, self._state), operation="run_experiments"
            )
        except Exception as exc:
            failed = _collector_error(handoff.receipt, exc, self._state)
            raise failed from failed.__cause__
        return _with_warnings(
            _note_detached_owner(
                handoff.receipt,
                owner_pid=owner_pid if owner_pid is not None else handoff.supervisor_pid,
                log_file=handoff.log_file,
            ),
            dropped,
        )

    @catalogued
    def jobs(
        self, *, raw_page: bool = False, detach: bool = False, **arguments: Any
    ) -> dict[str, Any]:
        """Control jobs, collecting list and receipt pages in automatic mode."""
        self._check_process_and_thread()
        if not isinstance(detach, bool):
            raise ApiValidationError("detach must be a bool", tool="jobs")
        if detach:
            if arguments.get("action") != "resume":
                raise ApiValidationError(
                    "Only jobs(action='resume', job_id=..., resume_request_id=...) "
                    "accepts detach=True.",
                    tool="jobs",
                )
            if raw_page:
                raise ApiValidationError(
                    "detach=True cannot be combined with raw_page=True.", tool="jobs"
                )
            if not self._state.config.persist_jobs:
                raise ApiValidationError(
                    "detach=True needs persisted job records (persist_jobs).", tool="jobs"
                )
            _note_caller_request(jobs.JobsInput, arguments)
            return self._resume_detached(arguments)
        return self._dispatch(
            "jobs",
            jobs.JobsInput,
            jobs.handle_jobs,
            _collect_jobs,
            raw_page=raw_page,
            arguments=arguments,
            # A cancel, a resume and a copy beside a sheet are the actions an
            # interrupt must not abandon halfway. A collected list keeps paging
            # until it is complete, so an interrupt has to reach it the way it
            # reaches a dwelling wait.
            cancelable=lambda request: (
                request.action not in {"cancel", "resume", "place_beside_sheet"}
            ),
            cancel_on_interrupt=lambda request: (
                request.action == "wait" or (not raw_page and request.action == "list")
            ),
        )

    def _resume_detached(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Authorize a parent here, then privately delegate its token to an owner."""
        dropped = _enforce_auto_door(arguments, jobs.JobsResumeInput, "jobs")
        payload = _detach.request_arguments(arguments, "jobs")
        request = _validate("jobs", jobs.JobsResumeInput, payload, self._state)

        async def authorize() -> str:
            from ltspice_mcp.lib.experiment_resume import resume_control_token

            try:
                return await resume_control_token(
                    self._state, request.job_id, request.control_token
                )
            except Exception as exc:
                evaluation = jobs.failed_jobs_evaluation(request, exc, self._state)
                raise ApiCallError(str(exc), payload=jobs.complete_jobs_data(evaluation)) from exc

        payload["control_token"] = self._marshal(authorize(), operation="jobs")
        handoff = _detach.submit(
            self._state,
            self._boot,
            payload,
            request.resume_request_id,
            self._detached_children,
            operation="resume",
        )
        if handoff.receipt.get("resumed"):
            try:
                owner_pid = self._marshal(
                    _record_owner_pid(handoff.receipt, self._state), operation="jobs"
                )
                _note_detached_owner(
                    handoff.receipt,
                    owner_pid=owner_pid if owner_pid is not None else handoff.supervisor_pid,
                    log_file=handoff.log_file,
                )
            except Exception as exc:
                from ltspice_mcp.lib.experiment_runner import SubmissionCommitted

                receipt = handoff.receipt
                prior = jobs.JobsEvaluation(
                    args=request,
                    job_id=receipt.get("job_id"),
                    request_id=receipt.get("request_id"),
                    status=receipt.get("status"),
                    resumed=True,
                    replayed=bool(receipt.get("replayed")),
                    control_token=receipt.get("control_token"),
                    head_job_id=receipt.get("head_job_id"),
                )
                evaluation = jobs.failed_jobs_evaluation(
                    request,
                    SubmissionCommitted(request.resume_request_id, exc),
                    self._state,
                    prior=prior,
                )
                data = jobs.complete_jobs_data(evaluation)
                raise ApiCallError(data["error"]["message"], payload=data) from exc
        return _with_warnings(handoff.receipt, dropped)

    @_counted_by_caller
    def wait(
        self,
        job_id: str,
        wait_s: float | None = None,
        *,
        timeout_s: Any = _UNSET,
        timeout: Any = _UNSET,
    ) -> dict[str, Any]:
        """Wait for a job, returning a complete snapshot on terminality or after
        ``wait_s`` seconds. None waits until the job ends.

        ``wait_s`` is spelled as ``jobs(action="wait", job_id=...)`` spells it.
        ``timeout_s`` and ``timeout`` are the names it had before, refused with
        the name that replaced them.
        """
        self._check_process_and_thread()
        for old, given in (("timeout_s", timeout_s), ("timeout", timeout)):
            if given is not _UNSET:
                raise ApiValidationError(
                    f"wait takes no {old!r}: the wait's bound is named wait_s, as in "
                    f"api.wait(job_id, wait_s={given!r})",
                    tool="jobs",
                )
        if not isinstance(job_id, str) or not job_id:
            raise ApiValidationError("job_id must be a non-empty string", tool="jobs")
        timeout = wait_s
        if timeout is not None:
            if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
                raise ApiValidationError(
                    "wait_s must be a non-negative number or None", tool="jobs"
                )
            if timeout < 0:
                raise ApiValidationError(
                    "wait_s must be a non-negative number or None", tool="jobs"
                )

        # Read before the clock: the first read imports the tool modules, over a
        # second that must not land on top of a dwell measured against a deadline.
        cap = experiments.JOBS_WAIT_CAP_S
        started = time.monotonic()
        while True:
            remaining = (
                None if timeout is None else max(0.0, float(timeout) - (time.monotonic() - started))
            )
            # Poll on the raw handler page: a dwell consumes nothing but
            # timed_out, and rendering a complete receipt per dwell would pay
            # for the whole wait in receipts nobody reads. Inside a snippet
            # the poll ends before its timeout_s (``_dwell``), naming the job.
            try:
                page = self._dispatch(
                    "jobs",
                    jobs.JobsInput,
                    _polling_wait,
                    _collect_jobs,
                    raw_page=True,
                    arguments={
                        "action": "wait",
                        "job_id": job_id,
                        "wait_s": cap if remaining is None else min(cap, remaining),
                    },
                    cancelable=True,
                    cancel_on_interrupt=True,
                )
                if not page.get("timed_out"):
                    return self.jobs(action="wait", job_id=job_id, wait_s=0)
                if timeout is not None and time.monotonic() - started >= float(timeout):
                    result = self.jobs(action="wait", job_id=job_id, wait_s=0)
                    result["timed_out"] = True
                    return result
            except ApiInterrupted:
                raise
            except KeyboardInterrupt as exc:
                raise ApiInterrupted(job_id=job_id) from exc

    @catalogued
    def analyze_results(
        self,
        *,
        raw_page: bool = False,
        **arguments: Any,
    ) -> dict[str, Any]:
        """Analyze results, driving bounded neutral evaluation to completion."""
        return self._dispatch(
            "analyze_results",
            analyze.AnalyzeResultsInput,
            analyze.handle_analyze_results,
            _collect_analysis,
            raw_page=raw_page,
            arguments=arguments,
            cancelable=True,
            cancel_on_interrupt=True,
        )

    @catalogued
    def inspect(self, *, raw_page: bool = False, **arguments: Any) -> dict[str, Any]:
        """Run batched read queries, each computed once and returned whole."""
        return self._dispatch(
            "inspect",
            inspect_tools.InspectInput,
            inspect_tools.handle_inspect,
            _collect_inspect,
            raw_page=raw_page,
            arguments=arguments,
            cancelable=True,
            cancel_on_interrupt=True,
        )

    @catalogued
    def edit_schematic(
        self,
        *,
        raw_page: bool = False,
        **arguments: Any,
    ) -> dict[str, Any]:
        """Apply one schematic transaction and return its complete in-memory views."""
        # Never cancelable: the transaction owns the commit protocol, and the
        # sheet is either fully written or not written at all.
        return self._dispatch(
            "edit_schematic",
            schematic_edit.EditSchematicInput,
            schematic_edit.handle_edit_schematic,
            _collect_edit_schematic,
            raw_page=raw_page,
            arguments=arguments,
        )

    @catalogued
    def verify_circuit(
        self,
        *,
        raw_page: bool = False,
        **arguments: Any,
    ) -> dict[str, Any]:
        """Verify a circuit, returning every finding from the neutral evaluator."""
        return self._dispatch(
            "verify_circuit",
            verify.VerifyCircuitInput,
            verify.handle_verify_circuit,
            _collect_verify_circuit,
            raw_page=raw_page,
            arguments=arguments,
            cancelable=not raw_page,
            cancel_on_interrupt=not raw_page,
        )

    def load_raw(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        job_id: str | None = None,
        run_index: int = 0,
        case_id: str | None = None,
        plot_index: int = 0,
        dialect: Dialect | None = None,
        other_raw: OtherRawKind | None = None,
        raw_path: str | os.PathLike[str] | None = None,
        signals: Sequence[str] | None = None,
        window: tuple[float | str | None, float | str | None] | None = None,
    ) -> RawResult:
        """Load one raw result through the bounded parser and return a safe wrapper.

        The :class:`RawResult` it returns lists its members in its docstring
        (``help(r)``).
        ``other_raw`` reads the case's other raw of that kind, as its run row's
        ``other_raws`` lists it, instead of its raw: ``"fra_1"`` a frequency
        response analysis's results, ``"op"`` a transient's operating point.
        ``signals`` reads only the traces those names read, as ``trace`` reads
        a name (a node pair reads both nodes), with the plot's first variable
        (its axis, where it has one) and any step parameters: a file too large
        to read whole can be read this way, since the size limit applies to
        what is kept. A file stored a point at a time, as LTspice stores a run
        unless it is converted to its Fast Access layout, is still decoded
        whole, which a read holds to 1 GiB of numbers. A name the plot has no
        trace for is refused.
        ``window=(start, end)`` keeps only the points of the plot's axis from
        ``start`` to ``end``, in each step, in the axis's unit (seconds of
        deck time, hertz, the swept value); a number or SPICE text such as
        ``"1m"``, either end None for open. The size limit then applies to the
        points kept. A plot with no axis, or whose axis decreases, is refused.
        ``raw_path`` is the older spelling of ``path``, still accepted."""
        self._check_process_and_thread()
        path = _older_spelling(path, "raw_path", raw_path)
        _one_source(path, job_id, run_index, case_id, other_raw=other_raw)
        if type(plot_index) is not int or plot_index < 0:
            raise ApiValidationError("plot_index must be a nonnegative integer")
        _known_dialect(dialect)
        if other_raw is not None and other_raw not in OTHER_RAW_KINDS:
            raise ApiValidationError(f"other_raw must be one of {list(OTHER_RAW_KINDS)} or None")
        chosen = _chosen_signals(signals)
        span = _chosen_window(window)
        return self._marshal(
            load_raw_result(
                state=self._state,
                raw_path=None if path is None else os.fspath(path),
                job_id=job_id,
                run_index=run_index,
                case_id=case_id,
                plot_index=plot_index,
                dialect=dialect,
                other_raw=other_raw,
                signals=chosen,
                window=span,
            ),
            cancelable=True,
            cancel_on_interrupt=True,
            operation="load_raw",
        )

    def measurements(
        self,
        path: str | Path | None = None,
        *,
        job_id: str | None = None,
        run_index: int = 0,
        case_id: str | None = None,
        dialect: Dialect | None = None,
        log_path: str | Path | None = None,
    ) -> LogResult[Any]:
        """Return detached ``.meas`` facts from a log, a results file (read
        with the log of its run), or one experiment case, with what the read
        says of them in ``.observations``. A ``path`` that ends in ``.log`` or
        ``.fail`` is a log; any other is a results file. ``dialect`` names the
        simulator that wrote the files where they do not, as in
        :meth:`load_raw`, so a log beside a results file can be checked to be
        its run's. ``log_path`` is the older spelling of ``path``, still
        accepted."""
        path = _older_spelling(path, "log_path", log_path)
        return measurements_of(
            *self._log_section("measurements", path, job_id, run_index, case_id, dialect)
        )

    def device_op_points(
        self,
        path: str | Path | None = None,
        *,
        job_id: str | None = None,
        run_index: int = 0,
        case_id: str | None = None,
        dialect: Dialect | None = None,
        log_path: str | Path | None = None,
    ) -> DeviceOpPoints:
        """Return the semiconductor operating points of a log, a results file
        (read with the log of its run), or one experiment case, by device and
        parameter: ``ops["m1"]["gm"]``, with what the read says of them in
        ``ops.observations``.

        LTspice prints them in the log of an ``.op`` run, to three significant
        digits whatever ``.options numdgt`` says: LTspice 26 under ``.options
        logopinfo``, LTspice XVII always. A device inside a subcircuit is keyed
        by its path (``ops["xa.xin.mtail"]``), whichever build named it in the
        table, with the name the table gave it in ``ops.table_names``
        (``u1:d1`` on LTspice 26, ``d:u1:1`` on XVII, for ``ops["xu1.d1"]``).
        Empty when the log has no such table, as an ngspice log never
        does: ngspice's are traces of its raw, read with
        ``load_raw(...).value("@m1[gm]")``. ``dialect`` is as in
        :meth:`measurements`. ``log_path`` is the older spelling of ``path``,
        still accepted.
        """
        path = _older_spelling(path, "log_path", log_path)
        self._check_process_and_thread()
        _known_dialect(dialect)
        _one_source(path, job_id, run_index, case_id)
        return self._marshal(
            load_device_op_points(
                state=self._state,
                log_path=path,
                job_id=job_id,
                run_index=run_index,
                case_id=case_id,
                dialect=dialect,
            ),
            cancelable=True,
            cancel_on_interrupt=True,
            operation="device_op_points",
        )

    def _log_section(
        self,
        name: LogSectionName,
        path: str | Path | None,
        job_id: str | None,
        run_index: int,
        case_id: str | None,
        dialect: Dialect | None,
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        self._check_process_and_thread()
        _known_dialect(dialect)
        _one_source(path, job_id, run_index, case_id)
        return self._marshal(
            load_log_section(
                name,
                state=self._state,
                log_path=path,
                job_id=job_id,
                run_index=run_index,
                case_id=case_id,
                dialect=dialect,
            ),
            cancelable=True,
            cancel_on_interrupt=True,
            operation=name,
        )


_PathArg = TypeVar("_PathArg", bound="str | os.PathLike[str] | None")


def _older_spelling(path: _PathArg, name: str, older: _PathArg) -> _PathArg:
    """``path``, or the older keyword ``name`` given in its place; both is refused."""
    if older is None:
        return path
    if path is not None:
        raise ApiValidationError(f"Give path or {name}, not both")
    return older


def _chosen_signals(signals: Sequence[str] | None) -> tuple[str, ...] | None:
    """``load_raw``'s ``signals`` as the parser takes them: 1 to 64 names, each
    a string of 1 to 256 characters without the spaces around it, in the order
    given, a repeat dropped."""
    if signals is None:
        return None
    if (
        isinstance(signals, str)
        or not isinstance(signals, Sequence)
        or any(not isinstance(name, str) for name in signals)
    ):
        raise ApiValidationError("signals must be a list of names, e.g. ['V(out)']")
    names = tuple(dict.fromkeys(name.strip() for name in signals))
    if not 0 < len(names) <= 64 or any(not 0 < len(name) <= 256 for name in names):
        raise ApiValidationError("signals must name 1 to 64 traces, each in 1 to 256 characters")
    # As the parser request spells them, where a character outside ASCII is escaped.
    if len(json.dumps(list(names))) > parser_service.SIGNALS_BYTES:
        raise ApiValidationError(
            f"signals take more than {parser_service.SIGNALS_BYTES // 1024} KiB as the "
            "parser reads them, where a character outside ASCII takes up to 6 bytes: "
            "choose fewer or shorter names, or read them in more than one load"
        )
    return names


def _chosen_window(
    window: tuple[float | str | None, float | str | None] | None,
) -> tuple[float | None, float | None] | None:
    """``load_raw``'s ``window`` as the parser takes it: two finite bounds, a
    number as given or SPICE text read as a value LTspice runs with, either
    one None, and the start before the end."""
    if window is None:
        return None
    if isinstance(window, str) or not isinstance(window, Sequence) or len(window) != 2:
        raise ApiValidationError("window must be (start, end), e.g. ('1m', '2m') or (0, None)")
    bounds = tuple(
        _window_bound(bound, name) for bound, name in zip(window, ("start", "end"), strict=True)
    )
    start, end = bounds
    if start is None and end is None:
        raise ApiValidationError("window needs a start or an end; leave it out to read all")
    if start is not None and end is not None and start >= end:
        raise ApiValidationError(f"window must start before it ends; got ({start:g}, {end:g})")
    return start, end


def _window_bound(bound: float | str | None, name: str) -> float | None:
    """One end of a window: None, a finite number, or SPICE text such as '1m'."""
    if bound is None:
        return None
    if isinstance(bound, str):
        try:
            value = parse_spice_value(bound.strip())
        except ValueError as exc:
            raise ApiValidationError(f"window {name} {bound!r} is not a value: {exc}") from exc
    elif isinstance(bound, numbers.Real) and not isinstance(bound, bool):
        value = float(bound)  # NumPy's numbers among them
    else:
        raise ApiValidationError(f"window {name} must be a number, SPICE text or None")
    if not math.isfinite(value):
        raise ApiValidationError(f"window {name} must be finite, got {bound!r}")
    return value


def _known_dialect(dialect: str | None) -> None:
    """Refuse a ``dialect`` that names no simulator the server reads."""
    if dialect is not None and dialect not in get_args(Dialect):
        raise ApiValidationError("dialect must be ltspice, ngspice, qspice, xyce or None")


def _one_source(
    path: str | os.PathLike[str] | None,
    job_id: str | None,
    run_index: int,
    case_id: str | None,
    *,
    other_raw: str | None = None,
) -> None:
    """Refuse a read that names both or neither of a file and a job, an empty
    path, or a case selector without a job.

    These are argument values the read cannot use, refused as the operations
    refuse theirs, so one ``except ValueError`` catches either."""
    if (path is None) == (job_id is None):
        raise ApiValidationError("Pass exactly one of path or job_id")
    if path is not None and not os.fspath(path).strip():
        raise ApiValidationError("path is empty; pass a file or job_id")
    if path is not None and (
        refused := services.run_selectors_beside_path(
            run_index=run_index, case_id=case_id, other_raw=other_raw
        )
    ):
        raise ApiValidationError(refused)


# The six methods carry their operation's catalogue entry as their docstring —
# from the same renderer api.reference uses, so the two can never disagree.
# Installed LAZILY: rendering needs the live tool models, whose import is
# exactly what starting a session defers, so installation rides the first event
# that pays that import anyway — the first deferred tool-module resolution
# (any operation call) or the first catalogue read (reference()). Until one
# of those happens — or a read of an operation's help() or signature, which
# the @catalogued descriptor turns into the same trigger.
_method_docs_installed = False


def ensure_method_docs() -> None:
    """Install the catalogue docstrings once (idempotent, import-triggered)."""
    global _method_docs_installed
    if not _method_docs_installed:
        _method_docs_installed = True
        _reference.install_method_docs(ApiMethodsMixin)
