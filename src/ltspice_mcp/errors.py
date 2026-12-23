"""Error hierarchy for ltspice-mcp server."""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, ClassVar

from pydantic import ValidationError

from ltspice_mcp.lib.closest_name import did_you_mean
from ltspice_mcp.lib.continuation import PAGE_CALL, Unfilled, inspect_call, mcp_call
from ltspice_mcp.lib.spice_lex import SpiceCard, SpiceLexError

_MAX_VALIDATION_ERRORS = 6


def compact_validation_error(
    exc: ValidationError | ValueError | TypeError,
    *,
    field_owners: Mapping[str, Sequence[str]] | None = None,
    nested: Mapping[str, Sequence[str]] | None = None,
    renamed: Mapping[str, str] | None = None,
    removed: Mapping[str, str] | None = None,
    accepted: Mapping[str, Mapping[str, str]] | None = None,
    branches: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
) -> str:
    """Render validation failures without input echoes or documentation URLs.

    An unknown top-level field is referred to where it is taken: ``nested``
    maps a field to its place inside this tool's own arguments (``path`` to
    ``circuits[].path``), named first, and ``field_owners`` to the tools
    that take it at their top level. An unknown field at a place where this
    tool retired its name is referred to the one that replaced it, by
    ``renamed``, keyed by that place as a client writes it (``raw_file``,
    ``sources[].raw_path``; a union's branch name is no part of it, since a
    client never writes one), or told why it was removed, by ``removed``,
    keyed the same way. An unknown field with no such referral is
    answered with the
    names its place takes, from ``accepted`` (the place spelled as the
    reference table spells it: ``""`` for the tool's own arguments,
    ``circuits[]`` inside each circuit), the closest one first.

    ``branches`` maps each field that chooses a branch (``action``, ``op``) to
    each branch's fields. A missing one is answered with the values it takes,
    and the item's fields that no branch takes, which validation never
    reaches without a branch, are refused beside it.
    """
    if not isinstance(exc, ValidationError):
        return str(exc)
    renamed = renamed or {}
    removed = removed or {}
    nested = nested or {}
    field_owners = field_owners or {}
    accepted = accepted or {}
    branches = branches or {}

    #: The names of every union branch, which a location carries and a place does not.
    tags = frozenset(name for fields in branches.values() for name in fields)

    def referral(field: str, replaced_by: str | None = None, why: str | None = None) -> str:
        # A client that checks a call against its own copy of the tool's
        # arguments keeps sending a retired name while that copy lists it.
        stale = (
            f" If your copy of this tool's arguments still lists {field!r}, it is "
            "out of date: reload the tool's definition or reconnect this server."
        )
        if replaced_by is not None:
            return f" {field!r} is now {replaced_by.rpartition('.')[2]!r}.{stale}"
        if why is not None:
            return f" {field!r} was removed: {why}.{stale}"
        text = ""
        if nested.get(field):
            text += f" This tool takes {field!r} as {' or '.join(nested[field])}."
        owners = tuple(dict.fromkeys(field_owners.get(field, ())))
        if owners:
            text += f" Field {field!r} is accepted by {', '.join(owners)}."
        return text

    # The item's input is read for its field names only, never echoed.
    errors: list[tuple[tuple[object, ...], str, str]] = []
    #: The names an untagged item's place takes, by the location of each field
    #: it carries that no branch does.
    taken_at: dict[tuple[object, ...], tuple[str, ...]] = {}
    for error in exc.errors(include_url=False):
        loc = tuple(error["loc"])
        error_type = error["type"]
        message = error["msg"]
        ctx = error.get("ctx") or {}
        if error_type == "union_tag_invalid":
            loc, message = _tag_mismatch(loc, ctx, message)
        elif error_type == "literal_error" and isinstance(error.get("input"), str):
            message += _value_offer(str(error["input"]), ctx)
        elif error_type == "union_tag_not_found" and _discriminator(ctx):
            discriminator = _discriminator(ctx)
            fields = branches.get(discriminator, {})
            errors.append((*_tag_missing(loc, discriminator, fields), error_type))
            if fields and isinstance(error.get("input"), Mapping):
                taken = (discriminator, *dict.fromkeys(n for f in fields.values() for n in f))
                for name in error["input"]:
                    if isinstance(name, str) and name not in taken:
                        taken_at[(*loc, name)] = taken
                        errors.append(
                            ((*loc, name), "Extra inputs are not permitted", "extra_forbidden")
                        )
            continue
        errors.append((loc, message, error_type))

    entries: list[tuple[tuple[object, ...], str]] = []
    seen: set[tuple[tuple[object, ...], str, str]] = set()
    referrals: list[str] = []
    for loc, message, error_type in errors:
        if (loc, message, error_type) in seen:
            continue
        seen.add((loc, message, error_type))
        entries.append((loc, message))
        field = loc[-1] if loc else None
        if error_type != "extra_forbidden" or not isinstance(field, str):
            continue
        written = _place(loc, tags)
        if written in renamed:
            sentence = referral(field, renamed[written])
        elif written in removed:
            sentence = referral(field, why=removed[written])
        elif len(loc) == 1 and (field in nested or field in field_owners):
            sentence = referral(field)
        else:
            sentence = _accepted_here(
                field, loc[:-1], accepted, taken_at.get(loc) or _branch_fields(loc, branches)
            )
        if sentence and sentence not in referrals:
            referrals.append(sentence)

    rendered = [
        f"{'.'.join(str(part) for part in loc) or '<root>'}: {message}"
        for loc, message in entries[:_MAX_VALIDATION_ERRORS]
    ]
    remaining = len(entries) - _MAX_VALIDATION_ERRORS
    if remaining > 0:
        rendered.append(f"… and {remaining} more")
    text = "; ".join(rendered) or "Validation failed"
    return text + ("." if referrals else "") + "".join(referrals)


def _place(loc: Sequence[object], tags: Collection[str] = ()) -> str:
    """A location as the reference table spells a field's place: ``("circuits",
    0)`` is ``circuits[]``, the tool's own arguments are ``""``.

    A part in ``tags`` that starts the location or follows a list index is the
    branch a union chose (``("ops", 0, "move", "dx")``), which a client does
    not write, so it is left out: ``ops[].dx``.
    """
    place = ""
    for index, part in enumerate(loc):
        if isinstance(part, int):
            place += "[]"
        elif part in tags and (index == 0 or isinstance(loc[index - 1], int)):
            continue
        else:
            place += f".{part}" if place else str(part)
    return place


def _accepted_here(
    field: str,
    loc: Sequence[object],
    accepted: Mapping[str, Mapping[str, str]],
    taken: Sequence[str] = (),
) -> str:
    """The names the place of an unknown ``field`` takes, the closest first.

    ``taken`` stands in where the reference table lists no place: the names
    the branches of an untagged item take, offered as the closest only.
    """
    place = _place(loc)
    meanings = accepted.get(place, {})
    names = list(meanings)
    guess = did_you_mean(field, names or taken, meanings=meanings, written=True)
    if not names:
        return guess
    where = "This tool takes" if not place else f"{place} takes"
    return f"{guess} {where} {', '.join(names)}."


def _branch_fields(
    loc: Sequence[object], branches: Mapping[str, Mapping[str, Sequence[str]]]
) -> tuple[str, ...]:
    """The fields of the branch an unknown field at ``loc`` sits in: the
    branch a union chose, which the location carries just before the field
    (``("signal_stats", "sigal")``, ``("ops", 0, "move", "dxx")``); empty
    where the field sits in no branch."""
    if len(loc) < 2 or not isinstance(loc[-2], str):
        return ()
    if len(loc) > 2 and not isinstance(loc[-3], int):
        return ()
    return tuple(
        dict.fromkeys(
            name for chosen in branches.values() for name in chosen.get(str(loc[-2]), ())
        )
    )


def _value_offer(given: str, ctx: Mapping[str, Any]) -> str:
    """The values of a fixed list ``given`` is close to, after the refusal's
    sentence that lists them all."""
    guess = did_you_mean(given, _EXPECTED_TAG.findall(str(ctx.get("expected", ""))))
    return f".{guess}" if guess else ""


def _discriminator(ctx: Mapping[str, Any]) -> str:
    """The field that chooses a branch, as a union error's context names it."""
    return str(ctx.get("discriminator", "")).strip("'")


def _tag_missing(
    loc: tuple[object, ...], discriminator: str, fields: Mapping[str, Sequence[str]]
) -> tuple[tuple[object, ...], str]:
    """A missing field that chooses a branch, said at that field with the
    values it takes.

    pydantic says it as "Unable to extract tag using discriminator '…'",
    located at the union rather than at the missing field.
    """
    if not fields:
        return (*loc, discriminator), "Field required"
    return (*loc, discriminator), "Field required, one of " + ", ".join(map(repr, fields))


#: How much of a rejected branch name the rewritten message quotes.
_TAG_QUOTE_CHARS = 60

#: One branch name of pydantic's ``expected_tags``, which quotes each.
_EXPECTED_TAG = re.compile(r"'([^']*)'")


def _tag_mismatch(
    loc: tuple[object, ...], ctx: Mapping[str, Any], message: str
) -> tuple[tuple[object, ...], str]:
    """A branch name no branch has, said at the field that names the branch.

    pydantic says it as "Input tag '…' found using 'action' does not match any
    of the expected tags: …", located at the union rather than at the field,
    and quoting whatever the field held, an object included. The closest
    branch name follows where one is close.
    """
    discriminator = _discriminator(ctx)
    expected = ctx.get("expected_tags")
    if not discriminator or not expected:
        return loc, message
    tag = str(ctx.get("tag", ""))
    given = tag if len(tag) <= _TAG_QUOTE_CHARS else tag[:_TAG_QUOTE_CHARS] + "…"
    guess = did_you_mean(tag, _EXPECTED_TAG.findall(str(expected)))
    if guess:
        guess = "." + guess
    return (*loc, discriminator), f"must be one of {expected}, not {given}{guess}"


class LTSpiceMCPError(Exception):
    """Base exception for all ltspice-mcp errors.

    ``suggestions`` — optional ranked candidate dicts surfaced by the MCP
    dispatch layer as ``structuredContent`` on the error response.

    ``show_hint`` — when False, the dispatch layer does not append the generic
    per-error-type hint. Set it on errors that already carry precise, actionable
    guidance (e.g. "use operating_point for .OP raws"), so the generic
    "verify with check_job / simulation_summary" hint doesn't misdirect.

    ``python_route`` — the message ends in a Python snippet written against the
    ``api`` object. Where that snippet runs depends on which tools the
    session serves, which the raise site cannot see, so the MCP surfaces follow
    the message with :func:`python_route_text`. A Python API caller reads the
    message as is.

    ``code`` — the wire code for this class of failure. Every subclass declares
    its own, and it is the default, not the last word: a handler that knows
    which stage failed may name the failure by that stage instead, because the
    stage is often the more useful fact (a result read that fails while a deck
    is being staged is a submission failure, not a result failure). More
    specific still is a code set on the instance at the raise site, which names
    that one failure — see :func:`raise_site_code`, the lookup handlers use so a
    class default cannot quietly outrank the stage they are reporting.

    The set of codes is public: adding one is fine, renaming or removing one is
    a client-visible change. ``tests/test_error_codes.py`` pins the vocabulary.

    ``takes_family_hint`` — False on a type whose family's recovery hint would
    send the caller the wrong way: it says its own recovery in its message, or
    it is not the failure its family's hint is about. :func:`hint_for_type`
    stops at such a type.
    """

    code: str = "internal_error"
    takes_family_hint: ClassVar[bool] = True

    def __init__(
        self,
        *args: object,
        suggestions: list[dict[str, Any]] | None = None,
        show_hint: bool = True,
        python_route: bool = False,
    ) -> None:
        super().__init__(*args)
        self.suggestions: list[dict[str, Any]] = suggestions or []
        self.show_hint: bool = show_hint
        self.python_route: bool = python_route
        #: How the call that failed read an 8-bit circuit file, or a job's
        #: status as last read, when it did (:func:`state_reading_on`); the
        #: message its caller reads is followed by it (:func:`caller_message`).
        self.reading: str | None = None


def state_reading_on(exc: BaseException, statement: str | None) -> None:
    """Make ``exc``, a failure of a call that read a circuit file as 8-bit
    text or a job's status as last read, say so: its caller, at the tool call
    or in the Python API, reads ``statement`` after the message
    (:func:`caller_message`). Once, and not when the message already says it."""
    if (
        statement is None
        or not isinstance(exc, LTSpiceMCPError)
        or getattr(exc, "reading", None) is not None
        or statement in str(exc)
    ):
        return
    exc.reading = statement


class PathSecurityError(LTSpiceMCPError):
    """A path was refused: it lies outside the sandbox (``allowed_paths``),
    when one is set, or it cannot be resolved as written."""

    code = "path_denied"


class NetlistError(LTSpiceMCPError):
    """Invalid netlist or component reference."""

    code = "netlist_invalid"


class CircuitNotFoundError(NetlistError):
    """A circuit file a call names to read is not there.

    Raised by ``lib/circuit_file.existing_circuit``, the one answer to whether
    a named circuit file is there, for every argument that names one. The
    message names the argument to correct, so the netlist family's hint does not follow it."""

    code = "circuit_not_found"
    takes_family_hint = False


class UnreadableCardError(NetlistError, SpiceLexError):
    """A card that a reading needs cannot be split into its parts: a quote,
    brace or parenthesis left open, or a closer with nothing open.

    Every reader of a card raises this one type, built by
    ``spice_lex_views.unreadable_card``, so the refusal names the file, the
    line, the card as written, what is wrong and the fix whichever tool met
    the card. It is a ``SpiceLexError`` too, carrying the tokenizer's
    category, position and suggestion, so a reader that answers for an
    unreadable card in its own way still catches it. The message says the
    fix, so the netlist family's hint is not added."""

    code = "card_unreadable"
    takes_family_hint = False

    def __init__(
        self,
        message: str,
        error: SpiceLexError,
        *,
        card: SpiceCard,
        source: str | None,
    ):
        Exception.__init__(self, message)
        self.suggestions = []
        self.show_hint = True
        self.python_route = False
        self.category = error.category
        self.position = error.position
        self.body = error.body
        self.suggestion = error.suggestion
        self.message = error.message
        self.card = card
        self.source = source

    def __str__(self) -> str:
        return str(self.args[0])


class MultiplierRewriteStop(NetlistError):
    """ngspice stops on a deck: the ``m`` it appends to an ``X`` line in a
    subcircuit it rewrote reaches a subcircuit that takes no parameters
    (``hierarchy_expr.card_copies``). The message names both fixes and what
    each builds, which the netlist family's hint does not."""

    code = "multiplier_rewrite_stops"
    takes_family_hint = False


class UnsupportedFileError(NetlistError):
    """A file of a kind the call does not take: one that is no circuit where a
    circuit is needed."""

    code = "unsupported_file"
    takes_family_hint = False


class SymbolResolutionError(NetlistError):
    """A schematic was found but a file it refers to was not.

    Its own type because the discriminant is structural, not textual: the
    schematic itself opened, so the missing file is one of its dependencies:
    a symbol (``.asy``) it, or a block's own sheet, places. Asking whether the
    underlying message mentioned ``.asy`` blamed the schematic for every
    dependency the third-party editor named some other way.
    """

    code = "symbol_unresolved"
    takes_family_hint = False


class SimulationError(LTSpiceMCPError):
    """Simulation execution failed."""

    code = "simulation_failed"


class ResultError(LTSpiceMCPError):
    """Error reading simulation results."""

    code = "result_unreadable"


class JobNotFoundError(ResultError):
    """No job with the requested id exists in the job store."""

    code = "job_not_found"


class JobRecordUnreadableError(ResultError):
    """A job's record exists in the store and could not be read now: another
    process holds it open on Windows (a parallel server or a virus scanner,
    past the reader's retries), the file's permissions refuse it elsewhere, or
    it is not JSON text (cut short). Never reported as a
    job that is not found: the job exists. ``experiment_store._read_job_record``
    is the one place that tells absent, read and unreadable apart.

    ``transient`` says whether asking again can succeed (the record was held
    open) or the record itself is damaged.
    """

    code = "job_record_unreadable"

    def __init__(self, job_id: str, reason: str, *, transient: bool) -> None:
        advice = (
            "Ask again in a moment."
            if transient
            else "It stays unreadable until the file is repaired or can be read."
        )
        super().__init__(
            f"The record of job {job_id} exists but could not be read: {reason}. {advice}"
        )
        self.job_id = job_id
        self.reason = reason
        self.transient = transient


class ResultFileNotFoundError(ResultError):
    """No file is at a path a caller named for its results: the ``.raw`` or
    ``.log`` to read, or every file read with it.

    Its own type because its recovery is the path the caller wrote, where the
    result family's is the run that made the file: a file named by path need
    not have come from any job of this server's.
    """

    code = "result_file_not_found"


class RunNotFinishedError(ResultError):
    """A read named a case of a job whose run has not finished: it is queued,
    or its simulator is running, or the checks made when its run ends have not
    run yet. Its own code, so a caller can tell a case to wait for from one
    that will never be read; the message names the case, what its simulator
    has written so far and the wait (``services.case_unreadable``)."""

    code = "run_not_finished"
    takes_family_hint = False


class OtherRawNotWritten(ResultError):
    """A read asked for an experiment case's other raw (an FRA's results, a
    transient's operating point) of a kind its run did not write."""

    code = "other_raw_not_written"
    takes_family_hint = False


class ResultHoldsNoPointError(ResultError):
    """A results file holds no point: it is empty, or its first plot declares
    none, as a simulator that stopped before its first solution leaves it.
    Its own code, so a reader that can answer from the run's log alone (the
    summary) tells this from a file it could not read."""

    code = "raw_holds_no_point"
    takes_family_hint = False


class ResultHoldsNoSignalError(ResultHoldsNoPointError):
    """A results file whose first plot declares no variable: it holds no
    signal, as LTspice 26 leaves one for a ``.save`` of only a node the
    circuit lacks. A kind of holding no point, so every reader that answers
    from the run's log alone does so for this file too, and says which."""

    code = "raw_holds_no_signal"


class ResultCountNotWrittenError(ResultHoldsNoPointError):
    """An LTspice results file whose first plot declares no point but holds
    records after its header: the count LTspice writes when such a plot ends
    was never written, as a run stopped before then leaves it; or a text file
    of any simulator whose first plot does the same. A kind of
    holding no point, so a reader that answers from the run's log alone does
    so for this file too, and says that the points were not read and how many
    bytes the file holds after its header (``held_bytes``)."""

    code = "raw_count_not_written"

    def __init__(
        self, *args: object, held_bytes: int | None, show_hint: bool = True
    ) -> None:
        super().__init__(*args, show_hint=show_hint)
        self.held_bytes = held_bytes


class PlotNotFoundError(ResultError):
    """A read named a plot (``plot_index``) its results file does not hold:
    the file can be read, and the request is what does not fit it."""

    code = "plot_not_found"
    takes_family_hint = False


class AnalysisDeadlineExceeded(ResultError):
    """A read of a result artifact ran past the deadline it was given.

    Its own type, not its wording, is what marks a result read as having run
    out of time: callers classify the failure with ``except
    AnalysisDeadlineExceeded``. Matching on the message instead would catch any
    other error that happens to say "exceeded" — a size cap, a case cap, or a
    path that merely contains the word.
    """

    code = "analysis_deadline"
    takes_family_hint = False


class NoAxisError(ResultError):
    """The result has no sweep axis, so there is no point to query at.

    An operating-point raw stores one bias solution per step and no
    time/frequency column. The parser turns the third-party reader's several
    ways of saying that into this one type, so callers stop matching on the
    sentence "This RAW file does not have an axis".
    """

    code = "no_axis"
    takes_family_hint = False


class LibraryError(LTSpiceMCPError):
    """Component library error (load, parse, or lookup failure)."""

    code = "library_error"


class BatchJobError(LTSpiceMCPError):
    """Batch job error (config not found, job not found, invalid config, etc.)."""

    code = "batch_job_error"


class RecipeInvalidError(LTSpiceMCPError):
    """An analysis recipe, or the request around it, that is not a valid
    ``analyze_results`` request.

    Raised where the whole call is refused for it: an analysis attached to
    ``run_experiments`` is checked at submission, before anything runs.
    ``analyze_results`` itself reports an invalid recipe as that recipe's
    failure, under the same code, and runs the others. Resending the same
    request fails the same way, so it is never retryable.
    """

    code = "recipe_invalid"


class InvalidCursorError(LTSpiceMCPError):
    """A page cursor did not decode, failed its integrity check, or was minted
    for another listing, view, request or result set, or for a file that has
    changed since.

    One type for every tool's cursors, so the same mistake carries the same
    code on every tool, and its recovery is the one that applies: send back
    the cursor that tool's own previous page returned, not check a job or
    lint a netlist.
    """

    code = "invalid_cursor"


# Error type → the recovery step every surface that reports it gives. Hints name
# only tools the consolidated surface exposes (the only profile since 0.6.0).
# PathSecurityError is handled separately: its hint is the session's sandbox
# guidance, which reads the sandbox as it stands at the call.
ERROR_HINTS: dict[type[LTSpiceMCPError], str] = {
    SimulationError: f"Verify simulator availability with {inspect_call('capabilities')}.",
    NetlistError: (
        "Use verify_circuit to lint the file, or inspect its components — "
        "or read the netlist directly."
    ),
    JobNotFoundError: (
        f"{mcp_call('jobs', {'action': 'list'})} lists the known jobs — the id may be "
        "mistyped, evicted, or from a previous server session."
    ),
    ResultError: (
        "Verify the run reached a terminal state with "
        f"{mcp_call('jobs', {'action': 'status', 'job_id': Unfilled('job_id')})}, "
        "and read signals with analyze_results."
    ),
    JobRecordUnreadableError: (
        "The job exists. A record another process held open reads again in a "
        "moment: send the same call again, or "
        f"{mcp_call('jobs', {'action': 'status', 'job_id': Unfilled('this job_id')})}. "
        "A damaged or refused record stays unreadable until repaired."
    ),
    ResultFileNotFoundError: (
        "Check the file's name and folder against the path the message gives, "
        "or read a run this server made by its job_id instead "
        f"({mcp_call('jobs', {'action': 'list'})} lists them)."
    ),
    LibraryError: (
        "Find the part in the simulator's own libraries with "
        f"{inspect_call('model', mode='search', query=Unfilled('part'))}, "
        "or add .lib/.include directives to the netlist."
    ),
    RecipeInvalidError: (
        "Correct the recipe and send the call again; "
        f"{inspect_call('reference', query=Unfilled('metric'))} lists each recipe's fields."
    ),
    InvalidCursorError: (
        f"Pass a cut entry's next unchanged to {PAGE_CALL}; an edit_schematic "
        "view cursor goes back unchanged in its view_cursors. Or send the call "
        "that gave the cursor again for a fresh answer."
    ),
}


def hint_for_type(err_type: type[LTSpiceMCPError]) -> str | None:
    """The recovery hint for an error type: its own entry in ``ERROR_HINTS``,
    else its nearest ancestor's.

    A subclass added to a family gets that family's recovery unless the
    subclass, or an ancestor below the one with the entry, sets
    ``takes_family_hint = False``.
    """
    for cls in err_type.__mro__:
        if cls.__dict__.get("takes_family_hint") is False:
            return None
        hint = ERROR_HINTS.get(cls)
        if hint is not None:
            return hint
    return None


def error_hint(exc: BaseException) -> str | None:
    """The recovery step for ``exc``, by :func:`hint_for_type`.

    One answer for every surface that reports a failure, whether it raises it
    (``server._invoke``) or carries it in its own envelope (a coverage row, a
    batch item, a jobs error), so one kind of failure gets one hint everywhere.
    None for a type with none, and for an error that carries precise guidance
    of its own (``show_hint=False``).
    """
    if not isinstance(exc, LTSpiceMCPError) or not exc.show_hint:
        return None
    return hint_for_type(type(exc))


def raise_site_code(exc: BaseException) -> str | None:
    """Return the code an exception named at its own raise site, if any.

    Only an instance attribute counts. A class-level ``code`` (see
    :attr:`LTSpiceMCPError.code`) is the default for a type, and a handler that
    reports a failure by the stage it happened in must keep that name rather
    than inherit the type's; only a code chosen at the raise site is specific
    enough to outrank it.
    """
    code = exc.__dict__.get("code")
    return code if isinstance(code, str) else None


def python_route_text(served: Collection[str]) -> str:
    """Where a Python snippet written against ``api`` runs, for a session
    serving the tools ``served``: ``run_code`` when it is served, the
    ``ltspice_mcp.api`` library when the operator turned it off, so the text
    never names a tool the client cannot see."""
    if "run_code" in served:
        return "run_code runs it with api in scope."
    return (
        "Run it in your own Python: from ltspice_mcp.api import Api; api = Api(working_dir=...)."
    )


def caller_message(exc: BaseException, served: Collection[str] | None) -> str:
    """``exc``'s message as its caller reads it: followed by the 8-bit reading
    of the call that failed (:func:`state_reading_on`), and, at the tool call
    (``served`` is the session's tool set), by :func:`python_route_text` when
    it carries an ``api`` snippet. ``served`` None is a caller already in
    Python, who reads the snippet where it is."""
    message = str(exc)
    reading = getattr(exc, "reading", None)
    if reading:
        message = f"{message} {reading}"
    if served is not None and getattr(exc, "python_route", False):
        return f"{message} {python_route_text(served)}"
    return message


def recovery_hint(exc: BaseException, sandbox_guidance: Callable[[], str] | None) -> str | None:
    """The recovery step every surface gives a failure of ``exc``'s kind.

    A refused path's is the session's sandbox guidance (``sandbox_guidance``
    reads the sandbox as it stands; None without a session to read); any
    other's is its type's entry in :data:`ERROR_HINTS` (:func:`error_hint`),
    or, for a code whose way on is a pointer of ``lib/pointers.WAY_ON``, that
    pointer. None for a failure with no step, or one whose message says its
    own.
    """
    if isinstance(exc, PathSecurityError):
        return sandbox_guidance() if sandbox_guidance is not None else None
    hint = error_hint(exc)
    if hint is None and isinstance(exc, LTSpiceMCPError):
        # Imported here: the table's modules import this one.
        from ltspice_mcp.lib.pointers import refusal_pointer

        # A refusal that read a job renders its pointer for that job's simulator.
        job = getattr(exc, "job", None)
        simulator = getattr(job, "simulator", None)
        hint = refusal_pointer(exc.code, **({"simulator": simulator} if simulator else {}))
    return hint


def failure_text(
    exc: BaseException,
    sandbox_guidance: Callable[[], str] | None,
    message: str | None = None,
) -> str:
    """A failure as one text: its message (``message``, else the exception's),
    then its recovery step (:func:`recovery_hint`) when it has one.

    For a surface with one text to carry both, which a failed resource read
    is: a JSON-RPC error has a message and no field of its own for the step.
    A reply with a ``hint`` carries the step there alone (:func:`refusal`).
    """
    said = str(exc) if message is None else message
    hint = recovery_hint(exc, sandbox_guidance)
    return f"{said}\n\n{hint}" if hint else said


#: The recovery for an argument error: the tool's own argument table.
ARGUMENT_HINT = (
    'Correct the call and send it again; inspect(queries=[{{"kind": "reference", '
    '"query": "{tool}"}}]) lists every argument {tool} takes.'
)


def argument_hint(tool: str | None) -> str | None:
    """The recovery step of an argument refusal of ``tool``: its reference
    lookup, or none for a call that no tool answers (``tool`` None)."""
    return None if tool is None else ARGUMENT_HINT.format(tool=tool)


def invalid_arguments(operation: str, detail: str) -> dict[str, Any]:
    """The refusal of the arguments of the tool ``operation``, ``detail``
    saying which and why: ``{error, code, hint}``, the hint the tool's
    reference lookup."""
    return {
        "error": f"Invalid arguments for {operation}: {detail}",
        "code": "invalid_arguments",
        "hint": ARGUMENT_HINT.format(tool=operation),
    }


#: The operations that share the response envelope. A reply of one of them is
#: a refusal exactly when it carries a call-level error code
#: (``errors.reply_error_code``): ``isError`` at the tool call, a raised
#: ``ApiCallError`` in the Python API (``api._methods._CataloguedMethod``).
#: ``run_code`` and ``plot_waveform`` are not in the rule: a snippet's failure
#: is ``run_code``'s answer, and ``plot_waveform`` raises its refusals.
ENVELOPED_OPERATIONS: frozenset[str] = frozenset(
    {"run_experiments", "jobs", "analyze_results", "inspect", "edit_schematic", "verify_circuit"}
)


def decided_reply(operation: str, reply: Any, *, marked_error: bool) -> tuple[Any, bool]:
    """The reply a call of ``operation`` answers, and whether it is a refusal.

    The one decision for both entries: the tool call (``tools._base.
    refused_by_its_code``) and the Python API (``api._methods._unwrap``). For
    an operation of :data:`ENVELOPED_OPERATIONS`, a reply is a refusal exactly
    when it carries a call-level error code (:func:`reply_error_code`), and an
    error flag is never cleared: a reply marked an error that carries no code
    is a fault of the handler, refused as ``internal_error``. Any other
    operation's reply and flag are kept as they are.
    """
    if operation not in ENVELOPED_OPERATIONS:
        return reply, marked_error
    if reply_error_code(reply) is not None:
        return reply, True
    if marked_error:
        fault = RuntimeError("the handler marked its reply an error and gave no error code")
        return refusal(fault, operation=operation, sandbox_guidance=None, served=None), True
    return reply, False


def refusal(
    exc: BaseException,
    *,
    operation: str,
    sandbox_guidance: Callable[[], str] | None,
    served: Collection[str] | None,
) -> dict[str, Any]:
    """What a call of ``operation`` that raised ``exc`` answers: ``{error,
    code, hint?, suggestions?}``.

    The one answer for both entries: the tool call (``server._invoke``,
    ``served`` the session's tool set) and the Python API (``served`` None, so
    no sentence says where a Python snippet runs). A server error is said by
    its message (:func:`caller_message`), its code and its kind's recovery
    step (:func:`recovery_hint`), which never repeats the message; anything
    else is a fault of the server, ``internal_error``, named by its type and
    message. A field with nothing to say is left out.
    """
    if not isinstance(exc, LTSpiceMCPError):
        return {
            "error": f"Internal error in {operation}: {type(exc).__name__}: {exc}",
            "code": "internal_error",
        }
    reply: dict[str, Any] = {"error": caller_message(exc, served), "code": exc.code}
    if exc.suggestions:
        reply["suggestions"] = exc.suggestions
    hint = recovery_hint(exc, sandbox_guidance)
    if hint:
        reply["hint"] = hint
    return reply


def reply_error_code(reply: Mapping[str, Any] | None) -> str | None:
    """The error code a tool's reply carried, in either shape a failure takes.

    A failure a tool raises, or arguments refused before it runs, is
    ``{error: <message>, code}``; a failure an enveloped tool reports is the
    envelope's ``error: {code, message, ...}``
    (``docs/design/mcp_surface.md``, "Shared conventions"). Every reader of a
    reply's code asks here: the per-call event and ``ApiCallError``. None when
    the reply carries no code.
    """
    if not reply:
        return None
    error = reply.get("error")
    code = (error if isinstance(error, Mapping) else reply).get("code")
    return code if isinstance(code, str) else None
