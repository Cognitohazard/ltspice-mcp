"""Whether a circuit file a call names is there.

Every argument of every operation that names a circuit file to read asks
:func:`existing_circuit`: ``run_experiments`` ``circuits[].path``,
``verify_circuit`` ``path``, the ``compare.reference`` of ``verify_circuit``
and ``edit_schematic`` (``tools._base.resolve_reference``), and the ``path`` of
``inspect``'s ``components``, ``net``, ``hierarchy`` and ``open_in_ltspice``
queries. A file that is not there is one failure wherever it is met,
``circuit_not_found`` (``errors.CircuitNotFoundError``), whose message names
the argument to correct; each operation reports it where it reports any
failure of that argument (a refusal, a failure row, a query's entry):
``verify_circuit`` states a missing ``compare.reference`` in a failure row of
its compare stage, and ``edit_schematic`` refuses it.
"""

from __future__ import annotations

from pathlib import Path, PurePath

from ltspice_mcp.errors import CircuitNotFoundError


def circuit_not_found_message(
    looked: PurePath, given: str, base: PurePath | None, correct: str
) -> str:
    """The failure of a circuit file that is not there: the path looked at,
    and for a path given relative (``base`` is the folder it was taken from,
    ``SessionState.relative_base``) that folder, then what to correct
    (``correct``: the argument in backticks, and a call where the reply that
    carries the text takes no argument of its own)."""
    taken = f", the relative path '{given}' taken from {base}" if base is not None else ""
    return f"Circuit file not found: {looked}{taken}. Correct {correct}."


def existing_circuit(path: Path, given: str, base: PurePath, correct: str) -> Path:
    """``path``, the resolved form of the circuit file ``given`` names, when a
    file is there; else :class:`CircuitNotFoundError`.

    ``base`` is the folder a relative ``given`` was taken from, named in the
    message only when ``given`` was relative; ``correct`` says what to correct
    (:func:`circuit_not_found_message`). Blocking: call it off the loop."""
    if path.is_file():
        return path
    relative_to = None if Path(given).is_absolute() else base
    raise CircuitNotFoundError(circuit_not_found_message(path, given, relative_to, correct))
