"""Which simulator a job ran with, in the words a caller can pass back.

A job's replies name its simulator once, as ``simulator``: the selector
``run_experiments``' ``execution.simulator`` takes (``ltspice``, or
``ltspice:xvii`` for an entry of ``[simulator.executables]``). A job records
the selector its run resolved to (``ExperimentJob.simulator_selector``,
written from ``simulator.simulator_selector``), so the reply reads it back.

A record written before the selector was recorded holds only the class name
and the executable's identity. Its family follows from the class name; the
name of a named build follows only when the recorded executable's path is the
path of one of this session's simulators of that family. Otherwise the reply
gives the family and says the build's name was not recorded, with the path.

A selector is a name in the configuration of the session that ran the job.
When the session answering has no simulator under it, the reply says so. Both
are lookups in the session's tables: no reply reads or hashes an executable
here (``provenance`` carries the executable's identity for that).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ltspice_mcp.lib.capabilities import CAPABILITIES_CALL
from ltspice_mcp.lib.simulator import simulator_family
from ltspice_mcp.lib.simulator_build import (
    SimulatorExecutable,
    describe_executable,
    executable_path,
    same_executable,
)

if TYPE_CHECKING:
    from ltspice_mcp.lib.experiment_types import ExperimentJob
    from ltspice_mcp.state import SessionState

#: The record names no build: written before a job recorded its selector, and
#: its executable is none of this session's simulators of its family.
BUILD_NOT_RECORDED: Final = "simulator_build_not_recorded"

#: The record names no simulator this server knows.
SIMULATOR_NOT_RECORDED: Final = "simulator_not_recorded"

#: The session answering has no simulator under the job's selector.
NOT_IN_SESSION: Final = "simulator_not_in_session"

#: Every code a ``simulator_notes`` entry carries.
NOTE_CODES: Final = (BUILD_NOT_RECORDED, SIMULATOR_NOT_RECORDED, NOT_IN_SESSION)


#: The program each launch command resolves to, by command: a bare command
#: name is searched for on PATH once per process, not once per reply.
_LAUNCHED: dict[tuple[str, ...], str | None] = {}


def _launched(simulator: type) -> str | None:
    """The program ``simulator`` launches (``executable_path``), remembered
    by its launch command, which a session's classes keep from startup."""
    command = tuple(str(part) for part in getattr(simulator, "spice_exe", None) or ())
    if command not in _LAUNCHED:
        _LAUNCHED[command] = executable_path(simulator)
    return _LAUNCHED[command]


def _same_path(current: str | None, recorded: str) -> bool:
    """Whether two paths name one file as the platform compares them: on
    Windows, without regard to case."""
    return current is not None and os.path.normcase(current) == os.path.normcase(recorded)


@dataclass(frozen=True)
class JobSimulator:
    """A job's simulator as its replies name it."""

    selector: str | None
    notes: tuple[dict[str, str], ...] = ()

    def fields(self) -> dict[str, Any]:
        """The reply fields: ``simulator`` and, when there is something to
        say about it, ``simulator_notes``."""
        return {"simulator": self.selector, "simulator_notes": [dict(n) for n in self.notes]}


def _legacy_selector(job: ExperimentJob, offered: Mapping[str, type] | None) -> JobSimulator:
    """The selector a record written before selectors were recorded
    establishes, and what it does not establish. ``offered`` is the session's
    simulators by selector; None for no session."""
    # A class name this server's families are made of, else that of one of
    # the session's own classes (a subclass keeps its family's lineage).
    family = simulator_family(job.simulator) or next(
        (
            simulator_family(cls)
            for cls in (offered.values() if offered is not None else ())
            if cls.__name__ == job.simulator
        ),
        None,
    )
    if family is None:
        return JobSimulator(
            None,
            (
                {
                    "code": SIMULATOR_NOT_RECORDED,
                    "detail": (
                        f"This job's record names its simulator {job.simulator!r}, which is "
                        "none of the simulator families this server runs."
                        if job.simulator
                        else "This job's record names no simulator."
                    ),
                },
            ),
        )
    recorded = job.simulator_executable.path if job.simulator_executable else None
    if recorded is not None and offered is not None:
        # The family's own simulator first: a record that ran it was named by
        # the family, whatever named entries share its executable.
        ordered = [family] if family in offered else []
        ordered += sorted(key for key in offered if key.startswith(f"{family}:"))
        for key in ordered:
            if _same_path(_launched(offered[key]), recorded):
                return JobSimulator(key)
    note = {
        "code": BUILD_NOT_RECORDED,
        "detail": (
            f"This job's record was written before a job recorded the selector it ran "
            f"with, and its executable is none of this session's {family} simulators, "
            f"so which {family} build it named is not recorded; '{family}' is its "
            "family."
        ),
    }
    if recorded:
        note["executable"] = recorded
    return JobSimulator(family, (note,))


def _recorded(job: ExperimentJob, offered: Mapping[str, type] | None) -> JobSimulator:
    """The selector ``job``'s record names, legacy records included."""
    if job.simulator_selector:
        return JobSimulator(job.simulator_selector)
    return _legacy_selector(job, offered)


def job_simulator(job: ExperimentJob, state: SessionState | None) -> JobSimulator:
    """Which simulator ``job`` ran with, as the selector a caller passes back
    as ``execution.simulator``, with what the session answering says of it.

    The one answer for a reply that names a job's simulator: the receipt, the
    ``jobs`` replies and the rows of ``jobs(action="list")`` all ask it.
    """
    found = _recorded(job, state.offered_simulators if state is not None else None)
    selector = found.selector
    if selector is None or state is None or selector in state.offered_simulators:
        return found
    return JobSimulator(
        selector,
        (
            *found.notes,
            {
                "code": NOT_IN_SESSION,
                "detail": (
                    f"This session has no simulator named '{selector}', so "
                    f"execution.simulator='{selector}' is refused here; "
                    f"{CAPABILITIES_CALL} lists the selectors it offers."
                ),
            },
        ),
    )


#: The observation a job carries when the circuit's last job ran another build.
BUILD_DIFFERS: Final = "build_differs_from_last_job"

#: How many circuits the observation's detail names; the rest are in its evidence.
_NAMED_CIRCUITS: Final = 3


def build_change(
    circuits: Sequence[Path],
    selector: str | None,
    executable: SimulatorExecutable | None,
    offered: Mapping[str, type],
    working_dir: Path,
) -> dict[str, Any] | None:
    """The ``build_differs_from_last_job`` observation for a job about to run
    on ``selector``/``executable``, or None. Blocking: reads the store.

    For each circuit, the last job in this store that ran it
    (``experiment_store.last_job_on``) is compared with this one: by
    executable (``same_executable``) when both record one, else by selector.
    ``offered`` is the session's simulators by selector, which name a legacy
    record's build and decide whether the detail may point to the previous
    selector. The caller asks only for a request that named no build.
    """
    from ltspice_mcp.lib.experiment_store import last_job_on

    changed: list[tuple[dict[str, Any], SimulatorExecutable | None]] = []
    for circuit in dict.fromkeys(circuits):
        last = last_job_on(circuit, working_dir)
        if last is None:
            continue
        previous = _recorded(last, offered).selector
        if last.simulator_executable is not None and executable is not None:
            compared = "executable"
            differs = not same_executable(last.simulator_executable, executable)
        else:
            compared = "selector"
            # A record that names neither its executable nor a simulator this
            # server knows cannot be shown to have run another build.
            differs = previous is not None and previous != selector
        if not differs:
            continue
        entry: dict[str, Any] = {
            "circuit": str(circuit),
            "job_id": last.job_id,
            "simulator": previous,
            "executable": (
                last.simulator_executable.to_record() if last.simulator_executable else None
            ),
            "compared": compared,
        }
        reported = list(
            dict.fromkeys(case.simulator_version for case in last.cases if case.simulator_version)
        )
        if reported:
            entry["reported"] = reported
        changed.append((entry, last.simulator_executable))
    if not changed:
        return None
    clauses = []
    for entry, previous_executable in changed[:_NAMED_CIRCUITS]:
        clause = (
            f"the last job on {Path(entry['circuit']).name}, {entry['job_id']}, ran "
            f"'{entry['simulator']}' ({describe_executable(previous_executable)})"
        )
        if "reported" in entry:
            clause += f", which reported {entry['reported'][0]}"
        clauses.append(clause)
    if len(changed) > _NAMED_CIRCUITS:
        clauses.append(f"and {len(changed) - _NAMED_CIRCUITS} more circuits (evidence.circuits)")
    detail = (
        f"This job runs '{selector}' ({describe_executable(executable)}); "
        + "; ".join(clauses)
        + "."
    )
    previous_selectors = {entry["simulator"] for entry, _ in changed}
    if len(previous_selectors) == 1:
        (previous,) = previous_selectors
        # A pointer only where the route it names answers: another selector,
        # one this session offers.
        if previous is not None and previous != selector and previous in offered:
            detail += f' execution.simulator="{previous}" runs that build.'
    return {
        "code": BUILD_DIFFERS,
        "kind": "provenance",
        "detail": detail,
        "evidence": {
            "simulator": selector,
            "executable": executable.to_record() if executable is not None else None,
            "circuits": [entry for entry, _ in changed],
        },
    }
